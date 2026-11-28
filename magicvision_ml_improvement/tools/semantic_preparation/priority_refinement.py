"""Evaluate SAM 2.1 boundary refinement before enabling it for priority masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
sys.path.insert(0, str(ROOT / 'scripts'))
from priority_inference import PriorityPredictor, model_sha
from priority_semantic import verify_dataset, confusion_metrics
from public_priority_segmentation import NAMES, sha, save_json


class BoundaryRefiner:
    def __init__(self, checkpoint, device='0'):
        from ultralytics.models.sam.predict import SAM2Predictor
        self.predictor = SAM2Predictor(overrides={'model': str(checkpoint), 'task': 'segment',
            'mode': 'predict', 'imgsz': 1024, 'device': device, 'save': False, 'verbose': False, 'conf': 0.0})

    def refine(self, rgb, prediction, confidence, classes=(1, 2, 3, 4), max_regions=8):
        height, width = prediction.shape
        regions = []
        for cls in classes:
            count, components, stats, _ = cv2.connectedComponentsWithStats((prediction == cls).astype(np.uint8), 8)
            for index in range(1, count):
                x, y, w, h, area = stats[index].tolist()
                if area < 80 or min(w, h) < 8:
                    continue
                component = components[y:y+h, x:x+w] == index
                if float(confidence[y:y+h, x:x+w][component].mean()) < .55:
                    continue
                distance = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 5)
                py, px = np.unravel_index(distance.argmax(), distance.shape)
                regions.append({'cls': cls, 'bbox': [x, y, x+w, y+h], 'point': [int(x+px), int(y+py)],
                                'area': area, 'mask': components == index})
        regions.sort(key=lambda r: ((2 if r['cls'] == 2 else 1), r['area']), reverse=True)
        regions = regions[:max_regions]
        output = prediction.copy()
        if not regions:
            return output, []
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        self.predictor.reset_image()
        self.predictor.set_image(bgr)
        edits = []
        for region in regions:
            results = self.predictor(source=bgr, bboxes=[region['bbox']], points=[[region['point']]],
                                     labels=[[1]], multimask_output=True)
            result = results[0]
            if result.masks is None:
                continue
            masks = result.masks.data.detach().cpu().numpy()
            scores = result.boxes.conf.detach().cpu().numpy()
            candidates = []
            source_mask = region['mask']
            for index, mask in enumerate(masks):
                if mask.shape != prediction.shape:
                    mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                candidate = mask > .5
                intersection = int((candidate & source_mask).sum())
                union = int((candidate | source_mask).sum())
                ratio = float(candidate.sum() / max(region['area'], 1))
                overlap = intersection / max(union, 1)
                retention = intersection / max(region['area'], 1)
                quality = float(scores[index])
                if quality >= .70 and .5 <= ratio <= 2.0 and overlap >= .45 and retention >= .65:
                    candidates.append((quality + overlap, quality, candidate))
            if not candidates:
                continue
            _, quality, candidate = max(candidates, key=lambda item: item[0])
            # Preserve contradictory high-confidence objects of another priority.
            protected = (prediction != 0) & (prediction != region['cls']) & (confidence >= .80)
            candidate &= ~protected
            output[source_mask] = 0
            output[candidate] = region['cls']
            edits.append({'class_id': region['cls'], 'class': NAMES[region['cls']],
                          'sam_predicted_quality': quality, 'source_area': region['area'],
                          'refined_area': int(candidate.sum()), 'score_is_not_accuracy': True})
        self.predictor.reset_image()
        return output, edits


def pilot(weights, data, output, sam_checkpoint, per_class=16, device='cuda:0'):
    _, manifest, _ = verify_dataset(data)
    eligible = [r for r in manifest if r['split'] == 'val' and not r['partial_supervision']]
    selected, used = [], set()
    # Balanced fixed sample chosen from annotations before looking at model errors.
    for cls in (2, 3, 1, 4):
        added = 0
        for row in eligible:
            if cls in row['classes'] and row['sha256'] not in used:
                selected.append(row)
                used.add(row['sha256'])
                added += 1
                if added == per_class:
                    break
    out = Path(output)
    if out.exists():
        raise FileExistsError('Use a new refinement benchmark directory')
    out.mkdir(parents=True)
    predictor = PriorityPredictor(weights, device=device)
    refiner = BoundaryRefiner(sam_checkpoint, device='0' if device.startswith('cuda') else 'cpu')
    raw_matrix = np.zeros((5, 5), dtype=np.int64)
    refined_matrix = np.zeros_like(raw_matrix)
    times, edits = [], []
    for index, row in enumerate(selected):
        with Image.open(row['image']) as image:
            rgb = np.array(image.convert('RGB'))
        with Image.open(row['mask']) as image:
            truth = np.array(image)
        prediction, confidence, _ = predictor.predict(rgb)
        started = time.monotonic()
        refined, changes = refiner.refine(rgb, prediction, confidence)
        times.append(time.monotonic() - started)
        valid = truth != 255
        for result, matrix in ((prediction, raw_matrix), (refined, refined_matrix)):
            matrix += np.bincount((result[valid].astype(np.int64) * 5 + truth[valid]).ravel(), minlength=25).reshape(5, 5)
        Image.fromarray(prediction).save(out / (row['id'] + '_raw.png'))
        Image.fromarray(refined).save(out / (row['id'] + '_refined.png'))
        edits.append({'id': row['id'], 'changes': changes})
        print(f'Probando contornos SAM 2.1: {index + 1}/{len(selected)}', flush=True)
    raw_score, refined_score = confusion_metrics(raw_matrix), confusion_metrics(refined_matrix)
    enabled = []
    for cls, name in enumerate(NAMES[1:], 1):
        before, after = raw_score['classes'][name], refined_score['classes'][name]
        if (before['iou'] is not None and after['iou'] is not None and after['iou'] >= before['iou'] + .005
                and after['precision'] is not None and after['precision'] >= (before['precision'] or 0) - .01):
            enabled.append(cls)
    report = {'images': len(selected), 'split': 'val', 'sample_selection': 'fixed class-balanced public dense masks',
              'weights_sha256': model_sha(weights), 'sam_sha256': sha(sam_checkpoint),
              'raw': raw_score, 'refined': refined_score, 'enabled_class_ids': enabled,
              'enabled_classes': [NAMES[c] for c in enabled], 'refinement_seconds_mean': float(np.mean(times)),
              'changes': edits, 'test_used_for_selection': False,
              'note': 'SAM predicted quality is not measured mask accuracy. Refinement is enabled only after this comparison.'}
    save_json(out / 'comparison.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/priority4_public_v2/dataset.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sam', type=Path, default=ROOT / 'models/semantic_preparation/sam2.1_b.pt')
    parser.add_argument('--per-class', type=int, default=16)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    print(json.dumps(pilot(args.weights, args.data, args.output, args.sam, args.per_class, args.device), indent=2))

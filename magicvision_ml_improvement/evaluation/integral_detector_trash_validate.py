"""VAL257-only scoring of staged REAL22 row10 models with preregistered gates."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'training'), str(ROOT / 'evaluation')]
from public_priority_segmentation import sha, save_json
from integral_detector_trash_data import selected_originals
from integral_detector_trash import preregistered_goal
from integral_actual_detector_video import score


def validate(model_path, output):
    torch.set_num_threads(4)
    records, provenance = selected_originals()
    selected = [r for r in records if r['split'] == 'val']
    if len(selected) != 257:
        raise ValueError('Expected frozen VAL257 only')
    model_path = Path(model_path).resolve()
    if model_path.suffix.lower() == '.onnx':
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
        runtime = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
        def infer(tensor):
            return runtime.run(None, {runtime.get_inputs()[0].name: tensor})[0][0]
    else:
        runtime = YOLO(str(model_path), task='detect').model.float().cpu().eval()
        runtime.model[-1].end2end = True
        def infer(tensor):
            with torch.inference_mode():
                return runtime(torch.from_numpy(tensor))[0][0].numpy()
    predictions, truth, ignored, times = {}, {}, {}, []
    for i, row in enumerate(selected):
        rgb = np.array(Image.open(row['image']).convert('RGB'))
        h, w = rgb.shape[:2]
        image = LetterBox((640, 640), auto=False)(image=rgb)
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None]).astype('float32') / 255
        start = time.perf_counter()
        raw = infer(tensor)
        times.append(1000*(time.perf_counter()-start))
        gain = min(640/h, 640/w)
        nh, nw = round(h*gain), round(w*gain)
        top, left = round((640-nh)/2-.1), round((640-nw)/2-.1)
        boxes = []
        for value in raw:
            if not np.isfinite(value).all() or round(float(value[5])) != 10 or value[4] <= 0:
                continue
            coordinates = value[:4].copy()
            coordinates[[0, 2]] = (coordinates[[0, 2]]-left)/gain/w
            coordinates[[1, 3]] = (coordinates[[1, 3]]-top)/gain/h
            coordinates = np.clip(coordinates, 0, 1)
            if coordinates[2] > coordinates[0] and coordinates[3] > coordinates[1]:
                boxes.append([*coordinates.tolist(), float(value[4])])
        predictions[row['id']] = boxes
        truth[row['id']] = np.array([[x/w, y/h, (x+bw)/w, (y+bh)/h] for x, y, bw, bh in row['target_boxes']]).reshape(-1, 4)
        ignored[row['id']] = np.zeros((0, 4))
        if i % 50 == 0:
            print(f'Row10 staged detector VAL {i+1}/{len(selected)}', flush=True)
    negative_ids = [r['id'] for r in selected if r['verified_negative']]
    goal = preregistered_goal()
    sweep = []
    for threshold in goal['threshold_grid']:
        values = score(predictions, truth, ignored, .5, threshold)
        negative_count = sum(any(p[4] >= threshold for p in predictions[sid]) for sid in negative_ids)
        values.update({'threshold': threshold, 'negative_photos_detected': negative_count,
                       'negative_photo_rate': negative_count/len(negative_ids)})
        values['feasible'] = (values['precision'] >= goal['precision_minimum']
                              and values['recall'] >= goal['recall_minimum']
                              and values['fp'] <= goal['false_positive_boxes_maximum']
                              and negative_count <= 2)
        sweep.append(values)
    feasible = [r for r in sweep if r['feasible']]
    chosen = max(feasible, key=lambda r: (r['recall'], r['precision'], r['threshold'])) if feasible else None
    aps = [score(predictions, truth, ignored, float(iou), 0.0)['ap101'] for iou in np.linspace(.5, .95, 10)]
    result = {'model': str(model_path), 'model_sha256': sha(model_path), 'images': 257,
              'ground_truth_boxes': sum(len(boxes) for boxes in truth.values()),
              'source_provenance': provenance, 'class_id': 10, 'ap50': aps[0],
              'ap50_95': float(np.mean(aps)), 'preregistered_goal': goal,
              'threshold_sweep': sweep, 'selected_feasible_point': chosen,
              'goal_met': bool(chosen), 'fixed_0.3': score(predictions, truth, ignored, .5, .3),
              'cpu_network_median_ms': float(np.median(times[5:])), 'cuda_used': False,
              'test281_used': False, 'background465_used': False, 'campus_validated': False,
              'staging_only': True, 'promoted': False,
              'limitation': 'Preserved non-trash weights/logits do not guarantee the same final TopK listing when trash scores change'}
    save_json(output, result)
    save_json(Path(output).with_suffix('.predictions.json'), predictions)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != 'threshold_sweep'}, indent=2))

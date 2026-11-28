"""Original-resolution native ADE150 evaluation, priority metrics and paired CIs.

Validation is used for experiment selection. Existing tests are never opened.
The historical max-before-resize decoder is preserved as a separate comparator.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'training'), str(ROOT / 'scripts')]
from integral_inference import NativeSemanticPredictor
from priority_inference import PriorityPredictor, model_sha
from public_priority_segmentation import ADE_IDS, NAMES
from verified_data import rows, read, POLICY


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def lut():
    value = np.zeros(256, dtype=np.uint8)
    value[255] = 255
    for source, target in ADE_IDS.items():
        value[source - 1] = target
    return value


def counts(prediction, target, classes):
    valid = target != 255
    predicted, truth = prediction[valid].astype(np.int64), target[valid].astype(np.int64)
    matrix = np.bincount(predicted * classes + truth, minlength=classes * classes).reshape(classes, classes)
    return matrix


def metrics(matrix, names):
    diagonal = matrix.diagonal().astype(float)
    predicted, truth = matrix.sum(1), matrix.sum(0)
    union = predicted + truth - diagonal
    divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)
    p, r = divide(diagonal, predicted), divide(diagonal, truth)
    iou, f1 = divide(diagonal, union), divide(2 * diagonal, predicted + truth)
    classes = {name: {'iou': float(iou[i]), 'precision': float(p[i]), 'recall': float(r[i]),
        'f1': float(f1[i]), 'tp_pixels': int(diagonal[i]), 'fp_pixels': int(predicted[i] - diagonal[i]),
        'fn_pixels': int(truth[i] - diagonal[i]), 'support_pixels': int(truth[i])} for i, name in enumerate(names)}
    return {'miou_all_declared_classes': float(iou.mean()),
            'miou_classes_with_nonzero_union': float(iou[union > 0].mean()),
            'priority4_miou': float(iou[1:].mean()) if len(names) == 5 else None,
            'pixel_accuracy': float(diagonal.sum() / max(matrix.sum(), 1)), 'classes': classes}


def boundary_counts(pred, truth, tolerance=2):
    valid = (truth != 255).astype(np.uint8)
    safe = cv2.erode(valid, np.ones((3, 3), np.uint8)).astype(bool)
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    result = []
    for cls in range(1, 5):
        # Extract contours before validity masking: masking first fabricates
        # contours around ignored regions and artificially rewards matches.
        a, b = (pred == cls).astype(np.uint8), (truth == cls).astype(np.uint8)
        pa = (a - cv2.erode(a, np.ones((3, 3), np.uint8))).astype(bool) & safe
        pb = (b - cv2.erode(b, np.ones((3, 3), np.uint8))).astype(bool) & safe
        match_a = pa & cv2.dilate(pb.astype(np.uint8), kernel).astype(bool)
        match_b = pb & cv2.dilate(pa.astype(np.uint8), kernel).astype(bool)
        result.append([int(match_a.sum()), int(pa.sum()), int(match_b.sum()), int(pb.sum())])
    return np.array(result, dtype=np.int64)


def boundary_metrics(values):
    result = {}
    for name, (mp, npred, mt, ntrue) in zip(NAMES[1:], values):
        p, r = float(mp / max(npred, 1)), float(mt / max(ntrue, 1))
        result[name] = {'precision': p, 'recall': r, 'f1': 2 * p * r / max(p + r, 1e-12)}
    return result


def bootstrap(per_image, iterations=1000):
    rng = np.random.default_rng(20261118)
    values = []
    for _ in range(iterations):
        matrix = per_image[rng.integers(0, len(per_image), len(per_image))].sum(0)
        tp = matrix.diagonal()
        union = matrix.sum(0) + matrix.sum(1) - tp
        values.append(float(np.divide(tp[1:], union[1:], out=np.zeros(4), where=union[1:] > 0).mean()))
    return np.percentile(values, [2.5, 97.5]).tolist()


def evaluate(weights, output, imgsz=640, decoder='native', limit=None, device=None):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    data_root = ROOT / 'datasets/verified_ade150_v1'
    preparation = read(data_root / 'preparation.json')
    assert sha(data_root / 'manifest.jsonl') == preparation['manifest_sha256']
    assert sha(POLICY) == preparation['policy_sha256']
    selected = [r for r in rows(data_root / 'manifest.jsonl') if r['split'] == 'val']
    if limit:
        selected = selected[:limit]
    predictor = (NativeSemanticPredictor(weights, imgsz=imgsz, device=device)
                 if decoder == 'native' else PriorityPredictor(weights, imgsz=imgsz, device=device))
    names150 = list(predictor.names.values()) if isinstance(predictor.names, dict) else predictor.names
    matrix150 = np.zeros((150, 150), dtype=np.int64)
    priority_matrices, boundaries, image_records, times = [], [], [], []
    native_counts = []
    mapping = lut()
    (out / 'predictions').mkdir()
    started = time.monotonic()
    for index, row in enumerate(selected):
        assert sha(row['image']) == row['sha256'] and sha(row['mask']) == row['mask_sha256']
        rgb = np.array(Image.open(row['image']).convert('RGB'))
        target = np.array(Image.open(row['mask']))
        if decoder == 'native':
            value = predictor.predict(rgb)
            native, priority, timing = value.native, value.priority, value.timing_ms
            matrix = counts(native, target, 150)
            matrix150 += matrix
            native_counts.append(np.stack((matrix.diagonal(), matrix.sum(1), matrix.sum(0))))
            Image.fromarray(native).save(out / 'predictions' / (row['id'] + '.png'))
        else:
            priority, _, elapsed = predictor.predict(rgb)
            timing = {'total': elapsed}
            Image.fromarray(priority).save(out / 'predictions' / (row['id'] + '.png'))
        truth = mapping[target]
        matrix = counts(priority, truth, 5)
        priority_matrices.append(matrix)
        boundaries.append(boundary_counts(priority, truth))
        times.append(timing)
        image_records.append({'id': row['id'], 'image_sha256': row['sha256'],
            'mask_sha256': row['mask_sha256'], 'priority_classes': metrics(matrix, NAMES)['classes'], 'timing_ms': timing})
        if index % 50 == 0:
            print(f'{out.name}: {index + 1}/{len(selected)}', flush=True)
    matrices = np.array(priority_matrices)
    result = {'at': datetime.now(timezone.utc).isoformat(), 'images': len(selected), 'split': 'val',
        'decoder': decoder, 'imgsz': imgsz, 'weights': str(Path(weights).resolve()),
        'weights_sha256': model_sha(weights), 'data_manifest_sha256': preparation['manifest_sha256'],
        'source_policy_sha256': preparation['policy_sha256'],
        'priority4': metrics(matrices.sum(0), NAMES),
        'ade150': metrics(matrix150, names150) if decoder == 'native' else None,
        'boundary_priority': boundary_metrics(np.array(boundaries).sum(0)), 'boundary_tolerance_original_pixels': 2,
        'priority4_miou_95_percent_image_bootstrap': bootstrap(matrices),
        'matrix_predicted_rows_true_columns_priority': matrices.sum(0).tolist(),
        'elapsed_seconds': time.monotonic() - started,
        'latency_ms': {key: {'median': float(np.median([t[key] for t in times[5:]])),
                            'p95': float(np.percentile([t[key] for t in times[5:]], 95))}
                       for key in times[0]},
        'hardware': {'device': str(predictor.device), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     'torch': torch.__version__},
        'weight_bytes': Path(weights).stat().st_size if Path(weights).is_file() else None,
        'test_used': False, 'campus_validated': False, 'android_validated': False,
        'metric_scope': 'Raw masks; native ADE150 mIoU and separately grouped 4-priority mIoU. No confidence abstention.'}
    np.savez_compressed(out / 'per_image.npz', priority_matrices=matrices,
                        native_counts=np.array(native_counts), boundary_counts=np.array(boundaries))
    save(out / 'metrics.json', result)
    (out / 'per_image.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in image_records), encoding='utf-8')
    print(json.dumps({'run': out.name, 'priority4_miou': result['priority4']['priority4_miou'],
                      'ade150_miou': result['ade150']['miou_all_declared_classes'] if result['ade150'] else None,
                      'latency': result['latency_ms']}), flush=True)
    return result


def paired_compare(reference, candidate, output):
    a, b = read(Path(reference) / 'metrics.json'), read(Path(candidate) / 'metrics.json')
    ar, br = rows(Path(reference) / 'per_image.jsonl'), rows(Path(candidate) / 'per_image.jsonl')
    assert [r['image_sha256'] for r in ar] == [r['image_sha256'] for r in br]
    pa = np.load(Path(reference) / 'per_image.npz')['priority_matrices']
    pb = np.load(Path(candidate) / 'per_image.npz')['priority_matrices']
    rng, deltas = np.random.default_rng(20261118), []
    for _ in range(2000):
        index = rng.integers(0, len(pa), len(pa))
        deltas.append(metrics(pb[index].sum(0), NAMES)['priority4_miou'] - metrics(pa[index].sum(0), NAMES)['priority4_miou'])
    result = {'reference': str(reference), 'candidate': str(candidate), 'same_images': True,
              'priority4_miou_delta': b['priority4']['priority4_miou'] - a['priority4']['priority4_miou'],
              'delta_95_percent_paired_image_bootstrap': np.percentile(deltas, [2.5, 97.5]).tolist(),
              'resamples': 2000, 'test_used_for_selection': False,
              'note': 'Validation intervals are descriptive; experiments were selected using validation.'}
    save(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--decoder', choices=['native', 'legacy'], default='native')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device')
    args = parser.parse_args()
    evaluate(args.weights, args.output, args.imgsz, args.decoder, args.limit, args.device)

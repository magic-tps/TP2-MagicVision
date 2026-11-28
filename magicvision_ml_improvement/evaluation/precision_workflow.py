"""Cache Campus22 validation predictions and compare per-class confidence cutoffs.

Existing annotations are experimental evidence, never promoted to human review.
Threshold selection uses validation only. Test data is deliberately not accepted.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import campus22_schema as schema
from evaluate_models import match, xyxy

CUTOFFS = (.30, .45, .55, .65, .75, .85)


def predict(weights, data, output, batch=16, limit=0):
    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'predictions.jsonl'
    if cache.exists():
        raise ValueError('Prediction cache exists; use a new output directory')
    config = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    names = config['names']
    if names not in (schema.CLASSES, dict(enumerate(schema.CLASSES))):
        raise ValueError('Expected Campus22 dataset')
    root = Path(config.get('path', '.'))
    if not root.is_absolute():
        root = (Path(data).resolve().parent / root).resolve()
    images_dir = root / config['val']
    images = sorted(p for p in images_dir.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
    if limit:
        images = images[:limit]
    if not images:
        raise ValueError('No validation images')
    model = YOLO(str(weights), task='detect')
    if list(model.names.values()) != schema.CLASSES:
        raise ValueError('Checkpoint labels differ from Campus22')
    torch.set_num_threads(4)
    device = 0 if torch.cuda.is_available() else 'cpu'
    started = time.perf_counter()
    with cache.open('x', encoding='utf-8') as handle:
        for offset in range(0, len(images), batch):
            paths = images[offset:offset + batch]
            results = model.predict([str(p) for p in paths], imgsz=640, conf=.001,
                                    max_det=300, device=device, verbose=False, save=False)
            for path, result in zip(paths, results):
                label = root / 'labels/val' / path.relative_to(images_dir).with_suffix('.txt')
                row = {'image': str(path.resolve()), 'sha256': schema.sha(path),
                       'truth': [{'class_id': b[0], 'bbox': xyxy(b[1:])} for b in schema.read_labels(label)],
                       'predictions': [{'class_id': int(b.cls.item()), 'confidence': float(b.conf.item()),
                                        'bbox': b.xyxyn[0].tolist()} for b in result.boxes]}
                handle.write(json.dumps(row) + '\n')
            handle.flush()
            if offset // batch % 10 == 0 or offset + batch >= len(images):
                print(f'Validacion: {min(offset + batch, len(images))}/{len(images)}', flush=True)
    run = {'checkpoint': str(Path(weights).resolve()), 'checkpoint_sha256': schema.sha(weights),
           'data': str(Path(data).resolve()), 'split': 'val', 'images': len(images), 'partial_subset': bool(limit),
           'names': schema.CLASSES, 'prediction_floor': .001, 'max_detections': 300,
           'imgsz': 640, 'device': str(device), 'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
           'elapsed_seconds': time.perf_counter() - started,
           'fully_human_reviewed': False, 'evaluation_scope': 'experimental_existing_annotations',
           'created_at': datetime.now(timezone.utc).isoformat()}
    schema.save_json(out / 'run.json', run)
    return run


def sweep(records, cutoffs=CUTOFFS, names=None):
    names = schema.CLASSES if names is None else names
    counts = {c: [Counter() for _ in names] for c in cutoffs}
    for row in records:
        truth = row['truth']
        support = Counter(g['class_id'] for g in truth)
        for cutoff in cutoffs:
            # Match the app's strict score > cutoff boundary, including Float32 equality.
            import struct
            boundary = struct.unpack('<f', struct.pack('<f', cutoff))[0]
            pred = sorted((p for p in row['predictions'] if p['confidence'] > boundary),
                          key=lambda p: p['confidence'], reverse=True)[:100]
            matched, used = match(pred, truth)
            for p, ok in matched:
                counts[cutoff][p['class_id']]['tp' if ok else 'fp'] += 1
            for j, g in enumerate(truth):
                if j not in used:
                    counts[cutoff][g['class_id']]['fn'] += 1
            for c, n in support.items():
                counts[cutoff][c]['support'] += n
    table = {}
    for c, name in enumerate(names):
        table[name] = []
        for cutoff in cutoffs:
            v = counts[cutoff][c]
            tp, fp, fn = v['tp'], v['fp'], v['fn']
            table[name].append({'threshold': cutoff, 'tp': tp, 'fp': fp, 'fn': fn,
                                'support': v['support'], 'precision': tp / (tp + fp) if tp + fp else None,
                                'recall': tp / (tp + fn) if tp + fn else None,
                                'f0_5': 1.25 * tp / (1.25 * tp + fp + .25 * fn) if tp + fp + fn else 0,
                                'fp_per_image': fp / len(records) if records else None})
    return table


def select(table, minimum_support=30, retain_recall=.80):
    chosen = {}
    for name, rows in table.items():
        baseline = rows[0]
        eligible = [r for r in rows if r['support'] >= minimum_support and r['tp'] >= 10
                    and r['recall'] >= (baseline['recall'] or 0) * retain_recall]
        best = max(eligible, key=lambda r: (r['f0_5'], -r['threshold'])) if eligible else baseline
        chosen[name] = {'threshold': best['threshold'], 'baseline': baseline, 'selected': best,
                        'supported': bool(eligible), 'reason': 'max_f0_5_with_recall_retention' if eligible else 'insufficient_validation_support'}
    return chosen


def analyze(output, policy_path=None):
    out = Path(output)
    run = json.loads((out / 'run.json').read_text(encoding='utf-8'))
    if run['split'] != 'val' or run['names'] != schema.CLASSES:
        raise ValueError('Threshold selection requires Campus22 validation predictions')
    records = schema.read_manifest(out / 'predictions.jsonl')
    if len(records) != run['images'] or not records:
        raise ValueError('Incomplete prediction cache')
    if len({r['sha256'] for r in records}) != len(records):
        raise ValueError('Repeated validation images')
    table = sweep(records)
    chosen = select(table)
    report = {'run': run, 'cutoffs': CUTOFFS, 'selection': 'max F0.5, minimum 30 annotations and 10 true positives; recall >=80% of baseline',
              'fully_human_reviewed': False, 'campus_validated': False, 'per_class': table, 'selected': chosen}
    schema.save_json(out / 'threshold_comparison.json', report)
    lines = ['# Comparacion de confianza por clase', '',
             'Validacion con etiquetas heredadas: resultados provisionales, no una medicion del telefono.', '',
             '| Clase | Umbral | P antes | P despues | R antes | R despues | FP antes | FP despues |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt = lambda x: '-' if x is None else f'{x:.3f}'
    for name, item in chosen.items():
        a, b = item['baseline'], item['selected']
        lines.append(f'| {name} | {b["threshold"]:.2f} | {fmt(a["precision"])} | {fmt(b["precision"])} | {fmt(a["recall"])} | {fmt(b["recall"])} | {a["fp"]} | {b["fp"]} |')
    (out / 'COMPARACION.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if policy_path:
        if run.get('partial_subset'):
            raise ValueError('Partial validation cannot produce the app policy')
        policy = {'schema_version': 1, 'taxonomy': schema.TAXONOMY, 'model_source_sha256': run['checkpoint_sha256'],
                  'status': 'provisional_existing_validation', 'campus_validated': False, 'default_threshold': .30,
                  'thresholds': {name: item['threshold'] for name, item in chosen.items()},
                  'evidence': str((out / 'threshold_comparison.json').resolve()),
                  'selection': report['selection']}
        schema.save_json(policy_path, policy)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['predict', 'analyze', 'run'])
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--policy', type=Path)
    args = parser.parse_args()
    if args.batch < 1 or args.limit < 0:
        parser.error('Batch must be positive and limit nonnegative')
    if args.command in ('predict', 'run'):
        if not args.weights or not args.data:
            parser.error('--weights and --data required')
        predict(args.weights, args.data, args.output, args.batch, args.limit)
    if args.command in ('analyze', 'run'):
        result = analyze(args.output, args.policy)
        print(json.dumps({n: x['threshold'] for n, x in result['selected'].items()}), flush=True)


if __name__ == '__main__':
    main()

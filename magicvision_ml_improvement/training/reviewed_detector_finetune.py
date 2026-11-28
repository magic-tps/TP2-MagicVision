"""Experimental 22-class fine-tuning with reviewed scenes and mined backgrounds.

Mining uses training images only. A background crop is eligible only when its
entire rectangle misses every box in a fully reviewed source image. Source
review evidence is preserved; derived crops are never called new human reviews.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'evaluation'))
import campus22_schema as schema
from prepare_precision_data import reviewed
from evaluate_models import match, xyxy
from precision_workflow import sweep

SOURCE = ROOT / 'datasets/campus22_full_existing_v1/manifest.jsonl'
BASELINE = ROOT / 'training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt'


def linked(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def intersects(box, rectangles):
    x1, y1, x2, y2 = box
    return any(min(x2, b[2]) > max(x1, b[0]) and min(y2, b[3]) > max(y1, b[1]) for b in rectangles)


def prepare(output, weights=BASELINE, maximum_negatives=120):
    from ultralytics import YOLO
    import torch
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a new reviewed fine-tuning dataset')
    source = schema.read_manifest(SOURCE)
    selected = [r for r in source if reviewed(r, r['sha256'], schema.sha(r['label']))]
    if not selected:
        raise ValueError('No complete reviewed scenes')
    if any(len({selected[i]['split'] for i in group}) > 1 for group in schema.duplicate_groups(selected)):
        raise ValueError('Related source scenes cross partitions')
    out.mkdir(parents=True)
    manifest = []
    for original in selected:
        if schema.sha(original['image']) != original['sha256']:
            raise ValueError('Reviewed source image changed')
        subset = original['split']
        image = Path(original['image'])
        image_target = out / 'images' / subset / image.name
        label_target = out / 'labels' / subset / (image.stem + '.txt')
        linked(image, image_target)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original['label'], label_target)
        manifest.append({**original, 'image': str(image_target), 'label': str(label_target),
                         'source_image': original['image'], 'source_label': original['label'],
                         'label_sha256': schema.sha(label_target), 'usage': 'reviewed_source'})
    model = YOLO(str(weights), task='detect')
    torch.set_num_threads(2)
    if list(model.names.values()) != schema.CLASSES:
        raise ValueError('Unexpected detector taxonomy')
    mined = []
    hard_images = []
    training = [r for r in manifest if r['split'] == 'train']
    priority_ids = {0, 5, 10, 13, 14}
    for index, row in enumerate(training):
        result = model.predict(row['image'], imgsz=640, rect=False, conf=.30, max_det=100,
                               device='cpu', verbose=False)[0]
        truth = [{'class_id': b[0], 'bbox': xyxy(b[1:])} for b in schema.read_labels(row['label'])]
        predictions = [{'class_id': int(b.cls.item()), 'confidence': float(b.conf.item()),
                         'bbox': b.xyxyn[0].tolist()} for b in result.boxes]
        matched, used = match(predictions, truth)
        misses = sum(j not in used and b['class_id'] in priority_ids for j, b in enumerate(truth))
        false = [p for p, correct in matched if not correct and p['class_id'] in priority_ids]
        hard_images.append((misses + len(false), row['id']))
        with Image.open(row['image']) as source_image:
            image = source_image.convert('RGB')
        width, height = image.size
        gt_pixels = [[b['bbox'][0] * width, b['bbox'][1] * height, b['bbox'][2] * width, b['bbox'][3] * height] for b in truth]
        for number, prediction in enumerate(false):
            if len(mined) >= maximum_negatives or prediction['confidence'] < .45:
                continue
            x1, y1, x2, y2 = prediction['bbox']
            dx, dy = .15 * (x2 - x1), .15 * (y2 - y1)
            crop = (max(0, math.floor((x1 - dx) * width)), max(0, math.floor((y1 - dy) * height)),
                    min(width, math.ceil((x2 + dx) * width)), min(height, math.ceil((y2 + dy) * height)))
            if crop[2] - crop[0] < 64 or crop[3] - crop[1] < 64 or intersects(crop, gt_pixels):
                continue
            key = f'negative_{row["sha256"][:24]}_{number}'
            target = out / 'images/train' / (key + '.jpg')
            label = out / 'labels/train' / (key + '.txt')
            image.crop(crop).save(target, quality=95)
            label.write_text('', encoding='utf-8')
            mined.append({'id': key, 'image': str(target), 'label': str(label), 'split': 'train',
                'sha256': schema.sha(target), 'label_sha256': schema.sha(label), 'derived_from': row['sha256'],
                'source_record_id': row['id'], 'source_image': row['source_image'],
                'source_reviewed_label_sha256': row['reviewed_label_sha256'], 'crop_xyxy': crop,
                'source_group': row['group'], 'usage': 'background_crop_from_complete_review',
                'mined_false_class': schema.CLASSES[prediction['class_id']],
                'original_prediction_confidence': prediction['confidence'],
                'local_human_review_created': False})
        if index % 100 == 0:
            print(f'Minando casos de entrenamiento: {index + 1}/{len(training)}; fondos={len(mined)}', flush=True)
    by_id = {r['id']: r for r in training}
    repetitions = []
    for rank, (difficulty, record_id) in enumerate(sorted(hard_images, reverse=True)[:100]):
        if not difficulty:
            continue
        source = by_id[record_id]
        image = Path(source['image'])
        key = 'hard_' + image.stem
        target = out / 'images/train' / (key + image.suffix)
        label = out / 'labels/train' / (key + '.txt')
        linked(image, target)
        shutil.copy2(source['label'], label)
        repetitions.append({**source, 'id': 'replay_' + record_id, 'image': str(target), 'label': str(label),
                            'usage': 'hard_scene_repetition', 'derived_from': source['sha256'],
                            'difficulty': difficulty, 'new_independent_scene': False})
    manifest += mined + repetitions
    schema.write_manifest(out / 'manifest.jsonl', manifest)
    (out / 'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images/train',
        'val': 'images/val', 'test': 'images/test', 'names': dict(enumerate(schema.CLASSES))}, sort_keys=False), encoding='utf-8')
    report = {'mode': 'reviewed_seed_experiment_with_background_mining', 'source_manifest_sha256': schema.sha(SOURCE),
              'baseline_sha256': schema.sha(weights), 'source_reviewed_images': len(selected),
              'source_splits': dict(Counter(r['split'] for r in selected)), 'negative_crops': len(mined),
              'hard_scene_repetitions': len(repetitions), 'training_samples': sum(r['split'] == 'train' for r in manifest),
              'source_training_only_for_mining': True, 'human_approvals_created': 0,
              'manifest_sha256': schema.sha(out / 'manifest.jsonl'), 'yaml_sha256': schema.sha(out / 'data.yaml'),
              'limitations': ['Experimental fine-tuning does not establish a fully validated release.',
                'Held-out source coverage is sparse for several classes and excludes fire extinguishers.',
                'The original 22 classes and all source split assignments are preserved.']}
    schema.save_json(out / 'preparation.json', report)
    return report


def train(data, output, weights=BASELINE, epochs=25):
    import torch
    from ultralytics import YOLO
    root = Path(data).resolve().parent
    prep = json.loads((root / 'preparation.json').read_text(encoding='utf-8'))
    if schema.sha(root / 'manifest.jsonl') != prep['manifest_sha256'] or schema.sha(data) != prep['yaml_sha256']:
        raise ValueError('Experimental detector data changed')
    for row in schema.read_manifest(root / 'manifest.jsonl'):
        if schema.sha(row['image']) != row['sha256'] or schema.sha(row['label']) != row['label_sha256']:
            raise ValueError('Experimental content changed')
    torch.set_num_threads(2)
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a new detector experiment directory')
    out.mkdir(parents=True)
    started = time.monotonic()
    model = YOLO(str(weights), task='detect')
    def progress(trainer):
        schema.save_json(out / 'status.json', {'status': 'training', 'epoch_completed': trainer.epoch + 1,
            'max_epochs': trainer.epochs, 'elapsed_seconds': time.monotonic() - started,
            'metrics': {k: float(v) for k, v in trainer.metrics.items()}, 'run_directory': str(trainer.save_dir)})
    model.add_callback('on_fit_epoch_end', progress)
    kwargs = dict(data=str(Path(data).resolve()), epochs=epochs, patience=6, imgsz=640,
        batch=2, freeze=10, device=0, workers=2, optimizer='AdamW', lr0=.00005, lrf=.10,
        warmup_epochs=1, seed=20261117, deterministic=False, amp=True, cache=False,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, degrees=0.0, translate=.03, scale=.15,
        perspective=0.0, fliplr=.5, flipud=0.0, hsv_h=.01, hsv_s=.20, hsv_v=.20,
        project=str(out), name='fit', exist_ok=False, save=True, plots=True)
    schema.save_json(out / 'protocol.json', {'data': prep, 'arguments': kwargs,
        'selection_split': 'val', 'test_used_for_training': False})
    schema.save_json(out / 'status.json', {'status': 'starting', 'pid': os.getpid()})
    try:
        model.train(**kwargs)
    except BaseException as exc:
        schema.save_json(out / 'status.json', {'status': 'failed', 'error': str(exc)})
        raise
    result = {'status': 'trained', 'best_weights': str(out / 'fit/weights/best.pt'),
              'elapsed_seconds': time.monotonic() - started, 'model_promoted': False}
    schema.save_json(out / 'status.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'train'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--epochs', type=int, default=25)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(args.output)
    else:
        if not args.data:
            parser.error('--data required')
        result = train(args.data, args.output, epochs=args.epochs)
    print(json.dumps(result, indent=2), flush=True)

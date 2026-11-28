"""Train and evaluate a small semantic model using original public priority masks.

Priorities: person, trash_can, stairs and door. Public source masks are never
replaced by model proposals; final test is not used for checkpoint selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from public_priority_segmentation import NAMES, ADE_IDS, fetch, sha, save_json


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def verify_dataset(data):
    root = Path(data).resolve().parent
    report = json.loads((root / 'preparation.json').read_text(encoding='utf-8'))
    config = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    from priority_inference import HIERARCHICAL_NAMES
    names = list(config['names'].values())
    if names not in (NAMES, HIERARCHICAL_NAMES) or Path(config['path']).resolve() != root:
        raise ValueError('Priority dataset class/path contract mismatch')
    if sha(root / 'manifest.jsonl') != report['manifest_sha256'] or sha(data) != report['dataset_yaml_sha256']:
        raise ValueError('Prepared public data changed')
    rows = read_rows(root / 'manifest.jsonl')
    seen = {}
    for row in rows:
        if row['annotation_origin'] != 'public_original_human_mask':
            raise ValueError('Automatic proposals cannot enter the public-reference dataset')
        if row['sha256'] in seen and seen[row['sha256']] != row['split']:
            raise ValueError('Exact image crosses partitions')
        seen[row['sha256']] = row['split']
        if sha(row['image']) != row['sha256'] or sha(row['mask']) != row['mask_sha256']:
            raise ValueError('Public training image or mask changed: ' + row['id'])
    for subset in ('train', 'val', 'test'):
        for name in names[1:]:
            if report['images_per_class'][subset].get(name, 0) == 0:
                raise ValueError('Missing priority class in ' + subset + ': ' + name)
    return root, rows, report


def make_seed(pretrained, output, names=NAMES):
    import torch
    from ultralytics import YOLO
    model = YOLO(str(pretrained), task='semantic')
    old_names = list(model.names.values())
    if len(old_names) != 150 or old_names[12] != 'person' or old_names[14] != 'door':
        raise ValueError('Expected the original 150-class ADE20K semantic checkpoint')
    head = model.model.model[-1]
    groups = ({1: [12], 2: [138], 3: [53, 59], 4: [14, 58]} if names == NAMES
              else {1: [12], 2: [138], 3: [53], 4: [59], 5: [14, 58]})
    foreground = set(i for values in groups.values() for i in values)
    groups[0] = [i for i in range(150) if i not in foreground]
    for branch in (head.classifier, head.aux_head):
        if branch is None:
            continue
        original = branch[-1]
        replacement = torch.nn.Conv2d(original.in_channels, len(names), 1,
                                      bias=original.bias is not None)
        with torch.no_grad():
            for target, indices in groups.items():
                replacement.weight[target].copy_(original.weight[indices].mean(0))
                if replacement.bias is not None:
                    replacement.bias[target].copy_(original.bias[indices].mean(0))
        branch[-1] = replacement
    head.nc = len(names)
    model.model.yaml['nc'] = len(names)
    model.model.names = dict(enumerate(names))
    model.save(str(output))
    save_json(Path(output).with_suffix('.provenance.json'), {
        'source': str(Path(pretrained).resolve()), 'source_sha256': sha(pretrained),
        'head_transfer_ade_zero_based_channels': groups, 'names': names,
        'background_initialization': 'mean of non-priority ADE class classifiers; subsequently trained on dense background labels',
        'seed_sha256': sha(output), 'trained_steps': 0,
    })
    return output


def train(data, experiment, pretrained, epochs=35, batch=24):
    strict_policy = ROOT / 'configs/verified_training_policy.json'
    if strict_policy.exists():
        policy = json.loads(strict_policy.read_text(encoding='utf-8'))
        if not policy.get('inherited_labels_allowed_without_verified_pixel_source', False):
            raise ValueError('Legacy priority training is disabled by the current source policy. Use training/verified_ade150.py or training/verified_trash_train.py with original verified masks.')
    import torch
    from ultralytics import YOLO
    root, rows, report = verify_dataset(data)
    names = list(yaml.safe_load(Path(data).read_text(encoding='utf-8'))['names'].values())
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; long CPU training was not started')
    torch.set_num_threads(4)
    out = Path(experiment).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seed = out / 'priority_seed.pt'
    if seed.exists() or (out / 'fit').exists():
        raise ValueError('Use a new experiment directory')
    make_seed(pretrained, seed, names)
    model = YOLO(str(seed), task='semantic')
    started = time.monotonic()
    status_path = out / 'status.json'

    def progress(trainer):
        current = {'status': 'training', 'epoch_completed': trainer.epoch + 1,
                   'max_epochs': trainer.epochs, 'elapsed_seconds': time.monotonic() - started,
                   'metrics': {k: float(v) for k, v in trainer.metrics.items()},
                   'run_directory': str(trainer.save_dir), 'train_images': report['images_by_split']['train'],
                   'updated_at': datetime.now(timezone.utc).isoformat()}
        save_json(status_path, current)
        print('PRIORITY_PROGRESS ' + json.dumps(current), flush=True)

    model.add_callback('on_fit_epoch_end', progress)
    def parallel_dice(trainer):
        from priority_loss import PrioritySemanticLoss
        trainer.model.criterion = PrioritySemanticLoss(trainer.model)
    model.add_callback('on_train_start', parallel_dice)
    arguments = dict(data=str(Path(data).resolve()), epochs=epochs, patience=8, imgsz=640,
        batch=batch, device=0, workers=4, optimizer='AdamW', lr0=.00015, lrf=.10,
        warmup_epochs=1.0, weight_decay=.0005, seed=20261117, deterministic=False,
        amp=True, cache=False, mosaic=0.0, mixup=0.0, copy_paste=0.0,
        degrees=0.0, translate=.03, scale=.15, perspective=0.0, fliplr=.5, flipud=0.0,
        hsv_h=.01, hsv_s=.20, hsv_v=.20, cls_pw=.5,
        project=str(out), name='fit', exist_ok=False, plots=True, save=True)
    save_json(out / 'protocol.json', {'task': 'semantic', 'classes': names, 'arguments': arguments,
        'public_preparation': report, 'test_used_for_training_or_selection': False,
        'loss_implementation': 'Cross entropy + same Dice formula using dense parallel reductions; numerical/gradient parity tested',
        'pretrained_sha256': sha(pretrained), 'limitations': report['limitations']})
    save_json(status_path, {'status': 'starting', 'pid': os.getpid(), 'max_epochs': epochs})
    try:
        model.train(**arguments)
    except BaseException as exc:
        save_json(status_path, {'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                              'error': str(exc), 'elapsed_seconds': time.monotonic() - started})
        raise
    result = {'status': 'trained', 'best_weights': str(out / 'fit/weights/best.pt'),
              'last_weights': str(out / 'fit/weights/last.pt'), 'elapsed_seconds': time.monotonic() - started,
              'test_evaluated': False, 'phone_validated': False}
    save_json(status_path, result)
    return result


def confusion_metrics(matrix):
    tp = np.diag(matrix).astype(float)
    predicted, truth = matrix.sum(1), matrix.sum(0)
    union = predicted + truth - tp
    classes = {}
    for index, name in enumerate(NAMES):
        classes[name] = {'iou': float(tp[index] / union[index]) if union[index] else None,
                         'precision': float(tp[index] / predicted[index]) if predicted[index] else None,
                         'recall': float(tp[index] / truth[index]) if truth[index] else None,
                         'ground_truth_pixels': int(truth[index]), 'predicted_pixels': int(predicted[index])}
    values = [classes[name]['iou'] for name in NAMES[1:] if classes[name]['iou'] is not None]
    return {'classes': classes, 'priority_miou': float(np.mean(values)) if values else None,
            'pixel_accuracy': float(tp.sum() / matrix.sum()) if matrix.sum() else None,
            'matrix_predicted_rows_true_columns': matrix.tolist()}


def evaluate(weights, data, output, split='val', limit=0, save_previews=20, device=None):
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from PIL import ImageDraw
    root, rows, prep = verify_dataset(data)
    selected = [r for r in rows if r['split'] == split]
    if limit:
        selected = selected[:limit]
    if not selected:
        raise ValueError('No evaluation images')
    out = Path(output)
    if out.exists():
        raise ValueError('Use a new evaluation directory')
    out.mkdir(parents=True)
    from priority_inference import PriorityPredictor, model_sha
    predictor = PriorityPredictor(weights, device=device)
    names = predictor.names
    matrix = np.zeros((len(NAMES), len(NAMES)), dtype=np.int64)
    per_source = {}
    times = []
    colors = np.array([[45, 45, 45], [235, 60, 80], [0, 210, 220], [255, 150, 0], [145, 100, 245]], dtype=np.uint8)
    image_records = []
    with torch.inference_mode():
        for index, row in enumerate(selected):
            with Image.open(row['image']) as source:
                rgb = np.array(source.convert('RGB'))
            prediction, confidence, elapsed = predictor.predict(rgb)
            times.append(elapsed)
            with Image.open(row['mask']) as source:
                truth = np.array(source)
            valid = truth != 255
            counts = np.bincount((prediction[valid].astype(np.int64) * len(NAMES) + truth[valid]).ravel(),
                                 minlength=len(NAMES) ** 2).reshape(len(NAMES), len(NAMES))
            matrix += counts
            per_source.setdefault(row['source'], np.zeros_like(matrix))
            per_source[row['source']] += counts
            image_records.append({'id': row['id'], 'sha256': row['sha256'], 'mask_sha256': row['mask_sha256'],
                                  'metrics': confusion_metrics(counts)})
            if index < save_previews:
                truth_rgb = colors[np.minimum(truth, len(NAMES) - 1)]
                truth_rgb[truth == 255] = [150, 150, 150]
                panels = [Image.fromarray(rgb), Image.blend(Image.fromarray(rgb), Image.fromarray(truth_rgb), .45),
                          Image.blend(Image.fromarray(rgb), Image.fromarray(colors[prediction]), .45)]
                sheet = Image.new('RGB', (1200, 330), 'white')
                draw = ImageDraw.Draw(sheet)
                for j, (title, panel) in enumerate(zip(['Original', 'Mascara publica', 'Prediccion'], panels)):
                    panel.thumbnail((396, 300))
                    sheet.paste(panel, (j * 400, 28))
                    draw.text((j * 400 + 5, 5), title, fill='black')
                sheet.save(out / (row['id'] + '.jpg'), quality=92)
            if index % 100 == 0:
                print(f'Evaluacion {Path(weights).stem}: {index + 1}/{len(selected)}', flush=True)
    report = {**confusion_metrics(matrix), 'images': len(selected), 'split': split, 'partial_subset': bool(limit),
              'checkpoint': str(Path(weights).resolve()), 'checkpoint_sha256': model_sha(weights),
              'taxonomy': names, 'target_classes': NAMES, 'public_ground_truth': True,
              'native_class_reduction': 'max logit per target group at native stride before interpolation',
              'imgsz': 640,
              'device': predictor.device,
              'per_source': {key: confusion_metrics(value) for key, value in per_source.items()},
              'inference_ms_mean': float(np.mean(times)), 'inference_ms_p95': float(np.percentile(times, 95)),
              'latency_scope': 'desktop model and upsampling; excludes decoding and phone transfer',
              'same_image_sha256': [r['sha256'] for r in selected], 'campus_validated': False}
    report['dense_reference_priority_miou'] = report['per_source'].get('ADE20K', {}).get('priority_miou')
    report['partial_annotation_note'] = ('Trans10K-v2 evaluates only annotated door pixels. '
        'Pixels outside that mask are not annotated for the four-class task and do not establish precision. '
        'Use the dense ADE20K source for the four-class headline metric and checkpoint comparison.')
    save_json(out / 'metrics.json', report)
    (out / 'per_image.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in image_records), encoding='utf-8')
    print(json.dumps({'priority_miou': report['priority_miou'], 'images': len(selected),
                      'classes': report['classes']}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'evaluate'])
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/priority4_public_v2/dataset.yaml')
    parser.add_argument('--experiment', type=Path, default=ROOT / 'training/semantic_runs/priority4_public_n_v1')
    parser.add_argument('--pretrained', type=Path, default=ROOT / 'models/semantic_preparation/yolo26n-sem-ade20k.pt')
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--final-test', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    if args.command == 'train':
        train(args.data, args.experiment, args.pretrained, args.epochs, args.batch)
    else:
        if not args.weights or not args.output:
            parser.error('--weights and --output required')
        if args.split == 'test' and not args.final_test:
            parser.error('Use --final-test only after validation selection')
        evaluate(args.weights, args.data, args.output, args.split, args.limit, device=args.device)


if __name__ == '__main__':
    main()

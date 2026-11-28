"""Train exactly four foreground logits against verified original human masks.

Background is four negative binary targets, never a fifth network output.
This intentionally bypasses the stock mutually-exclusive semantic trainer.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.four_class_eval import evaluate_model
from scripts.four_class_data import FourClassSegmentationDataset, verify_dataset
from training.four_class_model import (NAMES, build_model, file_sha256,
                                      foreground_loss, protect_batch_norm_stats, set_trainable)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def worker_init(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)
    cv2.setNumThreads(0)


def parameter_groups(model, phase, head_lr, neck_lr, weight_decay):
    """Keep final classifiers faster without the historical warmup-bias shock."""
    classifier_ids = {id(p) for branch in (model.model[-1].classifier, model.model[-1].aux_head)
                      for p in branch[-1].parameters()}
    groups = []
    for is_head in (False, True):
        for decay in (False, True):
            params = [p for p in model.parameters() if p.requires_grad
                      and (id(p) in classifier_ids) == is_head and (p.ndim > 1) == decay]
            if params:
                rate = head_lr if is_head else neck_lr
                groups.append({'params': params, 'lr': rate, 'base_lr': rate,
                               'weight_decay': weight_decay if decay else 0.0,
                               'name': ('final' if is_head else 'neck') + ('_weight' if decay else '_bias_norm')})
    if not groups:
        raise ValueError('No trainable parameters for phase ' + phase)
    return groups


def learning_rate_multiplier(epoch, step, steps, epochs, head_epochs):
    # Each new optimizer starts from zero, including biases; no hidden 0.1 LR.
    first = epoch == 0 or epoch == head_epochs
    warmup = min(1.0, (step + 1) / min(100, steps)) if first else 1.0
    if epoch < head_epochs:
        return warmup
    progress = ((epoch - head_epochs) + step / steps) / max(1, epochs - head_epochs)
    return warmup * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))


def train(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory to preserve prior checkpoints: ' + str(output))
    if args.epochs <= args.head_epochs or args.head_epochs < 1:
        raise ValueError('Require at least one final-head epoch followed by neck fine-tuning')
    if args.batch < 1 or args.workers < 0 or args.imgsz % 32:
        raise ValueError('Invalid batch, workers or resolution')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this dedicated training run')
    output.mkdir(parents=True)
    (output / 'weights').mkdir()
    started = time.perf_counter()
    write_json(output / 'status.json', {'state': 'verifying_original_human_data', 'output_channels': 4})
    print('Verifying complete source archive, parent photographs and derived four-class masks...', flush=True)
    data_root, records, preparation = verify_dataset(args.data)
    train_rows = [r for r in records if r['split'] == 'train']
    val_rows = [r for r in records if r['split'] == 'val']
    if len(train_rows) != 20119 or len(val_rows) != 577:
        raise ValueError('Unexpected train/validation partitions')
    if file_sha256(data_root / 'manifest.jsonl') != preparation['manifest_sha256']:
        raise ValueError('Dataset changed after verification')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda:0')
    model = protect_batch_norm_stats(build_model(args.pretrained)).to(device)
    config = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'task': 'original_human_four_class_sigmoid_segmentation',
        'class_names': NAMES, 'output_channels': 4, 'activation': 'sigmoid', 'background': 'implicit',
        'mask_encoding': {'background': 0, 'person': 1, 'trash_can': 2, 'stairs': 3, 'door': 4, 'unknown': 255},
        'pretrained_path': str(args.pretrained.resolve()), 'pretrained_sha256': file_sha256(args.pretrained),
        'data': str(args.data.resolve()), 'data_manifest_sha256': preparation['manifest_sha256'],
        'data_preparation_sha256': file_sha256(data_root / 'preparation.json'),
        'policy_sha256': preparation['policy_sha256'],
        'source_archive_sha256': preparation['source_archive_sha256'],
        'data_verification': 'Complete official ZIP photographs/masks and all derived mask pixels checked before training',
        'train_images': len(train_rows), 'validation_images': len(val_rows),
        'train_background_only_images': preparation['training_images_with_no_priority_class'],
        'automatic_targets_used': 0, 'teacher_targets_used': 0, 'campus_images_used': 0,
        'test_used_for_training_or_selection': False,
        'epochs': args.epochs, 'head_epochs': args.head_epochs,
        'head_warmup_lr': args.warmup_lr, 'final_head_lr': args.head_lr, 'neck_lr': args.neck_lr,
        'freeze_before': args.freeze_before, 'optimizer': 'AdamW', 'weight_decay': args.weight_decay,
        'scheduler': '100-step zero-start warmup at each phase; cosine neck phase to 0.1x',
        'batch': args.batch, 'imgsz': args.imgsz, 'seed': args.seed, 'workers': args.workers,
        'train_sampling': 'Every original training image once per epoch, shuffled; all negatives retained',
        'augmentation': 'Horizontal flip p=0.5; RGB OpenCV letterbox114; nearest mask with ignore255 padding',
        'loss': 'Dense unweighted sigmoid BCE + four-class Dice + 0.4 auxiliary BCE; ignore255 contributes zero',
        'batch_norm_statistics': 'Frozen at pretrained values in both phases',
        'selection': 'Highest four-foreground-class mIoU on 577 val images, original coordinates, threshold>=0.5',
        'torch': str(torch.__version__), 'numpy': str(np.__version__),
        'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(device),
    }
    write_json(output / 'config.json', config)
    dataset = FourClassSegmentationDataset(train_rows, image_size=args.imgsz, augment=True, include_dense_targets=False)
    generator = torch.Generator().manual_seed(args.seed)
    options = dict(batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True,
                   drop_last=False, worker_init_fn=worker_init, generator=generator)
    if args.workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(dataset, **options)
    scaler = torch.amp.GradScaler('cuda')
    history, best, best_epoch, optimizer, previous_phase = [], -1.0, None, None, None
    print(json.dumps({'state': 'data_verified', 'images': len(dataset), 'validation': len(val_rows),
                      'classes': NAMES, 'output_channels': 4, 'source': config['pretrained_path']}) , flush=True)
    # This is an actual four-output initialization baseline, not a 150-class result relabelled as trained.
    baseline = evaluate_model(model, val_rows, device, args.imgsz, args.batch)
    write_json(output / 'initialization_validation.json', baseline)
    print('Initialization four-class mIoU: %.4f' % baseline['priority4_miou'], flush=True)
    for epoch in range(args.epochs):
        phase = 'head' if epoch < args.head_epochs else 'neck'
        if phase != previous_phase:
            set_trainable(model, phase, args.freeze_before)
            optimizer = torch.optim.AdamW(parameter_groups(
                model, phase, args.warmup_lr if phase == 'head' else args.head_lr,
                args.neck_lr, args.weight_decay), betas=(.9, .999))
            previous_phase = phase
            print(json.dumps({'phase': phase, 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                              'groups': [{k: v for k, v in group.items() if k != 'params'} for group in optimizer.param_groups]}), flush=True)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        ep_started, last_update = time.perf_counter(), 0.0
        totals, seen = {}, 0
        for step, item in enumerate(loader):
            multiplier = learning_rate_multiplier(epoch, step, len(loader), args.epochs, args.head_epochs)
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr'] * multiplier
            images = item['image'].to(device, non_blocking=True)
            mask = item['mask'].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                predictions = model(images)
                loss, losses = foreground_loss(predictions, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at epoch {epoch+1}, batch {step+1}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=10)
            scaler.step(optimizer)
            scaler.update()
            batch_seen = int(images.shape[0])
            seen += batch_seen
            for name, value in losses.items():
                if name != 'valid_pixels':
                    totals[name] = totals.get(name, 0.0) + float(value) * batch_seen
            now = time.perf_counter()
            if now - last_update >= 30 or step + 1 == len(loader):
                elapsed = now - ep_started
                status = {'state': 'training', 'epoch': epoch + 1, 'epochs': args.epochs, 'phase': phase,
                          'batch': step + 1, 'batches': len(loader), 'images_seen': seen,
                          'train_images': len(dataset), 'loss': totals['total_loss'] / seen,
                          'epoch_elapsed_seconds': elapsed, 'epoch_remaining_seconds': elapsed * (len(dataset) - seen) / seen,
                          'best_miou': best if best >= 0 else None, 'best_epoch': best_epoch,
                          'gpu_peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9}
                write_json(output / 'status.json', status)
                print(json.dumps(status), flush=True)
                last_update = now
        if seen != len(dataset):
            raise RuntimeError('An epoch omitted original training images')
        write_json(output / 'status.json', {'state': 'validating', 'epoch': epoch + 1, 'best_miou': best})
        metrics = evaluate_model(model, val_rows, device, args.imgsz, args.batch)
        record = {'epoch': epoch + 1, 'phase': phase, 'train_images_seen': seen,
                  'train_losses': {k: v / seen for k, v in totals.items()},
                  'validation': metrics, 'epoch_seconds': time.perf_counter() - ep_started,
                  'gpu_peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9}
        history.append(record)
        improved = metrics['priority4_miou'] > best
        if improved:
            best, best_epoch = metrics['priority4_miou'], epoch + 1
        # Plain state_dict checkpoints are loadable with weights_only=True.
        checkpoint = {'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      'pretrained_path': config['pretrained_path'], 'pretrained_sha256': config['pretrained_sha256'],
                      'class_names': list(NAMES), 'output_channels': 4, 'background': 'implicit', 'activation': 'sigmoid',
                      'epoch': epoch + 1, 'imgsz': args.imgsz, 'data_manifest_sha256': config['data_manifest_sha256'],
                      'validation': metrics, 'config': config}
        if improved:
            torch.save(checkpoint, output / 'weights/best.pt')
        checkpoint.update(optimizer_state_dict=optimizer.state_dict(), scaler_state_dict=scaler.state_dict(),
                          best_miou=best, best_epoch=best_epoch, history=history)
        temporary = output / 'weights/last.tmp.pt'
        torch.save(checkpoint, temporary)
        os.replace(temporary, output / 'weights/last.pt')
        del checkpoint
        write_json(output / 'history.json', history)
        print(json.dumps({'state': 'epoch_complete', 'epoch': epoch + 1, 'miou': metrics['priority4_miou'],
                          'ious': {name: metrics['classes'][name]['iou'] for name in NAMES},
                          'best_miou': best, 'best_epoch': best_epoch, 'epoch_seconds': record['epoch_seconds']}), flush=True)
    result = {'state': 'completed', 'epochs_completed': len(history), 'best_epoch': best_epoch,
              'best_validation_miou': best, 'initialization_miou': baseline['priority4_miou'],
              'output_channels': 4, 'class_names': list(NAMES), 'background': 'implicit',
              'elapsed_seconds': time.perf_counter() - started,
              'best_checkpoint': str(output / 'weights/best.pt'),
              'best_checkpoint_sha256': file_sha256(output / 'weights/best.pt'),
              'last_checkpoint_sha256': file_sha256(output / 'weights/last.pt'),
              'data_manifest_sha256': config['data_manifest_sha256'],
              'test_used_for_training_or_selection': False,
              'android_integrated': False}
    write_json(output / 'result.json', result)
    write_json(output / 'status.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT / 'datasets/verified_priority4_sigmoid_v1/dataset.yaml')
    p.add_argument('--pretrained', type=Path, default=ROOT / 'models/semantic_preparation/yolo26x-sem-ade20k.pt')
    p.add_argument('--output', type=Path, default=ROOT / 'training/semantic_runs/priority4_x_sigmoid_v1')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--head-epochs', type=int, default=1)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--warmup-lr', type=float, default=1e-3)
    p.add_argument('--head-lr', type=float, default=1e-4)
    p.add_argument('--neck-lr', type=float, default=1e-5)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--freeze-before', type=int, default=10)
    p.add_argument('--seed', type=int, default=20261119)
    return p


if __name__ == '__main__':
    arguments = parser().parse_args()
    output_existed_before_launch = arguments.output.exists()
    try:
        train(arguments)
    except Exception as error:
        if not output_existed_before_launch and arguments.output.exists():
            write_json(arguments.output / 'failure.json', {'state': 'failed', 'error': str(error), 'traceback': traceback.format_exc()})
        raise

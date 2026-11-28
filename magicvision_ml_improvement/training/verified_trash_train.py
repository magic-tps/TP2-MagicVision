"""Train a bin specialist solely from exhaustive original human annotations."""
from copy import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.semantic import SemanticSegmentationTrainer, SemanticSegmentationValidator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from public_priority_segmentation import sha, save_json
from verified_data import POLICY, read
from verified_trash_dataset import verify_dataset

NAMES = ['not_trash_can', 'trash_can']


class TrashValidator(SemanticSegmentationValidator):
    def get_stats(self):
        stats = super().get_stats()
        matrix = self.metrics.matrix
        if matrix is not None:
            m = matrix.detach().cpu().numpy()
            tp = float(m[1, 1])
            union = float(m[1].sum() + m[:, 1].sum() - tp)
            score = tp / union if union else 0.0
            stats['metrics/trash_iou'] = score
            stats['fitness'] = score
        return stats


class TrashTrainer(SemanticSegmentationTrainer):
    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        return super().get_dataloader(dataset_path, batch_size=min(batch_size, 4) if mode == 'val' else batch_size,
                                      rank=rank, mode=mode)

    def get_validator(self):
        return TrashValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


def make_seed(pretrained, output):
    source = read(ROOT / 'configs/priority4_consensus_v1.json')['secondary']
    if sha(pretrained) != source['sha256']:
        raise ValueError('Only the pinned original ADE150 source checkpoint is allowed')
    model = YOLO(str(pretrained), task='semantic')
    if len(model.names) != 150:
        raise ValueError('Expected the original ADE150 semantic head')
    head = model.model.model[-1]
    for branch in (head.classifier, head.aux_head):
        if branch is None:
            continue
        old = branch[-1]
        layer = torch.nn.Conv2d(old.in_channels, 2, 1, bias=old.bias is not None)
        background = [i for i in range(150) if i != 138]
        with torch.no_grad():
            layer.weight[0].copy_(old.weight[background].mean(0))
            layer.weight[1].copy_(old.weight[138])
            if layer.bias is not None:
                layer.bias[0].copy_(old.bias[background].mean(0))
                layer.bias[1].copy_(old.bias[138])
        branch[-1] = layer
    head.nc = 2
    model.model.yaml['nc'] = 2
    model.model.names = dict(enumerate(NAMES))
    model.save(str(output))


def train(data, output, epochs=18, batch=16, after_status=None):
    _, records, preparation = verify_dataset(data)
    if after_status:
        while True:
            state = read(after_status)
            if state['status'] == 'trained':
                break
            if state['status'] in {'failed', 'interrupted'}:
                raise ValueError('Previous GPU job did not complete; specialist was not started')
            save_json(ROOT / 'reports/verified_trash_queue.json', {'status': 'waiting_for_gpu',
                'data_verified': True, 'automatic_training_targets': 0,
                'previous_epoch': state.get('epoch_completed'), 'previous_status': state['status']})
            time.sleep(5)
    # Verify again after the queue so changes cannot enter training while waiting.
    _, records, preparation = verify_dataset(data)
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    pretrained = ROOT / 'models/semantic_preparation/yolo26s-sem-ade20k.pt'
    seed = out / 'seed.pt'
    make_seed(pretrained, seed)
    model = YOLO(str(seed), task='semantic')
    started = time.monotonic()
    def loss(trainer):
        from priority_loss import PrioritySemanticLoss
        trainer.model.criterion = PrioritySemanticLoss(trainer.model)
    def progress(trainer):
        save_json(out / 'status.json', {'status': 'training', 'epoch_completed': trainer.epoch + 1,
            'max_epochs': epochs, 'elapsed_seconds': time.monotonic() - started,
            'metrics': {k: float(v) for k, v in trainer.metrics.items()},
            'automatic_masks_used': 0, 'teacher_targets_used': 0,
            'updated_at': datetime.now(timezone.utc).isoformat()})
    model.add_callback('on_train_start', loss)
    model.add_callback('on_fit_epoch_end', progress)
    arguments = dict(data=str(Path(data).resolve()), epochs=epochs, patience=5,
        batch=batch, imgsz=768, device=0, workers=4, optimizer='AdamW',
        lr0=.00005, lrf=.1, warmup_epochs=1, warmup_bias_lr=0.0, weight_decay=.0001, freeze=10,
        amp=True, seed=20261118, deterministic=False, cache=False,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, degrees=0.0,
        translate=.03, scale=.15, perspective=0.0, fliplr=.5, flipud=0.0,
        hsv_h=.01, hsv_s=.15, hsv_v=.15, cls_pw=0.0,
        project=str(out), name='fit', exist_ok=False, plots=True, save=True)
    save_json(out / 'protocol.json', {'data_preparation': preparation, 'arguments': arguments,
        'source_policy_sha256': sha(POLICY), 'pretrained_sha256': sha(pretrained),
        'automatic_training_targets': 0, 'assistant_training_targets': 0,
        'campus_training_images': 0, 'selection_metric': 'foreground trash-can IoU on original validation photos',
        'test_used_for_selection': False, 'loss': 'Cross entropy + Dice; no inverse-frequency class weighting',
        'full_map_validation_batch': 4})
    save_json(out / 'status.json', {'status': 'starting', 'pid': os.getpid()})
    try:
        model.train(trainer=TrashTrainer, **arguments)
    except BaseException as exc:
        save_json(out / 'status.json', {'status': 'failed', 'error': str(exc)})
        raise
    result = {'status': 'trained', 'best_weights': str(out / 'fit/weights/best.pt'),
              'elapsed_seconds': time.monotonic() - started, 'automatic_training_targets': 0,
              'test_used_for_selection': False, 'deployed': False, 'phone_validated': False}
    save_json(out / 'status.json', result)
    save_json(ROOT / 'reports/verified_trash_queue.json', {'status': 'completed', 'output': str(out)})
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/verified_trash_train_v1/dataset.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'training/semantic_runs/verified_trash_s_v1')
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--after-status', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        _, _, report = verify_dataset(args.data)
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(train(args.data, args.output, args.epochs, args.batch, args.after_status), indent=2))

"""Conservative ADE150 fine-tuning on original verified human masks only."""
from __future__ import annotations
import argparse
from copy import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.semantic import SemanticSegmentationTrainer, SemanticSegmentationValidator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from verified_data import verify_dataset, POLICY, ADE_SHA
from public_priority_segmentation import ADE_IDS, sha, save_json
from priority_semantic import confusion_metrics


def fold_ade_confusion(matrix):
    if matrix.shape != (150, 150):
        raise ValueError('Expected original ADE150 confusion matrix')
    lut = np.zeros(150, dtype=np.int64)
    for original, target in ADE_IDS.items():
        lut[original - 1] = target
    folded = np.zeros((5, 5), dtype=np.int64)
    np.add.at(folded, (lut[:, None], lut[None, :]), matrix.astype(np.int64))
    return confusion_metrics(folded.T)


class PriorityValidator(SemanticSegmentationValidator):
    def get_stats(self):
        stats = super().get_stats()
        if self.metrics.matrix is not None:
            score = fold_ade_confusion(self.metrics.matrix.detach().cpu().numpy())
            stats['metrics/priority_mIoU'] = score['priority_miou']
            stats['fitness'] = score['priority_miou']
        return stats


class VerifiedTrainer(SemanticSegmentationTrainer):
    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        return super().get_dataloader(dataset_path, batch_size=min(batch_size, 2) if mode == 'val' else batch_size,
                                      rank=rank, mode=mode)

    def get_validator(self):
        return PriorityValidator(self.test_loader, save_dir=self.save_dir,
                                 args=copy(self.args), _callbacks=self.callbacks)


def train(data, output, pretrained, epochs=12, batch=12, loss='points'):
    _, records, prep = verify_dataset(data)
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; long CPU training not started')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    original_source = json.loads((ROOT / 'configs/priority4_consensus_v1.json').read_text(encoding='utf-8'))['secondary']
    if sha(pretrained) != original_source['sha256']:
        raise ValueError('Only the pinned original ADE150 pretrained checkpoint is allowed in this experiment')
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh verified experiment directory')
    out.mkdir(parents=True)
    model = YOLO(str(pretrained), task='semantic')
    if len(model.names) != 150 or model.names[12] != 'person' or model.names[14] != 'door':
        raise ValueError('Expected the original 150-class ADE checkpoint')
    started = time.monotonic()
    def criterion(trainer):
        if loss == 'points':
            from verified_point_loss import VerifiedPointLoss
            trainer.model.criterion = VerifiedPointLoss(trainer.model)
        else:
            from priority_loss import PrioritySemanticLoss
            trainer.model.criterion = PrioritySemanticLoss(trainer.model)
    def progress(trainer):
        save_json(out / 'status.json', {'status': 'training', 'epoch_completed': trainer.epoch + 1,
            'max_epochs': epochs, 'elapsed_seconds': time.monotonic() - started,
            'metrics': {k: float(v) for k, v in trainer.metrics.items()},
            'automatic_masks_used': 0, 'campus_masks_used': 0,
            'updated_at': datetime.now(timezone.utc).isoformat()})
    model.add_callback('on_train_start', criterion)
    model.add_callback('on_fit_epoch_end', progress)
    arguments = dict(data=str(Path(data).resolve()), epochs=epochs, patience=4,
        batch=batch, imgsz=640, device=0, workers=4, optimizer='AdamW',
        lr0=.00001, lrf=.1, warmup_epochs=1, warmup_bias_lr=0.0, weight_decay=.0001, freeze=10,
        amp=True, seed=20261118, deterministic=False, cache=False,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, degrees=0.0,
        translate=.02, scale=.10, perspective=0.0, fliplr=.5, flipud=0.0,
        hsv_h=.01, hsv_s=.15, hsv_v=.15, cls_pw=.25,
        project=str(out), name='fit', exist_ok=False, plots=False, save=True, save_period=3)
    save_json(out / 'protocol.json', {'source_policy_sha256': sha(POLICY),
        'data_preparation': prep, 'arguments': arguments, 'pretrained_sha256': sha(pretrained),
        'original_head_classes_preserved': 150, 'automatic_labels_used': 0,
        'full_map_validation_batch': 2,
        'assistant_labels_used': 0, 'test_used_for_checkpoint_selection': False,
        'selection': 'four-priority grouped pixel mIoU on validation; full ADE150 supervised training',
        'hypothesis': 'Preserve pretrained class diversity instead of reinitializing a merged background head.',
        'loss': ('Human-label-stratified point supervision, inverse sampling weighted CE and approximate Dice; full-map validation'
                 if loss == 'points' else 'Cross entropy + Dice, numerically equivalent efficient reductions'),
        'loss_implementation_sha256': sha(ROOT / 'training' / ('verified_point_loss.py' if loss == 'points' else 'priority_loss.py')),
        'method_references': ['https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/modeling/criterion.py',
                              'https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.html']})
    save_json(out / 'status.json', {'status': 'starting', 'pid': os.getpid(), 'verified_images': len(records)})
    try:
        model.train(trainer=VerifiedTrainer, **arguments)
    except BaseException as exc:
        save_json(out / 'status.json', {'status': 'failed', 'error': str(exc),
                                      'elapsed_seconds': time.monotonic() - started})
        raise
    result = {'status': 'trained', 'best_weights': str(out / 'fit/weights/best.pt'),
              'elapsed_seconds': time.monotonic() - started, 'automatic_labels_used': 0,
              'campus_masks_used': 0, 'deployed': False, 'phone_validated': False}
    save_json(out / 'status.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/verified_ade150_v1/dataset.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'training/semantic_runs/verified_ade150_s_v3')
    parser.add_argument('--pretrained', type=Path, default=ROOT / 'models/semantic_preparation/yolo26s-sem-ade20k.pt')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--loss', choices=['dense', 'points'], default='points')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        _, _, report = verify_dataset(args.data)
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(train(args.data, args.output, args.pretrained, args.epochs, args.batch, args.loss), indent=2))

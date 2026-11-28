"""Fine-tune a genuine four-class detector using verified human instance GT.

Class annotation coverage is explicit for every photograph. Unknown class
negatives do not enter BCE or validation AP. Mosaic/mixing is disabled so
per-image coverage remains well-defined. CLI checks run exclusively on CPU.
"""
from __future__ import annotations

import argparse
from copy import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.torch_utils import unwrap_model

from training.four_class_detector_model import (
    DEFAULT_PRETRAINED, SOURCE_SHA256, NAMES, AppDetectorOutput, attach_coverage_loss,
    build_detector, classifier_layers, detector_parameter_groups, freeze_batch_norm_stats,
    set_detector_trainable, sha256,
)


DEFAULT_DATA = ROOT / 'datasets/verified_detection4_v1/dataset.yaml'


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def verify_detection_data(path):
    # The data helper owns source eligibility, policies, box provenance, exact
    # file checks and partitions. No semantic-component boxes are invented here.
    from scripts.four_class_detector_data import verify_dataset

    root, rows, preparation = verify_dataset(path)
    coverage = {}
    validation_coverage = set()
    for row in rows:
        classes = row.get('exhaustive_classes')
        if not isinstance(classes, list) or len(set(classes)) != len(classes) or any(type(index) is not int or index not in range(4) for index in classes):
            raise ValueError('Every detection photograph requires explicit exhaustive_classes IDs0..3')
        key = str(Path(row['image']).resolve())
        value = tuple(index in classes for index in range(4))
        if key in coverage and coverage[key] != value:
            raise ValueError('Conflicting class coverage for one photograph')
        coverage[key] = value
        if row['split'] == 'val':
            validation_coverage.update(classes)
    if validation_coverage != set(range(4)):
        raise ValueError('Validation requires exhaustively annotated support for every output class')
    return root, rows, preparation, coverage


def add_coverage(batch, coverage_by_image):
    try:
        values = [coverage_by_image[str(Path(path).resolve())] for path in batch['im_file']]
    except KeyError as error:
        raise ValueError('Batch photograph is absent from the verified annotation coverage manifest') from error
    batch['class_coverage'] = torch.tensor(values, dtype=torch.bool, device=batch['img'].device)
    return batch


class CoverageValidator(DetectionValidator):
    """AP uses only image/classes with exhaustive original human annotation."""
    coverage_by_image = None

    def preprocess(self, batch):
        return add_coverage(super().preprocess(batch), self.coverage_by_image)

    def update_metrics(self, predictions, batch):
        coverage = batch['class_coverage']
        filtered = []
        for index, prediction in enumerate(predictions):
            keep = coverage[index, prediction['cls'].long()]
            filtered.append({name: value[keep] for name, value in prediction.items()})
        labels = batch['cls'].reshape(-1).long()
        keep_gt = coverage[batch['batch_idx'].long(), labels]
        selected_batch = dict(batch)
        for name in ('cls', 'bboxes', 'batch_idx'):
            selected_batch[name] = batch[name][keep_gt]
        return super().update_metrics(filtered, selected_batch)

    def get_stats(self):
        stats = super().get_stats()
        indices = np.asarray(self.metrics.box.ap_class_index)
        ap50, ap = [], []
        for index in range(4):
            position = np.flatnonzero(indices == index)
            ap50.append(float(self.metrics.box.ap50[position[0]]) if len(position) else 0.)
            ap.append(float(self.metrics.box.ap[position[0]]) if len(position) else 0.)
        stats.update({'metrics/mAP50(B)': float(np.mean(ap50)),
                      'metrics/mAP50-95(B)': float(np.mean(ap)), 'fitness': float(np.mean(ap))})
        return stats


class FourClassDetectorTrainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.verified_root, self.verified_rows, self.verified_preparation, self.coverage_by_image = verify_detection_data(self.args.data)

    def get_model(self, cfg=None, weights=None, verbose=True):
        # Do not reconstruct Detect(nc4): that changes its hidden widths and
        # prevents exact transfer of the original class features and box paths.
        return build_detector(self.args.model)

    def build_optimizer(self, model, name='AdamW', lr=1e-4, momentum=.9, decay=1e-4, iterations=1e5):
        model = unwrap_model(model)
        set_detector_trainable(model, freeze_before=10)
        attach_coverage_loss(model)
        groups = detector_parameter_groups(model, head_lr=lr, neck_lr=lr / 10, weight_decay=decay)
        return torch.optim.AdamW(groups, betas=(momentum, .999))

    def _model_train(self):
        super()._model_train()
        freeze_batch_norm_stats(self.model)

    def preprocess_batch(self, batch):
        return add_coverage(super().preprocess_batch(batch), self.coverage_by_image)

    def get_validator(self):
        validator = CoverageValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)
        validator.coverage_by_image = self.coverage_by_image
        return validator

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        return super().get_dataloader(dataset_path, batch_size=min(batch_size, 8) if mode == 'val' else batch_size,
                                      rank=rank, mode=mode)


def model_check(pretrained=DEFAULT_PRETRAINED):
    torch.set_num_threads(2)
    model = build_detector(pretrained).eval()
    with torch.inference_mode():
        output = AppDetectorOutput(model)(torch.zeros(1, 3, 128, 128))
    if tuple(output.shape) != (1, 300, 6) or not bool(((output[..., 5] >= 0) & (output[..., 5] < 4)).all()):
        raise ValueError('Four-class app output contract failed')
    return {'state': 'checked_cpu_only', 'training_started': False, 'source_sha256': sha256(pretrained),
            'class_names': list(NAMES), 'class_count': 4, 'end2end': True,
            'remapped_classifier_convolutions': len(classifier_layers(model)),
            'cpu_smoke_input': [1, 3, 128, 128], 'cpu_smoke_output': list(output.shape),
            'metadata': model.four_class_detector_metadata}


def train(args):
    if args.epochs not in range(8, 13) or args.batch < 1 or args.workers < 0:
        raise ValueError('Use 8..12 epochs, a positive batch and nonnegative workers')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Use a new detector run directory: ' + str(output))
    data_root, rows, preparation, _coverage = verify_detection_data(args.data)
    check = model_check(args.pretrained)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for detector training; CPU checks do not start training')
    output.mkdir(parents=True, exist_ok=False)
    arguments = dict(data=str(args.data.resolve()), epochs=args.epochs, patience=args.epochs,
        imgsz=640, batch=args.batch, nbs=args.batch, device=args.device, workers=args.workers,
        optimizer='AdamW', lr0=args.lr, lrf=.1, momentum=.9, weight_decay=1e-4,
        warmup_epochs=1., warmup_bias_lr=0., cos_lr=True, amp=True, freeze=10, cls_pw=0.,
        seed=args.seed, deterministic=False, cache=False, channels_last=False,
        end2end=True, compile=False, single_cls=False, classes=None, resume=False,
        mosaic=0., mixup=0., cutmix=0., copy_paste=0., close_mosaic=0,
        degrees=0., translate=.03, scale=.15, shear=0., perspective=0.,
        fliplr=.5, flipud=0., hsv_h=.01, hsv_s=.15, hsv_v=.15,
        project=str(output), name='fit', exist_ok=False, save=True, save_period=-1,
        plots=False, val=True, conf=.001, max_det=300, split='val')
    protocol = {'created_utc': datetime.now(timezone.utc).isoformat(), 'class_names': list(NAMES),
        'class_count': 4, 'source_path': str(args.pretrained.resolve()), 'source_sha256': SOURCE_SHA256,
        'model_check': check, 'dataset_preparation': preparation,
        'data_manifest_sha256': sha256(data_root / 'manifest.jsonl'), 'arguments': arguments,
        'train_images': sum(row['split'] == 'train' for row in rows), 'validation_images': sum(row['split'] == 'val' for row in rows),
        'freeze_before': 10, 'batch_norm_statistics': 'frozen', 'classifier_lr': args.lr, 'neck_box_lr': args.lr / 10,
        'annotation_coverage': 'Known exhaustive classes supervise negatives; assigned original-GT positives always supervised; unknown negatives ignored',
        'validation_scope': 'AP for exactly four classes, only exhaustive image/class regions; missing class AP contributes zero',
        'selection': 'Maximum four-class covered-validation AP50-95', 'test_used': False,
        'pseudo_labels': False, 'teacher_targets': False, 'app_output': '[1,300,6] xyxy,score,class0..3',
        'android_integrated': False}
    save_json(output / 'protocol.json', protocol)
    started = time.perf_counter()
    wrapper = YOLO(str(args.pretrained), task='detect')
    history = []

    def progress(trainer):
        network = unwrap_model(trainer.model)
        if network.model[-1].nc != 4 or list(network.names.values()) != list(NAMES) or not network.model[-1].end2end:
            raise ValueError('Trainer changed the four-class end2end contract')
        row = {'epoch': trainer.epoch + 1, 'metrics': {key: float(value) for key, value in trainer.metrics.items()},
               'elapsed_seconds': time.perf_counter() - started}
        # Ultralytics final_eval increments epoch and invokes this callback
        # once more for the best checkpoint; that is not another trained epoch.
        if row['epoch'] > args.epochs:
            save_json(output / 'final_native_validation.json', {'scope': 'Best checkpoint final validation; not another training epoch', **row})
            return
        history.append(row)
        save_json(output / 'history.json', history)
        save_json(output / 'status.json', {'state': 'training', 'epochs_completed': trainer.epoch + 1,
                                         'epochs': args.epochs, 'metrics': row['metrics']})

    wrapper.add_callback('on_fit_epoch_end', progress)
    save_json(output / 'status.json', {'state': 'starting', 'pid': os.getpid(), 'class_count': 4})
    try:
        wrapper.train(trainer=FourClassDetectorTrainer, **arguments)
        best, last = output / 'fit/weights/best.pt', output / 'fit/weights/last.pt'
        if sha256(args.pretrained) != SOURCE_SHA256 or sha256(data_root / 'manifest.jsonl') != protocol['data_manifest_sha256']:
            raise ValueError('Immutable source/data changed during training')
        result = {'state': 'completed', 'epochs_completed': len(history), 'class_names': list(NAMES),
                  'class_count': 4, 'best_checkpoint': str(best), 'best_checkpoint_sha256': sha256(best),
                  'last_checkpoint': str(last), 'last_checkpoint_sha256': sha256(last),
                  'data_manifest_sha256': protocol['data_manifest_sha256'], 'source_sha256': SOURCE_SHA256,
                  'elapsed_seconds': time.perf_counter() - started, 'test_used': False, 'android_integrated': False}
        save_json(output / 'result.json', result)
        save_json(output / 'status.json', result)
        return result
    except BaseException as error:
        save_json(output / 'status.json', {'state': 'failed', 'error': str(error)})
        raise


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('command', choices=('model-check', 'check', 'train'))
    result.add_argument('--data', type=Path, default=DEFAULT_DATA)
    result.add_argument('--pretrained', type=Path, default=DEFAULT_PRETRAINED)
    result.add_argument('--output', type=Path, default=ROOT / 'training/runs/priority4_detector_m_v1')
    result.add_argument('--epochs', type=int, default=12)
    result.add_argument('--batch', type=int, default=8)
    result.add_argument('--workers', type=int, default=4)
    result.add_argument('--lr', type=float, default=1e-4)
    result.add_argument('--device', default='0')
    result.add_argument('--seed', type=int, default=20261119)
    return result


if __name__ == '__main__':
    args = parser().parse_args()
    if args.command == 'model-check':
        value = model_check(args.pretrained)
    elif args.command == 'check':
        _root, _rows, prep, _coverage = verify_detection_data(args.data)
        value = {'model': model_check(args.pretrained), 'dataset': prep, 'training_started': False}
    else:
        value = train(args)
    print(json.dumps(value, ensure_ascii=False, indent=2))

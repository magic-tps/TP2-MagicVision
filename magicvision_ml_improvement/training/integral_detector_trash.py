"""Strict REAL22 experiment: learn only final classifier rows for trash_can10.

All source checkpoints and source policy files are immutable. This is a staging
experiment, never deployment. --check and the test suite run exclusively on CPU.
Training is an explicit separate invocation after the GPU has been released.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'evaluation')]
from public_priority_segmentation import sha, save_json
from verified_data import POLICY, read
from integral_detector_trash_data import DEFAULT_DATA, NAMES, verify
from integral_detector_trash_parity import BASELINE, BASELINE_SHA, DEFAULT_REPORT

TRASH_ID = 10
THRESHOLD_GRID = [round(.05 + .025 * i, 3) for i in range(37)]


def load_original():
    if sha(BASELINE) != BASELINE_SHA:
        raise ValueError('Pinned immutable REAL22 original checkpoint changed')
    return YOLO(str(BASELINE), task='detect').model.float()


def classifier_row_parameters(model):
    """Identify all six actual output convolutions, rejecting architecture drift."""
    head = model.model[-1]
    if head.nc != 22 or head.reg_max != 1 or list(model.names.values()) != NAMES:
        raise ValueError('Expected pinned REAL22 taxonomy and reg_max1 architecture')
    modules = dict(model.named_modules())
    selected = {}
    for branch in ('cv3', 'one2one_cv3'):
        blocks = getattr(head, branch, None)
        if blocks is None or len(blocks) != 3:
            raise ValueError('Expected both original three-scale classifier branches')
        for block in blocks:
            layer = block[-1]
            if not isinstance(layer, torch.nn.Conv2d) or layer.out_channels != 22 or layer.bias is None or layer.kernel_size != (1, 1):
                raise ValueError('Unexpected final classification layer')
            name = next(k for k, v in modules.items() if v is layer)
            selected[name + '.weight'] = layer.weight
            selected[name + '.bias'] = layer.bias
    if len(selected) != 12:
        raise ValueError('Expected 12 permitted tensors across six final convolutions')
    return selected


def freeze_except_trash_rows(model):
    """Freeze all parameters, allow row10 gradients, keep all BN buffers fixed."""
    selected = classifier_row_parameters(model)
    for p in model.parameters():
        p.requires_grad_(False)
    for parameter in selected.values():
        parameter.requires_grad_(True)
        # Do not accumulate duplicate hooks if a trainer rebuilds its pipeline.
        if not getattr(parameter, '_integral_detector_trash_hook', False):
            def mask(gradient):
                result = torch.zeros_like(gradient)
                result[TRASH_ID].copy_(gradient[TRASH_ID])
                return result
            parameter.register_hook(mask)
            parameter._integral_detector_trash_hook = True
    freeze_batch_norm(model)
    return selected


def freeze_batch_norm(model):
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def state_copy(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def assert_only_trash_changed(original, candidate, allowed, require_change=False):
    """Bitwise parameter AND buffer check, preserving dtype and every other row."""
    if set(original) != set(candidate):
        raise AssertionError('State dictionary keys changed')
    changed = []
    for name, before in original.items():
        after = candidate[name].detach().cpu()
        if before.dtype != after.dtype or before.shape != after.shape:
            raise AssertionError(f'State shape/dtype changed: {name}')
        if name in allowed:
            other_rows = [i for i in range(22) if i != TRASH_ID]
            if not torch.equal(before[other_rows], after[other_rows]):
                raise AssertionError(f'Forbidden classifier rows changed: {name}')
            if not torch.equal(before[TRASH_ID], after[TRASH_ID]):
                changed.append(name)
        elif not torch.equal(before, after):
            raise AssertionError(f'Forbidden parameter/buffer changed: {name}')
    if require_change and not changed:
        raise AssertionError('Row10 did not learn any update')
    return {'state_tensors_checked': len(original), 'permitted_tensors': len(allowed),
            'changed_row10_tensors': changed, 'all_other_parameters_and_buffers_bitwise_equal': True}


class TrashOnlyBCE(torch.nn.Module):
    """Only category10 is exhaustive; other categories have no loss or gradient."""
    def forward(self, scores, targets):
        return torch.nn.functional.binary_cross_entropy_with_logits(
            scores[..., TRASH_ID:TRASH_ID+1], targets[..., TRASH_ID:TRASH_ID+1], reduction='none')


class TrashOnlyDetectionLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk=10, tal_topk2=None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        if self.class_weights is not None:
            raise ValueError('Class weighting is forbidden for unknown classes')
        self.bce = TrashOnlyBCE()

    def get_assigned_targets_and_loss(self, preds, batch):
        if batch['cls'].numel() and not torch.all(batch['cls'] == TRASH_ID):
            raise ValueError('Only verified original trash_can10 labels are permitted')
        # The installed original TAL, bbox conversion, target score normalizer,
        # box loss and branch top-k are unchanged. Only BCE's class slice differs.
        return super().get_assigned_targets_and_loss(preds, batch)


def attach_loss(model):
    model.criterion = E2ELoss(model, loss_fn=TrashOnlyDetectionLoss)
    return model.criterion


class TrashValidator(DetectionValidator):
    def postprocess(self, preds):
        values = super().postprocess(preds)
        for value in values:
            keep = value['cls'] == TRASH_ID
            for key in value:
                value[key] = value[key][keep]
        return values

    def get_stats(self):
        stats = super().get_stats()
        indices = np.asarray(self.metrics.box.ap_class_index)
        position = np.flatnonzero(indices == TRASH_ID)
        ap50 = float(self.metrics.box.ap50[position[0]]) if len(position) else 0.0
        ap = float(self.metrics.box.ap[position[0]]) if len(position) else 0.0
        stats.update({'metrics/trash_ap50': ap50, 'metrics/trash_ap50_95': ap, 'fitness': ap})
        return stats


class TrashRowTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        # A new architecture construction could reinitialize buffers. Start from
        # the pinned loaded original object instead, keeping every state tensor.
        model = load_original()
        model.model[-1].end2end = True  # original app ONNX selects one2one
        return model

    def build_optimizer(self, model, name='AdamW', lr=.0002, momentum=.9, decay=0.0, iterations=1e5):
        # Ultralytics has already reset requires_grad by this point. Freeze here.
        model = unwrap_model(model)
        parameters = freeze_except_trash_rows(model)
        self.integral_original_state = state_copy(model)
        self.integral_allowed_names = set(parameters)
        attach_loss(model)
        # Exactly zero decay on both weights and biases; no other optimizer state.
        return torch.optim.AdamW([
            {'params': [p for n, p in parameters.items() if n.endswith('.bias')], 'param_group': 'bias', 'weight_decay': 0.0},
            {'params': [p for n, p in parameters.items() if n.endswith('.weight')], 'param_group': 'weight', 'weight_decay': 0.0},
        ], lr=lr, betas=(momentum, .999), weight_decay=0.0)

    def _model_train(self):
        super()._model_train()
        freeze_batch_norm(self.model)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        return super().get_dataloader(dataset_path, batch_size=min(batch_size, 8) if mode == 'val' else batch_size,
                                      rank=rank, mode=mode)

    def get_validator(self):
        self.loss_names = 'box_loss', 'cls_loss', 'l1_loss'
        return TrashValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def save_model(self):
        # Fail the experiment before saving any supposedly protected drift.
        self.integral_invariance = assert_only_trash_changed(
            self.integral_original_state, self.model.state_dict(), self.integral_allowed_names)
        return super().save_model()


def rebuild_from_original(best, output):
    """Discard every EMA/non-row state value, copying only row10 into original."""
    if sha(BASELINE) != BASELINE_SHA:
        raise ValueError('Original checkpoint changed')
    source = torch.load(BASELINE, map_location='cpu', weights_only=False)
    candidate = torch.load(best, map_location='cpu', weights_only=False)
    original_model = source.get('ema') or source['model']
    selected_model = candidate.get('ema') or candidate['model']
    allowed = classifier_row_parameters(original_model)
    before = state_copy(original_model)
    state = selected_model.state_dict()
    with torch.no_grad():
        for name, parameter in allowed.items():
            parameter[TRASH_ID].copy_(state[name][TRASH_ID].to(parameter.dtype))
    original_model.model[-1].end2end = True
    if hasattr(original_model, 'criterion'):
        original_model.criterion = None
    report = assert_only_trash_changed(before, original_model.state_dict(), allowed, require_change=True)
    source.update({'model': original_model, 'ema': None, 'optimizer': None, 'scaler': None,
                   'epoch': -1, 'integral_detector_trash': {'original_sha256': BASELINE_SHA,
                   'selected_checkpoint_sha256': sha(best), 'only_copied_class_id': TRASH_ID,
                   'all_other_tensors_from_original': True, 'staging_only': True}})
    source['train_args'] = {**source.get('train_args', {}), 'end2end': True}
    torch.save(source, output)
    reloaded = torch.load(output, map_location='cpu', weights_only=False)['model']
    report['serialized_verification'] = assert_only_trash_changed(before, reloaded.state_dict(), allowed, require_change=True)
    report.update({'output': str(Path(output).resolve()), 'output_sha256': sha(output), 'original_sha256': BASELINE_SHA})
    if sha(BASELINE) != BASELINE_SHA:
        raise AssertionError('Original checkpoint mutated')
    return report


def preregistered_goal():
    return {'validation_images': 257, 'matching_iou': .5, 'threshold_grid': THRESHOLD_GRID,
            'precision_minimum': .90, 'recall_minimum': .25, 'false_positive_boxes_maximum': 9,
            'negative_photo_rate_maximum': 2/81, 'test_images_used': 0,
            'selection': 'Select threshold on validation only; maximize recall among feasible grid points, then precision, then higher threshold',
            'interpretation': 'Exploratory target, not a promised or guaranteed result; no empty-prediction coverage target',
            'epoch_selection': 'Highest category10 AP50-95 on original validation photos only'}


def check(data):
    _, prep = verify(data)
    parity = read(DEFAULT_REPORT)
    if not parity['passed'] or not parity['original_files_unchanged'] or parity['checkpoint_sha256'] != BASELINE_SHA:
        raise ValueError('Original PT/app ONNX CPU parity is required before training')
    model = load_original()
    selected = classifier_row_parameters(model)
    return {'status': 'checked_cpu_only', 'baseline_sha256': sha(BASELINE), 'policy_sha256': sha(POLICY),
            'dataset': prep, 'row10_scalar_parameters': sum(p[10].numel() for p in selected.values()),
            'permitted_tensors': {n: list(p.shape) for n, p in selected.items()},
            'parity': parity, 'preregistered_goal': preregistered_goal(), 'training_started': False}


def train(data, output, epochs=4, batch=16, lr=.0002, device='0'):
    preparation = check(data)
    if epochs not in (4, 6):
        raise ValueError('This preregistered exploratory CLI supports four or six epochs')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    policy_sha = sha(POLICY)
    arguments = dict(data=str(Path(data).resolve()), epochs=epochs, patience=epochs,
        imgsz=640, batch=batch, nbs=batch, device=device, workers=0, optimizer='AdamW',
        lr0=lr, lrf=.1, momentum=.9, weight_decay=0.0, warmup_epochs=.5,
        warmup_bias_lr=0.0, amp=False, freeze=None, cls_pw=0.0,
        seed=20261118, deterministic=True, cache=False, channels_last=False,
        end2end=True, compile=False, single_cls=False, classes=None,
        mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, close_mosaic=0,
        degrees=0.0, translate=.03, scale=.15, shear=0.0, perspective=0.0,
        fliplr=.5, flipud=0.0, hsv_h=.01, hsv_s=.15, hsv_v=.15,
        project=str(out), name='fit', exist_ok=False, save=True, save_period=-1,
        plots=False, val=True, conf=.001, max_det=300)
    save_json(out / 'protocol.json', {'check': preparation, 'arguments': arguments,
        'source_policy_sha256': policy_sha, 'unknown_class_gradients': 0,
        'all_bn_eval': True, 'reconstruction': 'Original checkpoint + selected classifier row10 only',
        'staging_only': True, 'mobile_or_source_app_modified': False})
    started = time.monotonic()
    model = YOLO(str(BASELINE), task='detect')
    def progress(trainer):
        invariant = assert_only_trash_changed(trainer.integral_original_state,
            trainer.model.state_dict(), trainer.integral_allowed_names)
        save_json(out / 'status.json', {'status': 'training', 'epoch_completed': trainer.epoch+1,
            'max_epochs': epochs, 'metrics': {k: float(v) for k, v in trainer.metrics.items()},
            'elapsed_seconds': time.monotonic()-started, 'invariance': invariant})
    model.add_callback('on_fit_epoch_end', progress)
    save_json(out / 'status.json', {'status': 'starting', 'pid': os.getpid()})
    try:
        model.train(trainer=TrashRowTrainer, **arguments)
        report = rebuild_from_original(out / 'fit/weights/best.pt', out / 'row10_only_staging.pt')
        if sha(POLICY) != policy_sha:
            raise AssertionError('Source policy changed during experiment')
        save_json(out / 'invariance.json', report)
        result = {'status': 'trained', 'staging_weights': str(out / 'row10_only_staging.pt'),
                  'elapsed_seconds': time.monotonic()-started, 'invariance': report,
                  'source_policy_unchanged': True, 'promoted': False, 'test_used': False}
        save_json(out / 'status.json', result)
        return result
    except BaseException as exc:
        save_json(out / 'status.json', {'status': 'failed', 'error': str(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA / 'data.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'training/runs/integral_detector_trash_row10_v1')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=.0002)
    parser.add_argument('--device', default='0')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.data) if args.check else train(args.data, args.output, args.epochs, args.batch, args.lr, args.device), indent=2))

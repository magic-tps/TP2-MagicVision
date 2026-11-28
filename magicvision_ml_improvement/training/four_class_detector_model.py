"""Transfer the pinned REAL22 detector to four genuine detection classes.

The six classifier finals (three scales, one2many plus one2one) are remapped
0/10/5/13 -> person/trash_can/stairs/door. Features and box regression start
bitwise unchanged. Glass_door14 is deliberately not merged into door.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRETRAINED = ROOT / 'training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt'
SOURCE_SHA256 = 'd4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a'
NAMES = ('person', 'trash_can', 'stairs', 'door')
SOURCE_CLASS_IDS = (0, 10, 5, 13)
NUM_CLASSES = 4


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def classifier_layers(model):
    """Return all actual final classifier convolutions, rejecting drift."""
    head = model.model[-1]
    modules = dict(model.named_modules())
    layers = {}
    for branch_name in ('cv3', 'one2one_cv3'):
        branch = getattr(head, branch_name, None)
        if branch is None or len(branch) != 3:
            raise ValueError('Expected three scales in each one2many/one2one classifier')
        for block in branch:
            final = block[-1]
            if not isinstance(final, nn.Conv2d) or final.kernel_size != (1, 1) or final.bias is None:
                raise ValueError('Expected pointwise final classifiers with biases')
            name = next(name for name, module in modules.items() if module is final)
            layers[name] = final
    return layers


def build_detector(pretrained=DEFAULT_PRETRAINED):
    """Return a raw four-class CPU DetectionModel, preserving both branches."""
    from ultralytics import YOLO

    source = Path(pretrained).resolve(strict=True)
    if sha256(source) != SOURCE_SHA256:
        raise ValueError('Expected the immutable original REAL22 YOLO26M checkpoint')
    model = YOLO(str(source), task='detect').model.cpu().float()
    head = model.model[-1]
    if head.nc != 22 or head.reg_max != 1 or len(model.names) != 22:
        raise ValueError('Expected the original 22-class reg_max1 detection architecture')
    if any(model.names[index] != name for index, name in zip(SOURCE_CLASS_IDS, NAMES)) or model.names[14] != 'glass_door':
        raise ValueError('Source detector class taxonomy changed')
    for branch_name in ('cv3', 'one2one_cv3'):
        branch = getattr(head, branch_name)
        for block in branch:
            original = block[-1]
            if original.out_channels != 22:
                raise ValueError('Expected 22 source classifier outputs')
            final = nn.Conv2d(original.in_channels, NUM_CLASSES, 1, bias=True,
                              device=original.weight.device, dtype=original.weight.dtype)
            with torch.no_grad():
                final.weight.copy_(original.weight[list(SOURCE_CLASS_IDS)])
                final.bias.copy_(original.bias[list(SOURCE_CLASS_IDS)])
            block[-1] = final
    if len(classifier_layers(model)) != 6:
        raise ValueError('Both three-scale classifier branches must be remapped')
    head.nc = model.nc = NUM_CLASSES
    head.no = head.reg_max * 4 + NUM_CLASSES
    # Older source pickles do not initialize the current _end2end property.
    # Explicit True selects the app's one2one/top300 [xyxy,conf,class] path.
    head.end2end = True
    head.max_det = 300
    head.np = sum(parameter.numel() for parameter in head.parameters())
    model.yaml['nc'] = NUM_CLASSES
    model.yaml['end2end'] = True
    model.names = dict(enumerate(NAMES))
    if isinstance(model.args, dict):
        model.args.update(end2end=True, single_cls=False)
    if hasattr(model, 'criterion'):
        model.criterion = None
    model.four_class_detector_metadata = {
        'class_names': list(NAMES), 'class_count': NUM_CLASSES,
        'source_path': str(source), 'source_sha256': SOURCE_SHA256,
        'source_class_ids': list(SOURCE_CLASS_IDS), 'glass_door14_merged': False,
        'classifier_branches': ['one2many', 'one2one'], 'classifier_finals': 6,
        'box_regression_and_features': 'Transferred without modification at initialization',
        'end2end': True, 'app_output': '[batch,300,6] at640: x1,y1,x2,y2,score,class_id0to3',
        'teacher_targets': None, 'pseudo_labels': False,
    }
    return model


class AppDetectorOutput(nn.Module):
    """Export only the detector's native one2one top300 app output."""
    def __init__(self, network):
        super().__init__()
        if network.model[-1].nc != 4 or not network.model[-1].end2end:
            raise ValueError('App wrapper requires a genuine four-class end2end detector')
        self.network = network.eval()

    def forward(self, images):
        value = self.network(images)
        return value[0] if isinstance(value, tuple) else value


def freeze_batch_norm_stats(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    return model


def set_detector_trainable(model, freeze_before=10, classifier_only=False):
    """Freeze early features; optionally expose only six classifier finals."""
    if not 0 <= freeze_before < len(model.model):
        raise ValueError('freeze_before must identify an existing model layer')
    model.requires_grad_(False)
    if classifier_only:
        for layer in classifier_layers(model).values():
            layer.requires_grad_(True)
    else:
        for layer in list(model.model)[freeze_before:]:
            layer.requires_grad_(True)
    return freeze_batch_norm_stats(model)


def detector_parameter_groups(model, head_lr=1e-4, neck_lr=1e-5, weight_decay=1e-4):
    """Small final-classifier LR; no decay or special warmup jump for biases."""
    final_ids = {id(parameter) for layer in classifier_layers(model).values() for parameter in layer.parameters()}
    groups = []
    for is_final in (False, True):
        for decay in (False, True):
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad
                          and (id(parameter) in final_ids) == is_final and (parameter.ndim > 1) == decay]
            if parameters:
                groups.append({'params': parameters, 'lr': head_lr if is_final else neck_lr,
                               'weight_decay': weight_decay if decay else 0.0,
                               'param_group': 'weight' if decay else 'bias',
                               'group_name': ('classifier' if is_final else 'neck_box') + ('_weight' if decay else '_bias_norm')})
    if not groups:
        raise ValueError('No detector parameters are trainable')
    return groups


class CoverageBCE(nn.Module):
    """Ignore unknown class negatives while retaining all assigned positives."""
    def __init__(self):
        super().__init__()
        self.coverage = None

    def forward(self, scores, targets):
        if self.coverage is None or self.coverage.shape != (scores.shape[0], NUM_CLASSES):
            raise ValueError('Every image requires explicit four-class annotation coverage')
        known = self.coverage.to(device=scores.device, dtype=torch.bool).unsqueeze(1)
        valid = known | (targets > 0)
        scores = scores.masked_fill(~valid, 0)
        return F.binary_cross_entropy_with_logits(scores, targets, reduction='none') * valid


class CoverageDetectionLoss(v8DetectionLoss):
    """Native TAL/box loss, masking only classification negatives unknown in GT."""
    def __init__(self, model, tal_topk=10, tal_topk2=None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        if self.nc != 4 or self.class_weights is not None:
            raise ValueError('Coverage loss requires four classes and no inverse-frequency weights')
        self.bce = CoverageBCE()

    def get_assigned_targets_and_loss(self, preds, batch):
        coverage = batch.get('class_coverage')
        if coverage is None or coverage.dtype != torch.bool:
            raise ValueError('Missing explicit per-image class_coverage boolean mask')
        self.bce.coverage = coverage
        if batch['cls'].numel() and not bool(((batch['cls'] >= 0) & (batch['cls'] < 4)).all()):
            raise ValueError('Detection labels must use exactly classes0..3')
        return super().get_assigned_targets_and_loss(preds, batch)


def attach_coverage_loss(model):
    model.criterion = E2ELoss(model, loss_fn=CoverageDetectionLoss)
    return model.criterion

"""Four independent foreground channels, trained only against human masks.

Channel order is person, trash_can, stairs, door. Input masks use 0 for
background, 1..4 for those classes and 255 for ignored pixels. Background is
represented by four negative targets; there is no fifth output channel.

The network returns raw logits. Use ``logits.sigmoid()`` for inference and
``foreground_loss`` for training; the stock Ultralytics semantic criterion and
argmax exporter assume a mutually exclusive softmax and must not be used here.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


NAMES = ['person', 'trash_can', 'stairs', 'door']
NUM_CLASSES = 4
IGNORE_INDEX = 255
ADE_GROUPS = ((12,), (138,), (53, 59), (14, 58))
BACKGROUND_ADE_IDS = tuple(i for i in range(150) if i not in {j for g in ADE_GROUPS for j in g})
ALLOWED_PRETRAINED_SHA256 = {
    '65ecf5868462685379ef9ef4f1c484867980c3736cd299cf0665b2d25c49235d': 'yolo26l-sem-ade20k',
    'aa51833f1aa5dc73b378d7ba99f914ef9fa82e434cb23d7b1705dd24bd33b621': 'yolo26x-sem-ade20k',
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _foreground_classifier(original: nn.Conv2d) -> nn.Conv2d:
    """Approximate grouped foreground/background log odds with a linear head.

    logsumexp(z_fg)-logsumexp(z_background) is nonlinear. Replacing each
    logsumexp by mean(z)+log(number of classes) yields this transferable seed.
    It is exact when logits within each of those groups are equal, but is only
    an initialization, not calibrated posterior probabilities. No image,
    teacher output or generated mask is used to construct the seed.
    """
    if original.out_channels != 150 or original.kernel_size != (1, 1) or original.groups != 1:
        raise ValueError('Expected an ADE150 pointwise classifier')
    replacement = nn.Conv2d(
        original.in_channels, NUM_CLASSES, kernel_size=1, bias=True,
        device=original.weight.device, dtype=original.weight.dtype,
    )
    with torch.no_grad():
        background_weight = original.weight[list(BACKGROUND_ADE_IDS)].mean(0)
        background_bias = (original.bias[list(BACKGROUND_ADE_IDS)].mean()
                           if original.bias is not None else original.weight.new_zeros(()))
        for channel, indices in enumerate(ADE_GROUPS):
            replacement.weight[channel].copy_(original.weight[list(indices)].mean(0) - background_weight)
            foreground_bias = (original.bias[list(indices)].mean()
                               if original.bias is not None else original.weight.new_zeros(()))
            replacement.bias[channel].copy_(foreground_bias - background_bias
                                            + math.log(len(indices)) - math.log(len(BACKGROUND_ADE_IDS)))
    return replacement


def build_model(pretrained: str | Path) -> nn.Module:
    """Load an immutable allowed ADE checkpoint and replace only its two finals.

    Returns the raw PyTorch model on CPU. Training returns ``(main, aux)``;
    evaluation returns main logits. Each tensor has exactly four channels.
    """
    from ultralytics import YOLO

    source = Path(pretrained).resolve(strict=True)
    source_sha256 = file_sha256(source)
    if source_sha256 not in ALLOWED_PRETRAINED_SHA256:
        raise ValueError('Pretrained source must be the verified original ADE20K L or X checkpoint')
    model = YOLO(str(source), task='semantic').model.cpu().float()
    expected_names = {12: 'person', 138: 'ashcan', 53: 'stairs', 59: 'stairway',
                      14: 'door', 58: 'screen door'}
    if len(model.names) != 150 or any(model.names.get(i) != name for i, name in expected_names.items()):
        raise ValueError('ADE20K class mapping does not match the verified 150-class source')
    head = model.model[-1]
    if head.aux_head is None:
        raise ValueError('Expected the pretrained main and auxiliary classifiers')
    for branch in (head.classifier, head.aux_head):
        branch[-1] = _foreground_classifier(branch[-1])
    head.nc = model.nc = NUM_CLASSES
    model.yaml['nc'] = NUM_CLASSES
    model.names = dict(enumerate(NAMES))
    model.output_activation = 'sigmoid'
    model.four_class_metadata = {
        'names': list(NAMES), 'output_channels': NUM_CLASSES,
        'output_activation': 'sigmoid', 'background': 'implicit; four negative targets',
        'mask_encoding': {'background': 0, 'foreground': [1, 2, 3, 4], 'ignore': IGNORE_INDEX},
        'pretrained': str(source), 'pretrained_sha256': source_sha256,
        'pretrained_variant': ALLOWED_PRETRAINED_SHA256[source_sha256],
        'ade_foreground_zero_based': [list(group) for group in ADE_GROUPS],
        'ade_background_zero_based': list(BACKGROUND_ADE_IDS),
        'initialization': 'mean(foreground)-mean(background) weights; bias contrast + log(group_size)-log(144)',
        'initialization_is_approximate': True,
        'supervision': 'original human masks only', 'teacher_targets': None,
        'pseudo_masks': False,
    }
    return model


def _dense_losses(logits: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES:
        raise ValueError('Expected logits with shape [batch, 4, height, width]')
    if logits.shape[0] != mask.shape[0]:
        raise ValueError('Logits and masks must have the same batch size')
    logits = logits.float()
    if logits.shape[-2:] != mask.shape[-2:]:
        logits = F.interpolate(logits, size=mask.shape[-2:], mode='bilinear', align_corners=False)
    valid = (mask != IGNORE_INDEX).unsqueeze(1)
    # Removing ignored logits before both losses gives exactly zero ignored
    # gradients, including the all-ignored batch, rather than a sampled loss.
    logits = logits.masked_fill(~valid, 0)
    classes = torch.arange(1, NUM_CLASSES + 1, device=logits.device).view(1, -1, 1, 1)
    targets = (mask.unsqueeze(1) == classes).to(logits.dtype)
    bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    bce = (bce_map * valid).sum() / (valid.sum() * NUM_CLASSES).clamp_min(1)
    probability = logits.sigmoid() * valid
    targets = targets * valid
    intersection = (probability * targets).sum(dim=(0, 2, 3))
    denominator = probability.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3))
    dice = (1 - (2 * intersection + 1) / (denominator + 1)).mean()
    return bce, dice


def foreground_loss(
    logits_or_tuple: Tensor | tuple[Tensor, Tensor | None],
    mask: Tensor,
    *,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    aux_weight: float = 0.4,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Exact dense, unweighted sigmoid BCE + foreground Dice + auxiliary BCE.

    Auxiliary supervision follows the usual semantic auxiliary-CE weighting,
    with binary CE so its targets match the four independent main channels.
    All weights are scalar loss coefficients; there is no inverse-frequency
    class weighting, pixel sampling, teacher or background output channel.
    """
    if any(not math.isfinite(weight) or weight < 0 for weight in (bce_weight, dice_weight, aux_weight)):
        raise ValueError('Loss weights must be finite and nonnegative')
    main, aux = (logits_or_tuple if isinstance(logits_or_tuple, tuple) else (logits_or_tuple, None))
    if mask.ndim == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    if mask.ndim != 3 or mask.is_floating_point() or mask.is_complex():
        raise ValueError('Expected integer masks with shape [batch, height, width]')
    mask = mask.to(device=main.device, dtype=torch.long)
    if bool(((mask < 0) | ((mask > NUM_CLASSES) & (mask != IGNORE_INDEX))).any()):
        raise ValueError('Mask labels must be background 0, foreground 1..4 or ignore 255')
    bce, dice = _dense_losses(main, mask)
    auxiliary = main.float().sum() * 0
    if aux is not None and aux_weight:
        auxiliary = _dense_losses(aux, mask)[0] * aux_weight
    loss = bce_weight * bce + dice_weight * dice + auxiliary
    return loss, {
        'bce_loss': bce.detach(), 'dice_loss': dice.detach(),
        'aux_loss': auxiliary.detach(), 'total_loss': loss.detach(),
        'valid_pixels': (mask != IGNORE_INDEX).sum().detach(),
    }


def freeze_batch_norm_stats(model: nn.Module) -> nn.Module:
    """Freeze running means/variances, keeping affine gradients configurable.

    Call after ``model.train()`` or install ``protect_batch_norm_stats`` once.
    """
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
    return model


def _bn_stats_pre_hook(module: nn.Module, _inputs: Any) -> None:
    freeze_batch_norm_stats(module)


def protect_batch_norm_stats(model: nn.Module) -> nn.Module:
    """Keep all BN statistics frozen even after subsequent model.train() calls."""
    if not getattr(model, '_four_class_bn_guard_installed', False):
        model.register_forward_pre_hook(_bn_stats_pre_hook)
        model._four_class_bn_guard_installed = True
    return freeze_batch_norm_stats(model)


def set_trainable(model: nn.Module, phase: str = 'head', freeze_before: int = 10) -> nn.Module:
    """Select final classifiers for warmup, then neck/decoder from an index."""
    if phase not in {'head', 'neck'}:
        raise ValueError("phase must be 'head' or 'neck'")
    if not 0 <= freeze_before < len(model.model):
        raise ValueError('freeze_before must identify an existing model layer')
    model.requires_grad_(False)
    if phase == 'head':
        head = model.model[-1]
        head.classifier[-1].requires_grad_(True)
        if head.aux_head is not None:
            head.aux_head[-1].requires_grad_(True)
    else:
        for layer in list(model.model)[freeze_before:]:
            layer.requires_grad_(True)
    return freeze_batch_norm_stats(model)

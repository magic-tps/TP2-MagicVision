"""Original-coordinate evaluation of four independent sigmoid foreground logits.

The network emits only person, trash_can, stairs and door. Background is the
absence of an accepted foreground score; it is never a fifth output channel.
Human ADE labels are remapped only after loading their original-resolution mask.
This module deliberately does not import the historical native-150 decoder.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


CLASS_NAMES = ('person', 'trash_can', 'stairs', 'door')
MASK_NAMES = ('background', *CLASS_NAMES)
ADE_TO_MASK = {12: 1, 138: 2, 53: 3, 59: 3, 14: 4, 58: 4}
ROOT = Path(__file__).resolve().parents[1]


def _shape(value):
    result = (int(value), int(value)) if isinstance(value, int) else tuple(int(v) for v in value)
    if len(result) != 2 or min(result) < 1:
        raise ValueError('Expected two positive dimensions (height, width)')
    return result


def letterbox_geometry(image_shape, input_shape):
    """Content height/width and top/left, including odd-padding rounding."""
    h, w = _shape(image_shape)
    ih, iw = _shape(input_shape)
    gain = min(ih / h, iw / w)
    nh, nw = round(h * gain), round(w * gain)
    if min(nh, nw) < 1:
        raise ValueError('Aspect ratio collapses a letterboxed dimension')
    return nh, nw, round((ih - nh) / 2 - .1), round((iw - nw) / 2 - .1)


def preprocess_rgb(rgb, imgsz=640):
    """HWC uint8 RGB -> CHW float32 /255; square, scale-up letterbox 114."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected an HWC uint8 RGB image')
    ih, iw = _shape(imgsz)
    nh, nw, top, left = letterbox_geometry(rgb.shape[:2], (ih, iw))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) if rgb.shape[:2] != (nh, nw) else rgb
    boxed = np.full((ih, iw, 3), 114, dtype=np.uint8)
    boxed[top:top + nh, left:left + nw] = resized
    return torch.from_numpy(np.ascontiguousarray(boxed.transpose(2, 0, 1))).float().div_(255)


def reconstruct_four_class_logits(logits, image_shape, input_shape):
    """Interpolate four logits to input, remove padding, then restore HxW."""
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[:2] != (1, 4):
        raise ValueError('Expected raw [1,4,H,W] logits, without a background channel')
    if not logits.is_floating_point() or min(logits.shape[2:]) < 1:
        raise ValueError('Expected nonempty floating-point logits, not label IDs')
    if not torch.isfinite(logits).all():
        raise ValueError('Logits contain non-finite values')
    input_shape, image_shape = _shape(input_shape), _shape(image_shape)
    nh, nw, top, left = letterbox_geometry(image_shape, input_shape)
    restored = F.interpolate(logits.float(), size=input_shape, mode='bilinear', align_corners=False)
    restored = restored[:, :, top:top + nh, left:left + nw]
    return F.interpolate(restored, size=image_shape, mode='bilinear', align_corners=False)


def _threshold_tensor(thresholds, device):
    if isinstance(thresholds, Mapping):
        if set(thresholds) != set(CLASS_NAMES):
            raise ValueError('Threshold dictionary must contain exactly the four foreground names')
        thresholds = [thresholds[name] for name in CLASS_NAMES]
    values = torch.as_tensor(thresholds, dtype=torch.float32, device=device).flatten()
    if values.numel() == 1:
        values = values.expand(4)
    if values.numel() != 4 or not torch.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Supply one probability threshold or four values in [0,1]')
    return values.reshape(1, 4, 1, 1)


@torch.inference_mode()
def decode_four_class_logits(logits, image_shape, input_shape, thresholds=.5, with_confidence=False):
    """Return uint8 HxW mask IDs 0..4; ignore ID 255 belongs only to GT.

    Spatial reconstruction precedes sigmoid and thresholding. Each class must
    meet or exceed its own threshold; conflicts choose the largest accepted
    probability, with the lowest channel winning ties. No accepted class gives
    background 0. Optional confidence is zero for background.
    """
    restored = reconstruct_four_class_logits(logits, image_shape, input_shape)
    probabilities = restored.sigmoid()
    accepted = probabilities >= _threshold_tensor(thresholds, probabilities.device)
    scores = probabilities.masked_fill(~accepted, -1)
    confidence, channels = scores.max(dim=1)
    labels = torch.where(confidence >= 0, channels + 1, 0)[0].to(torch.uint8).cpu().numpy()
    if with_confidence:
        return labels, confidence.clamp_min(0)[0].cpu().numpy()
    return labels


def remap_ade150_mask(mask):
    """Map original zero-based ADE150 IDs to BG0/FG1..4, preserving 255."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError('Expected a two-dimensional integer ADE mask')
    if np.any((mask != 255) & ((mask < 0) | (mask >= 150))):
        raise ValueError('Unexpected ADE mask ID; unknown pixels must be 255')
    target = np.zeros(mask.shape, dtype=np.uint8)
    target[mask == 255] = 255
    for source, destination in ADE_TO_MASK.items():
        target[mask == source] = destination
    return target


def confusion_matrix(prediction, truth):
    """Five encoded labels, predicted rows and true columns; GT255 excluded."""
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    if prediction.shape != truth.shape or prediction.ndim != 2:
        raise ValueError('Prediction and truth must have identical original HxW shape')
    if not np.issubdtype(prediction.dtype, np.integer) or np.any((prediction < 0) | (prediction > 4)):
        raise ValueError('Prediction must contain mask IDs 0..4')
    if not np.issubdtype(truth.dtype, np.integer) or np.any((truth != 255) & ((truth < 0) | (truth > 4))):
        raise ValueError('Truth must contain mask IDs 0..4 or ignore 255')
    valid = truth != 255
    return np.bincount((prediction[valid].astype(np.int64) * 5 + truth[valid]).ravel(), minlength=25).reshape(5, 5)


def confusion_metrics(matrix):
    """Per-class IoU/P/R/F1 and pixel counts; fixed four-class mean fitness."""
    matrix = np.asarray(matrix)
    if matrix.shape != (5, 5) or not np.issubdtype(matrix.dtype, np.integer) or np.any(matrix < 0):
        raise ValueError('Expected a nonnegative integer 5x5 confusion matrix')
    classes = {}
    for index, name in enumerate(MASK_NAMES):
        tp = int(matrix[index, index])
        fp = int(matrix[index].sum()) - tp
        fn = int(matrix[:, index].sum()) - tp
        divide = lambda numerator, denominator: float(numerator / denominator) if denominator else 0.0
        classes[name] = {
            'iou': divide(tp, tp + fp + fn), 'precision': divide(tp, tp + fp),
            'recall': divide(tp, tp + fn), 'f1': divide(2 * tp, 2 * tp + fp + fn),
            'tp_pixels': tp, 'fp_pixels': fp, 'fn_pixels': fn,
            'ground_truth_pixels': tp + fn, 'predicted_pixels': tp + fp,
            'present_in_ground_truth': bool(tp + fn),
        }
    mean = float(np.mean([classes[name]['iou'] for name in CLASS_NAMES]))
    total = int(matrix.sum())
    return {
        'classes': classes, 'priority4_miou': mean, 'priority_miou': mean, 'fitness': mean,
        'priority4_mean_f1': float(np.mean([classes[name]['f1'] for name in CLASS_NAMES])),
        'pixel_accuracy': float(np.trace(matrix) / total) if total else 0.0,
        'valid_pixels': total, 'mask_names': list(MASK_NAMES),
        'matrix_predicted_rows_true_columns': matrix.tolist(),
        'mean_iou_contract': 'Arithmetic mean over exactly four foreground classes; zero if a class union is empty',
    }


def _validate_row(row):
    if row.get('split') != 'val':
        raise ValueError('Four-class checkpoint selection accepts validation rows only; test is held out')
    if row.get('source') != 'ADE20K_original' or row.get('annotation_origin') != 'public_original_human_mask':
        raise ValueError('Evaluation requires original human ADE20K annotations, never automatic or legacy labels')
    if row.get('partial_supervision', False):
        raise ValueError('Evaluation requires a dense original human mask')


def validation_rows(manifest, expected_images=None):
    """Select only human ADE validation rows; optional exact-size benchmark guard."""
    rows = [json.loads(line) for line in Path(manifest).read_text(encoding='utf-8').splitlines() if line.strip()]
    selected = [row for row in rows if row.get('split') == 'val']
    for row in selected:
        _validate_row(row)
    if expected_images is not None and len(selected) != expected_images:
        raise ValueError(f'Expected {expected_images} validation images, found {len(selected)}')
    if not selected:
        raise ValueError('No validation images')
    return selected


@torch.inference_mode()
def evaluate_model(network, rows, device, imgsz=640, batch=8, thresholds=.5,
                   mask_encoding='four_class', progress=None, include_per_image=False):
    """Evaluate a raw Bx4x(H/8)x(W/8) network at original mask coordinates.

    ``mask_encoding`` must explicitly identify ADE150 versus already remapped
    four-class masks. ``progress(done,total)`` is optional. The network's prior
    training/evaluation mode is restored, and test rows are always rejected.
    ``include_per_image`` adds matched IDs, source hashes, confusion matrices
    and four-class pixel counts without changing the default trainer result.
    """
    rows = list(rows)
    if not rows or int(batch) < 1:
        raise ValueError('Supply nonempty validation rows and a positive batch size')
    input_shape = _shape(imgsz)
    if any(size % 32 for size in input_shape):
        raise ValueError('Input dimensions must be positive multiples of 32')
    if mask_encoding not in ('ade150', 'four_class'):
        raise ValueError('mask_encoding must be ade150 or four_class')
    for row in rows:
        _validate_row(row)
    device = torch.device(device)
    thresholds_list = _threshold_tensor(thresholds, 'cpu').reshape(4).tolist()
    matrix = np.zeros((5, 5), dtype=np.int64)
    per_image = [] if include_per_image else None
    ignored_pixels = 0
    started = time.perf_counter()
    was_training = network.training
    network.eval()
    try:
        for offset in range(0, len(rows), int(batch)):
            subset = rows[offset:offset + int(batch)]
            photographs, targets = [], []
            for row in subset:
                with Image.open(row['image']) as image:
                    rgb = np.array(image.convert('RGB'))
                with Image.open(row['mask']) as image:
                    truth = np.array(image)
                if rgb.shape[:2] != truth.shape:
                    raise ValueError('Original image and mask sizes differ: ' + str(row.get('id', row['image'])))
                if mask_encoding == 'ade150':
                    truth = remap_ade150_mask(truth)
                photographs.append(preprocess_rgb(rgb, input_shape))
                targets.append(truth)
            logits = network(torch.stack(photographs).to(device))
            expected_shape = (len(subset), 4, input_shape[0] // 8, input_shape[1] // 8)
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected_shape:
                actual = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
                raise ValueError(f'Expected raw four-logit output {expected_shape}; got {actual}')
            for index, truth in enumerate(targets):
                prediction = decode_four_class_logits(logits[index:index + 1], truth.shape, input_shape, thresholds_list)
                image_matrix = confusion_matrix(prediction, truth)
                matrix += image_matrix
                ignored_pixels += int(np.count_nonzero(truth == 255))
                if include_per_image:
                    row = subset[index]
                    image_classes = confusion_metrics(image_matrix)['classes']
                    per_image.append({
                        'id': row.get('id', Path(row['image']).stem),
                        'image_sha256': row.get('sha256'), 'mask_sha256': row.get('mask_sha256'),
                        'matrix_predicted_rows_true_columns': image_matrix.tolist(),
                        'priority_classes': {name: {key: image_classes[name][key]
                                                   for key in ('tp_pixels', 'fp_pixels', 'fn_pixels')}
                                             for name in CLASS_NAMES},
                    })
            if progress is not None:
                progress(min(offset + int(batch), len(rows)), len(rows))
    finally:
        network.train(was_training)
    result = confusion_metrics(matrix)
    result.update({
        'images': len(rows), 'split': 'val', 'imgsz': list(input_shape),
        'class_names': list(CLASS_NAMES), 'network_output_channels': 4,
        'thresholds': dict(zip(CLASS_NAMES, thresholds_list)), 'threshold_comparison': 'greater_than_or_equal',
        'mask_encoding': mask_encoding, 'ignored_pixels': ignored_pixels,
        'ground_truth': 'Original human ADE masks; reconstructed predictions at original image resolution',
        'automatic_targets_used': 0, 'test_used_for_selection': False,
        'elapsed_seconds': time.perf_counter() - started,
    })
    if include_per_image:
        result['per_image'] = per_image
    return result

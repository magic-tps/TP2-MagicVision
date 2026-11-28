"""Validation-only threshold calibration for four independent foreground scores.

Raw 0.5 remains the comparable reference. A single network pass evaluates a
uniform grid; a per-class proposal is then evaluated jointly from temporary
float32 probability caches. These fitted validation metrics are not independent
evaluation and do not automatically promote, deploy or export any policy.
"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image
import torch

from evaluation.four_class_eval import (
    CLASS_NAMES, _shape, _threshold_tensor, _validate_row,
    confusion_metrics, preprocess_rgb, reconstruct_four_class_logits,
    remap_ade150_mask,
)


DEFAULT_UNIFORM_THRESHOLDS = tuple([index / 10 for index in range(1, 10)] + [.95, .975, .99])


def _grid(uniform_thresholds):
    values = sorted(set([float(value) for value in uniform_thresholds] + [.5]))
    if not values or not np.isfinite(values).all() or any(value < 0 or value > 1 for value in values):
        raise ValueError('Uniform thresholds must be finite probabilities in [0,1]')
    return values


def _probability_samples(probabilities, truth):
    probabilities, truth = np.asarray(probabilities), np.asarray(truth)
    if probabilities.ndim != 3 or probabilities.shape[0] != 4 or probabilities.shape[1:] != truth.shape:
        raise ValueError('Expected four original-coordinate probability maps [4,H,W] and truth [H,W]')
    if not np.issubdtype(probabilities.dtype, np.floating) or not np.isfinite(probabilities).all():
        raise ValueError('Probabilities must be finite floating point')
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Probabilities must be in [0,1]')
    if not np.issubdtype(truth.dtype, np.integer) or np.any((truth != 255) & ((truth < 0) | (truth > 4))):
        raise ValueError('Truth must contain BG0, foreground1..4 or ignore255')
    valid = truth != 255
    return np.ascontiguousarray(probabilities[:, valid], dtype=np.float32), truth[valid].astype(np.uint8), int((~valid).sum())


def decode_probability_scores(scores, thresholds=.5):
    """Pure joint decoder for [4,N] or [4,H,W] scores; returns encoded mask IDs.

    Per-class thresholds can reject the globally greatest score while accepting
    a different class. The greatest accepted score wins, with first-channel ties.
    """
    scores = np.asarray(scores)
    if scores.ndim < 2 or scores.shape[0] != 4 or not np.issubdtype(scores.dtype, np.floating):
        raise ValueError('Expected floating-point probability scores with first dimension four')
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Scores must be finite probabilities in [0,1]')
    threshold_values = _threshold_tensor(thresholds, 'cpu').numpy().reshape((4,) + (1,) * (scores.ndim - 1))
    accepted = np.where(scores >= threshold_values, scores, -1)
    labels = accepted.argmax(0).astype(np.uint8) + 1
    labels[np.max(accepted, axis=0) < 0] = 0
    return labels


def _matrix(prediction, truth):
    return np.bincount((prediction.astype(np.int64) * 5 + truth).ravel(), minlength=25).reshape(5, 5)


def _result(matrix, thresholds):
    result = confusion_metrics(matrix)
    result['thresholds'] = dict(zip(CLASS_NAMES, [float(value) for value in thresholds]))
    return result


def propose_per_class_thresholds(uniform_results):
    """Propose each class's best IoU threshold from full competing-class runs.

    A tie keeps the candidate nearest 0.5, then the greater threshold. Joint
    vector metrics must still be computed: classes can exchange winning pixels.
    """
    if not uniform_results:
        raise ValueError('Supply at least one uniform-grid result')
    proposed, evidence = {}, {}
    for name in CLASS_NAMES:
        selected = max(uniform_results, key=lambda row: (
            row['classes'][name]['iou'], -abs(row['uniform_threshold'] - .5), row['uniform_threshold']))
        proposed[name] = selected['uniform_threshold']
        evidence[name] = {
            'threshold': selected['uniform_threshold'],
            'class_iou_at_uniform_threshold': selected['classes'][name]['iou'],
            'class_f1_at_uniform_threshold': selected['classes'][name]['f1'],
        }
    return proposed, evidence


def propose_precision_thresholds(uniform_results, precision_target=.90, fallback_threshold=.99):
    """Maximize each class's recall among uniform P>=target and TP>0 runs.

    An absent eligible candidate is explicitly unmet and receives the fixed
    fallback threshold, not a claim that the requested precision was achieved.
    Full joint decoding must verify the proposal again because winners change.
    """
    if not uniform_results:
        raise ValueError('Supply at least one uniform-grid result')
    proposed, evidence = {}, {}
    for name in CLASS_NAMES:
        eligible = [row for row in uniform_results if row['classes'][name]['precision'] >= precision_target
                    and row['classes'][name]['tp_pixels'] > 0]
        if eligible:
            selected = max(eligible, key=lambda row: (
                row['classes'][name]['recall'], row['classes'][name]['precision'],
                -abs(row['uniform_threshold'] - .5), row['uniform_threshold']))
            threshold = selected['uniform_threshold']
            chosen = selected['classes'][name]
        else:
            threshold, chosen = fallback_threshold, None
        proposed[name] = threshold
        evidence[name] = {
            'threshold': threshold, 'eligible_uniform_candidate_found': bool(eligible),
            'unmet_in_uniform_grid': not bool(eligible), 'fallback_used': not bool(eligible),
            'fallback_threshold': fallback_threshold if not eligible else None,
            'eligible_uniform_candidates': len(eligible),
            'precision_at_selected_uniform_threshold': chosen['precision'] if chosen is not None else None,
            'recall_at_selected_uniform_threshold': chosen['recall'] if chosen is not None else None,
            'tp_pixels_at_selected_uniform_threshold': chosen['tp_pixels'] if chosen is not None else None,
        }
    return proposed, evidence


def _precision_profile(thresholds, evidence, matrix, precision_target=.90):
    metrics = _result(matrix, [thresholds[name] for name in CLASS_NAMES])
    checks = {}
    for name in CLASS_NAMES:
        observed = metrics['classes'][name]
        meets_precision = observed['precision'] >= precision_target
        has_true_positives = observed['tp_pixels'] > 0
        checks[name] = {
            'precision': observed['precision'], 'recall': observed['recall'],
            'tp_pixels': observed['tp_pixels'], 'fp_pixels': observed['fp_pixels'],
            'precision_at_least_target': meets_precision, 'has_true_positives': has_true_positives,
            'passed': meets_precision and has_true_positives,
        }
    return {
        'thresholds': thresholds, 'precision_target': precision_target, 'requires_tp_pixels_greater_than': 0,
        'selection_method': 'Per-class maximum recall among uniform-grid runs with P>=0.90 and TP>0; fixed0.99 fallback if none; then exact joint vector reevaluation',
        'selection_evidence': evidence, 'metrics': metrics, 'joint_precision_checks': checks,
        'uniform_unmet_classes': [name for name in CLASS_NAMES if evidence[name]['unmet_in_uniform_grid']],
        'joint_unmet_classes': [name for name in CLASS_NAMES if not checks[name]['passed']],
        'joint_all_classes_passed': all(check['passed'] for check in checks.values()),
        'used_for_miou_selection': False, 'automatic_promotion': False,
        'metric_scope': 'Informational precision profile on the same internal validation calibration samples only',
        'independent_evaluation': False, 'test_used': False,
    }


def calibrate_probability_maps(samples, uniform_thresholds=DEFAULT_UNIFORM_THRESHOLDS, *, cache_dir=None,
                               include_precision_profile=False):
    """Fit thresholds from a single iterable of (float [4,H,W], mask [H,W]).

    Exact float32 scores and valid targets are spooled into a fresh temporary
    directory. RAM is bounded by one original photograph, independent of the
    validation count; caches are removed on completion or failure. Supplied
    arrays must already be sigmoid probabilities reconstructed at original HxW.
    ``include_precision_profile`` adds a separate P>=0.90 profile using the same
    cache, without adding any candidate to mIoU policy selection.
    """
    grid = _grid(uniform_thresholds)
    matrices = [np.zeros((5, 5), dtype=np.int64) for _ in grid]
    images, ignored_pixels, cache_bytes = 0, 0, 0
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with TemporaryDirectory(prefix='four_class_val_calibration_', dir=cache_dir) as temporary:
        cached = []
        for images, (probabilities, truth) in enumerate(samples, 1):
            scores, target, ignored = _probability_samples(probabilities, truth)
            ignored_pixels += ignored
            # For uniform thresholds, thresholding the largest score is exactly
            # equivalent to the four-class competition decoder, including ties.
            greatest = scores.max(0)
            winner = scores.argmax(0).astype(np.uint8) + 1
            for index, threshold in enumerate(grid):
                prediction = np.where(greatest >= np.float32(threshold), winner, 0).astype(np.uint8)
                matrices[index] += _matrix(prediction, target)
            path = Path(temporary) / f'{images:06d}.npz'
            np.savez(path, scores=scores, truth=target)
            cached.append(path)
            cache_bytes += path.stat().st_size
        if not images:
            raise ValueError('Supply at least one validation probability map')
        uniform_results = []
        for threshold, matrix in zip(grid, matrices):
            result = _result(matrix, [threshold] * 4)
            result['uniform_threshold'] = threshold
            uniform_results.append(result)
        proposed, evidence = propose_per_class_thresholds(uniform_results)
        joint_matrix = np.zeros((5, 5), dtype=np.int64)
        precision_matrix = np.zeros((5, 5), dtype=np.int64)
        if include_precision_profile:
            precision_thresholds, precision_evidence = propose_precision_thresholds(uniform_results)
        for path in cached:
            with np.load(path, allow_pickle=False) as record:
                scores, target = record['scores'], record['truth']
                prediction = decode_probability_scores(scores, proposed)
                joint_matrix += _matrix(prediction, target)
                if include_precision_profile:
                    precision_prediction = decode_probability_scores(scores, precision_thresholds)
                    precision_matrix += _matrix(precision_prediction, target)
    best_uniform = max(uniform_results, key=lambda row: (
        row['priority4_miou'], -abs(row['uniform_threshold'] - .5), row['uniform_threshold']))
    vector_result = _result(joint_matrix, [proposed[name] for name in CLASS_NAMES])
    report = {
        'images': images, 'ignored_pixels': ignored_pixels, 'class_names': list(CLASS_NAMES),
        'network_output_channels': 4, 'background': 'implicit', 'activation': 'sigmoid',
        'threshold_comparison': 'greater_than_or_equal',
        'uniform_threshold_grid': grid, 'uniform_results': uniform_results,
        'raw_0_5': next(result for result in uniform_results if result['uniform_threshold'] == .5),
        'best_uniform': best_uniform,
        'per_class_proposal': {
            'thresholds': proposed, 'selection_evidence': evidence, 'metrics': vector_result,
            'selection_method': 'Per-class IoU maximum among uniform-grid runs, then exact joint vector reevaluation',
        },
        'probability_cache': {'dtype': 'float32', 'temporary_bytes': cache_bytes, 'removed': True},
        'calibration_used_for_fit': True, 'independent_evaluation': False,
        'interpretation': 'Thresholds and reported selection metrics use the same validation samples; results are validation calibration, not independent or test performance',
        'automatic_promotion': False, 'test_used_for_selection': False,
        'elapsed_seconds': time.perf_counter() - started,
    }
    if include_precision_profile:
        report['precision_0_90_proposal'] = _precision_profile(precision_thresholds, precision_evidence, precision_matrix)
    return report


@torch.inference_mode()
def calibrate_model(network, rows, device, imgsz=640, batch=4,
                    uniform_thresholds=DEFAULT_UNIFORM_THRESHOLDS, *,
                    mask_encoding='four_class', cache_dir=None, progress=None, include_precision_profile=False):
    """One validation network pass, uniform grid, and exact joint vector proposal.

    Like ``evaluate_model``, accepts only dense original human ADE validation
    rows, and restores the network's prior training mode. ``progress(done,total)``
    reports inference completion. No test rows, old LVIS or automatic GT enter.
    """
    rows = list(rows)
    if not rows or int(batch) < 1:
        raise ValueError('Supply nonempty validation rows and a positive batch size')
    shape = _shape(imgsz)
    if any(size % 32 for size in shape):
        raise ValueError('Input dimensions must be positive multiples of 32')
    if mask_encoding not in ('ade150', 'four_class'):
        raise ValueError('mask_encoding must be ade150 or four_class')
    _grid(uniform_thresholds)
    for row in rows:
        _validate_row(row)
    device, was_training = torch.device(device), network.training
    network.eval()
    network_batches = 0

    def samples():
        nonlocal network_batches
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
                targets.append(remap_ade150_mask(truth) if mask_encoding == 'ade150' else truth)
                photographs.append(preprocess_rgb(rgb, shape))
            logits = network(torch.stack(photographs).to(device))
            network_batches += 1
            expected_shape = (len(subset), 4, shape[0] // 8, shape[1] // 8)
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected_shape:
                actual = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
                raise ValueError(f'Expected raw four-logit output {expected_shape}; got {actual}')
            for index, truth in enumerate(targets):
                probabilities = reconstruct_four_class_logits(logits[index:index + 1], truth.shape, shape).sigmoid()[0]
                yield probabilities.cpu().numpy(), truth
            if progress is not None:
                progress(min(offset + int(batch), len(rows)), len(rows))
    try:
        result = calibrate_probability_maps(samples(), uniform_thresholds, cache_dir=cache_dir,
                                            include_precision_profile=include_precision_profile)
    finally:
        network.train(was_training)
    result.update({
        'split': 'val', 'imgsz': list(shape), 'mask_encoding': mask_encoding,
        'network_passes_per_image': 1, 'network_batches': network_batches,
        'ground_truth': 'Original human ADE masks; four sigmoid scores reconstructed at original image resolution',
        'automatic_targets_used': 0,
    })
    return result

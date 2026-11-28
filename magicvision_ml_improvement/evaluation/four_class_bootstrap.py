"""Paired photograph bootstrap of four-class mIoU changes on validation only.

Each replicate aggregates TP/FP/FN after resampling complete matched source
photographs. It does not average per-image IoUs, resample individual pixels or
correct for selecting the checkpoint and thresholds on overlapping validation.
"""
from __future__ import annotations

import numpy as np

from evaluation.four_class_eval import CLASS_NAMES


def _indexed(records):
    result = {}
    for record in records:
        identity = record.get('id')
        if not isinstance(identity, str) or not identity or identity in result:
            raise ValueError('Every bootstrap photograph requires a unique nonempty ID')
        result[identity] = record
    return result


def _counts(records):
    values = []
    for record in records:
        counts = [[record['priority_classes'][name][metric]
                   for metric in ('tp_pixels', 'fp_pixels', 'fn_pixels')] for name in CLASS_NAMES]
        array = np.asarray(counts)
        if array.shape != (4, 3) or not np.issubdtype(array.dtype, np.integer) or np.any(array < 0):
            raise ValueError('Bootstrap requires nonnegative integer TP/FP/FN for exactly four classes')
        values.append(array)
    return np.asarray(values, dtype=np.int64)


def _miou(counts):
    counts = np.asarray(counts)
    union = counts.sum(axis=-1)
    iou = np.divide(counts[..., 0], union, out=np.zeros_like(union, dtype=np.float64), where=union > 0)
    return iou.mean(axis=-1)


def verify_source_per_image(source_records, benchmark_rows, source_metrics):
    """Bind the stored source580 counts to the immutable benchmark manifest."""
    source, benchmark = _indexed(source_records), _indexed(benchmark_rows)
    if set(source) != set(benchmark):
        raise ValueError('Source per-image IDs differ from fixed validation benchmark')
    ordered = []
    for identity in sorted(benchmark):
        old, row = source[identity], benchmark[identity]
        if old.get('image_sha256') != row.get('sha256') or old.get('mask_sha256') != row.get('mask_sha256'):
            raise ValueError('Source per-image photograph or GT-mask hash differs: ' + identity)
        ordered.append(old)
    totals = _counts(ordered).sum(0)
    declared = _counts([{'priority_classes': source_metrics['priority4']['classes']}])[0]
    if not np.array_equal(totals, declared):
        raise ValueError('Source per-image counts do not sum to its declared benchmark metrics')
    if not np.isclose(_miou(totals), source_metrics['priority4']['priority4_miou'], rtol=0, atol=1e-12):
        raise ValueError('Source declared four-class mIoU differs from its per-image counts')
    return len(ordered)


def paired_bootstrap_miou(candidate_records, source_records, *, resamples=1000,
                          seed=20261119, expected_images=580):
    """Return candidate-minus-source mIoU and paired percentile95% interval.

    Records must match by exact ID, image hash, original GT-mask hash and class
    support. Resampling indices are shared by the candidate and source models.
    """
    candidate, source = _indexed(candidate_records), _indexed(source_records)
    if not candidate or set(candidate) != set(source):
        raise ValueError('Paired bootstrap requires the same nonempty photograph IDs')
    if expected_images is not None and len(candidate) != expected_images:
        raise ValueError(f'Expected {expected_images} paired validation photographs, found {len(candidate)}')
    if int(resamples) < 1:
        raise ValueError('Bootstrap resamples must be positive')
    identities = sorted(candidate)
    for identity in identities:
        new, old = candidate[identity], source[identity]
        for field in ('image_sha256', 'mask_sha256'):
            checksum = new.get(field)
            if not isinstance(checksum, str) or len(checksum) != 64 or checksum != old.get(field):
                raise ValueError('Paired bootstrap requires matching photograph and GT-mask hashes: ' + identity)
    candidate_counts = _counts([candidate[identity] for identity in identities])
    source_counts = _counts([source[identity] for identity in identities])
    if not np.array_equal(candidate_counts[..., 0] + candidate_counts[..., 2],
                          source_counts[..., 0] + source_counts[..., 2]):
        raise ValueError('Paired bootstrap requires identical per-image foreground GT support')
    candidate_miou, source_miou = float(_miou(candidate_counts.sum(0))), float(_miou(source_counts.sum(0)))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(identities), size=(int(resamples), len(identities)))
    sampled_candidate = _miou(candidate_counts[indices].sum(1))
    sampled_source = _miou(source_counts[indices].sum(1))
    delta = sampled_candidate - sampled_source
    interval = np.percentile(delta, [2.5, 97.5]).tolist()
    return {
        'images': len(identities), 'resamples': int(resamples), 'seed': int(seed),
        'unit': 'Whole matched original validation photograph; shared sampling indices for both models',
        'metric': 'Four-class mIoU computed from aggregated TP/FP/FN; empty class union contributes zero',
        'candidate_priority4_miou': candidate_miou, 'source_priority4_miou': source_miou,
        'delta_priority4_miou': candidate_miou - source_miou,
        'delta_priority4_miou_percentile95': interval,
        'matched_ids_and_photo_mask_hashes': True, 'matched_per_image_gt_support': True,
        'validation_only': True, 'independent_evaluation': False, 'selection_bias_adjusted': False,
        'selection_caveat': 'Checkpoint and thresholds were selected using overlapping validation; this interval describes matched validation-photograph variability and does not correct that selection or establish independent test improvement',
        'statistical_promotion_used': False, 'automatic_promotion': False, 'test_used': False,
    }

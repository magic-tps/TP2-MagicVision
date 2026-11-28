"""Whole-component negative verification without creating foreground pixels.

The fixed experiment grid is registered before reading validation probabilities.
This module is CPU-only and contains no model inference or training targets.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID_FEATURES = ('mean', 'p25', 'median')
GRID_CUTOFFS = (.01, .025, .05, .1, .2, .4)
FEATURES = ('mean', 'p25', 'median', 'p50', 'p75', 'fraction_above_0.05', 'fraction_above_0.1', 'fraction_above_0.5')


def _inputs(baseline_mask, expert_probability):
    baseline = np.asarray(baseline_mask)
    probability = np.asarray(expert_probability)
    if baseline.ndim != 2 or probability.shape != baseline.shape:
        raise ValueError('Expected matching two-dimensional foreground and probability maps')
    if baseline.dtype != np.bool_:
        if not np.issubdtype(baseline.dtype, np.integer) or not np.isin(baseline, (0, 1, 255)).all():
            raise ValueError('Baseline must be accepted bool foreground or integer IDs {0,1,255}; unknown255 is excluded')
    if (not np.issubdtype(probability.dtype, np.floating) or not np.isfinite(probability).all()
            or np.any(probability < 0) or np.any(probability > 1)):
        raise ValueError('Expert values must be finite floating probabilities in [0,1]')
    return np.ascontiguousarray(baseline == 1, dtype=np.uint8), probability


def component_features(baseline_mask, expert_probability):
    """Return an 8-connected ID map and feature dictionaries for foreground only.

    Background/unknown pixels are never included in component scores. This can
    be cached to compare a fixed grid without recomputing component geometry.
    """
    binary, probability = _inputs(baseline_mask, expert_probability)
    if binary.size == 0 or not binary.any():
        return np.zeros(binary.shape, dtype=np.int32), []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    records = []
    for component in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[component])
        local_labels = labels[y:y + height, x:x + width]
        scores = probability[y:y + height, x:x + width][local_labels == component]
        p25, p50, p75 = np.quantile(scores, [.25, .5, .75])
        records.append({'component_id': component, 'area': area, 'bbox_xywh': [x, y, width, height],
            'mean': float(scores.mean(dtype=np.float64)), 'p25': float(p25), 'median': float(p50),
            'p50': float(p50), 'p75': float(p75),
            'fraction_above_0.05': float(np.mean(scores > .05)),
            'fraction_above_0.1': float(np.mean(scores > .1)),
            'fraction_above_0.5': float(np.mean(scores > .5))})
    return labels, records


def apply_component_features(labels, records, feature, cutoff, min_area=0):
    """Apply a decision to previously computed whole-component geometry."""
    if feature not in FEATURES:
        raise ValueError('Unknown component feature: ' + str(feature))
    if not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError('Cutoff must be finite and lie in [0,1]')
    if not isinstance(min_area, (int, np.integer)) or min_area < 0:
        raise ValueError('min_area must be a nonnegative integer')
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError('Expected a nonnegative two-dimensional component ID map')
    accepted = np.zeros(int(labels.max(initial=0)) + 1, dtype=np.bool_)
    for row in records:
        component = row['component_id']
        if not isinstance(component, (int, np.integer)) or component < 1 or component >= len(accepted):
            raise ValueError('Component metadata differs from its ID map')
        accepted[component] = row['area'] >= min_area and row[feature] >= cutoff
    return accepted[labels]


def apply_component_veto(baseline_mask, expert_probability, feature, cutoff, min_area=0):
    """Keep or remove entire baseline components; never add or trim their pixels.

    Baseline input is a bool foreground mask, or {0,1,255} integer map where
    unknown255 is excluded. Output is always bool. min_area is a source-photo
    pixel count; the registered primary experiment uses zero (no size filter).
    """
    labels, records = component_features(baseline_mask, expert_probability)
    return apply_component_features(labels, records, feature, cutoff, min_area)


def register_grid(path):
    """Write an immutable small-grid protocol without inspecting predictions."""
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError('Do not overwrite a preregistered component grid')
    policy = ROOT / 'reports/priority4_public_evaluation/consensus_v1_pixel_policy.json'
    manifest = ROOT / 'datasets/verified_trash_train_v1/manifest.jsonl'
    with policy.open('rb') as stream:
        policy_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    with manifest.open('rb') as stream:
        manifest_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    value = {'registered_at': datetime.now(timezone.utc).isoformat(),
        'hypothesis': 'Component-level negative verification preserves complete baseline regions while rejecting unsupported false components.',
        'connectivity': 8, 'baseline_bin_threshold': .553, 'baseline_pixel_policy_sha256': policy_sha,
        'data_manifest_sha256': manifest_sha, 'selection_split': 'val', 'validation_original_photographs': 257,
        'grid': [{'feature': feature, 'cutoff': cutoff, 'min_area': 0}
                 for feature in GRID_FEATURES for cutoff in GRID_CUTOFFS],
        'selection_gate': {'precision_not_lower_than_baseline': True,
            'false_positive_pixels_not_higher_than_baseline': True,
            'minimum_fraction_of_baseline_recall': .98,
            'negative_image_positive_rate_not_higher_than_baseline': True,
            'negative_image_positive_pixel_minimum': 8},
        'selection_order': ['maximum recall among eligible candidates', 'maximum precision', 'fixed grid order'],
        'component_feature_predictions_seen_before_registration': False,
        'previous_LVIS_281_test_is_historical_already_seen': True,
        'previous_LVIS_281_test_allowed_for_new_selection': False,
        'adds_foreground_pixels': False, 'automatic_training_targets_used': 0,
        'deployment_approval': False,
        'note': 'The experiment is an inference ablation selected on validation. A validation win is not independent-test or Android acceptance.'}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register-grid', type=Path, required=True)
    options = parser.parse_args()
    result = register_grid(options.register_grid)
    print(json.dumps({'registered': str(options.register_grid), 'alternatives': len(result['grid'])}))

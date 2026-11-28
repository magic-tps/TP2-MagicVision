"""CPU-only whole-box trash10 veto from cached native semantic confidence.

No coordinates, detector scores, or other class outputs are changed. The runner
uses only frozen VAL257 caches and the 60 settings registered before results.
It never runs a neural network or opens held-out audit/test photographs.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'evaluation')]
from public_priority_segmentation import sha, save_json
from verified_data import POLICY, read
from integral_detector_trash_data import selected_originals
from integral_actual_detector_video import score

REPORT = ROOT / 'reports/integral_optimization_20261118'
REGISTRATION = REPORT / 'detector_semantic_fusion_preregistration.json'
DETECTOR_PREDICTIONS = REPORT / 'integral_detector_trash_val.predictions.json'
CACHE = REPORT / 'trash_component_validation/cache'
SEMANTIC_SHA = '65ecf5868462685379ef9ef4f1c484867980c3736cd299cf0665b2d25c49235d'
DETECTOR_THRESHOLDS = (.05, .10, .15, .20, .30)
SEMANTIC_THRESHOLDS = (.50, .75, .90, .985)
FRACTIONS = (.01, .05, .10)


def build_integrals(score_bins, thresholds=SEMANTIC_THRESHOLDS):
    """Four binary integral images; score0 always denotes a non-trash pixel."""
    score_bins = np.asarray(score_bins)
    if score_bins.ndim != 2 or not np.issubdtype(score_bins.dtype, np.integer):
        raise ValueError('Expected a two-dimensional integer semantic score raster')
    if score_bins.size and (score_bins.min() < 0 or score_bins.max() > 999):
        raise ValueError('Expected native confidence bins in0..999')
    result = {}
    for threshold in thresholds:
        if not 0 < threshold <= .999:
            raise ValueError('Semantic threshold must be in(0,.999]')
        cutoff = int(math.ceil(float(threshold)*1000 - 1e-12))
        mask = np.ascontiguousarray(score_bins >= cutoff, dtype=np.uint8)
        result[threshold] = cv2.integral(mask, sdepth=cv2.CV_32S)
    return result


def fuse_detections(detections, integral, raster_shape, detector_threshold=.05,
                    minimum_fraction=.01, minimum_pixels=8, trash_class_id=10):
    """Return original accepted objects, without altering geometry or scores.

    Each normalized detection is [x1,y1,x2,y2,confidence] or adds class_id as
    its sixth value. Five-field inputs are scoped to trash10. Six-field inputs
    from other classes are preserved verbatim, including their original order.
    """
    height, width = map(int, raster_shape)
    integral = np.asarray(integral)
    if height <= 0 or width <= 0 or integral.shape != (height+1, width+1):
        raise ValueError('Integral image and semantic raster dimensions differ')
    if not 0 <= detector_threshold <= 1 or not 0 <= minimum_fraction <= 1 or minimum_pixels < 0:
        raise ValueError('Invalid detector threshold or semantic support limits')
    kept = []
    for detection in detections:
        if len(detection) not in (5, 6):
            raise ValueError('Expected five or six detection values')
        if len(detection) == 6 and detection[5] != trash_class_id:
            kept.append(detection)
            continue
        values = np.asarray(detection[:5], dtype=float)
        if not np.isfinite(values).all():
            continue
        x1, y1, x2, y2, confidence = values
        if confidence < detector_threshold or x2 <= x1 or y2 <= y1:
            continue
        left = min(width, max(0, math.floor(x1*width)))
        top = min(height, max(0, math.floor(y1*height)))
        right = min(width, max(0, math.ceil(x2*width)))
        bottom = min(height, max(0, math.ceil(y2*height)))
        area = (right-left)*(bottom-top)
        if right <= left or bottom <= top or area <= 0:
            continue
        pixels = (int(integral[bottom, right]) - int(integral[top, right])
                  - int(integral[bottom, left]) + int(integral[top, left]))
        if pixels >= minimum_pixels and pixels/area >= minimum_fraction:
            kept.append(detection)
    return kept


def verify_registration():
    registered = read(REGISTRATION)
    expected = {'detector_threshold': list(DETECTOR_THRESHOLDS),
                'semantic_threshold': list(SEMANTIC_THRESHOLDS),
                'minimum_fraction': list(FRACTIONS), 'minimum_pixels': 8, 'configurations': 60}
    if registered['grid'] != expected:
        raise ValueError('Pre-result registered 60-setting grid changed')
    gate = registered['evaluation']
    if (gate['images'], gate['iou'], gate['precision_minimum'], gate['recall_minimum'],
        gate['false_positive_boxes_maximum'], gate['negative_photos_detected_maximum']) != (257, .5, .9, .25, 9, 2):
        raise ValueError('Immutable P90/R25/FP9/negative2 gate changed')
    return registered


def _setting_key(detector, semantic, fraction):
    return f'det{detector:g}_sem{semantic:g}_fraction{fraction:g}'


def run(output=REPORT / 'detector_semantic_fusion.json'):
    registered = verify_registration()  # Required BEFORE cache scoring.
    registration_sha = sha(REGISTRATION)
    policy_sha = sha(POLICY)
    cache_plan_path = CACHE.parent / 'registered_plan.json'
    cache_plan = read(cache_plan_path)
    if cache_plan['selection_split'] != 'val' or cache_plan['images'] != 257 or cache_plan['L_weights_sha256'] != SEMANTIC_SHA:
        raise ValueError('Semantic cache provenance/scope changed')
    if cache_plan['source_policy_sha256'] != policy_sha:
        raise ValueError('Original source policy differs from semantic cache provenance')
    original_rows, provenance = selected_originals()
    selected = [r for r in original_rows if r['split'] == 'val']
    predictions, baseline = read(DETECTOR_PREDICTIONS), read(REPORT / 'actual_trash_detector.predictions.json')
    identifiers = {r['id'] for r in selected}
    if len(selected) != 257 or set(predictions) != identifiers or set(baseline) != identifiers:
        raise ValueError('Predictions differ from frozen VAL257 original image set')
    definitions = list(product(DETECTOR_THRESHOLDS, SEMANTIC_THRESHOLDS, FRACTIONS))
    fused = {setting: {} for setting in definitions}
    truth, ignored, cache_hashes = {}, {}, {}
    negative_ids = [r['id'] for r in selected if r['verified_negative']]
    for row in selected:
        image_id, width, height = row['id'], row['width'], row['height']
        path = CACHE / (image_id + '__original__L.npz')
        cache_hashes[path.name] = sha(path)
        with np.load(path, allow_pickle=False) as cached:
            score_bins = cached['score_bins']
        if score_bins.dtype != np.uint16 or score_bins.shape != (height, width):
            raise ValueError('Native cached semantic raster differs from original image dimensions')
        integrals = build_integrals(score_bins)
        for semantic, fraction in product(SEMANTIC_THRESHOLDS, FRACTIONS):
            supported = fuse_detections(predictions[image_id], integrals[semantic], (height, width),
                                        detector_threshold=0, minimum_fraction=fraction, minimum_pixels=8)
            for detector in DETECTOR_THRESHOLDS:
                fused[(detector, semantic, fraction)][image_id] = [p for p in supported if p[4] >= detector]
        truth[image_id] = np.array([[x/width, y/height, (x+w)/width, (y+h)/height]
                                   for x, y, w, h in row['target_boxes']]).reshape(-1, 4)
        ignored[image_id] = np.zeros((0, 4))
    results = []
    for detector, semantic, fraction in definitions:
        setting = (detector, semantic, fraction)
        values = fused[setting]
        metrics = score(values, truth, ignored, .5, 0)
        negative_count = sum(bool(values[image_id]) for image_id in negative_ids)
        metrics.update({'setting': _setting_key(*setting), 'detector_threshold': detector,
                        'semantic_threshold': semantic, 'minimum_fraction': fraction, 'minimum_pixels': 8,
                        'negative_photos_detected': negative_count,
                        'negative_photo_detection_rate': negative_count/len(negative_ids),
                        'kept_boxes': sum(len(x) for x in values.values())})
        metrics['feasible'] = (metrics['precision'] >= .9 and metrics['recall'] >= .25
                               and metrics['fp'] <= 9 and negative_count <= 2)
        results.append(metrics)
    feasible = [r for r in results if r['feasible']]
    chosen = max(feasible, key=lambda r: (r['recall'], -r['fp'], r['precision'])) if feasible else None
    gate_precision = [r for r in results if r['precision'] >= .9 and r['fp'] <= 9 and r['negative_photos_detected'] <= 2]
    gate_recall = [r for r in results if r['recall'] >= .25]
    summary = {'status': 'val_pass_requires_independent_negative_audit' if chosen else 'rejected_no_feasible_point',
        'registered_at_utc': registered['registered_at_utc'], 'registration_sha256': registration_sha,
        'gate': registered['evaluation'], 'images': 257, 'negative_images': len(negative_ids),
        'ground_truth_boxes': sum(len(x) for x in truth.values()), 'settings_evaluated': len(results),
        'selected_feasible_point': chosen, 'goal_met_on_val': bool(chosen),
        'baseline_original_at0.30': score(baseline, truth, ignored, .5, .3),
        'new_detector_at0.30': score(predictions, truth, ignored, .5, .3),
        'best_recall_with_precision_and_fp_gate': max(gate_precision, key=lambda r: (r['recall'], -r['fp'])) if gate_precision else None,
        'best_precision_with_recall_gate': max(gate_recall, key=lambda r: (r['precision'], -r['fp'])) if gate_recall else None,
        'best_f1_descriptive_only': max(results, key=lambda r: r['f1']), 'grid_results': results,
        'source_provenance': provenance, 'source_policy_sha256': policy_sha,
        'detector_predictions_sha256': sha(DETECTOR_PREDICTIONS),
        'baseline_predictions_sha256': sha(REPORT / 'actual_trash_detector.predictions.json'),
        'semantic_cache_plan_sha256': sha(cache_plan_path), 'semantic_model_sha256': SEMANTIC_SHA,
        'cache_sha256': cache_hashes, 'networks_executed': 0, 'device': 'CPU',
        'test281_used': False, 'background465_used_for_tuning': False, 'background481_opened': False,
        'box_geometry_and_scores_preserved': True, 'other21_class_outputs_modified': False,
        'promoted': False}
    output = Path(output).resolve()
    save_json(output, summary)
    if chosen:
        setting = (chosen['detector_threshold'], chosen['semantic_threshold'], chosen['minimum_fraction'])
        save_json(output.with_suffix('.selected_predictions.json'), fused[setting])
        frozen = {'mode': 'whole_trash_box_semantic_veto', 'class_id': 10,
                  'detector_threshold': chosen['detector_threshold'], 'semantic_threshold': chosen['semantic_threshold'],
                  'minimum_fraction': chosen['minimum_fraction'], 'minimum_pixels': 8,
                  'semantic_native_category_id': 138, 'semantic_score_bins': 'floor(confidence*1000),cap999;0 when winning class is not ashcan',
                  'geometry': registered['geometry'], 'preserve_detector_scores': True, 'other_classes_unchanged': True,
                  'validation_selection_only': True, 'independent481_negative_audit_required': True,
                  'registration_sha256': registration_sha, 'validation_report_sha256': sha(output),
                  'semantic_model_sha256': SEMANTIC_SHA,
                  'detector_model_sha256': read(REPORT / 'integral_detector_trash_val.json')['model_sha256'],
                  'selected_validation_metrics': chosen, 'promoted': False}
        save_json(output.with_name('detector_semantic_fusion_frozen.json'), frozen)
    if sha(POLICY) != policy_sha or sha(REGISTRATION) != registration_sha:
        raise AssertionError('Immutable source policy or preregistration changed')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORT / 'detector_semantic_fusion.json')
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in {'grid_results', 'cache_sha256'}}, indent=2))

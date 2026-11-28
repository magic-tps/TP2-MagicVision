"""Registered CPU ablation: class10 NMS after semantic veto, plus NMS-only.

Runs only on cached VAL257 predictions/maps. Original coordinates and scores
are preserved. No other class is suppressed, moved, scored, or reordered.
"""
from __future__ import annotations
import argparse
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'evaluation')]
from public_priority_segmentation import sha, save_json
from verified_data import POLICY, read
from integral_detector_trash_data import selected_originals
from integral_actual_detector_video import score, overlaps
from integral_detector_semantic_fusion import (REPORT, CACHE, SEMANTIC_SHA, DETECTOR_PREDICTIONS,
    DETECTOR_THRESHOLDS, SEMANTIC_THRESHOLDS, FRACTIONS, build_integrals, fuse_detections)

REGISTRATION = REPORT / 'detector_semantic_fusion_nms_preregistration.json'
NMS_THRESHOLDS = (.3, .5, .7)


def nms_trash_detections(detections, iou_threshold=.5, trash_class_id=10):
    """Stable greedy NMS for trash only, returning original objects/order.

    Five-value inputs are trash10; six-value inputs include class ID. The
    highest original confidence wins; ties choose the earlier original index.
    Suppression is strictly IoU>threshold. Other21 classes bypass every check.
    """
    if not math.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError('NMS IoU threshold must be finite in[0,1]')
    selected, trash = set(), []
    boxes, scores = {}, {}
    for index, detection in enumerate(detections):
        if len(detection) not in (5, 6):
            raise ValueError('Expected five or six detection values')
        if len(detection) == 6 and detection[5] != trash_class_id:
            selected.add(index)
            continue
        values = np.asarray(detection[:5], dtype=np.float64)
        if not np.isfinite(values).all():
            continue
        x1, y1, x2, y2, confidence = values
        with np.errstate(over='ignore', invalid='ignore'):
            area = (x2-x1)*(y2-y1)
        if x2 <= x1 or y2 <= y1 or not np.isfinite(area) or area <= 0:
            continue
        trash.append(index)
        boxes[index], scores[index] = values[:4], float(confidence)
    order = sorted(trash, key=lambda index: (-scores[index], index))
    while order:
        current, rest = order[0], order[1:]
        selected.add(current)
        if not rest:
            break
        others = np.stack([boxes[index] for index in rest])
        box = boxes[current]
        intersection = np.maximum(np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2]), 0).prod(1)
        area = (box[2]-box[0])*(box[3]-box[1])
        union = area + (others[:, 2:]-others[:, :2]).prod(1) - intersection
        ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = [index for index, iou in zip(rest, ious) if iou <= iou_threshold]
    return [detection for index, detection in enumerate(detections) if index in selected]


def verify_registration():
    registered = read(REGISTRATION)
    expected = {'detector_threshold': list(DETECTOR_THRESHOLDS), 'semantic_threshold': list(SEMANTIC_THRESHOLDS),
                'minimum_fraction': list(FRACTIONS), 'minimum_pixels': 8, 'nms_iou': list(NMS_THRESHOLDS),
                'semantic_then_nms_configurations': 180, 'nms_only_configurations': 15, 'total_configurations': 195}
    if registered['grid'] != expected:
        raise ValueError('Preregistered180+15 NMS grid changed')
    gate = registered['gate']
    if (gate['images'], gate['iou'], gate['precision_minimum'], gate['recall_minimum'],
        gate['false_positive_boxes_maximum'], gate['negative_photos_detected_maximum']) != (257, .5, .9, .25, 9, 2):
        raise ValueError('Immutable P90/R25/FP9/negative2 gate changed')
    return registered


def _definition(mode, detector, nms, semantic=None, fraction=None):
    key = f'{mode}:det{detector:g}:nms{nms:g}'
    if mode == 'semantic_then_nms':
        key += f':sem{semantic:g}:fraction{fraction:g}'
    return {'setting': key, 'mode': mode, 'detector_threshold': detector, 'nms_iou': nms,
            'semantic_threshold': semantic, 'minimum_fraction': fraction,
            'minimum_pixels': 8 if mode == 'semantic_then_nms' else None}


def _fp_diagnostic(predictions, truth):
    counts = {'tp': 0, 'duplicate_fp_iou_ge0.5': 0, 'localization_fp_iou0.1_to0.5': 0, 'other_fp_iou_lt0.1': 0}
    for image_id, boxes in predictions.items():
        used, gt = set(), truth[image_id]
        for box in sorted(boxes, key=lambda p: p[4], reverse=True):
            ious = overlaps(box[:4], gt)
            candidates = [i for i, value in enumerate(ious) if value >= .5 and i not in used]
            if candidates:
                used.add(max(candidates, key=lambda i: ious[i]))
                counts['tp'] += 1
            elif ious.max(initial=0) >= .5:
                counts['duplicate_fp_iou_ge0.5'] += 1
            elif ious.max(initial=0) >= .1:
                counts['localization_fp_iou0.1_to0.5'] += 1
            else:
                counts['other_fp_iou_lt0.1'] += 1
    return counts


def run(output=REPORT / 'detector_semantic_fusion_nms.json'):
    registered = verify_registration()  # Required before calculating results.
    registration_sha, policy_sha = sha(REGISTRATION), sha(POLICY)
    cache_plan = read(CACHE.parent / 'registered_plan.json')
    if (cache_plan['selection_split'] != 'val' or cache_plan['images'] != 257
            or cache_plan['L_weights_sha256'] != SEMANTIC_SHA or cache_plan['source_policy_sha256'] != policy_sha):
        raise ValueError('Semantic cache source provenance changed')
    records, provenance = selected_originals()
    records = [r for r in records if r['split'] == 'val']
    predictions = read(DETECTOR_PREDICTIONS)
    if len(records) != 257 or {r['id'] for r in records} != set(predictions):
        raise ValueError('Detector predictions differ from frozen VAL257')
    definitions = [_definition('semantic_then_nms', detector, nms, semantic, fraction)
                   for detector, semantic, fraction, nms in product(DETECTOR_THRESHOLDS, SEMANTIC_THRESHOLDS, FRACTIONS, NMS_THRESHOLDS)]
    definitions += [_definition('nms_only', detector, nms) for detector, nms in product(DETECTOR_THRESHOLDS, NMS_THRESHOLDS)]
    retained = {r['setting']: {} for r in definitions}
    truth, ignored, cache_hashes = {}, {}, {}
    negative_ids = [r['id'] for r in records if r['verified_negative']]
    for row in records:
        image_id, height, width = row['id'], row['height'], row['width']
        cache_path = CACHE / (image_id + '__original__L.npz')
        cache_hashes[cache_path.name] = sha(cache_path)
        with np.load(cache_path, allow_pickle=False) as cached:
            score_bins = cached['score_bins']
        if score_bins.dtype != np.uint16 or score_bins.shape != (height, width):
            raise ValueError('Native semantic raster differs from source image dimensions')
        integrals = build_integrals(score_bins)
        supported = {(semantic, fraction): fuse_detections(predictions[image_id], integrals[semantic],
                     (height, width), detector_threshold=0, minimum_fraction=fraction, minimum_pixels=8)
                     for semantic, fraction in product(SEMANTIC_THRESHOLDS, FRACTIONS)}
        for definition in definitions:
            boxes = supported[(definition['semantic_threshold'], definition['minimum_fraction'])] if definition['mode'] == 'semantic_then_nms' else predictions[image_id]
            boxes = [p for p in boxes if p[4] >= definition['detector_threshold']]
            retained[definition['setting']][image_id] = nms_trash_detections(boxes, definition['nms_iou'])
        truth[image_id] = np.array([[x/width, y/height, (x+w)/width, (y+h)/height]
                                   for x, y, w, h in row['target_boxes']]).reshape(-1, 4)
        ignored[image_id] = np.zeros((0, 4))
    results = []
    for definition in definitions:
        values = retained[definition['setting']]
        metrics = score(values, truth, ignored, .5, 0)
        negative_count = sum(bool(values[image_id]) for image_id in negative_ids)
        metrics.update({**definition, 'negative_photos_detected': negative_count,
                        'negative_photo_detection_rate': negative_count/len(negative_ids),
                        'kept_boxes': sum(len(x) for x in values.values())})
        metrics['feasible'] = (metrics['precision'] >= .9 and metrics['recall'] >= .25
                               and metrics['fp'] <= 9 and negative_count <= 2)
        results.append(metrics)
    rank = lambda r: (r['recall'], -r['fp'], r['precision'], r['mode'] == 'nms_only')
    feasible = [r for r in results if r['feasible']]
    chosen = max(feasible, key=rank) if feasible else None
    by_mode = {}
    for mode in ('semantic_then_nms', 'nms_only'):
        entries = [r for r in results if r['mode'] == mode]
        p90 = [r for r in entries if r['precision'] >= .9 and r['fp'] <= 9 and r['negative_photos_detected'] <= 2]
        r25 = [r for r in entries if r['recall'] >= .25]
        best_r25 = max(r25, key=lambda r: (r['precision'], -r['fp'], r['recall'])) if r25 else None
        by_mode[mode] = {'cases': len(entries), 'feasible_cases': sum(r['feasible'] for r in entries),
                        'best_recall_with_precision_and_fp_gate': max(p90, key=rank) if p90 else None,
                        'best_precision_with_recall_gate': best_r25,
                        'highest_precision_descriptive': max(entries, key=lambda r: (r['precision'], r['recall'])),
                        'best_f1_descriptive': max(entries, key=lambda r: r['f1']),
                        'fp_decomposition_at_best_precision_r25': _fp_diagnostic(retained[best_r25['setting']], truth) if best_r25 else None}
    reference = chosen or by_mode['semantic_then_nms']['best_precision_with_recall_gate']
    paired_control = next((r for r in results if r['mode'] == 'nms_only' and reference
                           and r['detector_threshold'] == reference['detector_threshold'] and r['nms_iou'] == reference['nms_iou']), None)
    result = {'status': 'val_pass_requires_independent481_negative_audit' if chosen else 'rejected_no_feasible_point',
              'registered_at_utc': registered['registered_at_utc'], 'registration_sha256': registration_sha,
              'gate': registered['gate'], 'images': 257, 'ground_truth_boxes': sum(len(v) for v in truth.values()),
              'negative_images': len(negative_ids), 'cases_evaluated': len(results), 'summary_by_mode': by_mode,
              'selected_feasible_point': chosen, 'goal_met_on_val': bool(chosen),
              'paired_nms_only_control': paired_control, 'grid_results': results,
              'detector_predictions_sha256': sha(DETECTOR_PREDICTIONS), 'semantic_model_sha256': SEMANTIC_SHA,
              'cache_sha256': cache_hashes, 'source_provenance': provenance, 'source_policy_sha256': policy_sha,
              'prior_rejected_semantic_report_sha256': sha(REPORT / 'detector_semantic_fusion.json'),
              'original_coordinates_scores_and_other21_ids_preserved': True,
              'networks_executed': 0, 'device': 'CPU', 'test281_used': False,
              'background465_used_for_tuning': False, 'background481_opened': False, 'promoted': False}
    output = Path(output).resolve()
    save_json(output, result)
    if chosen:
        save_json(output.with_suffix('.selected_predictions.json'), retained[chosen['setting']])
        frozen = {'mode': chosen['mode'], 'class_id': 10, 'detector_threshold': chosen['detector_threshold'],
                  'nms_iou': chosen['nms_iou'], 'semantic_threshold': chosen['semantic_threshold'],
                  'minimum_fraction': chosen['minimum_fraction'], 'minimum_pixels': chosen['minimum_pixels'],
                  'nms_rule': registered['nms_rule'], 'geometry': registered['geometry'],
                  'semantic_network_required': chosen['mode'] == 'semantic_then_nms',
                  'semantic_model_sha256': SEMANTIC_SHA if chosen['mode'] == 'semantic_then_nms' else None,
                  'semantic_native_category_id': 138 if chosen['mode'] == 'semantic_then_nms' else None,
                  'semantic_score_bins': 'floor(confidence*1000),cap999;0 when winning class is not ashcan',
                  'detector_model_sha256': read(REPORT / 'integral_detector_trash_val.json')['model_sha256'],
                  'selected_validation_metrics': chosen, 'validation_selection_only': True,
                  'independent481_negative_audit_required': True, 'background481_opened': False,
                  'registration_sha256': registration_sha, 'validation_report_sha256': sha(output), 'promoted': False}
        save_json(output.with_name('detector_semantic_fusion_nms_frozen.json'), frozen)
    if sha(POLICY) != policy_sha or sha(REGISTRATION) != registration_sha:
        raise AssertionError('Source policy or preregistration changed')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORT / 'detector_semantic_fusion_nms.json')
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in {'grid_results', 'cache_sha256'}}, indent=2))

"""Compare original22, untrained-init4 and trained4 on verified detector val.

Three inference caches share the app's global Top100 semantics. Confidence
calibration uses only trained4 validation predictions. This command neither
opens test/audit splits nor exports or deploys models. CPU is the default;
an accelerator must be explicitly requested after training releases it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import torch
from ultralytics import YOLO

from evaluation.four_class_detector_eval import (
    NAMES, MODEL_TO_CANONICAL, _class_score, compare_results, evaluate_predictions,
    predict_model, validate_rows,
)
from training.four_class_detector_model import (
    DEFAULT_PRETRAINED, SOURCE_SHA256, build_detector, classifier_layers, sha256,
)

DEFAULT_DATA = ROOT / 'datasets/verified_detection4_v1/dataset.yaml'
THRESHOLD_GRID = tuple(round(.30 + .025 * index, 3) for index in range(27))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def verify_data(data):
    from scripts.four_class_detector_data import verify_dataset
    return verify_dataset(data)


def load_models(weights, source):
    """Load all three models on CPU; only the last has local four-class fit."""
    source = Path(source).resolve(strict=True)
    if sha256(source) != SOURCE_SHA256:
        raise ValueError('Original22 source must be the pinned REAL22 YOLO26M checkpoint')
    original = YOLO(str(source), task='detect').model.cpu().float()
    if original.model[-1].nc != 22 or any(original.names[index] != name for index, name in zip(MODEL_TO_CANONICAL, NAMES)):
        raise ValueError('Original22 source taxonomy differs from the four-class app projection')
    initial = build_detector(source)
    trained = YOLO(str(weights), task='detect').model.cpu().float()
    if (trained.nc != 4 or trained.model[-1].nc != 4 or trained.yaml['nc'] != 4
            or list(trained.names.values()) != list(NAMES)
            or any(layer.out_channels != 4 for layer in classifier_layers(trained).values())):
        raise ValueError('Trained checkpoint must contain six actual four-class classifier finals')
    metadata = getattr(trained, 'four_class_detector_metadata', {})
    if metadata.get('source_sha256') != SOURCE_SHA256 or metadata.get('source_class_ids') != list(MODEL_TO_CANONICAL):
        raise ValueError('Four-class checkpoint must retain its original22 source/remap provenance')
    for model in (original, initial, trained):
        model.model[-1].end2end = True  # Explicit compatibility for older checkpoint properties.
        model.model[-1].max_det = 300
        model.eval()
    return {'source22': original, 'init4': initial, 'trained4': trained}


def calibrate_thresholds(predictions, rows, *, policy='precision90', precision_target=.90):
    """Fit per-class confidence on candidate val only, with explicit fallback."""
    if policy not in {'precision90', 'f1'} or not math.isfinite(precision_target) or not 0 < precision_target <= 1:
        raise ValueError('Use precision90 or f1 calibration with a finite precision target')
    classes, thresholds = {}, {}
    for class_id, name in enumerate(NAMES):
        candidates = [dict(threshold=value, **_class_score(predictions, rows, class_id, .5, value))
                      for value in THRESHOLD_GRID]
        if policy == 'precision90':
            eligible = [item for item in candidates if item['tp'] > 0 and item['precision'] >= precision_target]
            key = lambda item: (item['recall'], item['precision'], item['f1'], -item['threshold'])
        else:
            eligible = [item for item in candidates if item['tp'] > 0]
            key = lambda item: (item['f1'], item['recall'], item['precision'], -item['threshold'])
        chosen = max(eligible, key=key) if eligible else candidates[0]
        thresholds[name] = chosen['threshold']
        classes[name] = {'threshold': chosen['threshold'], 'target_met': bool(eligible),
                         'fallback_used': not bool(eligible),
                         'unmet_reason': None if eligible else 'No grid candidate has positive TP and satisfies the requested validation criterion; retain fixed0.30',
                         'selected_validation_point': chosen, 'candidates': candidates}
    return {'policy': policy, 'precision_target': precision_target if policy == 'precision90' else None,
            'thresholds': thresholds, 'classes': classes, 'grid': list(THRESHOLD_GRID), 'matching_iou': .5,
            'tie_break': 'Highest recall then precision then F1 for precision policy; F1 then recall then precision for F1 policy; ties keep lower threshold',
            'fit_split': 'val', 'fit_images': len(rows), 'baseline_predictions_used_for_selection': False,
            'test_used': False, 'audit_used': False, 'independent_evaluation': False}


def comparison(source, candidate):
    points = compare_results(source, candidate)
    for name in NAMES:
        for metric in ('ap50', 'ap50_95'):
            old, new = source['classes'][name][metric], candidate['classes'][name][metric]
            points[name][metric] = None if old is None or new is None else new - old
    change = lambda key: (None if source[key] is None or candidate[key] is None else candidate[key] - source[key])
    return {'classes': points, 'map50_change': change('map50_over_four_classes'),
            'map50_95_change': change('map50_95_over_four_classes'),
            'same_validation_signature': source['paired_validation_signature'],
            'same_thresholds': source['thresholds'], 'test_used': False, 'automatic_promotion': False}


def _brief(metrics):
    return {key: metrics[key] for key in ('images', 'thresholds', 'map50_over_four_classes',
                                         'map50_95_over_four_classes', 'classes', 'all_four_classes_have_ground_truth')}


def validate_completed_training(result, result_path, checkpoint_sha):
    """Accept the original short trial or a bound, completed long-run protocol."""
    if (result.get('state') != 'completed' or result.get('best_checkpoint_sha256') != checkpoint_sha
            or result.get('class_names') != list(NAMES) or result.get('class_count') != 4
            or result.get('source_sha256') != SOURCE_SHA256):
        raise ValueError('Finalization requires the completed selected four-class detector checkpoint')
    completed = result.get('epochs_completed')
    if type(completed) is not int:
        raise ValueError('Completed training requires an integer epoch count')
    if result.get('profile') == 'priority4_long100_v1':
        path = Path(result_path).parent / 'protocol.json'
        if not path.is_file() or sha256(path) != result.get('protocol_sha256'):
            raise ValueError('Completed long training requires its unchanged protocol')
        protocol = read_json(path)
        maximum = protocol.get('max_epochs')
        if (protocol.get('profile') != result['profile'] or type(maximum) is not int
                or not 1 <= completed <= maximum <= 1000
                or result.get('requested_epochs') != maximum
                or protocol.get('data_manifest_sha256') != result.get('data_manifest_sha256')
                or protocol.get('source22_sha256') != SOURCE_SHA256
                or protocol.get('class_names') != list(NAMES)
                or protocol.get('initial_checkpoint_sha256') != result.get('initial_checkpoint_sha256')
                or result.get('stop_reason') not in ('maximum_epochs', 'early_stopping')):
            raise ValueError('Completed long training metadata and epoch horizon differ from protocol')
        if protocol.get('completion_policy') == 'full_horizon' and (
                completed != maximum or protocol.get('patience') != 0
                or result.get('patience') != 0 or result.get('stop_reason') != 'maximum_epochs'):
            raise ValueError('Completed full-horizon training must reach every requested epoch')
    elif completed not in range(8, 13):
        raise ValueError('Completed training outside8..12 requires a verified long-run protocol')


def finalize(weights, data, output, *, source=DEFAULT_PRETRAINED, device='cpu', batch=4,
             policy='precision90', precision_target=.90, training_result=None):
    weights, data, output, source = (Path(value).resolve() for value in (weights, data, output, source))
    if output.exists():
        raise FileExistsError('Use a new detector finalization directory: ' + str(output))
    if int(batch) < 1:
        raise ValueError('Batch must be positive')
    if policy not in {'precision90', 'f1'} or not math.isfinite(precision_target) or not 0 < precision_target <= 1:
        raise ValueError('Use precision90 or f1 calibration with a finite precision target')
    result_path = Path(training_result).resolve() if training_result else weights.parents[2] / 'result.json'
    result = read_json(result_path)
    checkpoint_sha = sha256(weights)
    validate_completed_training(result, result_path, checkpoint_sha)
    data_root, all_rows, preparation = verify_data(data)
    if result.get('data_manifest_sha256') != preparation['manifest_sha256']:
        raise ValueError('Completed checkpoint and verified detection dataset differ')
    rows = validate_rows([row for row in all_rows if row['split'] == 'val'], verify_image_hashes=True)
    if any(row['split'] != 'val' for row in rows):
        raise ValueError('Only validation photographs can be predicted or calibrated')
    if sha256(source) != SOURCE_SHA256:
        raise ValueError('Source22 checkpoint checksum mismatch')
    models = load_models(weights, source)
    tracked = {weights, source, result_path, data, data_root / 'manifest.jsonl', data_root / 'preparation.json',
               Path(__file__).resolve(), ROOT / 'evaluation/four_class_detector_eval.py',
               ROOT / 'training/four_class_detector_model.py', ROOT / 'training/four_class_detector_train.py'}
    for name in ('source_identity_receipts.json', 'isolation.json', 'train.txt', 'val.txt'):
        path = data_root / name
        if path.exists():
            tracked.add(path)
    if preparation.get('policy'):
        tracked.add(Path(preparation['policy']).resolve())
    inputs = {str(path): sha256(path) for path in tracked}
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = {'created_utc': datetime.now(timezone.utc).isoformat(), 'class_names': list(NAMES),
        'model_to_canonical22': list(MODEL_TO_CANONICAL), 'source22_sha256': SOURCE_SHA256,
        'trained4_sha256': checkpoint_sha, 'data_manifest_sha256': preparation['manifest_sha256'],
        'validation_images': len(rows), 'source_data_preparation': preparation,
        'source22': 'Original REAL22 pretrained detection model; class0/10/5/13 projection only after global Top100',
        'init4': 'Untrained four-class classifier remap of the same original22, no local four-class optimizer steps',
        'trained4': 'Selected locally fitted four-class detector checkpoint',
        'native_model_output': '[B,300,6] one2one xyxy,score,class; end2end explicitly true on all three models',
        'max_detections': 100, 'topk_scope': 'GlobalTop100 valid rows before source22 projection to the four reported classes',
        'confidence_cache_floor': 0., 'raw_point_threshold': .30, 'threshold_comparison': 'strictly_greater_than_float32',
        'imgsz': 640, 'nms_added': False, 'device': str(device), 'batch': int(batch),
        'ap_protocol': 'Custom greedy IoU AP101 over cached Top100; AP50 and meanAP50:95 use all cached scores>0, point P/R/F1/FP use declared thresholds; distinct from native Ultralytics trainer metrics',
        'annotation_coverage': 'Evaluate each image/class only if original human annotation is exhaustive; unknown class images never add false positives',
        'calibration': 'Trained4 validation predictions only; init4/source22 never select thresholds',
        'test_used': False, 'audit_opened': False, 'automatic_promotion': False,
        'independent_evaluation': False,
        'limitations': ['Checkpoint and thresholds are selected using validation; results are fitted validation, not independent test performance.',
                        'REAL22 source pretraining may have used public source photographs; pretraining exclusion is not claimed.',
                        'Removing classes changes the globalTop100 competition; init4 isolates that effect from subsequent fine-tuning.',
                        'Detection AP and box matching are not semantic pixel IoU or mIoU.'],
        'files_sha256': inputs}
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'status.json', {'state': 'predicting_validation', 'images': len(rows)})
    torch.set_num_threads(2)
    predictions, raw, cache_hashes = {}, {}, {}
    try:
        for role in ('source22', 'init4', 'trained4'):
            network = models[role].to(torch.device(device)).eval()
            predictions[role] = predict_model(network, rows, device=device, imgsz=640, batch=batch,
                class_space='canonical22' if role == 'source22' else 'four_class',
                confidence_floor=0., max_detections=100)
            network.cpu()
            raw[role] = evaluate_predictions(predictions[role], rows, thresholds=.30, iou_threshold=.5)
            cache = {'role': role, 'training_applied': role == 'trained4',
                     'checkpoint_sha256': checkpoint_sha if role == 'trained4' else SOURCE_SHA256,
                     'class_space_before_projection': 'canonical22' if role == 'source22' else 'four_class',
                     'max_detections': 100, 'confidence_floor': 0., 'images': len(rows),
                     'paired_validation_signature': raw[role]['paired_validation_signature'],
                     'photographs_and_annotation_coverage': raw[role]['photographs_and_annotation_coverage'],
                     'predictions': predictions[role], 'test_used': False}
            path = output / f'predictions_{role}_val.json'
            write_json(path, cache)
            cache_hashes[role] = sha256(path)
            write_json(output / f'raw_eval_{role}.json', raw[role])
            write_json(output / 'status.json', {'state': 'predicting_validation', 'role_completed': role,
                                              'elapsed_seconds': time.perf_counter() - started})
        raw_comparisons = {'init4_vs_source22': comparison(raw['source22'], raw['init4']),
                           'trained4_vs_source22': comparison(raw['source22'], raw['trained4']),
                           'trained4_vs_init4': comparison(raw['init4'], raw['trained4'])}
        write_json(output / 'raw_comparisons.json', raw_comparisons)
        calibration = calibrate_thresholds(predictions['trained4'], rows, policy=policy, precision_target=precision_target)
        write_json(output / 'calibration.json', calibration)
        frozen = {'frozen_at': datetime.now(timezone.utc).isoformat(), 'class_names': list(NAMES),
                  'model_to_canonical22': list(MODEL_TO_CANONICAL), 'thresholds': calibration['thresholds'],
                  'checkpoint_sha256': checkpoint_sha, 'data_manifest_sha256': preparation['manifest_sha256'],
                  'paired_validation_signature': raw['trained4']['paired_validation_signature'],
                  'prediction_cache_sha256': cache_hashes['trained4'], 'calibration_sha256': sha256(output / 'calibration.json'),
                  'policy': policy, 'precision_target': precision_target if policy == 'precision90' else None,
                  'class_target_met': {name: value['target_met'] for name, value in calibration['classes'].items()},
                  'matching_iou': .5, 'threshold_comparison': 'strictly_greater_than_float32',
                  'max_detections': 100, 'selection_split': 'val', 'selection_images': len(rows),
                  'baseline_predictions_used_for_selection': False, 'test_used': False, 'audit_used': False,
                  'independent_evaluation': False, 'automatic_promotion': False}
        write_json(output / 'thresholds.json', frozen)  # Freeze before any optional downstream audit.
        frozen_sha = sha256(output / 'thresholds.json')
        calibrated = {role: evaluate_predictions(predictions[role], rows, thresholds=frozen['thresholds'], iou_threshold=.5)
                      for role in ('source22', 'init4', 'trained4')}
        for role, metrics in calibrated.items():
            metrics.update(frozen_thresholds_sha256=frozen_sha, thresholds_fitted_on_same_validation=True,
                           independent_evaluation=False)
            write_json(output / f'calibrated_eval_{role}.json', metrics)
        calibrated_comparisons = {'init4_vs_source22': comparison(calibrated['source22'], calibrated['init4']),
                                  'trained4_vs_source22': comparison(calibrated['source22'], calibrated['trained4']),
                                  'trained4_vs_init4': comparison(calibrated['init4'], calibrated['trained4'])}
        write_json(output / 'calibrated_comparisons.json', calibrated_comparisons)
        for path, checksum in inputs.items():
            if sha256(path) != checksum:
                raise ValueError('Finalization input changed: ' + path)
        if sha256(output / 'thresholds.json') != frozen_sha:
            raise ValueError('Frozen detector thresholds changed during evaluation')
        summary = {'state': 'completed', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'class_names': list(NAMES), 'class_count': 4, 'validation_images': len(rows),
            'source22_sha256': SOURCE_SHA256, 'trained4_sha256': checkpoint_sha,
            'data_manifest_sha256': preparation['manifest_sha256'], 'raw_point_threshold': .30,
            'raw': {role: _brief(metrics) for role, metrics in raw.items()},
            'raw_comparisons': raw_comparisons, 'calibrated': {role: _brief(metrics) for role, metrics in calibrated.items()},
            'calibrated_comparisons': calibrated_comparisons, 'frozen_thresholds': frozen,
            'frozen_thresholds_sha256': frozen_sha, 'prediction_cache_sha256': cache_hashes,
            'init4_trained': False, 'baseline_predictions_used_for_threshold_selection': False,
            'test_used': False, 'audit_opened': False, 'independent_evaluation': False,
            'android_integrated': False, 'automatic_promotion': False,
            'metric_scope': protocol['ap_protocol'], 'limitations': protocol['limitations'],
            'elapsed_seconds': time.perf_counter() - started}
        write_json(output / 'summary.json', summary)
        write_json(output / 'status.json', {'state': 'completed', 'summary': str(output / 'summary.json')})
        artifacts = {str(path): sha256(path) for path in output.glob('*.json')}
        write_json(output / 'artifact_checksums.json', {'inputs_sha256': inputs, 'artifacts_sha256': artifacts,
                                                       'inventory_self_excluded': True})
        return summary
    except BaseException as error:
        write_json(output / 'status.json', {'state': 'failed', 'error': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--policy', choices=('precision90', 'f1'), default='precision90')
    parser.add_argument('--precision-target', type=float, default=.90)
    parser.add_argument('--training-result', type=Path)
    print(json.dumps(finalize(**vars(parser.parse_args())), ensure_ascii=False, indent=2))

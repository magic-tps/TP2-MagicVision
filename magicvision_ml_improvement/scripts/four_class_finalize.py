"""Freeze thresholds on internal validation577 and compare fixed validation580.

No test, Android integration or independent-performance claim is produced.
Run this only after training has finished writing the selected checkpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.four_class_calibration import calibrate_model
from evaluation.four_class_bootstrap import paired_bootstrap_miou, verify_source_per_image
from evaluation.four_class_eval import CLASS_NAMES, evaluate_model, validation_rows
from scripts.four_class_export import load_four_class_checkpoint, sha256


EXPECTED_POLICY_SHA256 = '598ec3aac98ad521aabd944ef1e1c55b131cb5ba5b3455e6ca2d540ab0d4d66a'
EXPECTED_ARCHIVE_SHA256 = '7ff1be44964418441f542a7cc1e1a650e7dc0fc275f5d23252bc9bbdbc977b29'
DEFAULT_DATA_MANIFEST = ROOT / 'datasets/verified_priority4_sigmoid_v1/manifest.jsonl'
DEFAULT_BENCHMARK_MANIFEST = ROOT / 'datasets/verified_ade150_v1/manifest.jsonl'
DEFAULT_SOURCE_METRICS = ROOT / 'reports/integral_optimization_20261118/x_native640/metrics.json'
POLICY = ROOT / 'configs/verified_training_policy.json'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def select_threshold_policy(calibration):
    """Maximize internal577 four-class mIoU, preserving raw0.5 on ties.

    Benchmark580 metrics are deliberately not an argument to this selection.
    A uniform candidate wins a tie against a vector; no per-class regression
    filter or automatic deployment decision is implied by this maximization.
    """
    candidates = [
        {'kind': 'raw_0_5', 'metrics': calibration['raw_0_5']},
        {'kind': 'best_uniform', 'metrics': calibration['best_uniform']},
        {'kind': 'per_class_proposal', 'metrics': calibration['per_class_proposal']['metrics']},
    ]
    for candidate in candidates:
        value = candidate['metrics']['priority4_miou']
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError('Internal calibration returned a non-finite four-class mIoU')
        if set(candidate['metrics']['thresholds']) != set(CLASS_NAMES):
            raise ValueError('Each candidate must declare exactly four class thresholds')
    chosen = max(candidates, key=lambda candidate: candidate['metrics']['priority4_miou'])
    return {
        'selected_kind': chosen['kind'], 'thresholds': dict(chosen['metrics']['thresholds']),
        'internal577_priority4_miou': chosen['metrics']['priority4_miou'],
        'candidates': [{'kind': candidate['kind'], 'thresholds': candidate['metrics']['thresholds'],
                        'internal577_priority4_miou': candidate['metrics']['priority4_miou']} for candidate in candidates],
        'selection_rule': 'Maximum four-foreground-class mIoU on internal validation577 only; ties prefer raw0.5 then uniform then vector',
        'selection_split': 'val', 'selection_images': calibration['images'],
        'benchmark580_used_to_select_thresholds': False, 'test_used_to_select_thresholds': False,
        'calibration_used_for_fit': True, 'independent_evaluation': False,
        'threshold_comparison': 'greater_than_or_equal', 'background': 'implicit', 'activation': 'sigmoid',
        'class_names': list(CLASS_NAMES), 'output_channels': 4,
    }


def _selected_file_hashes(rows):
    expected = {}
    for row in rows:
        for key, checksum in (('image', 'sha256'), ('mask', 'mask_sha256')):
            path = str(Path(row[key]).resolve())
            if path in expected and expected[path] != row[checksum]:
                raise ValueError('Conflicting expected hashes for one validation file')
            expected[path] = row[checksum]
    def verify(item):
        path, checksum = item
        if sha256(path) != checksum:
            raise ValueError('Validation image or original annotation changed: ' + path)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(verify, expected.items()))
    return len(expected)


def verify_inputs(weights, checkpoint, data_manifest, benchmark_manifest, source_metrics, imgsz):
    """Bind checkpoint, immutable policy, manifests, lists and validation files."""
    data_manifest, benchmark_manifest, source_metrics = map(Path, (data_manifest, benchmark_manifest, source_metrics))
    data_root, benchmark_root = data_manifest.parent, benchmark_manifest.parent
    prep_path, benchmark_prep_path = data_root / 'preparation.json', benchmark_root / 'preparation.json'
    prep, benchmark_prep = read_json(prep_path), read_json(benchmark_prep_path)
    baseline = read_json(source_metrics)
    policy_sha = sha256(POLICY)
    if policy_sha != EXPECTED_POLICY_SHA256:
        raise ValueError('The immutable verified training/source policy changed')
    checks = {
        data_manifest: prep['manifest_sha256'], benchmark_manifest: benchmark_prep['manifest_sha256'],
        data_root / 'val.txt': prep['split_list_sha256']['val'],
        data_root / 'benchmark_val.txt': prep['fixed_benchmark_list_sha256']['val'],
        benchmark_root / 'val.txt': benchmark_prep['split_list_sha256']['val'],
    }
    for path, expected in checks.items():
        if sha256(path) != expected:
            raise ValueError('Dataset manifest or validation list changed: ' + str(path))
    if (checkpoint['data_manifest_sha256'] != prep['manifest_sha256']
            or prep['policy_sha256'] != policy_sha or benchmark_prep['policy_sha256'] != policy_sha
            or prep['source_archive_sha256'] != EXPECTED_ARCHIVE_SHA256
            or benchmark_prep['source_archive_sha256'] != EXPECTED_ARCHIVE_SHA256):
        raise ValueError('Checkpoint, prepared data and original source provenance disagree')
    config = checkpoint.get('config', {})
    if config.get('data_preparation_sha256', sha256(prep_path)) != sha256(prep_path):
        raise ValueError('Prepared dataset changed since training')
    if config.get('policy_sha256', policy_sha) != policy_sha:
        raise ValueError('Source policy changed since training')
    if (baseline.get('images') != 580 or baseline.get('split') != 'val' or baseline.get('test_used')
            or baseline.get('decoder') != 'native' or baseline.get('imgsz') != imgsz
            or baseline.get('weights_sha256') != checkpoint['pretrained_sha256']
            or baseline.get('data_manifest_sha256') != benchmark_prep['manifest_sha256']
            or baseline.get('source_policy_sha256') != policy_sha):
        raise ValueError('Source baseline must use the same original checkpoint, fixed validation580, resolution and policy')
    if set(baseline['priority4']['classes']) != {'background', *CLASS_NAMES}:
        raise ValueError('Source baseline must declare background and exactly the same four priority classes')
    if prep['fixed_benchmark_list_sha256']['val'] != benchmark_prep['split_list_sha256']['val']:
        raise ValueError('Fixed benchmark580 list differs from its original public reference')
    internal_rows = validation_rows(data_manifest, expected_images=577)
    benchmark_rows = validation_rows(benchmark_manifest, expected_images=580)
    internal_hashes, benchmark_hashes = {row['sha256'] for row in internal_rows}, {row['sha256'] for row in benchmark_rows}
    if len(internal_hashes) != 577 or len(benchmark_hashes) != 580 or not internal_hashes <= benchmark_hashes:
        raise ValueError('Expected unique internal577 photographs contained in fixed validation580')
    if any(row.get('source_archive_sha256') != EXPECTED_ARCHIVE_SHA256 for row in internal_rows + benchmark_rows):
        raise ValueError('Validation rows disagree with original human ADE source archive')
    validated_files = _selected_file_hashes(internal_rows + benchmark_rows)
    source_per_image_path = source_metrics.with_name('per_image.jsonl')
    source_per_image_count = verify_source_per_image(read_jsonl(source_per_image_path), benchmark_rows, baseline)
    tracked_paths = [Path(weights), Path(checkpoint['pretrained_path']), POLICY, data_manifest,
                     benchmark_manifest, prep_path, benchmark_prep_path, source_metrics, source_per_image_path, *checks]
    tracked = {str(path.resolve()): sha256(path) for path in tracked_paths}
    provenance = {
        'files_sha256': tracked, 'checkpoint_sha256': sha256(weights),
        'pretrained_sha256': checkpoint['pretrained_sha256'],
        'data_manifest_sha256': prep['manifest_sha256'],
        'benchmark_manifest_sha256': benchmark_prep['manifest_sha256'],
        'source_metrics_sha256': sha256(source_metrics), 'source_policy_sha256': policy_sha,
        'source_per_image_sha256': sha256(source_per_image_path),
        'source_per_image_matched_records': source_per_image_count,
        'source_archive_sha256': EXPECTED_ARCHIVE_SHA256,
        'validation_files_hash_verified': validated_files,
        'internal_images': 577, 'benchmark_images': 580, 'internal_benchmark_overlap_images': 577,
        'annotation_source': 'Original human ADE20K masks; unknown255 retained; zero-based IDs12/138/53+59/14+58',
        'archive_verification_scope': 'Official ZIP provenance was verified before training; this finalization rechecks prepared manifests and every selected validation image/mask hash',
    }
    return internal_rows, benchmark_rows, baseline, provenance


def compare_to_source(candidate, source):
    """Compare only the same four classes and verify identical GT pixel support."""
    matrix = np.asarray(candidate['matrix_predicted_rows_true_columns'])
    source_matrix = np.asarray(source['matrix_predicted_rows_true_columns_priority'])
    if matrix.shape != (5, 5) or source_matrix.shape != (5, 5) or not np.array_equal(matrix.sum(0), source_matrix.sum(0)):
        raise ValueError('Fair benchmark comparison requires identical GT support and ignore255 handling')
    baseline = source['priority4']
    metrics = ('iou', 'precision', 'recall', 'f1', 'fp_pixels', 'fn_pixels')
    return {
        'source_priority4_miou': baseline['priority4_miou'],
        'candidate_priority4_miou': candidate['priority4_miou'],
        'priority4_miou_change': candidate['priority4_miou'] - baseline['priority4_miou'],
        'classes': {name: {metric: {
            'source': baseline['classes'][name][metric], 'candidate': candidate['classes'][name][metric],
            'change': candidate['classes'][name][metric] - baseline['classes'][name][metric],
        } for metric in metrics} for name in CLASS_NAMES},
        'same_original_gt_pixel_support': True, 'metric_scope': 'Four foreground classes only, validation580',
    }


def finalize(weights, output, *, device='cuda:0', batch=4, imgsz=None,
             data_manifest=DEFAULT_DATA_MANIFEST, benchmark_manifest=DEFAULT_BENCHMARK_MANIFEST,
             source_metrics=DEFAULT_SOURCE_METRICS, cache_dir=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new finalization directory: ' + str(output))
    output.mkdir(parents=True)
    started = time.perf_counter()
    write_json(output / 'status.json', {'state': 'verifying_inputs'})
    try:
        checkpoint_sha = sha256(weights)
        network, checkpoint = load_four_class_checkpoint(weights)
        side = int(imgsz or checkpoint['imgsz'])
        internal_rows, benchmark_rows, source, provenance = verify_inputs(
            weights, checkpoint, data_manifest, benchmark_manifest, source_metrics, side)
        if checkpoint_sha != provenance['checkpoint_sha256']:
            raise ValueError('Checkpoint changed while loading; finalize only after training completes')
        source_per_image = read_jsonl(Path(source_metrics).with_name('per_image.jsonl'))
        write_json(output / 'inputs.json', provenance)
        write_json(output / 'source_x_reference.json', {
            'metrics_path': str(Path(source_metrics).resolve()), 'metrics_sha256': provenance['source_metrics_sha256'],
            'checkpoint_sha256': source['weights_sha256'], 'images': 580, 'split': 'val',
            'imgsz': side, 'priority4': source['priority4'],
            'matrix_predicted_rows_true_columns_priority': source['matrix_predicted_rows_true_columns_priority'],
        })
        torch.set_num_threads(4)
        network.to(torch.device(device)).eval()
        def progress(phase):
            def update(done, total):
                if done == total or done % 100 < int(batch):
                    status = {'state': phase, 'images_completed': done, 'images': total,
                              'elapsed_seconds': time.perf_counter() - started}
                    write_json(output / 'status.json', status)
                    print(json.dumps(status), flush=True)
            return update
        raw = evaluate_model(network, benchmark_rows, device, side, batch,
                             thresholds=.5, mask_encoding='ade150', progress=progress('benchmark580_raw'),
                             include_per_image=True)
        raw.update({'checkpoint_selected_on_overlapping_validation577': True,
                    'independent_evaluation': False})
        raw_comparison = compare_to_source(raw, source)
        raw_bootstrap = paired_bootstrap_miou(raw['per_image'], source_per_image)
        write_json(output / 'benchmark580_raw_0_5.json', raw)
        calibration = calibrate_model(network, internal_rows, device, side, batch,
                                      cache_dir=cache_dir, progress=progress('internal577_calibration'),
                                      include_precision_profile=True)
        write_json(output / 'internal577_calibration.json', calibration)
        frozen = select_threshold_policy(calibration)
        frozen.update({
            'frozen_at': datetime.now(timezone.utc).isoformat(), 'checkpoint_sha256': checkpoint_sha,
            'data_manifest_sha256': provenance['data_manifest_sha256'],
            'source_policy_sha256': provenance['source_policy_sha256'],
            'calibration_report_sha256': sha256(output / 'internal577_calibration.json'),
        })
        # Freeze before applying any fitted threshold to fixed benchmark580.
        write_json(output / 'frozen_thresholds.json', frozen)
        frozen_sha = sha256(output / 'frozen_thresholds.json')
        if all(value == .5 for value in frozen['thresholds'].values()):
            selected = dict(raw)
            selected['reused_raw_0_5_predictions'] = True
        else:
            selected = evaluate_model(network, benchmark_rows, device, side, batch,
                                      thresholds=frozen['thresholds'], mask_encoding='ade150',
                                      progress=progress('benchmark580_frozen'), include_per_image=True)
        comparison = compare_to_source(selected, source)
        selected_bootstrap = (raw_bootstrap if selected.get('reused_raw_0_5_predictions') else
                              paired_bootstrap_miou(selected['per_image'], source_per_image))
        write_json(output / 'paired_bootstrap580.json', {
            'raw_0_5_vs_source': raw_bootstrap, 'selected_thresholds_vs_source': selected_bootstrap,
        })
        selected.update({'frozen_thresholds_sha256': frozen_sha,
                         'thresholds_fitted_on_overlapping_validation577': True,
                         'independent_evaluation': False})
        write_json(output / 'benchmark580_frozen_thresholds.json', selected)
        for path, checksum in provenance['files_sha256'].items():
            if sha256(path) != checksum:
                raise ValueError('An input changed during finalization: ' + path)
        if sha256(output / 'frozen_thresholds.json') != frozen_sha:
            raise ValueError('Frozen threshold policy changed during benchmark evaluation')
        summary = {
            'state': 'completed', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'checkpoint': str(Path(weights).resolve()), 'checkpoint_sha256': checkpoint_sha,
            'epoch': checkpoint.get('epoch'), 'imgsz': side, 'class_names': list(CLASS_NAMES),
            'output_channels': 4, 'activation': 'sigmoid', 'background': 'implicit',
            'source_priority4_miou_validation580': source['priority4']['priority4_miou'],
            'raw_0_5_priority4_miou_validation580': raw['priority4_miou'],
            'selected_threshold_priority4_miou_validation580': selected['priority4_miou'],
            'selected_thresholds': frozen['thresholds'], 'selected_threshold_kind': frozen['selected_kind'],
            'internal577_selected_priority4_miou': frozen['internal577_priority4_miou'],
            'precision_0_90_proposal_internal577': calibration['precision_0_90_proposal'],
            'precision_profile_used_for_miou_selection': False,
            'precision_profile_evaluated_on_benchmark580': False,
            'raw_0_5_comparison_to_source': raw_comparison, 'selected_comparison_to_source': comparison,
            'paired_bootstrap580': {'raw_0_5_vs_source': raw_bootstrap,
                                     'selected_thresholds_vs_source': selected_bootstrap},
            'provenance': provenance, 'frozen_thresholds_sha256': frozen_sha,
            'metric_scope': 'Validation only, exactly four foreground classes, original image coordinates',
            'internal577_overlaps_benchmark580': True, 'independent_evaluation': False,
            'interpretation': 'Checkpoint and thresholds were selected using internal validation577; these photographs overlap fixed validation580, so results are not independent test performance',
            'test_used': False, 'android_integrated': False, 'phone_validated': False,
            'automatic_promotion': False, 'elapsed_seconds': time.perf_counter() - started,
        }
        write_json(output / 'summary.json', summary)
        write_json(output / 'status.json', {'state': 'completed', 'summary': str(output / 'summary.json'),
                                            'elapsed_seconds': summary['elapsed_seconds']})
        print(json.dumps({key: summary[key] for key in (
            'state', 'source_priority4_miou_validation580', 'raw_0_5_priority4_miou_validation580',
            'selected_threshold_priority4_miou_validation580', 'selected_thresholds')}, indent=2), flush=True)
        return summary
    except BaseException as error:
        write_json(output / 'status.json', {'state': 'failed', 'error': str(error),
                                            'elapsed_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int)
    parser.add_argument('--data-manifest', type=Path, default=DEFAULT_DATA_MANIFEST)
    parser.add_argument('--benchmark-manifest', type=Path, default=DEFAULT_BENCHMARK_MANIFEST)
    parser.add_argument('--source-metrics', type=Path, default=DEFAULT_SOURCE_METRICS)
    parser.add_argument('--cache-dir', type=Path)
    args = parser.parse_args()
    finalize(**vars(args))

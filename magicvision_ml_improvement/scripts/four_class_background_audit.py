"""Post-freeze false-positive audit on the pre-existing reserved ADE481.

The 481 photographs were allocated as background_calibration in the previous
plan and documented as locally unused. This command never fits thresholds,
selects checkpoints, edits that partition or promotes models. Unknown255 pixels
are excluded; negative-only observations cannot estimate positive recall or
global precision. Upstream ADE pretraining may have seen validation images.
Defaults to CPU; an explicit --device cuda:0 is available after training ends.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluation.four_class_eval import CLASS_NAMES, decode_four_class_logits, preprocess_rgb, remap_ade150_mask
from scripts.four_class_export import load_four_class_checkpoint, sha256
from scripts.four_class_predict import parse_thresholds
from scripts.verified_data import ADE_ARCHIVE, ADE_SHA, POLICY, remap_ade150

PARENT = ROOT / 'datasets/verified_ade150_replay_v2'
DEFAULT_MANIFEST = PARENT / 'background_calibration.jsonl'
DATA_MANIFEST = ROOT / 'datasets/verified_priority4_sigmoid_v1/manifest.jsonl'
PLAN_SHA = '52a895e1dc76ee5c5c00d5d6b5523997c39af351e79fd4a75320df2d8ab00ea5'
RESERVED_SHA = 'd494b1bc0c91c49673916e13bed4f6d52bcb87e58f877cd1d064c879dbdca250'
PARENT_SHA = '01b76b56e2e3c468d7489bc2e55138ab68b11a57fefa38a3d712f0b585af9a39'
POLICY_SHA = '598ec3aac98ad521aabd944ef1e1c55b131cb5ba5b3455e6ca2d540ab0d4d66a'
SOURCE_X_SHA = 'aa51833f1aa5dc73b378d7ba99f914ef9fa82e434cb23d7b1705dd24bd33b621'
SOURCE_X = ROOT / 'models/semantic_preparation/yolo26x-sem-ade20k.pt'
FP_PHOTO_PIXELS = 8


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def known_background_counts(prediction, truth):
    """FP counts only where human GT explicitly maps to background zero."""
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    if prediction.ndim != 2 or prediction.shape != truth.shape:
        raise ValueError('Prediction and ground truth must have the same original HxW')
    if (not np.issubdtype(prediction.dtype, np.integer) or not np.issubdtype(truth.dtype, np.integer)
            or not np.isin(prediction, (0, 1, 2, 3, 4)).all() or not np.isin(truth, (0, 255)).all()):
        raise ValueError('Expected predictions0..4 and negative-only human GT0/255')
    known = truth == 0
    counts = {name: int(np.count_nonzero((prediction == index) & known))
              for index, name in enumerate(CLASS_NAMES, 1)}
    total = sum(counts.values())
    return {'fp_pixels': counts, 'any_foreground_fp_pixels': total,
            'known_background_pixels': int(known.sum()), 'unknown_pixels_excluded': int((truth == 255).sum()),
            'photo_with_at_least_8_known_fp_pixels': total >= FP_PHOTO_PIXELS,
            'classes_with_at_least_8_known_fp_pixels': {name: value >= FP_PHOTO_PIXELS for name, value in counts.items()}}


def summarize_counts(records):
    if not records:
        raise ValueError('No audited photographs')
    known = sum(record['known_background_pixels'] for record in records)
    photo_count = len(records)
    classes = {}
    for name in CLASS_NAMES:
        count = sum(record['fp_pixels'][name] for record in records)
        photos = sum(record['classes_with_at_least_8_known_fp_pixels'][name] for record in records)
        classes[name] = {'false_positive_pixels': count,
                         'fp_pixels': count,
                         'known_background_pixel_fp_rate': count / known if known else 0.0,
                         'photos_with_at_least_8_known_fp_pixels': photos,
                         'images_with_fp': photos,
                         'photo_fp_rate': photos / photo_count}
    total = sum(record['any_foreground_fp_pixels'] for record in records)
    photos = sum(record['photo_with_at_least_8_known_fp_pixels'] for record in records)
    return {'images': photo_count, 'fp_image_pixel_threshold': FP_PHOTO_PIXELS,
            'known_background_pixels': known, 'known_pixels': known,
            'unknown_pixels_excluded': sum(record['unknown_pixels_excluded'] for record in records),
            'ignored_pixels': sum(record['unknown_pixels_excluded'] for record in records),
            'images_with_unknown_pixels': sum(record['unknown_pixels_excluded'] > 0 for record in records),
            'classes': classes, 'any_foreground_false_positive_pixels': total,
            'any_foreground_known_background_pixel_fp_rate': total / known if known else 0.0,
            'photos_with_at_least_8_known_fp_pixels': photos, 'photo_fp_rate': photos / photo_count}


def verify_reserved_background(manifest=DEFAULT_MANIFEST):
    """Read-only verification of frozen IDs, isolation, archive pixels and BG GT."""
    manifest = Path(manifest).resolve(strict=True)
    plan_path, parent_manifest = PARENT / 'background_evaluation_plan.json', PARENT / 'manifest.jsonl'
    if manifest != DEFAULT_MANIFEST.resolve() or sha256(manifest) != RESERVED_SHA:
        raise ValueError('Use only the original immutable reserved481 JSONL; no new partition is accepted')
    if sha256(plan_path) != PLAN_SHA or sha256(parent_manifest) != PARENT_SHA or sha256(POLICY) != POLICY_SHA:
        raise ValueError('Frozen original background plan, parent or policy changed')
    plan, parent, selected = read_json(plan_path), read_jsonl(parent_manifest), read_jsonl(manifest)
    ids = [record['id'] for record in selected]
    if (len(ids) != 481 or len(set(ids)) != 481 or ids != plan['image_ids']['background_calibration']
            or plan['jsonl_sha256']['background_calibration'] != RESERVED_SHA
            or not plan['registered_before_local_predictions']
            or not plan['same_photo_and_phash_radius4_group_isolation']):
        raise ValueError('Reserved481 membership or preregistered isolation contract changed')
    list_path = PARENT / 'background_calibration.txt'
    if (sha256(list_path) != plan['list_sha256']['background_calibration']
            or list_path.read_text(encoding='utf-8').splitlines() != [record['image'] for record in selected]):
        raise ValueError('Reserved481 image list differs from original plan')
    old_manifest = PARENT / 'background_audit.jsonl'
    old_rows = read_jsonl(old_manifest)
    if (sha256(old_manifest) != plan['jsonl_sha256']['background_audit'] or len(old_rows) != 465
            or set(ids) & {record['id'] for record in old_rows}):
        raise ValueError('Previously opened audit465 is not disjoint from reserved481')
    parent_by_id = {record['id']: record for record in parent}
    protected = [record for record in parent if record['split'] in ('train', 'val', 'test')]
    # Include all580 external benchmark IDs, including three quarantined val IDs.
    benchmark = read_jsonl(ROOT / 'datasets/verified_ade150_v1/manifest.jsonl')
    protected += [record for record in benchmark if record['split'] in ('val', 'test')]
    for key in ('id', 'sha256', 'pixel_sha256'):
        if {record[key] for record in selected} & {record[key] for record in protected}:
            raise ValueError('Reserved background photographs overlap local train/val/test or benchmark')
    if sha256(ADE_ARCHIVE) != ADE_SHA:
        raise ValueError('Original official ADE source archive changed')
    known_pixels = unknown_pixels = unknown_images = 0
    with zipfile.ZipFile(ADE_ARCHIVE) as archive:
        for index, record in enumerate(selected):
            if (record != parent_by_id.get(record['id']) or record['split'] != 'validation_background'
                    or record['source_split'] != 'validation' or record['source'] != 'ADE20K_original'
                    or record['annotation_origin'] != 'public_original_human_mask'
                    or record['source_archive_sha256'] != ADE_SHA or record['priority_classes']
                    or record.get('partial_supervision') is not False):
                raise ValueError('Reserved481 must retain original-human negative provenance')
            if sha256(record['image']) != record['sha256'] or sha256(record['mask']) != record['mask_sha256']:
                raise ValueError('Reserved original photograph or mask changed')
            mask_bytes, photo_bytes = archive.read(record['source_mask_member']), archive.read(record['source_image_member'])
            if (hashlib.sha256(mask_bytes).hexdigest() != record['source_mask_sha256']
                    or hashlib.sha256(photo_bytes).hexdigest() != record['source_image_sha256']):
                raise ValueError('Reserved source members differ from official archive hashes')
            with Image.open(io.BytesIO(mask_bytes)) as image:
                expected = remap_ade150(np.array(image))
            with Image.open(record['mask']) as image:
                original_mask = np.array(image)
            if not np.array_equal(expected, original_mask):
                raise ValueError('Reserved human labels differ from original official source')
            truth = remap_ade150_mask(original_mask)
            if not np.isin(truth, (0, 255)).all():
                raise ValueError('A reserved background photograph has a priority-class human annotation')
            with Image.open(io.BytesIO(photo_bytes)) as image:
                expected_rgb = np.array(image.convert('RGB'))
            with Image.open(record['image']) as image:
                rgb = np.array(image.convert('RGB'))
            if not np.array_equal(rgb, expected_rgb) or rgb.shape[:2] != truth.shape:
                raise ValueError('Reserved RGB and original annotation coordinates disagree')
            known_pixels += int((truth == 0).sum())
            unknown_pixels += int((truth == 255).sum())
            unknown_images += int(np.any(truth == 255))
            if index % 100 == 0:
                print(f'Verifying reserved481 original pixels: {index + 1}/481', flush=True)
    prior_doc = ROOT / 'docs/OPTIMIZACION_INTEGRAL_20261118.md'
    evidence = {
        'manifest': str(manifest), 'manifest_sha256': RESERVED_SHA,
        'original_plan': str(plan_path), 'original_plan_sha256': PLAN_SHA,
        'parent_manifest_sha256': PARENT_SHA, 'image_ids': ids,
        'images': 481, 'known_background_pixels': known_pixels, 'unknown_pixels_excluded': unknown_pixels,
        'images_with_unknown_pixels': unknown_images, 'source_archive_sha256': ADE_SHA,
        'original_human_photo_and_mask_pixels_verified': True,
        'train_val_test_and_benchmark_overlap_images': 0, 'previous_audit465_overlap_images': 0,
        'previous_role': 'background_calibration', 'current_role': 'post_freeze_false_positive_audit',
        'previous_local_unused_evidence': {'document': str(prior_doc), 'document_sha256': sha256(prior_doc),
            'scope': 'Previous local report states these481 were not used; this does not establish upstream pretraining exclusion'},
        'old_opened_audit_manifest_sha256': plan['jsonl_sha256']['background_audit'],
        'source_policy_sha256': POLICY_SHA,
    }
    return selected, evidence


def verify_frozen_candidate(weights, frozen_path, training_result=None):
    weights, frozen_path = Path(weights).resolve(strict=True), Path(frozen_path).resolve(strict=True)
    frozen, checkpoint_sha = read_json(frozen_path), sha256(weights)
    frozen_at = datetime.fromisoformat(frozen['frozen_at'])
    if frozen_at.tzinfo is None:
        raise ValueError('Freeze timestamp must identify a timezone')
    data_prep = read_json(DATA_MANIFEST.parent / 'preparation.json')
    if (frozen['checkpoint_sha256'] != checkpoint_sha or frozen['class_names'] != list(CLASS_NAMES)
            or frozen['output_channels'] != 4 or frozen['activation'] != 'sigmoid' or frozen['background'] != 'implicit'
            or frozen['selection_split'] != 'val' or frozen['selection_images'] != 577
            or frozen['benchmark580_used_to_select_thresholds'] is not False
            or frozen['test_used_to_select_thresholds'] is not False
            or frozen['source_policy_sha256'] != POLICY_SHA
            or frozen['data_manifest_sha256'] != data_prep['manifest_sha256']
            or sha256(DATA_MANIFEST) != data_prep['manifest_sha256']):
        raise ValueError('Candidate/thresholds must be frozen from internal577 before opening reserved481')
    result_path = Path(training_result) if training_result else weights.parent.parent / 'result.json'
    result = read_json(result_path)
    if result.get('state') != 'completed' or result.get('best_checkpoint_sha256') != checkpoint_sha:
        raise ValueError('Training must be complete and identify this best checkpoint')
    thresholds = parse_thresholds(frozen['thresholds'])
    summary_path, calibration_path = frozen_path.parent / 'summary.json', frozen_path.parent / 'internal577_calibration.json'
    summary, calibration = read_json(summary_path), read_json(calibration_path)
    frozen_sha = sha256(frozen_path)
    if (summary.get('state') != 'completed' or summary.get('checkpoint_sha256') != checkpoint_sha
            or summary.get('frozen_thresholds_sha256') != frozen_sha
            or parse_thresholds(summary['selected_thresholds']) != thresholds
            or sha256(calibration_path) != frozen['calibration_report_sha256'] or calibration.get('images') != 577):
        raise ValueError('The completed finalization summary and calibration report must bind the frozen threshold hash')
    evidence_paths = [weights, frozen_path, result_path, summary_path, calibration_path]
    return thresholds, {'checkpoint': str(weights), 'checkpoint_sha256': checkpoint_sha,
                        'frozen_thresholds': str(frozen_path), 'frozen_thresholds_sha256': frozen_sha,
                        'training_result': str(result_path.resolve()), 'training_result_sha256': sha256(result_path),
                        'finalization_summary': str(summary_path), 'calibration_report': str(calibration_path),
                        'evidence_files_sha256': {str(path.resolve()): sha256(path) for path in evidence_paths},
                        'frozen_at': frozen['frozen_at'], 'thresholds': thresholds,
                        'data_manifest_sha256': data_prep['manifest_sha256']}


@torch.inference_mode()
def audit(weights, frozen, output, *, manifest=DEFAULT_MANIFEST, compare_source_x=False, training_result=None, device='cpu'):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new audit output directory: ' + str(output))
    thresholds, candidate = verify_frozen_candidate(weights, frozen, training_result)
    records, membership = verify_reserved_background(manifest)
    network, checkpoint = load_four_class_checkpoint(weights)
    if (checkpoint['imgsz'] != 640 or checkpoint['pretrained_sha256'] != SOURCE_X_SHA
            or checkpoint['data_manifest_sha256'] != candidate['data_manifest_sha256']):
        raise ValueError('Expected the frozen X-derived four-class checkpoint at resolution640')
    device = torch.device(device)
    if str(device) not in ('cpu', 'cuda:0'):
        raise ValueError('Choose cpu or the explicit cuda:0 device')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('The explicitly selected CUDA device is unavailable')
    torch.set_num_threads(2)
    network.to(device).float().eval()
    native = None
    if compare_source_x:
        from training.integral_inference import NativeSemanticPredictor
        if sha256(SOURCE_X) != SOURCE_X_SHA:
            raise ValueError('Original source X checkpoint changed')
        native = NativeSemanticPredictor(SOURCE_X, imgsz=640, device=str(device), mixed_precision=False)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    per_image, candidate_records, raw_records, source_records = [], [], [], []
    for index, record in enumerate(records):
        if sha256(record['image']) != record['sha256'] or sha256(record['mask']) != record['mask_sha256']:
            raise ValueError('An original audit image or mask changed after source verification')
        with Image.open(record['image']) as image:
            rgb = np.array(image.convert('RGB'))
        with Image.open(record['mask']) as image:
            truth = remap_ade150_mask(np.array(image))
        with torch.autocast(device.type, enabled=False):
            logits = network(preprocess_rgb(rgb, 640).unsqueeze(0).to(device))
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 4, 80, 80):
            raise ValueError('Four-class candidate must emit raw [1,4,80,80] logits')
        prediction = decode_four_class_logits(logits, truth.shape, (640, 640), thresholds)
        counts = known_background_counts(prediction, truth)
        candidate_records.append(counts)
        raw_prediction = (prediction if all(value == .5 for value in thresholds.values()) else
                          decode_four_class_logits(logits, truth.shape, (640, 640), .5))
        raw_counts = known_background_counts(raw_prediction, truth)
        raw_records.append(raw_counts)
        row = {'id': record['id'], 'image_sha256': record['sha256'], 'mask_sha256': record['mask_sha256'],
               'frozen_thresholds': counts, 'raw_0_5': raw_counts}
        if native is not None:
            before = known_background_counts(native.predict(rgb).priority, truth)
            source_records.append(before)
            row['source_x_raw150'] = before
        per_image.append(row)
        if index % 25 == 0 or index + 1 == len(records):
            print(f'Post-freeze {device} background audit: {index + 1}/{len(records)}', flush=True)
    for path, expected in candidate['evidence_files_sha256'].items():
        if sha256(path) != expected:
            raise ValueError('Completed training/finalization evidence changed during audit')
    for path, expected in ((weights, candidate['checkpoint_sha256']), (frozen, candidate['frozen_thresholds_sha256']),
                           (manifest, RESERVED_SHA), (POLICY, POLICY_SHA), (DATA_MANIFEST, candidate['data_manifest_sha256'])):
        if sha256(path) != expected:
            raise ValueError('A frozen input changed during the audit')
    if native is not None and sha256(SOURCE_X) != SOURCE_X_SHA:
        raise ValueError('Original source X changed during the audit')
    image_path = output / 'per_image.jsonl'
    image_path.write_text(''.join(json.dumps(row) + '\n' for row in per_image), encoding='utf-8')
    tracked_paths = [*map(Path, candidate['evidence_files_sha256']), Path(manifest), POLICY,
                     DATA_MANIFEST, PARENT / 'background_evaluation_plan.json', PARENT / 'manifest.jsonl']
    if native is not None:
        tracked_paths.append(SOURCE_X)
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'state': 'completed',
        'artifact_kind': 'post_freeze_negative_region_audit', 'training_allowed': False,
        'membership': membership, 'candidate_provenance': candidate,
        'candidate': summarize_counts(candidate_records),
        'source_x_native150': summarize_counts(source_records) if native is not None else None,
        'variants': {'source_x_raw150': summarize_counts(source_records) if native is not None else None,
                     'raw_0_5': summarize_counts(raw_records),
                     'frozen_thresholds': summarize_counts(candidate_records)},
        'checkpoint_sha256': candidate['checkpoint_sha256'],
        'frozen_thresholds_sha256': candidate['frozen_thresholds_sha256'],
        'files_sha256': {str(path.resolve()): sha256(path) for path in tracked_paths},
        'used_for_selection': False, 'test_used': False, 'background_only': True,
        'annotation_origin': 'public_original_human_mask',
        'source_x_sha256': SOURCE_X_SHA if native is not None else None,
        'candidate_decoder': 'evaluation.four_class_eval.decode_four_class_logits; frozen per-class thresholds',
        'source_decoder': 'training.integral_inference.NativeSemanticPredictor; native150 argmax then priority mapping' if native else None,
        'input': 'Both models use RGB /255, square letterbox114 at640; predictions reconstructed to original coordinates',
        'device': str(device), 'candidate_mixed_precision': False, 'source_mixed_precision': False,
        'images': 481, 'photo_fp_minimum_known_pixels': FP_PHOTO_PIXELS, 'fp_image_pixel_threshold': FP_PHOTO_PIXELS,
        'per_image': str(image_path), 'per_image_sha256': sha256(image_path),
        'threshold_frozen_before_predictions': True, 'threshold_retuned': False,
        'checkpoint_selected_on_this_audit': False, 'selection_allowed': False, 'automatic_promotion': False,
        'precision_recall_computed': False, 'test463_used': False, 'android_integrated': False,
        'upstream_pretraining_validation_overlap_excluded': False,
        'scope': 'Known human-annotated background regions only; GT255 excluded. This cannot estimate positive recall or global precision.',
        'caveats': ['These481 were previously assigned to calibration and documented unused locally; this run opens them only after freezing candidate and thresholds.',
                    'All local train/val/test and benchmark IDs, exact image hashes and pixel hashes are disjoint; upstream source pretraining may have used ADE validation images.',
                    'This is contextual FP evidence, with no checkpoint/threshold selection or independent positive-performance claim.'],
        'elapsed_seconds': time.perf_counter() - started,
    }
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--weights', type=Path, help='Completed four-class best.pt')
    result.add_argument('--frozen', type=Path, help='Finalizer frozen_thresholds.json binding this best SHA')
    result.add_argument('--output', type=Path, help='New post-freeze audit directory')
    result.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    result.add_argument('--training-result', type=Path, help='Defaults to result.json above weights directory')
    result.add_argument('--compare-source-x', action='store_true', help='Also run original X native150 decoder at640 on the same device')
    result.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu', help='Default cpu; choose cuda:0 only after training completes')
    result.add_argument('--verify-only', action='store_true', help='Read original481 labels/photographs; do not load or run any model')
    return result


if __name__ == '__main__':
    cli = parser()
    args = cli.parse_args()
    if args.verify_only:
        _, evidence = verify_reserved_background(args.manifest)
        print(json.dumps(evidence, ensure_ascii=False, indent=2))
    else:
        if not args.weights or not args.frozen or not args.output:
            cli.error('Audit requires --weights, --frozen and --output after training/freeze complete')
        report = audit(args.weights, args.frozen, args.output, manifest=args.manifest,
                       compare_source_x=args.compare_source_x, training_result=args.training_result, device=args.device)
        print(json.dumps({'images': report['images'], 'candidate': report['candidate'],
                          'source_x_native150': report['source_x_native150']}, indent=2))

"""Export a completed detector4 to the fixed Android ONNX contract on CPU.

Input images=[1,3,640,640], output output0=[1,300,6]. Parity checks the decoded
Top100 detections above0.30, so low-score TopK permutations cannot create a
false failure and an empty high-confidence result cannot create approval.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from ultralytics import YOLO

from evaluation.four_class_detector_eval import NAMES, MODEL_TO_CANONICAL, decode_end2end_detections, validate_rows
from evaluation.four_class_eval import preprocess_rgb
from training.four_class_detector_model import AppDetectorOutput, SOURCE_SHA256, classifier_layers, sha256


LICENSE_SOURCE = ROOT / 'models/semantic_preparation/ultralytics_license.txt'
LICENSE_SHA256 = '0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0'
INPUT_SHAPE, OUTPUT_SHAPE = [1, 3, 640, 640], [1, 300, 6]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def select_parity_rows(rows):
    """Predeclare one distinct val photograph per class, ordered by stable ID."""
    rows = sorted(validate_rows([row for row in rows if row['split'] == 'val'], verify_image_hashes=True), key=lambda row: row['id'])
    selected, identities, representatives = [], set(), {}
    for class_id, name in enumerate(NAMES):
        eligible = [row for row in rows if row['id'] not in identities and class_id in row['exhaustive_classes']
                    and any(box['class_id'] == class_id for box in row['boxes'])]
        if not eligible:
            raise ValueError('Parity needs a distinct original-human validation photograph containing class: ' + name)
        row = eligible[0]
        selected.append(row)
        identities.add(row['id'])
        representatives[name] = row['id']
    return selected, representatives


def validate_detector(network):
    if (getattr(network, 'nc', None) != 4 or list(network.names.values()) != list(NAMES)
            or network.model[-1].nc != 4 or any(layer.out_channels != 4 for layer in classifier_layers(network).values())):
        raise ValueError('Export requires six genuine four-class classification finals and exact class names')
    network.model[-1].end2end = True
    network.model[-1].max_det = 300
    return network.cpu().float().eval()


def _iou(first, second):
    first, second = np.asarray(first), np.asarray(second)
    intersection = np.maximum(np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2]), 0).prod()
    union = np.maximum(first[2:] - first[:2], 0).prod() + np.maximum(second[2:] - second[:2], 0).prod() - intersection
    return float(intersection / max(union, 1e-12))


def compare_decoded(expected, actual, *, box_tolerance=.05, score_tolerance=1e-4, minimum_iou=.999):
    """Require a full class/box/score multiset match, allowing row permutation."""
    if len(expected) != len(actual):
        return {'passed': False, 'reason': 'Decoded detection counts differ', 'torch_detections': len(expected), 'onnx_detections': len(actual)}
    candidates, differences = {}, {}
    for index, old in enumerate(expected):
        candidates[index] = []
        for position, new in enumerate(actual):
            if old['class_id'] != new['class_id']:
                continue
            box_error = float(np.abs(np.asarray(old['bbox_xyxy']) - np.asarray(new['bbox_xyxy'])).max())
            score_error = abs(old['score'] - new['score'])
            overlap = _iou(old['bbox_xyxy'], new['bbox_xyxy'])
            if box_error <= box_tolerance and score_error <= score_tolerance and overlap >= minimum_iou:
                candidates[index].append(position)
                differences[index, position] = (box_error, score_error, overlap)
    matched = {}

    def augment(index, visited):
        for position in candidates[index]:
            if position in visited:
                continue
            visited.add(position)
            if position not in matched or augment(matched[position], visited):
                matched[position] = index
                return True
        return False

    passed = all(augment(index, set()) for index in range(len(expected)))
    errors = [differences[index, position] for position, index in matched.items()]
    return {'passed': passed, 'torch_detections': len(expected), 'onnx_detections': len(actual),
            'matched_detections': len(matched), 'maximum_box_error_original_pixels': max((item[0] for item in errors), default=0.),
            'maximum_score_error': max((item[1] for item in errors), default=0.),
            'minimum_matched_box_iou': min((item[2] for item in errors), default=None),
            'matching': 'Bipartite class/box/score matching; row order and subthreshold TopK are not parity requirements'}


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    if (len(session.get_inputs()) != 1 or session.get_inputs()[0].name != 'images'
            or session.get_inputs()[0].shape != INPUT_SHAPE or session.get_inputs()[0].type != 'tensor(float)'
            or len(session.get_outputs()) != 1 or session.get_outputs()[0].name != 'output0'
            or session.get_outputs()[0].shape != OUTPUT_SHAPE or session.get_outputs()[0].type != 'tensor(float)'):
        raise ValueError('ORT model must declare images[1,3,640,640] and output0[1,300,6]')
    return session


def _latency(candidate, inputs, runs, baseline=None):
    if runs < 1:
        return None
    sessions = {'four_class': candidate}
    if baseline is not None:
        sessions['baseline22'] = baseline
    values = {name: [] for name in sessions}
    for session in sessions.values():
        for _ in range(3):
            session.run(['output0'], {'images': inputs[0]})
    for iteration in range(runs):
        order = list(sessions) if iteration % 2 == 0 else list(reversed(sessions))
        for name in order:
            started = time.perf_counter()
            sessions[name].run(['output0'], {'images': inputs[iteration % len(inputs)]})
            values[name].append((time.perf_counter() - started) * 1000)
    return {'threads': 4, 'providers': ['CPUExecutionProvider'], 'interleaved_when_baseline_available': baseline is not None,
            'models': {name: {'runs': len(times), 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95))}
                       for name, times in values.items()},
            'scope': 'Desktop CPU network only, same inputs and four threads; excludes image preprocessing, decoding, camera and Android scheduling; not phone FPS'}


def export_network(network, output, rows, *, provenance=None, representatives=None, latency_runs=20, baseline_onnx=None):
    """Low-level CPU exporter; outer export binds completed training/data."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new export directory: ' + str(output))
    rows = validate_rows(rows, verify_image_hashes=True)
    if len(rows) != 4 or len({row['id'] for row in rows}) != 4:
        raise ValueError('Export parity requires four distinct predeclared original validation photographs')
    if int(latency_runs) < 0:
        raise ValueError('Latency runs must be nonnegative')
    if sha256(LICENSE_SOURCE) != LICENSE_SHA256:
        raise ValueError('Original local Ultralytics AGPL license changed')
    network = validate_detector(network)
    wrapper = AppDetectorOutput(network).eval()
    torch.set_num_threads(4)
    dummy = torch.zeros(*INPUT_SHAPE)
    with torch.inference_mode():
        if list(wrapper(dummy).shape) != OUTPUT_SHAPE:
            raise ValueError('PyTorch detector does not preserve the fixed300x6 app contract')
    output.mkdir(parents=True, exist_ok=False)
    path = output / 'detector4_fp32.onnx'
    with torch.inference_mode():
        torch.onnx.export(wrapper, dummy, str(path), input_names=['images'], output_names=['output0'],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    metadata = {'description': 'MagicVision four-class YOLO26M detection candidate',
                'task': 'detect', 'names': str(dict(enumerate(NAMES))), 'names_json': json.dumps(dict(enumerate(NAMES))),
                'nc': '4', 'end2end': 'True', 'imgsz': '[640, 640]', 'stride': '32',
                'taxonomy': 'magicvision-priority4-detector-v1', 'canonical_taxonomy': 'magicvision-campus22-v1',
                'model_to_canonical_class_ids': json.dumps(list(MODEL_TO_CANONICAL)),
                'input_spec': 'RGB NCHW float32/255; OpenCV square letterbox640 padding114',
                'output_spec': 'One2one top300 [x1,y1,x2,y2,score,class_id0to3], pixels in letterbox640; no extra NMS',
                'class_names': json.dumps(list(NAMES)), 'license': 'AGPL-3.0', 'android_integrated': 'false'}
    if provenance and provenance.get('checkpoint_sha256'):
        metadata['checkpoint_sha256'] = provenance['checkpoint_sha256']
    onnx.helper.set_model_props(graph, metadata)
    onnx.save(graph, str(path))
    shutil.copyfile(LICENSE_SOURCE, output / 'LICENSE')
    session = _session(path)
    inputs, checks = [], []
    for row in rows:
        with Image.open(row['image']) as image:
            rgb = np.array(image.convert('RGB'))
        tensor = preprocess_rgb(rgb, 640).unsqueeze(0)
        inputs.append(tensor.numpy())
        with torch.inference_mode():
            expected = wrapper(tensor).numpy()
        actual = session.run(['output0'], {'images': inputs[-1]})[0]
        before = decode_end2end_detections(expected[0], rgb.shape[:2], confidence_floor=.30, max_detections=100)
        after = decode_end2end_detections(actual[0], rgb.shape[:2], confidence_floor=.30, max_detections=100)
        check = compare_decoded(before, after)
        check.update(id=row['id'], image_sha256=row['sha256'], source_annotation_sha256=row['source_annotation_sha256'],
                     raw_rowwise_max_abs_error_descriptive_only=float(np.abs(expected - actual).max()))
        checks.append(check)
    exercised = sum(check['torch_detections'] for check in checks)
    parity_passed = exercised > 0 and all(check['passed'] for check in checks)
    baseline = _session(baseline_onnx) if baseline_onnx else None
    latency = _latency(session, inputs, int(latency_runs), baseline)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), **dict(provenance or {}),
        'onnx': str(path), 'onnx_sha256': sha256(path), 'onnx_bytes': path.stat().st_size,
        'input_name': 'images', 'input_shape': INPUT_SHAPE, 'output_name': 'output0', 'output_shape': OUTPUT_SHAPE,
        'opset': 17, 'onnx_checker_passed': True, 'class_names': list(NAMES), 'class_count': 4,
        'model_to_canonical_class_ids': list(MODEL_TO_CANONICAL), 'end2end': True,
        'actual_classifier_finals_checked': 6, 'parity_checks': checks, 'parity_passed': parity_passed,
        'parity_threshold': .30, 'parity_max_detections': 100, 'parity_above_threshold_detections': exercised,
        'empty_high_confidence_output_can_approve': False, 'low_score_topk_order_required': False,
        'parity_selection_rule': 'One distinct positive original-human validation photograph per class, first by stable ID; declared before inference',
        'parity_class_representatives': representatives, 'desktop_cpu_network_latency': latency,
        'baseline_onnx': str(Path(baseline_onnx).resolve()) if baseline_onnx else None,
        'baseline_onnx_sha256': sha256(baseline_onnx) if baseline_onnx else None,
        'license': 'AGPL-3.0', 'license_sha256': sha256(output / 'LICENSE'),
        'torch_version': str(torch.__version__), 'onnxruntime_version': ort.__version__,
        'test_used': False, 'audit_used_for_parity': False, 'android_integrated': False,
        'phone_validated': False, 'staged_only': True}
    write_json(output / 'export_report.json', report)
    if not parity_passed:
        raise ValueError('Meaningful above0.30 detector parity failed; inspect export_report.json')
    return report


def export(weights, data, output, *, latency_runs=20, baseline_onnx=None, training_result=None):
    weights, data = Path(weights).resolve(strict=True), Path(data).resolve(strict=True)
    if Path(output).exists():
        raise FileExistsError('Use a new export directory: ' + str(output))
    from scripts.four_class_detector_data import verify_dataset
    dataset_path = data.parent / 'dataset.yaml' if data.suffix == '.jsonl' else data
    data_root, rows, preparation = verify_dataset(dataset_path)
    if data.suffix == '.jsonl' and data != data_root / 'manifest.jsonl':
        raise ValueError('Use the verified detector dataset manifest, not a different image list')
    rows, representatives = select_parity_rows(rows)
    result_path = Path(training_result).resolve() if training_result else weights.parents[2] / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    checkpoint_sha = sha256(weights)
    if (result.get('state') != 'completed' or result.get('best_checkpoint_sha256') != checkpoint_sha
            or result.get('class_names') != list(NAMES) or result.get('source_sha256') != SOURCE_SHA256
            or result.get('data_manifest_sha256') != preparation['manifest_sha256']):
        raise ValueError('Export requires the completed selected detector4 bound to the verified source/data')
    network = validate_detector(YOLO(str(weights), task='detect').model)
    if getattr(network, 'four_class_detector_metadata', {}).get('source_sha256') != SOURCE_SHA256:
        raise ValueError('Detector4 checkpoint source provenance changed')
    report = export_network(network, output, rows, latency_runs=latency_runs, baseline_onnx=baseline_onnx,
        representatives=representatives, provenance={'checkpoint': str(weights), 'checkpoint_sha256': checkpoint_sha,
            'source22_sha256': SOURCE_SHA256, 'data_manifest_sha256': preparation['manifest_sha256'],
            'data_preparation_sha256': sha256(data_root / 'preparation.json'), 'training_result_sha256': sha256(result_path)})
    if sha256(weights) != checkpoint_sha:
        raise ValueError('Selected detector checkpoint changed during export')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/verified_detection4_v1/dataset.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--latency-runs', type=int, default=20)
    parser.add_argument('--baseline-onnx', type=Path)
    parser.add_argument('--training-result', type=Path)
    print(json.dumps(export(**vars(parser.parse_args())), ensure_ascii=False, indent=2))

"""Inspect one image with a four-logit ONNX model, using desktop CPU only.

Writes a new inspection directory, never training data. The ONNX must declare
the exact four sigmoid object classes and implicit background contract emitted
by scripts/four_class_export.py. This is desktop inference, not Android setup.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.four_class_eval import CLASS_NAMES, decode_four_class_logits, preprocess_rgb

INPUT_SPEC = 'RGB NCHW float32 /255, scale-up square letterbox, OpenCV INTER_LINEAR, padding114'
OUTPUT_SPEC = 'Raw floating logits [1,4,H/8,W/8], ordered person,trash_can,stairs,door'
MASK_ENCODING = {'background': 0, 'person': 1, 'trash_can': 2, 'stairs': 3, 'door': 4, 'ignore_gt': 255}
COLORS = np.array([[0, 0, 0], [230, 70, 70], [230, 180, 40], [50, 190, 100], [70, 120, 235]], dtype=np.uint8)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _extract_thresholds(payload):
    if isinstance(payload, dict):
        if set(payload) == set(CLASS_NAMES):
            return payload
        if 'thresholds' in payload:
            return _extract_thresholds(payload['thresholds'])
        if 'per_class_proposal' in payload:
            return _extract_thresholds(payload['per_class_proposal'])
        raise ValueError('Threshold JSON must contain exactly the four names, thresholds, or per_class_proposal.thresholds')
    return payload


def parse_thresholds(value=.5):
    """Read a scalar, four-name dict, inline JSON or a finalizer JSON file."""
    if isinstance(value, Path):
        value = json.loads(value.read_text(encoding='utf-8'))
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith('{'):
            value = json.loads(stripped)
        else:
            try:
                value = float(stripped)
            except ValueError:
                value = json.loads(Path(stripped).read_text(encoding='utf-8'))
    value = _extract_thresholds(value)
    if isinstance(value, dict):
        items = value
    elif isinstance(value, (float, int, np.floating)) and not isinstance(value, bool):
        items = {name: value for name in CLASS_NAMES}
    else:
        raise ValueError('Thresholds must be one probability or a dictionary with four class names')
    result = {}
    for name in CLASS_NAMES:
        number = items[name]
        if isinstance(number, bool) or not isinstance(number, (float, int, np.floating)):
            raise ValueError('Threshold probabilities must be numeric')
        number = float(number)
        if not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError('Threshold probabilities must be finite and within [0,1]')
        result[name] = number
    return result


def validate_session_contract(session):
    """Reject legacy 150/softmax, extra background channels and dynamic specs."""
    metadata = session.get_modelmeta().custom_metadata_map
    try:
        names = json.loads(metadata.get('class_names', 'null'))
        encoding = json.loads(metadata.get('mask_encoding', 'null'))
    except json.JSONDecodeError as error:
        raise ValueError('Invalid four-class ONNX metadata JSON') from error
    if (names != list(CLASS_NAMES) or metadata.get('output_channels') != '4'
            or metadata.get('activation') != 'sigmoid' or metadata.get('background') != 'implicit'
            or metadata.get('task') != 'semantic_segmentation' or encoding != MASK_ENCODING
            or metadata.get('input_spec') != INPUT_SPEC or metadata.get('output_spec') != OUTPUT_SPEC):
        raise ValueError('ONNX must declare exactly four raw sigmoid logits and implicit background with the matching RGB/decoder contract')
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError('Expected exactly one RGB input and one four-logit output')
    input_shape, output_shape = inputs[0].shape, outputs[0].shape
    if (inputs[0].type != 'tensor(float)' or outputs[0].type != 'tensor(float)'
            or len(input_shape) != 4 or len(output_shape) != 4
            or not all(isinstance(dimension, int) and dimension > 0 for dimension in input_shape + output_shape)
            or input_shape[:2] != [1, 3] or input_shape[2] != input_shape[3]
            or input_shape[2] % 32 or output_shape != [1, 4, input_shape[2] // 8, input_shape[3] // 8]):
        raise ValueError('Expected static float32 RGB [1,3,S,S] and raw logits [1,4,S/8,S/8], S divisible by 32')
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('Inspection permits ONNX Runtime CPUExecutionProvider only')
    return {'input_name': inputs[0].name, 'output_name': outputs[0].name,
            'input_shape': input_shape, 'output_shape': output_shape, 'metadata': metadata}


def load_cpu_session(model):
    """Create an ORT CPU session and enforce the exported four-class contract."""
    model = Path(model).resolve(strict=True)
    if model.suffix.lower() != '.onnx':
        raise ValueError('--model must be an exported raw-four-logit .onnx file')
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
    session.disable_fallback()
    return session, validate_session_contract(session)


def predict(model, image, output, thresholds=.5):
    """Write mask.png, overlay.png and inspection.json; return the report dict.

    ``thresholds`` accepts the same formats as parse_thresholds. Predictions are
    model inspection artifacts with training_allowed=False, not human labels.
    """
    model, image = Path(model).resolve(strict=True), Path(image).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Choose a new inspection output directory: ' + str(output))
    threshold_values = parse_thresholds(thresholds)
    model_sha, image_sha = sha256(model), sha256(image)
    session, spec = load_cpu_session(model)
    with Image.open(image) as original:
        rgb = np.array(original.convert('RGB'))
    input_shape = tuple(spec['input_shape'][2:])
    tensor = preprocess_rgb(rgb, input_shape).unsqueeze(0).numpy()
    started = time.perf_counter()
    logits = session.run([spec['output_name']], {spec['input_name']: tensor})[0]
    network_seconds = time.perf_counter() - started
    if logits.dtype != np.float32 or list(logits.shape) != spec['output_shape'] or not np.isfinite(logits).all():
        raise ValueError('Runtime output does not match the finite raw-four-logit contract')
    mask, confidence = decode_four_class_logits(torch.from_numpy(logits), rgb.shape[:2], input_shape,
                                               thresholds=threshold_values, with_confidence=True)
    if mask.dtype != np.uint8 or mask.shape != rgb.shape[:2] or not np.isin(mask, (0, 1, 2, 3, 4)).all():
        raise ValueError('Decoder must return uint8 original-coordinate mask IDs 0..4')
    if sha256(model) != model_sha or sha256(image) != image_sha:
        raise ValueError('Input image or model changed during inspection')
    overlay = rgb.copy()
    foreground = mask > 0
    overlay[foreground] = np.rint(.55 * rgb[foreground] + .45 * COLORS[mask[foreground]]).astype(np.uint8)
    output.mkdir(parents=True, exist_ok=False)
    mask_path, overlay_path = output / 'mask.png', output / 'overlay.png'
    Image.fromarray(mask).save(mask_path)
    Image.fromarray(overlay).save(overlay_path)
    counts = np.bincount(mask.ravel(), minlength=5)
    report = {
        'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'artifact_kind': 'automatic_model_inspection', 'annotation_origin': 'automatic_model_prediction',
        'prediction_only': True, 'training_allowed': False, 'human_approved': False,
        'model': str(model), 'model_sha256': model_sha,
        'image': str(image), 'image_sha256': image_sha,
        'image_rgb_pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
        'image_shape': list(rgb.shape), 'class_names': list(CLASS_NAMES),
        'output_channels': 4, 'activation': 'sigmoid', 'background': 'implicit',
        'output_is_logits': True, 'mask_encoding': MASK_ENCODING,
        'thresholds': threshold_values, 'threshold_comparison': 'greater_than_or_equal',
        'decoder': 'evaluation.four_class_eval.decode_four_class_logits',
        'preprocessor': 'evaluation.four_class_eval.preprocess_rgb',
        'model_spec': spec, 'runtime': 'onnxruntime', 'runtime_version': ort.__version__,
        'execution_providers': session.get_providers(), 'network_seconds': network_seconds,
        'network_timing_scope': 'One desktop CPU network pass; excludes preprocessing and decoding',
        'predicted_pixels': {name: int(counts[index]) for index, name in enumerate(('background', *CLASS_NAMES))},
        'foreground_mean_accepted_probability': float(confidence[foreground].mean()) if foreground.any() else None,
        'mask': str(mask_path), 'mask_sha256': sha256(mask_path),
        'overlay': str(overlay_path), 'overlay_sha256': sha256(overlay_path),
        'overlay_rgb_colors': {name: COLORS[index].tolist() for index, name in enumerate(('background', *CLASS_NAMES))},
        'overlay_foreground_alpha': .45,
        'android_integrated': False, 'phone_validated': False,
        'ground_truth_used': False, 'accuracy_metrics_computed': False,
    }
    inspection = output / 'inspection.json'
    inspection.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--model', type=Path, required=True, help='Exported four-logit ONNX file')
    result.add_argument('--image', type=Path, required=True, help='Image to inspect in original coordinates')
    result.add_argument('--output', type=Path, required=True, help='New inspection directory; existing paths are rejected')
    group = result.add_mutually_exclusive_group()
    group.add_argument('--threshold', default=.5, help='Probability (default .5), four-name JSON dict, or JSON file path')
    group.add_argument('--thresholds-json', type=Path, help='Four-name dict, thresholds report, or per_class_proposal report')
    return result


if __name__ == '__main__':
    arguments = parser().parse_args()
    report = predict(arguments.model, arguments.image, arguments.output,
                     thresholds=arguments.thresholds_json or arguments.threshold)
    print(json.dumps({'inspection': str(Path(arguments.output).resolve() / 'inspection.json'),
                      'mask': report['mask'], 'overlay': report['overlay'],
                      'execution_providers': report['execution_providers'], 'training_allowed': False}, indent=2))

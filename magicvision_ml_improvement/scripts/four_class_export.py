"""Export exactly four raw logits to ONNX17 and check desktop CPU parity.

Checkpoint state dictionaries use training/four_class_model.py, not the stock
Ultralytics semantic exporter. Only original human ADE validation photographs
are used for export parity. No test set or Android assets are touched.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.four_class_eval import CLASS_NAMES, decode_four_class_logits, preprocess_rgb, validation_rows


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_four_class_checkpoint(weights, pretrained_override=None):
    """Load the explicit four-class state checkpoint and verified source model."""
    from training.four_class_model import build_model

    checkpoint = torch.load(str(weights), map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError('Expected a four-class state dictionary checkpoint')
    if (checkpoint.get('class_names') != list(CLASS_NAMES) or checkpoint.get('output_channels') != 4
            or checkpoint.get('background') != 'implicit' or checkpoint.get('activation') != 'sigmoid'):
        raise ValueError('Checkpoint must declare exactly four sigmoid channels and implicit background')
    pretrained = Path(pretrained_override or checkpoint['pretrained_path']).resolve(strict=True)
    if sha256(pretrained) != checkpoint['pretrained_sha256']:
        raise ValueError('Pretrained source differs from the checkpoint provenance')
    network = build_model(pretrained).cpu().float()
    network.load_state_dict(checkpoint['model_state_dict'], strict=True)
    network.eval()
    return network, checkpoint


def export_network(network, output, imgsz, parity_rows, *, thresholds=.5,
                   checkpoint_metadata=None, latency_runs=10):
    """Export an already loaded CPU model; parity uses original val coordinates."""
    imgsz = int(imgsz)
    if imgsz < 32 or imgsz % 32:
        raise ValueError('imgsz must be a positive multiple of 32')
    parity_rows = list(parity_rows)
    if not parity_rows:
        raise ValueError('CPU parity requires original human validation photographs')
    for row in parity_rows:
        if (row.get('split') != 'val' or row.get('source') != 'ADE20K_original'
                or row.get('annotation_origin') != 'public_original_human_mask'):
            raise ValueError('Export parity accepts only original human ADE validation photographs')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    network = network.cpu().float().eval()
    torch.set_num_threads(2)
    dummy = torch.zeros(1, 3, imgsz, imgsz)
    expected_shape = (1, 4, imgsz // 8, imgsz // 8)
    path = out / 'semantic_four_class_fp32.onnx'
    with torch.inference_mode():
        value = network(dummy)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected_shape:
            raise ValueError(f'Export requires raw four-logit output {expected_shape}')
        torch.onnx.export(network, dummy, str(path), input_names=['rgb_nchw_0_1'],
                          output_names=['four_class_logits'], opset_version=17,
                          dynamo=False, do_constant_folding=True)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    graph_shape = [dimension.dim_value for dimension in graph.graph.output[0].type.tensor_type.shape.dim]
    if graph_shape != list(expected_shape):
        raise ValueError('ONNX output shape does not preserve the four-class contract')
    metadata = dict(checkpoint_metadata or {})
    properties = {
        'task': 'semantic_segmentation', 'class_names': json.dumps(list(CLASS_NAMES)),
        'output_channels': '4', 'activation': 'sigmoid', 'background': 'implicit',
        'input_spec': 'RGB NCHW float32 /255, scale-up square letterbox, OpenCV INTER_LINEAR, padding114',
        'output_spec': 'Raw floating logits [1,4,H/8,W/8], ordered person,trash_can,stairs,door',
        'decoder': 'Bilinear logits to input; undo letterbox; bilinear logits to original HxW; sigmoid; per-class >= thresholds; greatest accepted probability; none gives BG0',
        'mask_encoding': json.dumps({'background': 0, 'person': 1, 'trash_can': 2, 'stairs': 3, 'door': 4, 'ignore_gt': 255}),
        'thresholds': json.dumps(thresholds), 'android_integrated': 'false',
    }
    if metadata.get('checkpoint_sha256'):
        properties['checkpoint_sha256'] = metadata['checkpoint_sha256']
    onnx.helper.set_model_props(graph, properties)
    onnx.save(graph, str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    if len(session.get_outputs()) != 1 or session.get_outputs()[0].shape != list(expected_shape):
        raise ValueError('ONNX runtime output must be one static four-logit tensor')
    checks, inputs = [], []
    for row in parity_rows:
        if row.get('sha256') and sha256(row['image']) != row['sha256']:
            raise ValueError('Validation photograph hash changed: ' + str(row.get('id', row['image'])))
        with Image.open(row['image']) as image:
            rgb = np.array(image.convert('RGB'))
        tensor = preprocess_rgb(rgb, imgsz).unsqueeze(0)
        inputs.append(tensor.numpy())
        with torch.inference_mode():
            expected = network(tensor).cpu().numpy()
        actual = session.run(['four_class_logits'], {'rgb_nchw_0_1': inputs[-1]})[0]
        delta = np.abs(expected - actual)
        predicted_a = decode_four_class_logits(torch.from_numpy(expected), rgb.shape[:2], (imgsz, imgsz), thresholds)
        predicted_b = decode_four_class_logits(torch.from_numpy(actual), rgb.shape[:2], (imgsz, imgsz), thresholds)
        agreement = float(np.mean(predicted_a == predicted_b))
        check = {
            'id': row.get('id', Path(row['image']).name), 'photo_sha256': sha256(row['image']),
            'max_abs_logit_error': float(delta.max()), 'mean_abs_logit_error': float(delta.mean()),
            'original_coordinate_mask_agreement': agreement,
        }
        check['passed'] = (check['max_abs_logit_error'] < 1e-3
                           and check['mean_abs_logit_error'] < 1e-4 and agreement >= .9999)
        checks.append(check)
    timings = []
    if int(latency_runs) > 0:
        for _ in range(2):
            session.run(None, {'rgb_nchw_0_1': inputs[0]})
        for index in range(int(latency_runs)):
            started = time.perf_counter()
            session.run(None, {'rgb_nchw_0_1': inputs[index % len(inputs)]})
            timings.append((time.perf_counter() - started) * 1000)
    result = {
        'at': datetime.now(timezone.utc).isoformat(), **metadata,
        'onnx': str(path), 'onnx_sha256': sha256(path), 'onnx_bytes': path.stat().st_size,
        'input_shape': [1, 3, imgsz, imgsz], 'output_shape': list(expected_shape),
        'class_names': list(CLASS_NAMES), 'output_channels': 4, 'output_is_logits': True,
        'activation': 'sigmoid', 'background': 'implicit', 'thresholds': thresholds,
        'opset': 17, 'onnx_checker_passed': True, 'parity_checks': checks,
        'parity_passed': all(check['passed'] for check in checks),
        'onnxruntime_version': ort.__version__, 'torch_version': str(torch.__version__),
        'staged_only': True, 'android_integrated': False, 'phone_validated': False,
        'test_used_for_export_parity': False,
        'desktop_cpu_network_latency': ({'runs': len(timings), 'threads': 2,
                                        'median_ms': float(np.median(timings)),
                                        'p95_ms': float(np.percentile(timings, 95))} if timings else None),
        'latency_scope': 'Desktop CPU network only; excludes preprocessing and decoding, no Android FPS inference',
    }
    (out / 'export_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if not result['parity_passed']:
        raise ValueError('Four-class CPU export parity gate failed; inspect export_report.json')
    return result


def export(weights, output, imgsz=None, parity_rows=None, *, thresholds=.5, pretrained_override=None, latency_runs=10):
    network, checkpoint = load_four_class_checkpoint(weights, pretrained_override)
    if parity_rows is None:
        parity_rows = validation_rows(ROOT / 'datasets/verified_ade150_v1/manifest.jsonl', expected_images=580)[:4]
    return export_network(network, output, imgsz or checkpoint.get('imgsz', 640), parity_rows,
                          thresholds=thresholds, latency_runs=latency_runs,
                          checkpoint_metadata={
                              'checkpoint': str(Path(weights).resolve()), 'checkpoint_sha256': sha256(weights),
                              'pretrained_sha256': checkpoint['pretrained_sha256'],
                              'data_manifest_sha256': checkpoint.get('data_manifest_sha256'),
                              'epoch': checkpoint.get('epoch'),
                          })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int)
    parser.add_argument('--pretrained', type=Path)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'datasets/verified_ade150_v1/manifest.jsonl')
    parser.add_argument('--parity-images', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--latency-runs', type=int, default=10)
    args = parser.parse_args()
    selected = validation_rows(args.manifest)[:args.parity_images]
    report = export(args.weights, args.output, args.imgsz, selected, thresholds=args.threshold,
                    pretrained_override=args.pretrained, latency_runs=args.latency_runs)
    print(json.dumps({'parity_passed': report['parity_passed'], 'onnx': report['onnx'],
                      'output_shape': report['output_shape'], 'desktop_latency': report['desktop_cpu_network_latency']}), flush=True)

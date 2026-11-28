"""Validate the selected Campus22 checkpoint before publishing offline assets."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

os.environ['YOLO_AUTOINSTALL'] = 'false'

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

APP = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def tensor_for_image(rgb: np.ndarray, size: int = 640):
    """Exactly Ultralytics LetterBox(auto=False), then RGB NCHW / 255."""
    boxed = LetterBox((size, size), auto=False, scaleup=True)(image=rgb)
    return np.ascontiguousarray(boxed.transpose(2, 0, 1)[None], dtype=np.float32) / 255


def postprocess(output: np.ndarray, width: int, height: int, *, num_classes: int, conf=.3, max_det=100):
    if not isinstance(num_classes, int) or num_classes <= 0 or width <= 0 or height <= 0:
        raise ValueError('Invalid class count or image dimensions')
    if output.shape != (1, 300, 6):
        raise ValueError(f'Unexpected end-to-end output: {output.shape}')
    rows = output[0]
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] > conf) & (rows[:, 4] <= 1) &
                (rows[:, 5] >= 0) & (rows[:, 5] < num_classes) &
                (rows[:, 5] == np.floor(rows[:, 5]))].copy()
    if len(rows):
        boxes = torch.from_numpy(rows[:, :4].copy())
        scale_boxes((640, 640), boxes, (height, width))
        rows[:, :4] = boxes.numpy()
        rows = rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]
    return rows[:max_det]


def box_iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., right-left) * max(0., bottom-top)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-intersection
    return float(intersection / union) if union > 0 else 0.


def compare_rows(reference, actual):
    remaining = set(range(len(actual)))
    matches = []
    for row in reference:
        candidates = [i for i in remaining if int(actual[i, 5]) == int(row[5])]
        if not candidates:
            continue
        best = max(candidates, key=lambda i: box_iou(row, actual[i]))
        overlap = box_iou(row, actual[best])
        if overlap < .99:
            continue
        remaining.remove(best)
        matches.append({'class_id': int(row[5]), 'iou': overlap,
                        'confidence_delta': float(abs(row[4]-actual[best, 4])),
                        'bbox_max_delta_px': float(np.max(np.abs(row[:4]-actual[best, :4])))})
    passed = len(matches) == len(reference) == len(actual) and all(
        m['confidence_delta'] <= .001 and m['bbox_max_delta_px'] <= .5 for m in matches)
    return {'passed': passed, 'pytorch_count': len(reference), 'onnx_count': len(actual),
            'matches': matches}


def flutter_class_names():
    text = (APP / 'lib/core/config/campus_contract.dart').read_text(encoding='utf-8')
    match = re.search(r'const campusClassNames\s*=\s*<String>\s*(\[[\s\S]*?\])\s*;', text)
    if not match:
        raise RuntimeError('Cannot read the generated Flutter class contract')
    return ast.literal_eval(match.group(1))


def select_samples(before, labels, count):
    dataset_yaml = (APP / before['validation_dataset']).resolve()
    data = yaml.safe_load(dataset_yaml.read_text(encoding='utf-8'))
    if data.get('names') != dict(enumerate(labels)):
        raise RuntimeError('Validation dataset and checkpoint class IDs disagree')
    root = Path(data.get('path', dataset_yaml.parent))
    if not root.is_absolute():
        root = dataset_yaml.parent / root
    split = before['validation_split']
    image_dir = root / data[split]
    label_dir = root / 'labels' / split
    all_images = sorted(path for path in image_dir.iterdir()
                        if path.suffix.lower() in {'.jpg', '.jpeg', '.png'} and path.is_file())
    candidates = {i: [] for i in range(len(labels))}
    annotations, available = {}, Counter()
    for path in all_images:
        annotation = label_dir / f'{path.stem}.txt'
        areas = {}
        for line in annotation.read_text(encoding='utf-8').splitlines() if annotation.exists() else []:
            if not line.strip():
                continue
            fields = line.split()
            class_id = int(fields[0])
            if not 0 <= class_id < len(labels) or len(fields) != 5:
                raise RuntimeError(f'Invalid annotation: {annotation}')
            area = float(fields[3]) * float(fields[4])
            areas[class_id] = max(areas.get(class_id, 0), area)
            available[class_id] += 1
        annotations[path] = sorted(areas)
        for class_id, area in areas.items():
            candidates[class_id].append((area, path))
    for values in candidates.values():
        values.sort(key=lambda item: (-item[0], item[1].name))
    selected = []
    # Large annotated examples exercise rare classes before filling the sample.
    for rank in (0, 1):
        for values in candidates.values():
            if len(values) > rank and values[rank][1] not in selected:
                selected.append(values[rank][1])
    selected += [path for path in all_images if path not in selected]
    return selected[:count], annotations, available


def run(args):
    before = json.loads((Path(__file__).parent / 'checkpoint_before.json').read_text())
    original = (APP / before['checkpoint']).resolve()
    if sha256(original) != before['sha256']:
        raise RuntimeError('Original checkpoint hash changed; refusing export')
    if ultralytics.__version__ != before['checkpoint_ultralytics']:
        raise RuntimeError('Use checkpoint-matching Ultralytics 8.4.56')
    master = YOLO(str(original))
    labels = [master.names[i] for i in range(len(master.names))]
    if labels != before['labels'] or labels != flutter_class_names() or len(labels) != 22:
        raise RuntimeError('Campus22 checkpoint and Flutter labels disagree; integration stopped')
    if master.model.yaml.get('scale') != 'm' or not master.model.end2end:
        raise RuntimeError('Expected the original YOLO26m end-to-end head')
    assets = APP / 'assets/models'
    stage = APP / 'tools/local_inference/artifacts'
    stage.mkdir(exist_ok=True)
    target = assets / 'best.onnx'
    if target.exists() and not args.validate_only and not args.replace_assets:
        raise FileExistsError('Existing assets require an explicit backed-up --replace-assets migration')
    candidate = target if args.validate_only else stage / 'best.onnx'
    if args.validate_only and (assets / 'labels.txt').read_text().splitlines() != labels:
        raise RuntimeError('Packaged labels do not match the selected checkpoint')
    if not args.validate_only:
        copied = stage / 'best.pt'
        if copied.exists() or candidate.exists():
            raise FileExistsError('Export staging files already exist; do not overwrite another export')
        shutil.copy2(original, copied)
        try:
            YOLO(str(copied)).export(format='onnx', imgsz=640, batch=1,
                half=False, int8=False, dynamic=False, simplify=False, opset=17,
                nms=False, end2end=True, device='cpu')
        finally:
            if sha256(original) != before['sha256']:
                raise RuntimeError('Original hash changed during export')
    graph = onnx.load(str(candidate))
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(candidate), options, providers=['CPUExecutionProvider'])
    graph_names = ast.literal_eval(session.get_modelmeta().custom_metadata_map['names'])
    if graph_names != dict(enumerate(labels)):
        raise RuntimeError('ONNX graph labels and checkpoint labels disagree')
    input_info, = session.get_inputs()
    output_info, = session.get_outputs()
    if input_info.shape != [1, 3, 640, 640] or input_info.type != 'tensor(float)':
        raise RuntimeError(f'Unexpected input: {input_info.shape}, {input_info.type}')
    if output_info.shape != [1, 300, 6] or output_info.type != 'tensor(float)':
        raise RuntimeError(f'Unexpected output: {output_info.shape}, {output_info.type}')
    if any(node.op_type == 'NonMaxSuppression' for node in graph.graph.node):
        raise RuntimeError('Unexpected NMS operator in NMS-free checkpoint export')
    if any(t.data_type != onnx.TensorProto.FLOAT for t in graph.graph.initializer if t.data_type in
           (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE,
            onnx.TensorProto.INT8, onnx.TensorProto.UINT8)):
        raise RuntimeError('Non-FP32 learned initializer detected')
    config = {'schema_version': 1, 'model_name': 'YOLO26m', 'runtime': 'onnxruntime',
        'runtime_version': ort.__version__, 'execution_provider': 'CPUExecutionProvider',
        'source_checkpoint': before['checkpoint'], 'source_sha256': before['sha256'],
        'onnx_sha256': sha256(candidate), 'onnx_size_bytes': candidate.stat().st_size,
        'checkpoint_ultralytics': '8.4.56', 'export_ultralytics': ultralytics.__version__,
        'export_torch': torch.__version__, 'opset': 17, 'precision': 'FP32',
        'num_classes': len(labels), 'labels': labels, 'taxonomy': before['taxonomy'],
        'validation_dataset': before['validation_dataset'], 'validation_split': before['validation_split'],
        'input': {'name': input_info.name, 'shape': input_info.shape, 'dtype': 'float32',
                  'layout': 'NCHW', 'channels': 'RGB', 'scale': 1/255},
        'preprocess': {'letterbox': True, 'auto': False, 'scale_up': True,
                       'padding_value': 114, 'interpolation': 'bilinear', 'exif': 'baked_by_flutter'},
        'output': {'name': output_info.name, 'shape': output_info.shape, 'dtype': 'float32',
                   'format': 'xyxy_conf_class', 'coordinate_space': 'letterboxed_pixels',
                   'end2end': True, 'nms_in_graph': False, 'requires_nms': False},
        'confidence_threshold': .3, 'iou_threshold': .65, 'max_detections': 100}
    samples, annotations, available = select_samples(before, labels, args.images)
    if not samples:
        raise RuntimeError('No existing validation images; cannot claim parity')
    torch.set_num_threads(4)
    results = []
    for path in samples:
        with Image.open(path) as source:
            rgb = np.asarray(ImageOps.exif_transpose(source).convert('RGB'))
        h, w = rgb.shape[:2]
        # Fixed square, rect=False: same tensor as the Android static ONNX contract.
        prediction = master.predict(rgb[:, :, ::-1].copy(), imgsz=640, rect=False,
            conf=.3, iou=.65, max_det=100, device='cpu', verbose=False, save=False)[0]
        reference = prediction.boxes.data.cpu().numpy()
        tensor = tensor_for_image(rgb)
        started = time.perf_counter()
        output = session.run([output_info.name], {input_info.name: tensor})[0]
        elapsed = (time.perf_counter()-started)*1000
        actual = postprocess(output, w, h, num_classes=len(labels))
        comparison = compare_rows(reference, actual)
        comparison.update({'image': Path(os.path.relpath(path, APP)).as_posix(), 'image_sha256': sha256(path),
                           'width': w, 'height': h, 'onnx_pc_cpu_ms': elapsed,
                           'annotated_class_ids': annotations[path],
                           'pytorch': reference.tolist(), 'onnx': actual.tolist()})
        results.append(comparison)
        print(json.dumps({'image': path.name, 'passed': comparison['passed'],
                          'pt': len(reference), 'onnx': len(actual)}), flush=True)
    summary = {'passed': all(r['passed'] for r in results), 'images': results,
               'config': config, 'original_sha256_after': sha256(original),
               'original_unchanged': sha256(original) == before['sha256'],
               'torch_version_in_training': 'not recorded in checkpoint; not inferred'}
    summary['class_coverage'] = [{
        'class_id': i, 'label': label, 'available_annotations': available[i],
        'sample_annotated_images': sum(i in item['annotated_class_ids'] for item in results),
        'matched_detections': sum(match['class_id'] == i for item in results for match in item['matches']),
    } for i, label in enumerate(labels)]
    (stage / 'validation.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = ['# PyTorch vs ONNX: validacion MagicVision Campus22', '',
        f"Estado: {'VERIFICADO' if summary['passed'] else 'FALLO: no integrar'}. {len(results)} imagenes locales.", '',
        'Referencia: best.pt original con Ultralytics 8.4.56, CPU FP32, rect=False.',
        f"Checkpoint: `{before['checkpoint']}`. {len(labels)} clases reales.",
        f"Dataset: `{before['validation_dataset']}`; split `{before['validation_split']}`.",
        'ONNX: CPUExecutionProvider, mismo letterbox 640x640 y mismas imagenes.',
        'Criterios: igual cantidad y clase; IoU >= 0.99; delta confianza <= 0.001; delta caja <= 0.5 px.',
        'Se comparan predicciones entre runtimes, no aciertos contra ground truth ni precision/recall.', '',
        '| Imagen | PT | ONNX | IoU minimo | Delta confianza max. | Estado |',
        '|---|---:|---:|---:|---:|---|']
    for item in results:
        matches = item['matches']
        min_iou = f"{min(m['iou'] for m in matches):.7f}" if matches else 'N/A'
        max_conf = f"{max(m['confidence_delta'] for m in matches):.8f}" if matches else 'N/A'
        lines.append(f"| {Path(item['image']).name} | {item['pytorch_count']} | {item['onnx_count']} | {min_iou} | {max_conf} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += ['', '## Cobertura por clase', '',
        '| ID | Etiqueta | Anotaciones disponibles | Imagenes anotadas en muestra | Detecciones equivalentes |',
        '|---:|---|---:|---:|---:|']
    for item in summary['class_coverage']:
        lines.append(f"| {item['class_id']} | {item['label']} | {item['available_annotations']} | {item['sample_annotated_images']} | {item['matched_detections']} |")
    lines += ['', 'Una clase sin ejemplos o detecciones en esta muestra no tiene calidad validada por esta comparacion.',
        f"SHA256 best.pt antes/despues: `{before['sha256']}`.",
        f"SHA256 best.onnx: `{config['onnx_sha256']}`.",
        'El original se conserva. Detalle de cajas, scores, clases y hashes: `tools/local_inference/artifacts/validation.json`.', '',
        'Salida inspeccionada: float32 [1,300,6], xyxy (pixeles letterbox), score, class_id.',
        'YOLO26 end-to-end one-to-one: no incluye NonMaxSuppression y no requiere NMS externo.',
        'Las medidas de CPU del PC no representan latencia ni FPS del Samsung.',
        'La prueba fija rect=False para aislar la exportacion. AWS puede usar letterbox rectangular: no se afirma equivalencia de ese resize.',
        'Este reporte PC no valida paridad de codecs/resampling Android ni calidad por clase. Estado de runtime, camara y voz del telefono: [validacion S25 Ultra](../../MAGICVISION_S25_VALIDATION.md).']
    (APP / 'PYTORCH_VS_ONNX_VALIDATION.md').write_text('\n'.join(lines)+'\n')
    if not summary['passed'] or not summary['original_unchanged']:
        raise RuntimeError('Parity failed; integration must stop')
    # A real image and tensor used by Dart/native and Python tests, no external assets.
    usable = [item for item in results if item['width'] <= 1280 and item['height'] <= 1280 and item['onnx_count'] > 0]
    if not usable:
        raise RuntimeError('No nonempty fixture compatible with the Flutter image bounds')
    fixture_item = next((item for item in usable if any(row[5] >= 10 for row in item['onnx'])), usable[0])
    fixture = (APP / fixture_item['image']).resolve()
    shutil.copy2(fixture, stage / 'validation_image.jpg')
    with Image.open(fixture) as source:
        fixture_rgb = np.asarray(ImageOps.exif_transpose(source).convert('RGB'))
    fixture_tensor = tensor_for_image(fixture_rgb)
    session.run([output_info.name], {input_info.name: fixture_tensor})[0].astype('<f4').tofile(stage / 'validation_output.bin')
    (stage / 'validation_fixture.json').write_text(json.dumps(fixture_item, indent=2)+'\n')
    if args.validate_only:
        packaged_config = json.loads((assets / 'model_config.json').read_text())
        if packaged_config['onnx_sha256'] != config['onnx_sha256'] or packaged_config['labels'] != labels:
            raise RuntimeError('Packaged configuration does not match the validated graph')
    else:
        # Publish only after class, graph, hash and prediction parity checks pass.
        temporary = assets / 'best.onnx.tmp'
        shutil.copy2(candidate, temporary)
        if sha256(temporary) != config['onnx_sha256']:
            raise RuntimeError('ONNX changed while publishing')
        temporary.replace(target)
        (assets / 'labels.txt').write_text('\n'.join(labels)+'\n', encoding='utf-8')
        (assets / 'model_config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'config': config, 'original_unchanged': True}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', type=int, default=40)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--replace-assets', action='store_true')
    run(parser.parse_args())

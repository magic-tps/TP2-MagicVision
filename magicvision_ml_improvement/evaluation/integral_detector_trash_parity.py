"""CPU equivalence check: pinned REAL22 PT one2one vs original app ONNX."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from verified_data import rows
from public_priority_segmentation import sha, save_json

BASELINE = ROOT / 'training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt'
BASELINE_SHA = 'd4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a'
APP_ONNX = ROOT.parent / '01_app_magicvision_final/app_flutter_magicvision/assets/models/best.onnx'
APP_SHA = '4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1'
DEFAULT_REPORT = ROOT / 'reports/integral_optimization_20261118/integral_detector_trash_parity.json'


def check(output=DEFAULT_REPORT):
    if sha(BASELINE) != BASELINE_SHA or sha(APP_ONNX) != APP_SHA:
        raise ValueError('Pinned original detector changed')
    torch.set_num_threads(2)
    model = YOLO(str(BASELINE)).model.float().eval()
    default_end2end = model.model[-1].end2end
    model.model[-1].end2end = True
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(APP_ONNX), sess_options=options, providers=['CPUExecutionProvider'])
    # Inspect the original network before its TopK, without changing the source
    # file. TopK ordering and boundary membership can differ for rounded ties.
    graph = onnx.load(str(APP_ONNX))
    raw_name = '/model.23/Concat_3_output_0'
    if not any(raw_name in n.output for n in graph.graph.node):
        raise ValueError('Pinned original pre-TopK network tensor not found')
    graph.graph.output.append(onnx.helper.make_tensor_value_info(raw_name, onnx.TensorProto.FLOAT, [1, 26, 8400]))
    raw_session = ort.InferenceSession(graph.SerializeToString(), sess_options=options, providers=['CPUExecutionProvider'])
    admissible = {r['parent_id'] for r in rows(ROOT / 'datasets/verified_trash_train_v1/manifest.jsonl') if r['split'] == 'val'}
    selected = [r for r in rows(ROOT / 'datasets/verified_lvis_trash_v1/manifest.jsonl')
                if r['id'] in admissible and not r['verified_negative']][:2]
    results = []
    for row in selected:
        rgb = np.array(Image.open(row['image']).convert('RGB'))
        tensor = np.ascontiguousarray(LetterBox((640, 640), auto=False)(image=rgb).transpose(2, 0, 1)[None]).astype('float32') / 255
        with torch.inference_mode():
            pt_output, pt_heads = model(torch.from_numpy(tensor))
            pt = pt_output.numpy()
            pt_raw = model.model[-1]._inference(pt_heads['one2one']).numpy()
        ort_output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        onnx_raw = raw_session.run([raw_name], {raw_session.get_inputs()[0].name: tensor})[0]
        raw_box_error = float(np.max(np.abs(pt_raw[:, :4] - onnx_raw[:, :4])))
        raw_score_error = float(np.max(np.abs(pt_raw[:, 4:] - onnx_raw[:, 4:])))
        a, b, matched = pt[0], ort_output[0], []
        for value in b:
            candidates = a[a[:, 5] == value[5]]
            if len(candidates):
                other = candidates[np.argmin(np.max(np.abs(candidates[:, :4] - value[:4]), axis=1))]
                lt, rb = np.maximum(value[:2], other[:2]), np.minimum(value[2:4], other[2:4])
                intersection = np.prod(np.maximum(rb - lt, 0))
                union = np.prod(value[2:4]-value[:2]) + np.prod(other[2:4]-other[:2]) - intersection
                matched.append({'box_abs_max': float(np.max(np.abs(value[:4]-other[:4]))),
                                'conf_abs': float(abs(value[4]-other[4])),
                                'iou': float(intersection/union) if union > 0 else 1.0})
        raw_max = float(np.max(np.abs(pt-ort_output)))
        result = {'id': row['id'], 'shapes': [list(pt.shape), list(ort_output.shape)],
                  'raw_abs_max': raw_max, 'class_rows_equal': bool(np.array_equal(a[:, 5], b[:, 5])),
                  'matched_rows': len(matched),
                  'matched_box_abs_max': max(x['box_abs_max'] for x in matched),
                  'matched_conf_abs_max': max(x['conf_abs'] for x in matched),
                  'matched_iou_min': min(x['iou'] for x in matched),
                  'pre_topk_shape': list(pt_raw.shape),
                  'pre_topk_box_abs_max_pixels': raw_box_error,
                  'pre_topk_score_abs_max': raw_score_error,
                  'passed': bool(raw_box_error < .01 and raw_score_error < .0002)}
        results.append(result)
    report = {'checkpoint_sha256': BASELINE_SHA, 'onnx_sha256': APP_SHA,
              'runtime': 'ultralytics8.4.159 vs original ONNX8.4.56',
              'legacy_default_end2end': default_end2end, 'explicit_end2end': True,
              'tests': results, 'passed': len(results) == 2 and all(r['passed'] for r in results),
              'held_out_test_images_used': 0, 'device': 'CPU'}
    report['decision'] = 'Pre-TopK one2one tensors match; output row order/boundary can differ due to floating point TopK ties'
    report['original_files_unchanged'] = sha(BASELINE) == BASELINE_SHA and sha(APP_ONNX) == APP_SHA
    save_json(output, report)
    if not report['passed']:
        raise ValueError('Original PT one2one does not reproduce original app ONNX; training prohibited')
    return report


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))

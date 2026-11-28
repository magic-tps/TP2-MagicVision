"""CPU export, two-VAL PT/ONNX parity, and protected raw-logit invariance.

Optionally re-runs the existing fixed MOT person evaluation, with no retuning.
No original model, source app, source data or source policy is modified.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'training'), str(ROOT / 'evaluation')]
from public_priority_segmentation import sha, save_json
from verified_data import rows
from integral_detector_trash import (BASELINE, BASELINE_SHA, classifier_row_parameters,
    assert_only_trash_changed, load_original, state_copy)


def make_raw_session(path, options):
    graph = onnx.shape_inference.infer_shapes(onnx.load(str(path)))
    shapes = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
              for value in [*graph.graph.value_info, *graph.graph.output]}
    candidates = [node.output[0] for node in graph.graph.node if node.op_type == 'Concat'
                  and shapes.get(node.output[0]) == [1, 26, 8400]]
    if len(candidates) != 1:
        raise ValueError(f'Expected unique decoded pre-TopK [1,26,8400] tensor: {candidates}')
    name = candidates[0]
    graph.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 26, 8400]))
    return ort.InferenceSession(graph.SerializeToString(), sess_options=options, providers=['CPUExecutionProvider']), name


def audit(checkpoint, output, skip_export=False, mot=False):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    source = torch.load(checkpoint, map_location='cpu', weights_only=False)
    provenance = source.get('integral_detector_trash', {})
    if provenance.get('original_sha256') != BASELINE_SHA or provenance.get('only_copied_class_id') != 10:
        raise ValueError('Only a reconstructed row10 staging artifact can be exported')
    original = load_original().cpu().eval()
    candidate = YOLO(str(checkpoint), task='detect').model.float().cpu().eval()
    candidate.model[-1].end2end = original.model[-1].end2end = True
    invariant = assert_only_trash_changed(state_copy(original), candidate.state_dict(),
                                         classifier_row_parameters(original), require_change=True)
    onnx_path = checkpoint.with_suffix('.onnx')
    if not skip_export:
        if onnx_path.exists():
            raise FileExistsError('Staging ONNX already exists; use --skip-export to audit it')
        exporter = YOLO(str(checkpoint), task='detect')
        exporter.model.model[-1].end2end = True
        actual = Path(exporter.export(format='onnx', imgsz=640, batch=1, device='cpu',
                                     dynamic=False, half=False, opset=17, simplify=False, nms=False)).resolve()
        if actual != onnx_path:
            raise ValueError('Unexpected staging export destination')
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=['CPUExecutionProvider'])
    if session.get_outputs()[0].shape != [1, 300, 6]:
        raise ValueError('App output shape contract changed')
    raw_session, raw_name = make_raw_session(onnx_path, options)
    admissible = {r['parent_id'] for r in rows(ROOT / 'datasets/verified_trash_train_v1/manifest.jsonl') if r['split'] == 'val'}
    selected = [r for r in rows(ROOT / 'datasets/verified_lvis_trash_v1/manifest.jsonl')
                if r['id'] in admissible and not r['verified_negative']][:2]
    tests = []
    for row in selected:
        rgb = np.array(Image.open(row['image']).convert('RGB'))
        image = np.ascontiguousarray(LetterBox((640, 640), auto=False)(image=rgb).transpose(2, 0, 1)[None]).astype('float32')/255
        tensor = torch.from_numpy(image)
        with torch.inference_mode():
            _, original_heads = original(tensor)
            _, candidate_heads = candidate(tensor)
            before = original.model[-1]._inference(original_heads['one2one'])
            after = candidate.model[-1]._inference(candidate_heads['one2one'])
        protected = [i for i in range(26) if i != 14]  # 4 bbox + class10 at channel14
        raw = raw_session.run([raw_name], {raw_session.get_inputs()[0].name: image})[0]
        pt = after.numpy()
        box_error = float(np.max(np.abs(pt[:, :4] - raw[:, :4])))
        score_error = float(np.max(np.abs(pt[:, 4:] - raw[:, 4:])))
        frozen_exact = bool(torch.equal(before[:, protected], after[:, protected]))
        test = {'id': row['id'], 'original_vs_staging_box_and_other21_scores_bitwise_equal': frozen_exact,
                'original_vs_staging_protected_max_abs': float((before[:, protected]-after[:, protected]).abs().max()),
                'trash_score_max_change': float((before[:, 14]-after[:, 14]).abs().max()),
                'staging_pt_vs_onnx_pre_topk_box_abs_max_pixels': box_error,
                'staging_pt_vs_onnx_pre_topk_score_abs_max': score_error,
                'passed': frozen_exact and box_error < .01 and score_error < .0002}
        tests.append(test)
    result = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
              'onnx': str(onnx_path), 'onnx_sha256': sha(onnx_path), 'output_shape': [1, 300, 6],
              'original_sha256': BASELINE_SHA, 'tensor_invariance': invariant,
              'tests': tests, 'passed': len(tests) == 2 and all(r['passed'] for r in tests),
              'device': 'CPU', 'cuda_initialized': torch.cuda.is_initialized(),
              'test281_used': False, 'source_policy_modified': False,
              'limitation': 'Other class raw scores and all decoded boxes are protected; final TopK membership can still change'}
    save_json(output, result)
    if not result['passed']:
        raise ValueError('CPU staging parity/protected logit audit failed')
    if mot:
        from integral_actual_detector_video import run
        mot_output = output.parent / 'integral_detector_trash_mot_person.json'
        mot_result = run(onnx_path, mot_output)
        baseline = json.loads((ROOT / 'reports/integral_optimization_20261118/actual_detector_video/actual_detector_comparison.json').read_text())
        keys = ['tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'ground_truth_boxes']
        result['mot_person'] = {'report': str(mot_output), 'fixed_threshold': .30,
            'fixed_metrics_identical': all(baseline['results'][variant][key] == mot_result['results'][variant][key]
                                           for variant in ('before', 'after') for key in keys),
            'results': mot_result['results'], 'scope': 'Fixed 70-frame MOT person check; not full22-class validation'}
        save_json(output, result)
    if sha(BASELINE) != BASELINE_SHA:
        raise AssertionError('Original checkpoint changed')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-export', action='store_true')
    parser.add_argument('--mot', action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(args.model, args.output, args.skip_export, args.mot), indent=2))

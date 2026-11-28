"""Small CPU ONNX fixtures verify the fixed640 app export and parity gates."""
from pathlib import Path
import re
import sys

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import four_class_detector_export as exporter


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.nc, self.end2end = 4, True
        self.cv3 = nn.ModuleList(nn.Sequential(nn.Conv2d(3, 4, 1)) for _ in range(3))
        self.one2one_cv3 = nn.ModuleList(nn.Sequential(nn.Conv2d(3, 4, 1)) for _ in range(3))


class ToyDetector(nn.Module):
    def __init__(self, empty=False):
        super().__init__()
        self.model = nn.Sequential(ToyHead())
        self.nc, self.names = 4, dict(enumerate(exporter.NAMES))
        index = torch.arange(300)
        xy = torch.stack((20 + index % 20 * 20, 20 + index // 20 * 20), dim=1).float()
        self.register_buffer('boxes', torch.cat((xy, xy + 10), dim=1))
        self.register_buffer('classes', index.remainder(4).float())
        self.register_buffer('scores', torch.full((300,), .1) if empty else .99 - index.float() * .003)

    def forward(self, images):
        # Keep the fixed640 input in the graph without a heavy detector body.
        mean = images.mean(dim=(1, 2, 3))[:, None]
        scores = self.scores[None] + mean * .001
        boxes = self.boxes[None].expand(images.shape[0], -1, -1)
        classes = self.classes[None].expand(images.shape[0], -1)
        return torch.cat((boxes, scores[..., None], classes[..., None]), dim=2)


@pytest.fixture
def rows(tmp_path):
    result = []
    for index in range(4):
        path = tmp_path / f'original{index}.png'
        Image.fromarray(np.full((64, 64, 3), index * 50, dtype=np.uint8)).save(path)
        result.append({'id': f'photo{index}', 'image': str(path), 'sha256': exporter.sha256(path),
                       'width': 64, 'height': 64, 'split': 'val', 'source': 'synthetic_human_box_fixture',
                       'source_annotation_sha256': str(index) * 64, 'annotation_origin': 'public_original_human_bbox',
                       'exhaustive_classes': [index], 'boxes': [{'class_id': index, 'bbox_xyxy': [1, 1, 3, 3]}]})
    return result


def test_four_parity_photographs_are_predeclared_by_class_and_stable_id(rows):
    selected, representatives = exporter.select_parity_rows(list(reversed(rows)))
    assert [row['id'] for row in selected] == ['photo0', 'photo1', 'photo2', 'photo3']
    assert representatives == dict(zip(exporter.NAMES, ['photo0', 'photo1', 'photo2', 'photo3']))
    with pytest.raises(ValueError, match='containing class'):
        exporter.select_parity_rows(rows[:3])


def test_cpu_onnx17_exact_app_contract_and_nonvacuous_top100_parity(rows, tmp_path):
    selected, representatives = exporter.select_parity_rows(rows)
    output = tmp_path / 'toy_export640'
    report = exporter.export_network(ToyDetector(), output, selected, representatives=representatives, latency_runs=0)
    assert report['parity_passed'] and report['parity_above_threshold_detections'] > 0
    assert report['input_shape'] == [1, 3, 640, 640] and report['output_shape'] == [1, 300, 6]
    assert report['input_name'] == 'images' and report['output_name'] == 'output0'
    assert report['model_to_canonical_class_ids'] == [0, 10, 5, 13]
    assert report['actual_classifier_finals_checked'] == 6
    assert report['license_sha256'] == exporter.LICENSE_SHA256
    assert report['desktop_cpu_network_latency'] is None
    graph = onnx.load(report['onnx'])
    assert graph.opset_import[0].version == 17
    metadata = {item.key: item.value for item in graph.metadata_props}
    assert metadata['end2end'] == 'True' and metadata['task'] == 'detect'
    # Kotlin's metadata reader extracts quoted strings. Numeric dict keys must
    # remain unquoted so they do not masquerade as extra class names.
    assert re.findall(r"['\"]([^'\"]+)['\"]", metadata['names']) == list(exporter.NAMES)
    with pytest.raises(FileExistsError):
        exporter.export_network(ToyDetector(), output, selected, latency_runs=0)


def test_empty_high_confidence_predictions_do_not_approve_export(rows, tmp_path):
    output = tmp_path / 'empty_toy_export640'
    with pytest.raises(ValueError, match='Meaningful'):
        exporter.export_network(ToyDetector(empty=True), output, rows, latency_runs=0)
    import json
    report = json.loads((output / 'export_report.json').read_text(encoding='utf-8'))
    assert not report['parity_passed'] and report['parity_above_threshold_detections'] == 0
    assert all(item['passed'] and item['torch_detections'] == 0 for item in report['parity_checks'])


def test_decoded_parity_allows_tie_permutation_and_empty_photographs():
    first = {'class_id': 0, 'score': .8, 'bbox_xyxy': [10, 10, 20, 20]}
    second = {'class_id': 3, 'score': .8, 'bbox_xyxy': [30, 30, 40, 40]}
    assert exporter.compare_decoded([first, second], [second, first])['passed']
    assert exporter.compare_decoded([], [])['passed']
    assert not exporter.compare_decoded([first], [])['passed']
    assert not exporter.compare_decoded([first], [{**first, 'class_id': 1}])['passed']
    assert not exporter.compare_decoded([first], [{**first, 'score': .7}])['passed']


def test_wrong_actual_classifier_count_is_rejected_before_output(rows, tmp_path):
    network = ToyDetector()
    network.model[-1].one2one_cv3[1][-1] = nn.Conv2d(3, 22, 1)
    output = tmp_path / 'bad_head'
    with pytest.raises(ValueError, match='genuine four-class'):
        exporter.export_network(network, output, rows, latency_runs=0)
    assert not output.exists()


def test_original_source_init4_topk_exports_at128_in_temporary_test_directory(tmp_path):
    """Smoke the real Detect TopK graph; this is no trained-model parity claim."""
    from training.four_class_detector_model import AppDetectorOutput, build_detector

    torch.set_num_threads(2)
    wrapper = AppDetectorOutput(build_detector()).eval()
    image = torch.zeros(1, 3, 128, 128)
    path = tmp_path / 'untrained_init4_cpu_smoke128.onnx'
    with torch.inference_mode():
        expected = wrapper(image).numpy()
        torch.onnx.export(wrapper, image, str(path), input_names=['images'], output_names=['output0'],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(path)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    actual = session.run(['output0'], {'images': image.numpy()})[0]
    assert actual.shape == expected.shape == (1, 300, 6)
    assert np.isfinite(actual).all() and np.all((actual[..., 5] >= 0) & (actual[..., 5] < 4))
    # Tied low-score rows can differ in order or box; compare only their score
    # multiset here. Production approval requires decoded nonempty >0.30 parity.
    np.testing.assert_allclose(np.sort(actual[..., 4]), np.sort(expected[..., 4]), rtol=1e-4, atol=1e-4)

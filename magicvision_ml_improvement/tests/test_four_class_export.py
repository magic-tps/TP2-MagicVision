from pathlib import Path
import sys

import numpy as np
from PIL import Image
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.four_class_export import export_network


def test_raw_four_class_onnx17_and_cpu_parity(tmp_path):
    torch.manual_seed(20261119)
    network = torch.nn.Conv2d(3, 4, 8, stride=8)
    rows = []
    for index, shape in enumerate([(13, 23), (23, 13)]):
        rgb = np.random.default_rng(index).integers(0, 256, (*shape, 3), dtype=np.uint8)
        path = tmp_path / f'{index}.png'
        Image.fromarray(rgb).save(path)
        rows.append({'id': str(index), 'image': str(path), 'split': 'val',
                     'source': 'ADE20K_original', 'annotation_origin': 'public_original_human_mask'})
    report = export_network(network, tmp_path / 'export', 128, rows, latency_runs=0)
    assert report['output_shape'] == [1, 4, 16, 16]
    assert report['parity_passed'] and len(report['parity_checks']) == 2
    graph = onnx.load(report['onnx'])
    assert graph.opset_import[0].version == 17
    assert graph.graph.output[0].name == 'four_class_logits'
    properties = {item.key: item.value for item in graph.metadata_props}
    assert properties['activation'] == 'sigmoid' and properties['background'] == 'implicit'
    assert properties['output_channels'] == '4'

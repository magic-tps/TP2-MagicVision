from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.four_class_eval import (
    confusion_matrix, confusion_metrics, decode_four_class_logits, evaluate_model,
    letterbox_geometry, preprocess_rgb, reconstruct_four_class_logits, remap_ade150_mask,
)


def test_threshold_background_conflicts_and_per_class_thresholds():
    logits = torch.tensor([-1., 2., 3., -1.]).reshape(1, 4, 1, 1).repeat(1, 1, 2, 2)
    assert np.all(decode_four_class_logits(logits, (2, 2), (2, 2)) == 3)
    assert np.all(decode_four_class_logits(logits, (2, 2), (2, 2), [.5, .5, .99, .5]) == 2)
    assert np.all(decode_four_class_logits(torch.zeros_like(logits), (2, 2), (2, 2)) == 1)
    labels, confidence = decode_four_class_logits(torch.full_like(logits, -1), (2, 2), (2, 2), with_confidence=True)
    assert not labels.any() and not confidence.any()
    logits[:, 1] = logits[:, 2]
    assert np.all(decode_four_class_logits(logits, (2, 2), (2, 2)) == 2)


def test_interpolates_logits_before_sigmoid_or_label_decisions():
    logits = torch.full((1, 4, 1, 2), -10.)
    logits[0, 0, 0] = torch.tensor([-1., 8.])
    decoded = decode_four_class_logits(logits, (1, 4), (1, 4))
    early_sigmoid = F.interpolate(logits.sigmoid(), (1, 4), mode='bilinear', align_corners=False)
    assert decoded[0, 1] == 1
    assert early_sigmoid[0, 0, 0, 1] < .5


def test_letterbox_odd_padding_original_coordinates_and_rgb_scaling():
    assert letterbox_geometry((13, 23), (32, 32)) == (18, 32, 7, 0)
    logits = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).repeat(1, 4, 1, 1)
    boxed = F.interpolate(logits, (32, 32), mode='bilinear', align_corners=False)
    expected = F.interpolate(boxed[:, :, 7:25, :], (13, 23), mode='bilinear', align_corners=False)
    assert torch.equal(reconstruct_four_class_logits(logits, (13, 23), (32, 32)), expected)
    rgb = np.zeros((13, 23, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    tensor = preprocess_rgb(rgb, 32)
    assert tensor.shape == (3, 32, 32)
    assert torch.all(tensor[0, 7:25] == 1) and torch.all(tensor[2, 7:25] == 0)
    assert torch.all(tensor[:, :7] == 114 / 255)


def test_original_ade_mapping_and_ignore_never_become_background():
    native = np.array([[12, 138, 53, 59, 14, 58, 0, 149, 255]], dtype=np.uint8)
    assert remap_ade150_mask(native).tolist() == [[1, 2, 3, 3, 4, 4, 0, 0, 255]]
    truth = np.array([[0, 1, 2, 3, 4, 255]], dtype=np.uint8)
    prediction = np.array([[1, 1, 0, 3, 2, 4]], dtype=np.uint8)
    matrix = confusion_matrix(prediction, truth)
    metrics = confusion_metrics(matrix)
    assert metrics['valid_pixels'] == 5 and matrix[4].sum() == 0
    assert metrics['classes']['person']['tp_pixels'] == 1
    assert metrics['classes']['person']['fp_pixels'] == 1
    assert metrics['classes']['trash_can']['fn_pixels'] == 1
    assert metrics['classes']['person']['iou'] == .5
    assert metrics['fitness'] == (.5 + 0 + 1 + 0) / 4


class ConstantPerson(torch.nn.Module):
    def forward(self, images):
        output = torch.full((len(images), 4, images.shape[2] // 8, images.shape[3] // 8), -4., device=images.device)
        output[:, 0] = 4
        return output


def test_cpu_validation_original_resolution_batching_and_mode_restore(tmp_path):
    rows = []
    for index, shape in enumerate([(13, 23), (23, 13), (16, 16)]):
        rgb = np.zeros((*shape, 3), dtype=np.uint8)
        native = np.full(shape, 12, dtype=np.uint8)
        native[0, 0] = 255
        image, mask = tmp_path / f'{index}.jpg', tmp_path / f'{index}.png'
        Image.fromarray(rgb).save(image)
        Image.fromarray(native).save(mask)
        rows.append({'image': str(image), 'mask': str(mask), 'split': 'val',
                     'source': 'ADE20K_original', 'annotation_origin': 'public_original_human_mask'})
    network = ConstantPerson().train()
    progress = []
    metrics = evaluate_model(network, rows, 'cpu', 128, batch=2, mask_encoding='ade150', progress=lambda done, total: progress.append((done, total)))
    assert network.training
    assert metrics['images'] == 3 and metrics['ignored_pixels'] == 3
    assert metrics['classes']['person']['iou'] == 1
    assert metrics['fitness'] == .25
    assert metrics['valid_pixels'] == sum(h * w for h, w in [(13, 23), (23, 13), (16, 16)]) - 3
    assert progress == [(2, 3), (3, 3)]
    assert 'per_image' not in metrics
    detail = evaluate_model(network, rows, 'cpu', 128, batch=2, mask_encoding='ade150', include_per_image=True)
    assert len(detail['per_image']) == 3
    assert np.array_equal(np.sum([item['matrix_predicted_rows_true_columns'] for item in detail['per_image']], axis=0),
                          metrics['matrix_predicted_rows_true_columns'])
    assert detail['per_image'][0]['id'] == '0'
    assert detail['per_image'][0]['priority_classes']['person']['tp_pixels'] == 13 * 23 - 1
    assert set(detail['per_image'][0]['priority_classes']) == {'person', 'trash_can', 'stairs', 'door'}
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError, match='held out'):
        evaluate_model(network, rows, 'cpu', 128)


@pytest.mark.parametrize('logits', [torch.zeros(1, 5, 2, 2), torch.zeros(2, 4, 2, 2), torch.zeros(1, 4, 2, 2, dtype=torch.long)])
def test_rejects_fifth_channel_batches_or_labels(logits):
    with pytest.raises(ValueError):
        decode_four_class_logits(logits, (10, 20), (32, 32))

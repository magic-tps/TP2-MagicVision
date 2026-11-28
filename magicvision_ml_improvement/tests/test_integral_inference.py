from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from integral_inference import PRIORITY_LUT, decode_native_logits, reconstruct_logits, letterbox_geometry


def test_collapsing_classes_before_interpolation_changes_a_real_argmax():
    logits = torch.full((1, 150, 1, 2), -10.0)
    logits[0, 0, 0] = torch.tensor([2.0, 0.0])
    logits[0, 1, 0] = torch.tensor([0.0, 2.0])
    logits[0, 12, 0] = 1.1
    native, priority, _ = decode_native_logits(logits, (1, 3), (1, 3))
    assert native[0, 1] == 12 and priority[0, 1] == 1
    background = logits[:, np.flatnonzero(PRIORITY_LUT == 0)].amax(1, keepdim=True)
    early = F.interpolate(torch.cat((background, logits[:, 12:13]), 1), (1, 3), mode='bilinear', align_corners=False)
    assert early.argmax(1)[0, 0, 1] == 0


@pytest.mark.parametrize('shape', [(17, 29), (29, 17), (32, 32), (7, 40), (1, 5)])
@pytest.mark.parametrize('chunk', [1, 16, 47, 150])
def test_chunked_native_decoder_matches_full_reconstruction_and_softmax(shape, chunk):
    generator = torch.Generator().manual_seed(20261118)
    logits = torch.randn((1, 150, 4, 5), generator=generator)
    expected = reconstruct_logits(logits, shape, (32, 32))
    expected_probability, expected_labels = expected.softmax(1).max(1)
    native, priority, probability = decode_native_logits(logits, shape, (32, 32), chunk, True)
    assert np.array_equal(native, expected_labels[0].numpy())
    assert np.array_equal(priority, PRIORITY_LUT[expected_labels[0].numpy()])
    assert np.allclose(probability, expected_probability[0].numpy(), atol=2e-7, rtol=2e-6)


def test_ties_keep_lowest_native_class_across_chunk_boundaries():
    logits = torch.zeros((1, 150, 2, 2))
    logits[:, 12] = 2
    logits[:, 138] = 2
    native, priority, probability = decode_native_logits(logits, (3, 5), (32, 32), 16)
    assert np.all(native == 12) and np.all(priority == 1) and probability is None


def test_letterbox_geometry_matches_odd_padding_and_native_border_coordinates():
    assert letterbox_geometry((13, 23), (32, 32)) == (18, 32, 7, 0)
    logits = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).repeat(1, 150, 1, 1)
    actual = reconstruct_logits(logits, (13, 23), (32, 32))
    boxed = F.interpolate(logits, (32, 32), mode='bilinear', align_corners=False)
    reference = F.interpolate(boxed[:, :, 7:25, :], (13, 23), mode='bilinear', align_corners=False)
    assert torch.equal(actual, reference)


@pytest.mark.parametrize('logits', [torch.zeros(1, 5, 3, 3), torch.zeros(2, 150, 3, 3), torch.zeros(1, 150, 3, 3, dtype=torch.long)])
def test_native_decoder_rejects_collapsed_maps_batches_and_integer_labels(logits):
    with pytest.raises(ValueError):
        decode_native_logits(logits, (10, 20), (32, 32))

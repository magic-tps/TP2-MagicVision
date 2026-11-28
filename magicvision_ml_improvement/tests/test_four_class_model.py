"""CPU checks for the four-channel foreground/background training contract."""
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from training.four_class_model import (
    ADE_GROUPS, BACKGROUND_ADE_IDS, NAMES, _foreground_classifier, build_model,
    foreground_loss, protect_batch_norm_stats, set_trainable,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'models/semantic_preparation/yolo26l-sem-ade20k.pt'


@pytest.fixture(scope='module')
def model():
    torch.set_num_threads(2)
    return build_model(SOURCE)


def test_real_model_has_only_four_outputs_and_preserves_pretrained_features(model):
    from ultralytics import YOLO

    original = YOLO(str(SOURCE), task='semantic').model
    original_state = original.state_dict()
    changed_keys = {f'model.17.{branch}.1.{kind}'
                    for branch in ('classifier', 'aux_head') for kind in ('weight', 'bias')}
    assert set(model.state_dict()) == set(original_state)
    for key, value in model.state_dict().items():
        if key not in changed_keys:
            assert torch.equal(value, original_state[key]), key
    del original
    assert model.nc == model.yaml['nc'] == model.model[-1].nc == 4
    assert model.names == dict(enumerate(NAMES))
    assert model.output_activation == 'sigmoid'
    assert model.four_class_metadata['teacher_targets'] is None
    assert model.four_class_metadata['pseudo_masks'] is False
    assert not any(isinstance(layer, nn.Conv2d) and layer.out_channels == 150 for layer in model.modules())
    image = torch.randn(2, 3, 64, 64)
    model.train()
    protect_batch_norm_stats(model)
    bn = [layer for layer in model.modules() if isinstance(layer, nn.modules.batchnorm._BatchNorm)]
    before = [(layer.running_mean.clone(), layer.running_var.clone()) for layer in bn]
    # The persistent guard must survive a later train() call.
    model.train()
    with torch.no_grad():
        main, aux = model(image)
    assert main.shape == (2, 4, 8, 8)
    assert aux.shape == (2, 4, 4, 4)
    assert all(not layer.training for layer in bn)
    assert all(torch.equal(layer.running_mean, mean) and torch.equal(layer.running_var, var)
               for layer, (mean, var) in zip(bn, before))
    model.eval()
    with torch.no_grad():
        output = model(image)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (2, 4, 8, 8)


def test_seed_equal_ade_evidence_has_background_group_prior():
    # With equal ADE evidence the nonlinear grouped log-odds are exactly
    # log(group_size/144), so deleting 146 outputs cannot activate everything.
    original = nn.Conv2d(3, 150, 1)
    with torch.no_grad():
        original.weight.fill_(0.75)
        original.bias.fill_(1.25)
    seeded = _foreground_classifier(original)
    probability = seeded(torch.randn(1, 3, 2, 2)).sigmoid()
    for index, group in enumerate(ADE_GROUPS):
        expected = len(group) / (len(BACKGROUND_ADE_IDS) + len(group))
        torch.testing.assert_close(probability[:, index], torch.full((1, 2, 2), expected))
    assert len(BACKGROUND_ADE_IDS) == 144


def test_dense_loss_matches_binary_reference_and_ignores_255():
    logits = torch.linspace(-2, 2, 24).reshape(1, 4, 2, 3).requires_grad_()
    mask = torch.tensor([[[0, 1, 2], [3, 4, 255]]])
    loss, metrics = foreground_loss(logits, mask)
    valid = mask != 255
    bces, dices = [], []
    for channel in range(4):
        selected = logits[:, channel][valid]
        target = (mask[valid] == channel + 1).float()
        bces.append(F.binary_cross_entropy_with_logits(selected, target))
        probability = selected.sigmoid()
        dices.append(1 - (2 * (probability * target).sum() + 1) /
                     (probability.sum() + target.sum() + 1))
    expected = torch.stack(bces).mean() + torch.stack(dices).mean()
    torch.testing.assert_close(loss, expected)
    assert metrics['valid_pixels'].item() == 5
    loss.backward()
    assert torch.equal(logits.grad[0, :, 1, 2], torch.zeros(4))
    assert all(not value.requires_grad for value in metrics.values())


def test_background_is_negative_for_all_four_channels():
    logits = torch.zeros(1, 4, 2, 2, requires_grad=True)
    loss, _ = foreground_loss(logits, torch.zeros(1, 2, 2, dtype=torch.long))
    loss.backward()
    assert bool((logits.grad > 0).all())


def test_all_ignored_main_and_aux_have_zero_loss_and_gradients():
    main = torch.randn(2, 4, 4, 4, requires_grad=True)
    aux = torch.randn(2, 4, 2, 2, requires_grad=True)
    loss, metrics = foreground_loss((main, aux), torch.full((2, 8, 8), 255, dtype=torch.long))
    assert loss.item() == 0
    assert metrics['valid_pixels'].item() == 0
    loss.backward()
    assert torch.equal(main.grad, torch.zeros_like(main))
    assert torch.equal(aux.grad, torch.zeros_like(aux))


def test_auxiliary_binary_ce_has_exact_scale_and_masked_interpolation_gradients():
    main = torch.randn(1, 4, 4, 6, requires_grad=True)
    aux = torch.randn(1, 4, 2, 3, requires_grad=True)
    mask = torch.tensor([[[0, 1, 255, 2, 4, 255], [3, 255, 0, 1, 255, 4],
                          [2, 4, 255, 3, 0, 255], [255, 255, 255, 255, 255, 255]]])
    loss, metrics = foreground_loss((main, aux), mask, bce_weight=0, dice_weight=0, aux_weight=.4)
    upsampled = F.interpolate(aux, mask.shape[-2:], mode='bilinear', align_corners=False)
    valid = mask != 255
    expected = .4 * torch.stack([
        F.binary_cross_entropy_with_logits(upsampled[:, channel][valid],
                                           (mask[valid] == channel + 1).float())
        for channel in range(4)
    ]).mean()
    expected_gradient = torch.autograd.grad(expected, aux, retain_graph=True)[0]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics['aux_loss'], expected)
    loss.backward()
    torch.testing.assert_close(aux.grad, expected_gradient)
    assert not main.grad.any()


def test_warmup_and_neck_trainable_phases(model):
    set_trainable(model, 'head')
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {'model.17.classifier.1.weight', 'model.17.classifier.1.bias',
                         'model.17.aux_head.1.weight', 'model.17.aux_head.1.bias'}
    set_trainable(model, 'neck', freeze_before=10)
    assert all(parameter.requires_grad == (int(name.split('.')[1]) >= 10)
               for name, parameter in model.named_parameters())


def test_loss_rejects_ade_ids_instead_of_silently_treating_them_as_background():
    with pytest.raises(ValueError, match='Mask labels'):
        foreground_loss(torch.zeros(1, 4, 1, 1), torch.tensor([[[12]]]))


def test_unverified_checkpoint_is_rejected_before_loading(tmp_path):
    unverified = tmp_path / 'unverified.pt'
    unverified.write_bytes(b'not a trusted pretrained model')
    with pytest.raises(ValueError, match='verified original'):
        build_model(unverified)

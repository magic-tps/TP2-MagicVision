"""CPU transfer, app output and partial-annotation supervision checks."""
import torch
from torch import nn
import torch.nn.functional as F
import pytest
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from training.four_class_detector_model import (
    DEFAULT_PRETRAINED, SOURCE_SHA256, SOURCE_CLASS_IDS, NAMES, AppDetectorOutput,
    CoverageBCE, attach_coverage_loss, build_detector, classifier_layers,
    detector_parameter_groups, freeze_batch_norm_stats, set_detector_trainable, sha256,
)


@pytest.fixture(scope='module')
def transferred():
    torch.set_num_threads(2)
    source = YOLO(str(DEFAULT_PRETRAINED), task='detect').model.cpu().float().eval()
    source.model[-1].end2end = True
    candidate = build_detector().eval()
    return source, candidate


def test_six_actual_classifier_finals_are_exact_source_rows(transferred):
    source, candidate = transferred
    before, after = source.state_dict(), candidate.state_dict()
    classifiers = classifier_layers(candidate)
    assert len(classifiers) == 6
    assert set(before) == set(after)
    allowed = {name + suffix for name in classifiers for suffix in ('.weight', '.bias')}
    for name, value in after.items():
        if name in allowed:
            assert value.shape[0] == 4
            assert torch.equal(value, before[name][list(SOURCE_CLASS_IDS)]), name
        else:
            assert torch.equal(value, before[name]), name
    head = candidate.model[-1]
    assert head.nc == candidate.nc == candidate.yaml['nc'] == 4
    assert head.no == 8 and head.end2end and candidate.yaml['end2end']
    assert candidate.names == dict(enumerate(NAMES))
    assert all(layer.out_channels == 4 for layer in classifiers.values())
    assert candidate.four_class_detector_metadata['glass_door14_merged'] is False
    assert candidate.four_class_detector_metadata['teacher_targets'] is None
    assert sha256(DEFAULT_PRETRAINED) == SOURCE_SHA256


def test_both_branches_keep_raw_box_outputs_and_features_unchanged(transferred):
    source, candidate = transferred
    source.eval()
    candidate.eval()
    image = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        _old, before = source(image)
        output, after = candidate(image)
        app = AppDetectorOutput(candidate)(image)
    assert output.shape == app.shape == (1, 300, 6)
    assert torch.equal(output, app)
    assert bool(((app[..., 4] >= 0) & (app[..., 4] <= 1)).all())
    assert bool(((app[..., 5] >= 0) & (app[..., 5] < 4)).all())
    assert torch.equal(app[..., 5], app[..., 5].round())
    for branch in ('one2many', 'one2one'):
        assert before[branch]['boxes'].shape == after[branch]['boxes'].shape
        assert torch.equal(before[branch]['boxes'], after[branch]['boxes'])
        assert all(torch.equal(old, new) for old, new in zip(before[branch]['feats'], after[branch]['feats']))
        torch.testing.assert_close(after[branch]['scores'], before[branch]['scores'][:, list(SOURCE_CLASS_IDS)], rtol=1e-5, atol=1e-6)


def test_unknown_class_negatives_have_zero_gradient_but_positive_gt_is_retained():
    scores = torch.zeros(2, 3, 4, requires_grad=True)
    targets = torch.zeros_like(scores)
    targets[0, 0, 2] = .7  # A provided positive is supervised despite non-exhaustive class coverage.
    criterion = CoverageBCE()
    criterion.coverage = torch.tensor([[True, False, False, False], [False, True, False, False]])
    loss = criterion(scores, targets)
    loss.sum().backward()
    assert scores.grad[0, 0, 2] < 0
    assert bool((scores.grad[0, :, 0] > 0).all())
    assert bool((scores.grad[1, :, 1] > 0).all())
    assert not scores.grad[0, :, 1].any() and not scores.grad[1, :, 0].any()
    assert not scores.grad[:, :, 3].any()
    assert not scores.grad[0, 1:, 2].any()


def test_full_coverage_is_exact_native_bce_and_missing_coverage_fails():
    criterion = CoverageBCE()
    scores, target = torch.randn(2, 5, 4), torch.rand(2, 5, 4)
    with pytest.raises(ValueError, match='explicit'):
        criterion(scores, target)
    criterion.coverage = torch.ones(2, 4, dtype=torch.bool)
    torch.testing.assert_close(criterion(scores, target), F.binary_cross_entropy_with_logits(scores, target, reduction='none'))
    criterion.coverage.zero_()
    unknown = torch.full((2, 5, 4), float('nan'), requires_grad=True)
    loss = criterion(unknown, torch.zeros_like(unknown)).sum()
    assert loss.item() == 0
    loss.backward()
    assert not unknown.grad.any()


def test_trainable_groups_freeze_early_features_and_have_no_duplicates(transferred):
    _source, candidate = transferred
    set_detector_trainable(candidate, freeze_before=10)
    groups = detector_parameter_groups(candidate)
    members = [id(parameter) for group in groups for parameter in group['params']]
    assert len(members) == len(set(members))
    assert set(members) == {id(parameter) for parameter in candidate.parameters() if parameter.requires_grad}
    assert all(parameter.requires_grad == (int(name.split('.')[1]) >= 10)
               for name, parameter in candidate.named_parameters())
    for group in groups:
        assert group['lr'] == (1e-4 if group['group_name'].startswith('classifier') else 1e-5)
        assert all((parameter.ndim > 1) == (group['param_group'] == 'weight') for parameter in group['params'])
    candidate.train()
    freeze_batch_norm_stats(candidate)
    assert all(not layer.training for layer in candidate.modules() if isinstance(layer, nn.modules.batchnorm._BatchNorm))


def test_native_end2end_loss_trains_both_four_class_branches_on_cpu(transferred):
    _source, candidate = transferred
    set_detector_trainable(candidate, classifier_only=True)
    candidate.args = get_cfg()
    criterion = attach_coverage_loss(candidate)
    candidate.train()
    freeze_batch_norm_stats(candidate)
    candidate.zero_grad(set_to_none=True)
    images = torch.randn(2, 3, 64, 64)
    batch = {'img': images, 'cls': torch.empty(0, 1), 'bboxes': torch.empty(0, 4),
             'batch_idx': torch.empty(0), 'class_coverage': torch.tensor([[True, True, False, False]] * 2)}
    predictions = candidate(images)
    loss, metrics = criterion(predictions, batch)
    assert bool(torch.isfinite(loss).all())
    loss.sum().backward()
    for name, layer in classifier_layers(candidate).items():
        assert layer.bias.grad is not None, name
        assert layer.bias.grad[:2].abs().sum() > 0, name
        assert not layer.bias.grad[2:].any(), name
    candidate.eval()

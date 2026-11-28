"""CPU tests against the actual pinned REAL22 architecture; no GPU access."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'training'))
from integral_detector_trash import (BASELINE, TRASH_ID, TrashOnlyBCE, TrashRowTrainer,
    assert_only_trash_changed, attach_loss, classifier_row_parameters,
    freeze_batch_norm, load_original, rebuild_from_original, state_copy)


@pytest.fixture(scope='module', autouse=True)
def cpu_only():
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    yield
    assert not torch.cuda.is_initialized()


def test_bce_unknown_classes_have_no_loss_or_gradient():
    scores = torch.randn(2, 35, 22, requires_grad=True)
    targets = torch.zeros_like(scores)
    targets[0, :4, 10] = .75
    actual = TrashOnlyBCE()(scores, targets)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(scores[..., 10:11], targets[..., 10:11], reduction='none')
    assert torch.equal(actual, expected)
    actual.sum().backward()
    assert scores.grad[..., 10].abs().sum() > 0
    assert torch.count_nonzero(scores.grad[..., [i for i in range(22) if i != 10]]) == 0


def test_actual_model_step_changes_only_row10_and_no_bn_buffers():
    model = load_original()
    model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
    # Mimic BaseTrainer's requires_grad reset, then invoke its actual override.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    trainer = object.__new__(TrashRowTrainer)
    optimizer = trainer.build_optimizer(model, lr=.001)
    selected = classifier_row_parameters(model)
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in selected.values()}
    assert all(g['weight_decay'] == 0 for g in optimizer.param_groups)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == set(selected)
    initial = state_copy(model)
    model.train()
    freeze_batch_norm(model)
    assert all(not module.training for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d))
    image = torch.rand(2, 3, 96, 96)
    for positive in (True, False):
        batch = {'img': image, 'batch_idx': torch.tensor([0., 1.]) if positive else torch.zeros(0),
                 'cls': torch.full((2, 1), 10.) if positive else torch.zeros(0, 1),
                 'bboxes': torch.tensor([[.5, .5, .4, .4], [.3, .4, .2, .3]]) if positive else torch.zeros(0, 4)}
        optimizer.zero_grad()
        predictions = model(image)
        loss, _ = model.criterion(predictions, batch)
        assert torch.isfinite(loss).all()
        loss.sum().backward()
        for name, parameter in selected.items():
            assert parameter.grad is not None, name
            assert parameter.grad[10].abs().sum() > 0, name
            assert torch.count_nonzero(parameter.grad[[i for i in range(22) if i != 10]]) == 0, name
        optimizer.step()
        assert_only_trash_changed(initial, model.state_dict(), selected, require_change=True)
    # Compare exact inherited TAL assignment/normalizer to full original BCE.
    # Only the BCE reduction is replaced; the same human targets reach TAL.
    standard = v8DetectionLoss(model, tal_topk=7, tal_topk2=1)
    partial = model.criterion.one2one
    assert type(standard.assigner) is type(partial.assigner)
    assert standard.assigner.topk == partial.assigner.topk == 7
    assert standard.assigner.topk2 == partial.assigner.topk2 == 1
    assert type(standard.bbox_loss) is type(partial.bbox_loss)


def test_unknown_label_is_rejected():
    model = load_original()
    model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
    criterion = attach_loss(model)
    with pytest.raises(ValueError, match='Only verified'):
        criterion.one2one.get_assigned_targets_and_loss({}, {'cls': torch.tensor([[3.]])})


def test_reconstruction_discards_nonrow_ema_drift(tmp_path):
    checkpoint = torch.load(BASELINE, map_location='cpu', weights_only=False)
    original = checkpoint['model']
    selected = classifier_row_parameters(original)
    before = state_copy(original)
    with torch.no_grad():
        for parameter in selected.values():
            parameter[10].add_(.125)
        # Deliberately corrupt a protected weight and a BN running buffer.
        original.model[0].conv.weight.add_(1)
        original.model[0].bn.running_mean.add_(1)
    fake_best, output = tmp_path / 'fake_ema.pt', tmp_path / 'row10_only.pt'
    torch.save(checkpoint, fake_best)
    report = rebuild_from_original(fake_best, output)
    result = torch.load(output, map_location='cpu', weights_only=False)['model']
    assert_only_trash_changed(before, result.state_dict(), selected, require_change=True)
    assert report['all_other_parameters_and_buffers_bitwise_equal']
    assert result.model[-1].end2end
    assert len(report['changed_row10_tensors']) == 12


def test_protected_rows_and_buffers_are_enforced():
    before = {'classifier.weight': torch.zeros(22, 2), 'running_mean': torch.zeros(2)}
    after = {k: v.clone() for k, v in before.items()}
    after['classifier.weight'][3, 0] = 1
    with pytest.raises(AssertionError, match='Forbidden classifier rows'):
        assert_only_trash_changed(before, after, {'classifier.weight'})
    after['classifier.weight'].zero_()
    after['running_mean'][0] = 1
    with pytest.raises(AssertionError, match='Forbidden parameter/buffer'):
        assert_only_trash_changed(before, after, {'classifier.weight'})

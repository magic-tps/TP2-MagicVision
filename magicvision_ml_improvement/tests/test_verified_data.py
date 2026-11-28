from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'training'))
from verified_data import remap_ade150, cross_split_quarantine
from verified_ade150 import fold_ade_confusion


def test_original_ids_are_preserved_including_rare_trash_and_both_stair_classes():
    raw = np.array([[0, 1, 13, 139, 54, 60, 15, 59, 150]], dtype=np.uint8)
    assert remap_ade150(raw).tolist() == [[255, 0, 12, 138, 53, 59, 14, 58, 149]]
    with pytest.raises(ValueError):
        remap_ade150(np.array([[151]], dtype=np.uint8))


def test_cross_split_perceptual_cluster_quarantines_all_members_not_only_one_pair():
    records = [
        {'id': 'a', 'sha256': 'a', 'pixel_sha256': 'a', 'phash': '0000000000000000', 'split': 'train'},
        {'id': 'b', 'sha256': 'b', 'pixel_sha256': 'b', 'phash': '0000000000000001', 'split': 'val'},
        {'id': 'c', 'sha256': 'c', 'pixel_sha256': 'c', 'phash': '000000000000001f', 'split': 'train'},
        {'id': 'safe', 'sha256': 'd', 'pixel_sha256': 'd', 'phash': 'ffffffffffffffff', 'split': 'test'},
    ]
    accepted, excluded = cross_split_quarantine(records)
    assert [r['id'] for r in accepted] == ['safe']
    assert len(excluded) == 1
    assert set(excluded[0]['ids']) == {'a', 'b', 'c'}


def test_ade_priority_fitness_counts_other_classes_as_false_positive_background():
    matrix = np.zeros((150, 150), dtype=np.int64)  # true row / predicted column
    matrix[138, 138] = 8
    matrix[0, 138] = 2
    matrix[138, 0] = 4
    matrix[53, 59] = 5  # Different stair subtypes remain one user priority.
    result = fold_ade_confusion(matrix)
    assert result['classes']['trash_can']['precision'] == pytest.approx(.8)
    assert result['classes']['trash_can']['recall'] == pytest.approx(8 / 12)
    assert result['classes']['stairs']['iou'] == 1.0


def test_point_interpolation_matches_full_map_bilinear_including_image_borders():
    import torch
    import torch.nn.functional as F
    from verified_point_loss import point_logits
    source = torch.randn(2, 7, 4, 5)
    points = torch.arange(15 * 19)[None].expand(2, -1)
    actual = point_logits(source, points, 15, 19)
    expected = F.interpolate(source, (15, 19), mode='bilinear', align_corners=False).flatten(2)
    assert torch.allclose(actual, expected, atol=3e-6)


@pytest.mark.parametrize('all_ignored', [False, True])
@pytest.mark.parametrize('weighted', [False, True])
def test_full_grid_point_losses_match_original_values_and_gradients(all_ignored, weighted):
    import torch
    from types import SimpleNamespace
    from ultralytics.utils.loss import SemanticSegmentationLoss
    from verified_point_loss import weighted_point_losses
    model = torch.nn.Module()
    model.register_parameter('anchor', torch.nn.Parameter(torch.zeros(1)))
    model.model = [SimpleNamespace(nc=150)]
    model.args = SimpleNamespace(data='verified')
    weights = torch.linspace(.2, 2.0, 150) if weighted else None
    if weighted:
        model.class_weights = weights
    source = torch.randn(2, 150, 8, 9, requires_grad=True)
    other = source.detach().clone().requires_grad_()
    target = torch.randint(0, 150, (2, 8, 9))
    target[:, :2] = 255
    if all_ignored:
        target[:] = 255
    expected, _ = SemanticSegmentationLoss(model)(source, {'semantic_mask': target})
    ce, dice = weighted_point_losses(other.flatten(2), target.flatten(1), (target.flatten(1) != 255).float(), weights)
    actual = (ce + dice) * 2
    expected.backward()
    actual.backward()
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.allclose(source.grad, other.grad, atol=1e-6)


def test_lvis_missing_category_never_becomes_a_negative_and_partial_masks_are_rejected():
    from verified_lvis_trash import exhaustive_trash
    image = {'neg_category_ids': [], 'not_exhaustive_category_ids': []}
    assert not exhaustive_trash(image, [])
    assert exhaustive_trash(image, [{'category_id': 23}])
    assert exhaustive_trash({**image, 'neg_category_ids': [23]}, [])
    assert not exhaustive_trash({**image, 'neg_category_ids': [23]}, [{'category_id': 23}])
    assert not exhaustive_trash({**image, 'not_exhaustive_category_ids': [23]}, [{'category_id': 23}])


def test_verified_point_sampling_keeps_unknown_unsupervised_and_preserves_stratum_area():
    import torch
    from types import SimpleNamespace
    from verified_point_loss import VerifiedPointLoss
    model = torch.nn.Module()
    model.register_parameter('anchor', torch.nn.Parameter(torch.zeros(1)))
    model.model = [SimpleNamespace(nc=150)]
    model.args = SimpleNamespace(data='verified')
    loss = VerifiedPointLoss(model)
    labels = torch.tensor([[[0, 12, 138, 53, 14, 255]], [[255, 255, 255, 255, 255, 255]]])
    indices, target, importance = loss.sample(labels)
    assert importance[0].sum().item() == 5
    assert importance[1].sum().item() == 0
    assert not ((target == 255) & (importance > 0)).any()
    assert {0, 12, 138, 53, 14} == set(target[0][importance[0] > 0].tolist())


def test_legacy_training_modes_are_closed_by_the_current_user_policy(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('legacy_training_policy_test', ROOT / 'training/campus22.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.check(tmp_path / 'not_used.yaml', existing_labels=True)['ready']
    assert not module.check(tmp_path / 'not_used.yaml', pilot=True)['ready']


def test_human_mask_crops_preserve_full_object_and_stay_inside_source_pixels():
    from verified_trash_dataset import crop_rectangle
    for box in ([0, 0, 4, 6], [610, 450, 30, 30], [200, 120, 50, 90]):
        l, t, r, b = crop_rectangle(box, 640, 480)
        assert 0 <= l < r <= 640 and 0 <= t < b <= 480
        x, y, w, h = box
        assert l <= x and t <= y and r >= x + w and b >= y + h


def test_legacy_priority_train_cannot_silently_reuse_the_mirror_or_proposals(tmp_path):
    from priority_semantic import train
    with pytest.raises(ValueError, match='source policy'):
        train(tmp_path / 'data.yaml', tmp_path / 'run', tmp_path / 'weights.pt')


def test_false_positive_gate_keeps_recall_and_cannot_win_by_predicting_nothing():
    sys.path.insert(0, str(ROOT / 'evaluation'))
    from verified_evaluate import select_threshold
    hist = np.zeros((2, 1000), dtype=np.int64)
    hist[0, 800] = 8800
    hist[1, 800] = 8000
    negatives = np.zeros((2, 1000), dtype=np.int64)
    selected = select_threshold(hist, 10000, negatives, .6, 0.0, .8, 2000)
    assert selected['passed'] and selected['precision'] >= .90
    assert selected['recall'] == .8
    sparse = np.zeros_like(hist)
    sparse[:, 999] = 100
    assert not select_threshold(sparse, 10000, negatives, .6, 0.0, .8, 2000)['passed']


def test_false_positive_gate_rejects_an_increase_in_confirmed_negative_photos():
    sys.path.insert(0, str(ROOT / 'evaluation'))
    from verified_evaluate import select_threshold
    hist = np.zeros((2, 1000), dtype=np.int64)
    hist[:, 700] = 8000
    negatives = np.zeros((2, 1000), dtype=np.int64)
    negatives[:, 800] = 16
    assert not select_threshold(hist, 10000, negatives, .6, 0.0, .8, 2000)['passed']


def test_veto_uses_relative_recall_when_baseline_is_below_the_raw_replacement_floor():
    sys.path.insert(0, str(ROOT / 'evaluation'))
    from verified_evaluate import select_threshold
    hist = np.zeros((2, 1000), dtype=np.int64)
    hist[0, 700] = 2100
    hist[1, 700] = 1950
    negatives = np.zeros((2, 1000), dtype=np.int64)
    assert not select_threshold(hist, 10000, negatives, .2, 0.0, .9, 200)['passed']
    result = select_threshold(hist, 10000, negatives, .2, 0.0, .9, 200,
                              minimum_cutoff=1, absolute_recall_floor=0)
    assert result['passed'] and result['recall'] >= .95 * .2

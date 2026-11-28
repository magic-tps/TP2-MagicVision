from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
from integral_component_veto import apply_component_veto, component_features, apply_component_features, FEATURES


def example():
    baseline = np.zeros((12, 17), dtype=np.bool_)
    baseline[1:5, 1:5] = True
    baseline[7:10, 10:15] = True
    score = np.zeros(baseline.shape, dtype=np.float32)
    score[1:5, 1:5] = .8
    score[1, 1] = .01
    score[7:10, 10:15] = .02
    return baseline, score


@pytest.mark.parametrize('feature', FEATURES)
def test_veto_never_creates_a_new_positive_pixel(feature):
    baseline, score = example()
    for cutoff in (0, .01, .05, .5, 1):
        prediction = apply_component_veto(baseline, score, feature, cutoff)
        assert prediction.dtype == np.bool_
        assert not (prediction & ~baseline).any()


def test_veto_preserves_geometry_including_low_score_pixels_of_accepted_object():
    baseline, score = example()
    prediction = apply_component_veto(baseline, score, 'mean', .1)
    assert prediction[1, 1]
    assert np.array_equal(prediction[1:5, 1:5], baseline[1:5, 1:5])
    assert not prediction[7:10, 10:15].any()
    assert prediction.sum() == 16


def test_unknown_baseline_pixels_are_never_foreground_even_with_high_expert_probability():
    baseline = np.array([[0, 1, 255], [255, 0, 255]], dtype=np.uint8)
    result = apply_component_veto(baseline, np.ones(baseline.shape, dtype=np.float32), 'mean', .01)
    assert result.tolist() == [[False, True, False], [False, False, False]]


@pytest.mark.parametrize('shape', [(0, 0), (0, 3), (5, 0), (3, 7)])
def test_empty_geometry_does_not_grow_foreground(shape):
    baseline = np.zeros(shape, dtype=np.bool_)
    score = np.ones(shape, dtype=np.float32)
    result = apply_component_veto(baseline, score, 'p25', .01)
    assert result.shape == shape and not result.any()


def test_diagonal_pixels_belong_to_the_same_eight_connected_component():
    baseline = np.eye(3, dtype=np.bool_)
    scores = np.array([[.1, 0, 0], [0, .9, 0], [0, 0, .9]], dtype=np.float32)
    labels, features = component_features(baseline, scores)
    assert len(features) == 1 and features[0]['area'] == 3
    assert np.array_equal(apply_component_veto(baseline, scores, 'median', .5), baseline)
    assert labels[0, 0] == labels[1, 1] == labels[2, 2]


def test_component_features_ignore_background_scores_and_expose_fixed_quantiles():
    baseline = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    scores = np.array([[.2, .6], [1, 1]], dtype=np.float32)
    labels, rows = component_features(baseline, scores)
    row = rows[0]
    assert row['mean'] == pytest.approx(.4)
    assert row['p25'] == pytest.approx(.3)
    assert row['p50'] == pytest.approx(.4)
    assert row['median'] == row['p50']
    assert row['p75'] == pytest.approx(.5)
    assert row['fraction_above_0.5'] == .5
    assert np.array_equal(apply_component_features(labels, rows, 'mean', .3), baseline == 1)


def test_min_area_drops_entire_small_component_instead_of_eroding_it():
    baseline, score = example()
    result = apply_component_veto(baseline, score, 'mean', 0, min_area=16)
    assert result.sum() == 16 and result[1:5, 1:5].all()
    assert not result[7:10, 10:15].any()


@pytest.mark.parametrize('bad', [np.nan, np.inf, -0.01, 1.01])
def test_invalid_expert_values_are_not_silently_interpreted_as_evidence(bad):
    baseline = np.ones((2, 2), dtype=np.bool_)
    score = np.full((2, 2), bad, dtype=np.float32)
    with pytest.raises(ValueError):
        apply_component_veto(baseline, score, 'mean', .05)


def test_native_label_maps_cannot_be_mistaken_for_an_accepted_binary_baseline():
    with pytest.raises(ValueError):
        apply_component_veto(np.array([[2]], dtype=np.uint8), np.array([[.8]], dtype=np.float32), 'mean', .05)

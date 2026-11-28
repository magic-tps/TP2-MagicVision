"""Synthetic CPU contract tests for class10-only whole-box NMS.

No model, dataset, GPU or held-out audit sample is used by this module.
"""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))
from integral_detector_trash_nms import nms_trash_detections


def assert_same_objects(actual, expected):
    assert len(actual) == len(expected)
    assert all(value is original for value, original in zip(actual, expected))


def test_empty_input_and_duplicate_boxes_keep_highest_confidence():
    assert nms_trash_detections([]) == []
    lower = [.1, .2, .6, .8, .40]
    higher = [.1, .2, .6, .8, .90, 10]
    assert_same_objects(nms_trash_detections([lower, higher]), [higher])


def test_equal_confidence_duplicate_tie_keeps_original_first_index():
    first = [.1, .2, .6, .8, .70]
    second = [.1, .2, .6, .8, .70, 10]
    assert_same_objects(nms_trash_detections([first, second]), [first])
    assert_same_objects(nms_trash_detections([second, first]), [second])


def test_selection_uses_score_but_return_order_is_original_input_order():
    person = [.1, .1, .5, .5, .01, 0]
    lower_duplicate = [.1, .1, .5, .5, .20]
    far_box = [.7, .7, .9, .9, .30]
    higher_duplicate = [.1, .1, .5, .5, .95, 10]
    chair = [.7, .7, .9, .9, .01, 15]
    result = nms_trash_detections([person, lower_duplicate, far_box,
                                   higher_duplicate, chair])
    assert_same_objects(result, [person, far_box, higher_duplicate, chair])


def test_iou_equal_threshold_is_retained_and_strictly_greater_is_suppressed():
    # The smaller box occupies exactly half of the larger: IoU is exactly 0.5.
    larger = [0., 0., 1., 1., .9]
    smaller = [0., 0., .5, 1., .8]
    assert_same_objects(nms_trash_detections([larger, smaller], iou_threshold=.5),
                        [larger, smaller])
    assert_same_objects(nms_trash_detections([larger, smaller], iou_threshold=.499),
                        [larger])
    identical = [0., 0., 1., 1., .7]
    assert_same_objects(nms_trash_detections([larger, identical], iou_threshold=1.),
                        [larger, identical])


def test_nonoverlapping_touching_boxes_survive_zero_iou_threshold():
    left = [0., 0., .5, 1., .9]
    right = [.5, 0., 1., 1., .8]
    assert_same_objects(nms_trash_detections([left, right], iou_threshold=0.),
                        [left, right])


def test_other21_ids_are_never_suppressed_or_reordered_even_with_invalid_geometry():
    # All protected classes overlap trash or have invalid geometry/low scores;
    # their original objects and positions among retained detections must remain.
    others = [[.1, .1, .6, .8, .001, class_id]
              for class_id in range(22) if class_id != 10]
    others[2][:4] = [float('nan'), .8, .1, -.5]
    trash_high = [.1, .1, .6, .8, .99, 10]
    trash_low = [.1, .1, .6, .8, .01]
    detections = [*others[:7], trash_low, *others[7:15], trash_high, *others[15:]]
    expected = [*others[:15], trash_high, *others[15:]]
    result = nms_trash_detections(detections)
    assert_same_objects(result, expected)
    assert others[2][0] != others[2][0]  # The protected NaN was not repaired.


@pytest.mark.parametrize('invalid', [
    [0., 0., 0., 1., .9],
    [.5, .2, .1, .8, .9],
    [.1, .8, .5, .2, .9],
    [.1, .2, .5, .2, .9],
    [float('nan'), .1, .5, .5, .9],
    [.1, .1, float('inf'), .5, .9],
    [.1, .1, .5, .5, float('nan')],
    [.1, .1, .5, .5, float('inf')],
])
def test_nonfinite_empty_or_reversed_trash_boxes_are_discarded(invalid):
    protected = [0., 0., 0., 1., .001, 21]
    assert_same_objects(nms_trash_detections([invalid, protected]), [protected])


def test_geometry_scores_and_identity_are_preserved_without_clipping():
    # Unclipped IoU is 1/7; clipping both to [0,1] would make them identical.
    first = [-1., -1., 1., 1., .87654321]
    second = [0., 0., 2., 2., .7654321, 10]
    first_snapshot, second_snapshot = first.copy(), second.copy()
    result = nms_trash_detections([first, second], iou_threshold=.5)
    assert_same_objects(result, [first, second])
    assert first == first_snapshot
    assert second == second_snapshot

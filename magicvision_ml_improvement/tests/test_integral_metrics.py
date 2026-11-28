from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))
from integral_suite import counts, metrics, boundary_counts, NAMES


def test_ignore_pixels_cannot_become_false_positives_or_true_negatives():
    truth = np.array([[255, 1, 2], [0, 3, 4]], dtype=np.uint8)
    pred = np.array([[2, 1, 0], [2, 3, 4]], dtype=np.uint8)
    matrix = counts(pred, truth, 5)
    result = metrics(matrix, NAMES)
    assert matrix.sum() == 5
    assert result['classes']['trash_can']['fp_pixels'] == 1
    assert result['classes']['trash_can']['fn_pixels'] == 1
    assert result['classes']['person']['iou'] == 1


def test_missing_classes_are_reported_separately_from_present_class_miou():
    matrix = np.zeros((150, 150), dtype=np.int64)
    matrix[12, 12] = 100
    result = metrics(matrix, [str(i) for i in range(150)])
    assert result['miou_all_declared_classes'] == 1 / 150
    assert result['miou_classes_with_nonzero_union'] == 1


def test_unknown_hole_does_not_fabricate_an_object_boundary():
    truth = np.ones((15, 15), dtype=np.uint8)
    truth[6:9, 6:9] = 255
    pred = np.ones_like(truth)
    result = boundary_counts(pred, truth)
    # A full-frame class has no inner contour; ignored hole is not an object.
    assert not result.any()


def test_boundary_tolerance_and_image_edges_are_explicit():
    truth = np.zeros((20, 20), dtype=np.uint8)
    truth[5:15, 5:15] = 2
    pred = np.zeros_like(truth)
    pred[5:15, 6:16] = 2
    exact, tolerant = boundary_counts(pred, truth, 0), boundary_counts(pred, truth, 2)
    assert tolerant[1, 0] == tolerant[1, 1]
    assert tolerant[1, 2] == tolerant[1, 3]
    assert exact[1, 0] < exact[1, 1]

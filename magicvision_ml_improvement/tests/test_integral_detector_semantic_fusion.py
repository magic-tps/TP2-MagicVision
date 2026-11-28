"""Synthetic CPU contract tests for the whole-box semantic veto.

No model, dataset, GPU or held-out audit sample is used by this module.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))
from integral_detector_semantic_fusion import build_integrals, fuse_detections


def identities(values):
    return {id(value) for value in values}


def quadrant_boxes():
    return [[0., 0., .5, .5, .06], [.5, 0., 1., .5, .10],
            [0., .5, .5, 1., .20], [.5, .5, 1., 1., .30]]


def quadrant_pixel_map(counts):
    pixels = np.zeros((20, 20), dtype=np.uint16)
    for (y, x), count in zip(((0, 0), (0, 10), (10, 0), (10, 10)), counts):
        tile = np.zeros(100, dtype=np.uint16)
        tile[:count] = 985
        pixels[y:y+10, x:x+10] = tile.reshape(10, 10)
    return pixels


def test_integral_thresholds_include_boundary_bins_and_exclude_background():
    pixels = np.array([[0, 499, 500, 749, 750],
                       [899, 900, 984, 985, 999]], dtype=np.uint16)
    integrals = build_integrals(pixels)
    assert set(integrals) == {.50, .75, .90, .985}
    for threshold, expected in ((.50, 8), (.75, 6), (.90, 4), (.985, 2)):
        integral = integrals[threshold]
        assert integral.shape == (3, 6)
        assert np.all(integral[0] == 0)
        assert np.all(integral[:, 0] == 0)
        assert integral[-1, -1] == expected
    # The two 985+ pixels lie only in the bottom-right part of the raster.
    assert integrals[.985][1, -1] == 0
    assert integrals[.985][-1, 3] == 0


def test_kept_box_keeps_original_geometry_score_and_object_identity():
    pixels = np.zeros((10, 10), dtype=np.uint16)
    pixels[1:3, 2:6] = 985  # Eight pixels in a 4x3 ROI.
    integral = build_integrals(pixels)[.985]
    box = [.21, .11, .59, .39, .87654321]
    snapshot = box.copy()
    kept = fuse_detections([box], integral, pixels.shape, detector_threshold=.05,
                           minimum_fraction=.66, minimum_pixels=8)
    assert len(kept) == 1 and kept[0] is box
    assert box == snapshot
    # Eight out of twelve, rather than eight out of the continuous box area.
    assert fuse_detections([box], integral, pixels.shape, minimum_fraction=.67,
                           minimum_pixels=8) == []
    assert fuse_detections([box], integral, pixels.shape, minimum_fraction=.01,
                           minimum_pixels=9) == []


def test_roi_is_clipped_to_raster_bounds_without_changing_kept_box():
    pixels = np.zeros((10, 10), dtype=np.uint16)
    pixels[0:2, 0:4] = 900  # Eight pixels in clipped ROI [0:3,0:4].
    box = [-.3, -.2, .4, .3, .8, 10]
    integral = build_integrals(pixels)[.90]
    result = fuse_detections([box], integral, pixels.shape, minimum_fraction=.66,
                             minimum_pixels=8)
    assert len(result) == 1 and result[0] is box
    assert box == [-.3, -.2, .4, .3, .8, 10]
    assert fuse_detections([box], integral, pixels.shape, minimum_fraction=.67,
                           minimum_pixels=8) == []


@pytest.mark.parametrize('box', [
    [0., 0., 0., .5, .8],
    [.7, .2, .2, .8, .8],
    [.1, .7, .8, .2, .8],
    [1.2, .2, 1.5, .8, .8],
    [.1, 1.1, .4, 1.5, .8],
    [float('nan'), .1, .4, .5, .8],
    [.1, .1, float('inf'), .5, .8],
    [.1, .1, .4, .5, float('nan')],
])
def test_empty_reversed_outside_or_nonfinite_trash_roi_is_vetoed(box):
    pixels = np.full((10, 10), 999, dtype=np.uint16)
    integral = build_integrals(pixels)[.50]
    assert fuse_detections([box], integral, pixels.shape) == []


def test_empty_inputs_or_empty_semantic_support_produce_no_trash_boxes():
    pixels = np.zeros((10, 10), dtype=np.uint16)
    integral = build_integrals(pixels)[.50]
    assert fuse_detections([], integral, pixels.shape) == []
    assert fuse_detections([[0., 0., 1., 1., .99]], integral, pixels.shape) == []


def test_all_other21_class_ids_bypass_veto_and_detector_threshold_unchanged():
    pixels = np.zeros((10, 10), dtype=np.uint16)
    integral = build_integrals(pixels)[.985]
    others = [[-.2, .2, .2, .4, .001, class_id]
              for class_id in range(22) if class_id != 10]
    trash = [0., 0., 1., 1., .999, 10]
    snapshots = [value.copy() for value in others]
    result = fuse_detections([*others[:8], trash, *others[8:]], integral,
                             pixels.shape, detector_threshold=.99,
                             minimum_fraction=.99, minimum_pixels=8)
    assert len(result) == 21
    assert all(actual is original for actual, original in zip(result, others))
    assert others == snapshots


def test_detector_confidence_threshold_is_inclusive_and_monotonic():
    pixels = np.full((20, 20), 999, dtype=np.uint16)
    integral = build_integrals(pixels)[.50]
    boxes = quadrant_boxes()
    previous = identities(boxes)
    for threshold, expected_count in ((.05, 4), (.10, 3), (.15, 2), (.20, 2), (.30, 1)):
        kept = fuse_detections(boxes, integral, pixels.shape,
                               detector_threshold=threshold)
        assert len(kept) == expected_count
        assert identities(kept) <= previous
        previous = identities(kept)


def test_semantic_threshold_is_inclusive_and_monotonic():
    pixels = np.zeros((20, 20), dtype=np.uint16)
    for (y, x), value in zip(((0, 0), (0, 10), (10, 0), (10, 10)), (500, 750, 900, 985)):
        pixels[y:y+10, x:x+10] = value
    boxes = quadrant_boxes()
    integrals = build_integrals(pixels)
    previous = identities(boxes)
    for threshold, expected_count in ((.50, 4), (.75, 3), (.90, 2), (.985, 1)):
        kept = fuse_detections(boxes, integrals[threshold], pixels.shape,
                               detector_threshold=.05)
        assert len(kept) == expected_count
        assert identities(kept) <= previous
        previous = identities(kept)


def test_minimum_fraction_and_pixel_count_are_monotonic():
    pixels = quadrant_pixel_map((8, 10, 25, 75))
    integral = build_integrals(pixels)[.985]
    boxes = quadrant_boxes()
    previous = identities(boxes)
    for fraction, expected_count in ((.01, 4), (.05, 4), (.10, 3), (.25, 2), (.75, 1), (.76, 0)):
        kept = fuse_detections(boxes, integral, pixels.shape, minimum_fraction=fraction,
                               minimum_pixels=8)
        assert len(kept) == expected_count
        assert identities(kept) <= previous
        previous = identities(kept)
    previous = identities(boxes)
    for minimum, expected_count in ((1, 4), (8, 4), (9, 3), (11, 2), (26, 1), (76, 0)):
        kept = fuse_detections(boxes, integral, pixels.shape, minimum_fraction=.01,
                               minimum_pixels=minimum)
        assert len(kept) == expected_count
        assert identities(kept) <= previous
        previous = identities(kept)

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.four_class_detector_eval import (
    compare_results, decode_end2end_detections, evaluate_predictions, remap_model_class, validate_rows,
)


def row():
    return {'id': 'human1', 'image': 'not_opened.jpg', 'sha256': 'a' * 64, 'width': 100, 'height': 50,
            'split': 'val', 'source': 'original_human_source', 'source_annotation_sha256': 'b' * 64,
            'annotation_origin': 'public_original_human_bbox', 'exhaustive_classes': [1],
            'boxes': [{'class_id': 1, 'bbox_xyxy': [10, 10, 30, 30]}]}


def test_four_model_ids_remap_to_canonical_classes_and_strict_app_boundary():
    assert [remap_model_class(value) for value in range(4)] == [0, 10, 5, 13]
    raw = np.array([[64, 224, 192, 352, .8, 1], [0, 160, 64, 224, .9, 3],
                    [0, 160, 64, 224, .3, 0], [0, 160, 64, 224, .9, 4]], dtype=np.float32)
    decoded = decode_end2end_detections(raw, (50, 100))
    assert [item['canonical_class_id'] for item in decoded] == [13, 10]
    assert decoded[1]['bbox_xyxy'] == pytest.approx([10, 10, 30, 30])
    assert all(item['canonical_class_id'] != 14 for item in decoded)
    with pytest.raises(ValueError):
        remap_model_class(4)


def test_source22_topk_limit_precedes_four_class_projection():
    raw = np.array([[0, 0, 10, 10, .99, 1], [0, 0, 10, 10, .9, 10]], dtype=np.float32)
    assert decode_end2end_detections(raw, (640, 640), max_detections=1, class_space='canonical22') == []
    assert decode_end2end_detections(raw, (640, 640), max_detections=2, class_space='canonical22')[0]['class_id'] == 1


def test_partial_human_coverage_never_counts_unknown_classes_as_negative():
    truth = row()
    predictions = {'human1': [{'class_id': 1, 'canonical_class_id': 10, 'bbox_xyxy': [10, 10, 30, 30], 'score': .8},
                              {'class_id': 1, 'bbox_xyxy': [10, 10, 30, 30], 'score': .7},
                              {'class_id': 0, 'bbox_xyxy': [0, 0, 10, 10], 'score': .9}]}
    result = evaluate_predictions(predictions, [truth])
    assert result['classes']['trash_can']['tp'] == 1 and result['classes']['trash_can']['fp'] == 1
    assert result['classes']['person']['fp'] == 0
    assert result['classes']['person']['unknown_class_images_excluded'] == 1
    assert result['map50_over_four_classes'] is None
    assert compare_results(result, result)['trash_can']['fp'] == 0
    changed = deepcopy(result)
    changed['paired_validation_signature'] = 'different_photographs'
    with pytest.raises(ValueError, match='identical photographs'):
        compare_results(result, changed)


def test_semantic_components_and_test_rows_are_not_box_truth():
    invalid = row()
    invalid['derived_from_semantic_components'] = True
    with pytest.raises(ValueError, match='Semantic components'):
        validate_rows([invalid])
    invalid = row()
    invalid['split'] = 'test'
    with pytest.raises(ValueError, match='validation'):
        validate_rows([invalid])


def test_ap101_uses_interpolated_recall_levels_and_never_unknown_predictions():
    truth = row()
    truth['boxes'].append({'class_id': 1, 'bbox_xyxy': [50, 10, 70, 30]})
    predictions = {'human1': [{'class_id': 1, 'bbox_xyxy': [10, 10, 30, 30], 'score': .8},
                              {'class_id': 0, 'bbox_xyxy': [0, 0, 10, 10], 'score': .99}]}
    result = evaluate_predictions(predictions, [truth])
    assert result['classes']['trash_can']['recall'] == .5
    assert result['classes']['trash_can']['ap50'] == pytest.approx(51 / 101)
    assert result['classes']['person']['fp'] == 0
    assert result['classes']['person']['ap50'] is None


def test_known_negative_fp_and_confidence_order_ap_are_explicit():
    truth = row()
    predictions = {'human1': [{'class_id': 1, 'bbox_xyxy': [50, 10, 70, 30], 'score': .9},
                              {'class_id': 1, 'bbox_xyxy': [10, 10, 30, 30], 'score': .8}]}
    result = evaluate_predictions(predictions, [truth])
    assert result['classes']['trash_can']['ap50'] == pytest.approx(.5)
    truth['boxes'] = []
    result = evaluate_predictions(predictions, [truth])
    assert result['classes']['trash_can']['verified_negative_images_with_fp'] == 1
    assert result['classes']['trash_can']['fp'] == 2
    assert result['classes']['trash_can']['ap50'] is None

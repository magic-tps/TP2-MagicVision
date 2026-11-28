from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.four_class_eval import CLASS_NAMES, confusion_metrics
from scripts.four_class_finalize import compare_to_source, select_threshold_policy


def candidate(score, threshold):
    return {'priority4_miou': score, 'thresholds': dict.fromkeys(CLASS_NAMES, threshold)}


def test_policy_selection_uses_only_internal_candidates_and_keeps_raw_on_ties():
    calibration = {'images': 577, 'raw_0_5': candidate(.6, .5), 'best_uniform': candidate(.7, .3),
                   'per_class_proposal': {'metrics': candidate(.8, .2)},
                   'precision_0_90_proposal': {'metrics': candidate(.99, .99)}}
    frozen = select_threshold_policy(calibration)
    assert frozen['selected_kind'] == 'per_class_proposal'
    assert frozen['thresholds'] == dict.fromkeys(CLASS_NAMES, .2)
    assert not frozen['benchmark580_used_to_select_thresholds']
    assert not frozen['test_used_to_select_thresholds'] and not frozen['independent_evaluation']
    calibration['raw_0_5']['priority4_miou'] = .8
    assert select_threshold_policy(calibration)['selected_kind'] == 'raw_0_5'


def test_fair_source_comparison_requires_identical_truth_support():
    source_matrix = np.eye(5, dtype=np.int64) * 10
    source_metrics = confusion_metrics(source_matrix)
    source = {'priority4': source_metrics, 'matrix_predicted_rows_true_columns_priority': source_matrix.tolist()}
    matrix = source_matrix.copy()
    matrix[1, 1], matrix[0, 1] = 8, 2
    candidate_metrics = confusion_metrics(matrix)
    comparison = compare_to_source(candidate_metrics, source)
    assert comparison['same_original_gt_pixel_support']
    assert comparison['classes']['person']['fn_pixels']['change'] == 2
    assert comparison['priority4_miou_change'] < 0
    invalid = deepcopy(candidate_metrics)
    invalid['matrix_predicted_rows_true_columns'][0][0] += 1
    with pytest.raises(ValueError, match='identical GT support'):
        compare_to_source(invalid, source)

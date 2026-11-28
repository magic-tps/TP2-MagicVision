from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.four_class_bootstrap import paired_bootstrap_miou, verify_source_per_image
from evaluation.four_class_eval import confusion_metrics


def record(identity, matrix):
    return {'id': identity, 'image_sha256': hashlib.sha256(identity.encode()).hexdigest(),
            'mask_sha256': hashlib.sha256((identity + '_mask').encode()).hexdigest(),
            'priority_classes': confusion_metrics(matrix)['classes']}


def matched_records():
    perfect = np.eye(5, dtype=np.int64) * 10
    source1 = perfect.copy()
    source1[1, 1], source1[0, 1] = 8, 2
    candidate2 = perfect.copy()
    candidate2[2, 2], candidate2[0, 2] = 9, 1
    return ([record('a', perfect), record('b', candidate2)],
            [record('a', source1), record('b', perfect)], source1 + perfect)


def test_paired_bootstrap_uses_aggregated_counts_and_shared_photographs():
    candidate, source, _ = matched_records()
    result = paired_bootstrap_miou(candidate, source, expected_images=2)
    assert result['resamples'] == 1000 and result['seed'] == 20261119
    assert result['delta_priority4_miou'] == pytest.approx(.0125)
    assert result['delta_priority4_miou_percentile95'] == pytest.approx([-.025, .05])
    assert result == paired_bootstrap_miou(candidate[::-1], source[::-1], expected_images=2)
    assert result['validation_only'] and not result['selection_bias_adjusted']
    assert not result['independent_evaluation'] and not result['statistical_promotion_used']


def test_paired_bootstrap_rejects_id_hash_and_gt_support_mismatches():
    candidate, source, _ = matched_records()
    with pytest.raises(ValueError, match='Expected 580'):
        paired_bootstrap_miou(candidate, source)
    invalid = deepcopy(candidate)
    invalid[0]['id'] = 'c'
    with pytest.raises(ValueError, match='same nonempty photograph IDs'):
        paired_bootstrap_miou(invalid, source, expected_images=2)
    invalid = deepcopy(candidate)
    invalid[0]['mask_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='matching photograph and GT-mask hashes'):
        paired_bootstrap_miou(invalid, source, expected_images=2)
    invalid = deepcopy(candidate)
    invalid[0]['priority_classes']['person']['fn_pixels'] += 1
    with pytest.raises(ValueError, match='identical per-image foreground GT support'):
        paired_bootstrap_miou(invalid, source, expected_images=2)


def test_source_per_image_is_bound_to_manifest_and_global_metrics():
    _, source, aggregate = matched_records()
    benchmark = [{'id': row['id'], 'sha256': row['image_sha256'], 'mask_sha256': row['mask_sha256']} for row in source]
    summary = {'priority4': confusion_metrics(aggregate)}
    assert verify_source_per_image(source, benchmark, summary) == 2
    broken = deepcopy(summary)
    broken['priority4']['classes']['person']['tp_pixels'] += 1
    with pytest.raises(ValueError, match='do not sum'):
        verify_source_per_image(source, benchmark, broken)

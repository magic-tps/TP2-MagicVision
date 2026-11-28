from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.four_class_calibration import (
    DEFAULT_UNIFORM_THRESHOLDS, calibrate_model, calibrate_probability_maps, decode_probability_scores,
    propose_precision_thresholds,
)
from evaluation.four_class_eval import evaluate_model


def test_grid_reference_per_class_proposal_joint_competition_and_ignore(tmp_path):
    probabilities = np.array([[[.99, .9, .9, .99]], [[.1, .8, .1, .99]],
                              [[.01, .01, .01, .99]], [[.01, .01, .01, .99]]], dtype=np.float32)
    truth = np.array([[1, 2, 0, 255]], dtype=np.uint8)
    consumed = []
    def samples():
        consumed.append(1)
        yield probabilities, truth
    report = calibrate_probability_maps(samples(), cache_dir=tmp_path)
    assert consumed == [1]
    assert report['uniform_threshold_grid'] == list(DEFAULT_UNIFORM_THRESHOLDS)
    assert report['raw_0_5']['classes']['person']['iou'] == 1 / 3
    assert report['raw_0_5']['valid_pixels'] == 3 and report['ignored_pixels'] == 1
    proposal = report['per_class_proposal']
    assert proposal['thresholds'] == {'person': .95, 'trash_can': .5, 'stairs': .5, 'door': .5}
    assert proposal['metrics']['classes']['person']['iou'] == 1
    assert proposal['metrics']['classes']['trash_can']['iou'] == 1
    assert proposal['metrics']['priority4_miou'] == .5
    assert not list(tmp_path.iterdir()) and report['probability_cache']['removed']
    assert report['calibration_used_for_fit'] and not report['independent_evaluation']
    assert not report['automatic_promotion'] and not report['test_used_for_selection']


def test_vector_accepts_lower_score_when_global_winner_rejected():
    scores = np.array([[.9, .5, .1], [.8, .5, .1], [.1, .1, .1], [.1, .1, .1]], dtype=np.float32)
    assert decode_probability_scores(scores, [.95, .5, .5, .5]).tolist() == [2, 2, 0]
    assert decode_probability_scores(scores, .5).tolist() == [1, 1, 0]


class CountingNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
    def forward(self, images):
        self.calls += 1
        output = torch.full((len(images), 4, images.shape[2] // 8, images.shape[3] // 8), -4.)
        output[:, 0] = 1.25
        return output


def test_single_cpu_network_pass_raw_baseline_parity_and_mode_restore(tmp_path):
    rows = []
    for index, shape in enumerate([(13, 23), (23, 13), (16, 16)]):
        image, mask = tmp_path / f'{index}.jpg', tmp_path / f'{index}.png'
        Image.fromarray(np.zeros((*shape, 3), dtype=np.uint8)).save(image)
        truth = np.ones(shape, dtype=np.uint8)
        truth[0, 0] = 255
        Image.fromarray(truth).save(mask)
        rows.append({'image': str(image), 'mask': str(mask), 'split': 'val',
                     'source': 'ADE20K_original', 'annotation_origin': 'public_original_human_mask'})
    network = CountingNetwork().train()
    progress = []
    report = calibrate_model(network, rows, 'cpu', 128, batch=2,
                             progress=lambda done, total: progress.append((done, total)),
                             include_precision_profile=True)
    assert network.calls == 2 and network.training
    assert report['network_batches'] == 2 and report['network_passes_per_image'] == 1
    assert report['images'] == 3 and report['ignored_pixels'] == 3
    assert progress == [(2, 3), (3, 3)]
    assert 'precision_0_90_proposal' in report
    expected = evaluate_model(network, rows, 'cpu', 128, batch=2)
    assert report['raw_0_5']['matrix_predicted_rows_true_columns'] == expected['matrix_predicted_rows_true_columns']
    rows[0]['split'] = 'test'
    before = network.calls
    with pytest.raises(ValueError, match='held out'):
        calibrate_model(network, rows, 'cpu', 128)
    assert network.calls == before


def test_invalid_input_restores_training_mode_and_cleans_temporary_cache(tmp_path):
    invalid = np.full((4, 1, 1), 1.1, dtype=np.float32)
    with pytest.raises(ValueError, match='in \\[0,1\\]'):
        calibrate_probability_maps([(invalid, np.zeros((1, 1), dtype=np.uint8))], cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_precision_profile_maximizes_recall_and_marks_impossible_fallback():
    uniform = []
    for threshold, precision, recall, tp in [(.3, .89, 1., 10), (.5, .91, .9, 9), (.9, .98, .5, 5)]:
        classes = {name: {'precision': .95, 'recall': .4, 'tp_pixels': 4} for name in ('person', 'trash_can', 'stairs', 'door')}
        classes['person'] = {'precision': precision, 'recall': recall, 'tp_pixels': tp}
        classes['door'] = {'precision': 1., 'recall': 0., 'tp_pixels': 0}
        uniform.append({'uniform_threshold': threshold, 'classes': classes})
    thresholds, evidence = propose_precision_thresholds(uniform)
    assert thresholds['person'] == .5
    assert evidence['person']['recall_at_selected_uniform_threshold'] == .9
    assert thresholds['door'] == .99
    assert evidence['door']['fallback_used'] and evidence['door']['unmet_in_uniform_grid']
    assert evidence['door']['precision_at_selected_uniform_threshold'] is None


def test_precision_profile_reevaluates_joint_competition_and_does_not_change_miou(tmp_path):
    # Uniform0.95 gives person precision1; uniform0.5 gives trash precision1.
    # Combining those thresholds exposes rejected person pixels to trash.
    scores = np.array([[[.99, .9, .9, .1]], [[.1, .8, .8, .8]],
                       [[.01, .01, .01, .01]], [[.01, .01, .01, .01]]], dtype=np.float32)
    truth = np.array([[1, 0, 0, 2]], dtype=np.uint8)
    base = calibrate_probability_maps([(scores, truth)], cache_dir=tmp_path)
    report = calibrate_probability_maps([(scores, truth)], cache_dir=tmp_path, include_precision_profile=True)
    profile = report['precision_0_90_proposal']
    assert profile['thresholds'] == {'person': .95, 'trash_can': .5, 'stairs': .99, 'door': .99}
    assert profile['selection_evidence']['trash_can']['precision_at_selected_uniform_threshold'] == 1
    assert profile['joint_precision_checks']['trash_can']['precision'] == 1 / 3
    assert not profile['joint_precision_checks']['trash_can']['passed']
    assert 'trash_can' in profile['joint_unmet_classes']
    assert profile['uniform_unmet_classes'] == ['stairs', 'door']
    assert not profile['joint_all_classes_passed'] and not profile['automatic_promotion']
    assert not profile['used_for_miou_selection']
    assert report['raw_0_5'] == base['raw_0_5']
    assert report['best_uniform'] == base['best_uniform']
    assert report['per_class_proposal'] == base['per_class_proposal']
    assert not list(tmp_path.iterdir())

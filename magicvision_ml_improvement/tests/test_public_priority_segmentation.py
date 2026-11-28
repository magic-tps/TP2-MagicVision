import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'training'))
from public_priority_segmentation import remap_ade, remap_glass, NAMES, prepare, sha
from priority_semantic import confusion_metrics
sys.path.insert(0, str(ROOT / 'tools/semantic_preparation'))
import priority_auto
from priority_auto import choose_thresholds, threshold_mask
from priority_inference import model_sha
from prepare_hierarchical_priority import remap as remap_hierarchical


def test_ade_uses_one_based_ids_and_keeps_unlabelled_pixels_ignored():
    source = np.array([[0, 1, 13, 139, 54, 60, 15, 59]], dtype=np.uint8)
    assert remap_ade(source).tolist() == [[255, 0, 1, 2, 3, 3, 4, 4]]
    with pytest.raises(ValueError):
        remap_ade(np.array([[151]], dtype=np.uint8))


def test_transparent_door_does_not_turn_unannotated_people_or_background_into_negatives():
    rgb = np.array([[[120, 120, 120], [0, 0, 0], [224, 5, 255], [140, 140, 140]]], dtype=np.uint8)
    assert remap_glass(rgb).tolist() == [[4, 255, 255, 255]]


def test_pixel_metrics_count_false_predictions_and_missing_classes():
    matrix = np.zeros((5, 5), dtype=np.int64)
    matrix[1, 1] = 8
    matrix[1, 0] = 2
    matrix[0, 1] = 4
    result = confusion_metrics(matrix)
    assert result['classes']['person']['precision'] == pytest.approx(.8)
    assert result['classes']['person']['recall'] == pytest.approx(8 / 12)
    assert result['classes']['person']['iou'] == pytest.approx(8 / 14)
    assert result['classes']['trash_can']['iou'] is None


def test_public_source_target_mapping_is_complete_and_has_one_background():
    assert NAMES == ['background', 'person', 'trash_can', 'stairs', 'door']


def test_hierarchy_preserves_both_stair_subtypes_and_unknown_glass_pixels():
    source = np.array([[0, 13, 139, 54, 60, 15, 59]], dtype=np.uint8)
    assert remap_hierarchical(source, 'ADE20K').tolist() == [[255, 1, 2, 3, 4, 5, 5]]
    glass = np.array([[[120, 120, 120, 255], [0, 0, 0, 255]]], dtype=np.uint8)
    assert remap_hierarchical(glass, 'Trans10K-v2').tolist() == [[5, 255]]


def test_pixel_calibration_requires_precision_support_and_recall():
    histograms = np.zeros((5, 2, 1000), dtype=np.int64)
    histograms[1, 0, 800] = 2000
    histograms[1, 1, 800] = 1000
    histograms[1, 0, 950] = 4000
    histograms[1, 1, 950] = 3900
    selected = choose_thresholds(histograms, np.array([0, 5000, 0, 0, 0]))
    assert selected['person']['target_precision_met']
    assert selected['person']['threshold'] > .8
    assert selected['person']['recall_on_public_validation'] == pytest.approx(.78)
    assert not selected['trash_can']['target_precision_met']
    policy = {'classes': {n: {'threshold': .9} for n in NAMES}}
    labels = np.array([[0, 1, 2, 3, 4]], dtype=np.uint8)
    assert threshold_mask(labels, np.array([[.95, .5, .94, .89, .99]]), policy).tolist() == [[0, 255, 2, 255, 4]]


def test_transformer_fingerprint_includes_preprocessing(tmp_path):
    for name in ('config.json', 'preprocessor_config.json', 'pytorch_model.bin'):
        (tmp_path / name).write_bytes(b'first')
    before = model_sha(tmp_path)
    (tmp_path / 'preprocessor_config.json').write_bytes(b'changed')
    assert model_sha(tmp_path) != before


def test_automatic_generation_keeps_manual_edits_and_resumes_without_reinferring(tmp_path, monkeypatch):
    image = tmp_path / 'image.png'
    Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8)).save(image)
    digest = sha(image)
    manual = tmp_path / 'datasets/magicvision_segmentation_full_v1/annotations/reviewed' / (digest + '.json')
    manual.parent.mkdir(parents=True)
    manual.write_text('{"state":"manual_draft"}')
    original_manual = manual.read_bytes()
    weights = tmp_path / 'model.pt'
    weights.write_bytes(b'fake unit fixture')
    implementation = tmp_path / 'training/priority_inference.py'
    implementation.parent.mkdir()
    implementation.write_text('# fixture')
    manifest = tmp_path / 'source.jsonl'
    manifest.write_text(json.dumps({'id': 'fixture', 'image': str(image), 'sha256': digest,
                                   'source': 'fixture', 'split': 'test'}) + '\n')
    policy = tmp_path / 'policy.json'
    policy.write_text(json.dumps({'names': NAMES, 'checkpoint_sha256': sha(weights),
                                  'classes': {n: {'threshold': .9} for n in NAMES}}))
    calls = []
    class Predictor:
        def __init__(self, *args, **kwargs):
            pass
        def predict(self, rgb):
            calls.append(True)
            return np.ones(rgb.shape[:2], dtype=np.uint8), np.full(rgb.shape[:2], .95), 1.0
        def predict_many(self, images):
            return [self.predict(rgb) for rgb in images]
    monkeypatch.setattr(priority_auto, 'ROOT', tmp_path)
    monkeypatch.setattr(priority_auto, 'PriorityPredictor', Predictor)
    output = tmp_path / 'proposals'
    first = priority_auto.generate(weights, policy, output, manifest)
    second = priority_auto.generate(weights, policy, output, manifest)
    assert first['status'] == second['status'] == 'completed'
    assert len(calls) == 1
    record = json.loads((output / 'manifest.jsonl').read_text())
    assert record['split'] == 'test' and record['human_approved'] is False
    assert record['prior_reviewed_mask_metadata'] == str(manual)
    assert manual.read_bytes() == original_manual


@pytest.mark.parametrize('nc', [5, 6, 150])
@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize('all_ignored', [False, True])
def test_parallel_semantic_loss_matches_reference_values_and_gradients(weighted, all_ignored, nc):
    import torch
    from types import SimpleNamespace
    from ultralytics.utils.loss import SemanticSegmentationLoss
    from priority_loss import PrioritySemanticLoss
    model = torch.nn.Module()
    model.register_parameter('anchor', torch.nn.Parameter(torch.zeros(1)))
    model.model = [SimpleNamespace(nc=nc)]
    model.args = SimpleNamespace(data='priority4')
    if weighted:
        model.class_weights = torch.linspace(.27, 1.54, nc)
    torch.manual_seed(42)
    source = torch.randn(2, nc, 8, 8, requires_grad=True)
    actual = source.detach().clone().requires_grad_()
    target = torch.randint(0, nc, (2, 32, 32))
    target[:, :3] = 255
    if all_ignored:
        target.fill_(255)
    expected_loss, _ = SemanticSegmentationLoss(model)(source, {'semantic_mask': target})
    actual_loss, _ = PrioritySemanticLoss(model)(actual, {'semantic_mask': target})
    expected_loss.backward()
    actual_loss.backward()
    assert torch.allclose(expected_loss, actual_loss, atol=1e-6, rtol=1e-6)
    assert torch.allclose(source.grad, actual.grad, atol=1e-6, rtol=1e-6)

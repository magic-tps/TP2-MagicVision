"""CPU orchestration: source22, untrained-init4 and fitted4 stay distinct."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import four_class_detector_finalize as finalizer
from training.four_class_detector_model import DEFAULT_PRETRAINED, NAMES, build_detector


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class ToyDetector(nn.Module):
    def __init__(self, role):
        super().__init__()
        self.role, self.calls = role, 0

    def forward(self, images):
        self.calls += 1
        result = torch.zeros(len(images), 300, 6, device=images.device)
        if self.role == 'source22':
            # App globalTop100 is consumed by other source classes before
            # projection; deleting those classes can change coverage by itself.
            result[:, :100] = torch.tensor([400, 400, 500, 500, .99, 1], device=images.device)
            for position, category in enumerate((0, 10, 5, 13), 100):
                result[:, position] = torch.tensor([100, 100, 300, 300, .8, category], device=images.device)
        else:
            for category in range(4):
                result[:, category] = torch.tensor([100, 100, 300, 300, .9, category], device=images.device)
                if self.role == 'trained4':
                    result[:, category + 4] = torch.tensor([400, 400, 500, 500, .6, category], device=images.device)
        return result


@pytest.fixture
def toy_run(tmp_path, monkeypatch):
    source, weights = tmp_path / 'original22.pt', tmp_path / 'run/fit/weights/best.pt'
    source.write_bytes(b'synthetic original22 identity')
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'synthetic trained4 identity')
    source_sha = finalizer.sha256(source)
    monkeypatch.setattr(finalizer, 'SOURCE_SHA256', source_sha)
    root = tmp_path / 'dataset'
    root.mkdir()
    rows = []
    for index in range(4):
        image = tmp_path / f'human{index}.png'
        Image.fromarray(np.full((64, 64, 3), index * 30, dtype=np.uint8)).save(image)
        rows.append({'id': str(index), 'image': str(image), 'sha256': finalizer.sha256(image),
                     'width': 64, 'height': 64, 'split': 'val', 'source': 'synthetic_original_human_fixture',
                     'source_annotation_sha256': str(index) * 64, 'annotation_origin': 'public_original_human_bbox',
                     'exhaustive_classes': [index], 'boxes': [{'class_id': index, 'bbox_xyxy': [10, 10, 30, 30]}]})
    (root / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    prep = {'manifest_sha256': finalizer.sha256(root / 'manifest.jsonl'), 'object_classes': list(NAMES)}
    write(root / 'preparation.json', prep)
    data = root / 'dataset.yaml'
    data.write_text('nc: 4\n', encoding='utf-8')
    write(tmp_path / 'run/result.json', {'state': 'completed', 'epochs_completed': 12,
        'best_checkpoint_sha256': finalizer.sha256(weights), 'class_names': list(NAMES), 'class_count': 4,
        'source_sha256': source_sha, 'data_manifest_sha256': prep['manifest_sha256']})
    # Non-val records cannot accidentally be sent to a predictor or opened.
    all_rows = rows + [{'split': 'train', 'image': 'never_open_train.jpg'}, {'split': 'test', 'image': 'never_open_test.jpg'}]
    monkeypatch.setattr(finalizer, 'verify_data', lambda _: (root, all_rows, prep))
    models = {role: ToyDetector(role) for role in ('source22', 'init4', 'trained4')}
    monkeypatch.setattr(finalizer, 'load_models', lambda _weights, _source: models)
    return {'weights': weights, 'data': data, 'output': tmp_path / 'evaluation', 'source': source,
            'device': 'cpu', 'batch': 2}, models, rows


def test_complete_cpu_finalizer_isolates_class_removal_and_finetuning(toy_run):
    options, models, _rows = toy_run
    summary = finalizer.finalize(**options)
    assert summary['state'] == 'completed' and summary['validation_images'] == 4
    assert not summary['init4_trained'] and not summary['baseline_predictions_used_for_threshold_selection']
    assert summary['raw']['source22']['map50_over_four_classes'] == 0
    assert summary['raw']['init4']['map50_over_four_classes'] == 1
    assert summary['raw_comparisons']['init4_vs_source22']['map50_change'] == 1
    assert summary['raw_comparisons']['trained4_vs_init4']['map50_change'] == 0
    for name in NAMES:
        assert summary['raw']['trained4']['classes'][name]['precision'] == .5
        assert summary['raw']['trained4']['classes'][name]['unknown_class_images_excluded'] == 3
        assert summary['frozen_thresholds']['thresholds'][name] == pytest.approx(.6)
        assert summary['calibrated']['trained4']['classes'][name]['precision'] == 1
        assert summary['frozen_thresholds']['class_target_met'][name]
    assert all(model.calls == 2 for model in models.values())  # Exactly three inference passes, calibration reuses caches.
    output = options['output']
    signatures = set()
    for role in models:
        path = output / f'predictions_{role}_val.json'
        cache = finalizer.read_json(path)
        assert finalizer.sha256(path) == summary['prediction_cache_sha256'][role]
        assert cache['training_applied'] == (role == 'trained4')
        assert cache['max_detections'] == 100 and cache['images'] == 4
        signatures.add(cache['paired_validation_signature'])
    assert len(signatures) == 1
    assert not summary['test_used'] and not summary['audit_opened'] and not summary['independent_evaluation']
    inventory = finalizer.read_json(output / 'artifact_checksums.json')
    for path, expected in {**inventory['inputs_sha256'], **inventory['artifacts_sha256']}.items():
        assert finalizer.sha256(path) == expected
    with pytest.raises(FileExistsError):
        finalizer.finalize(**options)


def test_precision_target_unmet_retains_explicit_fixed_point(toy_run):
    _options, _models, rows = toy_run
    predictions = {row['id']: [{'class_id': row['exhaustive_classes'][0],
                              'bbox_xyxy': [40, 40, 50, 50], 'score': .99}] for row in rows}
    calibration = finalizer.calibrate_thresholds(predictions, rows, policy='precision90')
    for name in NAMES:
        point = calibration['classes'][name]
        assert point['threshold'] == .3 and point['fallback_used']
        assert not point['target_met'] and point['selected_validation_point']['tp'] == 0
        assert point['unmet_reason']
    assert finalizer.THRESHOLD_GRID[0] == .3 and finalizer.THRESHOLD_GRID[-1] == .95
    assert len(finalizer.THRESHOLD_GRID) == 27


def test_f1_policy_is_available_without_claiming_precision90(toy_run):
    _options, _models, rows = toy_run
    predictions = {row['id']: [{'class_id': row['exhaustive_classes'][0],
                              'bbox_xyxy': [10, 10, 30, 30], 'score': .8}] for row in rows}
    calibration = finalizer.calibrate_thresholds(predictions, rows, policy='f1')
    assert calibration['precision_target'] is None
    assert all(value == .3 for value in calibration['thresholds'].values())
    assert all(value['target_met'] for value in calibration['classes'].values())


def test_incomplete_training_or_wrong_manifest_never_predicts(toy_run):
    options, models, _rows = toy_run
    result_path = options['weights'].parents[2] / 'result.json'
    result = finalizer.read_json(result_path)
    result['state'] = 'training'
    write(result_path, result)
    with pytest.raises(ValueError, match='completed'):
        finalizer.finalize(**options)
    assert not options['output'].exists()
    result['state'] = 'completed'
    result['data_manifest_sha256'] = 'wrong'
    write(result_path, result)
    with pytest.raises(ValueError, match='dataset differ'):
        finalizer.finalize(**options)
    assert not any(model.calls for model in models.values())


def test_bad_calibration_arguments_fail_before_inference(toy_run):
    options, models, _rows = toy_run
    with pytest.raises(ValueError, match='precision target'):
        finalizer.finalize(**options, precision_target=0.)
    assert not any(model.calls for model in models.values())


def test_real_cpu_loader_preserves_native_four_head_and_forces_original_compatibility(tmp_path):
    torch.set_num_threads(2)
    network = build_detector()
    path = tmp_path / 'untrained_four_class_format_fixture.pt'
    torch.save({'model': network, 'train_args': {'task': 'detect', 'end2end': True}}, path)
    models = finalizer.load_models(path, DEFAULT_PRETRAINED)
    assert set(models) == {'source22', 'init4', 'trained4'}
    assert models['source22'].model[-1].nc == 22
    assert models['init4'].model[-1].nc == models['trained4'].model[-1].nc == 4
    assert all(model.model[-1].end2end for model in models.values())

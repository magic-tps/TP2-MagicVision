"""CPU checks for batch coverage and covered-class detection validation."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from ultralytics.models.yolo.detect import DetectionValidator

from training.four_class_detector_train import CoverageValidator, FourClassDetectorTrainer, add_coverage
from training.four_class_detector_model import DEFAULT_PRETRAINED, NAMES, classifier_layers


def test_clean_cli_help_does_not_require_prepared_dataset_or_cuda():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / 'training/four_class_detector_train.py'), '--help'],
                            cwd=root, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'model-check' in result.stdout


def test_batch_coverage_requires_verified_image_identity(tmp_path):
    path = str((tmp_path / 'human.jpg').resolve())
    batch = {'im_file': [path], 'img': torch.zeros(1, 3, 32, 32)}
    result = add_coverage(batch, {path: (True, False, False, True)})
    assert result['class_coverage'].dtype == torch.bool
    assert result['class_coverage'].tolist() == [[True, False, False, True]]
    with pytest.raises(ValueError, match='absent'):
        add_coverage(batch, {})


def test_trainer_get_model_bypasses_fresh_twenty_two_class_reconstruction():
    trainer = FourClassDetectorTrainer.__new__(FourClassDetectorTrainer)
    trainer.args = SimpleNamespace(model=str(DEFAULT_PRETRAINED))
    network = trainer.get_model(cfg={'nc': 22}, weights=None, verbose=False)
    assert network.nc == network.model[-1].nc == 4
    assert network.model[-1].end2end
    assert list(network.names.values()) == list(NAMES)
    assert len(classifier_layers(network)) == 6
    assert all(layer.out_channels == 4 for layer in classifier_layers(network).values())


def test_validation_excludes_unknown_classes_from_predictions_and_gt(monkeypatch):
    captured = {}

    def native_update(_self, predictions, batch):
        captured.update(predictions=predictions, batch=batch)

    monkeypatch.setattr(DetectionValidator, 'update_metrics', native_update)
    validator = CoverageValidator.__new__(CoverageValidator)
    predictions = [{'cls': torch.arange(4).float(), 'conf': torch.ones(4), 'bboxes': torch.zeros(4, 4)} for _ in range(2)]
    batch = {'class_coverage': torch.tensor([[True, False, False, False], [False, False, True, False]]),
             'cls': torch.tensor([[0.], [1.], [2.], [3.]]), 'batch_idx': torch.tensor([0., 0., 1., 1.]),
             'bboxes': torch.zeros(4, 4), 'im_file': ['one.jpg', 'two.jpg']}
    validator.update_metrics(predictions, batch)
    assert [value['cls'].tolist() for value in captured['predictions']] == [[0.], [2.]]
    assert captured['batch']['cls'].flatten().tolist() == [0., 2.]
    assert captured['batch']['batch_idx'].tolist() == [0., 1.]
    assert batch['cls'].shape == (4, 1)  # The original loss batch retains every provided positive.

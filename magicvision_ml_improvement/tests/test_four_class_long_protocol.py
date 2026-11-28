"""Finalization accepts completed long runs only with their unchanged protocol."""
import pytest

from scripts import four_class_detector_finalize as finalizer
from training.four_class_detector_train import save_json


def completed_result(epochs):
    return {'state': 'completed', 'epochs_completed': epochs, 'best_checkpoint_sha256': 'selected-checkpoint',
            'class_names': list(finalizer.NAMES), 'class_count': 4, 'source_sha256': finalizer.SOURCE_SHA256,
            'data_manifest_sha256': 'human-manifest'}


def long_run(tmp_path, completed):
    protocol = {'profile': 'priority4_long100_v1', 'max_epochs': 100, 'patience': 20,
                'class_names': list(finalizer.NAMES), 'source22_sha256': finalizer.SOURCE_SHA256,
                'data_manifest_sha256': 'human-manifest', 'initial_checkpoint_sha256': 'verified-four-class'}
    save_json(tmp_path / 'protocol.json', protocol)
    result = completed_result(completed)
    result.update(profile=protocol['profile'], requested_epochs=100,
                  protocol_sha256=finalizer.sha256(tmp_path / 'protocol.json'),
                  initial_checkpoint_sha256='verified-four-class',
                  stop_reason='maximum_epochs' if completed == 100 else 'early_stopping')
    return result


@pytest.mark.parametrize('epochs', [100, 23])
def test_completed_horizon_or_early_stopped_long_run_is_accepted(tmp_path, epochs):
    result = long_run(tmp_path, epochs)
    finalizer.validate_completed_training(result, tmp_path / 'result.json', 'selected-checkpoint')


def test_long_run_with_incomplete_state_is_rejected(tmp_path):
    result = long_run(tmp_path, 100)
    result['state'] = 'training'
    with pytest.raises(ValueError, match='completed'):
        finalizer.validate_completed_training(result, tmp_path / 'result.json', 'selected-checkpoint')


def test_modified_long_protocol_is_rejected(tmp_path):
    result = long_run(tmp_path, 100)
    (tmp_path / 'protocol.json').write_text('{"profile":"changed"}', encoding='utf-8')
    with pytest.raises(ValueError, match='unchanged protocol'):
        finalizer.validate_completed_training(result, tmp_path / 'result.json', 'selected-checkpoint')


def test_fourteen_epochs_without_long_protocol_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='verified long-run protocol'):
        finalizer.validate_completed_training(completed_result(14), tmp_path / 'result.json', 'selected-checkpoint')


def test_legacy_twelve_epoch_run_still_finalizes(tmp_path):
    finalizer.validate_completed_training(completed_result(12), tmp_path / 'result.json', 'selected-checkpoint')

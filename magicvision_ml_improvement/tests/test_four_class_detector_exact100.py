"""CPU checks for the complete 100-epoch detector plan, without fitting a model."""
from pathlib import Path

import pytest
from ultralytics.cfg import get_cfg
from ultralytics.utils.torch_utils import EarlyStopping

from training import four_class_detector_train100 as long


@pytest.mark.parametrize('fitness', [lambda epoch: .25, lambda epoch: .5 / epoch, lambda epoch: 0.])
def test_default_native_plan_runs_all_100_epochs_when_validation_does_not_improve(tmp_path, fitness):
    options = long.parser().parse_args(['train'])
    long.validate_options(options)
    arguments = long.make_arguments(options, tmp_path / 'run', options.weights)
    native = get_cfg(overrides=arguments)
    assert (options.epochs, options.patience) == (100, 0)
    assert (native.epochs, native.patience) == (100, 0)
    stopper = EarlyStopping(patience=native.patience)
    completed, early_stops = [], []
    # Match the native trainer's finite epoch horizon and one-based stopper input.
    for epoch in range(native.epochs):
        completed.append(epoch + 1)
        early_stops.append(stopper(epoch + 1, fitness(epoch + 1)))
        if early_stops[-1]:
            break
    assert completed == list(range(1, 101))
    assert not any(early_stops)
    assert not stopper.possible_stop


def test_default_run_persists_the_same_complete_plan_it_passes_to_native_training(tmp_path, monkeypatch):
    """Stop at the training boundary after the real protocol has been saved."""
    data_root = tmp_path / 'dataset'
    data_root.mkdir()
    (data_root / 'manifest.jsonl').write_text('verified human annotations\n', encoding='utf-8')
    initial = tmp_path / 'initial.pt'
    initial.write_bytes(b'verified initial checkpoint facade')
    output = tmp_path / 'run'
    options = long.parser().parse_args(['train', '--weights', str(initial), '--output', str(output)])
    monkeypatch.setattr(long, 'check_runtime', lambda: None)
    monkeypatch.setattr(long, 'load_initial_model', lambda path: object())
    monkeypatch.setattr(long.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(long.torch.cuda, '_lazy_init', lambda: pytest.fail('GPU initialization is forbidden'))
    monkeypatch.setattr(long, 'verify_detection_data', lambda path: (
        data_root, [], {'manifest_sha256': long.sha256(data_root / 'manifest.jsonl')}, {}))
    observed = {}

    class PlanCaptured(Exception):
        pass

    class PlanningOnlyYOLO:
        def __init__(self, path, task):
            assert Path(path) == initial and task == 'detect'

        def add_callback(self, name, callback):
            pass

        def train(self, trainer, **arguments):
            observed.update(arguments)
            raise PlanCaptured('training boundary reached; no epochs executed')

    monkeypatch.setattr(long, 'YOLO', PlanningOnlyYOLO)
    with pytest.raises(PlanCaptured):
        long.run_training(options)
    protocol = long.read_json(output / 'protocol.json')
    assert (protocol['max_epochs'], protocol['patience']) == (100, 0)
    assert protocol['tuning_revision'] == 'complete100_conservative_v2'
    assert protocol['completion_policy'] == 'full_horizon'
    assert (protocol['options']['epochs'], protocol['options']['patience']) == (100, 0)
    assert (observed['epochs'], observed['patience']) == (100, 0)
    assert protocol['initial_checkpoint_previous_epochs'] == 12
    assert 'new AdamW' in protocol['optimizer_start']
    assert protocol['classifier_lr'] == observed['lr0'] == 5e-5
    assert protocol['neck_box_lr'] == 5e-6
    assert observed['warmup_epochs'] == 2.
    assert observed['lrf'] == .05
    assert observed['hsv_s'] == observed['hsv_v'] == .2
    assert observed['weight_decay'] == 1e-4
    assert not (output / 'history.json').exists()


def test_complete_100_epoch_result_selects_the_best_epoch_and_preserves_the_last(tmp_path):
    weights = tmp_path / 'fit/weights'
    weights.mkdir(parents=True)
    best, last = weights / 'best.pt', weights / 'last.pt'
    best.write_bytes(b'best validation checkpoint from epoch 7')
    last.write_bytes(b'last training checkpoint from epoch 100')
    protocol = {'max_epochs': 100, 'patience': 0, 'data_manifest_sha256': 'verified-manifest'}
    long.save_json(tmp_path / 'protocol.json', protocol)
    history = [{'epoch': epoch, 'fitness': .9 if epoch == 7 else .2} for epoch in range(1, 101)]
    result = long._write_training_result(tmp_path, protocol, history)
    assert result['epochs_completed'] == result['requested_epochs'] == 100
    assert result['patience'] == 0 and result['stop_reason'] == 'maximum_epochs'
    assert result['best_epoch'] == 7
    assert result['best_checkpoint'] == str(best)
    assert result['last_checkpoint'] == str(last)
    assert result['best_checkpoint_sha256'] != result['last_checkpoint_sha256']


def test_full_horizon_plan_cannot_be_marked_complete_after_99_epochs(tmp_path):
    protocol = {'max_epochs': 100, 'patience': 0, 'completion_policy': 'full_horizon',
                'data_manifest_sha256': 'verified-manifest'}
    long.save_json(tmp_path / 'protocol.json', protocol)
    history = [{'epoch': epoch, 'fitness': .2} for epoch in range(1, 100)]
    with pytest.raises(RuntimeError, match='(?i)(100|incomplet|horizont|epoca)'):
        long._write_training_result(tmp_path, protocol, history)
    assert not (tmp_path / 'result.json').exists()


@pytest.mark.parametrize('initial_fitness', [1., .9])
def test_initial_detector_remains_the_winner_after_100_epochs_without_a_strict_improvement(
        tmp_path, monkeypatch, initial_fitness):
    initial = tmp_path / 'initial.pt'
    initial.write_bytes(b'preserved detector from the previous 12-epoch run')
    initial_sha = long.sha256(initial)
    monkeypatch.setattr(long, 'INITIAL_SHA256', initial_sha)
    weights = tmp_path / 'fit/weights'
    weights.mkdir(parents=True)
    best, last = weights / 'best.pt', weights / 'last.pt'
    best.write_bytes(b'best candidate from the new training epochs')
    last.write_bytes(b'last model after epoch 100')
    last_sha = long.sha256(last)
    protocol = {'max_epochs': 100, 'patience': 0, 'completion_policy': 'full_horizon',
                'data_manifest_sha256': 'verified-manifest', 'initial_checkpoint': str(initial),
                'initial_checkpoint_sha256': initial_sha, 'initial_anchor_policy': 'same coverage validation'}
    long.save_json(tmp_path / 'protocol.json', protocol)
    long.save_json(tmp_path / 'initial_validation.json', {
        'fitness': initial_fitness, 'metrics': {}, 'initial_checkpoint_sha256': initial_sha})
    history = [{'epoch': epoch, 'fitness': .9 if epoch == 7 else .2} for epoch in range(1, 101)]
    result = long._write_training_result(tmp_path, protocol, history)
    assert result['epochs_completed'] == result['requested_epochs'] == 100
    assert result['best_epoch'] == 0 and result['selected_checkpoint_is_initial']
    assert result['best_new_epoch'] == 7
    assert result['best_checkpoint_sha256'] == initial_sha
    assert long.sha256(initial) == initial_sha
    assert long.sha256(last) == last_sha


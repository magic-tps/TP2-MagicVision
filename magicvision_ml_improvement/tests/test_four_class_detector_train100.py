"""CPU contracts for the user-run long detector trainer, without GPU fitting."""
from copy import deepcopy
import math
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest
import numpy as np
import torch
from ultralytics.cfg import get_cfg

from training import four_class_detector_train100 as long
from training.four_class_detector_model import CoverageDetectionLoss, attach_coverage_loss
from training.four_class_detector_train import FourClassDetectorTrainer
from training.four_class_resume import load_resume_snapshot


class ToyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.nc, self.end2end, self.max_det = 4, True, 300
        self.cv3 = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(2, 4, 1)) for _ in range(3)])
        self.one2one_cv3 = deepcopy(self.cv3)


class ToyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.ModuleList([ToyHead()])
        self.nc, self.names, self.yaml = 4, dict(enumerate(long.NAMES)), {'nc': 4}
        self.args, self.criterion = {}, None
        self.four_class_detector_metadata = {'source_sha256': long.SOURCE_SHA256,
                                             'source_class_ids': list(long.SOURCE_CLASS_IDS)}


@pytest.fixture(scope='module')
def initial_model():
    torch.set_num_threads(2)
    return long.load_initial_model(long.DEFAULT_WEIGHTS)


def test_initial_model_is_the_pinned_existing_four_class_checkpoint(initial_model, tmp_path, monkeypatch):
    assert long.sha256(long.DEFAULT_WEIGHTS) == long.INITIAL_SHA256
    assert initial_model.nc == 4
    assert len(long.classifier_layers(initial_model)) == 6
    assert initial_model.criterion is None
    invalid = tmp_path / 'unexpected.pt'
    invalid.write_bytes(b'not the verified checkpoint')
    monkeypatch.setattr(long, 'YOLO', lambda *args, **kwargs: pytest.fail('reject SHA before loading pickle'))
    with pytest.raises(ValueError, match='SHA'):
        long.load_initial_model(invalid)


def test_get_model_reuses_all_existing_four_class_weights(initial_model, monkeypatch):
    trainer = long.LongFourClassDetectorTrainer.__new__(long.LongFourClassDetectorTrainer)
    trainer.args = SimpleNamespace(model='unused.pt')
    model = deepcopy(initial_model)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    monkeypatch.setattr(long, 'load_initial_model', lambda *_: pytest.fail('must reuse supplied four-class weights'))
    result = trainer.get_model(cfg={'nc': 22}, weights=model, verbose=False)
    assert result is model
    assert result.nc == 4
    assert all(torch.equal(value, result.state_dict()[key]) for key, value in before.items())


def test_setup_resume_prefers_live_model_over_ema(monkeypatch):
    live, ema = ToyDetector(), ToyDetector()
    with torch.no_grad():
        next(live.parameters()).fill_(1.)
        next(ema.parameters()).fill_(2.)
    checkpoint = {'model': live, 'ema': ema}
    monkeypatch.setattr(long, 'load_resume_snapshot', lambda path: checkpoint)
    trainer = long.LongFourClassDetectorTrainer.__new__(long.LongFourClassDetectorTrainer)
    trainer.resume = True
    trainer.args = SimpleNamespace(resume='trusted-local.pt')
    assert trainer.setup_model() is checkpoint
    assert trainer.model is live
    assert torch.equal(next(trainer.model.parameters()), torch.ones_like(next(trainer.model.parameters())))


def test_native_resume_reset_is_replaced_with_coverage_and_saved_schedules(initial_model, monkeypatch):
    trainer = long.LongFourClassDetectorTrainer.__new__(long.LongFourClassDetectorTrainer)
    trainer.model = deepcopy(initial_model)
    trainer.args = get_cfg(overrides={'epochs': 100, 'model': 'resume.pt'})
    trainer.model.args = trainer.args
    attach_coverage_loss(trainer.model)
    trainer.resume, trainer.epochs = True, 100
    trainer.stopper = SimpleNamespace(best_epoch=0, best_fitness=0., patience=20, possible_stop=False)
    restored = []
    trainer._load_checkpoint_state = lambda checkpoint: restored.append(checkpoint)
    native_criterion_calls = []
    native_init = trainer.model.init_criterion

    def record_native_init():
        native = native_init()
        native_criterion_calls.append(type(native.one2many).__name__)
        return native

    monkeypatch.setattr(trainer.model, 'init_criterion', record_native_init)
    criterion_state = {'updates': 6, 'o2m': .7575757575757576, 'o2o': .24242424242424243}
    stopper_state = {'best_epoch': 3, 'best_fitness': .4, 'patience': 20, 'possible_stop': False}
    checkpoint = {'epoch': 5, 'four_class_resume': {'criterion_state': criterion_state,
                                                  'stopper_state': stopper_state}}
    trainer.resume_training(checkpoint)
    assert restored == [checkpoint]
    assert native_criterion_calls == ['v8DetectionLoss']
    assert trainer.start_epoch == 6
    assert isinstance(trainer.model.criterion.one2many, CoverageDetectionLoss)
    assert isinstance(trainer.model.criterion.one2one, CoverageDetectionLoss)
    assert {key: getattr(trainer.model.criterion, key) for key in criterion_state} == criterion_state
    assert vars(trainer.stopper) == stopper_state


def test_final_validation_flag_is_cleared_when_native_validation_fails(monkeypatch):
    trainer = long.LongFourClassDetectorTrainer.__new__(long.LongFourClassDetectorTrainer)
    trainer.epoch = 16  # Early stopping can finish far before the 100-epoch horizon.

    def failing_final_validation(self):
        assert self.in_final_validation
        raise RuntimeError('validation interrupted')

    monkeypatch.setattr(FourClassDetectorTrainer, 'final_eval', failing_final_validation)
    with pytest.raises(RuntimeError, match='validation interrupted'):
        trainer.final_eval()
    assert not trainer.in_final_validation


def test_restored_scheduler_advances_once_and_restores_cpu_rng(monkeypatch):
    original_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=5e-5)
    schedule = lambda epoch: .1 + .9 * (1 + math.cos(epoch * math.pi / 100)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    for _ in range(4):
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        scheduler.step()
    optimizer_state, scheduler_state = deepcopy(optimizer.state_dict()), deepcopy(scheduler.state_dict())
    optimizer.step()
    scheduler.step()
    expected_lr = optimizer.param_groups[0]['lr']
    resumed_optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=5e-5)
    resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(resumed_optimizer, schedule)
    resumed_optimizer.load_state_dict(optimizer_state)
    trainer = long.LongFourClassDetectorTrainer.__new__(long.LongFourClassDetectorTrainer)
    trainer.scheduler = resumed_scheduler
    generator = torch.Generator(device='cpu').manual_seed(321)
    torch_state = generator.get_state()
    expected_torch = torch.rand(1, generator=generator)
    trainer.resume_extra = {'scheduler_state_dict': scheduler_state, 'rng_state': {
        'python': random.Random(987).getstate(), 'numpy': np.random.RandomState(654).get_state(),
        'torch_cpu': torch_state}}
    monkeypatch.setattr(long.torch.cuda, 'is_initialized', lambda: False)
    try:
        trainer.restore_schedules_and_rng()
        resumed_optimizer.step()
        resumed_scheduler.step()
        assert resumed_optimizer.param_groups[0]['lr'] == expected_lr
        assert random.random() == random.Random(987).random()
        assert np.random.rand() == np.random.RandomState(654).rand()
        assert torch.equal(torch.rand(1), expected_torch)
    finally:
        random.setstate(original_rng[0])
        np.random.set_state(original_rng[1])
        torch.set_rng_state(original_rng[2])


def test_default_plan_preserves_coverage_and_has_no_bias_warmup_jump(tmp_path):
    options = long.parser().parse_args(['train', '--output', str(tmp_path / 'run')])
    long.validate_options(options)
    arguments = long.make_arguments(options, options.output, options.weights)
    assert options.epochs == 100 and options.patience == 0
    assert arguments['lr0'] == 5e-5
    assert arguments['warmup_bias_lr'] == 0.
    assert arguments['optimizer'] == 'AdamW' and arguments['freeze'] == 10
    assert all(arguments[key] == 0. for key in ('mosaic', 'mixup', 'cutmix', 'copy_paste', 'close_mosaic'))
    assert arguments['cos_lr'] and arguments['end2end'] and arguments['val']
    assert not arguments['single_cls'] and arguments['classes'] is None
    assert arguments['resume'] is False
    options.patience = 20
    long.validate_options(options)  # Early stopping remains an explicit opt-in for other trials.


@pytest.mark.parametrize('field, value', [('epochs', 0), ('patience', -1), ('batch', 0),
                                         ('workers', -1), ('lr', float('nan')), ('device', 'cpu')])
def test_rejects_invalid_plan_options(field, value):
    options = long.parser().parse_args(['train'])
    setattr(options, field, value)
    with pytest.raises(ValueError):
        long.validate_options(options)


def test_resume_keeps_original_optimizer_plan_and_only_changes_runtime_options(tmp_path, monkeypatch):
    output = tmp_path / 'run'
    (output / 'fit/weights').mkdir(parents=True)
    (output / 'fit/weights/best.pt').write_bytes(b'existing best')
    settings = long.parser().parse_args(['train'])
    options = {key: value for key, value in vars(settings).items() if key not in ('command', 'output', 'weights')}
    options['data'] = str(settings.data)
    protocol = {'profile': long.PROFILE, 'max_epochs': 100, 'data_manifest_sha256': 'manifest', 'options': options}
    long.save_json(output / 'protocol.json', protocol)
    checkpoint = {'epoch': 12, 'train_args': {'batch': 8}, 'four_class_resume': {'metadata': {
        'profile': long.PROFILE, 'run_output': str(output),
        'protocol_sha256': long.sha256(output / 'protocol.json'),
        'data_manifest_sha256': 'manifest', 'initial_checkpoint_sha256': long.INITIAL_SHA256}}}
    monkeypatch.setattr(long, 'load_resume_snapshot', lambda path: checkpoint)
    cli = long.parser().parse_args(['resume', '--output', str(output), '--workers', '0', '--device', '1'])
    _, _, resumed = long.verify_resume(output, cli)
    assert (resumed.epochs, resumed.patience, resumed.lr, resumed.batch) == (100, 0, 5e-5, 8)
    assert resumed.workers == 0 and resumed.device == '1'
    cli.batch = 4
    with pytest.raises(ValueError, match='batch original'):
        long.verify_resume(output, cli)
    # Native OOM handling can reduce the effective batch during the first epoch.
    checkpoint['train_args']['batch'], cli.batch = 4, None
    assert long.verify_resume(output, cli)[2].batch == 4
    with pytest.raises(SystemExit):
        long.parser().parse_args(['resume', '--output', str(output), '--epochs', '200'])


def test_clean_cli_help_does_not_require_cuda_or_dataset():
    result = subprocess.run([sys.executable, str(long.ROOT / 'training/four_class_detector_train100.py'), '--help'],
                            cwd=long.ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert all(command in result.stdout for command in ('check', 'train', 'resume', 'finish'))


def test_facade_full_run_preserves_snapshot_and_does_not_count_final_validation(tmp_path, monkeypatch):
    """Run orchestration/callbacks/native stripping using only tiny CPU modules."""
    data_root = tmp_path / 'dataset'
    data_root.mkdir()
    (data_root / 'manifest.jsonl').write_text('verified facade\n', encoding='utf-8')
    manifest_sha = long.sha256(data_root / 'manifest.jsonl')
    prep = {'manifest_sha256': manifest_sha}
    weights = tmp_path / 'initial.pt'
    weights.write_bytes(b'facade initial file')
    monkeypatch.setattr(long, 'INITIAL_SHA256', long.sha256(weights))
    output = tmp_path / 'run'
    options = long.parser().parse_args(['train', '--weights', str(weights), '--output', str(output),
                                       '--epochs', '3', '--patience', '20', '--workers', '0', '--skip-postprocess'])
    monkeypatch.setattr(long, 'check_runtime', lambda: None)
    monkeypatch.setattr(long.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(long.torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(long.torch.cuda, '_lazy_init', lambda: pytest.fail('no GPU initialization permitted'))
    monkeypatch.setattr(long, 'verify_detection_data', lambda _: (data_root, [], prep, {}))
    monkeypatch.setattr(long, 'load_initial_model', lambda _: ToyDetector())
    observed = {}

    class Validator:
        args = SimpleNamespace(plots=False, compile=False)
        callbacks = {}

        def __call__(self, model):
            if isinstance(model, (str, Path)):
                observed['final_validated'] = model
                return {'metrics/mAP50-95(B)': .25, 'fitness': .25}
            observed['baseline_validated'] = model
            assert model.epoch == -1
            assert set(model.loss_items) == {'box_loss', 'cls_loss', 'l1_loss'}
            return {'metrics/mAP50-95(B)': .05, 'fitness': .05}

    class FacadeYOLO:
        def __init__(self, path, task):
            self.callbacks = {}

        def add_callback(self, name, callback):
            self.callbacks.setdefault(name, []).append(callback)

        def train(self, trainer, **arguments):
            instance = trainer.__new__(trainer)
            instance.resume, instance.resume_extra = False, None
            instance.model = ToyDetector()
            instance.model.args = deepcopy(arguments)
            instance.args = SimpleNamespace(**arguments)
            instance.device = torch.device('cpu')
            instance.ema = SimpleNamespace(ema=deepcopy(instance.model), updates=0)
            instance.ema.ema.criterion = SimpleNamespace(
                one2one=SimpleNamespace(loss_names=('box_loss', 'cls_loss', 'l1_loss')))
            instance.optimizer = torch.optim.AdamW(instance.model.parameters(), lr=arguments['lr0'])
            instance.scheduler = torch.optim.lr_scheduler.LambdaLR(instance.optimizer, lambda epoch: 1.)
            instance.scaler = SimpleNamespace(state_dict=lambda: {})
            instance.stopper = SimpleNamespace(best_epoch=2, best_fitness=.2, patience=20, possible_stop=False)
            instance.last = output / 'fit/weights/last.pt'
            instance.best = output / 'fit/weights/best.pt'
            instance.last.parent.mkdir(parents=True)
            instance.validator = Validator()
            instance.run_callbacks = lambda name: [callback(instance) for callback in self.callbacks.get(name, [])]
            instance.run_callbacks('on_pretrain_routine_end')
            for epoch in range(2):
                instance.epoch = epoch
                instance.fitness = instance.best_fitness = .1 * (epoch + 1)
                instance.metrics = {'metrics/mAP50-95(B)': instance.fitness}
                instance.ema.updates = epoch + 1
                native = {'epoch': epoch, 'model': None, 'ema': deepcopy(instance.ema.ema).half(),
                          'optimizer': instance.optimizer.state_dict(), 'scaler': {},
                          'updates': instance.ema.updates, 'train_args': arguments,
                          'train_metrics': {'fitness': instance.fitness}, 'train_results': {}}
                torch.save(native, instance.last)
                torch.save(native, instance.best)
                instance.run_callbacks('on_model_save')
                instance.run_callbacks('on_fit_epoch_end')
            instance.final_eval()  # Real native finalization strips last/best and invokes the final callback.
            observed['trainer'] = instance

    monkeypatch.setattr(long, 'YOLO', FacadeYOLO)
    result = long.run_training(options)
    assert result['epochs_completed'] == 2 and result['requested_epochs'] == 3
    assert result['best_epoch'] == 2 and result['stop_reason'] == 'early_stopping'
    assert result['initial_validation_fitness'] == .05 and not result['selected_checkpoint_is_initial']
    assert observed['baseline_validated'] is observed['trainer']
    assert long.read_json(output / 'initial_validation.json')['epoch'] == 0
    assert [row['epoch'] for row in long.read_json(output / 'history.json')] == [1, 2]
    assert (output / 'final_native_validation.json').is_file()
    assert not observed['trainer'].in_final_validation
    assert torch.load(result['last_checkpoint'], map_location='cpu', weights_only=False)['optimizer'] is None
    snapshot = load_resume_snapshot(output / 'resume/last.pt')
    assert snapshot['epoch'] == 1 and snapshot['optimizer'] is not None
    assert snapshot['four_class_resume']['metadata']['data_manifest_sha256'] == manifest_sha
    assert long.read_json(output / 'status.json')['state'] == 'completed'


def interrupted_run(tmp_path, completed, *, maximum=100, patience=20, best_epoch=None):
    """Persist a real helper snapshot and deliberately break native checkpoint writes."""
    best_epoch = completed if best_epoch is None else best_epoch
    data = tmp_path / 'dataset'
    data.mkdir()
    (data / 'manifest.jsonl').write_text('verified human GT\n', encoding='utf-8')
    (data / 'dataset.yaml').write_text('nc: 4\n', encoding='utf-8')
    output = tmp_path / 'run'
    native = output / 'fit/weights'
    native.mkdir(parents=True)
    protocol = {'profile': long.PROFILE, 'max_epochs': maximum, 'patience': patience,
                'class_names': list(long.NAMES), 'source22_sha256': long.SOURCE_SHA256,
                'initial_checkpoint_sha256': long.INITIAL_SHA256,
                'data_manifest_sha256': long.sha256(data / 'manifest.jsonl'),
                'options': {'data': str(data / 'dataset.yaml'), 'device': '0'}}
    long.save_json(output / 'protocol.json', protocol)
    model = ToyDetector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    trainer = SimpleNamespace(model=model, epoch=completed - 1,
        last=native / 'last.pt', best=native / 'best.pt', optimizer=optimizer,
        args=SimpleNamespace(epochs=maximum, batch=8),
        ema=SimpleNamespace(ema=deepcopy(model), updates=completed),
        scaler=SimpleNamespace(state_dict=lambda: {}), best_fitness=.5,
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.),
        stopper=SimpleNamespace(best_epoch=best_epoch, best_fitness=.5,
                                patience=patience, possible_stop=True))
    checkpoint = {'epoch': completed - 1, 'model': None, 'ema': deepcopy(model).half(),
                  'optimizer': optimizer.state_dict(), 'scaler': {}, 'train_args': vars(trainer.args),
                  'train_metrics': {'fitness': .5}, 'updates': completed}
    torch.save(checkpoint, trainer.last)
    checkpoint['epoch'] = best_epoch - 1
    torch.save(checkpoint, trainer.best)
    metadata = {'profile': long.PROFILE, 'run_output': str(output),
                'protocol_sha256': long.sha256(output / 'protocol.json'),
                'data_manifest_sha256': protocol['data_manifest_sha256'],
                'initial_checkpoint_sha256': long.INITIAL_SHA256}
    long.save_resume_snapshot(trainer, output / 'resume/last.pt', metadata)
    long.save_json(output / 'history.json', [{'epoch': epoch, 'fitness': .5 if epoch == best_epoch else .25}
                                            for epoch in range(1, completed + 1)])
    long.save_json(output / 'status.json', {'state': 'interrupted'})
    trainer.best.write_bytes(b'broken during native best checkpoint write')
    trainer.last.write_bytes(b'broken during native last checkpoint write')
    return output, protocol


@pytest.mark.parametrize('completed, best_epoch, reason', [(100, 100, 'maximum_epochs'), (23, 3, 'early_stopping')])
def test_resume_recovers_completed_training_without_an_extra_epoch(tmp_path, monkeypatch, completed, best_epoch, reason):
    output, _ = interrupted_run(tmp_path, completed, best_epoch=best_epoch)
    monkeypatch.setattr(long.torch.cuda, 'is_available', lambda: pytest.fail('completed recovery must not start training'))
    monkeypatch.setattr(long, 'YOLO', lambda *args, **kwargs: pytest.fail('completed recovery must not construct a trainer'))
    options = long.parser().parse_args(['resume', '--output', str(output), '--skip-postprocess'])
    result = long.run_training(options, resume=True)
    assert result['epochs_completed'] == completed and result['best_epoch'] == best_epoch
    assert result['stop_reason'] == reason
    best = torch.load(output / 'fit/weights/best.pt', map_location='cpu', weights_only=False)
    assert isinstance(best['ema'], ToyDetector) and best['optimizer'] is None
    assert best['epoch'] == best_epoch - 1
    assert long.sha256(output / 'fit/weights/best.pt') == result['best_checkpoint_sha256']
    assert long.read_json(output / 'status.json')['state'] == 'completed'


@pytest.mark.parametrize('patience', [20, 0])
def test_recovery_does_not_finalize_training_with_epochs_remaining(tmp_path, patience):
    output, _ = interrupted_run(tmp_path, 22, patience=patience, best_epoch=3)
    assert not long.recover_finished_training(output)
    assert not (output / 'result.json').exists()
    assert (output / 'fit/weights/best.pt').read_bytes().startswith(b'broken')


def test_recovery_rejects_changed_manifest_before_restoring_native_weights(tmp_path):
    output, protocol = interrupted_run(tmp_path, 100)
    Path(protocol['options']['data']).with_name('manifest.jsonl').write_text('changed\n', encoding='utf-8')
    with pytest.raises(ValueError, match='manifiesto'):
        long.recover_finished_training(output)
    assert not (output / 'result.json').exists()
    assert (output / 'fit/weights/best.pt').read_bytes().startswith(b'broken')


def test_recovery_rejects_history_missing_the_last_completed_epoch(tmp_path):
    output, _ = interrupted_run(tmp_path, 100)
    history = long.read_json(output / 'history.json')
    long.save_json(output / 'history.json', history[:-1])
    with pytest.raises((ValueError, RuntimeError), match='(?i)(historia|epoca|conteo)'):
        long.recover_finished_training(output)
    assert not (output / 'result.json').exists()


def test_finish_recovers_terminal_snapshot_and_only_runs_postprocessing(tmp_path, monkeypatch):
    from scripts import four_class_detector_finalize as finalizer
    from scripts import four_class_detector_export as exporter

    output, protocol = interrupted_run(tmp_path, 23, best_epoch=3)
    monkeypatch.setattr(long, 'ROOT', tmp_path)
    monkeypatch.setattr(long.torch.cuda, '_lazy_init', lambda: pytest.fail('postprocessing is mocked on CPU'))
    old_classes = {name: {'ap50_95': .1, 'precision': .2, 'recall': .3, 'fp': 4} for name in long.NAMES}
    new_classes = {name: {'ap50_95': .2, 'precision': .4, 'recall': .6, 'fp': 2} for name in long.NAMES}
    previous = {'trained4_sha256': long.INITIAL_SHA256,
                'data_manifest_sha256': protocol['data_manifest_sha256'],
                'frozen_thresholds': {'paired_validation_signature': 'same-val'},
                'raw': {'trained4': {'map50_95_over_four_classes': .1, 'classes': old_classes}}}
    previous_path = tmp_path / 'reports/four_class_detector_m_v1/summary.json'
    previous_path.parent.mkdir(parents=True)
    long.save_json(previous_path, previous)
    calls = []

    def fake_finalize(weights, data, destination, **options):
        calls.append(('finalize', options['device']))
        destination.mkdir()
        result = {'state': 'completed', 'trained4_sha256': long.sha256(weights),
                  'data_manifest_sha256': protocol['data_manifest_sha256'],
                  'frozen_thresholds': {'paired_validation_signature': 'same-val'},
                  'raw': {'trained4': {'map50_95_over_four_classes': .2, 'classes': new_classes}}}
        long.save_json(destination / 'summary.json', result)
        return result

    def fake_export(weights, data, destination, **options):
        calls.append(('export', 'cpu'))
        destination.mkdir()
        onnx = destination / 'model.onnx'
        onnx.write_bytes(b'CPU export facade')
        result = {'checkpoint_sha256': long.sha256(weights), 'parity_passed': True,
                  'data_manifest_sha256': protocol['data_manifest_sha256'],
                  'onnx': str(onnx), 'onnx_sha256': long.sha256(onnx)}
        long.save_json(destination / 'export_report.json', result)
        return result

    monkeypatch.setattr(finalizer, 'finalize', fake_finalize)
    monkeypatch.setattr(exporter, 'export', fake_export)
    summary = long.finish(output, device='cpu')
    assert calls == [('finalize', 'cpu'), ('export', 'cpu')]
    assert summary['epochs_completed'] == 23 and summary['onnx_parity_passed']
    assert Path(summary['results_readme']).is_file()
    assert long.read_json(output / 'result.json')['best_epoch'] == 3
    assert long.read_json(output / 'status.json')['postprocess_completed']
    assert long.finish(output, device='cpu')['epochs_completed'] == 23
    assert calls == [('finalize', 'cpu'), ('export', 'cpu')]  # Valid artifacts are reused on retries.


def test_postprocessing_ignores_corrupt_cache_and_reuses_valid_retry(tmp_path):
    original = tmp_path / 'export'
    original.mkdir()
    (original / 'export_report.json').write_text('{truncated', encoding='utf-8')
    missing = tmp_path / 'export_retry_1'
    missing.mkdir()
    long.save_json(missing / 'export_report.json', {'checkpoint_sha256': 'weights',
        'data_manifest_sha256': 'manifest', 'parity_passed': True,
        'onnx': str(missing / 'missing.onnx'), 'onnx_sha256': 'missing'})
    valid = tmp_path / 'export_retry_2'
    valid.mkdir()
    onnx = valid / 'model.onnx'
    onnx.write_bytes(b'exported CPU artifact')
    report = {'checkpoint_sha256': 'weights', 'data_manifest_sha256': 'manifest',
              'parity_passed': True, 'onnx': str(onnx), 'onnx_sha256': long.sha256(onnx)}
    long.save_json(valid / 'export_report.json', report)
    path, cached = long._postprocess_directory(tmp_path, 'export', 'export_report.json', 'weights', 'manifest')
    assert path == valid and cached == report
    onnx.write_bytes(b'changed after parity')
    path, cached = long._postprocess_directory(tmp_path, 'export', 'export_report.json', 'weights', 'manifest')
    assert path != original and path.name.startswith('export_retry_') and cached is None

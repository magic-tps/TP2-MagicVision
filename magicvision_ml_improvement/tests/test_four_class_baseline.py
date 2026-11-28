"""CPU-only epoch-zero selection checks, with no detector fitting or real GT."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ultralytics.cfg import get_cfg

from training import four_class_baseline as baseline
from training.four_class_detector_model import CoverageDetectionLoss, attach_coverage_loss


class ToyDetector(torch.nn.Module):
    def __init__(self, reg_max=1):
        super().__init__()
        head = torch.nn.Conv2d(1, 1, 1)
        head.nc, head.reg_max = 4, reg_max
        head.stride = torch.tensor([8., 16., 32.])
        self.model = torch.nn.ModuleList([head, torch.nn.BatchNorm2d(1), head])
        self.args = get_cfg()
        self.criterion = None


class FakeValidator:
    def __init__(self, coverage):
        self.args = SimpleNamespace(plots=True, quantize='original')
        self.callbacks = {'on_val_start': [lambda *_: pytest.fail('external callback executed')]}
        self.coverage_by_image = coverage
        self.result = {'metrics/mAP50-95(B)': .423, 'fitness': .423, 'val/l1_loss': .12}
        self.calls = 0
        self.inspect = lambda *_: None

    def __call__(self, trainer):
        self.calls += 1
        assert self is trainer.validator
        assert self.coverage_by_image is trainer.coverage_by_image
        assert trainer.epoch == -1
        assert self.callbacks == {} and self.args.plots is False
        criterion = trainer.ema.ema.criterion
        assert isinstance(criterion.one2one, CoverageDetectionLoss)
        assert tuple(trainer.loss_items) == tuple(criterion.one2one.loss_names)
        for value in trainer.loss_items.values():
            assert value.ndim == 0 and value.device.type == 'cpu' and value.item() == 0
        trainer.ema.ema.eval()  # Native validation changes EMA modes, then returns.
        self.args.quantize = 16
        self.inspect(trainer)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def toy_trainer(tmp_path, reg_max=1):
    model = ToyDetector(reg_max)
    attach_coverage_loss(model)
    ema = deepcopy(model)
    model.train()
    ema.train()
    ema.model[1].eval()  # Frozen BN mode must survive baseline validation.
    coverage = {'one_verified_photo.jpg': (True, False, True, False)}
    trainer = SimpleNamespace(
        model=model, ema=SimpleNamespace(ema=ema, updates=0), device=torch.device('cpu'),
        stopper=SimpleNamespace(best_fitness=.2, best_epoch=3, possible_stop=True, patience=float('inf')),
        best_fitness=.2, best=tmp_path / 'fit/weights/best.pt',
        resume=False, start_epoch=0, loss=None, history=[], coverage_by_image=coverage,
    )
    trainer.validator = FakeValidator(coverage)
    source = tmp_path / 'verified_previous12.pt'
    source.write_bytes(b'previous verified checkpoint bytes')
    trainer.best.parent.mkdir(parents=True)
    trainer.best.write_bytes(b'preexisting best file')
    return trainer, source


@pytest.mark.parametrize('reg_max, last_loss', [(1, 'l1_loss'), (16, 'dfl_loss')])
def test_native_loss_names_and_epoch_zero_anchor_without_training(tmp_path, reg_max, last_loss):
    trainer, source = toy_trainer(tmp_path, reg_max)
    weights = [{key: value.clone() for key, value in model.state_dict().items()}
               for model in (trainer.model, trainer.ema.ema)]
    schedules = [deepcopy(vars(model.criterion)) for model in (trainer.model, trainer.ema.ema)]
    modes = [module.training for module in trainer.ema.ema.modules()]
    callbacks = trainer.validator.callbacks
    observed = []
    trainer.validator.inspect = lambda value: observed.append(tuple(value.loss_items))

    result = baseline.initialize_baseline_anchor(trainer, source, tmp_path / 'run')

    assert observed == [('box_loss', 'cls_loss', last_loss)]
    assert result['epoch'] == 0 and result['fitness'] == .423
    assert result['training_started'] is False and trainer.history == []
    assert result['initial_checkpoint_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads((tmp_path / 'run/initial_validation.json').read_text()) == result
    assert trainer.best.read_bytes() == source.read_bytes()
    assert trainer.best_fitness == trainer.stopper.best_fitness == .423
    assert trainer.stopper.best_epoch == 0 and trainer.stopper.possible_stop is False
    assert trainer.validator.calls == 1 and trainer.validator.callbacks is callbacks
    assert trainer.validator.args.plots is True and trainer.validator.args.quantize == 'original'
    assert not hasattr(trainer, 'epoch') and not hasattr(trainer, 'loss_items')
    assert trainer.loss is None and trainer.ema.updates == 0
    assert [module.training for module in trainer.ema.ema.modules()] == modes
    for model, before, schedule in zip((trainer.model, trainer.ema.ema), weights, schedules):
        assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
        for name in ('updates', 'o2m', 'o2o', 'o2m_copy', 'final_o2m', 'total'):
            assert getattr(model.criterion, name) == schedule[name]


def test_restores_existing_epoch_and_loss_fields_and_adds_missing_ema_criterion(tmp_path):
    trainer, source = toy_trainer(tmp_path)
    trainer.epoch, trainer.loss_items = 23, {'original': object()}
    previous_loss_items = trainer.loss_items
    original_criterion = trainer.model.criterion
    trainer.ema.ema.criterion = None
    baseline.initialize_baseline_anchor(trainer, source, tmp_path / 'run')
    assert trainer.epoch == 23 and trainer.loss_items is previous_loss_items
    assert trainer.model.criterion is original_criterion
    assert isinstance(trainer.ema.ema.criterion.one2one, CoverageDetectionLoss)
    assert trainer.ema.ema.criterion.updates == 0


@pytest.mark.parametrize('result, message', [
    (RuntimeError('validator failed'), 'validator failed'),
    ({'fitness': float('nan')}, 'finite'),
    ({'fitness': .42, 'metric': float('inf')}, 'finite'),
    ({'metric': .42}, 'fitness'),
])
def test_validation_failure_preserves_best_and_selection(tmp_path, result, message):
    trainer, source = toy_trainer(tmp_path)
    trainer.epoch, trainer.loss_items = 4, {'existing': torch.tensor(7.)}
    previous_loss_items = trainer.loss_items
    previous_stopper = deepcopy(vars(trainer.stopper))
    previous_best, previous_fitness = trainer.best.read_bytes(), trainer.best_fitness
    previous_modes = [module.training for module in trainer.ema.ema.modules()]
    previous_callbacks = trainer.validator.callbacks
    trainer.validator.result = result

    with pytest.raises((RuntimeError, ValueError), match=message):
        baseline.initialize_baseline_anchor(trainer, source, tmp_path / 'run')

    assert trainer.best.read_bytes() == previous_best and trainer.best_fitness == previous_fitness
    assert vars(trainer.stopper) == previous_stopper
    assert trainer.epoch == 4 and trainer.loss_items is previous_loss_items and trainer.loss is None
    assert trainer.validator.callbacks is previous_callbacks
    assert trainer.validator.args.plots is True and trainer.validator.args.quantize == 'original'
    assert [module.training for module in trainer.ema.ema.modules()] == previous_modes
    assert not (tmp_path / 'run/initial_validation.json').exists()


def test_source_mutation_cannot_replace_best_or_selection(tmp_path):
    trainer, source = toy_trainer(tmp_path)
    original_best, original_stopper = trainer.best.read_bytes(), deepcopy(vars(trainer.stopper))
    trainer.validator.inspect = lambda *_: source.write_bytes(b'checkpoint changed during evaluation')
    with pytest.raises(ValueError, match='changed'):
        baseline.initialize_baseline_anchor(trainer, source, tmp_path / 'run')
    assert trainer.best.read_bytes() == original_best and trainer.best_fitness == .2
    assert vars(trainer.stopper) == original_stopper
    assert not list(trainer.best.parent.glob('*.tmp'))


@pytest.mark.parametrize('attribute, value', [('resume', True), ('start_epoch', 1)])
def test_cannot_reset_selection_on_resume(tmp_path, attribute, value):
    trainer, source = toy_trainer(tmp_path)
    setattr(trainer, attribute, value)
    with pytest.raises(ValueError, match='fresh'):
        baseline.initialize_baseline_anchor(trainer, source, tmp_path / 'run')
    assert trainer.validator.calls == 0


def test_real_four_class_native_baseline_before_first_train_batch_on_cpu(tmp_path, monkeypatch):
    """Exercise native preprocessing, loss, coverage filtering and AP on one synthetic image."""
    from ultralytics.engine.trainer import BaseTrainer
    from training.four_class_detector_train import CoverageValidator
    from training.four_class_detector_train100 import DEFAULT_WEIGHTS, load_initial_model

    monkeypatch.setattr(torch.cuda, '_lazy_init', lambda: pytest.fail('CPU baseline must not initialize CUDA'))
    torch.set_num_threads(2)
    arguments = get_cfg(overrides={
        'epochs': 100, 'task': 'detect', 'imgsz': 128, 'batch': 1, 'device': 'cpu',
        'workers': 0, 'nms': False, 'end2end': True, 'conf': .001, 'max_det': 300,
        'plots': False, 'save_json': False, 'save_txt': False, 'cls_pw': 0., 'amp': False,
    })
    model = load_initial_model(DEFAULT_WEIGHTS).cpu().float().train()
    model.args = arguments
    attach_coverage_loss(model)
    ema = deepcopy(model).eval()
    image_path = str((tmp_path / 'synthetic_unit_test_only.jpg').resolve())
    batch = {
        'img': torch.zeros(1, 3, 128, 128, dtype=torch.uint8),
        'batch_idx': torch.tensor([0.]), 'cls': torch.tensor([[0.]]),
        'bboxes': torch.tensor([[.5, .5, .2, .3]]),
        'im_file': [image_path], 'ori_shape': [(128, 128)], 'resized_shape': [(128, 128)],
        'ratio_pad': [((1., 1.), (0., 0.))],
    }

    class SyntheticLoader(list):
        dataset = (None,)

    loader = SyntheticLoader([batch])
    coverage = {str(Path(image_path).resolve()): (True, False, False, False)}
    validator = CoverageValidator(loader, save_dir=tmp_path / 'native_validation', args=arguments)
    validator.coverage_by_image = coverage
    trainer = SimpleNamespace(
        resume=False, start_epoch=0, model=model, ema=SimpleNamespace(ema=ema, updates=0),
        device=torch.device('cpu'), amp=False, data={'names': model.names, 'nc': 4, 'val': image_path},
        epochs=100, world_size=1, loss=None, best_fitness=None, best=tmp_path / 'fit/weights/best.pt',
        stopper=SimpleNamespace(best_fitness=0., best_epoch=0, possible_stop=False, patience=float('inf')),
        validator=validator, coverage_by_image=coverage, history=[],
    )
    trainer.label_loss_items = lambda values, prefix='train': BaseTrainer.label_loss_items(trainer, values, prefix)
    before = next(ema.parameters()).detach().clone()

    result = baseline.initialize_baseline_anchor(trainer, DEFAULT_WEIGHTS, tmp_path / 'run')

    assert validator.seen == 1 and validator.training is True
    assert validator.coverage_by_image is coverage
    assert validator.end2end is True and validator.nc == 4
    assert all(math.isfinite(value) for value in result['metrics'].values())
    assert {'val/box_loss', 'val/cls_loss', 'val/l1_loss', 'fitness'} <= result['metrics'].keys()
    assert result['fitness'] == result['metrics']['metrics/mAP50-95(B)']
    assert result['epoch'] == 0 and trainer.history == []
    assert not hasattr(trainer, 'epoch') and not hasattr(trainer, 'loss_items') and trainer.loss is None
    assert torch.equal(ema.criterion.one2one.bce.coverage, torch.tensor([[True, False, False, False]]))
    assert model.criterion.updates == ema.criterion.updates == 0 and trainer.ema.updates == 0
    assert next(model.parameters()).device.type == next(ema.parameters()).device.type == 'cpu'
    assert model.training is True and all(module.training is False for module in ema.modules())
    assert torch.equal(before, next(ema.parameters()))
    assert baseline.sha256(trainer.best) == baseline.sha256(DEFAULT_WEIGHTS)

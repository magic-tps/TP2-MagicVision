"""CPU coverage of phase transitions, optimizer membership and safe LR warmup."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from training import four_class_train as trainer
from training.four_class_model import NAMES, set_trainable


class TinySemanticHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.Conv2d(1, 1, 1), nn.Conv2d(1, 4, 1))
        self.aux_head = nn.Sequential(nn.Conv2d(1, 1, 1), nn.Conv2d(1, 4, 1))

    def forward(self, value):
        main = self.classifier(value)
        return (main, self.aux_head(value)) if self.training else main


class TinySemanticModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(*[nn.Conv2d(1, 1, 1) for _ in range(17)], TinySemanticHead())

    def forward(self, value):
        return self.model(value)


def test_cli_imports_in_clean_process():
    result = subprocess.run([sys.executable, str(ROOT / 'training/four_class_train.py'), '--help'],
                            cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--head-epochs' in result.stdout


def _group_members(groups):
    return [id(parameter) for group in groups for parameter in group['params']]


def test_parameter_groups_cover_each_newly_unfrozen_parameter_once():
    network = TinySemanticModel()
    set_trainable(network, 'head')
    head_groups = trainer.parameter_groups(network, 'head', 1e-3, 1e-5, 1e-4)
    head_ids = _group_members(head_groups)
    assert len(head_ids) == len(set(head_ids)) == 4
    assert set(head_ids) == {id(p) for p in network.parameters() if p.requires_grad}
    assert all(group['name'].startswith('final') and group['base_lr'] == 1e-3 for group in head_groups)
    set_trainable(network, 'neck', 10)
    neck_groups = trainer.parameter_groups(network, 'neck', 1e-4, 1e-5, 1e-4)
    neck_ids = _group_members(neck_groups)
    assert len(neck_ids) == len(set(neck_ids))
    assert set(neck_ids) == {id(p) for p in network.parameters() if p.requires_grad}
    assert set(head_ids) < set(neck_ids)
    for group in neck_groups:
        expected_lr = 1e-4 if group['name'].startswith('final') else 1e-5
        assert group['lr'] == group['base_lr'] == expected_lr
        for parameter in group['params']:
            assert group['weight_decay'] == (1e-4 if parameter.ndim > 1 else 0)


@pytest.mark.parametrize('epoch', [0, 1])
def test_both_phase_warmups_ramp_every_group_without_bias_lr_shock(epoch):
    values = [trainer.learning_rate_multiplier(epoch, step, 200, 12, 1) for step in range(100)]
    assert 0 < values[0] <= .01
    assert all(before < after for before, after in zip(values, values[1:]))
    assert .99 < values[-1] <= 1
    for base_lr in (1e-3, 1e-4, 1e-5):
        assert base_lr * values[0] == pytest.approx(base_lr / 100)
        assert max(base_lr * value for value in values) <= base_lr
    # Subsequent neck epochs continue cosine decay, without restarting warmup.
    assert trainer.learning_rate_multiplier(2, 0, 200, 12, 1) > .9
    assert .1 <= trainer.learning_rate_multiplier(11, 199, 200, 12, 1) < .101


def test_train_rebuilds_head_optimizer_for_neck_and_keeps_it_for_next_neck_epoch(tmp_path, monkeypatch):
    """Exercise the real train control flow with tiny CPU-only data and model."""
    torch.set_num_threads(2)
    network = TinySemanticModel()
    records = [{'split': 'train'}] * 20119 + [{'split': 'val'}] * 577
    preparation = {
        'manifest_sha256': 'verified', 'policy_sha256': 'verified',
        'source_archive_sha256': 'verified', 'training_images_with_no_priority_class': 19000,
    }
    monkeypatch.setattr(trainer, 'verify_dataset', lambda _: (tmp_path, records, preparation))
    monkeypatch.setattr(trainer, 'file_sha256', lambda _: 'verified')
    monkeypatch.setattr(trainer, 'build_model', lambda _: network)

    class Dataset:
        def __init__(self, selected, **_kwargs):
            self.selected = selected

        def __len__(self):
            return len(self.selected)

    class Loader:
        def __init__(self, dataset, **_kwargs):
            self.size = len(dataset)

        def __len__(self):
            return 1

        def __iter__(self):
            yield {'image': torch.zeros(self.size, 1, 1, 1),
                   'mask': torch.zeros(self.size, 1, 1, dtype=torch.uint8)}

    monkeypatch.setattr(trainer, 'FourClassSegmentationDataset', Dataset)
    monkeypatch.setattr(trainer, 'DataLoader', Loader)
    optimizer_instances, optimizer_step_ids, memberships = [], [], []
    real_adamw = torch.optim.AdamW

    class RecordingAdamW(real_adamw):
        def __init__(self, groups, **kwargs):
            super().__init__(groups, **kwargs)
            optimizer_instances.append(self)
            memberships.append(set(_group_members(self.param_groups)))

        def step(self, closure=None):
            optimizer_step_ids.append(id(self))
            return super().step(closure)

    class CPUScaler:
        def scale(self, value):
            return value

        def unscale_(self, _optimizer):
            pass

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            pass

        def state_dict(self):
            return {}

    # Replace only trainer's torch facade. Every Tensor/optimizer remains on
    # CPU, and no CUDA availability, device or memory operation is performed.
    torch_facade = SimpleNamespace(**vars(torch))
    torch_facade.device = lambda _name: torch.device('cpu')
    torch_facade.manual_seed = lambda seed: torch.random.default_generator.manual_seed(seed)
    torch_facade.cuda = SimpleNamespace(is_available=lambda: True, manual_seed_all=lambda _: None,
                                       get_device_name=lambda _: 'CPU test', reset_peak_memory_stats=lambda: None,
                                       max_memory_allocated=lambda: 0)
    torch_facade.backends = SimpleNamespace(cudnn=SimpleNamespace(benchmark=False))
    torch_facade.autocast = lambda **_kwargs: nullcontext()
    torch_facade.amp = SimpleNamespace(GradScaler=lambda *_args: CPUScaler())
    torch_facade.optim = SimpleNamespace(AdamW=RecordingAdamW)
    monkeypatch.setattr(trainer, 'torch', torch_facade)
    evaluations = []

    def evaluate(model, *_args):
        model.eval()
        evaluations.append(len(evaluations))
        return {'priority4_miou': .1 * len(evaluations),
                'classes': {name: {'iou': .1 * len(evaluations)} for name in NAMES}}

    monkeypatch.setattr(trainer, 'evaluate_model', evaluate)
    args = trainer.parser().parse_args(['--output', str(tmp_path / 'run'), '--epochs', '3', '--workers', '0'])
    result = trainer.train(args)
    assert result['epochs_completed'] == 3
    assert len(optimizer_instances) == 2
    assert optimizer_step_ids == [id(optimizer_instances[0]), id(optimizer_instances[1]), id(optimizer_instances[1])]
    assert memberships[0] < memberships[1]
    assert len(evaluations) == 4  # Initialization plus all three trained epochs.

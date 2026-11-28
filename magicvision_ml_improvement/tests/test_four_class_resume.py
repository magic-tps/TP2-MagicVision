"""CPU-only preservation and interruption checks for resumable epoch snapshots."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from training import four_class_resume as resume


def toy_trainer(tmp_path):
    model = torch.nn.Linear(3, 2)
    model.criterion = SimpleNamespace(updates=3, o2m=.7, o2o=.3)
    optimizer = torch.optim.AdamW([{'params': list(model.parameters()), 'lr': 1e-4,
                                    'group_name': 'classifier_weight'}])
    # One tiny CPU step creates real Adam moment state; no detector is trained.
    model(torch.ones(1, 3)).square().sum().backward()
    optimizer.step()
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1 - epoch / 100)
    ema = deepcopy(model)
    with torch.no_grad():
        for parameter in ema.parameters():
            parameter.add_(.25)
    trainer = SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler,
                              scaler=SimpleNamespace(state_dict=lambda: {}),
                              stopper=SimpleNamespace(best_epoch=2, best_fitness=.25, patience=20,
                                                      possible_stop=False),
                              args=SimpleNamespace(epochs=100, lr0=1e-4), epoch=2, best_fitness=.25,
                              ema=SimpleNamespace(ema=ema, updates=13),
                              last=tmp_path / 'native_last.pt', best=tmp_path / 'native_best.pt')
    # Mimic native saving, where EMA and optimizer moments are lossy FP16.
    native = {'epoch': trainer.epoch, 'model': None, 'ema': deepcopy(model).half(),
              'optimizer': {'state': {}, 'param_groups': []}, 'scaler': {'scale': 65536.},
              'train_args': {'epochs': 100}, 'train_metrics': {'fitness': .25}}
    torch.save(native, trainer.last)
    torch.save(native, trainer.best)
    return trainer


def replace_with_valid_receipt(path, checkpoint):
    torch.save(checkpoint, path)
    receipt = {'schema_version': 1, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix('.pt.sha256.json').write_text(json.dumps(receipt), encoding='utf-8')


def test_full_precision_live_model_optimizer_and_schedule_round_trip(tmp_path, monkeypatch):
    trainer = toy_trainer(tmp_path)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: pytest.fail('must not initialize CUDA'))
    path = tmp_path / 'resume_last.pt'
    receipt = resume.save_resume_snapshot(trainer, path, {'manifest_sha256': 'verified'})
    checkpoint = resume.load_resume_snapshot(path)
    assert receipt['epochs_completed'] == 3
    assert checkpoint['epoch'] == 2
    assert checkpoint['model'].criterion is None
    assert trainer.model.criterion.updates == 3
    for key, value in trainer.model.state_dict().items():
        assert torch.equal(value, checkpoint['model'].state_dict()[key])
        assert checkpoint['model'].state_dict()[key].dtype == torch.float32
        assert torch.equal(trainer.ema.ema.state_dict()[key], checkpoint['ema'].state_dict()[key])
        assert not torch.equal(checkpoint['model'].state_dict()[key], checkpoint['ema'].state_dict()[key])
    restored = torch.optim.AdamW(checkpoint['model'].parameters(), lr=1e-4)
    restored.load_state_dict(checkpoint['optimizer'])
    for before, after in zip(trainer.optimizer.state.values(), restored.state.values()):
        for key in ('exp_avg', 'exp_avg_sq', 'step'):
            assert torch.equal(before[key], after[key])
            assert after[key].dtype == torch.float32
    state = checkpoint['four_class_resume']
    assert state['scheduler_state_dict'] == trainer.scheduler.state_dict()
    assert state['stopper_state'] == vars(trainer.stopper)
    assert state['criterion_state'] == {'updates': 3, 'o2m': .7, 'o2o': .3}
    assert state['metadata'] == {'manifest_sha256': 'verified'}
    assert 'torch_cuda' not in state['rng_state']
    best = state['best_checkpoint']
    assert best['optimizer'] is None and best['scaler'] is None
    assert best['epoch'] == 2 and best['train_metrics'] == {'fitness': .25}
    assert all(value.dtype == torch.float16 for value in best['ema'].state_dict().values())
    assert torch.load(trainer.best, map_location='cpu', weights_only=False)['optimizer'] is not None


@pytest.mark.parametrize('mutation, message', [
    (lambda checkpoint: checkpoint.update(optimizer=None), 'optimizer'),
    (lambda checkpoint: checkpoint.update(epoch=-1), 'completed epoch'),
    (lambda checkpoint: checkpoint['four_class_resume'].update(schema_version=999), 'schema'),
    (lambda checkpoint: checkpoint['four_class_resume'].pop('metadata'), 'metadata'),
    (lambda checkpoint: checkpoint['four_class_resume'].pop('best_checkpoint'), 'best checkpoint'),
    (lambda checkpoint: checkpoint['four_class_resume']['best_checkpoint'].update(model=None, ema=None), 'best checkpoint'),
])
def test_rejects_stripped_or_incompatible_snapshots(tmp_path, mutation, message):
    path = tmp_path / 'resume_last.pt'
    resume.save_resume_snapshot(toy_trainer(tmp_path), path, {})
    checkpoint = resume.load_resume_snapshot(path)
    mutation(checkpoint)
    replace_with_valid_receipt(path, checkpoint)
    with pytest.raises(ValueError, match=message):
        resume.load_resume_snapshot(path)


def test_rejects_corrupt_bytes_before_unpickling(tmp_path):
    path = tmp_path / 'resume_last.pt'
    resume.save_resume_snapshot(toy_trainer(tmp_path), path, {})
    path.write_bytes(path.read_bytes() + b'corruption')
    with pytest.raises(ValueError, match='SHA256'):
        resume.load_resume_snapshot(path)


def test_interruption_between_receipt_and_checkpoint_keeps_prior_epoch_loadable(tmp_path, monkeypatch):
    path = tmp_path / 'resume_last.pt'
    trainer = toy_trainer(tmp_path)
    resume.save_resume_snapshot(trainer, path, {'generation': 1})
    original_replace = resume.os.replace

    def interrupt_checkpoint_replace(source, destination):
        if str(destination) == str(path):
            raise KeyboardInterrupt('simulated interruption before checkpoint commit')
        return original_replace(source, destination)

    monkeypatch.setattr(resume.os, 'replace', interrupt_checkpoint_replace)
    with pytest.raises(KeyboardInterrupt):
        resume.save_resume_snapshot(trainer, path, {'generation': 2})
    assert resume.load_resume_snapshot(path)['four_class_resume']['metadata'] == {'generation': 1}
    assert not list(tmp_path.glob('*.tmp'))


def test_rejects_snapshot_before_native_epoch_is_committed(tmp_path):
    trainer = toy_trainer(tmp_path)
    trainer.epoch += 1
    with pytest.raises(ValueError, match='completed native epoch'):
        resume.save_resume_snapshot(trainer, tmp_path / 'resume_last.pt', {})


def test_best_checkpoint_remains_recoverable_if_native_file_is_corrupted(tmp_path):
    trainer = toy_trainer(tmp_path)
    path = tmp_path / 'resume_last.pt'
    resume.save_resume_snapshot(trainer, path, {})
    trainer.best.write_bytes(b'interrupted native checkpoint write')
    best = resume.load_resume_snapshot(path)['four_class_resume']['best_checkpoint']
    recovered = tmp_path / 'recovered_best.pt'
    torch.save(best, recovered)
    checkpoint = torch.load(recovered, map_location='cpu', weights_only=False)
    assert isinstance(checkpoint['ema'], torch.nn.Linear)
    assert checkpoint['train_metrics']['fitness'] == .25
    assert checkpoint['optimizer'] is None


def test_rejects_snapshot_before_best_checkpoint_is_written(tmp_path):
    trainer = toy_trainer(tmp_path)
    trainer.best.unlink()
    with pytest.raises(ValueError, match='best checkpoint was written'):
        resume.save_resume_snapshot(trainer, tmp_path / 'resume_last.pt', {})

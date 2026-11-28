"""Atomic, trusted-local snapshots of completed detector training epochs.

Native Ultralytics finalization strips optimizer state from ``last.pt``. These
separate snapshots preserve the live FP32 model, optimizer, EMA, schedules and
the selected best inference checkpoint from the same completed epoch boundary.
Only call ``save_resume_snapshot`` after a completed native epoch was saved.
Loading uses pickle and is deliberately restricted to trusted local artifacts.
RNG state is recorded as evidence; dataloader workers prevent a bitwise promise.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from ultralytics.utils.torch_utils import unwrap_model


SCHEMA_VERSION = 1


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _receipt_path(path):
    return Path(path).with_suffix(Path(path).suffix + '.sha256.json')


def _atomic_json(path, value):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _cpu_copy(value):
    """Detach optimizer tensors without mutating live state or losing FP32 moments."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(device='cpu')
        if tensor.is_floating_point():
            tensor = tensor.float()
        return tensor.clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return deepcopy(value)


def _model_snapshot(model):
    model = unwrap_model(model)
    criterion = getattr(model, 'criterion', None)
    memo = {id(criterion): None} if criterion is not None else None
    result = deepcopy(model, memo).cpu().float()
    if hasattr(result, 'criterion'):
        result.criterion = None
    return result


def _validate_checkpoint(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError('Resume snapshot must contain a checkpoint dictionary')
    state = checkpoint.get('four_class_resume')
    if not isinstance(state, dict) or state.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported four-class resume snapshot schema')
    if not isinstance(state.get('metadata'), dict):
        raise ValueError('Resume snapshot requires metadata')
    epoch = checkpoint.get('epoch')
    if type(epoch) is not int or epoch < 0:
        raise ValueError('Resume snapshot requires a completed epoch; stripped checkpoints cannot resume')
    optimizer = checkpoint.get('optimizer')
    if (not isinstance(optimizer, dict) or not isinstance(optimizer.get('state'), dict)
            or not isinstance(optimizer.get('param_groups'), list) or not optimizer['param_groups']):
        raise ValueError('Resume snapshot requires full optimizer state')
    if not isinstance(checkpoint.get('model'), torch.nn.Module):
        raise ValueError('Resume snapshot requires the live training model')
    if not isinstance(checkpoint.get('ema'), torch.nn.Module):
        raise ValueError('Resume snapshot requires an EMA model')
    if not isinstance(checkpoint.get('train_args'), dict):
        raise ValueError('Resume snapshot requires training arguments')
    if not isinstance(state.get('scheduler_state_dict'), dict):
        raise ValueError('Resume snapshot requires scheduler state')
    if not isinstance(state.get('stopper_state'), dict):
        raise ValueError('Resume snapshot requires early-stopper state')
    if not isinstance(state.get('criterion_state'), dict):
        raise ValueError('Resume snapshot requires criterion schedule state')
    best = state.get('best_checkpoint')
    if (not isinstance(best, dict)
            or not any(isinstance(best.get(key), torch.nn.Module) for key in ('model', 'ema'))):
        raise ValueError('Resume snapshot requires the selected best checkpoint model')
    if best.get('optimizer') is not None or best.get('scaler') is not None:
        raise ValueError('Embedded best checkpoint must omit optimizer and scaler state')
    return checkpoint


def save_resume_snapshot(trainer, path, metadata):
    """Save a complete epoch atomically and return its SHA256 receipt.

    The receipt is published first and recognizes the prior hash as well. A
    process interruption between the receipt and checkpoint replacements thus
    leaves the previous completed epoch verifiable instead of a mismatched pair.
    """
    path = Path(path).resolve()
    native = Path(trainer.last).resolve()
    if path == native or path == Path(trainer.best).resolve():
        raise ValueError('Resume snapshot must have a separate path from native last/best checkpoints')
    checkpoint = torch.load(native, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get('epoch') != trainer.epoch:
        raise ValueError('Save a resume snapshot only after the completed native epoch was written')
    best_path = Path(trainer.best).resolve()
    if not best_path.is_file():
        raise ValueError('Save a resume snapshot only after the selected best checkpoint was written')
    best_checkpoint = torch.load(best_path, map_location='cpu', weights_only=False)
    if not isinstance(best_checkpoint, dict):
        raise ValueError('Selected best checkpoint must contain a checkpoint dictionary')
    best_checkpoint.update(optimizer=None, scaler=None)
    model = unwrap_model(trainer.model)
    criterion = getattr(model, 'criterion', None)
    criterion_state = {key: deepcopy(getattr(criterion, key))
                       for key in ('updates', 'o2m', 'o2o', 'o2m_copy', 'final_o2m', 'total')
                       if hasattr(criterion, key)}
    rng_state = {'python': random.getstate(), 'numpy': np.random.get_state(),
                 'torch_cpu': torch.get_rng_state()}
    # is_initialized is a status query; it does not initialize a CUDA context.
    if torch.cuda.is_initialized():
        rng_state['torch_cuda'] = torch.cuda.get_rng_state_all()
    checkpoint.update(model=_model_snapshot(model), ema=_model_snapshot(trainer.ema.ema),
                      optimizer=_cpu_copy(trainer.optimizer.state_dict()),
                      scaler=_cpu_copy(trainer.scaler.state_dict()),
                      updates=trainer.ema.updates, train_args=deepcopy(vars(trainer.args)),
                      best_fitness=trainer.best_fitness,
                      four_class_resume={
                          'schema_version': SCHEMA_VERSION, 'metadata': deepcopy(dict(metadata)),
                          'scheduler_state_dict': _cpu_copy(trainer.scheduler.state_dict()),
                          'stopper_state': deepcopy(vars(trainer.stopper)),
                          'criterion_state': criterion_state, 'rng_state': rng_state,
                          'optimizer_group_names': [group.get('group_name') for group in trainer.optimizer.param_groups],
                          'best_checkpoint': best_checkpoint,
                      })
    _validate_checkpoint(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    prior_hash = None
    if path.exists():
        # Do not bless arbitrary or already-corrupted files as the prior epoch.
        load_resume_snapshot(path)
        prior_hash = _sha256(path)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        receipt = {'schema_version': SCHEMA_VERSION, 'sha256': _sha256(temporary),
                   'previous_sha256': prior_hash, 'epoch': trainer.epoch,
                   'epochs_completed': trainer.epoch + 1, 'checkpoint': str(path)}
        _atomic_json(_receipt_path(path), receipt)
        os.replace(temporary, path)
        return receipt
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_resume_snapshot(path):
    """Verify and load a trusted-local resumable checkpoint on CPU."""
    path = Path(path).resolve()
    try:
        receipt = json.loads(_receipt_path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError('Resume snapshot requires a valid SHA256 receipt') from error
    if not isinstance(receipt, dict) or receipt.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported resume SHA256 receipt schema')
    accepted = {digest for digest in (receipt.get('sha256'), receipt.get('previous_sha256'))
                if isinstance(digest, str) and len(digest) == 64}
    if _sha256(path) not in accepted:
        raise ValueError('Resume snapshot SHA256 does not match its receipt')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    return _validate_checkpoint(checkpoint)

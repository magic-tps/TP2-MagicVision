"""Anchor a fresh detector run to its already-verified initial checkpoint.

The caller owns checkpoint provenance and dataset verification. This helper
uses the trainer's own coverage validator before the first optimizer update;
it neither starts training nor changes the optimizer or loss schedule.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch
from ultralytics.utils.torch_utils import unwrap_model

from training.four_class_detector_model import attach_coverage_loss, sha256


_MISSING = object()


def _restore_attribute(owner, name, value):
    if value is _MISSING:
        if hasattr(owner, name):
            delattr(owner, name)
    else:
        setattr(owner, name, value)


def _atomic_json(path, value):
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


def _atomic_checkpoint_copy(source, destination, expected_sha256):
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name + '.', suffix='.tmp', dir=destination.parent)
    try:
        with os.fdopen(descriptor, 'wb') as target_stream, source.open('rb') as source_stream:
            shutil.copyfileobj(source_stream, target_stream)
            target_stream.flush()
            os.fsync(target_stream.fileno())
        if sha256(temporary) != expected_sha256 or sha256(source) != expected_sha256:
            raise ValueError('The initial checkpoint changed during baseline validation')
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def initialize_baseline_anchor(trainer, initial_weights, output):
    """Validate and retain epoch zero using the native training-validation path.

    Call only at ``on_pretrain_routine_end`` for a fresh, verified run. Epoch
    zero is a selection candidate, not a completed training-history entry.
    A validator failure or non-finite result cannot replace the best file or
    change the trainer's selected fitness/early-stopper state.
    """
    if getattr(trainer, 'resume', False) or getattr(trainer, 'start_epoch', 0) != 0:
        raise ValueError('The baseline anchor is only initialized before a fresh run')
    source = Path(initial_weights).resolve(strict=True)
    destination = Path(trainer.best).resolve()
    if source == destination:
        raise ValueError('The baseline best checkpoint must be separate from its initial source')
    source_sha256 = sha256(source)
    validator = trainer.validator
    ema_model = unwrap_model(trainer.ema.ema)
    criterion = getattr(ema_model, 'criterion', None)
    if criterion is None:
        criterion = attach_coverage_loss(ema_model)
    # reg_max=1 detectors expose l1_loss, while DFL detectors expose dfl_loss.
    # Read the actual criterion instead of assuming either architecture.
    loss_names = tuple(criterion.one2one.loss_names)
    if not loss_names or len(set(loss_names)) != len(loss_names):
        raise ValueError('The native coverage criterion must expose distinct loss names')

    previous_epoch = getattr(trainer, 'epoch', _MISSING)
    previous_loss_items = getattr(trainer, 'loss_items', _MISSING)
    previous_callbacks = getattr(validator, 'callbacks', _MISSING)
    previous_plots = getattr(validator.args, 'plots', _MISSING)
    previous_quantize = getattr(validator.args, 'quantize', _MISSING)
    previous_modes = [(module, module.training) for module in ema_model.modules()]
    try:
        trainer.epoch = -1
        trainer.loss_items = {name: torch.zeros((), device=trainer.device) for name in loss_names}
        validator.callbacks = {}
        validator.args.plots = False
        # Calling trainer.validate() here would evaluate its loss fallback
        # before a training loss exists. The validator itself needs no update.
        values = validator(trainer)
        if not isinstance(values, dict) or 'fitness' not in values:
            raise ValueError('Baseline validation did not return a native fitness value')
        metrics = {str(key): float(value) for key, value in values.items()}
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError('Baseline validation metrics and fitness must be finite')
    finally:
        _restore_attribute(trainer, 'epoch', previous_epoch)
        _restore_attribute(trainer, 'loss_items', previous_loss_items)
        _restore_attribute(validator, 'callbacks', previous_callbacks)
        _restore_attribute(validator.args, 'plots', previous_plots)
        _restore_attribute(validator.args, 'quantize', previous_quantize)
        # Preserve mixed training/eval modes, including individually frozen BN.
        for module, training in previous_modes:
            module.training = training

    result = {'schema_version': 1, 'epoch': 0, 'fitness': metrics['fitness'], 'metrics': metrics,
              'initial_checkpoint': str(source), 'initial_checkpoint_sha256': source_sha256,
              'training_started': False,
              'selection_scope': 'same native covered-validation metric as trained epochs'}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _atomic_checkpoint_copy(source, destination, source_sha256)
    _atomic_json(output / 'initial_validation.json', result)
    trainer.best_fitness = result['fitness']
    trainer.stopper.best_fitness = result['fitness']
    trainer.stopper.best_epoch = 0
    trainer.stopper.possible_stop = False
    return result

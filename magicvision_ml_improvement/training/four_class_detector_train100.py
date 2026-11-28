"""User-run long fine-tuning of the verified four-class detector.

No training starts on import, --help, or check. The default is a NEW run of
100 complete epochs from the selected four-class checkpoint, without early stopping.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import unwrap_model

from training.four_class_detector_model import (
    NAMES, SOURCE_CLASS_IDS, SOURCE_SHA256, classifier_layers,
    attach_coverage_loss, sha256,
)
from training.four_class_detector_train import FourClassDetectorTrainer, verify_detection_data, save_json
from training.four_class_resume import load_resume_snapshot, save_resume_snapshot

PROFILE = 'priority4_long100_v1'
DEFAULT_WEIGHTS = ROOT / 'models/priority4_detector_m_v1/best.pt'
INITIAL_SHA256 = 'cd73ce1620605d80aabae0ef74ac138118554089496a7c2329a37a4faed0affe'
DEFAULT_DATA = ROOT / 'datasets/verified_detection4_v1/dataset.yaml'
SUPPORTED_ULTRALYTICS = '8.4.159'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_four_class_model(model):
    if (getattr(model, 'nc', None) != 4 or model.model[-1].nc != 4
            or model.yaml.get('nc') != 4 or list(model.names.values()) != list(NAMES)
            or any(layer.out_channels != 4 for layer in classifier_layers(model).values())):
        raise ValueError('Se requiere el detector real de cuatro clases y sus seis clasificadores finales')
    provenance = getattr(model, 'four_class_detector_metadata', {})
    if (provenance.get('source_sha256') != SOURCE_SHA256
            or provenance.get('source_class_ids') != list(SOURCE_CLASS_IDS)):
        raise ValueError('El detector no conserva la procedencia del modelo original verificado')
    model.model[-1].end2end = True
    model.model[-1].max_det = 300
    return model


def check_runtime():
    if ultralytics.__version__ != SUPPORTED_ULTRALYTICS:
        raise RuntimeError('Este entrenador requiere ultralytics==' + SUPPORTED_ULTRALYTICS
                           + '; usa el Python de .venv_depth_cu118 del proyecto')


def validate_options(args):
    if not 1 <= args.epochs <= 1000:
        raise ValueError('--epochs debe estar entre1 y1000; el valor recomendado es100')
    if args.patience < 0 or args.batch < 1 or args.workers < 0:
        raise ValueError('Paciencia>=0, batch>=1 y workers>=0 son obligatorios')
    if not math.isfinite(args.lr) or not 0 < args.lr <= .001:
        raise ValueError('LR debe estar entre0 y0.001; el recomendado es0.00005')
    if not str(args.device).isdigit():
        raise ValueError('Usa una sola GPU CUDA, por ejemplo --device 0')
    for name, default, low, high in (
            ('lrf', .05, 0., 1.), ('warmup_epochs', 2., 0., float(args.epochs)),
            ('weight_decay', 1e-4, 0., .01), ('hsv_s', .20, 0., 1.), ('hsv_v', .20, 0., 1.)):
        value = getattr(args, name, default)
        if not math.isfinite(value) or not low <= value <= high or (name == 'lrf' and value == 0):
            raise ValueError('Hiperparametro fuera de rango: ' + name)


def load_initial_model(weights):
    weights = Path(weights).resolve(strict=True)
    if sha256(weights) != INITIAL_SHA256:
        raise ValueError('El punto inicial debe ser el best.pt de cuatro clases ya verificado (SHA cd73ce16...)')
    model = validate_four_class_model(YOLO(str(weights), task='detect').model).cpu().float()
    model.criterion = None
    return model


def check(args):
    check_runtime()
    root, rows, prep, _coverage = verify_detection_data(args.data)
    model = load_initial_model(args.weights).eval()
    torch.set_num_threads(2)
    with torch.inference_mode():
        value = model(torch.zeros(1, 3, 128, 128))
        value = value[0] if isinstance(value, tuple) else value
    if tuple(value.shape) != (1, 300, 6):
        raise ValueError('El modelo no cumple el contrato de deteccion de la app')
    plan = parser().parse_args(['train'])
    defaults = make_arguments(plan, ROOT / 'training/runs/not_started', plan.weights)
    result = {'state': 'checked', 'training_started': False, 'python': sys.executable,
              'torch': str(torch.__version__), 'ultralytics': ultralytics.__version__,
              'cuda_available': torch.cuda.is_available(), 'initial_weights': str(Path(args.weights).resolve()),
              'initial_sha256': INITIAL_SHA256, 'class_names': list(NAMES), 'output_classes': 4,
              'data': str(root), 'data_manifest_sha256': prep['manifest_sha256'],
              'images_by_split': prep['images_by_split'], 'statistics': prep['statistics'],
              'cpu_smoke_output': list(value.shape),
              'training_defaults': {key: defaults[key] for key in (
                  'epochs', 'patience', 'lr0', 'lrf', 'warmup_epochs', 'warmup_bias_lr',
                  'weight_decay', 'hsv_h', 'hsv_s', 'hsv_v', 'freeze', 'batch', 'imgsz')},
              'initial_model_is_selection_candidate': True}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


class LongFourClassDetectorTrainer(FourClassDetectorTrainer):
    """Keep partial-class supervision and restore full state on interruption."""
    run_output = None
    snapshot_metadata = None
    in_final_validation = False
    resume_extra = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        if isinstance(weights, torch.nn.Module):
            model = validate_four_class_model(weights).cpu().float()
        else:
            model = load_initial_model(self.args.model)
        model.criterion = None
        return model

    def setup_model(self):
        if self.resume:
            checkpoint = load_resume_snapshot(self.args.resume)
            self.model = validate_four_class_model(checkpoint['model']).cpu().float()
            self.model.criterion = None
            return checkpoint
        return super().setup_model()

    def resume_training(self, checkpoint):
        super().resume_training(checkpoint)
        if self.resume and checkpoint is not None:
            # Native YOLO resets the criterion to ordinary BCE on resume. That
            # would silently make unannotated classes false negatives.
            criterion = attach_coverage_loss(unwrap_model(self.model))
            self.resume_extra = checkpoint['four_class_resume']
            for name, value in self.resume_extra['criterion_state'].items():
                setattr(criterion, name, deepcopy(value))
            self.stopper.__dict__.update(deepcopy(self.resume_extra['stopper_state']))

    def restore_schedules_and_rng(self):
        if not self.resume_extra:
            return
        # _setup_train assigns last_epoch after resume_training; restore here,
        # at on_pretrain_routine_end, so the next epoch advances exactly once.
        self.scheduler.load_state_dict(self.resume_extra['scheduler_state_dict'])
        rng = self.resume_extra['rng_state']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch_cpu'])
        if rng.get('torch_cuda') and torch.cuda.is_initialized():
            if len(rng['torch_cuda']) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(rng['torch_cuda'])

    def final_eval(self):
        self.in_final_validation = True
        try:
            return super().final_eval()
        finally:
            self.in_final_validation = False


class _Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log
    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)
    def flush(self):
        self.console.flush()
        self.log.flush()
    def isatty(self):
        return False
    def __getattr__(self, name):
        return getattr(self.console, name)
    @property
    def encoding(self):
        return getattr(self.console, 'encoding', 'utf-8')


@contextmanager
def console_log(output):
    previous = sys.stdout, sys.stderr
    with (output / 'console.log').open('a', encoding='utf-8', buffering=1) as log:
        handler = logging.StreamHandler(log)
        LOGGER.addHandler(handler)
        sys.stdout, sys.stderr = _Tee(previous[0], log), _Tee(previous[1], log)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = previous
            LOGGER.removeHandler(handler)


def unique_output():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return ROOT / 'training/runs' / ('priority4_detector100_' + stamp + '_' + uuid.uuid4().hex[:8])


def make_arguments(args, output, weights, resume=False):
    return dict(model=str(weights), data=str(args.data.resolve()), epochs=args.epochs,
        patience=args.patience, imgsz=640, batch=args.batch, nbs=args.batch,
        device=args.device, workers=args.workers, optimizer='AdamW', lr0=args.lr,
        lrf=getattr(args, 'lrf', .05), momentum=.9,
        weight_decay=getattr(args, 'weight_decay', 1e-4),
        warmup_epochs=getattr(args, 'warmup_epochs', 2.), warmup_bias_lr=0.,
        cos_lr=True, amp=True, freeze=10, cls_pw=0., seed=args.seed,
        deterministic=False, cache=False, channels_last=False, compile=False,
        end2end=True, nms=False, single_cls=False, classes=None,
        mosaic=0., mixup=0., cutmix=0., copy_paste=0., close_mosaic=0,
        degrees=0., translate=.03, scale=.15, shear=0., perspective=0.,
        fliplr=.5, flipud=0., hsv_h=.01,
        hsv_s=getattr(args, 'hsv_s', .20), hsv_v=getattr(args, 'hsv_v', .20),
        project=str(output), name='fit', save_dir=str(output / 'fit'),
        exist_ok=bool(resume), save=True, save_period=10, plots=True, val=True,
        conf=.001, max_det=300, split='val', resume=str(weights) if resume else False)


def _validate_snapshot_binding(output, protocol, checkpoint):
    metadata = checkpoint['four_class_resume']['metadata']
    if (protocol.get('profile') != PROFILE or metadata.get('profile') != PROFILE
            or metadata.get('run_output') != str(output)
            or metadata.get('protocol_sha256') != sha256(output / 'protocol.json')
            or metadata.get('data_manifest_sha256') != protocol['data_manifest_sha256']
            or metadata.get('initial_checkpoint_sha256') != INITIAL_SHA256):
        raise ValueError('El snapshot no corresponde a esta corrida, datos o protocolo')
    if protocol.get('initial_anchor_policy'):
        anchor = output / 'initial_validation.json'
        if not anchor.is_file() or sha256(anchor) != metadata.get('initial_validation_sha256'):
            raise ValueError('Cambio o falta la validacion del modelo inicial')


def _restore_native_checkpoints(output, checkpoint):
    """Restore one coherent completed epoch, including best, after interruption."""
    best = checkpoint['four_class_resume']['best_checkpoint']
    validate_four_class_model(best.get('ema') or best.get('model'))
    last = {key: value for key, value in checkpoint.items() if key != 'four_class_resume'}
    directory = output / 'fit/weights'
    directory.mkdir(parents=True, exist_ok=True)
    for filename, value in (('best.pt', best), ('last.pt', last)):
        temporary = directory / (filename + '.recover.tmp')
        torch.save(value, temporary)
        os.replace(temporary, directory / filename)


def _write_training_result(output, protocol, history):
    maximum = protocol['max_epochs']
    completed = len(history)
    if not completed or [row['epoch'] for row in history] != list(range(1, completed + 1)) or completed > maximum:
        raise RuntimeError('Conteo de epocas completadas inconsistente')
    if protocol['patience'] == 0 and completed != maximum:
        raise RuntimeError('La corrida sin parada temprana no completo todas las epocas solicitadas')
    # Native save_model writes best again on ties, so identify the last tied epoch.
    best_row = max(history, key=lambda row: (row['fitness'], row['epoch']))
    best, last = output / 'fit/weights/best.pt', output / 'fit/weights/last.pt'
    initial = None
    anchor = output / 'initial_validation.json'
    if anchor.is_file():
        initial = read_json(anchor)
        if (initial.get('initial_checkpoint_sha256') != protocol.get('initial_checkpoint_sha256')
                or not math.isfinite(initial['fitness'])):
            raise ValueError('La referencia inicial no coincide con el protocolo')
    elif protocol.get('initial_anchor_policy'):
        raise ValueError('Falta la validacion inicial de la corrida')
    initial_wins = initial is not None and initial['fitness'] >= best_row['fitness']
    if initial_wins:
        source = Path(protocol['initial_checkpoint'])
        if sha256(source) != protocol['initial_checkpoint_sha256']:
            raise ValueError('Cambio el checkpoint inicial que debe conservarse')
        temporary = best.with_suffix('.initial.tmp')
        shutil.copyfile(source, temporary)
        os.replace(temporary, best)
    result = {'state': 'completed', 'profile': PROFILE, 'epochs_completed': completed,
        'requested_epochs': maximum, 'patience': protocol['patience'],
        'stop_reason': 'maximum_epochs' if completed == maximum else 'early_stopping',
        'best_epoch': 0 if initial_wins else best_row['epoch'],
        'selected_checkpoint_is_initial': initial_wins,
        'initial_validation_fitness': initial['fitness'] if initial else None,
        'best_new_epoch': best_row['epoch'], 'best_new_epoch_fitness': best_row['fitness'],
        'class_names': list(NAMES), 'class_count': 4,
        'best_checkpoint': str(best), 'best_checkpoint_sha256': sha256(best),
        'last_checkpoint': str(last), 'last_checkpoint_sha256': sha256(last),
        'initial_checkpoint_sha256': INITIAL_SHA256, 'source_sha256': SOURCE_SHA256,
        'data_manifest_sha256': protocol['data_manifest_sha256'],
        'protocol_sha256': sha256(output / 'protocol.json'),
        'resume_checkpoint': str(output / 'resume/last.pt'), 'test_used': False,
        'android_integrated': False}
    save_json(output / 'result.json', result)
    return result


def recover_finished_training(output):
    """A stop during final validation must not require training an extra epoch."""
    if (output / 'result.json').exists() or not (output / 'resume/last.pt').exists():
        return False
    protocol = read_json(output / 'protocol.json')
    checkpoint = load_resume_snapshot(output / 'resume/last.pt')
    _validate_snapshot_binding(output, protocol, checkpoint)
    completed = checkpoint['epoch'] + 1
    stopper = checkpoint['four_class_resume']['stopper_state']
    exhausted = (protocol['patience'] > 0
                 and completed - stopper['best_epoch'] >= protocol['patience'])
    if completed < protocol['max_epochs'] and not exhausted:
        return False
    data = Path(protocol['options']['data'])
    if sha256(data.parent / 'manifest.jsonl') != protocol['data_manifest_sha256']:
        raise ValueError('Cambio el manifiesto; no se reconstruye el cierre')
    history = [row for row in read_json(output / 'history.json') if row['epoch'] <= completed]
    if len(history) != completed:
        raise ValueError('El historial no coincide con la ultima epoca del snapshot')
    _restore_native_checkpoints(output, checkpoint)
    result = _write_training_result(output, protocol, history)
    save_json(output / 'status.json', result)
    print('El entrenamiento ya habia terminado; se recupero el cierre desde el snapshot.', flush=True)
    return True


def verify_resume(output, args):
    if (output / 'result.json').exists():
        raise ValueError('Esta corrida ya termino; usa finish para exportar, no resume')
    protocol = read_json(output / 'protocol.json')
    snapshot = output / 'resume/last.pt'
    checkpoint = load_resume_snapshot(snapshot)
    _validate_snapshot_binding(output, protocol, checkpoint)
    if checkpoint['epoch'] + 1 >= protocol['max_epochs']:
        raise ValueError('Ya se completo el horizonte; no hay epocas pendientes')
    training = argparse.Namespace(**protocol['options'])
    training.data = Path(training.data)
    # Same optimization horizon and batch normalization/coverage protocol.
    # Workers/device may change without inventing a different training plan.
    training.batch = int(checkpoint['train_args']['batch'])
    training.device = args.device if args.device is not None else training.device
    training.workers = args.workers if args.workers is not None else training.workers
    if args.batch is not None and args.batch != training.batch:
        raise ValueError('Para conservar el optimizador, reanuda con el batch original; no pases --batch distinto')
    return protocol, checkpoint, training


def run_training(args, resume=False):
    check_runtime()
    output = Path(args.output).resolve() if args.output else unique_output().resolve()
    if resume:
        if recover_finished_training(output):
            if not args.skip_postprocess:
                with console_log(output):
                    return finish(output, device=args.device)
            return read_json(output / 'result.json')
        protocol, checkpoint, settings = verify_resume(output, args)
        settings.skip_postprocess = args.skip_postprocess
        weights = output / 'resume/last.pt'
    else:
        validate_options(args)
        if output.exists():
            raise FileExistsError('No se sobrescriben corridas: ' + str(output))
        settings, weights, checkpoint = args, Path(args.weights).resolve(strict=True), None
    validate_options(settings)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no esta disponible. Usa ../.venv_depth_cu118/Scripts/python.exe')
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with console_log(output):
        print('\nCarpeta de esta corrida: ' + str(output), flush=True)
        stopping = 'desactivada' if settings.patience == 0 else str(settings.patience) + ' epocas sin mejora'
        print(f'Solo4 clases. {settings.epochs} epocas solicitadas; parada temprana: {stopping}.\n', flush=True)
        try:
            save_json(output / 'status.json', {'state': 'verifying_data', 'profile': PROFILE,
                                              'resume': resume, 'training_started': False})
            data_root, rows, prep, _coverage = verify_detection_data(settings.data)
            if resume:
                if prep['manifest_sha256'] != protocol['data_manifest_sha256']:
                    raise ValueError('Los datos cambiaron desde la corrida original')
                _restore_native_checkpoints(output, checkpoint)
            else:
                load_initial_model(weights)
                options = {key: value for key, value in vars(settings).items() if key not in ('command', 'output', 'weights')}
                options['data'] = str(settings.data.resolve())
                protocol = {'profile': PROFILE, 'schema_version': 1,
                    'tuning_revision': 'complete100_conservative_v2',
                    'completion_policy': 'full_horizon' if settings.patience == 0 else 'explicit_early_stopping',
                    'initial_anchor_policy': 'Same native covered validation before epoch1; initial checkpoint wins ties',
                    'created_utc': datetime.now(timezone.utc).isoformat(), 'class_names': list(NAMES),
                    'class_count': 4, 'source22_sha256': SOURCE_SHA256,
                    'initial_checkpoint': str(weights), 'initial_checkpoint_sha256': INITIAL_SHA256,
                    'initial_checkpoint_previous_epochs': 12, 'optimizer_start': 'new AdamW; warm start, not old-run resume',
                    'max_epochs': settings.epochs, 'patience': settings.patience,
                    'data_manifest_sha256': prep['manifest_sha256'], 'dataset_preparation': prep,
                    'options': options, 'python': sys.executable,
                    'torch': str(torch.__version__), 'ultralytics': ultralytics.__version__,
                    'classifier_lr': settings.lr, 'neck_box_lr': settings.lr / 10,
                    'freeze_before': 10, 'batch_norm_statistics': 'frozen',
                    'supervision': 'Original human GT, explicit per-image class coverage; unknown negatives ignored',
                    'selection': 'Maximum four-class covered-validation AP50-95 including initial epoch0; not final epoch',
                    'warmup_epochs': settings.warmup_epochs, 'cosine_final_lr_ratio': settings.lrf,
                    'weight_decay': settings.weight_decay, 'hsv_s': settings.hsv_s, 'hsv_v': settings.hsv_v,
                    'test_used': False, 'android_automatic_deployment': False}
                save_json(output / 'protocol.json', protocol)
            protocol_sha = sha256(output / 'protocol.json')
            metadata = {'profile': PROFILE, 'run_output': str(output), 'protocol_sha256': protocol_sha,
                        'data_manifest_sha256': prep['manifest_sha256'],
                        'initial_checkpoint_sha256': INITIAL_SHA256, 'class_names': list(NAMES)}
            history = read_json(output / 'history.json') if (output / 'history.json').exists() else []
            if resume:
                completed = checkpoint['epoch'] + 1
                history = [row for row in history if row['epoch'] <= completed]
                save_json(output / 'history.json', history)
            started = time.perf_counter()
            last_batch_update = [0.]

            def record_epoch(trainer):
                network = validate_four_class_model(unwrap_model(trainer.model))
                if trainer.in_final_validation:
                    save_json(output / 'final_native_validation.json', {
                        'scope': 'Best checkpoint validation only; not an additional trained epoch',
                        'metrics': {key: float(value) for key, value in trainer.metrics.items()}})
                    return
                number = trainer.epoch + 1
                row = {'epoch': number, 'metrics': {key: float(value) for key, value in trainer.metrics.items()},
                       'fitness': float(trainer.fitness), 'best_fitness': float(trainer.best_fitness),
                       'learning_rates': [float(group['lr']) for group in trainer.optimizer.param_groups],
                       'elapsed_this_session_seconds': time.perf_counter() - started}
                if history and history[-1]['epoch'] == number:
                    history[-1] = row
                else:
                    history.append(row)
                save_json(output / 'history.json', history)
                save_json(output / 'status.json', {'state': 'training', 'epochs_completed': number,
                    'max_epochs': settings.epochs, 'patience': settings.patience,
                    'best_fitness': float(trainer.best_fitness), 'metrics': row['metrics']})

            def save_epoch(trainer):
                record_epoch(trainer)
                save_resume_snapshot(trainer, output / 'resume/last.pt', metadata)

            def batch_progress(trainer):
                now = time.perf_counter()
                if now - last_batch_update[0] < 20:
                    return
                last_batch_update[0] = now
                save_json(output / 'status.json', {'state': 'training', 'epoch': trainer.epoch + 1,
                    'epochs_completed': len(history), 'max_epochs': settings.epochs,
                    'best_fitness': float(trainer.best_fitness) if trainer.best_fitness is not None else None})

            wrapper = YOLO(str(weights), task='detect')

            def prepare_training(trainer):
                trainer.restore_schedules_and_rng()
                if not resume:
                    from training.four_class_baseline import initialize_baseline_anchor
                    baseline = initialize_baseline_anchor(trainer, weights, output)
                    if baseline['initial_checkpoint_sha256'] != INITIAL_SHA256:
                        raise ValueError('Cambio el checkpoint inicial antes de entrenar')
                    metadata['initial_validation_sha256'] = sha256(output / 'initial_validation.json')
                    print('Referencia inicial (epoca0): %.5f' % baseline['fitness'], flush=True)
                else:
                    metadata['initial_validation_sha256'] = checkpoint['four_class_resume']['metadata'].get('initial_validation_sha256')

            wrapper.add_callback('on_pretrain_routine_end', prepare_training)
            wrapper.add_callback('on_model_save', save_epoch)
            wrapper.add_callback('on_fit_epoch_end', record_epoch)
            wrapper.add_callback('on_train_batch_end', batch_progress)
            arguments = make_arguments(settings, output, weights, resume)
            print('Clasificadores LR=%g; cuello/cajas LR=%g; paciencia=%d; maximo=%d' % (
                settings.lr, settings.lr / 10, settings.patience, settings.epochs), flush=True)
            wrapper.train(trainer=LongFourClassDetectorTrainer, **arguments)
            if sha256(data_root / 'manifest.jsonl') != protocol['data_manifest_sha256']:
                raise ValueError('Cambio el manifiesto de datos durante el entrenamiento')
            if sha256(protocol['initial_checkpoint']) != INITIAL_SHA256:
                raise ValueError('Cambio el checkpoint inicial conservado')
            result = _write_training_result(output, protocol, history)
            save_json(output / 'status.json', result)
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        except KeyboardInterrupt:
            save_json(output / 'status.json', {'state': 'interrupted',
                'resume_checkpoint': str(output / 'resume/last.pt'),
                'note': 'Se conserva la ultima epoca completa, no el lote parcial'})
            print('\nInterrumpido. Reanuda esta carpeta: ' + str(output), flush=True)
            raise
        except BaseException as error:
            save_json(output / 'status.json', {'state': 'failed', 'error': str(error),
                'resume_checkpoint': str(output / 'resume/last.pt')})
            (output / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
            raise
        if not settings.skip_postprocess:
            return finish(output)
        return result


def _postprocess_directory(output, name, final_file, checkpoint_sha, manifest_sha):
    path = output / name
    candidates = [path, *sorted(output.glob(name + '_retry_*'), reverse=True)]
    for candidate in candidates:
        try:
            result = read_json(candidate / final_file)
            key = 'checkpoint_sha256' if name == 'export' else 'trained4_sha256'
            if result.get(key) != checkpoint_sha or result.get('data_manifest_sha256') != manifest_sha:
                continue
            if name == 'export':
                onnx = Path(result['onnx']).resolve(strict=True)
                if (not result.get('parity_passed') or not onnx.is_relative_to(candidate.resolve())
                        or sha256(onnx) != result['onnx_sha256']):
                    continue
            elif result.get('state') != 'completed':
                continue
            return candidate, result
        except (OSError, ValueError, KeyError, TypeError):
            # Keep incomplete/truncated reports for inspection; do not let one
            # failed export prevent a later valid retry from being reused.
            continue
    if not path.exists():
        return path, None
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
    return output / (name + '_retry_' + stamp), None


def finish(output, device=None):
    """Finish/retry validation and CPU export after a completed user-run fit."""
    from scripts.four_class_detector_finalize import finalize
    from scripts.four_class_detector_export import export
    output = Path(output).resolve(strict=True)
    recover_finished_training(output)
    result, protocol = read_json(output / 'result.json'), read_json(output / 'protocol.json')
    if (result.get('state') != 'completed' or protocol.get('profile') != PROFILE
            or sha256(output / 'protocol.json') != result.get('protocol_sha256')):
        raise ValueError('finish requiere una corrida100 completada')
    weights = Path(result['best_checkpoint'])
    if sha256(weights) != result['best_checkpoint_sha256']:
        raise ValueError('Cambio el checkpoint seleccionado')
    data = Path(protocol['options']['data'])
    if sha256(data.parent / 'manifest.jsonl') != result['data_manifest_sha256']:
        raise ValueError('Cambio el manifiesto de datos despues del entrenamiento')
    selected_device = device or str(protocol['options']['device'])
    selected_device = 'cuda:' + selected_device if selected_device.isdigit() else selected_device
    try:
        save_json(output / 'status.json', {'state': 'evaluating', 'training_completed': True})
        evaluation_path, evaluation = _postprocess_directory(output, 'evaluation', 'summary.json',
            result['best_checkpoint_sha256'], result['data_manifest_sha256'])
        if evaluation is None:
            evaluation = finalize(weights, data, evaluation_path, device=selected_device, batch=4)
        save_json(output / 'status.json', {'state': 'exporting_cpu', 'training_completed': True})
        export_path, exported = _postprocess_directory(output, 'export', 'export_report.json',
            result['best_checkpoint_sha256'], result['data_manifest_sha256'])
        if exported is None:
            exported = export(weights, data, export_path,
                baseline_onnx=ROOT.parent / '01_app_magicvision_final/app_flutter_magicvision/assets/models/best.onnx')
        previous = read_json(ROOT / 'reports/four_class_detector_m_v1/summary.json')
        if (previous['trained4_sha256'] != INITIAL_SHA256
                or previous['data_manifest_sha256'] != result['data_manifest_sha256']
                or previous['frozen_thresholds']['paired_validation_signature']
                   != evaluation['frozen_thresholds']['paired_validation_signature']):
            raise ValueError('La referencia12 no corresponde a los mismos datos y pesos iniciales')
        before = previous['raw']['trained4']
        after = evaluation['raw']['trained4']
        comparison = {'previous12_map50_95': before['map50_95_over_four_classes'],
                      'new_map50_95': after['map50_95_over_four_classes'],
                      'change': after['map50_95_over_four_classes'] - before['map50_95_over_four_classes'],
                      'classes': {name: {'previous12': before['classes'][name], 'new': after['classes'][name]}
                                  for name in NAMES},
                      'validation_only': True, 'automatic_promotion': False}
        save_json(output / 'compare_to_previous12.json', comparison)
        per_class = '\n'.join(
            f"{name}: AP50-95 anterior={100*before['classes'][name]['ap50_95']:.2f}% "
            + f"nuevo={100*after['classes'][name]['ap50_95']:.2f}%; "
            + f"P={100*after['classes'][name]['precision']:.2f}% "
            + f"R={100*after['classes'][name]['recall']:.2f}% "
            + f"FP={after['classes'][name]['fp']} (confianza >0.30)"
            for name in NAMES)
        report = output / 'LEER_RESULTADOS.txt'
        report.write_text('ENTRENAMIENTO TERMINADO\n\n'
            + f"Epocas nuevas completadas: {result['epochs_completed']} de maximo {result['requested_epochs']}\n"
            + f"Mejor epoca: {result['best_epoch']}\nMotivo de parada: {result['stop_reason']}\n"
            + ('La epoca0 es el modelo inicial: las nuevas epocas no lo superaron.\n'
               if result.get('selected_checkpoint_is_initial') else '')
            + f"mAP50-95 comparable anterior12: {100*comparison['previous12_map50_95']:.2f}%\n"
            + f"mAP50-95 comparable nuevo: {100*comparison['new_map50_95']:.2f}%\n\n"
            + per_class + '\n\n'
            + 'Pesos: ' + str(weights) + '\nONNX: ' + exported['onnx'] + '\n'
            + 'Evaluacion: ' + str(evaluation_path / 'summary.json') + '\n'
            + 'Son resultados de validacion con pocas fotos de personas/puertas.\n'
            + 'Una media mejor no demuestra menos falsos positivos en todas las clases.\n'
            + 'No se sustituyo la app estable. Revisa tambien thresholds.json y recall por clase.\n', encoding='utf-8')
        summary = {'state': 'completed', 'training_completed': True, 'epochs_completed': result['epochs_completed'],
                   'evaluation': str(evaluation_path), 'export': str(export_path),
                   'onnx_parity_passed': exported['parity_passed'], 'results_readme': str(report),
                   'comparison_to_previous12': comparison, 'stable_app_replaced': False}
        save_json(output / 'postprocess_summary.json', summary)
        save_json(output / 'status.json', {'state': 'completed', 'training_completed': True,
                                         'postprocess_completed': True, 'results_readme': str(report)})
        print('\nTerminado. Lee: ' + str(report), flush=True)
        return summary
    except BaseException as error:
        save_json(output / 'status.json', {'state': 'postprocess_failed', 'training_completed': True,
                                         'error': str(error), 'retry': 'finish --output ' + str(output)})
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    checking = commands.add_parser('check', help='Verificar datos/modelo en CPU sin entrenar')
    checking.add_argument('--data', type=Path, default=DEFAULT_DATA)
    checking.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    training = commands.add_parser('train', help='Nueva corrida de100 epocas completas sin parada temprana')
    training.add_argument('--data', type=Path, default=DEFAULT_DATA)
    training.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    training.add_argument('--output', type=Path, help='Por defecto se crea una carpeta unica con fecha')
    training.add_argument('--epochs', type=int, default=100)
    training.add_argument('--patience', type=int, default=0, help='0 por defecto: completar100; >0 activa parada opcional')
    training.add_argument('--batch', type=int, default=8)
    training.add_argument('--workers', type=int, default=4)
    training.add_argument('--lr', type=float, default=5e-5)
    training.add_argument('--lrf', type=float, default=.05, help='Proporcion final de LR con descenso coseno')
    training.add_argument('--warmup-epochs', type=float, default=2.)
    training.add_argument('--weight-decay', type=float, default=1e-4)
    training.add_argument('--hsv-s', type=float, default=.20)
    training.add_argument('--hsv-v', type=float, default=.20)
    training.add_argument('--device', default='0')
    training.add_argument('--seed', type=int, default=20261121)
    training.add_argument('--skip-postprocess', action='store_true')
    resuming = commands.add_parser('resume', help='Reanudar la ultima epoca completa de una corrida100')
    resuming.add_argument('--output', type=Path, required=True)
    resuming.add_argument('--device')
    resuming.add_argument('--workers', type=int)
    resuming.add_argument('--batch', type=int)
    resuming.add_argument('--skip-postprocess', action='store_true')
    finishing = commands.add_parser('finish', help='Reintentar evaluacion/exportacion sin volver a entrenar')
    finishing.add_argument('--output', type=Path, required=True)
    finishing.add_argument('--device', help='Por defecto la GPU del protocolo; cpu permite cerrar sin CUDA')
    return p


if __name__ == '__main__':
    arguments = parser().parse_args()
    if arguments.command == 'check':
        check(arguments)
    elif arguments.command == 'finish':
        with console_log(arguments.output.resolve()):
            finish(arguments.output, device=arguments.device)
    else:
        run_training(arguments, resume=arguments.command == 'resume')

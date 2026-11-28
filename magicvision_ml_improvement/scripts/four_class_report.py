"""Document a completed four-class run using checked local evidence only.

This CLI never predicts, trains, changes APKs or accesses CUDA. It refuses an
unfinished run, inconsistent evidence and any existing output file.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ('person', 'trash_can', 'stairs', 'door')
EXPECTED_SOURCE_SHA256 = 'aa51833f1aa5dc73b378d7ba99f914ef9fa82e434cb23d7b1705dd24bd33b621'
CODE_PATHS = (
    'training/four_class_model.py', 'training/four_class_train.py',
    'scripts/four_class_data.py', 'scripts/four_class_finalize.py',
    'scripts/four_class_export.py', 'scripts/four_class_predict.py', 'scripts/four_class_report.py',
    'scripts/four_class_background_audit.py',
    'evaluation/four_class_eval.py', 'evaluation/four_class_calibration.py',
    'evaluation/four_class_bootstrap.py',
)
EVALUATION_FILES = (
    'summary.json', 'status.json', 'inputs.json', 'source_x_reference.json',
    'benchmark580_raw_0_5.json', 'internal577_calibration.json', 'frozen_thresholds.json',
    'benchmark580_frozen_thresholds.json', 'paired_bootstrap580.json',
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def close(first, second):
    return isinstance(first, (int, float)) and isinstance(second, (int, float)) and math.isclose(first, second, rel_tol=0, abs_tol=1e-10)


def same_thresholds(first, second):
    # Evaluation canonicalizes thresholds through float32 tensors.
    return set(first) == set(second) == set(CLASS_NAMES) and all(
        math.isclose(first[name], second[name], rel_tol=0, abs_tol=1e-7) for name in CLASS_NAMES)


def _check_metric_table(metrics):
    require(set(metrics['classes']) == {'background', *CLASS_NAMES}, 'Metrics must declare background and exactly four foreground classes')
    values = []
    for name in ('background', *CLASS_NAMES):
        item = metrics['classes'][name]
        tp, fp, fn = (item[key] for key in ('tp_pixels', 'fp_pixels', 'fn_pixels'))
        require(all(isinstance(value, int) and value >= 0 for value in (tp, fp, fn)), 'Invalid pixel counts: ' + name)
        divide = lambda numerator, denominator: numerator / denominator if denominator else 0
        expected = {'iou': divide(tp, tp + fp + fn), 'precision': divide(tp, tp + fp),
                    'recall': divide(tp, tp + fn), 'f1': divide(2 * tp, 2 * tp + fp + fn)}
        require(all(close(item[key], value) for key, value in expected.items()), 'Metric/count disagreement: ' + name)
        if name in CLASS_NAMES:
            values.append(item['iou'])
    require(close(metrics['priority4_miou'], sum(values) / 4), 'mIoU must average exactly four foreground IoUs')


def load_optional_audit(evaluation, best_sha, frozen_sha):
    """Check a post-freeze negative audit without using it to select anything."""
    directory = Path(evaluation) / 'background_audit481'
    candidates = [directory / name for name in ('report.json', 'summary.json') if (directory / name).is_file()]
    if not candidates:
        return None, None, set()
    path, audit = candidates[0], read_json(candidates[0])
    require(audit.get('state') == 'completed' and audit.get('images') == 481, 'Optional negative audit is incomplete')
    require(audit['checkpoint_sha256'] == best_sha and audit['frozen_thresholds_sha256'] == frozen_sha
            and audit['source_x_sha256'] == EXPECTED_SOURCE_SHA256, 'Negative audit does not bind frozen candidate/source inputs')
    require(audit['used_for_selection'] is False and audit['test_used'] is False and audit['background_only'] is True
            and audit['threshold_frozen_before_predictions'] is True and audit['threshold_retuned'] is False
            and audit['checkpoint_selected_on_this_audit'] is False and audit['selection_allowed'] is False
            and audit['annotation_origin'] == 'public_original_human_mask', 'Negative audit selection/supervision scope changed')
    membership = audit['membership']
    require(membership['original_human_photo_and_mask_pixels_verified'] is True
            and membership['train_val_test_and_benchmark_overlap_images'] == 0, 'Negative audit isolation/original-pixel verification failed')
    require(audit['photo_fp_minimum_known_pixels'] == 8, 'Negative audit photograph FP definition must be explicit: at least 8 known pixels')
    variants = audit['variants']
    keys = ('source_x_raw150', 'raw_0_5', 'frozen_thresholds')
    require(all(variants.get(key) is not None for key in keys), 'Run the optional negative audit with --compare-source-x for the three-way report')
    tracked = {Path(name).resolve(): expected for name, expected in audit['files_sha256'].items()}
    for item, expected in tracked.items():
        require(sha256(item) == expected, 'Negative audit input changed: ' + str(item))
    records_path = Path(audit['per_image']).resolve()
    require(records_path.is_relative_to(directory.resolve()) and sha256(records_path) == audit['per_image_sha256'],
            'Negative audit per-image evidence changed')
    records = [json.loads(line) for line in records_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    require(len(records) == 481 and len({item['id'] for item in records}) == 481, 'Negative audit requires 481 unique photograph records')
    for key in keys:
        variant = variants[key]
        known = sum(item[key]['known_background_pixels'] for item in records)
        ignored = sum(item[key]['unknown_pixels_excluded'] for item in records)
        require(variant['images'] == 481 and known > 0 and variant['known_pixels'] == known
                and variant['ignored_pixels'] == ignored
                and known == membership['known_background_pixels'] and ignored == membership['unknown_pixels_excluded'],
                'Negative audit annotated/ignored pixel support mismatch')
        require(set(variant['classes']) == set(CLASS_NAMES), 'Negative audit must declare exactly four foreground classes')
        for name in CLASS_NAMES:
            counts = [item[key]['fp_pixels'][name] for item in records]
            require(all(isinstance(value, int) and 0 <= value <= item[key]['known_background_pixels']
                        for value, item in zip(counts, records)), 'Negative audit FP counts are invalid')
            require(variant['classes'][name]['fp_pixels'] == sum(counts)
                    and variant['classes'][name]['images_with_fp'] == sum(value >= 8 for value in counts),
                    'Negative audit aggregate FP evidence disagrees with photograph counts')
    return audit, path, set(tracked) | {records_path, *candidates}


def validate_evidence(run, evaluation, model):
    """Return bound evidence, or fail before creating any report artifacts."""
    run, evaluation, model = (Path(value).resolve() for value in (run, evaluation, model))
    result = read_json(run / 'result.json')
    require(result.get('state') == 'completed' and result.get('epochs_completed') == 12,
            'A completed 12-epoch run is required; no final report can be generated yet')
    require(read_json(run / 'status.json').get('state') == 'completed', 'Training status is not completed')
    config, history = read_json(run / 'config.json'), read_json(run / 'history.json')
    require(config['epochs'] == 12 and config['head_epochs'] == 1 and config['freeze_before'] == 10,
            'Expected one final-classifier epoch followed by 11 neck epochs, with freeze_before=10')
    require(config['train_images'] == 20119 and config['validation_images'] == 577, 'Unexpected training/selection partition sizes')
    require(all(config[key] == 0 for key in ('automatic_targets_used', 'teacher_targets_used', 'campus_images_used'))
            and config['test_used_for_training_or_selection'] is False, 'Unsupported supervision or test selection')
    require(config['class_names'] == list(CLASS_NAMES) and config['output_channels'] == 4
            and config['activation'] == 'sigmoid' and config['background'] == 'implicit', 'Four-channel contract changed')
    require(len(history) == 12 and [item['epoch'] for item in history] == list(range(1, 13)), 'Incomplete epoch history')
    require(all(item['train_images_seen'] == 20119 and item['phase'] == ('head' if index == 0 else 'neck')
                and item['validation']['images'] == 577 for index, item in enumerate(history)), 'Incomplete train or validation epoch')
    best_record = max(history, key=lambda item: item['validation']['priority4_miou'])
    require(result['best_epoch'] == best_record['epoch'] and close(result['best_validation_miou'], best_record['validation']['priority4_miou']),
            'Selected checkpoint does not match maximum validation577 mIoU')
    best_path, last_path = run / 'weights/best.pt', run / 'weights/last.pt'
    best_sha, last_sha = sha256(best_path), sha256(last_path)
    require(best_sha == result['best_checkpoint_sha256'] and last_sha == result['last_checkpoint_sha256'], 'Run checkpoint checksum mismatch')
    require(Path(result['best_checkpoint']).resolve() == best_path, 'Run selected checkpoint path changed')
    pretrained = Path(config['pretrained_path']).resolve()
    require(config['pretrained_sha256'] == EXPECTED_SOURCE_SHA256 and sha256(pretrained) == EXPECTED_SOURCE_SHA256,
            'Expected the verified original ADE20K X source')
    # Loading a state dictionary on CPU verifies metadata and the actual output
    # tensors without constructing a model or performing inference.
    import torch
    checkpoint = torch.load(best_path, map_location='cpu', weights_only=True)
    require(checkpoint['epoch'] == result['best_epoch'] and checkpoint['class_names'] == list(CLASS_NAMES)
            and checkpoint['output_channels'] == 4 and checkpoint['activation'] == 'sigmoid'
            and checkpoint['background'] == 'implicit' and checkpoint['pretrained_sha256'] == EXPECTED_SOURCE_SHA256,
            'Selected checkpoint metadata disagrees with the completed run')
    for branch in ('classifier', 'aux_head'):
        finals = [value for key, value in checkpoint['model_state_dict'].items() if key.endswith(f'{branch}.1.weight')]
        require(len(finals) == 1 and finals[0].ndim == 4 and finals[0].shape[0] == 4,
                'Main and auxiliary classifiers must each have four actual outputs')
    require(checkpoint['data_manifest_sha256'] == config['data_manifest_sha256'] == result['data_manifest_sha256'],
            'Checkpoint data provenance differs from run provenance')
    del checkpoint
    summary, inputs = read_json(evaluation / 'summary.json'), read_json(evaluation / 'inputs.json')
    require(summary['state'] == 'completed' and read_json(evaluation / 'status.json')['state'] == 'completed', 'Evaluation is incomplete')
    require(summary['checkpoint_sha256'] == inputs['checkpoint_sha256'] == best_sha
            and Path(summary['checkpoint']).resolve() == best_path and summary['epoch'] == result['best_epoch'],
            'Evaluation does not bind the selected completed checkpoint')
    require(summary['output_channels'] == 4 and summary['class_names'] == list(CLASS_NAMES)
            and summary['activation'] == 'sigmoid' and summary['background'] == 'implicit', 'Evaluation output contract changed')
    require(summary['provenance'] == inputs and inputs['pretrained_sha256'] == EXPECTED_SOURCE_SHA256
            and inputs['data_manifest_sha256'] == config['data_manifest_sha256'], 'Evaluation provenance disagrees')
    require(inputs['internal_images'] == inputs['internal_benchmark_overlap_images'] == 577 and inputs['benchmark_images'] == 580
            and summary['internal577_overlaps_benchmark580'] is True and summary['independent_evaluation'] is False
            and summary['test_used'] is False, 'Validation overlap or independent-test scope is incorrectly declared')
    tracked = {Path(path).resolve(): expected for path, expected in inputs['files_sha256'].items()}
    for path, expected in tracked.items():
        require(sha256(path) == expected, 'Finalization input changed: ' + str(path))
    source, raw, calibrated = (read_json(evaluation / name) for name in
                               ('source_x_reference.json', 'benchmark580_raw_0_5.json', 'benchmark580_frozen_thresholds.json'))
    require(source['checkpoint_sha256'] == EXPECTED_SOURCE_SHA256 and source['images'] == raw['images'] == calibrated['images'] == 580,
            'All comparisons must use the same X source and fixed validation580')
    require(sha256(source['metrics_path']) == source['metrics_sha256'] == inputs['source_metrics_sha256'], 'Source metrics changed')
    source_metrics = source['priority4']
    for metrics in (source_metrics, raw, calibrated):
        _check_metric_table(metrics)
    for key, metrics in (('source_priority4_miou_validation580', source_metrics),
                         ('raw_0_5_priority4_miou_validation580', raw),
                         ('selected_threshold_priority4_miou_validation580', calibrated)):
        require(close(summary[key], metrics['priority4_miou']), 'Summary differs from detailed metric evidence: ' + key)
    require(all(value == .5 for value in raw['thresholds'].values()), 'Raw reference must retain the fixed 0.5 threshold')
    frozen = read_json(evaluation / 'frozen_thresholds.json')
    require(sha256(evaluation / 'frozen_thresholds.json') == summary['frozen_thresholds_sha256'] == calibrated['frozen_thresholds_sha256']
            and frozen['checkpoint_sha256'] == best_sha and frozen['thresholds'] == summary['selected_thresholds']
            and same_thresholds(frozen['thresholds'], calibrated['thresholds']),
            'Frozen threshold/checkpoint provenance mismatch')
    require(sha256(evaluation / 'internal577_calibration.json') == frozen['calibration_report_sha256']
            and frozen['selection_images'] == 577 and frozen['benchmark580_used_to_select_thresholds'] is False
            and frozen['test_used_to_select_thresholds'] is False, 'Threshold fitting scope changed')
    bootstraps = read_json(evaluation / 'paired_bootstrap580.json')
    require(bootstraps == summary['paired_bootstrap580'], 'Bootstrap summary differs from its stored evidence')
    for key, metrics in (('raw_0_5_vs_source', raw), ('selected_thresholds_vs_source', calibrated)):
        bootstrap = bootstraps[key]
        require(bootstrap['images'] == 580 and bootstrap['independent_evaluation'] is False
                and bootstrap['selection_bias_adjusted'] is False
                and close(bootstrap['candidate_priority4_miou'], metrics['priority4_miou'])
                and close(bootstrap['source_priority4_miou'], source_metrics['priority4_miou']), 'Bootstrap scope or metric mismatch')
    export_paths = list(model.rglob('export_report.json'))
    require(len(export_paths) == 1, 'Expected exactly one staged export_report.json under the model directory')
    export_path, export = export_paths[0], read_json(export_paths[0])
    onnx_path = Path(export['onnx']).resolve()
    require(onnx_path.is_relative_to(model) and sha256(onnx_path) == export['onnx_sha256'], 'Staged ONNX path/checksum mismatch')
    require(export['checkpoint_sha256'] == best_sha and export['pretrained_sha256'] == EXPECTED_SOURCE_SHA256
            and export['parity_passed'] is True and export['onnx_checker_passed'] is True
            and export['output_shape'] == [1, 4, config['imgsz'] // 8, config['imgsz'] // 8]
            and export['activation'] == 'sigmoid' and export['background'] == 'implicit' and export['opset'] == 17,
            'ONNX export contract, CPU parity or checkpoint binding failed')
    require(export['android_integrated'] is False and export['phone_validated'] is False, 'Unexpected Android validation claim')
    export_thresholds = export['thresholds']
    if isinstance(export_thresholds, (int, float)):
        export_thresholds = {name: export_thresholds for name in CLASS_NAMES}
    elif isinstance(export_thresholds, list) and len(export_thresholds) == 4:
        export_thresholds = dict(zip(CLASS_NAMES, export_thresholds))
    require(same_thresholds(export_thresholds, frozen['thresholds']), 'Export decoder metadata must match the frozen threshold policy')
    license_path, source_license = model / 'LICENSE', ROOT / 'models/semantic_preparation/ultralytics_license.txt'
    require(sha256(license_path) == sha256(source_license), 'Stage the original Ultralytics AGPL license as model/LICENSE first')
    for path in model.rglob('*.pt'):
        require(sha256(path) in {best_sha, last_sha}, 'Unexpected staged checkpoint: ' + str(path))
    paths = {run / name for name in ('result.json', 'status.json', 'config.json', 'history.json', 'initialization_validation.json')}
    paths.update({best_path, last_path, pretrained, source_license, license_path, export_path, onnx_path})
    paths.update(evaluation / name for name in EVALUATION_FILES)
    paths.update(tracked)
    paths.update(ROOT / relative for relative in CODE_PATHS)
    paths.update((ROOT / 'tests').glob('test_four_class_*.py'))
    data_root = Path(config['data']).resolve().parent
    paths.update(path for pattern in ('*.json', '*.yaml', '*.txt', '*.jsonl') for path in data_root.glob(pattern))
    paths.update(model.rglob('*.pt'))
    paths.update(model.rglob('*.json'))
    audit, audit_path, audit_paths = load_optional_audit(evaluation, best_sha, summary['frozen_thresholds_sha256'])
    paths.update(audit_paths)
    for path in paths:
        require(path.is_file(), 'Required report input is missing: ' + str(path))
    return dict(run=run, evaluation=evaluation, model=model, result=result, config=config, history=history,
                summary=summary, source=source_metrics, raw=raw, calibrated=calibrated, frozen=frozen,
                bootstraps=bootstraps, export=export, export_path=export_path, paths=paths,
                best_path=best_path, best_sha256=best_sha, background_audit=audit, background_audit_path=audit_path)


def percent(value):
    return f'{100 * value:.2f}'.replace('.', ',')


def link(path, directory):
    return os.path.relpath(path, directory).replace('\\', '/')


def audit_markdown(evidence, report):
    audit = evidence.get('background_audit')
    if audit is None:
        return '''## Auditoría adicional de negativos

No se dispone de la auditoría adicional de 481 fotografías negativas completada en estos artefactos. No se atribuye una tasa de falsos positivos a ese conjunto ni se afirma ausencia de FP. Esta falta no cambia la selección previamente fijada del checkpoint o de los umbrales.
'''
    rows = '\n'.join(
        f'| {label} | {name} | {variant["classes"][name]["fp_pixels"]:,} | {variant["classes"][name]["images_with_fp"]} |'
        for key, label in (('source_x_raw150', 'X original nativo150'), ('raw_0_5', 'Cuatro salidas, 0,5'),
                           ('frozen_thresholds', 'Cuatro salidas, umbrales congelados'))
        for variant in (audit['variants'][key],) for name in CLASS_NAMES)
    reference = audit['variants']['raw_0_5']
    return f'''## Auditoría adicional de negativos

Se auditaron **481 fotografías ADE originales negativas**, fuera de entrenamiento y de validación de selección, después de congelar checkpoint y umbrales. Este diagnóstico no eligió modelo ni umbrales. Se contabilizaron FP exclusivamente sobre **{reference['known_pixels']:,} píxeles humanos conocidos**; **{reference['ignored_pixels']:,} píxeles no anotados/GT255 quedaron excluidos**. No se infiere la ausencia de objetos o de errores en esas regiones excluidas. Un conjunto negativo no mide recall positivo ni precisión global; tampoco demuestra desempeño de campus o exclusión del preentrenamiento original.

| Variante | Clase | Píxeles FP en región conocida | Fotografías con ≥8 píxeles FP conocidos |
| --- | --- | ---: | ---: |
{rows}

[Auditoría y procedencia]({link(evidence['background_audit_path'], report.parent)}). Estos recuentos son descriptivos de ese conjunto y no constituyen garantía de falsos positivos nulos.
'''


def plot_history(evidence, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    history, config = evidence['history'], evidence['config']
    epochs = [item['epoch'] for item in history]
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), layout='constrained')
    axes[0].plot(epochs, [100 * item['validation']['priority4_miou'] for item in history], color='#172554', marker='o', linewidth=2.5, label='mIoU de cuatro clases')
    for name in CLASS_NAMES:
        axes[0].plot(epochs, [100 * item['validation']['classes'][name]['iou'] for item in history], label=name, linewidth=1.2)
    axes[0].set(ylabel='IoU (%)', ylim=(0, 100), title='Validación interna: 577 fotografías, umbral fijo 0,5')
    axes[0].legend(ncol=3, fontsize=9)
    for key, label in (('total_loss', 'Total'), ('bce_loss', 'BCE principal'), ('dice_loss', 'Dice'), ('aux_loss', 'BCE auxiliar × 0,4')):
        axes[1].plot(epochs, [item['train_losses'][key] for item in history], label=label)
    axes[1].set(xlabel='Época', ylabel='Pérdida media', title='Entrenamiento: todas las 20 119 imágenes en cada época')
    axes[1].legend(ncol=4, fontsize=9)
    for axis in axes:
        axis.set_xticks(epochs)
        axis.grid(alpha=.2)
        axis.axvspan(.5, config['head_epochs'] + .5, color='#fde68a', alpha=.25)
        axis.axvline(evidence['result']['best_epoch'], color='#be123c', linestyle='--', linewidth=1)
    figure.suptitle('MagicVision: cuatro salidas sigmoid; fondo implícito\nSombreado: solo clasificadores; línea: checkpoint elegido en validación')
    with Path(output).open('xb') as stream:
        figure.savefig(stream, format='png', dpi=180)
    plt.close(figure)


def markdown_report(evidence, report, plot, card, inventory):
    config, result, summary = (evidence[key] for key in ('config', 'result', 'summary'))
    variants = [('X original: decodificación nativa150', evidence['source']),
                ('Cuatro salidas: umbral fijo 0,5', evidence['raw']),
                ('Cuatro salidas: umbrales calibrados', evidence['calibrated'])]
    comparison = '\n'.join(f'| {label} | {percent(metrics["priority4_miou"])} |' for label, metrics in variants)
    rows = '\n'.join(f'| {label} | {name} | {percent(metrics["classes"][name]["iou"])} | {percent(metrics["classes"][name]["precision"])} | {percent(metrics["classes"][name]["recall"])} | {percent(metrics["classes"][name]["f1"])} | {metrics["classes"][name]["fp_pixels"]:,} |'
                     for label, metrics in variants for name in CLASS_NAMES)
    intervals = '\n'.join(f'| {label} | {percent(evidence["bootstraps"][key]["delta_priority4_miou"])} | [{percent(evidence["bootstraps"][key]["delta_priority4_miou_percentile95"][0])}; {percent(evidence["bootstraps"][key]["delta_priority4_miou_percentile95"][1])}] |'
                          for key, label in (('raw_0_5_vs_source', 'Umbral 0,5 − X original'), ('selected_thresholds_vs_source', 'Calibrado − X original')))
    threshold_text = ', '.join(f'`{name}`={value:g}' for name, value in summary['selected_thresholds'].items())
    export = evidence['export']
    return f'''# Entrenamiento de cuatro clases — 19/11/2026

Se completaron **12 épocas** sobre 20 119 imágenes humanas verificadas. El checkpoint elegido corresponde a la **época {result['best_epoch']}**, con mIoU de cuatro clases de **{percent(result['best_validation_miou'])}%** en las 577 fotografías de validación interna. Los resultados siguientes proceden de archivos completados y verificados por SHA-256.

## Arquitectura y supervisión

Se ajustó el X original de ADE20K, cuyo extractor y decodificador proceden del preentrenamiento de 150 clases. Se reemplazaron los clasificadores finales principal y auxiliar por **cuatro canales reales**, ordenados `person`, `trash_can`, `stairs`, `door`; no se conserva un clasificador de 150 salidas. Los logits se convierten con sigmoid independiente. El fondo es ausencia de los cuatro objetos: valor GT `0` supervisa cuatro negativos, `1..4` identifica los objetos y `255` queda excluido de BCE y Dice.

Las máscaras originales ADE se verificaron contra el archivo oficial antes de entrenar y se remapearon: `12→person`, `138→trash_can`, `53/59→stairs`, `14/58→door`. Se conservaron las **{config['train_background_only_images']:,} imágenes negativas** de train. Se usaron **cero** pseudomáscaras, propuestas automáticas, profesores, correcciones del asistente e imágenes de campus. Test no se utilizó para entrenamiento, checkpoint, umbrales ni exportación.

La época 1 actualizó solamente los dos clasificadores finales (AdamW, LR base {config['head_warmup_lr']:g}); las épocas 2–12 ajustaron las capas desde índice {config['freeze_before']} (LR {config['neck_lr']:g}) y esos finales (LR {config['final_head_lr']:g}). Las capas anteriores al índice {config['freeze_before']} y todas las estadísticas BatchNorm quedaron congeladas. Cada fase tuvo warmup de hasta 100 pasos para todos los grupos; la segunda usó descenso coseno hasta 0,1×. Se usó BCE densa + Dice de cuatro clases + BCE auxiliar ×0,4, AMP FP16, resolución {config['imgsz']}, batch {config['batch']} y semilla {config['seed']}.

## Comparación sobre las mismas 580 fotografías

La mIoU es la media aritmética de exactamente cuatro IoU de objetos; excluye el fondo de ese promedio. Se reconstruyeron los logits a las coordenadas originales antes de sigmoid, umbral y evaluación. La referencia X tiene decodificación nativa de 150 clases y después se proyecta a las mismas cuatro clases.

| Variante | mIoU de cuatro clases (%) |
| --- | ---: |
{comparison}

| Variante | Clase | IoU (%) | Precisión (%) | Recall (%) | F1 (%) | Píxeles FP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{rows}

Los umbrales elegidos son {threshold_text} (`{summary['selected_threshold_kind']}`). Su selección maximiza mIoU solo en validación577; el benchmark580 no participa como argumento de esa elección. Las propuestas orientadas a precisión de 0,90, si figuran en el JSON, son exploratorias y no sustituyen esa política ni demuestran precisión de 0,90 en campus.

## Alcance de la evidencia

Las **577 fotografías de selección están contenidas en las 580 de comparación**. Tanto el checkpoint como los umbrales se ajustaron con ese conjunto solapado. Estas cifras describen validación y **no son una prueba independiente**, aunque las listas y los GT originales se hayan preservado. No se evaluó el test retenido ni se puede inferir desempeño en campus.

El bootstrap pareado remuestrea fotografías completas con índices compartidos y recalcula mIoU desde TP/FP/FN agregados. Sus intervalos percentiles del 95% describen variabilidad entre fotografías de validación; **no corrigen el sesgo de selección** del checkpoint ni de los umbrales, ni establecen una mejora independiente.

| Diferencia frente a X | Δ mIoU (puntos porcentuales) | Intervalo percentil 95% (puntos) |
| --- | ---: | ---: |
{intervals}

{audit_markdown(evidence, report)}

## Curvas y artefactos

![Evolución de las 12 épocas]({link(plot, report.parent)})

El ONNX FP32 exportado conserva salida cruda `{export['output_shape']}` de cuatro logits, opset {export['opset']}; checker y paridad CPU pasaron. La paridad numérica verifica el formato exportado, no calidad adicional. El modelo está preparado como artefacto local: **sin integración Android ni validación física de teléfono**. La preservación de APK y aplicaciones se documenta por separado.

- [Resultado del entrenamiento]({link(evidence['run'] / 'result.json', report.parent)}) y [historial]({link(evidence['run'] / 'history.json', report.parent)}).
- [Resumen de comparación y procedencia]({link(evidence['evaluation'] / 'summary.json', report.parent)}) y [umbrales congelados]({link(evidence['evaluation'] / 'frozen_thresholds.json', report.parent)}).
- [Paridad y exportación]({link(evidence['export_path'], report.parent)}), [ficha del modelo]({link(card, report.parent)}) y [licencia AGPL de la fuente]({link(evidence['model'] / 'LICENSE', report.parent)}).
- [Inventario SHA-256 de código, datos, checkpoints e informes]({link(inventory, report.parent)}). El inventario identifica el código actual del cierre; no prueba por sí solo que cada archivo de código fuese idéntico al iniciar el entrenamiento.

SHA-256 del checkpoint seleccionado: `{evidence['best_sha256']}`.
'''


def create_report(run, evaluation, model, report):
    run, evaluation, model, report = (Path(value).resolve() for value in (run, evaluation, model, report))
    plot, card, inventory = evaluation / 'training_history.png', model / 'MODEL_CARD.md', model / 'artifact_checksums.json'
    outputs = (report, plot, card, inventory)
    for path in outputs:
        if path.exists():
            raise FileExistsError('Refusing to overwrite report artifact: ' + str(path))
    evidence = validate_evidence(run, evaluation, model)
    require(report.parent.is_dir(), 'Create the report parent directory first')
    created = []
    try:
        plot_history(evidence, plot)
        created.append(plot)
        with report.open('x', encoding='utf-8') as stream:
            stream.write(markdown_report(evidence, report, plot, card, inventory))
        created.append(report)
        with card.open('x', encoding='utf-8') as stream:
            stream.write(f'''# MagicVision: cuatro clases sigmoid

Modelo X ajustado durante 12 épocas con máscaras humanas originales ADE20K verificadas. Orden: `person`, `trash_can`, `stairs`, `door`. Fondo implícito; GT255 ignorado. Ambos clasificadores finales tienen cuatro salidas. Checkpoint elegido: época {evidence['result']['best_epoch']}.

Fuente: `{evidence['config']['pretrained_path']}`; SHA-256 `{EXPECTED_SOURCE_SHA256}`. La licencia de la fuente es AGPL-3.0; se conserva su texto local en [LICENSE](LICENSE). Consulte esa licencia y la procedencia original para las condiciones de uso.

ONNX FP32: RGB NCHW /255, letterbox114, {evidence['config']['imgsz']}×{evidence['config']['imgsz']}; cuatro logits a escala 1/8. Reconstruir logits, aplicar sigmoid y umbrales; escoger la mayor probabilidad aceptada o fondo0. Umbrales validados: `{json.dumps(evidence['summary']['selected_thresholds'])}`.

Validación580: mIoU cruda0,5={percent(evidence['raw']['priority4_miou'])}%; calibrada={percent(evidence['calibrated']['priority4_miou'])}%. Validación577 se solapa con580 y se usó para elegir checkpoint y umbrales: no es test independiente. Sin evaluación de campus, integración Android ni mediciones de teléfono.

[Informe completo]({link(report, model)}) · [Inventario SHA-256](artifact_checksums.json).
''')
        created.append(card)
        paths = evidence['paths'] | set(created)
        checksums = {str(path.resolve()): {'sha256': sha256(path), 'bytes': path.stat().st_size} for path in sorted(paths)}
        payload = {
            'created_utc': datetime.now(timezone.utc).isoformat(), 'state': 'completed',
            'checkpoint_sha256': evidence['best_sha256'],
            'evaluation_summary_sha256': sha256(evaluation / 'summary.json'),
            'export_report_sha256': sha256(evidence['export_path']),
            'files': checksums, 'inventory_self_excluded': True,
            'code_scope': 'Current code at report creation; no claim of a pre-training code snapshot',
            'apk_preservation_scope': 'Separate root closeout evidence; APK files are not modified by this report',
            'independent_evaluation': False, 'android_integrated': False, 'phone_validated': False,
        }
        with inventory.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        created.append(inventory)
    except BaseException:
        for path in reversed(created):
            path.unlink()
        raise
    return {'report': str(report), 'model_card': str(card), 'history_plot': str(plot),
            'artifact_checksums': str(inventory), 'artifacts_hashed': len(checksums)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'training/semantic_runs/priority4_x_sigmoid_v1')
    parser.add_argument('--evaluation', type=Path, default=ROOT / 'reports/four_class_x_sigmoid_v1')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/priority4_x_sigmoid_v1')
    parser.add_argument('--report', type=Path, default=ROOT / 'docs/ENTRENAMIENTO_4_CLASES_20261119.md')
    print(json.dumps(create_report(**vars(parser.parse_args())), ensure_ascii=False, indent=2))

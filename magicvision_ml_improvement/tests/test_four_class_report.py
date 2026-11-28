"""Final reports require completed, mutually bound evidence; no GPU is used."""
import json
from pathlib import Path
import sys

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import four_class_report as report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def metrics(tp, fp, fn):
    item = {'tp_pixels': tp, 'fp_pixels': fp, 'fn_pixels': fn,
            'iou': tp / (tp + fp + fn), 'precision': tp / (tp + fp),
            'recall': tp / (tp + fn), 'f1': 2 * tp / (2 * tp + fp + fn)}
    return {'classes': {name: dict(item) for name in ('background', *report.CLASS_NAMES)},
            'priority4_miou': item['iou']}


@pytest.fixture
def completed(tmp_path, monkeypatch):
    root, run, evaluation, model = (tmp_path / name for name in ('root', 'run', 'evaluation', 'model'))
    for directory in (root, run / 'weights', evaluation, model, root / 'docs'):
        directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(report, 'ROOT', root)
    monkeypatch.setattr(report, 'CODE_PATHS', ('training/four_class_model.py', 'scripts/four_class_report.py'))
    for name in report.CODE_PATHS:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('# exact code at report time\n', encoding='utf-8')
    pretrained = root / 'models/semantic_preparation/yolo26x-sem-ade20k.pt'
    pretrained.parent.mkdir(parents=True, exist_ok=True)
    pretrained.write_bytes(b'synthetic source identity, not a real pretrained model')
    source_sha = report.sha256(pretrained)
    monkeypatch.setattr(report, 'EXPECTED_SOURCE_SHA256', source_sha)
    source_license = pretrained.with_name('ultralytics_license.txt')
    source_license.write_text('synthetic fixture license', encoding='utf-8')
    (model / 'LICENSE').write_bytes(source_license.read_bytes())
    data_root = root / 'dataset'
    write(data_root / 'preparation.json', {'verified_fixture': True})
    (data_root / 'manifest.jsonl').write_text('{}\n', encoding='utf-8')
    (data_root / 'dataset.yaml').write_text('output_channels: 4\n', encoding='utf-8')
    data_sha = report.sha256(data_root / 'manifest.jsonl')
    config = {
        'epochs': 12, 'head_epochs': 1, 'freeze_before': 10, 'class_names': list(report.CLASS_NAMES),
        'output_channels': 4, 'activation': 'sigmoid', 'background': 'implicit',
        'train_images': 20119, 'validation_images': 577, 'automatic_targets_used': 0,
        'teacher_targets_used': 0, 'campus_images_used': 0, 'test_used_for_training_or_selection': False,
        'pretrained_path': str(pretrained), 'pretrained_sha256': source_sha, 'data_manifest_sha256': data_sha,
        'train_background_only_images': 11250, 'data': str(data_root / 'dataset.yaml'),
        'head_warmup_lr': .001, 'neck_lr': .00001, 'final_head_lr': .0001,
        'imgsz': 640, 'batch': 8, 'seed': 20261119,
    }
    history = [
        {'epoch': epoch, 'phase': 'head' if epoch == 1 else 'neck', 'train_images_seen': 20119,
         'validation': {'images': 577, 'priority4_miou': .4 + epoch / 100,
                        'classes': {name: {'iou': .4 + epoch / 100} for name in report.CLASS_NAMES}},
         'train_losses': {key: value / epoch for key, value in
                          (('total_loss', .62), ('bce_loss', .1), ('dice_loss', .5), ('aux_loss', .02))}}
        for epoch in range(1, 13)]
    best = run / 'weights/best.pt'
    torch.save({'epoch': 12, 'class_names': list(report.CLASS_NAMES), 'output_channels': 4,
                'activation': 'sigmoid', 'background': 'implicit', 'pretrained_sha256': source_sha,
                'data_manifest_sha256': data_sha,
                'model_state_dict': {'model.17.classifier.1.weight': torch.zeros(4, 1, 1, 1),
                                     'model.17.aux_head.1.weight': torch.zeros(4, 1, 1, 1)}}, best)
    last = run / 'weights/last.pt'
    last.write_bytes(b'synthetic final state')
    best_sha = report.sha256(best)
    write(run / 'config.json', config)
    write(run / 'history.json', history)
    write(run / 'initialization_validation.json', {'priority4_miou': .42})
    write(run / 'status.json', {'state': 'completed'})
    write(run / 'result.json', {'state': 'completed', 'epochs_completed': 12, 'best_epoch': 12,
                               'best_validation_miou': .52, 'best_checkpoint': str(best),
                               'best_checkpoint_sha256': best_sha, 'last_checkpoint_sha256': report.sha256(last),
                               'data_manifest_sha256': data_sha})
    source_metrics = root / 'source_metrics.json'
    write(source_metrics, {'synthetic_fixture': True})
    inputs = {'checkpoint_sha256': best_sha, 'pretrained_sha256': source_sha,
              'data_manifest_sha256': data_sha, 'internal_images': 577,
              'internal_benchmark_overlap_images': 577, 'benchmark_images': 580,
              'source_metrics_sha256': report.sha256(source_metrics),
              'files_sha256': {str(path): report.sha256(path) for path in
                               (best, pretrained, source_metrics, data_root / 'manifest.jsonl')}}
    write(evaluation / 'inputs.json', inputs)
    source, raw, calibrated = metrics(10, 1, 2), metrics(12, 2, 0), metrics(11, 0, 1)
    write(evaluation / 'source_x_reference.json', {'checkpoint_sha256': source_sha, 'images': 580,
                                                 'priority4': source, 'metrics_path': str(source_metrics),
                                                 'metrics_sha256': report.sha256(source_metrics)})
    write(evaluation / 'internal577_calibration.json', {'images': 577})
    thresholds = {name: .3 for name in report.CLASS_NAMES}
    frozen = {'checkpoint_sha256': best_sha, 'thresholds': thresholds, 'selection_images': 577,
              'benchmark580_used_to_select_thresholds': False, 'test_used_to_select_thresholds': False,
              'calibration_report_sha256': report.sha256(evaluation / 'internal577_calibration.json')}
    write(evaluation / 'frozen_thresholds.json', frozen)
    frozen_sha = report.sha256(evaluation / 'frozen_thresholds.json')
    raw.update(images=580, thresholds={name: .5 for name in report.CLASS_NAMES})
    calibrated.update(images=580, thresholds={name: float(torch.tensor(.3)) for name in report.CLASS_NAMES},
                      frozen_thresholds_sha256=frozen_sha)
    write(evaluation / 'benchmark580_raw_0_5.json', raw)
    write(evaluation / 'benchmark580_frozen_thresholds.json', calibrated)
    bootstraps = {}
    for key, candidate in (('raw_0_5_vs_source', raw), ('selected_thresholds_vs_source', calibrated)):
        delta = candidate['priority4_miou'] - source['priority4_miou']
        bootstraps[key] = {'images': 580, 'independent_evaluation': False, 'selection_bias_adjusted': False,
                           'candidate_priority4_miou': candidate['priority4_miou'],
                           'source_priority4_miou': source['priority4_miou'], 'delta_priority4_miou': delta,
                           'delta_priority4_miou_percentile95': [delta - .01, delta + .01]}
    write(evaluation / 'paired_bootstrap580.json', bootstraps)
    summary = {'state': 'completed', 'checkpoint_sha256': best_sha, 'checkpoint': str(best), 'epoch': 12,
               'output_channels': 4, 'class_names': list(report.CLASS_NAMES), 'activation': 'sigmoid',
               'background': 'implicit', 'provenance': inputs,
               'internal577_overlaps_benchmark580': True, 'independent_evaluation': False, 'test_used': False,
               'source_priority4_miou_validation580': source['priority4_miou'],
               'raw_0_5_priority4_miou_validation580': raw['priority4_miou'],
               'selected_threshold_priority4_miou_validation580': calibrated['priority4_miou'],
               'frozen_thresholds_sha256': frozen_sha, 'selected_thresholds': thresholds,
               'selected_threshold_kind': 'best_uniform', 'paired_bootstrap580': bootstraps}
    write(evaluation / 'summary.json', summary)
    write(evaluation / 'status.json', {'state': 'completed'})
    onnx_path = model / 'semantic_four_class_fp32.onnx'
    onnx_path.write_bytes(b'synthetic ONNX fixture; checker is established by export evidence')
    export = {'onnx': str(onnx_path), 'onnx_sha256': report.sha256(onnx_path), 'checkpoint_sha256': best_sha,
              'pretrained_sha256': source_sha, 'parity_passed': True, 'onnx_checker_passed': True,
              'output_shape': [1, 4, 80, 80], 'activation': 'sigmoid', 'background': 'implicit', 'opset': 17,
              'android_integrated': False, 'phone_validated': False, 'thresholds': thresholds}
    write(model / 'export_report.json', export)
    return {'run': run, 'evaluation': evaluation, 'model': model, 'report': root / 'docs/completed.md'}


def test_creates_only_new_report_artifacts_and_binds_actual_files(completed):
    result = report.create_report(**completed)
    markdown = Path(result['report']).read_text(encoding='utf-8')
    assert '577 fotografías de selección están contenidas en las 580' in markdown
    assert 'no son una prueba independiente' in markdown
    assert 'no corrigen el sesgo de selección' in markdown
    assert 'sin integración Android ni validación física de teléfono' in markdown
    assert 'No se dispone de la auditoría adicional de 481' in markdown
    assert 'ni se afirma ausencia de FP' in markdown
    for name in report.CLASS_NAMES:
        assert name in markdown
    inventory = report.read_json(result['artifact_checksums'])
    assert inventory['inventory_self_excluded']
    assert inventory['evaluation_summary_sha256'] == report.sha256(completed['evaluation'] / 'summary.json')
    assert inventory['export_report_sha256'] == report.sha256(completed['model'] / 'export_report.json')
    for path, evidence in inventory['files'].items():
        assert report.sha256(path) == evidence['sha256']
        assert Path(path).stat().st_size == evidence['bytes']
    with Image.open(result['history_plot']) as image:
        assert image.format == 'PNG' and min(image.size) >= 1000
        image.verify()
    with pytest.raises(FileExistsError, match='overwrite'):
        report.create_report(**completed)


def test_refuses_running_run_before_writing_anything(tmp_path):
    run = tmp_path / 'run'
    write(run / 'result.json', {'state': 'training', 'epochs_completed': 3})
    with pytest.raises(ValueError, match='completed 12-epoch'):
        report.create_report(run, tmp_path / 'evaluation', tmp_path / 'model', tmp_path / 'report.md')
    assert not (tmp_path / 'report.md').exists()
    assert not (tmp_path / 'evaluation').exists()


@pytest.mark.parametrize('target,key,value', [
    ('run/result.json', 'epochs_completed', 11),
    ('evaluation/summary.json', 'checkpoint_sha256', 'wrong'),
    ('model/export_report.json', 'checkpoint_sha256', 'wrong'),
    ('model/export_report.json', 'parity_passed', False),
])
def test_refuses_incomplete_or_unbound_evidence(completed, target, key, value):
    part, name = target.split('/', 1)
    path = completed[part] / name
    data = report.read_json(path)
    data[key] = value
    write(path, data)
    with pytest.raises(ValueError):
        report.create_report(**completed)
    assert not completed['report'].exists()
    assert not (completed['evaluation'] / 'training_history.png').exists()


def test_refuses_changed_checkpoint_or_license(completed):
    (completed['run'] / 'weights/best.pt').write_bytes(b'changed after evaluation')
    with pytest.raises(ValueError, match='checkpoint checksum'):
        report.create_report(**completed)


def test_refuses_license_not_preserved_from_source(completed):
    (completed['model'] / 'LICENSE').write_bytes(b'changed license')
    with pytest.raises(ValueError, match='AGPL license'):
        report.create_report(**completed)


def add_optional_audit(completed, filename='report.json'):
    directory = completed['evaluation'] / 'background_audit481'
    directory.mkdir()
    bases = {'source_x_raw150': 16, 'raw_0_5': 8, 'frozen_thresholds': 4}
    records, variants = [], {}
    for index in range(481):
        row = {'id': str(index)}
        for key, base in bases.items():
            row[key] = {'known_background_pixels': 100, 'unknown_pixels_excluded': 10,
                        'fp_pixels': {name: base + position for position, name in enumerate(report.CLASS_NAMES)}}
        records.append(row)
    records_path = directory / 'per_image.jsonl'
    records_path.write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
    for key, base in bases.items():
        variants[key] = {'images': 481, 'known_pixels': 48100, 'ignored_pixels': 4810,
                         'classes': {name: {'fp_pixels': (base + position) * 481,
                                           'images_with_fp': 481 if base + position >= 8 else 0}
                                     for position, name in enumerate(report.CLASS_NAMES)}}
    inputs = report.read_json(completed['evaluation'] / 'inputs.json')
    frozen_path = completed['evaluation'] / 'frozen_thresholds.json'
    best_path = completed['run'] / 'weights/best.pt'
    audit = {'state': 'completed', 'images': 481, 'checkpoint_sha256': inputs['checkpoint_sha256'],
             'frozen_thresholds_sha256': report.sha256(frozen_path),
             'source_x_sha256': inputs['pretrained_sha256'], 'variants': variants,
             'membership': {'original_human_photo_and_mask_pixels_verified': True,
                            'train_val_test_and_benchmark_overlap_images': 0,
                            'known_background_pixels': 48100, 'unknown_pixels_excluded': 4810},
             'used_for_selection': False, 'test_used': False, 'background_only': True,
             'threshold_frozen_before_predictions': True, 'threshold_retuned': False,
             'checkpoint_selected_on_this_audit': False, 'selection_allowed': False,
             'annotation_origin': 'public_original_human_mask', 'photo_fp_minimum_known_pixels': 8,
             'per_image': str(records_path), 'per_image_sha256': report.sha256(records_path),
             'files_sha256': {str(path): report.sha256(path) for path in (frozen_path, best_path)}}
    write(directory / filename, audit)
    return directory / filename, records_path


@pytest.mark.parametrize('filename', ['report.json', 'summary.json'])
def test_optional_negative_audit_has_known_only_counts_and_checked_inventory(completed, filename):
    audit_path, records_path = add_optional_audit(completed, filename)
    result = report.create_report(**completed)
    text = completed['report'].read_text(encoding='utf-8')
    assert 'Se auditaron **481 fotografías ADE originales negativas**' in text
    assert 'Fotografías con ≥8 píxeles FP conocidos' in text
    assert '4,810 píxeles no anotados/GT255 quedaron excluidos' in text
    assert 'Este diagnóstico no eligió modelo ni umbrales' in text
    assert 'No se dispone de la auditoría' not in text
    inventory = report.read_json(result['artifact_checksums'])['files']
    assert inventory[str(audit_path.resolve())]['sha256'] == report.sha256(audit_path)
    assert inventory[str(records_path.resolve())]['sha256'] == report.sha256(records_path)


def test_optional_audit_rejects_selection_reuse(completed):
    audit_path, _ = add_optional_audit(completed)
    audit = report.read_json(audit_path)
    audit['used_for_selection'] = True
    write(audit_path, audit)
    with pytest.raises(ValueError, match='selection/supervision'):
        report.create_report(**completed)
    assert not completed['report'].exists()


def test_optional_audit_rejects_known_and_ignored_pixel_disagreement(completed):
    audit_path, _ = add_optional_audit(completed)
    audit = report.read_json(audit_path)
    audit['variants']['raw_0_5']['ignored_pixels'] = 0
    write(audit_path, audit)
    with pytest.raises(ValueError, match='annotated/ignored pixel support'):
        report.create_report(**completed)


def test_export_decoder_metadata_must_match_frozen_policy(completed):
    path = completed['model'] / 'export_report.json'
    export = report.read_json(path)
    export['thresholds'] = .5
    write(path, export)
    with pytest.raises(ValueError, match='decoder metadata'):
        report.create_report(**completed)

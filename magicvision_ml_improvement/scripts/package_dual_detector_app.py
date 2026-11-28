"""Package the completed 100-epoch detector and preserved campus22 graph.

Only staging is written. Thresholds maximize F0.5 per class on the existing
validation candidates, with the lowest threshold breaking equal scores. This
favors precision without shipping the precision90 profile's very low bin recall.
Validation selection is not an independent campus performance estimate.
"""
import copy
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'training/runs/priority4_detector100_20261121T060053Z_da6d56b2'
APP = ROOT / 'staging/android_detector4_candidate/app_flutter_magicvision'
STABLE = ROOT.parent / '01_app_magicvision_final/app_flutter_magicvision'


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def f05(point):
    p, r = point['precision'], point['recall']
    return 1.25 * p * r / (.25 * p + r) if .25 * p + r else 0.


def main():
    export = read(RUN / 'export/export_report.json')
    completed = read(RUN / 'postprocess_summary.json')
    assert completed['training_completed'] and completed['epochs_completed'] == 100
    assert export['parity_passed'] and export['onnx_checker_passed']
    four_onnx = Path(export['onnx'])
    assert sha(four_onnx) == export['onnx_sha256']
    assert sha(Path(export['checkpoint'])) == export['checkpoint_sha256']
    stable_config = read(STABLE / 'assets/models/model_config.json')
    stable_onnx = STABLE / 'assets/models/best.onnx'
    assert sha(stable_onnx) == stable_config['onnx_sha256']
    calibration_path = RUN / 'evaluation/calibration.json'
    calibration = read(calibration_path)
    selected = {
        name: max(values['candidates'], key=lambda p: (f05(p), -p['threshold']))
        for name, values in calibration['classes'].items()
    }
    thresholds = {name: point['threshold'] for name, point in selected.items()}
    config = copy.deepcopy(stable_config)
    config.update(
        source_checkpoint=str(Path(export['checkpoint']).relative_to(ROOT)),
        source_sha256=export['checkpoint_sha256'],
        onnx_sha256=export['onnx_sha256'], onnx_size_bytes=export['onnx_bytes'],
        num_classes=4, labels=export['class_names'],
        taxonomy='magicvision-priority4-detector-v1',
        canonical_taxonomy='magicvision-campus22-v1',
        model_to_canonical_class_ids=export['model_to_canonical_class_ids'],
        validation_dataset='priority4 original-human detection / manifest ' + export['data_manifest_sha256'],
        validation_split='val', checkpoint_ultralytics='8.4.56',
    )
    policy = dict(
        schema_version=1, taxonomy='magicvision-campus22-v1',
        model_source_sha256=export['checkpoint_sha256'],
        status='validation_f0_5_priority4_100epochs',
        default_threshold=.30, thresholds=thresholds,
        selection_rule='Per-class maximum F0.5; lowest threshold breaks equal scores',
        selection_split='val', selection_images=290,
        calibration_source_sha256=sha(calibration_path),
        selected_validation_points=selected,
        test_used=False, independent_evaluation=False, campus_validated=False,
    )
    asset_root = APP / 'assets/models'
    for folder in ('priority4', 'general22'):
        (asset_root / folder).mkdir(exist_ok=True)
    four = asset_root / 'priority4'
    full = asset_root / 'general22'
    shutil.copyfile(four_onnx, four / 'best.onnx')
    write(four / 'model_config.json', config)
    (four / 'labels.txt').write_text('\n'.join(export['class_names']) + '\n', encoding='utf-8')
    write(four / 'confidence_policy.json', policy)
    for filename in ('best.onnx', 'model_config.json', 'labels.txt', 'confidence_policy.json'):
        shutil.copyfile(STABLE / 'assets/models' / filename, full / filename)
    # The two graph folders are the only detector assets included in the APK.
    pubspec = APP / 'pubspec.yaml'
    text = pubspec.read_text(encoding='utf-8')
    text = text.replace('version: 1.1.4+6', 'version: 1.2.0+7')
    for filename in ('best.onnx', 'model_config.json', 'labels.txt', 'confidence_policy.json'):
        text = text.replace(f'    - assets/models/{filename}\n', '')
    if '    - assets/models/priority4/\n' not in text:
        text = text.replace('    - assets/logo.png\n', '    - assets/logo.png\n    - assets/models/priority4/\n    - assets/models/general22/\n')
    pubspec.write_text(text, encoding='utf-8')
    gradle = APP / 'android/app/build.gradle.kts'
    text = gradle.read_text(encoding='utf-8').replace('com.example.mi_app.detector4candidate', 'com.example.mi_app.dualmode')
    gradle.write_text(text, encoding='utf-8')
    manifest = APP / 'android/app/src/main/AndroidManifest.xml'
    text = manifest.read_text(encoding='utf-8').replace('MagicVision 4 clases candidato', 'MagicVision Dual')
    manifest.write_text(text, encoding='utf-8')
    report = dict(
        application_id='com.example.mi_app.dualmode', version='1.2.0+7',
        default_mode='essential', optional_mode='complete',
        detector4_export_report=str(RUN / 'export/export_report.json'),
        detector4_source_sha256=export['checkpoint_sha256'],
        epochs_completed=100, selected_thresholds=thresholds,
        threshold_rule=policy['selection_rule'],
        threshold_selection_is_independent_evaluation=False,
        detector22_preserved=True, stable_sources_modified=False,
        phone_validated=False,
        files={str(path.relative_to(APP)).replace('\\', '/'):
               {'sha256': sha(path), 'bytes': path.stat().st_size}
               for directory in (four, full) for path in sorted(directory.iterdir())},
    )
    write(APP.parent / 'dual_model_assets.json', report)
    print(json.dumps({'version': report['version'], 'thresholds': thresholds, 'graphs': 2, 'default': 'essential'}, indent=2))


if __name__ == '__main__':
    main()

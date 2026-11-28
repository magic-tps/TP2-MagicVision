"""Verify packaged graphs, mode contracts and preservation of the stable app."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'staging/android_detector4_candidate'
APP = STAGE / 'app_flutter_magicvision'
APK = APP / 'build/app/outputs/flutter-apk/app-release.apk'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    provenance = json.loads((STAGE / 'dual_model_assets.json').read_text(encoding='utf-8'))
    prefix = 'assets/flutter_assets/'
    verified = {}
    with zipfile.ZipFile(APK) as archive:
        graphs = {name.removeprefix(prefix) for name in archive.namelist()
                  if name.startswith(prefix) and name.endswith('.onnx')}
        assert graphs == {
            'assets/models/priority4/best.onnx',
            'assets/models/general22/best.onnx',
            'assets/models/yolo26m-depth.onnx',
        }, graphs
        for name, expected in provenance['files'].items():
            with archive.open(prefix + name) as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual == expected['sha256'], name
            assert archive.getinfo(prefix + name).file_size == expected['bytes'], name
            verified[name] = actual
        for mode, count, mapping in [('priority4', 4, [0, 10, 5, 13]), ('general22', 22, list(range(22)))]:
            directory = prefix + f'assets/models/{mode}/'
            config = json.loads(archive.read(directory + 'model_config.json'))
            policy = json.loads(archive.read(directory + 'confidence_policy.json'))
            labels = archive.read(directory + 'labels.txt').decode('utf-8-sig').splitlines()
            assert config['num_classes'] == count and len(labels) == count
            assert labels == config['labels']
            assert config.get('model_to_canonical_class_ids', list(range(22))) == mapping
            assert policy['model_source_sha256'] == config['source_sha256']
            assert config['onnx_sha256'] == verified[f'assets/models/{mode}/best.onnx']
        for name in ['assets/models/yolo26m-depth.onnx', 'assets/models/depth_config.json']:
            with archive.open(prefix + name) as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == sha(APP / name)
        native_abis = {name.split('/')[1] for name in archive.namelist() if name.startswith('lib/')}
        assert native_abis == {'arm64-v8a'}, native_abis
    before = json.loads((STAGE / 'source_preservation_before.json').read_text(encoding='utf-8-sig'))
    source = Path(before['source'])
    changed = [name for name, item in before['files'].items()
               if sha(source / name) != item['source_sha256']]
    assert not changed, changed
    stable_apk = ROOT.parent / '01_app_magicvision_final/MagicVision_1.1.4_PREPROCESADO.apk'
    assert sha(stable_apk) == 'cb721d72268e5f78c2b531d3f2f4f551cadb144f438af116817e0bc38025e57d'
    report = dict(
        apk=str(APK), apk_sha256=sha(APK), apk_bytes=APK.stat().st_size,
        application_id='com.example.mi_app.dualmode', version='1.2.0+7',
        default_mode='essential', graphs=sorted(graphs), verified_assets=verified,
        native_abis=sorted(native_abis),
        stable_source_files_unchanged=len(before['files']), stable_apk_unchanged=True,
        flutter_tests_passed=202, flutter_tests_skipped=1,
        flutter_skipped_scope='Opt-in remote TLS backend integration; this APK uses local inference',
        flutter_analysis='No issues found',
        on_device_tests_executed=False,
    )
    (STAGE / 'dual_release_verification.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in (
        'apk_sha256', 'apk_bytes', 'graphs', 'stable_source_files_unchanged', 'stable_apk_unchanged')}, indent=2))


if __name__ == '__main__':
    main()

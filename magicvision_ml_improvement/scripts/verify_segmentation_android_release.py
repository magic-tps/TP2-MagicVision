"""Verify the shipped APK, real-mask provenance, tests and preview preservation."""
from pathlib import Path
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
APP = ROOT / 'staging/android_detector4_candidate/app_flutter_magicvision'
STAGE = ROOT / 'staging/segmentation_android_20261121'
APK = WORKSPACE / '01_app_magicvision_final/MagicVision_1.4.0_SEGMENTACION.apk'
LOGS = APP / 'tools/local_inference/artifacts'


def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        return digest(stream)


def log(name):
    data = (LOGS / name).read_bytes()
    return data.decode('utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')


def main():
    assert APK.is_file()
    assert sha(APK) == sha(APP / 'build/app/outputs/flutter-apk/app-release.apk')
    assert sha(WORKSPACE / '01_app_magicvision_final/MagicVision_1.3.1_CAMARA_COMPLETA.apk') == '709e1504a13d7f239f593c643a9b5405a2ae5ba9c5acb478d3c15ab27b27bcae'
    prefix = 'assets/flutter_assets/'
    models = {}
    with zipfile.ZipFile(APK) as archive:
        names = archive.namelist()
        assert {name.split('/')[1] for name in names if name.startswith('lib/')} == {'arm64-v8a'}
        for folder, filename in [('priority4', 'best.onnx'), ('general22', 'best.onnx'),
                                 ('priority4_segmentation', 'semantic.onnx')]:
            base = f'assets/models/{folder}/'
            config = json.loads(archive.read(prefix + base + 'model_config.json'))
            with archive.open(prefix + base + filename) as stream:
                actual = digest(stream)
            assert actual == config['onnx_sha256']
            assert actual == sha(APP / base / filename)
            models[folder] = {'sha256': actual, 'input': config['input'], 'output': config['output']}
        config = json.loads(archive.read(prefix + 'assets/models/depth_config.json'))
        with archive.open(prefix + 'assets/models/yolo26m-depth.onnx') as stream:
            assert digest(stream) == config['onnx_sha256']
        with zipfile.ZipFile(WORKSPACE / '01_app_magicvision_final/MagicVision_1.3.1_CAMARA_COMPLETA.apk') as previous:
            preserved = [name for name in names if name.startswith(prefix + 'assets/models/')
                         and not name.startswith(prefix + 'assets/models/priority4_segmentation/')]
            for name in preserved:
                with archive.open(name) as current, previous.open(name) as old:
                    assert digest(current) == digest(old), name
    assert models['priority4_segmentation']['output']['shape'] == [1, 4, 80, 80]
    with zipfile.ZipFile(STAGE / 'sources_before_segmentation_1.3.1.zip') as backup:
        preview_sources = [name for name in backup.namelist() if name.startswith('lib/camera/')]
        preview_sources.append('lib/ui/detection_geometry.dart')
        for name in preview_sources:
            assert backup.read(name) == (APP / name).read_bytes(), name
    tests = log('segmentation_full_tests.log')
    assert 'All tests passed!' in tests and '[E]' not in tests
    completed = re.findall(r'\+(\d+)(?: ~(\d+))?: All tests passed!', tests)
    assert completed, 'Cannot determine Flutter test result'
    assert 'No issues found!' in log('segmentation_analyze.log')
    assert 'BUILD SUCCESSFUL' in log('segmentation_native_unit_tests.log')
    suites = [ET.parse(path).getroot() for path in
              (APP / 'build/app/test-results/testReleaseUnitTest').glob('TEST-*.xml')]
    assert suites and all(int(suite.attrib['failures']) == 0 and int(suite.attrib['errors']) == 0 for suite in suites)
    native_count = sum(int(suite.attrib['tests']) for suite in suites)
    parity = json.loads((APP / 'build/semantic_review/decoder_parity.json').read_text(encoding='utf-8'))
    assert parity['different_pixels'] == 0 and parity['pixels'] == 273280
    badging = log('segmentation_apk_badging.txt')
    assert "name='com.example.mi_app.dualmode'" in badging
    assert "versionCode='10'" in badging and "versionName='1.4.0'" in badging
    assert "application-label:'MagicVision'" in badging
    assert 'Verified using' in log('segmentation_apk_signature.txt')
    result = {
        'apk': str(APK), 'apk_sha256': sha(APK), 'version': '1.4.0+10',
        'flutter_tests_passed': int(completed[-1][0]),
        'flutter_tests_skipped': int(completed[-1][1] or 0),
        'native_tests_passed': native_count, 'models': models,
        'previous_model_assets_preserved': len(preserved),
        'camera_sources_and_geometry_preserved': preview_sources,
        'actual_onnx_decoder_parity': parity,
        'phone_validation': 'Not performed in this release verification; ADB device unavailable at build time',
        'scope': 'Build, packaging, unit tests and actual ONNX pixel parity; not an accuracy evaluation or phone FPS measurement',
    }
    (STAGE / 'release_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    APK.with_suffix(APK.suffix + '.sha256').write_text(result['apk_sha256'] + '  ' + APK.name + '\n', encoding='ascii')
    print(json.dumps({key: result[key] for key in ['apk','apk_sha256','flutter_tests_passed','native_tests_passed']}))


if __name__ == '__main__':
    main()

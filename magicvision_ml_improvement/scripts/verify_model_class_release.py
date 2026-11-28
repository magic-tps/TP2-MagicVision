"""Verify the class-selection APK and preservation of all deployed models."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'staging/android_detector4_candidate/app_flutter_magicvision'
STAGE = ROOT / 'staging/per_model_classes_20261121'
FINAL = ROOT.parent / '01_app_magicvision_final'
APK = FINAL / 'MagicVision_1.4.1_CLASES_POR_MODELO.apk'
LOGS = APP / 'tools/local_inference/artifacts'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def log(name):
    raw = (LOGS / name).read_bytes()
    return raw.decode('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')


def main():
    previous = FINAL / 'MagicVision_1.4.0_SEGMENTACION.apk'
    assert sha(previous) == 'f49f58d14964a28b640f3ba7350642798c96b7a8f9d0221cb7bb5143c472771d'
    assert sha(APK) == sha(APP / 'build/app/outputs/flutter-apk/app-release.apk')
    model_assets = []
    with zipfile.ZipFile(previous) as old, zipfile.ZipFile(APK) as new:
        for name in old.namelist():
            if not name.startswith('assets/flutter_assets/assets/models/'):
                continue
            with old.open(name) as first, new.open(name) as second:
                assert hashlib.file_digest(first, 'sha256').hexdigest() == hashlib.file_digest(second, 'sha256').hexdigest(), name
            model_assets.append(name)
        assert {name.split('/')[1] for name in new.namelist() if name.startswith('lib/')} == {'arm64-v8a'}
    with zipfile.ZipFile(STAGE / 'sources_before_class_selection_1.4.0.zip') as backup:
        unchanged = [name for name in backup.namelist() if
                     name.startswith(('lib/camera/', 'android/app/src/', 'assets/models/'))
                     or name in ['lib/ui/detection_geometry.dart', 'lib/ui/semantic_segmentation_overlay.dart',
                                 'lib/core/services/local_object_detection_service.dart',
                                 'lib/core/services/local_semantic_processing.dart']]
        for name in unchanged:
            assert backup.read(name) == (APP / name).read_bytes(), name
    tests = log('model_classes_full_tests.log')
    assert 'All tests passed!' in tests and '[E]' not in tests
    count = re.findall(r'\+(\d+)(?: ~(\d+))?: All tests passed!', tests)[-1]
    assert 'No issues found!' in log('model_classes_analyze.log')
    previous_verification = json.loads((ROOT / 'staging/segmentation_android_20261121/release_verification.json').read_text(encoding='utf-8'))
    assert previous_verification['native_tests_passed'] == 11
    badging = log('model_classes_apk_badging.txt')
    for expected in ["name='com.example.mi_app.dualmode'", "versionName='1.4.1'", "versionCode='11'", "application-label:'MagicVision'"]:
        assert expected in badging
    assert 'Verified using' in log('model_classes_apk_signature.txt')
    result = {
        'version': '1.4.1+11', 'apk': str(APK), 'apk_sha256': sha(APK),
        'flutter_tests_passed': int(count[0]), 'flutter_tests_skipped': int(count[1] or 0),
        'unchanged_native_prior_tests_passed': previous_verification['native_tests_passed'],
        'model_assets_identical_to_1_4_0': model_assets,
        'capture_inference_native_sources_preserved': unchanged,
        'phone_validation': 'Not performed; no device detected by ADB at build time',
    }
    (STAGE / 'release_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    APK.with_suffix('.apk.sha256').write_text(result['apk_sha256'] + '  ' + APK.name + '\n', encoding='ascii')
    print(json.dumps({key: result[key] for key in ['version', 'apk_sha256','flutter_tests_passed','unchanged_native_prior_tests_passed']}))


if __name__ == '__main__':
    main()

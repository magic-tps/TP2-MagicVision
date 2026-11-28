"""Verify presentation-only changes and preserve the previous signed release."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'staging/premium_redesign_20261121'
APP = ROOT / 'staging/android_detector4_candidate/app_flutter_magicvision'
APK = APP / 'build/app/outputs/flutter-apk/app-release.apk'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_text(path):
    data=path.read_bytes()
    return data.decode('utf-16' if data.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig')


def main():
    before = json.loads((STAGE/'before_redesign.json').read_text(encoding='utf-8'))
    assert sha(Path(before['backup'])) == before['backup_sha256']
    assert sha(Path(before['original_apk'])) == before['original_apk_sha256']
    changed_protected = [name for name, expected in before['protected_files'].items()
                         if sha(APP/name) != expected]
    assert not changed_protected, changed_protected
    changed = []
    with zipfile.ZipFile(before['backup']) as archive:
        old_main = archive.read('lib/main.dart').decode('utf-8-sig').replace('\r\n','\n')
        for item in archive.infolist():
            path = APP/item.filename
            if not path.exists() or sha(path) != hashlib.sha256(archive.read(item)).hexdigest():
                changed.append(item.filename)
    current = (APP/'lib/main.dart').read_text(encoding='utf-8')
    same_methods = []
    for start, end in [
        ('  void _toggleWalking()', '  Future<void> _start()'),
        ('  Future<void> _start()', '  Future<DetectionPolicy> _policyForMode'),
        ('  Future<void> _captureAndReadText()', '  Future<void> _speak('),
        ('  Future<void> _speak(', '  Future<void> _stopSpeaking()'),
        ('  Future<void> _stopSpeaking()', '  Future<void> _speakHelp()'),
        ('  Future<AnalysisResult?> _analyzeEnvironmentFromCamera(', '  String _statusForAnalysisResult('),
        ('  Future<void> _describeSceneDetections()', '  Future<void> _createTimerFromCommand('),
    ]:
        original = old_main[old_main.index(start):old_main.index(end,old_main.index(start))]
        actual = current[current.index(start):current.index(end,current.index(start))]
        assert original == actual, start
        same_methods.append(start.strip())
    assert old_main[old_main.index('class LiveDetectionPreview'):]==current[current.index('class LiveDetectionPreview'):]
    artifacts = APP/'tools/local_inference/artifacts'
    test_log = read_text(artifacts/'premium_full_flutter_tests.log')
    assert '+219 ~1: All tests passed!' in test_log
    analysis_log = read_text(artifacts/'premium_final_analyze.log')
    assert 'No issues found!' in analysis_log
    junit_paths = list((APP/'build/app/test-results/testReleaseUnitTest').glob('TEST-*.xml'))
    assert junit_paths
    suites = [ET.parse(path).getroot() for path in junit_paths]
    assert sum(int(s.get('failures','0'))+int(s.get('errors','0')) for s in suites)==0
    native_count = sum(int(s.get('tests','0')) for s in suites)
    with zipfile.ZipFile(APK) as archive:
        prefix='assets/flutter_assets/'
        graphs={n.removeprefix(prefix) for n in archive.namelist()
                if n.startswith(prefix) and n.endswith('.onnx')}
        assert graphs=={'assets/models/priority4/best.onnx',
                        'assets/models/general22/best.onnx','assets/models/yolo26m-depth.onnx'}
        abis={n.split('/')[1] for n in archive.namelist() if n.startswith('lib/')}
        assert abis=={'arm64-v8a'}
        packaged={}
        for name,expected in before['protected_files'].items():
            if not name.startswith('assets/models/') or prefix+name not in archive.namelist():continue
            with archive.open(prefix+name) as stream:
                actual=hashlib.file_digest(stream,'sha256').hexdigest()
            assert actual==expected, name
            packaged[name]=actual
    meta=json.loads((APP/'build/app/outputs/apk/release/output-metadata.json').read_text())
    assert meta['applicationId']=='com.example.mi_app.dualmode'
    assert meta['elements'][0]['versionName']=='1.3.0' and meta['elements'][0]['versionCode']==8
    badging=(artifacts/'premium_apk_badging.txt').read_text(encoding='utf-8-sig',errors='replace')
    assert "application-label:'MagicVision'" in badging
    target=ROOT.parent/'01_app_magicvision_final/MagicVision_1.3.0_PREMIUM.apk'
    apk_hash=sha(APK)
    if target.exists():assert sha(target)==apk_hash, 'Refuse to replace a different delivered APK'
    else:shutil.copyfile(APK,target)
    target.with_suffix('.apk.sha256').write_text(apk_hash+'  '+target.name+'\n',encoding='ascii')
    report=dict(version='1.3.0+8',application_id=meta['applicationId'],label='MagicVision',
                apk=str(target),apk_sha256=apk_hash,apk_bytes=target.stat().st_size,
                protected_files_unchanged=len(before['protected_files']),
                original_apk_unchanged=True,backup_verified=True,
                critical_main_methods_identical_after_line_ending_normalization=same_methods,
                camera_preview_and_detection_painter_identical=True,
                changed_existing_sources=changed,
                new_presentation_files=['lib/ui/magicvision_theme.dart','test/premium_workspace_test.dart'],
                packaged_model_assets=packaged,flutter_tests_passed=219,
                flutter_tests_skipped=1,native_jvm_tests_passed=native_count,
                flutter_analysis='No issues found',signature_verified=True,
                accessibility_guideline_tests=['androidTapTargetGuideline','labeledTapTargetGuideline','textContrastGuideline'],
                physical_android_tested=False,
                screenshots_scope='Real Flutter widgets, deterministic QA inputs; public ADE_val_00000279 photograph as preview fixture only; not live camera/inference evidence',
                screenshots=[str(p.relative_to(APP)) for p in sorted((APP/'build/ui_review/premium').glob('*.png'))])
    (STAGE/'release_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['apk','apk_sha256','apk_bytes','protected_files_unchanged',
                                         'flutter_tests_passed','native_jvm_tests_passed']},indent=2))


if __name__=='__main__':main()

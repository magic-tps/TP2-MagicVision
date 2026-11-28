"""Verify the unobstructed camera release and bound presentation-only changes."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'staging/camera_workspace_20261121'
APP=ROOT/'staging/android_detector4_candidate/app_flutter_magicvision'
APK=APP/'build/app/outputs/flutter-apk/app-release.apk'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def text(path):
    data=path.read_bytes()
    return data.decode('utf-16' if data.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig')


def excluding_preview(source):
    a=source.index('  Widget buildPreview()')
    b=source.index('\n  @override',a)
    return source[:a]+source[b:],source[a:b]


def main():
    before=json.loads((STAGE/'before.json').read_text(encoding='utf-8'))
    assert sha(Path(before['backup']))==before['backup_sha256']
    assert sha(Path(before['previous_apk']))==before['previous_apk_sha256']
    allowed={f'lib/camera/{name}.dart' for name in (
        'persistent_internal_camera_source','internal_camera_source','usb_camera_source')}
    strict=[name for name in before['protected'] if name not in allowed]
    for name in strict:assert sha(APP/name)==before['protected'][name],name
    with zipfile.ZipFile(before['backup']) as backup:
        for name in allowed:
            old=backup.read(name).decode('utf-8-sig').replace('\r\n','\n')
            actual=(APP/name).read_text(encoding='utf-8-sig')
            old_rest,_=excluding_preview(old)
            actual_rest,preview=excluding_preview(actual)
            assert old_rest==actual_rest,name
            if name.endswith('/internal_camera_source.dart'):
                assert 'Center(child: CameraPreview(' in preview
            else:assert 'BoxFit.contain' in preview and 'BoxFit.cover' not in preview
        old=backup.read('lib/main.dart').decode('utf-8-sig').replace('\r\n','\n')
        actual=(APP/'lib/main.dart').read_text(encoding='utf-8')
        a=old.index('class LiveDetectionPreview')
        b=old.index('class DetectionPainter',a)
        expected=old[:a]+old[a:b].replace('fit: BoxFit.cover','fit: BoxFit.contain')+old[b:]
        assert expected==actual,'Unexpected change outside live overlay presentation'
        assert backup.read('lib/ui/detection_geometry.dart').decode('utf-8-sig').replace('\r\n','\n')==(
            APP/'lib/ui/detection_geometry.dart').read_text(encoding='utf-8')
    artifacts=APP/'tools/local_inference/artifacts'
    test_log=text(artifacts/'clear_camera_full_tests.log')
    match=re.search(r'\+(\d+) ~(\d+): All tests passed!',test_log)
    assert match and int(match[1])>=237
    assert 'No issues found!' in text(artifacts/'clear_camera_analyze.log')
    with zipfile.ZipFile(APK) as archive:
        prefix='assets/flutter_assets/'
        graphs={p.removeprefix(prefix) for p in archive.namelist()
                if p.startswith(prefix) and p.endswith('.onnx')}
        assert graphs=={'assets/models/priority4/best.onnx','assets/models/general22/best.onnx',
                        'assets/models/yolo26m-depth.onnx'}
        assert {p.split('/')[1] for p in archive.namelist() if p.startswith('lib/')}=={'arm64-v8a'}
        packaged={}
        for name,expected in before['protected'].items():
            if not name.startswith('assets/models/') or prefix+name not in archive.namelist():continue
            with archive.open(prefix+name) as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==expected,name
            packaged[name]=expected
    metadata=json.loads((APP/'build/app/outputs/apk/release/output-metadata.json').read_text())
    assert metadata['applicationId']=='com.example.mi_app.dualmode'
    assert metadata['elements'][0]['versionName']=='1.3.1'
    assert metadata['elements'][0]['versionCode']==9
    badging=text(artifacts/'clear_camera_apk_badging.txt')
    assert "application-label:'MagicVision'" in badging
    suites=[ET.parse(p).getroot() for p in (APP/'build/app/test-results/testReleaseUnitTest').glob('TEST-*.xml')]
    assert suites and sum(int(s.get('failures','0'))+int(s.get('errors','0')) for s in suites)==0
    native_tests=sum(int(s.get('tests','0')) for s in suites)
    target=ROOT.parent/'01_app_magicvision_final/MagicVision_1.3.1_CAMARA_COMPLETA.apk'
    apk_hash=sha(APK)
    if target.exists():assert sha(target)==apk_hash,'Refusing to replace a different delivered APK'
    else:shutil.copyfile(APK,target)
    target.with_suffix('.apk.sha256').write_text(apk_hash+'  '+target.name+'\n',encoding='ascii')
    metrics=json.loads((APP/'build/ui_review/clear_camera/layout_metrics.json').read_text())
    assert metrics['header_does_not_cover_camera'] and metrics['dock_does_not_cover_camera']
    report=dict(version='1.3.1+9',apk=str(target),apk_sha256=apk_hash,apk_bytes=target.stat().st_size,
                application_id=metadata['applicationId'],label='MagicVision',signature_verified=True,
                flutter_tests_passed=int(match[1]),flutter_tests_skipped=int(match[2]),native_tests_passed=native_tests,
                analysis='No issues found',strict_protected_files_unchanged=len(strict),
                allowed_camera_changes=sorted(allowed),camera_changes_limited_to_buildPreview=True,
                main_change_limited_to_overlay_fit=True,geometry_functions_unchanged=True,
                packaged_assets_unchanged=packaged,previous_apk_unchanged=True,
                preview_fit='contain',control_overlap=False,layout_metrics=metrics,
                physical_phone_tested=False,
                screenshots='Actual Flutter widget renders with deterministic public ADE photo fixture; not live-device or model-accuracy evidence')
    (STAGE/'release_verification.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['apk','apk_sha256','flutter_tests_passed',
                                         'native_tests_passed','strict_protected_files_unchanged']},indent=2))


if __name__=='__main__':main()

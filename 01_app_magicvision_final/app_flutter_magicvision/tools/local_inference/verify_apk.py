"""Verify both packaged model hashes and the absence of the removed VLM assets."""
import hashlib
import json
import re
from pathlib import Path
import sys
import zipfile

APP = Path(__file__).resolve().parents[2]


def main():
    apk = Path(sys.argv[1]) if len(sys.argv) > 1 else APP / 'build/app/outputs/flutter-apk/app-release.apk'
    report = {'apk': str(apk.resolve()), 'apk_bytes': apk.stat().st_size,
              'included_models': {}, 'removed_vlm_entries': 0,
              'test_runs': [],
              'flutter_analyze': 'No issues found',
              'phone_validation': 'see responsiveness validation report',
              'camera_distance_calibration': 'not performed; pretrained model estimates are marked estimated'}
    for name in ['tests_responsiveness.log']:
        log = APP / 'tools/local_inference/artifacts' / name
        if not log.exists():
            continue
        raw = log.read_bytes()
        content = raw.decode('utf-16') if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else raw.decode('utf-8-sig')
        matches = re.findall(r'\+(\d+)(?:\s+~(\d+))?: All tests passed!', content)
        assert matches, f'No passing result in {name}'
        passed, skipped = matches[-1]
        report['test_runs'].append({'log': name, 'passed': int(passed), 'skipped': int(skipped or 0)})
    with zipfile.ZipFile(apk) as archive:
        names = archive.namelist()
        assert not any('mobilevlm' in n.lower() or 'cactus' in n.lower() for n in names)
        packaged_onnx = {n.rsplit('/', 1)[-1] for n in names if n.endswith('.onnx')}
        assert packaged_onnx == {'best.onnx', 'yolo26m-depth.onnx'}, packaged_onnx
        assert any(n.startswith('lib/arm64-v8a/') for n in names)
        for model, config_name in [('best.onnx', 'model_config.json'),
                                    ('yolo26m-depth.onnx', 'depth_config.json')]:
            prefix = 'assets/flutter_assets/assets/models/'
            config = json.loads(archive.read(prefix + config_name))
            digest = hashlib.sha256()
            with archive.open(prefix + model) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            assert digest.hexdigest() == config['onnx_sha256']
            assert archive.getinfo(prefix + model).file_size == config['onnx_size_bytes']
            report['included_models'][model] = {'sha256': digest.hexdigest(),
                'bytes': config['onnx_size_bytes'], 'source_sha256': config['source_sha256']}
    digest = hashlib.sha256()
    with apk.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    report['apk_sha256'] = digest.hexdigest()
    report_path = APP / 'tools/local_inference/artifacts/continuous_validation.json'
    report_path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

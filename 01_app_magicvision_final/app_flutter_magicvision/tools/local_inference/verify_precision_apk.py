"""Verify the delivered APK against the current model and confidence policy assets."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

APP = Path(__file__).resolve().parents[2]


def verify(apk):
    prefix = 'assets/flutter_assets/assets/models/'
    report = {'apk': str(Path(apk).resolve()), 'apk_bytes': Path(apk).stat().st_size,
              'models': {}, 'phone_validation': False}
    with zipfile.ZipFile(apk) as archive:
        for model, config in [('best.onnx', 'model_config.json'), ('yolo26m-depth.onnx', 'depth_config.json')]:
            settings = json.loads(archive.read(prefix + config))
            digest = hashlib.sha256()
            with archive.open(prefix + model) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != settings['onnx_sha256']:
                raise ValueError('Packaged model hash mismatch: ' + model)
            report['models'][model] = digest.hexdigest()
        for name in ('model_config.json', 'depth_config.json', 'confidence_policy.json', 'labels.txt'):
            if archive.read(prefix + name) != (APP / 'assets/models' / name).read_bytes():
                raise ValueError('Packaged configuration differs from current source: ' + name)
        policy = json.loads(archive.read(prefix + 'confidence_policy.json'))
        detector = json.loads(archive.read(prefix + 'model_config.json'))
        if policy['model_source_sha256'] != detector['source_sha256']:
            raise ValueError('Confidence policy belongs to another checkpoint')
        if set(policy['thresholds']) != set(detector['labels']):
            raise ValueError('Confidence policy label mismatch')
        if not all(.30 <= value < 1 for value in policy['thresholds'].values()):
            raise ValueError('Invalid confidence threshold')
        report['policy'] = policy
        report['arm64'] = any(n.startswith('lib/arm64-v8a/') for n in archive.namelist())
        if not report['arm64']:
            raise ValueError('ARM64 native libraries missing')
    with Path(apk).open('rb') as handle:
        report['apk_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    report['passed'] = True
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('apk', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.apk)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'apk_sha256': report['apk_sha256'],
                      'arm64': report['arm64'], 'phone_validation': False}))

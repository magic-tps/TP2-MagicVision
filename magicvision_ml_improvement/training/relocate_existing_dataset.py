"""Relocate prepared dataset paths, preserving original metadata and content hashes."""
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relocate(root):
    root = root.resolve()
    manifest = root / 'manifest.jsonl'
    config = root / 'data.yaml'
    evidence = root / 'preparation_report.json'
    report = json.loads(evidence.read_text(encoding='utf-8'))
    assert sha(manifest) == report['manifest_sha256'], 'Manifest integrity failed'
    assert sha(config) == report['yaml_sha256'], 'YAML integrity failed'
    lines = config.read_text(encoding='utf-8').splitlines()
    assert lines[0].startswith('path: '), 'Unexpected YAML layout'
    old = Path(lines[0][6:])
    if old == root:
        print('Dataset paths already match this computer.')
        return
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
    for row in rows:
        for key, directory, digest in [('image', 'images', 'sha256'), ('label', 'labels', 'input_label_sha256')]:
            relative = Path(row[key]).relative_to(old)
            assert relative.parts[:2] == (directory, row['split']), 'Unexpected split path'
            target = root / relative
            assert sha(target) == row[digest], f'Content integrity failed: {target}'
            row[key] = str(target)
    backup = root / 'before_relocation'
    backup.mkdir(exist_ok=False)
    for path in (manifest, config, evidence):
        shutil.copy2(path, backup / path.name)
    manifest.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    lines[0] = 'path: ' + root.as_posix()
    config.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    report['relocation'] = {'previous_root': str(old), 'current_root': str(root),
                            'previous_manifest_sha256': report['manifest_sha256'],
                            'previous_yaml_sha256': report['yaml_sha256']}
    report['manifest_sha256'] = sha(manifest)
    report['yaml_sha256'] = sha(config)
    evidence.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Relocated {len(rows)} records; all image and label hashes verified.')


if __name__ == '__main__':
    relocate(Path(__file__).resolve().parents[1] / 'datasets/campus22_full_existing_v1')

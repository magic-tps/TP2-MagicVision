"""Project reviewed Campus22 data into smaller, isolated candidate datasets.

Source splits and review evidence are preserved. No original label is edited.
Training is gated on complete review, independent train scenes and held-out coverage.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

import yaml
import campus22_schema as schema

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / 'configs/precision_reduced_v1.json'


def mapping(variant, policy_path=POLICY):
    policy = json.loads(Path(policy_path).read_text(encoding='utf-8'))
    variant_config = policy['variants'][variant]
    excluded = set(policy['excluded']) | set(variant_config['additional_excluded'])
    names = []
    old_to_new = {}
    for old, source in enumerate(schema.CLASSES):
        if source in excluded:
            continue
        target = policy['merge'].get(source, source)
        if target not in names:
            names.append(target)
        old_to_new[old] = names.index(target)
    return policy, variant_config['taxonomy'], names, old_to_new


def reviewed(row, image_hash, label_hash):
    return bool(row.get('review_status') == 'approved' and row.get('coverage_complete')
                and row.get('provenance_reviewed') and row.get('reviewer') and row.get('reviewed_at')
                and row.get('reviewed_image_sha256') == image_hash
                and row.get('reviewed_label_sha256') == label_hash)


def project(boxes, old_to_new):
    result = []
    seen = set()
    for box in boxes:
        if box[0] not in old_to_new:
            continue
        value = [old_to_new[box[0]], *box[1:]]
        key = tuple(value)
        if key not in seen:
            result.append(value)
            seen.add(key)
    return result


def prepare(manifest, output, variant='campus', include_inherited=False):
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Use a new candidate directory; existing work is not overwritten')
    policy, taxonomy, names, old_to_new = mapping(variant)
    source_rows = schema.read_manifest(manifest)
    rows, excluded = [], []
    out.mkdir(parents=True)
    for index, source in enumerate(source_rows):
        image, label = Path(source['image']), Path(source['label'])
        label_hash = schema.sha(label)
        # All source images were hashed when prepared; recheck every retained one.
        is_reviewed = reviewed(source, source['sha256'], label_hash)
        if not is_reviewed and not include_inherited:
            excluded.append({'id': source['id'], 'reason': 'complete_review_missing', 'split': source['split']})
            continue
        image_hash = schema.sha(image)
        if image_hash != source['sha256']:
            raise ValueError('Source image changed: ' + source['id'])
        expected_label = source.get('input_label_sha256')
        if expected_label and label_hash != expected_label:
            raise ValueError('Source labels changed: ' + source['id'])
        boxes = project(schema.read_labels(label), old_to_new)
        if not boxes and not is_reviewed:
            excluded.append({'id': source['id'], 'reason': 'unreviewed_empty_projection', 'split': source['split']})
            continue
        subset = source['split']
        if subset not in {'train', 'val', 'test'}:
            raise ValueError('Unknown split')
        image_dest = out / 'images' / subset / (image_hash + image.suffix.lower())
        label_dest = out / 'labels' / subset / (image_hash + '.txt')
        image_dest.parent.mkdir(parents=True, exist_ok=True)
        label_dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(image, image_dest)
        except OSError:
            shutil.copy2(image, image_dest)
        schema.write_labels(label_dest, boxes)
        row = {**source, 'image': str(image_dest), 'label': str(label_dest),
               'taxonomy': taxonomy, 'source_image': str(image.resolve()), 'source_label': str(label.resolve()),
               'source_taxonomy': schema.TAXONOMY, 'source_label_sha256': label_hash,
               'projected_label_sha256': schema.sha(label_dest), 'projection_policy_sha256': schema.sha(POLICY),
               'derived_from_complete_review': is_reviewed, 'verified_negative': bool(not boxes and is_reviewed),
               'annotation_usage': 'reviewed_projection' if is_reviewed else 'inherited_projection'}
        # Original review hashes/reviewer/date are retained; no new approval is fabricated.
        rows.append(row)
        if index % 3000 == 0:
            print(f'Preparando {variant}: {index + 1}/{len(source_rows)}', flush=True)
    schema.write_manifest(out / 'manifest.jsonl', rows)
    schema.write_manifest(out / 'excluded.jsonl', excluded)
    config = {'path': str(out), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
              'names': dict(enumerate(names))}
    (out / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    schema.save_json(out / 'projection.json', {
        'schema_version': 1, 'taxonomy': taxonomy, 'variant': variant, 'names': names,
        'old_to_new': old_to_new, 'source_manifest': str(Path(manifest).resolve()),
        'source_manifest_sha256': schema.sha(manifest), 'policy_sha256': schema.sha(POLICY),
        'manifest_sha256': schema.sha(out / 'manifest.jsonl'), 'data_sha256': schema.sha(out / 'data.yaml'),
        'include_inherited': include_inherited, 'records': len(rows), 'excluded': len(excluded),
        'created_at': datetime.now(timezone.utc).isoformat(),
        'minimum_reviewed_train_scenes': policy['minimum_reviewed_train_scenes'],
    })
    result = check(out / 'data.yaml')
    schema.save_json(out / 'preflight.json', result)
    return result


def check(data):
    root = Path(data).resolve().parent
    report = json.loads((root / 'projection.json').read_text(encoding='utf-8'))
    config = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    rows = schema.read_manifest(root / 'manifest.jsonl')
    errors = []
    for file, key in [('manifest.jsonl', 'manifest_sha256'), ('data.yaml', 'data_sha256')]:
        if schema.sha(root / file) != report[key]:
            errors.append(file + ' changed since projection')
    if schema.sha(POLICY) != report['policy_sha256']:
        errors.append('Projection policy changed')
    if schema.sha(report['source_manifest']) != report['source_manifest_sha256']:
        errors.append('Source manifest changed since projection')
    names = report['names']
    if config['names'] != dict(enumerate(names)) or Path(config['path']).resolve() != root:
        errors.append('Dataset path or labels changed')
    counts = {s: Counter() for s in ('train', 'val', 'test')}
    independent = {name: set() for name in names}
    unreviewed = 0
    seen_hashes, declared_paths = set(), set()
    groups = {}
    for row in rows:
        image, label = Path(row['image']), Path(row['label'])
        subset = row['split']
        if subset not in counts:
            errors.append('Unknown split: ' + row['id'])
            continue
        if (not image.is_relative_to(root / 'images' / subset) or
                not label.is_relative_to(root / 'labels' / subset)):
            errors.append('Files outside candidate split: ' + row['id'])
        if row['sha256'] in seen_hashes:
            errors.append('Duplicate image: ' + row['id'])
        seen_hashes.add(row['sha256'])
        declared_paths.add(image.resolve())
        if schema.sha(image) != row['sha256'] or schema.sha(label) != row['projected_label_sha256']:
            errors.append('Candidate content changed: ' + row['id'])
        source_label_hash = schema.sha(row['source_label'])
        complete = reviewed(row, row['sha256'], source_label_hash)
        if not complete:
            unreviewed += 1
        boxes = schema.read_labels(label)
        if any(b[0] >= len(names) for b in boxes):
            errors.append('Class ID outside reduced contract: ' + row['id'])
            continue
        if not boxes and not (complete and row['verified_negative']):
            errors.append('Unverified negative: ' + row['id'])
        present = {names[b[0]] for b in boxes}
        counts[subset].update(present)
        if subset == 'train' and complete:
            for name in present:
                independent[name].add(row.get('derived_from', row['sha256']))
        group = row.get('group_id') or row.get('group') or row['sha256']
        if group in groups and groups[group] != subset:
            errors.append('Source group crosses partitions: ' + str(group))
        groups[group] = subset
        if row.get('resolved_split', subset) != subset:
            errors.append('Source split changed: ' + row['id'])
        original = row.get('original_split')
        rank = {'train': 0, 'val': 1, 'test': 2}
        if original in rank and rank[subset] < rank[original]:
            errors.append('Original holdout moved to training: ' + row['id'])
    disk = {p.resolve() for p in (root / 'images').rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}}
    if disk != declared_paths:
        errors.append('Image folder differs from manifest')
    if len(rows) != report['records']:
        errors.append('Record count changed')
    try:
        for cluster in schema.duplicate_groups(rows):
            if len({rows[i]['split'] for i in cluster}) > 1:
                errors.append('Related images cross partitions: ' + rows[cluster[0]]['id'])
    except (KeyError, ValueError) as exc:
        errors.append('Invalid grouping evidence: ' + str(exc))
    if unreviewed:
        errors.append(f'{unreviewed} images still require complete annotation review')
    missing = {s: [name for name in names if not counts[s][name]] for s in counts}
    for subset, absent in missing.items():
        if absent:
            errors.append(subset + ': no reviewed coverage for ' + ', '.join(absent))
    priority = {'person', 'stairs', 'pothole', 'curb_step', 'door', 'ramp', 'construction_barrier', 'trash_can', 'cone'}
    for name in sorted(priority & set(names)):
        if len(independent[name]) < report['minimum_reviewed_train_scenes']:
            errors.append(f'{name}: {len(independent[name])}/{report["minimum_reviewed_train_scenes"]} distinct reviewed train images')
    return {'ready': not errors, 'training_started': False, 'taxonomy': report['taxonomy'],
            'data': str(Path(data).resolve()), 'names': names, 'records': len(rows), 'unreviewed_images': unreviewed,
            'images_by_split': dict(Counter(r['split'] for r in rows)),
            'images_per_class_by_split': {s: dict(v) for s, v in counts.items()},
            'independent_reviewed_train_images': {n: len(v) for n, v in independent.items()},
            'missing_classes_by_split': missing, 'errors': errors,
            'note': 'Projection and review checks do not demonstrate detection accuracy.'}


def train(data, weights, epochs=100):
    result = check(data)
    schema.save_json(Path(data).parent / 'preflight.json', result)
    if not result['ready']:
        return result
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise ValueError('CUDA is required; CPU training was not started')
    model = YOLO(str(weights), task='detect')
    config = yaml.safe_load((ROOT / 'training/campus22_yolo26.yaml').read_text(encoding='utf-8'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    sys.path.insert(0, str(ROOT / 'training'))
    from training_progress import TrainingProgress
    summary = TrainingProgress().run(model, **{
        **config['train'], 'epochs': epochs, 'data': str(Path(data).resolve()), 'device': 0,
        'project': str(ROOT / 'training/runs'), 'name': result['taxonomy'] + '_' + stamp,
        'exist_ok': False,
    })
    return {**result, 'training_started': True, 'training_summary': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'check', 'train'])
    parser.add_argument('--manifest', type=Path, default=ROOT / 'datasets/campus22_full_existing_v1/manifest.jsonl')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--variant', choices=['campus', 'indoors'], default='campus')
    parser.add_argument('--include-inherited', action='store_true')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--weights', type=Path, default=ROOT / 'models/yolo26m.pt')
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()
    if args.command == 'prepare':
        if not args.output:
            parser.error('--output required')
        result = prepare(args.manifest, args.output, args.variant, args.include_inherited)
    elif args.command == 'check':
        if not args.data:
            parser.error('--data required')
        result = check(args.data)
        schema.save_json(args.data.parent / 'preflight.json', result)
    else:
        if not args.data:
            parser.error('--data required')
        result = train(args.data, args.weights, args.epochs)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result['ready'] else 2


if __name__ == '__main__':
    raise SystemExit(main())

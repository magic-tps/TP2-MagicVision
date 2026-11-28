"""Restore original ADE background/class replay without changing fixed benchmarks.

Only original official-training photographs enter training. All members of a
cross-split exact/pHash<=4 cluster are quarantined. The previous 580/463 benchmark
lists remain separately saved for fair external comparisons; training validation
can exclude additional contaminated candidates discovered by the broader search.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import imagehash
import numpy as np
from PIL import Image
import yaml

from verified_data import (ADE_ARCHIVE, ADE_SHA, POLICY, ROOT, cross_split_quarantine,
                           read, remap_ade150, rows, sha, verify_dataset as verify_ade)
from public_priority_segmentation import ADE_IDS, save_json


def link_or_write(existing, target, payload):
    target.parent.mkdir(parents=True, exist_ok=True)
    if existing.is_file() and sha(existing) == hashlib.sha256(payload).hexdigest():
        os.link(existing, target)
    else:
        target.write_bytes(payload)


def prepare(output, workers=8):
    if sha(ADE_ARCHIVE) != ADE_SHA:
        raise ValueError('Original MIT archive changed')
    policy = read(POLICY)
    if policy['automatic_proposals_allowed_for_training']:
        raise ValueError('Unexpected source policy')
    prior = ROOT / 'datasets/verified_ade150_v1'
    previous = rows(prior / 'manifest.jsonl')
    prior_prep = read(prior / 'preparation.json')
    if sha(prior / 'manifest.jsonl') != prior_prep['manifest_sha256']:
        raise ValueError('Fixed previous benchmark changed')
    fixed = {r['id']: r for r in previous if r['split'] != 'train'}
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh immutable dataset version')
    out.mkdir(parents=True)
    extracted = ROOT / 'datasets/public_segmented_sources/ade20k/ADEChallengeData2016'
    all_unknown = []
    prepared = []
    histogram = Counter()
    with zipfile.ZipFile(ADE_ARCHIVE) as archive:
        members = sorted(n for n in archive.namelist() if '/annotations/' in n and n.endswith('.png'))
        def one(mask_member):
            sid = Path(mask_member).stem
            source_split = mask_member.split('/annotations/', 1)[1].split('/')[0]
            split = 'train' if source_split == 'training' else fixed.get(sid, {}).get('split', 'validation_background')
            image_member = mask_member.replace('/annotations/', '/images/').replace('.png', '.jpg')
            mask_payload = archive.read(mask_member)
            photo_payload = archive.read(image_member)
            with Image.open(io.BytesIO(mask_payload)) as im:
                original = np.array(im)
            mapped = remap_ade150(original)
            if not np.any(mapped != 255):
                return None, sid, []
            with Image.open(io.BytesIO(photo_payload)) as im:
                rgb = np.array(im.convert('RGB'))
                orientation = im.getexif().get(274, 1)
            if rgb.shape[:2] != mapped.shape:
                raise ValueError('Source photo and mask coordinates differ: ' + sid)
            target_image = out / 'images' / split / (sid + ('.png' if orientation != 1 else '.jpg'))
            target_image.parent.mkdir(parents=True, exist_ok=True)
            if orientation != 1:
                # Keep original annotation coordinates, stripping an unsafe EXIF rotation.
                Image.fromarray(rgb).save(target_image)
            else:
                link_or_write(extracted / 'images' / source_split / (sid + '.jpg'), target_image, photo_payload)
            target_mask = out / 'masks' / split / (sid + '.png')
            target_mask.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mapped).save(target_mask)
            present = np.unique(original)
            priority = sorted({ADE_IDS[int(c)] for c in present if int(c) in ADE_IDS})
            record = {'id': sid, 'image': str(target_image), 'mask': str(target_mask),
                'sha256': sha(target_image), 'mask_sha256': sha(target_mask), 'split': split,
                'source': 'ADE20K_original', 'source_split': source_split,
                'source_archive_sha256': ADE_SHA, 'source_archive': str(ADE_ARCHIVE),
                'source_mask_member': mask_member, 'source_mask_sha256': hashlib.sha256(mask_payload).hexdigest(),
                'source_image_member': image_member, 'source_image_sha256': hashlib.sha256(photo_payload).hexdigest(),
                'annotation_origin': 'public_original_human_mask', 'coverage': 'dense_original_150_classes',
                'phash': str(imagehash.phash(Image.fromarray(rgb))),
                'pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
                'width': rgb.shape[1], 'height': rgb.shape[0], 'group': 'ADE20K:' + sid,
                'partial_supervision': False, 'local_human_approval': False,
                'priority_classes': priority, 'replay_background': not bool(priority)}
            return record, sid, present.tolist()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (record, sid, present) in enumerate(pool.map(one, members)):
                if record is None:
                    all_unknown.append(sid)
                else:
                    prepared.append(record)
                    if record['split'] == 'train':
                        histogram.update(int(c) - 1 for c in present if c != 0)
                if i % 2000 == 0:
                    print(f'ADE replay original: {i + 1}/{len(members)}', flush=True)
    accepted, quarantine = cross_split_quarantine(prepared)
    for split in ('train', 'val', 'test', 'validation_background'):
        (out / (split + '.txt')).write_text(''.join(r['image'] + '\n' for r in accepted if r['split'] == split), encoding='utf-8')
    for split in ('val', 'test'):
        selected = [r for r in previous if r['split'] == split]
        (out / ('benchmark_' + split + '.txt')).write_text(''.join(r['image'] + '\n' for r in selected), encoding='utf-8')
    config = yaml.safe_load((prior / 'dataset.yaml').read_text(encoding='utf-8'))
    config['path'] = str(out)
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in accepted), encoding='utf-8')
    save_json(out / 'quarantine.json', quarantine)
    removed = {r['id'] for r in prepared} - {r['id'] for r in accepted}
    report = {'schema_version': 1, 'task': 'ADE150_dense_human_only_replay',
        'images': len(accepted), 'images_by_split': dict(Counter(r['split'] for r in accepted)),
        'sources': {'ADE20K_original': len(accepted)}, 'class_count': 150,
        'manifest_sha256': sha(out / 'manifest.jsonl'), 'dataset_yaml_sha256': sha(out / 'dataset.yaml'),
        'policy_sha256': sha(POLICY), 'source_archive_sha256': ADE_SHA,
        'source_annotations_verified_against_official_zip': True,
        'automatic_proposals_used': 0, 'assistant_corrections_used': 0, 'campus_manual_images_used': 0,
        'quarantined_cross_split_clusters': len(quarantine), 'quarantined_images': len(removed),
        'all_unknown_original_masks_excluded': all_unknown,
        'split_list_sha256': {s: sha(out / (s + '.txt')) for s in ('train', 'val', 'test', 'validation_background')},
        'fixed_benchmark_manifest': str(prior / 'manifest.jsonl'),
        'fixed_benchmark_manifest_sha256': prior_prep['manifest_sha256'],
        'fixed_benchmark_val_images': sum(r['split'] == 'val' for r in previous),
        'fixed_benchmark_test_images': sum(r['split'] == 'test' for r in previous),
        'fixed_benchmark_list_sha256': {s: sha(out / ('benchmark_' + s + '.txt')) for s in ('val', 'test')},
        'fixed_val_excluded_from_training_validation': sorted(set(fixed) & removed),
        'training_images_with_no_priority_class': sum(r['split'] == 'train' and r['replay_background'] for r in accepted),
        'training_images_with_priority_class': sum(r['split'] == 'train' and not r['replay_background'] for r in accepted),
        'test_previously_used_as_public_benchmark': True,
        'limitations': ['Fixed external benchmark remains unchanged, while training validation excludes newly found duplicate candidates.',
            'Additional official validation photos are evaluation-only, never training replay.',
            'Original human masks have source integrity verification, not individual local human approval.']}
    save_json(out / 'preparation.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def verify_dataset(data):
    root, records, report = verify_ade(data)
    if report['task'] != 'ADE150_dense_human_only_replay':
        raise ValueError('Expected the replay dataset')
    if any(r['split'] == 'train' and r['source_split'] != 'training' for r in records):
        raise ValueError('Official validation photographs cannot enter training')
    if sha(report['fixed_benchmark_manifest']) != report['fixed_benchmark_manifest_sha256']:
        raise ValueError('Fixed external benchmark changed')
    if sha(root / 'validation_background.txt') != report['split_list_sha256']['validation_background']:
        raise ValueError('Additional validation list changed')
    for split in ('val', 'test'):
        if sha(root / ('benchmark_' + split + '.txt')) != report['fixed_benchmark_list_sha256'][split]:
            raise ValueError('Fixed benchmark list changed')
    # The source verifier checks every mask; bind every photo's pixels to its original too.
    with zipfile.ZipFile(ADE_ARCHIVE) as archive:
        for i, r in enumerate(records):
            payload = archive.read(r['source_image_member'])
            if hashlib.sha256(payload).hexdigest() != r['source_image_sha256']:
                raise ValueError('Original photo hash changed')
            with Image.open(io.BytesIO(payload)) as im:
                expected = np.array(im.convert('RGB'))
            with Image.open(r['image']) as im:
                if not np.array_equal(np.array(im.convert('RGB')), expected):
                    raise ValueError('Photo pixels differ from original annotation coordinates')
            if i % 5000 == 0:
                print(f'Verificando fotos replay: {i + 1}/{len(records)}', flush=True)
    return root, records, report


def clean_replay(source, output):
    """New immutable version: remove conflicting same-photo original labels."""
    source, records, report = verify_dataset(Path(source) / 'dataset.yaml')
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh immutable clean replay version')
    out.mkdir(parents=True)
    grouped = defaultdict(list)
    for record in records:
        grouped[record['pixel_sha256']].append(record)
    excluded = set()
    issues = []
    for members in grouped.values():
        if len(members) < 2:
            continue
        if {r['split'] for r in members} != {'train'}:
            raise ValueError('Do not alter fixed benchmark duplicate candidates here')
        if len({r['mask_sha256'] for r in members}) > 1:
            removed = members
            reason = 'identical_training_photo_with_conflicting_original_human_masks'
        else:
            removed = sorted(members, key=lambda r: r['id'])[1:]
            reason = 'identical_training_photo_and_mask_redundant_occurrence'
        excluded.update(r['id'] for r in removed)
        issues.append({'ids': [r['id'] for r in members], 'excluded_ids': [r['id'] for r in removed], 'reason': reason})
    accepted = []
    for record in records:
        if record['id'] in excluded:
            continue
        record = dict(record)
        for key, folder in (('image', 'images'), ('mask', 'masks')):
            target = out / folder / record['split'] / Path(record[key]).name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(record[key], target)
            record[key] = str(target)
        accepted.append(record)
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in accepted), encoding='utf-8')
    for split in ('train', 'val', 'test', 'validation_background'):
        (out / (split + '.txt')).write_text(''.join(r['image'] + '\n' for r in accepted if r['split'] == split), encoding='utf-8')
    for split in ('val', 'test'):
        (out / ('benchmark_' + split + '.txt')).write_bytes((source / ('benchmark_' + split + '.txt')).read_bytes())
    (out / 'quarantine.json').write_bytes((source / 'quarantine.json').read_bytes())
    save_json(out / 'within_train_duplicate_audit.json', issues)
    config = yaml.safe_load((source / 'dataset.yaml').read_text(encoding='utf-8'))
    config['path'] = str(out)
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    report = {**report, 'images': len(accepted), 'images_by_split': dict(Counter(r['split'] for r in accepted)),
        'sources': {'ADE20K_original': len(accepted)},
        'manifest_sha256': sha(out / 'manifest.jsonl'), 'dataset_yaml_sha256': sha(out / 'dataset.yaml'),
        'split_list_sha256': {s: sha(out / (s + '.txt')) for s in ('train', 'val', 'test', 'validation_background')},
        'parent_replay_manifest_sha256': sha(source / 'manifest.jsonl'),
        'within_train_duplicate_groups': len(issues), 'within_train_excluded_images': len(excluded),
        'training_images_with_no_priority_class': sum(r['split'] == 'train' and r['replay_background'] for r in accepted),
        'training_images_with_priority_class': sum(r['split'] == 'train' and not r['replay_background'] for r in accepted)}
    save_json(out / 'preparation.json', report)
    return report


def freeze_background_plan(output):
    """Independent hash salt and duplicate-group isolation for unseen negatives."""
    from tools.semantic_preparation.common import UnionFind, near_pairs
    out = Path(output).resolve()
    report = read(out / 'preparation.json')
    if sha(out / 'manifest.jsonl') != report['manifest_sha256']:
        raise ValueError('Dataset manifest changed')
    existing_plan = out / 'background_evaluation_plan.json'
    if existing_plan.exists():
        frozen = read(existing_plan)
        if frozen['manifest_sha256'] != report['manifest_sha256']:
            raise ValueError('Registered background source manifest changed')
        for name, expected in frozen['list_sha256'].items():
            if sha(out / (name + '.txt')) != expected:
                raise ValueError('Registered background partition changed')
        for name, expected in frozen['jsonl_sha256'].items():
            if sha(out / (name + '.jsonl')) != expected:
                raise ValueError('Registered background record identity changed')
        return frozen
    selected = [r for r in rows(out / 'manifest.jsonl') if r['split'] == 'validation_background']
    if any(r['priority_classes'] for r in selected):
        raise ValueError('Expected original densely labelled priority-negative photos')
    index = {r['id']: i for i, r in enumerate(selected)}
    uf = UnionFind(len(selected))
    for pair in near_pairs(selected, radius=4):
        uf.union(index[pair['a']], index[pair['b']])
    groups = defaultdict(list)
    for i, r in enumerate(selected):
        groups[uf.find(i)].append(r)
    salt = 'MagicVision/background-negatives/20261118/v1'
    partitions = {'background_calibration': [], 'background_audit': []}
    group_records = []
    for members in groups.values():
        group_id = min(r['id'] for r in members)
        bit = hashlib.sha256((salt + ':' + group_id).encode()).digest()[0] < 128
        subset = 'background_calibration' if bit else 'background_audit'
        partitions[subset].extend(members)
        group_records.append({'group_id': group_id, 'ids': sorted(r['id'] for r in members), 'subset': subset})
    for subset, members in partitions.items():
        members.sort(key=lambda r: r['id'])
        (out / (subset + '.txt')).write_text(''.join(r['image'] + '\n' for r in members), encoding='utf-8')
        (out / (subset + '.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in members), encoding='utf-8')
    plan = {'purpose': 'Additional official ADE dense negatives; calibration and final audit remain separate.',
        'registered_before_local_predictions': True, 'manifest_sha256': report['manifest_sha256'],
        'hash_salt': salt, 'partition_rule': 'SHA256(salt:minimum duplicate-group image ID), first byte <128 => calibration, otherwise audit',
        'same_photo_and_phash_radius4_group_isolation': True,
        'images_by_subset': {k: len(v) for k, v in partitions.items()},
        'list_sha256': {k: sha(out / (k + '.txt')) for k in partitions},
        'jsonl_sha256': {k: sha(out / (k + '.jsonl')) for k in partitions},
        'image_ids': {k: [r['id'] for r in v] for k, v in partitions.items()},
        'groups': group_records, 'automatic_targets_used': 0,
        'test_use_rule': 'Do not inspect background_audit predictions until candidate and thresholds are frozen; never train on either subset.'}
    save_json(out / 'background_evaluation_plan.json', plan)
    print(json.dumps(plan['images_by_subset']), flush=True)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/verified_ade150_replay_v1')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--clean-replay', type=Path)
    parser.add_argument('--freeze-background', action='store_true')
    args = parser.parse_args()
    if args.freeze_background:
        freeze_background_plan(args.output)
    elif args.clean_replay:
        print(json.dumps(clean_replay(args.clean_replay, args.output), indent=2))
    elif args.check:
        print(json.dumps(verify_dataset(args.output / 'dataset.yaml')[2], indent=2))
    else:
        prepare(args.output, args.workers)

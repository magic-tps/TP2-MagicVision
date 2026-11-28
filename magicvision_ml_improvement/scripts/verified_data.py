"""Strict source gate and human-original ADE150 dataset preparation.

No model proposal or assistant correction is eligible, including ones stored
under a folder named reviewed. Source annotations are read from the original
MIT archive and bound to images and derived train IDs with SHA-256 hashes.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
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

from public_priority_segmentation import ROOT, sha, save_json
sys.path.insert(0, str(ROOT))
from tools.semantic_preparation.common import near_pairs, UnionFind

POLICY = ROOT / 'configs/verified_training_policy.json'
ADE_ARCHIVE = ROOT / 'datasets/public_segmented_sources/archives/ADEChallengeData2016.zip'
ADE_SHA = '7ff1be44964418441f542a7cc1e1a650e7dc0fc275f5d23252bc9bbdbc977b29'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def remap_ade150(mask):
    if mask.ndim != 2 or mask.dtype != np.uint8 or mask.max(initial=0) > 150:
        raise ValueError('Expected original one-based ADE20K labels')
    result = (mask.astype(np.int16) - 1).astype(np.uint8)
    result[mask == 0] = 255
    return result


def audit_campus(output):
    audit = []
    for path in sorted((ROOT / 'datasets').glob('*/annotations/reviewed/*.json')):
        meta = read(path)
        receipt = meta.get('review') or {}
        reasons = []
        if meta.get('kind') != 'interactive_semantic_review' or meta.get('actor_type') != 'interactive_editor':
            reasons.append('no_human_manual_editor_provenance')
        if meta.get('state') != 'approved' or meta.get('human_approved') is not True:
            reasons.append('not_explicitly_approved_for_training')
        reviewer = str(receipt.get('reviewer', '')).strip()
        if not reviewer or reviewer.lower() in {'codex', 'assistant', 'chatgpt', 'auto', 'model'}:
            reasons.append('no_identified_human_reviewer')
        if receipt.get('source') != 'explicit_local_editor_confirmation' or not receipt.get('reviewed_at'):
            reasons.append('missing_explicit_manual_review_receipt')
        if not reasons:
            # Do not invent pixel identities or class mapping for an unsupported export.
            reasons.append('manual_export_requires_original_image_and_taxonomy_binding')
        audit.append({'metadata': str(path), 'id': meta.get('id'), 'kind': meta.get('kind'),
                      'state': meta.get('state'), 'eligible': False, 'reasons': reasons})
    result = {'exported_pointers_found': len(audit), 'campus_masks_used_for_training': 0,
              'records': audit, 'manual_files_modified': False, 'human_approvals_created': 0,
              'note': 'Campus data is optional. Unsupported/draft/assistant records are excluded, not promoted.'}
    save_json(output, result)
    return result


def cross_split_quarantine(records):
    """Conservative isolation: quarantine every member of a cross-fold cluster."""
    uf = UnionFind(len(records))
    by_id = {r['id']: i for i, r in enumerate(records)}
    for key in ('sha256', 'pixel_sha256'):
        seen = {}
        for i, row in enumerate(records):
            if row[key] in seen:
                uf.union(i, seen[row[key]])
            else:
                seen[row[key]] = i
    pairs = near_pairs(records, radius=4)
    for pair in pairs:
        uf.union(by_id[pair['a']], by_id[pair['b']])
    clusters = defaultdict(list)
    for i in range(len(records)):
        clusters[uf.find(i)].append(i)
    excluded = set()
    details = []
    for members in clusters.values():
        splits = {records[i]['split'] for i in members}
        if len(splits) > 1:
            excluded.update(members)
            details.append({'ids': [records[i]['id'] for i in members], 'splits': sorted(splits),
                            'reason': 'cross_split_exact_or_perceptual_candidate_cluster'})
    return [r for i, r in enumerate(records) if i not in excluded], details


def prepare_ade150(output):
    policy = read(POLICY)
    if policy['automatic_proposals_allowed_for_training'] or sha(ADE_ARCHIVE) != ADE_SHA:
        raise ValueError('Strict policy or original MIT archive identity mismatch')
    original = ROOT / 'datasets/priority4_public_v2'
    prep = read(original / 'preparation.json')
    if sha(original / 'manifest.jsonl') != prep['manifest_sha256']:
        raise ValueError('Previously frozen source image split changed')
    candidates = [r for r in rows(original / 'manifest.jsonl') if r['source'] == 'ADE20K']
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a new immutable verified dataset version')
    out.mkdir(parents=True)
    archive_files = {}
    with zipfile.ZipFile(ADE_ARCHIVE) as archive:
        for name in archive.namelist():
            if '/annotations/' in name or '/images/' in name:
                archive_files[name.split('ADEChallengeData2016/', 1)[-1]] = name
        prepared = []
        for index, source in enumerate(candidates):
            split, sid = source['source_split'], source['id']
            mask_member = archive_files['annotations/' + split + '/' + sid + '.png']
            image_member = archive_files['images/' + split + '/' + sid + '.jpg']
            mask_bytes = archive.read(mask_member)
            import hashlib
            source_mask_sha = hashlib.sha256(mask_bytes).hexdigest()
            if source_mask_sha != source['source_mask_sha256']:
                raise ValueError('Annotation differs from original MIT archive: ' + sid)
            with Image.open(io.BytesIO(mask_bytes)) as image:
                raw = np.array(image)
            mask = remap_ade150(raw)
            if not (mask != 255).any():
                continue
            image_bytes = archive.read(image_member)
            if hashlib.sha256(image_bytes).hexdigest() != source['source_image_sha256']:
                raise ValueError('Original photo identity differs from MIT archive')
            path = Path(source['image'])
            if sha(path) != source['sha256']:
                raise ValueError('Prepared source photo changed')
            with Image.open(path) as image:
                rgb = np.array(image.convert('RGB'))
            if source['sha256'] != source['source_image_sha256']:
                with Image.open(io.BytesIO(image_bytes)) as im:
                    if not np.array_equal(rgb, np.array(im.convert('RGB'))):
                        raise ValueError('EXIF-safe photo pixels differ from original annotation coordinates')
            if rgb.shape[:2] != mask.shape:
                raise ValueError('Original source image/mask coordinates mismatch')
            target_image = out / 'images' / source['split'] / path.name
            target_mask = out / 'masks' / source['split'] / (sid + '.png')
            target_image.parent.mkdir(parents=True, exist_ok=True)
            target_mask.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, target_image)
            Image.fromarray(mask).save(target_mask)
            prepared.append({'id': sid, 'image': str(target_image), 'mask': str(target_mask),
                'sha256': sha(target_image), 'mask_sha256': sha(target_mask), 'split': source['split'],
                'source': 'ADE20K_original', 'source_split': split, 'source_archive_sha256': ADE_SHA,
                'source_archive': str(ADE_ARCHIVE), 'source_mask_member': mask_member,
                'source_mask_sha256': source_mask_sha, 'source_image_member': image_member,
                'source_image_sha256': source['source_image_sha256'],
                'annotation_origin': 'public_original_human_mask', 'coverage': 'dense_original_150_classes',
                'phash': str(imagehash.phash(Image.fromarray(rgb))),
                'pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
                'width': rgb.shape[1], 'height': rgb.shape[0], 'group': 'ADE20K:' + sid,
                'partial_supervision': False, 'local_human_approval': False,
                'priority_classes': source['classes']})
            if index % 1000 == 0:
                print(f'Verificando mascaras MIT originales: {index + 1}/{len(candidates)}', flush=True)
    accepted, quarantine = cross_split_quarantine(prepared)
    # Quarantined files stay preserved but are absent from the eligible image tree.
    # Use text image lists so excluded candidates can never be picked by rglob.
    for split in ('train', 'val', 'test'):
        (out / (split + '.txt')).write_text(''.join(r['image'] + '\n' for r in accepted if r['split'] == split), encoding='utf-8')
    import ultralytics
    config_path = Path(ultralytics.__file__).parent / 'cfg/datasets/ade20k.yaml'
    names = yaml.safe_load(config_path.read_text(encoding='utf-8'))['names']
    if isinstance(names, list):
        names = dict(enumerate(names))
    if len(names) != 150 or names[12] != 'person' or names[14] != 'door':
        raise ValueError('Original 150-class ADE names contract differs')
    config = {'path': str(out), 'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt',
              'masks_dir': 'masks', 'names': names}
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in accepted), encoding='utf-8')
    campus = audit_campus(out / 'campus_manual_audit.json')
    save_json(out / 'quarantine.json', quarantine)
    report = {'schema_version': 1, 'task': 'ADE150_dense_human_only', 'images': len(accepted),
              'images_by_split': dict(Counter(r['split'] for r in accepted)),
              'sources': {'ADE20K_original': len(accepted)}, 'class_count': 150,
              'manifest_sha256': sha(out / 'manifest.jsonl'), 'dataset_yaml_sha256': sha(out / 'dataset.yaml'),
              'policy_sha256': sha(POLICY), 'source_archive_sha256': ADE_SHA,
              'source_annotations_verified_against_official_zip': True,
              'automatic_proposals_used': 0, 'assistant_corrections_used': 0,
              'campus_manual_images_used': campus['campus_masks_used_for_training'],
              'quarantined_cross_split_clusters': len(quarantine),
              'quarantined_images': len(prepared) - len(accepted),
              'split_list_sha256': {s: sha(out / (s + '.txt')) for s in ('train', 'val', 'test')},
              'test_previously_used_as_public_benchmark': True,
              'limitations': ['Public original human labels do not guarantee every boundary is perfect.',
                              'No eligible manually approved campus pixel export was used.',
                              'Previously used ADE test is an existing benchmark, not a new unseen campus test.']}
    save_json(out / 'preparation.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def verify_dataset(data):
    root = Path(data).resolve().parent
    report = read(root / 'preparation.json')
    if report.get('automatic_proposals_used') != 0 or report.get('assistant_corrections_used') != 0:
        raise ValueError('Strict training excludes model or assistant labels')
    if sha(POLICY) != report['policy_sha256'] or sha(root / 'manifest.jsonl') != report['manifest_sha256'] or sha(data) != report['dataset_yaml_sha256']:
        raise ValueError('Verified dataset or its active policy changed')
    records = rows(root / 'manifest.jsonl')
    config = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    names = config['names']
    if (len(names) != 150 or names[12] != 'person' or names[14] != 'door'
            or Path(config['path']).resolve() != root or config.get('masks_dir') != 'masks'):
        raise ValueError('Original ADE150 class/path contract changed')
    if not report.get('source_annotations_verified_against_official_zip'):
        raise ValueError('Original source annotation verification is missing')
    seen = {}
    for row in records:
        if row['source'] != 'ADE20K_original' or row['annotation_origin'] != 'public_original_human_mask' or row['source_archive_sha256'] != ADE_SHA:
            raise ValueError('Unexpected annotation source in strict ADE dataset')
        if sha(row['image']) != row['sha256'] or sha(row['mask']) != row['mask_sha256']:
            raise ValueError('Verified image/mask changed: ' + row['id'])
        if row['pixel_sha256'] in seen and seen[row['pixel_sha256']] != row['split']:
            raise ValueError('Image pixels cross partitions')
        seen[row['pixel_sha256']] = row['split']
    for split in ('train', 'val', 'test'):
        if sha(root / (split + '.txt')) != report['split_list_sha256'][split]:
            raise ValueError('Eligible training image list changed')
        actual = Path(root / (split + '.txt')).read_text(encoding='utf-8').splitlines()
        if actual != [r['image'] for r in records if r['split'] == split]:
            raise ValueError('Training image list differs from verified manifest')
    if sha(ADE_ARCHIVE) != ADE_SHA:
        raise ValueError('Original MIT source archive changed')
    import hashlib
    with zipfile.ZipFile(ADE_ARCHIVE) as archive:
        for row in records:
            payload = archive.read(row['source_mask_member'])
            if hashlib.sha256(payload).hexdigest() != row['source_mask_sha256']:
                raise ValueError('Original annotation identity differs from official ZIP')
            with Image.open(io.BytesIO(payload)) as im:
                expected = remap_ade150(np.array(im))
            with Image.open(row['mask']) as im:
                actual = np.array(im)
            if not np.array_equal(actual, expected):
                raise ValueError('Training labels differ from the original human annotation')
    return root, records, report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/verified_ade150_v1')
    prepare_ade150(parser.parse_args().output)

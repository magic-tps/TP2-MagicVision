"""Acquire original LVIS trash-can masks, respecting verified category coverage."""
from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import ssl
import sys
import time
import urllib.parse
import urllib.request
import zipfile

import imagehash
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
import yaml

from public_priority_segmentation import ROOT, sha, save_json
from verified_data import POLICY, ADE_ARCHIVE, ADE_SHA, read, rows, cross_split_quarantine
sys.path.insert(0, str(ROOT))
from tools.semantic_preparation.common import near_pairs, UnionFind

BASE = ROOT / 'datasets/public_segmented_sources/lvis'
ARCHIVES = {'train': '334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba',
            'val': '5cae9a3c79aadb667550c2b5dcf7f4d86e059a41ec91ef690225b667e28e9ba5'}


def exhaustive_trash(image, annotations):
    ids = image['neg_category_ids']
    if 23 in image['not_exhaustive_category_ids'] or (annotations and 23 in ids):
        return False
    return bool(annotations or 23 in ids)


def original_candidates():
    out = []
    stats = {}
    for split, expected in ARCHIVES.items():
        source = BASE / 'archives' / (split + '.json.zip')
        if sha(source) != expected:
            raise ValueError('Original LVIS archive changed')
        with zipfile.ZipFile(source) as archive:
            data = json.loads(archive.read(archive.namelist()[0]))
        names = {c['id']: c['name'] for c in data['categories']}
        if names[23] != 'trash_can':
            raise ValueError('LVIS source class differs from a trash container')
        annotations = defaultdict(list)
        hard = defaultdict(list)
        hard_ids = {i for i, name in names.items() if i != 23 and any(token in name for token in ('bag', 'bucket', 'barrel', 'basket', 'box', 'flowerpot'))}
        for ann in data['annotations']:
            if ann['category_id'] == 23:
                annotations[ann['image_id']].append(ann)
            elif ann['category_id'] in hard_ids:
                hard[ann['image_id']].append({'bbox': ann['bbox'], 'class': names[ann['category_id']]})
        accepted = []
        rejected_partial = 0
        for image in data['images']:
            target = annotations[image['id']]
            if not exhaustive_trash(image, target):
                rejected_partial += bool(target)
                continue
            accepted.append({**image, 'annotations': target, 'hard_negative_objects': hard[image['id']],
                             'source_split': split, 'source_archive_sha256': expected})
        positives = [r for r in accepted if r['annotations']]
        negatives = [r for r in accepted if not r['annotations']]
        # Use explicit human category negatives only; missing labels never imply absence.
        random.Random(20261118).shuffle(negatives)
        negatives = negatives[:2500 if split == 'train' else 800]
        out.extend(positives + negatives)
        stats[split] = {'exhaustive_positive_images': len(positives), 'verified_negative_images': len(negatives),
                        'partial_positive_images_rejected': rejected_partial}
        del data
    save_json(BASE / 'verified_original_selection.json', {'selection': stats, 'images': out})
    return out, stats


def official_coco_image(image):
    folder = urllib.parse.urlparse(image['coco_url']).path.split('/')[-2]
    if folder not in {'train2017', 'val2017'}:
        raise ValueError('Unexpected original COCO image distribution')
    name = f'{image["id"]:012d}.jpg'
    url = 'https://s3.amazonaws.com/images.cocodataset.org/' + folder + '/' + name
    target = BASE / 'original_images' / folder / name
    receipt_path = target.with_suffix('.acquisition.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        receipt = read(receipt_path)
        if receipt['sha256'] != sha(target) or receipt['source_url'] != url:
            raise ValueError('Cached original image differs from its acquisition receipt')
        return target
    last = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'MagicVision-academic-research/1.0'})
            with urllib.request.urlopen(request, timeout=25, context=ssl.create_default_context()) as response:
                payload = response.read()
                etag = response.headers.get('ETag')
            with Image.open(io.BytesIO(payload)) as im:
                if im.size != (image['width'], image['height']):
                    raise ValueError('Original LVIS image dimensions mismatch')
                im.verify()
            temporary = target.with_suffix('.download')
            temporary.write_bytes(payload)
            os.replace(temporary, target)
            save_json(receipt_path, {'source_url': url, 'sha256': sha(target), 'bytes': len(payload), 'etag': etag,
                                     'original_coco_url': image['coco_url'], 'lvis_image_id': image['id']})
            return target
        except Exception as exc:
            last = exc
            time.sleep(attempt + 1)
    raise RuntimeError(str(last))


def human_trash_mask(image):
    height, width = image['height'], image['width']
    result = np.zeros((height, width), dtype=np.uint8)
    if not exhaustive_trash(image, image['annotations']):
        raise ValueError('Incomplete target-category supervision')
    for ann in image['annotations']:
        if ann['category_id'] != 23:
            raise ValueError('Unexpected annotation category')
        encoded = ann['segmentation']
        if isinstance(encoded, list):
            if any(len(poly) < 6 or len(poly) % 2 for poly in encoded):
                raise ValueError('Invalid original human polygon')
            encoded = mask_utils.merge(mask_utils.frPyObjects(encoded, height, width))
        decoded = mask_utils.decode(encoded)
        if decoded.shape != result.shape or not decoded.any():
            raise ValueError('Invalid or empty original human instance mask')
        result[decoded > 0] = 1
    return result


def ade_fingerprints():
    target = BASE / 'ade_original_image_fingerprints.jsonl'
    if target.exists():
        return rows(target)
    source = ROOT / 'datasets/public_segmented_sources/ade20k/ADEChallengeData2016/images'
    paths = sorted(source.rglob('*.jpg'))
    def fingerprint(path):
        with Image.open(path) as im:
            return {'id': 'ADE_REF:' + path.stem, 'phash': str(imagehash.phash(im.convert('RGB'))),
                    'sha256': sha(path), 'split': 'pretraining_reference'}
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(fingerprint, paths))
    target.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
    return records


def prepare(output):
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh verified LVIS dataset version')
    out.mkdir(parents=True)
    candidates, stats = original_candidates()
    issues = []
    def materialize(image):
        try:
            original = official_coco_image(image)
            with Image.open(original) as im:
                rgb = np.array(im.convert('RGB'))
                orientation = im.getexif().get(274, 1)
            mask = human_trash_mask(image)
            bucket = int(hashlib.sha256(str(image['id']).encode()).hexdigest()[:8], 16)
            subset = 'train' if image['source_split'] == 'train' else ('val' if bucket % 2 == 0 else 'test')
            sid = 'LVIS_' + str(image['id'])
            target = out / 'images' / subset / (sid + ('.jpg' if orientation == 1 else '.png'))
            label = out / 'masks' / subset / (sid + '.png')
            target.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            if orientation == 1:
                os.link(original, target)
            else:
                Image.fromarray(rgb).save(target)
            Image.fromarray(mask).save(label)
            return {'id': sid, 'image': str(target), 'mask': str(label), 'sha256': sha(target),
                'mask_sha256': sha(label), 'source': 'LVIS_v1_original', 'source_split': image['source_split'],
                'source_archive_sha256': image['source_archive_sha256'], 'lvis_image_id': image['id'],
                'annotation_ids': [a['id'] for a in image['annotations']],
                'annotations_sha256': hashlib.sha256(json.dumps(image['annotations'], sort_keys=True).encode()).hexdigest(),
                'coverage': 'exhaustive_for_trash_can' if image['annotations'] else 'verified_category_negative',
                'verified_negative': not bool(image['annotations']), 'source_target_category': 23,
                'annotation_origin': 'public_original_human_mask', 'split': subset, 'group': 'COCO:' + str(image['id']),
                'pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(), 'phash': str(imagehash.phash(Image.fromarray(rgb))),
                'width': rgb.shape[1], 'height': rgb.shape[0], 'local_human_approval': False,
                'original_image': str(original), 'original_image_sha256': sha(original),
                'hard_negative_objects': image['hard_negative_objects'],
                'target_boxes': [a['bbox'] for a in image['annotations']]}
        except Exception as exc:
            return {'excluded': True, 'lvis_image_id': image['id'], 'error': str(exc)}
    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, result in enumerate(pool.map(materialize, candidates)):
            (issues if result.get('excluded') else records).append(result)
            if index % 100 == 0:
                print(f'LVIS humano original: {index + 1}/{len(candidates)}, incidencias={len(issues)}', flush=True)
    records, internal = cross_split_quarantine(records)
    reference = ade_fingerprints()
    combined = records + reference
    links = near_pairs(combined, radius=4)
    uf = UnionFind(len(combined))
    indices = {r['id']: i for i, r in enumerate(combined)}
    for pair in links:
        uf.union(indices[pair['a']], indices[pair['b']])
    reference_roots = {uf.find(i) for i in range(len(records), len(combined))}
    rejected_overlap = [r['id'] for i, r in enumerate(records) if uf.find(i) in reference_roots]
    accepted = [r for i, r in enumerate(records) if uf.find(i) not in reference_roots]
    for split in ('train', 'val', 'test'):
        (out / (split + '.txt')).write_text(''.join(r['image'] + '\n' for r in accepted if r['split'] == split), encoding='utf-8')
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in accepted), encoding='utf-8')
    config = {'path': str(out), 'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt',
              'masks_dir': 'masks', 'names': {0: 'not_trash_can', 1: 'trash_can'}}
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    save_json(out / 'excluded.json', {'download_or_mask_issues': issues, 'cross_split_clusters': internal,
                                    'possible_ADE_pretraining_or_benchmark_overlap': rejected_overlap})
    result = {'task': 'binary_trash_can_human_only', 'images': len(accepted),
        'images_by_split': dict(Counter(r['split'] for r in accepted)), 'source_selection': stats,
        'positive_by_split': dict(Counter(r['split'] for r in accepted if not r['verified_negative'])),
        'verified_negative_by_split': dict(Counter(r['split'] for r in accepted if r['verified_negative'])),
        'manifest_sha256': sha(out / 'manifest.jsonl'), 'dataset_yaml_sha256': sha(out / 'dataset.yaml'),
        'policy_sha256': sha(POLICY), 'source_archive_hashes': ARCHIVES,
        'automatic_proposals_used': 0, 'assistant_corrections_used': 0, 'campus_masks_used': 0,
        'split_list_sha256': {s: sha(out / (s + '.txt')) for s in ('train', 'val', 'test')},
        'quarantined_internal_clusters': len(internal), 'quarantined_ADE_overlaps': len(rejected_overlap),
        'source_issues_excluded': len(issues), 'ADE_reference_images_checked': len(reference),
        'notes': ['Only LVIS category 23: containers; loose garbage and dumpsters are not relabelled.',
                  'Unlabelled categories never imply a verified trash-can negative.',
                  'Official validation is split once before training; no test selection.',
                  'Source images with partial target annotations are excluded.']}
    save_json(out / 'preparation.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/verified_lvis_trash_v1')
    prepare(parser.parse_args().output)

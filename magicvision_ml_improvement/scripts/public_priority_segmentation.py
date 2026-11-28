"""Acquire and prepare original public pixel masks for MagicVision priorities.

ADE20K provides dense human annotations for all four priorities. Existing
Trans10K-v2 glass-door masks supervise door pixels only; other pixels are ignored.
No SAM proposals are promoted to reference annotations by this workflow.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import ssl
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
PUBLIC = ROOT / 'datasets/public_segmented_sources'
ADE_URL = 'https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip'
ADE_SIZE = 967382037
MODEL_URL = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-sem-ade20k.pt'
NAMES = ['background', 'person', 'trash_can', 'stairs', 'door']
# Original ADEChallenge PNG IDs are one-based. Zero is unlabelled, not background.
ADE_IDS = {13: 1, 139: 2, 54: 3, 60: 3, 15: 4, 59: 4}


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def fetch(url, destination, expected_size=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if expected_size is not None and destination.stat().st_size != expected_size:
            raise ValueError('Existing download has the wrong size: ' + str(destination))
        return destination
    part = destination.with_suffix(destination.suffix + '.part')
    last_progress = 0
    for attempt in range(8):
        offset = part.stat().st_size if part.exists() else 0
        headers = {'User-Agent': 'MagicVision-academic-research/1.0', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=90, context=ssl.create_default_context()) as response:
                if offset and response.status != 206:
                    raise ValueError('Source does not support resuming this partial download')
                if response.status == 206:
                    content_range = response.headers.get('Content-Range', '')
                    if not content_range.startswith(f'bytes {offset}-'):
                        raise ValueError('Unexpected HTTP range: ' + content_range)
                with part.open('ab' if offset else 'wb') as handle:
                    for block in iter(lambda: response.read(1024 * 1024), b''):
                        handle.write(block)
                        offset += len(block)
                        if time.monotonic() - last_progress > 10:
                            print(f'Descarga {destination.name}: {offset / 2**20:.1f} MiB', flush=True)
                            last_progress = time.monotonic()
            if expected_size is not None and part.stat().st_size != expected_size:
                raise ValueError(f'Incomplete download: {part.stat().st_size}/{expected_size}')
            os.replace(part, destination)
            return destination
        except (OSError, ValueError) as exc:
            print(f'Descarga, intento {attempt + 1}: {exc}', flush=True)
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError('Download did not finish')


def download():
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(fetch, ADE_URL, PUBLIC / 'archives/ADEChallengeData2016.zip', ADE_SIZE),
            pool.submit(fetch, MODEL_URL, ROOT / 'models/semantic_preparation/yolo26n-sem-ade20k.pt', 3497863),
            pool.submit(fetch, 'https://raw.githubusercontent.com/CSAILVision/sceneparsing/master/README.md', PUBLIC / 'metadata/ADE20K_primary_README.md'),
        ]
        paths = [job.result() for job in jobs]
    archive = paths[0]
    extracted = PUBLIC / 'ade20k'
    marker = extracted / 'EXTRACTION_VERIFIED.json'
    if not marker.exists():
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            for index, item in enumerate(source.infolist()):
                target = (extracted / item.filename).resolve()
                if not target.is_relative_to(extracted.resolve()):
                    raise ValueError('Archive path escapes dataset directory')
                source.extract(item, extracted)
                if index % 10000 == 0:
                    print(f'Extrayendo ADE20K: {index}/{len(source.infolist())}', flush=True)
        save_json(marker, {'archive_sha256': sha(archive), 'archive_bytes': archive.stat().st_size,
                           'source': ADE_URL, 'zip_crc_checked_during_extraction': True})
    metadata = {'source_url': ADE_URL, 'primary_reference': 'https://github.com/CSAILVision/sceneparsing',
                'archive_sha256': sha(archive), 'size_bytes': archive.stat().st_size,
                'annotation_origin': 'original_public_human_pixel_annotations',
                'created_at': datetime.now(timezone.utc).isoformat(),
                'model': str(paths[1]), 'model_sha256': sha(paths[1])}
    save_json(PUBLIC / 'metadata/acquisition.json', metadata)
    print(json.dumps(metadata), flush=True)
    return extracted / 'ADEChallengeData2016'


def remap_ade(mask):
    if mask.ndim != 2 or mask.dtype != np.uint8 or mask.max(initial=0) > 150:
        raise ValueError('Expected original ADE20K label IDs 0..150')
    result = np.zeros_like(mask)
    result[mask == 0] = 255
    for original, target in ADE_IDS.items():
        result[mask == original] = target
    return result


def remap_glass(mask):
    if mask.ndim != 3 or mask.shape[2] != 3:
        raise ValueError('Expected Trans10K-v2 RGB labels')
    result = np.full(mask.shape[:2], 255, dtype=np.uint8)
    result[np.all(mask == [120, 120, 120], axis=-1)] = 4
    return result


def relocated(path):
    path = Path(path)
    if path.is_file():
        return path
    raw = str(path).replace('\\', '/')
    token = '/magicvision_ml_improvement/'
    if token in raw:
        candidate = ROOT / raw.split(token, 1)[1]
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(path)


def prepare(output, ade_root=None):
    ade_root = Path(ade_root or PUBLIC / 'ade20k/ADEChallengeData2016')
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a new dataset version')
    out.mkdir(parents=True)
    all_rows = []
    # Freeze a deterministic half of official validation as final test, prior to training.
    for source_split in ('training', 'validation'):
        for original_mask in sorted((ade_root / 'annotations' / source_split).glob('*.png')):
            image = ade_root / 'images' / source_split / (original_mask.stem + '.jpg')
            with Image.open(original_mask) as im:
                source_mask = np.array(im)
            mask = remap_ade(source_mask)
            classes = set(np.unique(mask).tolist()) & {1, 2, 3, 4}
            bucket = int(hashlib.sha256(original_mask.stem.encode()).hexdigest()[:8], 16)
            # Keep priority scenes and a stable 10% of other scenes as background counterexamples.
            if not classes and bucket % 10:
                continue
            subset = 'train' if source_split == 'training' else ('val' if bucket % 2 == 0 else 'test')
            all_rows.append({'id': original_mask.stem, 'image': str(image.resolve()),
                'source_mask': str(original_mask.resolve()), 'source': 'ADE20K', 'split': subset,
                'source_split': source_split, 'classes': sorted(classes), 'partial_supervision': False,
                'mapping': 'ADE one-based IDs; zero -> 255; other annotated classes -> background'})
    glass_manifest = ROOT / 'datasets/campus_glass_v4/manifest.jsonl'
    if glass_manifest.exists():
        for line in glass_manifest.read_text(encoding='utf-8').splitlines():
            source = json.loads(line)
            original_mask = relocated(source['source_mask'])
            image = relocated(source['image'])
            if sha(image) != source['sha256'] or sha(original_mask) != source['source_mask_sha256']:
                raise ValueError('Existing public glass-door source changed')
            all_rows.append({'id': source['id'], 'image': str(image.resolve()),
                'source_mask': str(original_mask.resolve()), 'source': 'Trans10K-v2',
                'split': source['source_split'], 'source_split': source['source_split'],
                'classes': [4], 'partial_supervision': True,
                'mapping': 'RGB 120=door; all other pixels ignored because four-class coverage is not exhaustive',
                'source_revision': source['source_revision'], 'license': source['license'],
                'source_url': source['source_url']})
    if not all_rows:
        raise ValueError('No public annotations found')
    # Some public archives contain the same photograph under different names.
    # Exclude every occurrence of a cross-split duplicate before copying any data.
    hash_splits = {}
    hash_ids = {}
    for source in all_rows:
        digest = sha(source['image'])
        source['source_image_sha256'] = digest
        hash_splits.setdefault(digest, set()).add(source['split'])
        hash_ids.setdefault(digest, []).append(source['id'])
    excluded_hashes = {digest for digest, subsets in hash_splits.items() if len(subsets) > 1}
    cross_split_excluded = [{'sha256': digest, 'ids': hash_ids[digest], 'splits': sorted(hash_splits[digest])}
                            for digest in sorted(excluded_hashes)]
    all_rows = [row for row in all_rows if row['source_image_sha256'] not in excluded_hashes]
    counts = {s: Counter() for s in ('train', 'val', 'test')}
    pixels = {s: Counter() for s in counts}
    hashes = {}
    rows = []
    for index, source in enumerate(all_rows):
        image, original_mask = Path(source['image']), Path(source['source_mask'])
        with Image.open(original_mask) as im:
            mask = remap_ade(np.array(im)) if source['source'] == 'ADE20K' else remap_glass(np.array(im.convert('RGB')))
        with Image.open(image) as im:
            if im.size != (mask.shape[1], mask.shape[0]):
                raise ValueError('Public image/mask alignment mismatch')
            orientation = im.getexif().get(274, 1)
        digest = source['source_image_sha256']
        if digest in hashes:
            if hashes[digest] != source['split']:
                raise ValueError('Exact image duplicate across public splits')
            continue
        hashes[digest] = source['split']
        # Raw image coordinates correspond to original annotations. Save pixels without EXIF.
        target = out / 'images' / source['split'] / (source['id'] + ('.png' if orientation != 1 else image.suffix.lower()))
        target_mask = out / 'masks' / source['split'] / (source['id'] + '.png')
        target.parent.mkdir(parents=True, exist_ok=True)
        target_mask.parent.mkdir(parents=True, exist_ok=True)
        if orientation != 1:
            with Image.open(image) as im:
                im.convert('RGB').save(target)
        else:
            try:
                os.link(image, target)
            except OSError:
                shutil.copy2(image, target)
        Image.fromarray(mask).save(target_mask)
        cls, n = np.unique(mask, return_counts=True)
        pixels[source['split']].update({NAMES[int(c)]: int(v) for c, v in zip(cls, n) if c != 255})
        counts[source['split']].update(NAMES[c] for c in source['classes'])
        rows.append({**source, 'image': str(target), 'mask': str(target_mask), 'sha256': sha(target),
                     'source_image_sha256': digest, 'source_mask_sha256': sha(original_mask),
                     'mask_sha256': sha(target_mask), 'annotation_origin': 'public_original_human_mask',
                     'local_human_approval': False, 'width': mask.shape[1], 'height': mask.shape[0],
                     'group': source['source'] + ':' + source['id']})
        if index % 1000 == 0:
            print(f'Preparando mascaras publicas: {index + 1}/{len(all_rows)}', flush=True)
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    config = {'path': str(out), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
              'masks_dir': 'masks', 'names': dict(enumerate(NAMES))}
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    report = {'images': len(rows), 'images_by_split': dict(Counter(r['split'] for r in rows)),
              'priority_classes': NAMES[1:], 'images_per_class': {s: dict(c) for s, c in counts.items()},
              'pixels_per_class': {s: dict(c) for s, c in pixels.items()},
              'sources': dict(Counter(r['source'] for r in rows)),
              'cross_split_duplicates_excluded': cross_split_excluded,
              'original_masks_modified': False, 'automatic_proposals_used_as_ground_truth': False,
              'manifest_sha256': sha(out / 'manifest.jsonl'), 'dataset_yaml_sha256': sha(out / 'dataset.yaml'),
              'limitations': ['Public-domain transfer must be verified on campus images.',
                              'ADE validation was split before training; official hidden test is not used.',
                              'Trans10K supervises door pixels only; non-door regions are ignored.']}
    save_json(out / 'preparation.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['download', 'prepare', 'acquire-prepare'])
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/priority4_public_v2')
    args = parser.parse_args()
    if args.command in ('download', 'acquire-prepare'):
        download()
    if args.command in ('prepare', 'acquire-prepare'):
        prepare(args.output)


if __name__ == '__main__':
    main()

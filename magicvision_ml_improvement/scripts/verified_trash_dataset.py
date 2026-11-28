"""Verified LVIS target masks plus exact geometric crops, never model targets."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
import yaml

from public_priority_segmentation import ROOT, sha, save_json
from verified_data import POLICY, read, rows
from verified_lvis_trash import BASE, ARCHIVES, human_trash_mask, exhaustive_trash


def crop_rectangle(box, width, height, factor=3.0, minimum=96):
    x, y, w, h = box
    if w <= 0 or h <= 0:
        raise ValueError('Empty original bounding box')
    cx, cy = x + w / 2, y + h / 2
    cw, ch = min(width, max(minimum, w * factor)), min(height, max(minimum, h * factor))
    left = max(0, min(width - math.ceil(cw), math.floor(cx - cw / 2)))
    top = max(0, min(height - math.ceil(ch), math.floor(cy - ch / 2)))
    return [left, top, min(width, left + math.ceil(cw)), min(height, top + math.ceil(ch))]


def source_scope_exclusions():
    result = set()
    for split in ('train', 'val'):
        source = BASE / 'archives' / (split + '.json.zip')
        if sha(source) != ARCHIVES[split]:
            raise ValueError('Original LVIS annotation archive changed')
        with zipfile.ZipFile(source) as archive:
            data = json.loads(archive.read(archive.namelist()[0]))
        # Avoid contradictory supervision from the separate industrial-container
        # category. It is not silently treated as an ordinary negative bin.
        result.update(a['image_id'] for a in data['annotations'] if a['category_id'] == 406)
        del data
    return result


def verify_parent_data(root):
    root = Path(root)
    prep = read(root / 'preparation.json')
    if sha(POLICY) != prep['policy_sha256'] or sha(root / 'manifest.jsonl') != prep['manifest_sha256']:
        raise ValueError('Verified LVIS source manifest/policy changed')
    source_selection = read(BASE / 'verified_original_selection.json')
    originals = {r['id']: r for r in source_selection['images']}
    records = rows(root / 'manifest.jsonl')
    for split, expected in ARCHIVES.items():
        if sha(BASE / 'archives' / (split + '.json.zip')) != expected:
            raise ValueError('Original source annotation archive changed')
    for row in records:
        source = originals[row['lvis_image_id']]
        if (row['annotation_origin'] != 'public_original_human_mask'
                or row['source'] != 'LVIS_v1_original' or not exhaustive_trash(source, source['annotations'])
                or row['source_archive_sha256'] != ARCHIVES[source['source_split']]):
            raise ValueError('Unverified or incomplete source mask')
        if (sha(row['image']) != row['sha256'] or sha(row['mask']) != row['mask_sha256']
                or sha(row['original_image']) != row['original_image_sha256']):
            raise ValueError('Verified source image/mask changed')
        with Image.open(row['mask']) as im:
            actual = np.array(im)
        if not np.array_equal(actual, human_trash_mask(source)):
            raise ValueError('Mask is not the original human LVIS polygon rasterization')
    return records, prep


def prepare(output):
    source_root = ROOT / 'datasets/verified_lvis_trash_v1'
    parents, prep = verify_parent_data(source_root)
    excluded_scope = source_scope_exclusions()
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh verified binary training dataset')
    out.mkdir(parents=True)
    selected = [r for r in parents if r['lvis_image_id'] not in excluded_scope]
    records = []
    pixel_splits = {}
    for index, parent in enumerate(selected):
        with Image.open(parent['image']) as im:
            rgb = np.array(im.convert('RGB'))
        with Image.open(parent['mask']) as im:
            mask = np.array(im)
        if not set(np.unique(mask)).issubset({0, 1}):
            raise ValueError('Expected original binary target masks')
        variants = [('original', None)]
        if parent['split'] == 'train':
            boxes = parent['target_boxes'] if not parent['verified_negative'] else [x['bbox'] for x in parent['hard_negative_objects']]
            limit = 2 if not parent['verified_negative'] else 1
            seen_boxes = set()
            for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
                rectangle = crop_rectangle(box, parent['width'], parent['height'], factor=3 if not parent['verified_negative'] else 2)
                key = tuple(rectangle)
                if key == (0, 0, parent['width'], parent['height']) or key in seen_boxes:
                    continue
                seen_boxes.add(key)
                variants.append(('crop' + str(len(seen_boxes)), rectangle))
                if len(seen_boxes) == limit:
                    break
        for tag, rectangle in variants:
            if rectangle:
                l, t, r, b = rectangle
                pixels, target = rgb[t:b, l:r], mask[t:b, l:r]
            else:
                pixels, target = rgb, mask
            if not parent['verified_negative'] and not target.any():
                continue
            pixel_sha = hashlib.sha256(pixels.tobytes()).hexdigest()
            if pixel_sha in pixel_splits:
                if pixel_splits[pixel_sha] != parent['split']:
                    raise ValueError('A derived source photo crosses partitions')
                continue
            pixel_splits[pixel_sha] = parent['split']
            sid = parent['id'] + '__' + tag
            image = out / 'images' / parent['split'] / (sid + ('.png' if rectangle else Path(parent['image']).suffix))
            label = out / 'masks' / parent['split'] / (sid + '.png')
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            if rectangle:
                Image.fromarray(pixels).save(image)
            else:
                os.link(parent['image'], image)
            Image.fromarray(target).save(label)
            records.append({'id': sid, 'parent_id': parent['id'], 'group': parent['group'],
                'image': str(image), 'mask': str(label), 'sha256': sha(image), 'mask_sha256': sha(label),
                'pixel_sha256': pixel_sha, 'width': pixels.shape[1], 'height': pixels.shape[0],
                'split': parent['split'], 'source': 'LVIS_v1_original', 'lvis_image_id': parent['lvis_image_id'],
                'parent_image_sha256': parent['sha256'], 'parent_mask_sha256': parent['mask_sha256'],
                'parent_annotation_ids': parent['annotation_ids'], 'crop_rectangle': rectangle,
                'verified_negative': parent['verified_negative'], 'source_archive_sha256': parent['source_archive_sha256'],
                'annotation_origin': 'public_original_human_mask' if not rectangle else 'public_human_mask_exact_crop',
                'local_human_approval': False, 'teacher_or_model_target_used': False})
        if index % 500 == 0:
            print(f'Preparando ejemplos humanos de tachos: {index + 1}/{len(selected)}', flush=True)
    for split in ('train', 'val', 'test'):
        (out / (split + '.txt')).write_text(''.join(r['image'] + '\n' for r in records if r['split'] == split), encoding='utf-8')
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
    config = {'path': str(out), 'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt',
              'masks_dir': 'masks', 'names': {0: 'not_trash_can', 1: 'trash_can'}}
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    result = {'task': 'verified_trash_specialist', 'source_images': len(selected), 'samples': len(records),
        'images_by_split': dict(Counter(r['split'] for r in records)),
        'original_images_by_split': dict(Counter(r['split'] for r in selected)),
        'derived_training_crops': sum(r['crop_rectangle'] is not None for r in records),
        'positive_original_by_split': dict(Counter(r['split'] for r in selected if not r['verified_negative'])),
        'negative_original_by_split': dict(Counter(r['split'] for r in selected if r['verified_negative'])),
        'scope_quarantined_other_containers': [r['id'] for r in parents if r['lvis_image_id'] in excluded_scope],
        'manifest_sha256': sha(out / 'manifest.jsonl'), 'dataset_yaml_sha256': sha(out / 'dataset.yaml'),
        'parent_dataset': str(source_root), 'parent_manifest_sha256': prep['manifest_sha256'],
        'original_selection_sha256': sha(BASE / 'verified_original_selection.json'),
        'policy_sha256': sha(POLICY), 'automatic_masks_used': 0, 'teacher_targets_used': 0,
        'assistant_labels_used': 0, 'campus_images_used': 0,
        'split_list_sha256': {s: sha(out / (s + '.txt')) for s in ('train', 'val', 'test')},
        'note': 'Crops are exact image/mask slices of original human labels, not new independent annotations. Validation/test contain full original images only.'}
    save_json(out / 'preparation.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def verify_dataset(data):
    root = Path(data).resolve().parent
    prep = read(root / 'preparation.json')
    if (prep['automatic_masks_used'] or prep['teacher_targets_used'] or prep['assistant_labels_used']
            or sha(POLICY) != prep['policy_sha256'] or sha(root / 'manifest.jsonl') != prep['manifest_sha256']
            or sha(data) != prep['dataset_yaml_sha256']):
        raise ValueError('Strict source/target policy or data identity changed')
    parents, parent_prep = verify_parent_data(prep['parent_dataset'])
    if parent_prep['manifest_sha256'] != prep['parent_manifest_sha256'] or sha(BASE / 'verified_original_selection.json') != prep['original_selection_sha256']:
        raise ValueError('Original human annotation provenance changed')
    parent_by_id = {r['id']: r for r in parents}
    config = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    if config['names'] != {0: 'not_trash_can', 1: 'trash_can'} or Path(config['path']).resolve() != root:
        raise ValueError('Binary class/path contract changed')
    records = rows(root / 'manifest.jsonl')
    groups = {}
    last_id = None
    for row in records:
        parent = parent_by_id[row['parent_id']]
        if (row['group'] != parent['group'] or row['lvis_image_id'] != parent['lvis_image_id']
                or row['verified_negative'] != parent['verified_negative']):
            raise ValueError('Source identity/category coverage changed')
        if row['group'] in groups and groups[row['group']] != row['split']:
            raise ValueError('A source parent photo crosses partitions')
        groups[row['group']] = row['split']
        if row['split'] != parent['split'] or (row['split'] != 'train' and row['crop_rectangle'] is not None):
            raise ValueError('Held-out source image transformed or split moved')
        if parent['id'] != last_id:
            with Image.open(parent['image']) as im:
                rgb = np.array(im.convert('RGB'))
            with Image.open(parent['mask']) as im:
                original = np.array(im)
            last_id = parent['id']
        rectangle = row['crop_rectangle']
        if rectangle:
            l, t, r, b = rectangle
            if not (0 <= l < r <= parent['width'] and 0 <= t < b <= parent['height']):
                raise ValueError('Crop escapes original image coordinates')
            expected = original[t:b, l:r]
            pixels = rgb[t:b, l:r]
        else:
            expected, pixels = original, rgb
        if sha(row['mask']) != row['mask_sha256'] or sha(row['image']) != row['sha256']:
            raise ValueError('Training photo/mask changed')
        with Image.open(row['mask']) as im:
            if not np.array_equal(np.array(im), expected):
                raise ValueError('Training mask differs from original human pixels')
        if hashlib.sha256(pixels.tobytes()).hexdigest() != row['pixel_sha256']:
            raise ValueError('Photo crop coordinates differ from human mask coordinates')
        with Image.open(row['image']) as im:
            if not np.array_equal(np.array(im.convert('RGB')), pixels):
                raise ValueError('Training photo differs from its exact original source crop')
        if row['teacher_or_model_target_used'] or row['annotation_origin'] not in {'public_original_human_mask', 'public_human_mask_exact_crop'}:
            raise ValueError('Automatic supervision is forbidden')
    for split in ('train', 'val', 'test'):
        if sha(root / (split + '.txt')) != prep['split_list_sha256'][split]:
            raise ValueError('Frozen split list changed')
        if (root / (split + '.txt')).read_text(encoding='utf-8').splitlines() != [r['image'] for r in records if r['split'] == split]:
            raise ValueError('Eligible image list differs from verified manifest')
    return root, records, prep


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/verified_trash_train_v1')
    prepare(parser.parse_args().output)

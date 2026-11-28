"""Original LVIS boxes for REAL22 row10, with train/val-only source verification.

Uses the checks in verified_trash_dataset.verify_parent_data, scoped before any
image/mask open. No held-out test image is opened, linked, labelled or evaluated.
Only original human LVIS category23 bboxes are detector targets; masks are read
solely to verify provenance against the original human polygons.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import yaml

from public_priority_segmentation import ROOT, sha, save_json
from verified_data import POLICY, read, rows
from verified_lvis_trash import BASE, ARCHIVES, exhaustive_trash, human_trash_mask

NAMES = ['person', 'car', 'motorcycle', 'bus', 'bicycle', 'stairs', 'pothole',
         'pole', 'traffic_sign', 'obstacle', 'trash_can', 'ramp', 'curb_step',
         'door', 'glass_door', 'chair', 'table_desk', 'backpack',
         'construction_barrier', 'handrail', 'cone', 'fire_extinguisher']
DEFAULT_DATA = ROOT / 'datasets/integral_detector_trash_v1'
SOURCE = ROOT / 'datasets/verified_lvis_trash_v1'
PARTITIONS = ROOT / 'datasets/verified_trash_train_v1'


def selected_originals():
    """Verify metadata globally and original source pixels only for train/val."""
    prep, partition_prep = read(SOURCE / 'preparation.json'), read(PARTITIONS / 'preparation.json')
    if sha(POLICY) != prep['policy_sha256'] or sha(SOURCE / 'manifest.jsonl') != prep['manifest_sha256']:
        raise ValueError('Verified LVIS source manifest/policy changed')
    if (sha(POLICY) != partition_prep['policy_sha256']
            or sha(PARTITIONS / 'manifest.jsonl') != partition_prep['manifest_sha256']
            or prep['manifest_sha256'] != partition_prep['parent_manifest_sha256']
            or sha(BASE / 'verified_original_selection.json') != partition_prep['original_selection_sha256']):
        raise ValueError('Frozen allowed partitions or original selection changed')
    if any(partition_prep[k] for k in ('automatic_masks_used', 'teacher_targets_used',
                                     'assistant_labels_used', 'campus_images_used')):
        raise ValueError('Forbidden source supervision')
    for split, expected in ARCHIVES.items():
        if sha(BASE / 'archives' / (split + '.json.zip')) != expected:
            raise ValueError('Original human LVIS archive changed')
    admissible = [r for r in rows(PARTITIONS / 'manifest.jsonl')
                  if r['split'] in {'train', 'val'} and r['crop_rectangle'] is None]
    if dict(Counter(r['split'] for r in admissible)) != {'train': 2723, 'val': 257}:
        raise ValueError('Expected frozen 2723 train and 257 val original photos')
    parent_by_id = {r['id']: r for r in rows(SOURCE / 'manifest.jsonl')}
    originals = {r['id']: r for r in read(BASE / 'verified_original_selection.json')['images']}
    result, seen_groups = [], {}
    for item in admissible:
        row = parent_by_id[item['parent_id']]
        source = originals[row['lvis_image_id']]
        if (row['split'] != item['split'] or row['group'] != item['group']
                or row['lvis_image_id'] != item['lvis_image_id']
                or row['annotation_origin'] != 'public_original_human_mask'
                or item['annotation_origin'] != 'public_original_human_mask'
                or item['teacher_or_model_target_used']
                or row['source'] != 'LVIS_v1_original'
                or not exhaustive_trash(source, source['annotations'])
                or row['source_archive_sha256'] != ARCHIVES[source['source_split']]
                or row['target_boxes'] != [a['bbox'] for a in source['annotations']]
                or row['annotation_ids'] != [a['id'] for a in source['annotations']]
                or row['verified_negative'] != (not source['annotations'])
                or row['verified_negative'] != item['verified_negative']):
            raise ValueError('Source box/category/coverage/partition differs from original human labels')
        if row['group'] in seen_groups and seen_groups[row['group']] != row['split']:
            raise ValueError('Source photo group crosses train/val')
        seen_groups[row['group']] = row['split']
        if (sha(row['image']) != row['sha256'] or sha(row['mask']) != row['mask_sha256']
                or sha(row['original_image']) != row['original_image_sha256']
                or sha(item['image']) != item['sha256'] or item['sha256'] != row['sha256']):
            raise ValueError('Verified original source image/mask changed')
        with Image.open(row['mask']) as image:
            actual = np.array(image)
        if not np.array_equal(actual, human_trash_mask(source)):
            raise ValueError('Source mask differs from original human LVIS polygons')
        result.append(row)
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('Original photos repeated')
    return result, {'parent_manifest_sha256': prep['manifest_sha256'],
                    'partition_manifest_sha256': partition_prep['manifest_sha256'],
                    'original_selection_sha256': partition_prep['original_selection_sha256'],
                    'policy_sha256': sha(POLICY)}


def label_text(row):
    """Exact xywh coordinate conversion of the original human boxes."""
    labels = []
    width, height = row['width'], row['height']
    for x, y, w, h in row['target_boxes']:
        if not (0 <= x < x+w <= width + 1e-4 and 0 <= y < y+h <= height + 1e-4 and w > 0 and h > 0):
            raise ValueError('Original LVIS bbox outside image; do not silently clip labels')
        labels.append('10 ' + ' '.join(format(v, '.12g') for v in
                      ((x+w/2)/width, (y+h/2)/height, w/width, h/height)))
    if bool(labels) == row['verified_negative']:
        raise ValueError('Explicit negative/positive box contract changed')
    return ''.join(line + '\n' for line in labels)


def prepare(output=DEFAULT_DATA):
    records, provenance = selected_originals()
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh integral_detector_trash dataset directory')
    # Validate all original boxes before creating any derived file.
    labels = {row['id']: label_text(row) for row in records}
    out.mkdir(parents=True)
    manifest = []
    for row in records:
        image = out / 'images' / row['split'] / (row['id'] + Path(row['image']).suffix)
        label = out / 'labels' / row['split'] / (row['id'] + '.txt')
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(row['image'], image)
        except OSError:
            shutil.copy2(row['image'], image)
        label.write_text(labels[row['id']], encoding='utf-8')
        manifest.append({'id': row['id'], 'parent_id': row['id'], 'image': str(image),
                         'label': str(label), 'sha256': row['sha256'], 'label_sha256': sha(label),
                         'split': row['split'], 'group': row['group'], 'source': row['source'],
                         'source_annotation_ids': row['annotation_ids'], 'lvis_category_id': 23,
                         'detector_class_id': 10, 'verified_negative': row['verified_negative'],
                         'annotation_origin': 'public_original_human_bbox',
                         'automatic_targets_used': False, 'crop_rectangle': None})
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in manifest), encoding='utf-8')
    for split in ('train', 'val'):
        (out / f'{split}.txt').write_text(''.join(r['image']+'\n' for r in manifest if r['split'] == split), encoding='utf-8')
    (out / 'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'train.txt',
         'val': 'val.txt', 'names': dict(enumerate(NAMES))}, sort_keys=False), encoding='utf-8')
    report = {**provenance, 'task': 'integral_detector_trash_row10_original_boxes',
              'images_by_split': dict(Counter(r['split'] for r in manifest)),
              'negative_images_by_split': dict(Counter(r['split'] for r in manifest if r['verified_negative'])),
              'manifest_sha256': sha(out / 'manifest.jsonl'), 'yaml_sha256': sha(out / 'data.yaml'),
              'split_list_sha256': {s: sha(out / f'{s}.txt') for s in ('train', 'val')},
              'automatic_targets_used': 0, 'campus_images_used': 0, 'assistant_labels_used': 0,
              'test_images_opened': 0, 'test_metrics_used': False,
              'unknown_classes': 'No labels or loss for the other 21 classes'}
    save_json(out / 'preparation.json', report)
    return report


def verify(data):
    out = Path(data).resolve().parent
    records, provenance = selected_originals()
    prep = read(out / 'preparation.json')
    if any(prep[k] != value for k, value in provenance.items()):
        raise ValueError('Source provenance changed')
    if sha(data) != prep['yaml_sha256'] or sha(out / 'manifest.jsonl') != prep['manifest_sha256']:
        raise ValueError('Detector dataset changed')
    cfg = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    if cfg != {'path': str(out), 'train': 'train.txt', 'val': 'val.txt', 'names': dict(enumerate(NAMES))}:
        raise ValueError('22-class or split/path contract changed')
    by_id = {r['id']: r for r in records}
    manifest = rows(out / 'manifest.jsonl')
    if len(manifest) != len(records) or {r['id'] for r in manifest} != set(by_id):
        raise ValueError('Allowed train/val original set changed')
    for item in manifest:
        row = by_id[item['id']]
        if (item['split'] != row['split'] or item['verified_negative'] != row['verified_negative']
                or item['group'] != row['group'] or item['source_annotation_ids'] != row['annotation_ids']
                or sha(item['image']) != row['sha256'] or sha(item['image']) != item['sha256']
                or sha(item['label']) != item['label_sha256']
                or Path(item['label']).read_text(encoding='utf-8') != label_text(row)
                or item['automatic_targets_used']):
            raise ValueError('Detector input differs from original human source boxes')
    for split in ('train', 'val'):
        path = out / f'{split}.txt'
        if sha(path) != prep['split_list_sha256'][split] or path.read_text(encoding='utf-8').splitlines() != [r['image'] for r in manifest if r['split'] == split]:
            raise ValueError('Frozen detector input list changed')
    return records, prep


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.output / 'data.yaml')[1] if args.check else prepare(args.output), indent=2))

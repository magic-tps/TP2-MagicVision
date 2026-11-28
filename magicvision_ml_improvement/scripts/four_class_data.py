"""Immutable, original-human ADE data for exactly four sigmoid object channels.

PNG values are 0 for supervised background, 1..4 for the four objects and 255
for unknown. Background never consumes a model output channel. This module
only prepares/loads annotations; it never trains or predicts on any split.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from integral_ade_replay import verify_dataset as verify_parent
from verified_data import ADE_SHA, POLICY, ROOT, read, rows, sha

POLICY_SHA256 = '598ec3aac98ad521aabd944ef1e1c55b131cb5ba5b3455e6ca2d540ab0d4d66a'
OBJECT_CLASSES = ('person', 'trash_can', 'stairs', 'door')
ADE_ZERO_BASED_IDS = ((12,), (138,), (53, 59), (14, 58))
SPLITS = ('train', 'val', 'test', 'validation_background')
EXPECTED_COUNTS = {'train': 20119, 'val': 577, 'test': 463, 'validation_background': 946}
DEFAULT_SOURCE = ROOT / 'datasets/verified_ade150_replay_v2/dataset.yaml'
DEFAULT_OUTPUT = ROOT / 'datasets/verified_priority4_sigmoid_v1'


def remap_ade150_priority4(mask):
    """Map verified zero-based ADE150 IDs to PNG 0/1/2/3/4/255 on CPU."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError('Expected a two-dimensional uint8 ADE150 mask')
    if np.any((mask > 149) & (mask != 255)):
        raise ValueError('ADE150 labels must be zero-based 0..149 or unknown 255')
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[255] = 255
    for target, source_ids in enumerate(ADE_ZERO_BASED_IDS, 1):
        lookup[list(source_ids)] = target
    return lookup[mask]


def mask_to_sigmoid_targets(mask):
    """Return CPU float32 (targets, valid), both shaped (4,H,W).

    Known background has four zero targets and four valid supervision entries.
    Unknown pixels have four zero targets and four zero validity entries.
    Each object pixel is positive only for its own target-1 output channel.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, (0, 1, 2, 3, 4, 255)).all():
        raise ValueError('Expected a priority4 PNG mask with values 0..4 or 255')
    targets = (mask[None] == np.arange(1, 5)[:, None, None]).astype(np.float32)
    valid = np.broadcast_to(mask[None] != 255, targets.shape).astype(np.float32).copy()
    return targets, valid


# Short alias for trainers that explicitly build their own batches.
sigmoid_targets = mask_to_sigmoid_targets


def letterbox_rgb_mask(rgb, categorical, image_size=640):
    """Match inference geometry, with RGB 114 and unknown 255 padding."""
    import cv2
    if not isinstance(image_size, int) or image_size < 1:
        raise ValueError('image_size must be a positive square side')
    if rgb.shape[:2] != categorical.shape:
        raise ValueError('Original image and mask coordinates differ')
    height, width = categorical.shape
    scale = min(image_size / height, image_size / width)
    resized_width, resized_height = round(width * scale), round(height * scale)
    rgb = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    categorical = cv2.resize(categorical, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST)
    top = round((image_size - resized_height) / 2 - 0.1)
    left = round((image_size - resized_width) / 2 - 0.1)
    bottom, right = image_size - resized_height - top, image_size - resized_width - left
    rgb = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    categorical = cv2.copyMakeBorder(categorical, top, bottom, left, right, cv2.BORDER_CONSTANT, value=255)
    return rgb, categorical


def _policy_gate():
    if sha(POLICY) != POLICY_SHA256:
        raise ValueError('The immutable verified source policy changed')
    policy = read(POLICY)
    if (policy['automatic_proposals_allowed_for_training']
            or policy['assistant_corrections_allowed_for_training']
            or policy['unknown_pixel_id'] != 255):
        raise ValueError('Original-human-only policy is required')


def validate_source_records(records):
    """Reject leakage or unsupported provenance before creating any targets."""
    counts = dict(Counter(r['split'] for r in records))
    if counts != EXPECTED_COUNTS or len({r['id'] for r in records}) != len(records):
        raise ValueError('The complete immutable replay partitions are required')
    pixel_splits = {}
    for record in records:
        if (record['source'] != 'ADE20K_original'
                or record['annotation_origin'] != 'public_original_human_mask'
                or record['source_archive_sha256'] != ADE_SHA
                or record.get('partial_supervision') is not False):
            raise ValueError('Only original human ADE annotations are allowed')
        expected_source = 'training' if record['split'] == 'train' else 'validation'
        if record['source_split'] != expected_source:
            raise ValueError('Official validation/test images cannot enter training')
        old_split = pixel_splits.setdefault(record['pixel_sha256'], record['split'])
        if old_split != record['split']:
            raise ValueError('Original photograph crosses partitions')


def _aggregate_pixel_statistics(records):
    result = {}
    for split in SPLITS:
        members = [record for record in records if record['split'] == split]
        result[split] = {key: sum(record[key] for record in members)
                         for key in ('background_pixels', 'unknown_pixels', 'supervised_pixels')}
        result[split]['object_pixels'] = {
            name: sum(record['object_pixel_counts'][name] for record in members)
            for name in OBJECT_CLASSES}
    return result


def prepare(source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT, workers=8):
    _policy_gate()
    source = Path(source).resolve()
    if source != DEFAULT_SOURCE.resolve():
        raise ValueError('This version derives exclusively from verified_ade150_replay_v2')
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError('Use a new immutable output directory')
    print('Verifying complete original-human ADE replay before derivation...', flush=True)
    parent_root, parent_records, parent_prep = verify_parent(source)
    validate_source_records(parent_records)
    out.mkdir(parents=True)

    def one(parent):
        with Image.open(parent['mask']) as im:
            mapped = remap_ade150_priority4(np.array(im))
        target = out / 'masks' / parent['split'] / (parent['id'] + '.png')
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mapped).save(target)
        # All photographs keep the verified parent paths, with no image copies.
        record = dict(parent)
        counts = np.bincount(mapped.ravel(), minlength=256)
        record.update(mask=str(target), mask_sha256=sha(target),
                      parent_mask=parent['mask'], parent_mask_sha256=parent['mask_sha256'],
                      target_encoding='background0_objects1to4_unknown255',
                      object_classes=list(OBJECT_CLASSES),
                      priority_classes=[OBJECT_CLASSES[c - 1] for c in range(1, 5) if np.any(mapped == c)],
                      contains_priority_classes=[OBJECT_CLASSES[c - 1] for c in range(1, 5) if counts[c]],
                      object_pixel_counts={name: int(counts[c]) for c, name in enumerate(OBJECT_CLASSES, 1)},
                      background_pixels=int(counts[0]), unknown_pixels=int(counts[255]),
                      supervised_pixels=int(mapped.size - counts[255]),
                      replay_background=not bool(np.any((mapped > 0) & (mapped != 255))))
        return record

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, record in enumerate(pool.map(one, parent_records)):
            records.append(record)
            if index % 2000 == 0:
                print(f'Preparing four-class masks: {index + 1}/{len(parent_records)}', flush=True)
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
    for split in SPLITS:
        # Preserve all images, including original training negatives.
        (out / (split + '.txt')).write_bytes((parent_root / (split + '.txt')).read_bytes())
    for split in ('val', 'test'):
        (out / ('benchmark_' + split + '.txt')).write_bytes((parent_root / ('benchmark_' + split + '.txt')).read_bytes())
    config = {'path': str(out), 'task': 'priority4_independent_sigmoid_segmentation',
              'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt',
              'validation_background': 'validation_background.txt',
              'manifest': 'manifest.jsonl', 'masks_dir': 'masks',
              'names': {i: name for i, name in enumerate(OBJECT_CLASSES)},
              'object_classes': list(OBJECT_CLASSES), 'class_count': 4, 'output_channels': 4,
              'output_activation': 'sigmoid', 'mask_object_offset': 1,
              'background_mask_value': 0, 'unknown_mask_value': 255,
              'background_output_channel': None,
              'ade_zero_based_ids': {name: list(ids) for name, ids in zip(OBJECT_CLASSES, ADE_ZERO_BASED_IDS)},
              'parent_dataset': str(source)}
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (out / 'dataset.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    prep = {'schema_version': 1, 'task': config['task'], 'images': len(records),
            'images_by_split': dict(Counter(r['split'] for r in records)),
            'object_classes': list(OBJECT_CLASSES), 'class_count': 4, 'output_channels': 4,
            'output_activation': 'sigmoid', 'background_output_channel': None,
            'target_encoding': {'background': 0, 'person': 1, 'trash_can': 2, 'stairs': 3, 'door': 4, 'unknown': 255},
            'ade_zero_based_ids': config['ade_zero_based_ids'],
            'manifest_sha256': sha(out / 'manifest.jsonl'),
            'dataset_yaml_sha256': sha(out / 'dataset.yaml'), 'dataset_json_sha256': sha(out / 'dataset.json'),
            'policy_sha256': POLICY_SHA256, 'source_archive_sha256': ADE_SHA,
            'parent_dataset': str(source), 'parent_manifest_sha256': sha(parent_root / 'manifest.jsonl'),
            'parent_preparation_sha256': sha(parent_root / 'preparation.json'),
            'source_annotations_verified_against_official_zip': True,
            'source_photos_verified_against_official_zip': True,
            'derived_mask_pixels_verified_against_parent': True,
            'automatic_proposals_used': 0, 'assistant_corrections_used': 0, 'campus_manual_images_used': 0,
            'split_list_sha256': {s: sha(out / (s + '.txt')) for s in SPLITS},
            'fixed_benchmark_list_sha256': {s: sha(out / ('benchmark_' + s + '.txt')) for s in ('val', 'test')},
            'fixed_benchmark_val_images': parent_prep['fixed_benchmark_val_images'],
            'fixed_benchmark_test_images': parent_prep['fixed_benchmark_test_images'],
            'training_images_with_no_priority_class': sum(r['split'] == 'train' and r['replay_background'] for r in records),
            'training_images_with_priority_class': sum(r['split'] == 'train' and not r['replay_background'] for r in records),
            'training_uses': ['train'], 'training_validation_uses': ['val'],
            'test_used_for_training': False, 'test_predictions_created': False,
            'pixel_statistics_by_split': _aggregate_pixel_statistics(records),
            'limitations': ['Original human masks are source verified; this does not imply local human approval.',
                           'The preserved 580-image external benchmark is separate from the 577-image training-validation split.']}
    (out / 'preparation.json').write_text(json.dumps(prep, indent=2) + '\n', encoding='utf-8')
    _verify_derived(out / 'dataset.yaml', (parent_root, parent_records, parent_prep))
    print(json.dumps(prep, indent=2), flush=True)
    return prep


def _verify_derived(data, parent_verified=None):
    _policy_gate()
    data = Path(data).resolve()
    root = data.parent
    prep = read(root / 'preparation.json')
    for file, key in (('manifest.jsonl', 'manifest_sha256'), ('dataset.yaml', 'dataset_yaml_sha256'), ('dataset.json', 'dataset_json_sha256')):
        if sha(root / file) != prep[key]:
            raise ValueError('Immutable four-class artifact changed: ' + file)
    config = yaml.safe_load(data.read_text(encoding='utf-8'))
    expected_target_encoding = {'background': 0, 'person': 1, 'trash_can': 2, 'stairs': 3, 'door': 4, 'unknown': 255}
    if (Path(config['path']).resolve() != root or config['object_classes'] != list(OBJECT_CLASSES)
            or config['class_count'] != 4 or config['output_channels'] != 4
            or config['output_activation'] != 'sigmoid' or config['background_output_channel'] is not None
            or config['mask_object_offset'] != 1 or config['unknown_mask_value'] != 255
            or config['background_mask_value'] != 0):
        raise ValueError('Exactly four sigmoid object channels are required')
    if (prep['object_classes'] != list(OBJECT_CLASSES) or prep['class_count'] != 4
            or prep['output_channels'] != 4 or prep['output_activation'] != 'sigmoid'
            or prep['target_encoding'] != expected_target_encoding
            or prep['background_output_channel'] is not None
            or prep['images_by_split'] != EXPECTED_COUNTS):
        raise ValueError('Four-class preparation contract changed')
    if prep['policy_sha256'] != POLICY_SHA256 or any(prep[k] != 0 for k in ('automatic_proposals_used', 'assistant_corrections_used', 'campus_manual_images_used')):
        raise ValueError('Unsupported annotation sources are forbidden')
    parent_data = Path(prep['parent_dataset']).resolve()
    if parent_data != DEFAULT_SOURCE.resolve():
        raise ValueError('Unexpected parent dataset')
    parent_root, parents, parent_prep = parent_verified or verify_parent(parent_data)
    validate_source_records(parents)
    if (sha(parent_root / 'manifest.jsonl') != prep['parent_manifest_sha256']
            or sha(parent_root / 'preparation.json') != prep['parent_preparation_sha256']):
        raise ValueError('Original replay parent identity changed')
    records = rows(root / 'manifest.jsonl')
    validate_source_records(records)
    if prep['pixel_statistics_by_split'] != _aggregate_pixel_statistics(records):
        raise ValueError('Aggregate original-resolution pixel statistics changed')
    if [r['id'] for r in records] != [r['id'] for r in parents]:
        raise ValueError('All original replay images must be retained in original order')
    for index, (record, parent) in enumerate(zip(records, parents)):
        for key in ('image', 'sha256', 'pixel_sha256', 'split', 'source', 'source_split', 'annotation_origin',
                    'source_archive_sha256', 'source_mask_member', 'source_mask_sha256', 'source_image_member', 'source_image_sha256'):
            if record[key] != parent[key]:
                raise ValueError('Original provenance or partition changed: ' + record['id'])
        if record['parent_mask'] != parent['mask'] or record['parent_mask_sha256'] != parent['mask_sha256']:
            raise ValueError('Derived mask parent identity changed')
        if Path(record['mask']).resolve() != root / 'masks' / record['split'] / (record['id'] + '.png') or sha(record['mask']) != record['mask_sha256']:
            raise ValueError('Derived mask changed: ' + record['id'])
        with Image.open(parent['mask']) as im:
            expected = remap_ade150_priority4(np.array(im))
        with Image.open(record['mask']) as im:
            actual = np.array(im)
        if not np.array_equal(expected, actual):
            raise ValueError('Four-class pixels differ from original-human mapping: ' + record['id'])
        counts = np.bincount(actual.ravel(), minlength=256)
        if (record['object_pixel_counts'] != {name: int(counts[c]) for c, name in enumerate(OBJECT_CLASSES, 1)}
                or record['background_pixels'] != int(counts[0]) or record['unknown_pixels'] != int(counts[255])
                or record['supervised_pixels'] != int(actual.size - counts[255])
                or record['contains_priority_classes'] != [OBJECT_CLASSES[c - 1] for c in range(1, 5) if counts[c]]):
            raise ValueError('Original-resolution pixel statistics changed')
        if index % 5000 == 0:
            print(f'Verifying four-class pixels and statistics: {index + 1}/{len(records)}', flush=True)
    for split in SPLITS:
        target = root / (split + '.txt')
        if sha(target) != prep['split_list_sha256'][split] or target.read_bytes() != (parent_root / target.name).read_bytes():
            raise ValueError('Original partition list changed: ' + split)
    for split in ('val', 'test'):
        target = root / ('benchmark_' + split + '.txt')
        if (sha(target) != prep['fixed_benchmark_list_sha256'][split]
                or target.read_bytes() != (parent_root / target.name).read_bytes()):
            raise ValueError('Fixed external benchmark changed')
    return root, records, prep


def verify_dataset(data_json_or_yaml):
    """Verify parent original photos/masks, then every derived pixel and split."""
    return _verify_derived(data_json_or_yaml)


class FourClassSegmentationDataset:
    """CPU PyTorch-compatible dataset with exactly four target channels.

    Call verify_dataset once before selecting records. Letterboxing matches
    inference geometry and adds unknown rather than background mask pixels.
    """
    def __init__(self, records, image_size=640, augment=False, include_dense_targets=True):
        self.records = list(records)
        self.image_size = image_size
        self.augment = augment
        self.include_dense_targets = include_dense_targets

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch
        record = self.records[index]
        with Image.open(record['image']) as image:
            rgb = np.array(image.convert('RGB'))
        with Image.open(record['mask']) as mask:
            categorical = np.array(mask)
        rgb, categorical = letterbox_rgb_mask(rgb, categorical, self.image_size)
        if self.augment and np.random.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            categorical = categorical[:, ::-1].copy()
        image_tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255)
        result = {'image': image_tensor, 'mask': torch.from_numpy(categorical.copy()), 'id': record['id']}
        if self.include_dense_targets:
            targets, valid = mask_to_sigmoid_targets(categorical)
            result.update(target=torch.from_numpy(targets), valid=torch.from_numpy(valid))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify'))
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--data', type=Path, default=DEFAULT_OUTPUT / 'dataset.yaml')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.source, args.output, args.workers)
    else:
        root, records, prep = verify_dataset(args.data)
        print(json.dumps({'verified': str(root), 'images': len(records), 'images_by_split': prep['images_by_split'], 'output_channels': 4}, indent=2))

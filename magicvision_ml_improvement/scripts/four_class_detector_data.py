"""Prepare four-class detection from original manual boxes with class coverage.

Only LVIS23/793 original instance boxes and Open Images xclick Stairs/Door
boxes are eligible. Pending cache labels, semantic components and automatic
proposals are never read. Source partial coverage must also mask detector BCE.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import urllib.request

import imagehash
import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from scripts.four_class_detector_sources import iter_archive_array, read_jsonl, LVIS, OID_CACHES
from scripts.integral_detector_trash_data import selected_originals
from scripts.verified_data import POLICY as PARENT_POLICY, cross_split_quarantine

NAMES = ['person', 'trash_can', 'stairs', 'door']
NEW_POLICY = ROOT / 'configs/verified_detection4_policy_v1.json'
PARENT_SHA = '598ec3aac98ad521aabd944ef1e1c55b131cb5ba5b3455e6ca2d540ab0d4d66a'
DEFAULT_OUTPUT = ROOT / 'datasets/verified_detection4_v1'
OID_CLASSES = {'/m/01lynh': 2, '/m/02dgv': 3}
CSV_SOURCES = {
    'classes': ('datasets/openimages/metadata/classes.csv', 'https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv', '2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e'),
    'train_boxes': ('datasets/openimages_train/metadata/boxes.csv', 'https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv', 'dfc9637907a6b105f87e435bac91a5ee9b29af3ff8391168f86c1d63879786b6'),
    'validation_boxes': ('datasets/openimages/metadata/boxes.csv', 'https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv', 'd8bbd59410af14835d7733165a7bb8a3f0213981b22dd5077b0b9f7878991ff2'),
    'train_metadata': ('datasets/openimages_train/metadata/metadata.csv', 'https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv', '05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0'),
    'validation_metadata': ('datasets/openimages/metadata/metadata.csv', 'https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv', 'ed93a0e121fe345effdfc7359b848dbc64a1ff6778c8c73563157cb500b33a17'),
}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def policy_gate():
    policy = read_json(NEW_POLICY)
    if sha256(PARENT_POLICY) != PARENT_SHA or policy['parent_policy_sha256'] != PARENT_SHA:
        raise ValueError('Immutable parent source policy changed')
    for key in ('automatic_proposals_allowed_for_training', 'assistant_corrections_allowed_for_training',
                'unapproved_campus_labels_allowed', 'semantic_connected_components_as_instance_gt_allowed',
                'missing_class_annotations_imply_negative'):
        if policy[key] is not False:
            raise ValueError('Strict original-human instance policy is required')
    if policy['object_classes'] != NAMES or not policy['partial_class_coverage_required_in_training_and_evaluation']:
        raise ValueError('Exactly four classes with explicit coverage are required')


def verify_csv_sources(remote=False):
    def one(item):
        key, (relative, url, expected) = item
        path = ROOT / relative
        if sha256(path) != expected:
            raise ValueError('Pinned official Open Images CSV changed: ' + key)
        result = {'path': str(path), 'url': url, 'sha256': expected, 'bytes': path.stat().st_size}
        if remote:
            with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=40) as response:
                etag = response.headers.get('ETag', '').strip('"')
                remote_size = int(response.headers['Content-Length'])
                headers = {'etag': etag, 'content_length': remote_size, 'google_hash': response.headers.get('x-goog-hash')}
            with path.open('rb') as stream:
                local_md5 = hashlib.file_digest(stream, 'md5').hexdigest()
            if remote_size != path.stat().st_size or local_md5 != etag:
                raise ValueError('Official object identity differs from cached CSV: ' + key)
            result.update(official_head=headers, local_md5=local_md5, official_object_etag_and_size_match=True,
                          checked_utc=datetime.now(timezone.utc).isoformat())
        return key, result
    with ThreadPoolExecutor(max_workers=3) as executor:
        return dict(executor.map(one, CSV_SOURCES.items()))


def lvis_coverage(image, annotations, category):
    subset = [annotation for annotation in annotations if annotation['category_id'] == category]
    return (category not in image['not_exhaustive_category_ids']
            and (bool(subset) or category in image['neg_category_ids'])
            and not (subset and category in image['neg_category_ids']))


def valid_xyxy(box, width, height):
    return (len(box) == 4 and all(math.isfinite(float(value)) for value in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def manual_oid_box(row):
    if (row['Source'] != 'xclick' or row['Confidence'] != '1'
            or row['IsGroupOf'] != '0' or row['IsDepiction'] != '0'):
        return False
    return valid_xyxy([float(row['XMin']), float(row['YMin']), float(row['XMax']), float(row['YMax'])], 1, 1)


def _row_base(parent, *, source, image_id, split, image, width, height, boxes, coverage, source_annotations):
    return {'id': image_id, 'image': str(Path(image).resolve()), 'sha256': parent['sha256'],
            'split': split, 'source': source, 'source_split': parent['source_split'],
            'width': int(width), 'height': int(height), 'boxes': boxes, 'exhaustive_classes': sorted(coverage),
            'annotation_origin': 'public_original_human_bbox',
            'source_annotation_sha256': canonical_sha(source_annotations), 'source_annotations': source_annotations,
            'automatic_targets_used': False, 'derived_from_semantic_components': False,
            'assistant_labels_used': False, 'campus_labels_used': False, 'local_human_approval': False,
            'group': source + ':' + image_id, 'phash': parent['phash'],
            'pixel_sha256': parent.get('pixel_sha256'), 'parent_image': str(Path(image).resolve())}


def lvis_rows():
    parents, provenance = selected_originals()  # Verifies original train/val source; does not open test281.
    by_image = {row['lvis_image_id']: row for row in parents}
    selection_path = LVIS / 'verified_original_selection.json'
    originals = {image['id']: image for image in read_json(selection_path)['images']}
    annotations = defaultdict(list)
    for split in ('train', 'val'):
        for annotation in iter_archive_array(LVIS / 'archives' / (split + '.json.zip'), 'annotations'):
            if annotation['image_id'] in by_image and annotation['category_id'] in (23, 793):
                annotations[annotation['image_id']].append(annotation)
        print('Verified original LVIS instance boxes: ' + split, flush=True)
    records = []
    for image_id, parent in by_image.items():
        boxes, coverage, lineage = [], [], []
        original = originals[image_id]
        for category, class_id in ((793, 0), (23, 1)):
            selected = [annotation for annotation in annotations[image_id] if annotation['category_id'] == category]
            if not lvis_coverage(original, annotations[image_id], category):
                continue
            mapped = []
            for annotation in selected:
                x, y, width, height = annotation['bbox']
                coordinates = [x, y, round(x + width, 10), round(y + height, 10)]
                if not valid_xyxy(coordinates, parent['width'], parent['height']):
                    raise ValueError('Original LVIS box outside original coordinates; do not clip')
                mapped.append({'class_id': class_id, 'bbox_xyxy': coordinates,
                               'source_annotation_id': annotation['id'], 'source_category_id': category})
                lineage.append({'id': annotation['id'], 'category_id': category, 'bbox': annotation['bbox'],
                                'source_archive_sha256': parent['source_archive_sha256']})
            coverage.append(class_id)
            boxes.extend(mapped)
        if 1 not in coverage:
            raise ValueError('Frozen original trash supervision was lost')
        record = _row_base(parent, source='LVIS_v1_original', image_id=parent['id'], split=parent['split'],
                           image=parent['image'], width=parent['width'], height=parent['height'],
                           boxes=boxes, coverage=coverage, source_annotations=lineage)
        record.update(lvis_image_id=image_id, source_archive_sha256=parent['source_archive_sha256'],
                      original_image=parent['original_image'], original_image_sha256=parent['original_image_sha256'])
        records.append(record)
    return records, provenance


def openimages_rows():
    photos, cache_hashes = {}, {}
    for cache in OID_CACHES:
        manifest = ROOT / 'datasets' / cache / 'manifest.jsonl'
        cache_hashes[str(manifest)] = sha256(manifest)
        for row in read_jsonl(manifest):
            path = manifest.parent / 'images' / (row['source_image_id'] + '.jpg')
            if path.is_file():
                if row['source_image_id'] in photos and photos[row['source_image_id']]['sha256'] != row['sha256']:
                    raise ValueError('Ambiguous cached public photograph')
                photos[row['source_image_id']] = {**row, 'resolved_image': str(path)}
    records, rejected = [], Counter()
    for source_split, prefix in (('train', 'train'), ('validation', 'validation')):
        annotations = defaultdict(list)
        with (ROOT / CSV_SOURCES[prefix + '_boxes'][0]).open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            label_column, image_column = header.index('LabelName'), header.index('ImageID')
            for line_number, values in enumerate(reader, 2):
                if values and values[label_column] in OID_CLASSES and values[image_column] in photos:
                    row = dict(zip(header, values))
                    annotations[row['ImageID']].append({**row, 'source_csv_line': line_number})
        metadata = {}
        with (ROOT / CSV_SOURCES[prefix + '_metadata'][0]).open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            image_column = header.index('ImageID')
            for values in reader:
                if values and values[image_column] in annotations:
                    row = dict(zip(header, values))
                    metadata[row['ImageID']] = row
        for image_id in sorted(annotations):
            parent, info = photos[image_id], metadata.get(image_id)
            if parent['source_split'] != source_split or info is None:
                continue
            official_url = f'https://open-images-dataset.s3.amazonaws.com/{source_split}/{image_id}.jpg'
            if parent.get('download_url') != official_url:
                raise ValueError('Cached public photograph has no matching original Open Images acquisition URL')
            if info['License'].rstrip('/') not in ('https://creativecommons.org/licenses/by/2.0', 'http://creativecommons.org/licenses/by/2.0'):
                rejected['license_not_source_CC_BY_2_0'] += 1
                continue
            try:
                rotation = float(info['Rotation'])
            except (ValueError, TypeError):
                rejected['rotation_not_explicit_zero'] += 1
                continue
            if rotation != 0:
                rejected['rotation_not_explicit_zero'] += 1
                continue
            boxes, coverage, lineage = [], [], []
            for mid, class_id in OID_CLASSES.items():
                selected = [row for row in annotations[image_id] if row['LabelName'] == mid]
                if not selected:
                    continue
                if not all(manual_oid_box(row) for row in selected):
                    rejected['image_class_not_all_manual_individual_real_boxes'] += 1
                    continue
                coverage.append(class_id)
                for row in selected:
                    coordinates = [float(row['XMin']) * parent['width'], float(row['YMin']) * parent['height'],
                                   float(row['XMax']) * parent['width'], float(row['YMax']) * parent['height']]
                    boxes.append({'class_id': class_id, 'bbox_xyxy': coordinates,
                                  'source_annotation_id': str(row['source_csv_line']), 'source_category_id': mid})
                    lineage.append(row)
            if not coverage:
                continue
            if sha256(parent['resolved_image']) != parent['sha256']:
                raise ValueError('Cached original Open Images photograph changed')
            with Image.open(parent['resolved_image']) as image:
                if image.getexif().get(274, 1) != 1:
                    rejected['unsafe_exif_rotation'] += 1
                    continue
                rgb = np.array(image.convert('RGB'))
            if rgb.shape[:2] != (parent['height'], parent['width']):
                raise ValueError('Original Open Images dimensions disagree with cached source photograph')
            parent = {**parent, 'phash': str(imagehash.phash(Image.fromarray(rgb))),
                      'pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()}
            record = _row_base(parent, source='OpenImages_manual_xclick', image_id='OID_' + image_id,
                               split='train' if source_split == 'train' else 'val', image=parent['resolved_image'],
                               width=parent['width'], height=parent['height'], boxes=boxes, coverage=coverage,
                               source_annotations=lineage)
            record.update(source_image_id=image_id, source_annotation_csv_sha256=CSV_SOURCES[prefix + '_boxes'][2],
                          source_image_metadata_csv_sha256=CSV_SOURCES[prefix + '_metadata'][2],
                          official_image_url=official_url,
                          image_attribution=info, annotation_license='CC-BY-4.0',
                          previous_cache_labels_used=False, source_box_method='xclick')
            records.append(record)
        print('Verified original manual Open Images boxes: ' + source_split, flush=True)
    return records, {'cache_manifest_sha256': cache_hashes, 'rejected': dict(rejected)}


def isolate(records):
    parent_lvis = read_jsonl(ROOT / 'datasets/verified_lvis_trash_v1/manifest.jsonl')
    heldout_ids = {row['parent_id'] for row in read_jsonl(ROOT / 'datasets/verified_trash_train_v1/manifest.jsonl') if row['split'] == 'test'}
    protected = [{**row, 'id': 'protected:' + row['id'], 'split': 'protected_LVIS_test'} for row in parent_lvis if row['id'] in heldout_ids]
    ade = read_jsonl(ROOT / 'datasets/verified_ade150_v1/manifest.jsonl')
    protected += [{**row, 'id': 'protected:' + row['id'], 'split': 'protected_ADE_test'} for row in ade if row['split'] == 'test']
    accepted, quarantine = cross_split_quarantine(records + protected)
    active_ids = {record['id'] for record in records}
    accepted = [record for record in accepted if record['id'] in active_ids]
    quarantine = [item for item in quarantine if set(item['ids']) & active_ids]
    # Duplicate originals in one split do not become separate training samples.
    seen, unique, redundant = set(), [], []
    for record in sorted(accepted, key=lambda item: (item['split'], item['id'])):
        if record['pixel_sha256'] in seen:
            redundant.append(record['id'])
            continue
        seen.add(record['pixel_sha256'])
        unique.append(record)
    return unique, {'cross_split_quarantine': quarantine, 'same_split_redundant_images': redundant,
                    'protected_test_LVIS_images': len(heldout_ids), 'protected_test_ADE_images': 463,
                    'protected_test_image_pixels_opened': 0}


def collect_sources():
    policy_gate()
    csv_receipts = verify_csv_sources()
    a, lvis_provenance = lvis_rows()
    b, oid_provenance = openimages_rows()
    records, isolation = isolate(a + b)
    return records, {'csv_sources': csv_receipts, 'lvis_provenance': lvis_provenance,
                     'openimages_provenance': oid_provenance, 'isolation': isolation}


def label_text(record):
    labels = []
    for box in record['boxes']:
        x1, y1, x2, y2 = box['bbox_xyxy']
        if box['class_id'] not in record['exhaustive_classes'] or not valid_xyxy(box['bbox_xyxy'], record['width'], record['height']):
            raise ValueError('Invalid original box or undeclared class coverage')
        values = ((x1 + x2) / (2 * record['width']), (y1 + y2) / (2 * record['height']),
                  (x2 - x1) / record['width'], (y2 - y1) / record['height'])
        labels.append(str(box['class_id']) + ' ' + ' '.join(format(value, '.12g') for value in values))
    return ''.join(line + '\n' for line in labels)


def statistics(records):
    result = {}
    for split in ('train', 'val'):
        selected = [record for record in records if record['split'] == split]
        result[split] = {'images': len(selected), 'sources': dict(Counter(record['source'] for record in selected)),
                         'classes': {name: {'boxes': sum(box['class_id'] == class_id for record in selected for box in record['boxes']),
                                            'positive_images': sum(any(box['class_id'] == class_id for box in record['boxes']) for record in selected),
                                            'exhaustive_images': sum(class_id in record['exhaustive_classes'] for record in selected)}
                                     for class_id, name in enumerate(NAMES)}}
    if any(result['val']['classes'][name]['boxes'] == 0 for name in NAMES):
        raise ValueError('Each class needs original human validation support')
    return result


def prepare(output=DEFAULT_OUTPUT):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new immutable detection dataset version')
    records, lineage = collect_sources()
    remote_receipts = verify_csv_sources(remote=True)
    stats = statistics(records)
    output.mkdir(parents=True)
    manifest = []
    for source in records:
        record = dict(source)
        image = output / 'images' / record['split'] / (record['id'] + Path(record['image']).suffix)
        label = output / 'labels' / record['split'] / (record['id'] + '.txt')
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(record['image'], image)
        except OSError:
            shutil.copyfile(record['image'], image)
        label.write_text(label_text(record), encoding='utf-8')
        record.update(image=str(image), label=str(label), label_sha256=sha256(label))
        manifest.append(record)
    (output / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in manifest), encoding='utf-8')
    for split in ('train', 'val'):
        (output / (split + '.txt')).write_text(''.join(record['image'] + '\n' for record in manifest if record['split'] == split), encoding='utf-8')
    config = {'path': str(output), 'train': 'train.txt', 'val': 'val.txt', 'nc': 4, 'names': dict(enumerate(NAMES))}
    (output / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    save_json(output / 'source_identity_receipts.json', remote_receipts)
    save_json(output / 'isolation.json', lineage['isolation'])
    prep = {'schema_version': 1, 'task': 'four_class_original_human_detection_partial_coverage',
            'object_classes': NAMES, 'class_count': 4, 'images_by_split': dict(Counter(record['split'] for record in records)),
            'statistics': stats, 'source_lineage': lineage, 'manifest_sha256': sha256(output / 'manifest.jsonl'),
            'dataset_yaml_sha256': sha256(output / 'dataset.yaml'), 'policy': str(NEW_POLICY),
            'policy_sha256': sha256(NEW_POLICY), 'parent_policy_sha256': PARENT_SHA,
            'split_list_sha256': {split: sha256(output / (split + '.txt')) for split in ('train', 'val')},
            'source_identity_receipts_sha256': sha256(output / 'source_identity_receipts.json'),
            'isolation_sha256': sha256(output / 'isolation.json'),
            'automatic_targets_used': 0, 'assistant_labels_used': 0, 'campus_pending_labels_used': 0,
            'semantic_component_boxes_used': 0, 'test_images_used_for_training_or_selection': 0,
            'partial_class_coverage_loss_required': True, 'derived_crops_used': 0,
            'test_policy': 'LVIS281 and ADE463 remain protected; no test photos opened, linked or labelled by this preparation',
            'limitations': ['Open Images validation support is small for stairs/door.',
                           'Prior REAL22 pretraining may have seen cached public photographs; validation is not claimed independent of all pretraining.',
                           'Unknown classes must not contribute negative classification loss or validation false positives.']}
    save_json(output / 'preparation.json', prep)
    _verify_derived(output / 'dataset.yaml', (records, lineage))
    print(json.dumps({'data': str(output / 'dataset.yaml'), 'manifest_sha256': prep['manifest_sha256'], 'statistics': stats}, indent=2), flush=True)
    return prep


def _verify_derived(data, collected=None):
    policy_gate()
    data = Path(data).resolve(strict=True)
    root, prep = data.parent, read_json(data.parent / 'preparation.json')
    if (sha256(NEW_POLICY) != prep['policy_sha256'] or prep['parent_policy_sha256'] != PARENT_SHA
            or prep['object_classes'] != NAMES or prep['class_count'] != 4
            or any(prep[key] != 0 for key in ('automatic_targets_used', 'assistant_labels_used', 'campus_pending_labels_used', 'semantic_component_boxes_used'))):
        raise ValueError('Detection policy or four-class original-human contract changed')
    for path, checksum in ((data, prep['dataset_yaml_sha256']), (root / 'manifest.jsonl', prep['manifest_sha256']),
                           (root / 'source_identity_receipts.json', prep['source_identity_receipts_sha256']), (root / 'isolation.json', prep['isolation_sha256'])):
        if sha256(path) != checksum:
            raise ValueError('Immutable detection artifact changed: ' + str(path))
    if yaml.safe_load(data.read_text(encoding='utf-8')) != {'path': str(root), 'train': 'train.txt', 'val': 'val.txt', 'nc': 4, 'names': dict(enumerate(NAMES))}:
        raise ValueError('Detection YAML must declare exactly four original classes and train/val')
    sources, lineage = collected or collect_sources()
    if lineage != prep['source_lineage']:
        raise ValueError('Original source annotation eligibility or partitions changed')
    records = read_jsonl(root / 'manifest.jsonl')
    if len(records) != len(sources) or statistics(records) != prep['statistics']:
        raise ValueError('Detection source statistics changed')
    for record, source in zip(records, sources):
        expected = dict(source)
        image = root / 'images' / source['split'] / (source['id'] + Path(source['image']).suffix)
        label = root / 'labels' / source['split'] / (source['id'] + '.txt')
        expected.update(image=str(image), label=str(label), label_sha256=sha256(label))
        if (record != expected or sha256(image) != source['sha256']
                or label.read_text(encoding='utf-8') != label_text(source)):
            raise ValueError('Detection target differs from original human instance boxes: ' + record['id'])
    for split in ('train', 'val'):
        path = root / (split + '.txt')
        if sha256(path) != prep['split_list_sha256'][split] or path.read_text(encoding='utf-8').splitlines() != [record['image'] for record in records if record['split'] == split]:
            raise ValueError('Detection partition image list changed')
    return root, records, prep


def verify_dataset(data):
    """Re-read original LVIS JSON/OI CSVs, then verify every image, box and split."""
    return _verify_derived(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--data', type=Path, default=DEFAULT_OUTPUT / 'dataset.yaml')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output)
    else:
        root, records, prep = verify_dataset(args.data)
        print(json.dumps({'verified': str(root), 'images': len(records), 'statistics': prep['statistics']}, indent=2))

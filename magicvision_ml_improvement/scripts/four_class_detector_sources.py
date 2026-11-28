"""Read-only inventory of original detection sources; never imports proposals.

Source counts are not a training approval. Open Images cache manifests are used
only to locate/identify downloaded public photographs; their pending converted
labels are never read. Original CSV/JSON annotations remain the authority.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LVIS = ROOT / 'datasets/public_segmented_sources/lvis'
OID_CACHES = ('openimages', 'openimages_train', 'openimages_expansion_v3', 'campus_openimages_v4')
OID_NAMES = ('Person', 'Man', 'Woman', 'Boy', 'Girl', 'Waste container', 'Stairs', 'Door')


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def iter_archive_array(path, key):
    """Stream one top-level LVIS array without loading its gigabyte JSON."""
    pattern = re.compile(r'"' + re.escape(key) + r'"\s*:\s*\[')
    decoder = json.JSONDecoder()
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith('.json')]
        if len(members) != 1:
            raise ValueError('Expected one original LVIS JSON member')
        with io.TextIOWrapper(archive.open(members[0]), encoding='utf-8') as stream:
            buffer = ''
            while True:
                piece = stream.read(1024 * 1024)
                if not piece:
                    raise ValueError('Missing original JSON array: ' + key)
                buffer += piece
                match = pattern.search(buffer)
                if match:
                    buffer = buffer[match.end():]
                    break
                buffer = buffer[-128:]
            position = 0
            while True:
                while position < len(buffer) and buffer[position] in ' \t\r\n,':
                    position += 1
                if position < len(buffer) and buffer[position] == ']':
                    return
                try:
                    item, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    more = stream.read(1024 * 1024)
                    if not more:
                        raise ValueError('Truncated original JSON array: ' + key)
                    buffer = buffer[position:] + more
                    position = 0
                    continue
                yield item
                position = end
                if position > 1024 * 1024:
                    buffer, position = buffer[position:], 0


def lvis_inventory():
    partitions = read_jsonl(ROOT / 'datasets/verified_trash_train_v1/manifest.jsonl')
    originals = [row for row in partitions if row['crop_rectangle'] is None]
    allowed = {row['lvis_image_id']: row for row in originals if row['split'] in ('train', 'val')}
    selection = json.loads((LVIS / 'verified_original_selection.json').read_text(encoding='utf-8'))
    source_images = {image['id']: image for image in selection['images']}
    report = {'fixed_existing_original_images_by_split': dict(Counter(row['split'] for row in originals)),
              'test_image_pixels_opened': 0, 'categories': {}, 'source_splits': {}}
    categories = list(iter_archive_array(LVIS / 'archives/val.json.zip', 'categories'))
    for name in ('person', 'trash_can', 'stairs', 'door'):
        report['categories'][name] = [category for category in categories if category['name'] == name]
    by_image = defaultdict(list)
    for split in ('train', 'val'):
        instances, photos = Counter(), defaultdict(set)
        for annotation in iter_archive_array(LVIS / 'archives' / (split + '.json.zip'), 'annotations'):
            category = annotation['category_id']
            if category not in (23, 793):
                continue
            instances[category] += 1
            photos[category].add(annotation['image_id'])
            if annotation['image_id'] in allowed:
                by_image[annotation['image_id']].append(annotation)
        report['source_splits'][split] = {str(category): {'images': len(photos[category]), 'instances': instances[category]}
                                          for category in (23, 793)}
        print('Read original LVIS annotations: ' + split, flush=True)
    eligible = {split: {'images': 0, 'positive_images': Counter(), 'boxes': Counter(), 'exhaustive_class_images': Counter()}
                for split in ('train', 'val')}
    for image_id, row in allowed.items():
        original = source_images[image_id]
        result = eligible[row['split']]
        result['images'] += 1
        for category, name in ((793, 'person'), (23, 'trash_can')):
            annotations = [item for item in by_image[image_id] if item['category_id'] == category]
            if category in original['not_exhaustive_category_ids']:
                continue
            if not annotations and category not in original['neg_category_ids']:
                continue
            result['exhaustive_class_images'][name] += 1
            result['positive_images'][name] += bool(annotations)
            result['boxes'][name] += len(annotations)
    report['eligible_existing_train_val_only'] = eligible
    return report


def openimages_inventory():
    photographs = {}
    rows_by_cache = {}
    for cache in OID_CACHES:
        manifest = ROOT / 'datasets' / cache / 'manifest.jsonl'
        rows = read_jsonl(manifest)
        rows_by_cache[cache] = len(rows)
        for row in rows:
            image_id = row['source_image_id']
            path = manifest.parent / 'images' / (image_id + '.jpg')
            if not path.is_file():
                continue
            if image_id in photographs and photographs[image_id]['sha256'] != row['sha256']:
                raise ValueError('Conflicting cached public photograph identity: ' + image_id)
            photographs[image_id] = {**row, 'resolved_image': str(path)}
    with (ROOT / 'datasets/openimages/metadata/classes.csv').open(encoding='utf-8', newline='') as stream:
        classes = dict(csv.reader(stream))
    mids = {mid: name for mid, name in classes.items() if name in OID_NAMES}
    report = {'class_mids': {name: mid for mid, name in mids.items()}, 'cache_manifest_rows': rows_by_cache,
              'unique_cached_public_photographs': len(photographs), 'source_splits': {},
              'converted_pending_labels_read': 0,
              'warning': 'Waste container is broader than LVIS trash_can; Person hierarchy needs explicit union/coverage handling. Do not silently use either mapping.'}
    for split, cache in (('validation', 'openimages'), ('train', 'openimages_train')):
        counts = defaultdict(Counter)
        all_images, cached_images, cached_annotations = defaultdict(set), defaultdict(set), defaultdict(list)
        source_path = ROOT / 'datasets' / cache / 'metadata/boxes.csv'
        with source_path.open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            columns = {name: header.index(name) for name in ('ImageID', 'Source', 'LabelName', 'IsGroupOf', 'IsDepiction')}
            for values in reader:
                name = mids.get(values[columns['LabelName']])
                if name is None:
                    continue
                image_id, method = values[columns['ImageID']], values[columns['Source']]
                counts[name]['all_boxes'] += 1
                counts[name]['source_' + method] += 1
                all_images[name].add(image_id)
                valid = method == 'xclick' and values[columns['IsGroupOf']] == '0' and values[columns['IsDepiction']] == '0'
                if valid:
                    counts[name]['manual_real_instance_boxes'] += 1
                if image_id in photographs and photographs[image_id]['source_split'] == split:
                    cached_annotations[(image_id, name)].append(valid)
                    if valid:
                        cached_images[name].add(image_id)
                        counts[name]['cached_manual_real_instance_boxes'] += 1
        for name in OID_NAMES:
            counts[name]['source_positive_images'] = len(all_images[name])
            counts[name]['cached_manual_positive_images'] = len(cached_images[name])
            counts[name]['cached_images_with_all_class_boxes_manual_real'] = sum(
                bool(flags) and all(flags) for (image_id, class_name), flags in cached_annotations.items() if class_name == name)
        report['source_splits'][split] = counts
        print('Read original Open Images boxes: ' + split, flush=True)
    return report


if __name__ == '__main__':
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New inventory JSON, not training data')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve previous inventory')
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(lvis_inventory), pool.submit(openimages_inventory)
        report = {'LVIS': a.result(), 'OpenImages': b.result(), 'training_dataset_prepared': False,
                  'automatic_targets_used': 0, 'campus_pending_labels_used': 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

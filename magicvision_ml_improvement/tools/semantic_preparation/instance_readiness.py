"""Load canonical lossless COCO RLE targets through a real Torch DataLoader.

This checks image/target IO only. It does not train, approve proposals, or test
the Ultralytics YOLO segment loader (which consumes polygon TXT annotations).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.metadata
import inspect
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from .common import ROOT, load_rgb, now, read_json, sha, write_json
from .full_dataset import FullContext
from .import_instance_corrections import decode_segmentation


def names_for(ctx):
    raw = yaml.safe_load((ctx.source/'data.yaml').read_text(encoding='utf-8'))['names']
    return {int(cid): name for cid, name in (raw.items() if isinstance(raw, dict) else enumerate(raw))}


def read_package(path):
    with zipfile.ZipFile(path) as archive:
        coco = json.loads(archive.read('annotations/instances_default.json'))
        provenance = json.loads(archive.read('proposal_metadata.json'))
    return coco, provenance


def topology(mask):
    binary = np.asarray(mask, dtype=bool)
    components = label(binary, structure=np.ones((3, 3), dtype=np.uint8))[1]
    holes = binary_fill_holes(binary) & ~binary
    return {'foreground_components_8_connected': int(components),
            'hole_components_4_connected': int(label(holes)[1]), 'hole_pixels': int(holes.sum())}


def decode_canonical(annotation, height, width):
    if not isinstance(annotation.get('segmentation'), dict):
        raise ValueError('Canonical instance readiness requires lossless RLE, not polygons')
    return decode_segmentation(annotation['segmentation'], height, width)


def inventory_packages(ctx, rows):
    """Inspect every package's identity/schema without decoding every instance."""
    by_id = {row['id']: row for row in rows}
    names = names_for(ctx)
    batches = read_json(ctx.dataset/'manifests/batches.json')
    records = []
    for batch in batches:
        path = ctx.dataset/'cvat'/(batch['name']+'_instances_coco.zip')
        item = {'batch': batch['name'], 'path': str(path.resolve()), 'errors': []}
        try:
            coco, provenance = read_package(path)
            images = {image['id']: image for image in coco['images']}
            expected = [by_id[rid] for rid in batch['ids']]
            if len(images) != len(coco['images']) or [Path(image['file_name']).stem for image in coco['images']] != [r['sha256'] for r in expected]:
                raise ValueError('Package image order or identity differs from batch manifest')
            if provenance['images'] != [r['sha256'] for r in expected] or provenance['taxonomy_sha256'] != ctx.taxhash:
                raise ValueError('Package provenance differs from current manifest')
            if {c['id']: c['name'] for c in coco['categories']} != {cid+1: name for cid, name in names.items()}:
                raise ValueError('Canonical category IDs must be source class + 1')
            row_for_image = dict(zip(images, expected))
            ids = set()
            count_by_image = defaultdict(int)
            for annotation in coco['annotations']:
                image = images[annotation['image_id']]
                if annotation['id'] in ids or annotation['category_id'] not in {cid+1 for cid in names}:
                    raise ValueError('Duplicate annotation or invalid category ID')
                ids.add(annotation['id'])
                count_by_image[annotation['image_id']] += 1
                segmentation = annotation['segmentation']
                if not isinstance(segmentation, dict) or segmentation.get('size') != [image['height'], image['width']] or not isinstance(segmentation.get('counts'), str):
                    raise ValueError('Expected canonical compressed COCO RLE')
            for image_id, row in row_for_image.items():
                image = images[image_id]
                if (image['width'], image['height']) != (row['width'], row['height']) or count_by_image[image_id] != row['objects']:
                    raise ValueError('Image dimensions or source instance count differs')
            item.update(images=len(images), instances=len(coco['annotations']), sha256=sha(path),
                        canonical_rle=True, pixel_masks_decoded=False)
        except Exception as exc:
            item['errors'].append(str(exc))
        records.append(item)
    return records


class CocoRLEMaskDataset(Dataset):
    """Unresized RGB images and exact masks, preserving original per-image order."""
    def __init__(self, ctx, rows, archive, stems=None):
        self.ctx = ctx
        self.names = names_for(ctx)
        self.archive = Path(archive)
        coco, provenance = read_package(self.archive)
        expected_categories = {cid+1: name for cid, name in self.names.items()}
        if {c['id']: c['name'] for c in coco['categories']} != expected_categories:
            raise ValueError('Category ID mapping differs from source class + 1')
        by_sha = {r['sha256']: r for r in rows}
        self.annotations = defaultdict(list)
        for annotation in coco['annotations']:
            self.annotations[annotation['image_id']].append(annotation)
        self.items = []
        for image in coco['images']:
            stem = Path(image['file_name']).stem
            if stems is not None and stem not in stems:
                continue
            row = by_sha[stem]
            if image['width'] != row['width'] or image['height'] != row['height']:
                raise ValueError('COCO image dimensions differ from source')
            self.items.append((row, image))
        if provenance['taxonomy_sha256'] != ctx.taxhash:
            raise ValueError('Canonical package taxonomy differs')
        self.last_evidence = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row, image_record = self.items[index]
        if sha(row['image']) != row['sha256']:
            raise ValueError('Original image changed')
        rgb = np.array(load_rgb(row['image']), dtype=np.uint8)
        if rgb.shape != (row['height'], row['width'], 3):
            raise ValueError('Decoded RGB dimensions differ')
        image = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(torch.float32).div(255)
        metadata = read_json(self.ctx.annotation_dir('sam')/(row['sha256']+'.json'))
        if metadata.get('image_sha256') != row['sha256'] or metadata.get('taxonomy_sha256') != self.ctx.taxhash:
            raise ValueError('SAM metadata input identity differs')
        annotations = self.annotations[image_record['id']]
        instances = metadata['instances']
        if len(annotations) != len(instances):
            raise ValueError('COCO instances no longer match SAM source indices')
        if [instance['source_box_index'] for instance in instances] != list(range(row['objects'])):
            raise ValueError('SAM source box order or coverage differs')
        masks, boxes, classes, indices, evidence = [], [], [], [], []
        for annotation, instance in zip(annotations, instances):
            mask = decode_canonical(annotation, row['height'], row['width'])
            if self.names.get(instance['detection_class_id']) != instance['detection_class']:
                raise ValueError('SAM instance class name differs from source taxonomy')
            if annotation['category_id'] != instance['detection_class_id'] + 1:
                raise ValueError('COCO class does not match corresponding SAM source index')
            if sha(instance['mask']) != instance['mask_sha256']:
                raise ValueError('SAM source mask changed')
            with Image.open(instance['mask']) as stored:
                source = np.array(stored)
            if not np.array_equal(mask, source):
                raise ValueError('Canonical RLE differs pixel-for-pixel from SAM PNG')
            yy, xx = np.nonzero(mask)
            if not len(xx):
                raise ValueError('Empty canonical instance')
            box = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
            expected_bbox = [box[0], box[1], box[2]-box[0], box[3]-box[1]]
            if int(mask.sum()) != annotation['area'] or expected_bbox != annotation['bbox']:
                raise ValueError('COCO area or bbox differs from decoded mask')
            masks.append(mask)
            boxes.append(box)
            classes.append(annotation['category_id'])
            indices.append(instance['source_box_index'])
            evidence.append({'annotation_id': annotation['id'], 'source_box_index': instance['source_box_index'],
                             'class_id_zero_based': instance['detection_class_id'], 'target_label': annotation['category_id'],
                             'source_mask_sha256': instance['mask_sha256'], 'exact_pixels_equal': True, **topology(mask)})
        height, width = row['height'], row['width']
        mask_array = np.stack(masks) if masks else np.zeros((0, height, width), dtype=np.uint8)
        targets = {'boxes': torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                   'labels': torch.tensor(classes, dtype=torch.int64),
                   'masks': torch.from_numpy(mask_array).to(torch.uint8),
                   'area': torch.tensor([int(mask.sum()) for mask in masks], dtype=torch.float32),
                   'iscrowd': torch.zeros(len(masks), dtype=torch.int64),
                   'image_id': torch.tensor(image_record['id'], dtype=torch.int64),
                   'source_box_index': torch.tensor(indices, dtype=torch.int64)}
        self.last_evidence[row['sha256']] = {'id': row['id'], 'sha256': row['sha256'],
                                            'width': width, 'height': height, 'instances': evidence}
        return image, targets


def collate_instances(batch):
    return tuple(zip(*batch))


def find_topology_example(ctx, rows, archive):
    """Scan at most the first package; stop once a hole and split components coexist."""
    coco, _ = read_package(archive)
    images = {image['id']: image for image in coco['images']}
    by_sha = {row['sha256']: row for row in rows}
    by_image_order = defaultdict(int)
    sam_cache = {}
    first_hole = first_components = both = None
    decoded = 0
    for annotation in coco['annotations']:
        image = images[annotation['image_id']]
        order = by_image_order[image['id']]
        by_image_order[image['id']] += 1
        mask = decode_canonical(annotation, image['height'], image['width'])
        decoded += 1
        stats = topology(mask)
        if not stats['hole_pixels'] and stats['foreground_components_8_connected'] < 2:
            continue
        stem = Path(image['file_name']).stem
        row = by_sha[stem]
        if stem not in sam_cache:
            sam_cache[stem] = read_json(ctx.annotation_dir('sam')/(stem+'.json'))
        instance = sam_cache[stem]['instances'][order]
        with Image.open(instance['mask']) as stored:
            source = np.array(stored)
        if annotation['category_id'] != instance['detection_class_id']+1 or sha(instance['mask']) != instance['mask_sha256'] or not np.array_equal(mask, source):
            raise ValueError('Topology example differs from canonical SAM source index')
        evidence = {'image_id': row['id'], 'image_sha256': stem, 'annotation_id': annotation['id'],
                    'source_box_index': instance['source_box_index'], 'source_mask': instance['mask'],
                    'source_mask_sha256': instance['mask_sha256'], 'pixel_equal': True, **stats}
        if stats['hole_pixels'] and first_hole is None:
            first_hole = evidence
        if stats['foreground_components_8_connected'] >= 2 and first_components is None:
            first_components = evidence
        if stats['hole_pixels'] and stats['foreground_components_8_connected'] >= 2:
            both = evidence
            break
    return {'decoded_instances': decoded, 'maximum_instances_in_search': len(coco['annotations']),
            'first_hole': first_hole, 'first_disconnected_components': first_components,
            'hole_and_multiple_components_in_same_instance': both,
            'holes_found_and_preserved': first_hole is not None,
            'disconnected_components_found_and_preserved': first_components is not None}


def yolo_loader_contract():
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import verify_image_label
    source = inspect.getsource(verify_image_label)
    verified = all(fragment in source for fragment in ('len(x) > 6', 'reshape(-1, 2)', 'segments2boxes'))
    return {'installed_ultralytics_version': importlib.metadata.version('ultralytics'),
            'yolo_segment_loader_source': inspect.getsourcefile(YOLODataset),
            'label_parser_source': inspect.getsourcefile(verify_image_label),
            'label_parser_sha256': sha(inspect.getsourcefile(verify_image_label)),
            'polygon_txt_contract_verified_in_installed_code': verified,
            'yolo_segment_loader_tested': False,
            'canonical_coco_rle_directly_compatible_with_yolo_segment': False,
            'note': 'Este smoke carga COCO RLE con Torch. El loader YOLO segment instalado lee TXT de polígonos; no se afirma compatibilidad directa ni se convierten máscaras a polígonos.'}


def instance_readiness(ctx, samples=3):
    rows = ctx.pilot()
    packages = inventory_packages(ctx, rows)
    failures = [record for record in packages if record['errors']]
    if failures:
        raise ValueError('Canonical package integrity errors: '+json.dumps(failures))
    first_train = next(record for record in packages if record['batch'].startswith('train_'))
    archive = Path(first_train['path'])
    coco, _ = read_package(archive)
    by_sha = {row['sha256']: row for row in rows}
    candidate_stems = [Path(image['file_name']).stem for image in coco['images']
                       if by_sha[Path(image['file_name']).stem]['split'] == 'train'
                       and image['width']*image['height'] <= 1_000_000]
    selected = candidate_stems[:max(2, min(samples, 3))]
    if len(selected) < 2:
        raise ValueError('At least two manageable training images are needed for the IO check')
    dataset = CocoRLEMaskDataset(ctx, rows, archive, set(selected))
    loader = DataLoader(dataset, batch_size=len(selected), shuffle=False, num_workers=0,
                        collate_fn=collate_instances)
    images, targets = next(iter(loader))
    batch = []
    for image, target in zip(images, targets):
        if image.dtype != torch.float32 or image.ndim != 3 or image.shape[0] != 3 or image.min() < 0 or image.max() > 1:
            raise ValueError('Unexpected real image tensor contract')
        if target['labels'].dtype != torch.int64 or target['masks'].dtype != torch.uint8 or target['boxes'].dtype != torch.float32:
            raise ValueError('Unexpected target tensor dtypes')
        if len(target['labels']) and (target['labels'].min() < 1 or target['labels'].max() > len(dataset.names)):
            raise ValueError('Target labels are outside contiguous object IDs plus background')
        batch.append({'image': {'shape': list(image.shape), 'dtype': str(image.dtype), 'minimum': float(image.min()), 'maximum': float(image.max())},
                      'targets': {key: {'shape': list(value.shape), 'dtype': str(value.dtype)} for key,value in target.items()}})
    topology_report = find_topology_example(ctx, rows, archive)
    report = {'created_at': now(), 'framework_batch_loaded': True, 'framework': 'torch.utils.data.DataLoader',
              'task': 'instance_masks', 'samples': len(images), 'trained_steps': 0, 'training_started': False,
              'proposal_smoke_only': True, 'ready_for_training': False, 'human_approved_by_smoke': 0,
              'lossless_format': 'COCO compressed RLE', 'polygon_conversion_performed': False,
              'label_mapping': {'background_reserved_id': 0, 'object_labels': 'source_class_id + 1',
                                'object_classes': len(dataset.names), 'names': dataset.names},
              'source_index_mapping': 'COCO per-image annotation order compared with SAM metadata order; original source_box_index retained in each target.',
              'sample_evidence': list(dataset.last_evidence.values()), 'batch': batch,
              'all_sampled_instance_pixels_equal_source_png': True,
              'canonical_packages_checked': len(packages), 'canonical_images_checked': sum(p['images'] for p in packages),
              'canonical_instance_records_checked': sum(p['instances'] for p in packages),
              'canonical_packages': packages, 'topology': topology_report, 'yolo_segment_contract': yolo_loader_contract(),
              'limitations': ['El minibatch comprueba IO y tensores; no mide calidad semántica ni mAP de máscaras.',
                              'Solo se decodifican las muestras y la búsqueda acotada de topología; el inventario de los otros paquetes comprueba metadatos.',
                              'No se entrenó ningún modelo ni se aprobó ninguna etiqueta.']}
    write_json(ctx.reports/'instance_readiness.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/segmentation_full.yaml')
    parser.add_argument('--samples', type=int, default=3)
    args = parser.parse_args()
    report = instance_readiness(FullContext(args.config), args.samples)
    print(json.dumps({key: report[key] for key in ('framework_batch_loaded','samples','trained_steps','canonical_packages_checked','canonical_images_checked','canonical_instance_records_checked','topology')}, indent=2))


if __name__ == '__main__':
    main()

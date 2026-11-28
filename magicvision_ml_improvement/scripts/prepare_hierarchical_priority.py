"""Keep ADE stair and stairway labels separate while preserving frozen splits."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'training'))
from priority_inference import HIERARCHICAL_NAMES
from public_priority_segmentation import sha, save_json


def remap(mask, source):
    result = np.full(mask.shape[:2], 255, dtype=np.uint8)
    if source == 'ADE20K':
        result[mask != 0] = 0
        for original, target in {13: 1, 139: 2, 54: 3, 60: 4, 15: 5, 59: 5}.items():
            result[mask == original] = target
    else:
        result[np.all(mask[:, :, :3] == [120, 120, 120], axis=-1)] = 5
    return result


def prepare():
    original = ROOT / 'datasets/priority4_public_v2'
    out = ROOT / 'datasets/priority4_public_hierarchical_v3'
    if out.exists():
        raise ValueError('Use a fresh dataset version')
    report = json.loads((original / 'preparation.json').read_text())
    manifest = original / 'manifest.jsonl'
    if sha(manifest) != report['manifest_sha256']:
        raise ValueError('Source partition manifest changed')
    names = HIERARCHICAL_NAMES
    rows = []
    counts = {s: Counter() for s in ('train', 'val', 'test')}
    pixels = {s: Counter() for s in counts}
    for index, line in enumerate(manifest.read_text().splitlines()):
        row = json.loads(line)
        source_mask = Path(row['source_mask'])
        if sha(source_mask) != row['source_mask_sha256']:
            raise ValueError('Original annotation changed')
        with Image.open(source_mask) as image:
            mask = remap(np.array(image), row['source'])
        image_path = out / 'images' / row['split'] / Path(row['image']).name
        mask_path = out / 'masks' / row['split'] / (row['id'] + '.png')
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        os.link(row['image'], image_path)
        Image.fromarray(mask).save(mask_path)
        labels, amounts = np.unique(mask, return_counts=True)
        classes = [int(c) for c in labels if c not in (0, 255)]
        counts[row['split']].update(names[c] for c in classes)
        pixels[row['split']].update({names[int(c)]: int(n) for c, n in zip(labels, amounts) if c != 255})
        rows.append({**row, 'image': str(image_path), 'mask': str(mask_path), 'classes': classes,
                     'mask_sha256': sha(mask_path), 'mapping': 'ADE stairs/stairway separate; merged only for evaluation'})
        if index % 1000 == 0:
            print(f'Jerarquia de escaleras: {index + 1}/11581', flush=True)
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    config = {'path': str(out), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
              'masks_dir': 'masks', 'names': dict(enumerate(names))}
    (out / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    save_json(out / 'preparation.json', {**report, 'priority_classes': names[1:],
              'images_per_class': {s: dict(c) for s, c in counts.items()},
              'pixels_per_class': {s: dict(c) for s, c in pixels.items()},
              'manifest_sha256': sha(out / 'manifest.jsonl'), 'dataset_yaml_sha256': sha(out / 'dataset.yaml'),
              'derived_from_manifest_sha256': sha(manifest), 'splits_changed': False})


if __name__ == '__main__':
    prepare()

"""Assemble an independently generated shard after stopping the main writer.

Only automatic proposal directories are touched. Source images, source masks
and manual annotations are never changed. Resume the original generator after
assembly to rebuild the full manifest and gallery from verified cached masks.
"""
from pathlib import Path
import json
import os
import shutil

from public_priority_segmentation import ROOT, sha, save_json


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def copy_verified(source, target, digest, destination_root):
    source, target = Path(source), Path(target)
    if not target.resolve().is_relative_to(destination_root.resolve()):
        raise ValueError('Target escapes the automatic proposal directory')
    if sha(source) != digest:
        raise ValueError('Completed shard mask changed')
    if target.exists() and sha(target) == digest:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.assembled')
    if temporary.exists():
        raise ValueError('Unfinished previous assembly; inspect it first')
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copy2(source, temporary)
    if sha(temporary) != digest:
        raise ValueError('Assembly copy verification failed')
    os.replace(temporary, target)


def merge():
    main = ROOT / 'datasets/magicvision_priority4_auto_v2'
    shard = ROOT / 'datasets/priority4_auto_tail_part'
    a, b = read(main / 'signature.json'), read(shard / 'signature.json')
    if read(main / 'progress.json')['status'] != 'interrupted_for_assembly':
        raise ValueError('Stop the main writer and explicitly mark it interrupted_for_assembly first')
    if read(shard / 'progress.json')['status'] != 'completed':
        raise ValueError('Wait for the independent shard to finish')
    for key in ('checkpoint_sha256', 'policy_sha256', 'classes', 'implementation_sha256',
                'inference_implementation_sha256', 'batch'):
        if a[key] != b[key]:
            raise ValueError('The shard has a different inference contract: ' + key)
    original_manifest = ROOT / 'datasets/campus22_full_existing_v1/manifest.jsonl'
    if sha(original_manifest) != a['source_manifest_sha256']:
        raise ValueError('Full source manifest changed')
    original = {r['sha256']: r for r in (json.loads(line) for line in original_manifest.read_text(encoding='utf-8').splitlines())}
    rows = [json.loads(line) for line in (shard / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    added = reused = 0
    for row in rows:
        digest = row['sha256']
        source = original.get(digest)
        if (not source or source['id'] != row['id'] or source['split'] != row['split']
                or row['human_approved'] or row['annotation_origin'] != 'trained_model_proposal'
                or row['checkpoint_sha256'] != a['checkpoint_sha256'] or row['policy_sha256'] != a['policy_sha256']):
            raise ValueError('Shard row does not match the original image/split contract')
        metadata = main / 'metadata' / (digest + '.json')
        if metadata.exists():
            existing = read(metadata)
            if existing['human_approved']:
                raise ValueError('Refusing to alter a human-approved annotation')
            if (Path(existing['mask']).is_file() and sha(existing['mask']) == existing['mask_sha256']
                    and Path(existing['raw_mask']).is_file() and sha(existing['raw_mask']) == existing['raw_mask_sha256']):
                reused += 1
                continue
        mask = main / 'masks' / row['split'] / (digest + '.png')
        raw = main / 'masks_raw' / row['split'] / (digest + '.png')
        copy_verified(row['mask'], mask, row['mask_sha256'], main)
        copy_verified(row['raw_mask'], raw, row['raw_mask_sha256'], main)
        record = {**row, 'mask': str(mask), 'raw_mask': str(raw),
                  'assembled_from': {'shard': str(shard), 'signature_sha256': sha(shard / 'signature.json')}}
        save_json(metadata, record)
        preview = shard / 'previews' / (digest + '.jpg')
        if preview.exists():
            copy_verified(preview, main / 'previews' / preview.name, sha(preview), main)
        added += 1
    result = {'status': 'assembled_waiting_for_full_manifest', 'shard_images': len(rows),
              'copied_or_linked': added, 'already_present': reused,
              'original_full_manifest_sha256': a['source_manifest_sha256'],
              'shard_source_manifest_sha256': b['source_manifest_sha256'],
              'shard_signature_sha256': sha(shard / 'signature.json'), 'same_inference_contract': True,
              'original_splits_preserved': True, 'human_annotations_changed': False,
              'next_step': 'Resume the original full generator to verify caches and finish its manifest and gallery'}
    save_json(main / 'assembly.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    merge()

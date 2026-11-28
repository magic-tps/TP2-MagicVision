"""Lossless instance IO with real torch tensors; never constructs a trainer."""
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from test_full_segmentation import full
from test_semantic_preparation import project
from tools.semantic_preparation.common import read_json, save_mask, sha, write_json
from tools.semantic_preparation.full_dataset import coco_rle
from tools.semantic_preparation.instance_readiness import (
    CocoRLEMaskDataset, collate_instances, decode_canonical, find_topology_example,
    instance_readiness, inventory_packages, topology)


@pytest.fixture
def packages(full):
    rows = full.pilot()
    by_id = {row['id']:row for row in rows}
    binary = np.zeros((32,48),dtype=np.uint8)
    binary[3:20,4:25] = 1
    binary[7:12,9:14] = 0
    binary[25:30,40:45] = 1
    for row in rows:
        path = full.annotation_dir('sam')/row['sha256']/'0000.png'
        save_mask(path,binary)
        write_json(full.annotation_dir('sam')/(row['sha256']+'.json'), {
            'image_sha256':row['sha256'],'taxonomy_sha256':full.taxhash,'signature':row['sha256'],
            'instances':[{'source_box_index':0,'detection_class_id':0,'detection_class':'person',
                          'mask':str(path),'mask_sha256':sha(path)}]})
    for batch in read_json(full.dataset/'manifests/batches.json'):
        selected = [by_id[rid] for rid in batch['ids']]
        coco = {'images':[],'annotations':[],'categories':[{'id':1,'name':'person'}]}
        yy,xx = np.nonzero(binary)
        for image_id,row in enumerate(selected,1):
            coco['images'].append({'id':image_id,'file_name':row['sha256']+'.png','width':48,'height':32})
            coco['annotations'].append({'id':image_id,'image_id':image_id,'category_id':1,
                'segmentation':coco_rle(binary),'area':int(binary.sum()),
                'bbox':[int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)]})
        archive = full.dataset/'cvat'/(batch['name']+'_instances_coco.zip')
        archive.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive,'w') as zipped:
            zipped.writestr('annotations/instances_default.json',json.dumps(coco))
            zipped.writestr('proposal_metadata.json',json.dumps({'taxonomy_sha256':full.taxhash,
                'images':[row['sha256'] for row in selected], 'input_signatures':[row['sha256'] for row in selected]}))
    return full,binary,full.dataset/'cvat/train_0001_instances_coco.zip'


def test_real_dataloader_keeps_holes_components_dtype_and_source_index(packages):
    ctx,binary,archive = packages
    dataset = CocoRLEMaskDataset(ctx,ctx.pilot(),archive)
    images,targets = next(iter(DataLoader(dataset,batch_size=2,num_workers=0,collate_fn=collate_instances)))
    assert len(images) == 2
    assert images[0].dtype == torch.float32 and images[0].shape == (3,32,48)
    assert targets[0]['labels'].dtype == torch.int64 and targets[0]['labels'].tolist() == [1]
    assert targets[0]['masks'].dtype == torch.uint8 and targets[0]['masks'].shape == (1,32,48)
    assert targets[0]['boxes'].dtype == torch.float32
    assert targets[0]['boxes'].tolist() == [[4,3,45,30]]
    assert targets[0]['source_box_index'].tolist() == [0]
    np.testing.assert_array_equal(targets[0]['masks'][0].numpy(),binary)
    stats = topology(targets[0]['masks'][0].numpy())
    assert stats['hole_pixels'] == 25 and stats['foreground_components_8_connected'] == 2


def test_instance_smoke_checks_every_package_without_training_or_source_mutation(packages):
    ctx,binary,archive = packages
    before = {r['image']:sha(r['image']) for r in ctx.pilot()}
    report = instance_readiness(ctx,samples=3)
    assert report['framework_batch_loaded'] and report['samples'] == 2
    assert report['canonical_packages_checked'] == 3 and report['canonical_images_checked'] == 4
    assert report['canonical_instance_records_checked'] == 4
    assert not report['training_started'] and report['trained_steps'] == 0
    assert not report['ready_for_training'] and report['human_approved_by_smoke'] == 0
    assert not report['polygon_conversion_performed']
    assert not report['yolo_segment_contract']['yolo_segment_loader_tested']
    assert report['topology']['hole_and_multiple_components_in_same_instance']['pixel_equal']
    assert report['topology']['decoded_instances'] == 1
    assert before == {r['image']:sha(r['image']) for r in ctx.pilot()}


def test_rle_readiness_rejects_polygon_conversion():
    with pytest.raises(ValueError,match='not polygons'):
        decode_canonical({'segmentation':[[1,1,5,1,5,5,1,5]]},32,48)


def test_instance_pixel_mismatch_is_rejected(packages):
    ctx,binary,archive = packages
    first = ctx.pilot()[0]
    path = ctx.annotation_dir('sam')/(first['sha256']+'.json')
    meta = read_json(path)
    altered = binary.copy()
    altered[0,0] = 1
    save_mask(meta['instances'][0]['mask'],altered)
    meta['instances'][0]['mask_sha256'] = sha(meta['instances'][0]['mask'])
    write_json(path,meta)
    with pytest.raises(ValueError,match='pixel-for-pixel'):
        CocoRLEMaskDataset(ctx,ctx.pilot(),archive)[0]


def test_package_schema_reports_missing_archive_without_claiming_full_coverage(packages):
    ctx,binary,archive = packages
    archive.unlink()
    records = inventory_packages(ctx,ctx.pilot())
    assert len(records) == 3 and len([r for r in records if r['errors']]) == 1

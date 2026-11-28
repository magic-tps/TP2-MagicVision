"""Full-dataset masks and current editor receipts reach the release path."""
from types import SimpleNamespace

import numpy as np
import pytest

from test_full_segmentation import full
from test_semantic_preparation import project,add_proposals
from test_editor_review_receipts import save,native
from tools.semantic_preparation.common import save_mask,sha,write_json,read_json
from tools.semantic_preparation.import_cvat_annotations import preferred
from tools.semantic_preparation.export_dataset import build_manifest
from tools.semantic_preparation.validate_masks import validate
from tools.cvat_review.review_receipts import metadata_path
from tools.cvat_review.release_checks import verify_native_approvals


def test_full_manifest_and_validation_use_full_source_groups(full):
    add_proposals(full)
    assert all('pilot_group' not in row for row in full.pilot())
    assert build_manifest(full)['records']==4
    result=validate(full,allow_missing=False)
    assert result['processed_images']==4 and not result['errors']


def test_latest_automatic_revision_reaches_export_manifest_without_approval(full):
    add_proposals(full)
    row=full.pilot()[0]
    mask=full.dataset/'annotations/auto_corrected'/(row['sha256']+'.png')
    save_mask(mask,np.zeros((32,48),dtype=np.uint8))
    write_json(mask.with_suffix('.json'),{'id':row['id'],'image_sha256':row['sha256'],
        'taxonomy_sha256':full.taxhash,'kind':'automatic_fusion_revision','state':'pending_review',
        'human_approved':False,'mask':str(mask),'mask_sha256':sha(mask)})
    meta,_=preferred(full,row)
    assert meta['mask']==str(mask) and meta['state']=='pending_review'
    build_manifest(full)
    from tools.semantic_preparation.common import read_rows
    records=read_rows(full.dataset/'manifests/annotation_manifest.jsonl')
    assert records[0]['mask']==str(mask)
    source,_=preferred(full,row,automatic_revisions=False)
    assert source['kind']=='semantic'
    save_mask(mask,np.ones((32,48),dtype=np.uint8))
    with pytest.raises(ValueError,match='hash mismatch'):preferred(full,row)


def test_live_geometry_is_rechecked_before_release_and_changed_approval_is_revoked(project):
    row=project.pilot()[0]
    meta=save(project,row,decision='approved',confirmed=True,reviewer='Fixture reviewer',approve_for_training=True)
    shapes,labels,location,region=native(row)
    client=SimpleNamespace(tasks=SimpleNamespace(retrieve=lambda tid:SimpleNamespace(get_annotations=lambda:SimpleNamespace(shapes=shapes))))
    assert verify_native_approvals(project,[(row,meta,'semantic')],client)['current']
    shapes[0].z_order=1
    with pytest.raises(ValueError,match='changed after their review'):
        verify_native_approvals(project,[(row,meta,'semantic')],client)
    pointer=read_json(metadata_path(project,row,'semantic'))
    assert pointer['state']=='needs_correction' and not pointer['human_approved']


def test_native_review_artifact_corruption_cannot_be_released(project):
    row=project.pilot()[0]
    meta=save(project,row,decision='approved',confirmed=True,reviewer='Fixture reviewer',approve_for_training=True)
    from pathlib import Path
    Path(meta['native_annotations']).write_text('[]',encoding='utf-8')
    client=SimpleNamespace(tasks=None)
    with pytest.raises(ValueError,match='artifact changed'):
        verify_native_approvals(project,[(row,meta,'semantic')],client)


def test_native_track_cannot_be_silently_ignored_during_release(project):
    row=project.pilot()[0]
    meta=save(project,row,decision='approved',confirmed=True,reviewer='Fixture reviewer',approve_for_training=True)
    shapes,labels,location,region=native(row)
    annotations=SimpleNamespace(shapes=shapes,tracks=[SimpleNamespace()])
    client=SimpleNamespace(tasks=SimpleNamespace(retrieve=lambda tid:SimpleNamespace(get_annotations=lambda:annotations)))
    with pytest.raises(ValueError,match='changed after their review'):
        verify_native_approvals(project,[(row,meta,'semantic')],client)


def test_all_ignore_semantic_frame_cannot_be_approved_for_training(project):
    from tools.cvat_review.review_receipts import persist_frame_review
    from tools.cvat_review.live_server import shape_bitmap
    row=project.pilot()[0]
    shapes,labels,location,region=native(row)
    with pytest.raises(ValueError,match='supervised pixels'):
        persist_frame_review(project,row,'semantic',location,[],labels,rasterize=shape_bitmap,
            decision='approved',confirmed=True,reviewer='Fixture reviewer',approve_for_training=True)

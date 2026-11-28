"""Explicit editor decisions are bound to source images and immutable masks."""
import re
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from test_semantic_preparation import project
from tools.semantic_preparation.common import read_json,sha,review_valid
from tools.semantic_preparation.import_cvat_annotations import preferred
from tools.cvat_review import live_server as live
from tools.cvat_review.review_receipts import (persist_frame_review,metadata_path,
    geometry_fingerprint,invalidate_frame_review,instance_review_valid)
from cvat_sdk import models
from cvat_sdk.masks import encode_mask

REAL_BRIDGE=live.Bridge


def native(row,frame=0):
    region=np.zeros((row['height'],row['width']),dtype=bool)
    region[2:28,3:40]=True
    region[8:13,9:15]=False
    shape=models.LabeledShapeRequest(type='mask',frame=frame,label_id=17,
        points=encode_mask(region),source='manual',z_order=0,occluded=False,attributes=[])
    labels=[SimpleNamespace(id=17,name='person',color='#dc143c')]
    location={'task_id':7,'frame':frame,'sha256':row['sha256'],'width':row['width'],
        'height':row['height'],'url':'http://localhost:8080/tasks/7/jobs/8?frame='+str(frame)}
    return [shape],labels,location,region


def save(ctx,row,kind='semantic',**kwargs):
    shapes,labels,location,region=native(row)
    return persist_frame_review(ctx,row,kind,location,shapes,labels,rasterize=live.shape_bitmap,**kwargs)


def test_draft_capture_integrates_without_claiming_human_review(project):
    row=project.pilot()[0]
    original=sha(row['image'])
    meta=save(project,row)
    assert meta['state']=='pending_review'
    assert meta['review'] is None and not meta['human_approved']
    assert not meta['human_review_valid_metadata']
    selected,_=preferred(project,row)
    assert selected['mask']==meta['mask']
    assert sha(row['image'])==original
    from PIL import Image
    with Image.open(meta['mask']) as im:arr=np.array(im)
    assert arr[3,4]==7 and arr[9,10]==255


def test_confirmed_review_is_exportable_but_does_not_implicitly_approve(project):
    row=project.pilot()[0]
    meta=save(project,row,decision='reviewed',confirmed=True,reviewer='Fixture reviewer')
    assert meta['state']=='reviewed' and not meta['human_approved']
    assert meta['human_review_valid_metadata']
    assert review_valid(meta,row,meta['mask'],project.taxhash)
    assert meta['review']['geometry_fingerprint']==meta['geometry_fingerprint']
    assert meta['cvat_location']['frame']==0
    assert meta['native_annotations']


def test_approval_requires_separate_explicit_confirmation(project):
    row=project.pilot()[0]
    with pytest.raises(ValueError,match='additional explicit'):
        save(project,row,decision='approved',confirmed=True,reviewer='Fixture reviewer')
    assert not metadata_path(project,row,'semantic').exists()
    meta=save(project,row,decision='approved',confirmed=True,reviewer='Fixture reviewer',approve_for_training=True)
    assert meta['human_approved'] and review_valid(meta,row,meta['mask'],project.taxhash)


def test_unchanged_snapshot_does_not_erase_existing_real_review(project):
    row=project.pilot()[0]
    approved=save(project,row,decision='approved',confirmed=True,reviewer='Fixture reviewer',approve_for_training=True)
    pointer_hash=sha(metadata_path(project,row,'semantic'))
    draft=save(project,row)
    assert draft['state']=='pending_review' and draft['pointer_preserved']
    assert draft['mask']!=approved['mask']
    assert sha(metadata_path(project,row,'semantic'))==pointer_hash
    assert read_json(draft['version_metadata'])['review'] is None


def test_instance_review_binds_class_names_hashes_and_preserves_holes(project):
    row=project.pilot()[0]
    meta=save(project,row,'instances',decision='reviewed',confirmed=True,reviewer='Fixture reviewer')
    assert instance_review_valid(meta,row,project)
    assert not meta['human_approved']
    assert meta['instances'][0]['detection_class_id']==0
    assert meta['instances'][0]['detection_class']=='person'
    from PIL import Image
    with Image.open(meta['instances'][0]['mask']) as im:arr=np.array(im)
    assert arr[3,4]==1 and arr[9,10]==0
    assert meta['negative_status']=='not_negative'


@pytest.mark.parametrize('kind',['semantic','instances'])
def test_changed_geometry_invalidates_current_pointer_and_retains_history(project,kind):
    row=project.pilot()[0]
    meta=save(project,row,kind,decision='reviewed',confirmed=True,reviewer='Fixture reviewer')
    original_metadata=read_json(meta['version_metadata'])
    assert not invalidate_frame_review(project,row,kind,meta['geometry_fingerprint'])
    assert invalidate_frame_review(project,row,kind,'different_geometry')
    pointer=metadata_path(project,row,kind)
    changed=read_json(pointer)
    assert changed['state']=='needs_correction' and changed['review'] is None
    assert not changed['human_approved'] and not changed['human_review_valid_metadata']
    assert list((pointer.parent/'history').glob(row['sha256']+'.*.json'))
    assert read_json(meta['version_metadata'])==original_metadata
    assert not (review_valid(changed,row,changed['mask'],project.taxhash) if kind=='semantic' else instance_review_valid(changed,row,project))


def test_stale_original_cannot_receive_a_new_receipt(project):
    row=project.pilot()[0]
    old=save(project,row,decision='reviewed',confirmed=True,reviewer='Fixture reviewer')
    from pathlib import Path
    Path(row['image']).write_bytes(b'changed original')
    with pytest.raises(ValueError,match='Original image hash changed'):
        save(project,row,decision='reviewed',confirmed=True,reviewer='Fixture reviewer')
    assert invalidate_frame_review(project,row,'semantic',old['geometry_fingerprint'])
    assert read_json(metadata_path(project,row,'semantic'))['state']=='needs_correction'


def test_empty_instance_set_stays_pending_without_negative_confirmation(project):
    row=project.pilot()[0]
    shapes,labels,location,_=native(row)
    args=(project,row,'instances',location,[],labels)
    draft=persist_frame_review(*args,rasterize=live.shape_bitmap)
    assert draft['negative_status']=='pending_negative_verification'
    assert not instance_review_valid(draft,row,project)
    with pytest.raises(ValueError,match='negative-image confirmation'):
        persist_frame_review(*args,rasterize=live.shape_bitmap,decision='reviewed',confirmed=True,reviewer='Fixture reviewer')
    confirmed=persist_frame_review(*args,rasterize=live.shape_bitmap,decision='reviewed',confirmed=True,reviewer='Fixture reviewer',confirmed_negative=True)
    assert instance_review_valid(confirmed,row,project)


def fake_bridge(ctx,store):
    bridge=REAL_BRIDGE.__new__(REAL_BRIDGE)
    bridge.ctx,bridge.store=ctx,store
    bridge.locations={}
    bridge.locks={7:threading.RLock()}
    bridge.class_legends={'semantic':[],'instances':[]}
    bridge.last_hash={}
    bridge.all_shapes=[]
    bridge.rows_by_sha={r['sha256']:r for r in ctx.pilot()}
    for i,row in enumerate(ctx.pilot()):
        shapes,labels,location,_=native(row,frame=i)
        bridge.locations[row['sha256']]={'semantic':location,'instances':location}
        bridge.all_shapes.extend(shapes)
    bridge.task_data=lambda tid,fresh=False:(None,SimpleNamespace(shapes=bridge.all_shapes),labels)
    bridge.cookies=lambda:{}
    return bridge


def test_panel_review_default_and_separate_approval_contract(project,monkeypatch):
    monkeypatch.setattr(live,'Bridge',fake_bridge)
    app=live.create_app(project,autostart=False)
    client=app.test_client()
    html=client.get('/').get_data(as_text=True)
    token=re.search(r'"token":\s*"([^"]+)"',html).group(1)
    headers={'X-Review-Token':token}
    row=project.pilot()[0]
    url='/api/image/'+row['sha256']
    assert client.get(url+'/info').json['review_contract_version']==2
    reviewed=client.post(url+'/review',json={'kind':'semantic','confirmed':True},headers=headers)
    assert reviewed.status_code==200 and reviewed.json['state']=='reviewed'
    denied=client.post(url+'/review',json={'kind':'semantic','confirmed':True,'decision':'approved'},headers=headers)
    assert denied.status_code==400
    approved=client.post(url+'/review',json={'kind':'semantic','confirmed':True,'decision':'approved','approve_for_training':True},headers=headers)
    assert approved.status_code==200 and approved.json['state']=='approved'
    assert client.get('/api/state').json['reviewed_modes']==1
    bridge=app.extensions['review_bridge']
    bridge.all_shapes[0].z_order=2
    # State checks current native frames before counting or reporting reviews.
    assert client.get('/api/state').json['reviewed_modes']==0
    assert read_json(metadata_path(project,row,'semantic'))['state']=='needs_correction'


def test_concurrent_cvat_change_revokes_new_receipt_before_return(project):
    store=live.Store(project.reports/'fixture_reviews.sqlite3')
    bridge=fake_bridge(project,store)
    row=project.pilot()[0]
    calls=0
    original=bridge.task_data
    def task_data(tid,fresh=False):
        nonlocal calls
        calls+=1
        if calls==2:bridge.all_shapes[0].z_order=3
        return original(tid,fresh)
    bridge.task_data=task_data
    with pytest.raises(ValueError,match='cambió durante la captura'):
        bridge.capture(row,'semantic',decision='approved',confirmed=True,reviewer='Fixture reviewer',approve_for_training=True)
    assert read_json(metadata_path(project,row,'semantic'))['state']=='needs_correction'
    assert store.state()['reviewed_modes']==0


def test_rotated_rectangle_is_rasterized_and_invalidates_geometry_fingerprint():
    shape=models.LabeledShapeRequest(type='rectangle',frame=0,label_id=17,
        points=[10.,5.,30.,15.],rotation=0.,z_order=0,attributes=[])
    before=geometry_fingerprint([shape])
    horizontal=live.shape_bitmap(shape,40,40)
    shape.rotation=90.
    vertical=live.shape_bitmap(shape,40,40)
    assert geometry_fingerprint([shape])!=before
    assert horizontal[10,10] and not horizontal[0,20]
    assert vertical[0,20] and not vertical[10,10]

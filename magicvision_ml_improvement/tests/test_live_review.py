"""Conservative fusion, editor protection and mask review invalidation."""
import threading
from types import SimpleNamespace

import numpy as np

from tools.semantic_preparation.automatic_revision import restore_specific_surfaces
from tools.cvat_review.live_server import Store,Bridge,shape_bitmap,shape_fingerprint
from cvat_sdk import models
from cvat_sdk.masks import encode_mask


def test_specific_surface_only_fills_unknown_and_preserves_people_and_doors():
    base=np.array([[255,7,9],[255,255,2]],dtype=np.uint8)
    raw=np.array([[1,1,1],[5,2,2]],dtype=np.uint8)
    region=np.ones(base.shape,dtype=bool)
    result,conflicts=restore_specific_surfaces(base,raw,[(4,region),(9,region)])
    np.testing.assert_array_equal(result,[[4,7,9],[9,4,2]])
    assert conflicts==0
    assert base[0,0]==255


def test_conflicting_specific_surfaces_remain_unknown_independent_of_order():
    base=np.full((3,4),255,dtype=np.uint8)
    raw=np.ones_like(base)
    region=np.ones_like(base,dtype=bool)
    for proposals in ([(3,region),(4,region)],[(4,region),(3,region)]):
        result,conflicts=restore_specific_surfaces(base,raw,proposals)
        np.testing.assert_array_equal(result,base)
        assert conflicts==12


def test_no_surface_is_restored_over_incompatible_raw_classes():
    base=np.full((3,4),255,dtype=np.uint8)
    raw=np.full_like(base,7)
    result,conflicts=restore_specific_surfaces(base,raw,[(4,np.ones_like(base,dtype=bool))])
    np.testing.assert_array_equal(result,base)
    assert conflicts==0


def test_reviews_are_invalidated_per_mode_after_geometry_changes(tmp_path):
    store=Store(tmp_path/'review.db')
    with store.connect() as db:
        db.executemany('INSERT INTO reviews VALUES(?,?,?,?,?)', [('sha','semantic','a','user','now'),('sha','instances','b','user','now')])
    assert store.state()['user_reviewed_images']==1
    store.invalidate_review('sha','semantic','a')
    assert store.state()['user_reviewed_images']==1
    store.invalidate_review('sha','semantic','changed')
    assert store.state()['reviewed_modes']==1
    assert store.state()['user_reviewed_images']==0


def test_opening_editor_protects_image_and_prevents_automatic_mutation(tmp_path):
    bridge=Bridge.__new__(Bridge)
    bridge.store=Store(tmp_path/'review.db')
    bridge.locations={'sha':{'semantic':{'task_id':1},'instances':{'task_id':2}}}
    bridge.locks={1:threading.RLock(),2:threading.RLock()}
    bridge.protect({'sha256':'sha'})
    bridge.task_data=lambda *args: (_ for _ in ()).throw(AssertionError('Must not fetch or edit protected frame'))
    assert bridge.store.held('sha')
    assert bridge.apply(1,[{'sha256':'sha'}],[{'changed_pixels':10}])==0


def test_cvat_mask_roundtrip_preserves_holes_and_fingerprint():
    binary=np.zeros((20,25),dtype=bool)
    binary[2:18,3:20]=True
    binary[5:10,5:10]=False
    shape=models.LabeledShapeRequest(type='mask',frame=0,label_id=1,points=encode_mask(binary),source='auto',z_order=0,attributes=[])
    np.testing.assert_array_equal(shape_bitmap(shape,25,20),binary)
    before=shape_fingerprint([shape])
    shape.label_id=2
    assert shape_fingerprint([shape])!=before

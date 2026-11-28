"""Training loaders keep EXIF-bearing photographs aligned with raw-coordinate masks."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from test_semantic_preparation import project,add_proposals
from tools.semantic_preparation.common import sha,load_rgb,read_rows,write_rows,write_json,read_json,save_mask
from tools.semantic_preparation.training_images import prepare_training_image,TRAINING_IMAGE_POLICY
from tools.semantic_preparation.export_dataset import export_dataset
from tools.semantic_preparation import readiness as readiness_module


def exif_row(directory,orientation=6):
    directory.mkdir(parents=True,exist_ok=True)
    pixels=np.zeros((20,36,3),dtype=np.uint8)
    pixels[:10,:18]=[255,0,0]
    pixels[:10,18:]=[0,255,0]
    pixels[10:,:18]=[0,0,255]
    pixels[10:,18:]=[255,255,0]
    source=directory/'oriented.jpg'
    exif=Image.Exif()
    exif[274]=orientation
    Image.fromarray(pixels).save(source,quality=100,subsampling=0,exif=exif)
    return {'id':'exif-fixture','image':str(source),'sha256':sha(source),'width':36,'height':20}


@pytest.mark.parametrize('orientation',[2,3,4,5,6,7,8])
def test_transformed_exif_is_removed_without_transposing_raw_mask_coordinates(tmp_path,orientation):
    row=exif_row(tmp_path/'source',orientation)
    original_hash=sha(row['image'])
    expected=np.asarray(load_rgb(row['image']))
    prepared=prepare_training_image(row,tmp_path/'training')
    assert Path(prepared['image']).suffix=='.png'
    assert prepared['source_exif_orientation']==orientation
    assert prepared['normalization_reason']=='valid_exif_transform'
    assert prepared['source_image_sha256']==original_hash
    assert prepared['sha256']==sha(prepared['image'])!=original_hash
    assert prepared['image_preparation_policy']==TRAINING_IMAGE_POLICY
    with Image.open(prepared['image']) as image:
        assert image.size==(36,20)
        assert image.getexif().get(274) is None
    actual=cv2.cvtColor(cv2.imread(prepared['image']),cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(actual,expected)
    assert sha(row['image'])==original_hash
    assert prepare_training_image(row,tmp_path/'training')==prepared


def test_original_orientation_six_demonstrates_opencv_rotation_but_export_does_not(tmp_path):
    row=exif_row(tmp_path/'source',6)
    assert cv2.imread(row['image']).shape[:2]==(36,20)
    prepared=prepare_training_image(row,tmp_path/'training')
    assert cv2.imread(prepared['image']).shape[:2]==(20,36)


def test_ordinary_image_is_copied_byte_for_byte(tmp_path):
    row=exif_row(tmp_path/'source',1)
    prepared=prepare_training_image(row,tmp_path/'training')
    assert prepared['image_preparation']=='original_bytes_copy'
    assert prepared['sha256']==row['sha256']==sha(prepared['image'])
    assert Path(prepared['image']).read_bytes()==Path(row['image']).read_bytes()


@pytest.mark.parametrize('orientation',[0,9,65535])
def test_invalid_orientation_metadata_is_sanitized_without_rotating_pixels(tmp_path,orientation):
    row=exif_row(tmp_path/'source',orientation)
    prepared=prepare_training_image(row,tmp_path/'training')
    assert prepared['normalization_reason']=='invalid_exif_orientation'
    assert prepared['source_exif_orientation']==orientation
    assert prepared['image_preparation']=='raw_rgb_png_without_exif'
    with Image.open(prepared['image']) as image:assert image.getexif().get(274) is None
    np.testing.assert_array_equal(cv2.cvtColor(cv2.imread(prepared['image']),cv2.COLOR_BGR2RGB),np.asarray(load_rgb(row['image'])))
    assert sha(row['image'])==row['sha256']


def test_image_without_orientation_tag_is_copied_without_conversion(tmp_path):
    source=tmp_path/'original.png'
    Image.new('RGB',(20,25),(10,20,30)).save(source)
    row={'id':'ordinary','image':str(source),'sha256':sha(source),'width':20,'height':25}
    prepared=prepare_training_image(row,tmp_path/'training')
    assert prepared['normalization_reason']=='no_orientation_tag'
    assert prepared['source_exif_orientation'] is None
    assert prepared['sha256']==row['sha256']


def test_source_hash_changes_and_in_place_writes_are_rejected(tmp_path):
    row=exif_row(tmp_path/'source')
    incorrect={**row,'sha256':'0'*64}
    with pytest.raises(ValueError,match='Original image hash changed'):
        prepare_training_image(incorrect,tmp_path/'training')
    # A JPEG with orientation 1 named as its source hash would otherwise be its own target.
    normal=exif_row(tmp_path/'normal',1)
    named=Path(normal['image']).with_name(normal['sha256']+'.jpg')
    Path(normal['image']).rename(named)
    normal['image']=str(named)
    with pytest.raises(ValueError,match='must not modify the original'):
        prepare_training_image(normal,named.parent)


def replace_fixture_with_exif(ctx):
    rows=ctx.pilot()
    replacement=exif_row(ctx.root/'exif_source',6)
    rows[0].update({k:v for k,v in replacement.items() if k!='id'})
    write_rows(ctx.dataset/ctx.cfg.get('selection_manifest','manifests/pilot_300_manifest.jsonl'),rows)
    return rows


def approve_fixture_masks(ctx):
    add_proposals(ctx)
    for row in ctx.pilot():
        meta=read_json(ctx.annotation_dir('semantic')/(row['sha256']+'.json'))
        save_mask(meta['mask'],np.full((row['height'],row['width']),7,dtype=np.uint8))
        meta['artifacts']=[{'path':meta['mask'],'sha256':sha(meta['mask'])}]
        meta.update(kind='fixture_manual_import',state='approved',review={
            'reviewer':'fixture-human','reviewed_at':'2026-11-13T12:00:00Z','coverage_complete':True,
            'decision':'approved','image_sha256':row['sha256'],'mask_sha256':sha(meta['mask']),
            'taxonomy_sha256':ctx.taxhash})
        write_json(ctx.dataset/'annotations/reviewed'/(row['sha256']+'.json'),meta)
    write_json(ctx.dataset/'manifests/taxonomy_approval.json',{
        'reviewer':'fixture-human','approved_at':'2026-11-13','taxonomy_sha256':ctx.taxhash})


def test_release_manifest_records_export_hash_and_original_provenance(project):
    rows=replace_fixture_with_exif(project)
    original_hash=sha(rows[0]['image'])
    approve_fixture_masks(project)
    result=export_dataset(project)
    manifest=read_rows(Path(result['output'])/'manifest.jsonl')
    exported=next(r for r in manifest if r['id']==rows[0]['id'])
    assert exported['sha256']==sha(exported['image'])!=original_hash
    assert exported['source_image_sha256']==original_hash
    assert exported['original_image']==rows[0]['image']
    assert Path(exported['image']).stem==Path(exported['mask']).stem==original_hash
    assert cv2.imread(exported['image']).shape[:2]==(20,36)
    assert sha(rows[0]['image'])==original_hash
    assert export_dataset(project)['resumed']


def test_real_framework_batch_accepts_raw_exif_coordinate_pair(project):
    rows=replace_fixture_with_exif(project)
    from tools.semantic_preparation.common import save_mask
    row=rows[0]
    mask=project.root/'raw_mask.png'
    target=np.full((20,36),255,dtype=np.uint8)
    target[:10,:18]=0
    target[10:,18:]=7
    save_mask(mask,target)
    result=readiness_module.load_framework_batch(project,[(row,{'mask':str(mask)})],project.dataset/'exif_smoke')
    assert result['samples']==1 and result['trained_steps']==0
    assert result['tensors']['semantic_mask']['shape']==[1,512,512]
    prepared=result['prepared_images'][0]
    assert Path(prepared['image']).stem==Path(prepared['mask']).stem
    assert cv2.imread(prepared['image']).shape[:2]==cv2.imread(prepared['mask'],cv2.IMREAD_GRAYSCALE).shape[:2]
    np.testing.assert_array_equal(cv2.cvtColor(cv2.imread(prepared['image']),cv2.COLOR_BGR2RGB),np.asarray(load_rgb(row['image'])))


def test_readiness_does_not_decode_pending_masks_when_no_approved_metadata(project,monkeypatch):
    row=project.pilot()[0]
    write_json(project.dataset/'annotations/reviewed'/(row['sha256']+'.json'),{
        'state':'pending_review','mask':'does-not-exist.png'})
    monkeypatch.setattr(readiness_module,'environment',lambda ctx:None)
    monkeypatch.setattr(readiness_module,'preferred',lambda *a,**k: (_ for _ in ()).throw(AssertionError('Pending masks must not be decoded')))
    result=readiness_module.readiness(project)
    assert result['approved_by_split']=={'train':0,'val':0,'test':0}
    assert not result['framework_batch_loaded'] and not result['ready_for_training']


def test_proposal_smoke_prefers_current_manual_or_automatic_drafts(project,monkeypatch):
    add_proposals(project)
    row=next(r for r in project.pilot() if r['split']=='train')
    meta=read_json(project.annotation_dir('semantic')/(row['sha256']+'.json'))
    meta.update(kind='fixture_assistant_correction',state='pending_review')
    write_json(project.dataset/'annotations/reviewed'/(row['sha256']+'.json'),meta)
    monkeypatch.setattr(readiness_module,'environment',lambda ctx:None)
    collected=[]
    def load(ctx,samples,output):
        collected.extend(samples)
        return {'samples':len(samples),'trained_steps':0}
    monkeypatch.setattr(readiness_module,'load_framework_batch',load)
    result=readiness_module.readiness(project,allow_proposals=True)
    assert collected[0][1]['kind']=='fixture_assistant_correction'
    assert len(collected)==2
    assert result['proposal_smoke_only'] and not result['ready_for_training']

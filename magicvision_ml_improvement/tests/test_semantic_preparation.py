"""Small controlled fixtures: no model downloads, no changes to real data."""
import io
import json
from pathlib import Path
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.semantic_preparation.common import (Context, sha, read_boxes, xyxy, load_rgb, load_mask, save_mask,
    write_rows, write_json, read_rows, near_pairs, review_valid, check_rows)
from tools.semantic_preparation.audit_dataset import audit, inspect
from tools.semantic_preparation.select_pilot import select
from tools.semantic_preparation.generate_pseudomasks import mapped_mask, fuse_arrays, completed, propose
from tools.semantic_preparation.import_cvat_annotations import (export_cvat,import_cvat,parse_labelmap,decode_cvat,png_bytes)
from tools.semantic_preparation.export_dataset import build_manifest,export_dataset,dataset_yaml
from tools.semantic_preparation.validate_masks import validate
from tools.semantic_preparation.mobile_contract import preprocess_rgb,decode_logits
from tools.semantic_preparation.readiness import load_framework_batch
from tools.semantic_preparation.__main__ import main


@pytest.fixture
def project(tmp_path):
    config=tmp_path/"configs";config.mkdir()
    taxonomy=yaml.safe_load((ROOT/"configs/semantic_taxonomy_v1.yaml").read_text(encoding="utf-8"))
    (config/"tax.yaml").write_text(yaml.safe_dump(taxonomy),encoding="utf-8")
    checkpoint=tmp_path/"fake.pt";checkpoint.write_bytes(b"not a real model")
    cfg={"root":"..","source_dataset":"source","dataset":"semantic","reports":"reports","taxonomy":"configs/tax.yaml",
         "seed":42,"phash_radius":0,"pilot_counts":{"train":2,"val":1,"test":1},
         "semantic":{"checkpoint":"fake.pt","imgsz":64,"device":"cpu","mapping":"cityscapes_train_names"},
         "sam":{"checkpoint":"fake.pt","imgsz":64,"device":"cpu"}}
    (config/"prep.yaml").write_text(yaml.safe_dump(cfg),encoding="utf-8")
    ctx=Context(config/"prep.yaml");ctx.source.mkdir()
    rows=[]
    rng=np.random.default_rng(3)
    for i,split in enumerate(("train","train","val","test")):
        image=ctx.source/"images"/split/f"{i}.png";image.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(rng.integers(0,256,(32,48,3),dtype=np.uint8)).save(image)
        label=ctx.source/"labels"/split/f"{i}.txt";label.parent.mkdir(parents=True,exist_ok=True)
        label.write_text("0 .5 .5 .5 .5\n",encoding="utf-8")
        rows.append({"id":f"fixture{i}","image":str(image),"label":str(label),"split":split,"original_split":split,
                     "source":"fixture","group":str(i),"sha256":sha(image),"input_label_sha256":sha(label),
                     "width":48,"height":32,"annotation_usage":"inherited_source_labels","session_known":False})
    write_rows(ctx.source/"manifest.jsonl",rows)
    (ctx.source/"data.yaml").write_text(yaml.safe_dump({"names":{0:"person"}}),encoding="utf-8")
    audit(ctx,workers=1)
    select(ctx,300) # Controlled fixture overrides target sizes.
    return ctx


def add_proposals(ctx):
    for row in ctx.pilot():
        p=ctx.annotation_dir("semantic")/(row["sha256"]+".png")
        save_mask(p,np.full((32,48),7,dtype=np.uint8))
        write_json(p.with_suffix(".json"),{"id":row["id"],"mask":str(p),"kind":"semantic","state":"pending_review",
                   "image_sha256":row["sha256"],"taxonomy_sha256":ctx.taxhash,
                   "artifacts":[{"path":str(p),"sha256":sha(p)}]})


@pytest.mark.parametrize("line",["22 .5 .5 .2 .2","0.1 .5 .5 .2 .2","0 nan .5 .2 .2","0 .1 .5 .4 .2","0 .5 .5 0 .2","0 .5 .5 .2"])
def test_yolo_rejects_invalid(tmp_path,line):
    p=tmp_path/"x.txt";p.write_text(line)
    with pytest.raises(ValueError):read_boxes(p,22)


def test_box_conversion_and_image(project):
    r=project.pilot()[0]
    assert load_rgb(r["image"]).size==(48,32)
    assert xyxy([0,.5,.5,.5,.5],48,32)==[12,8,36,24]
    assert read_boxes(r["label"],1)==[[0,.5,.5,.5,.5]]


def test_audit_integrity_and_no_original_writes(project):
    ctx=project
    before={str(p):sha(p) for p in ctx.source.rglob("*") if p.is_file()}
    result=audit(ctx,workers=1,resume=True)
    assert result["images"]==4 and result["errors"]==[]
    assert before=={str(p):sha(p) for p in ctx.source.rglob("*") if p.is_file()}
    r=ctx.pilot()[0]
    Path(r["label"]).unlink()
    result=audit(ctx,workers=1,resume=True)
    assert any("label_read" in str(e) for e in result["errors"])


def test_corrupt_image_and_unverified_empty_label(project):
    row=project.pilot()[0]
    Path(row["image"]).write_bytes(b"corrupt")
    Path(row["label"]).write_text("")
    report=inspect(row,{0:"person"})
    assert report["errors"] and "empty_label_not_verified_negative" in report["warnings"]


def test_masks_roundtrip_dimensions_ids_dtype(tmp_path):
    p=tmp_path/"mask.png"
    arr=np.array([[0,7,255]],dtype=np.uint8);save_mask(p,arr)
    assert np.array_equal(load_mask(p,set(range(11)),(3,1)),arr)
    with pytest.raises(ValueError):load_mask(p,{0,1})
    with pytest.raises(ValueError):load_mask(p,set(range(11)),(1,3))
    with pytest.raises(ValueError):save_mask(p,arr.astype(float))
    Image.new("RGB",(3,1)).save(p)
    with pytest.raises(ValueError):load_mask(p,{0})


def test_mapping_is_explicit(project):
    names={0:"road",1:"sidewalk",2:"building",3:"wall",4:"fence",5:"pole",6:"traffic light",7:"traffic sign",8:"vegetation",9:"terrain",10:"sky",11:"person",12:"rider",13:"car",14:"truck",15:"bus",16:"train",17:"motorcycle",18:"bicycle"}
    raw=np.arange(19,dtype=np.uint8)[None]
    mapped=mapped_mask(raw,names,project.taxonomy)
    assert mapped[0,0]==2 and mapped[0,1]==1 and mapped[0,2]==255
    assert mapped[0,5]==255 and mapped[0,12]==7 and mapped[0,13]==8
    assert mapped[0,10]==10
    with pytest.raises(ValueError):mapped_mask(raw,{0:"something"},project.taxonomy)
    ade=mapped_mask(np.array([[3,53,14]],dtype=np.uint8),dict(enumerate(str(i) for i in range(150))),project.taxonomy,"ade20k_zero_based")
    assert ade.tolist()==[[255,3,9]]


def test_fusion_conflicts_are_ignored():
    a=np.array([[1,255,2,255]],dtype=np.uint8)
    b=np.array([[2,7,2,255]],dtype=np.uint8)
    result,conflict,provenance=fuse_arrays(a,b)
    assert result.tolist()==[[255,7,2,255]]
    assert provenance.tolist()==[[4,2,3,0]] and conflict.sum()==1


def test_similarity_and_leak_detection():
    rows=[{"id":"a","split":"train","phash":"0000000000000000"},
          {"id":"b","split":"test","phash":"0000000000000001"},
          {"id":"c","split":"test","phash":"ffffffffffffffff"}]
    assert near_pairs(rows)==[{"a":"a","b":"b","distance":1,"cross_split":True}]


def test_pilot_reproducibility_and_manifest_validation(project):
    before=sha(project.dataset/"manifests/pilot_300_manifest.jsonl")
    select(project,300)
    assert sha(project.dataset/"manifests/pilot_300_manifest.jsonl")==before
    rows=project.pilot()
    with pytest.raises(ValueError):check_rows(rows+rows)
    rows[0]["split"]="unknown"
    with pytest.raises(ValueError):check_rows(rows)


@pytest.mark.parametrize("mode",["RGB","P","L"])
def test_cvat_rgb_palette_and_index_mapping(project,mode):
    palette=parse_labelmap("background:0,0,0::\nindoor_floor:150,100,180::\nperson:220,20,60::\n",project.taxonomy)
    index=np.array([[0,1,2]],dtype=np.uint8)
    im=Image.fromarray(index)
    if mode=="P":
        im=im.convert("P");im.putpalette([0,0,0,150,100,180,220,20,60]+[0]*759)
    elif mode=="RGB":im=Image.fromarray(np.array([[[0,0,0],[150,100,180],[220,20,60]]],dtype=np.uint8))
    buf=io.BytesIO();im.save(buf,format="PNG")
    assert decode_cvat(buf.getvalue(),palette).tolist()==[[255,0,7]]


def test_cvat_roundtrip_never_fabricates_review(project):
    ctx=project;add_proposals(ctx)
    output=export_cvat(ctx)
    result=import_cvat(ctx,output["annotations_zip"])
    assert result=={"imported":4,"approved":0}
    result2=import_cvat(ctx,output["annotations_zip"])
    assert result2==result
    report=validate(ctx,allow_missing=False)
    assert not report["errors"] and report["approved_images"]==0
    assert report["class_pixel_counts_by_split"]["train"]["person"]==2*32*48
    assert build_manifest(ctx)["states"]=={"pending_review":4}
    with pytest.raises(ValueError):export_dataset(ctx)


def test_cvat_rejects_unknown_color_and_zip_traversal(project):
    palette=parse_labelmap("background:0,0,0::",project.taxonomy)
    with pytest.raises(ValueError):decode_cvat(png_bytes(np.full((2,2,3),123,dtype=np.uint8)),palette)
    bad=project.root/"bad.zip"
    with zipfile.ZipFile(bad,"w") as z:z.writestr("../labelmap.txt","background:0,0,0::")
    with pytest.raises(ValueError):import_cvat(project,bad)


def test_approval_receipt_and_frozen_release(project):
    ctx=project;add_proposals(ctx)
    result=export_cvat(ctx)
    archive=result["annotations_zip"]
    receipts=[]
    with zipfile.ZipFile(archive) as z:
        for r in ctx.pilot():
            receipts.append({"id":r["id"],"reviewer":"fixture-human","reviewed_at":"2026-11-05T12:00:00-05:00",
                             "coverage_complete":True,"decision":"approved","image_sha256":r["sha256"],
                             "source_mask_sha256":__import__("hashlib").sha256(z.read("SegmentationClass/"+r["sha256"]+".png")).hexdigest(),
                             "taxonomy_sha256":ctx.taxhash})
    review=ctx.root/"receipt.json";write_json(review,{"records":receipts})
    assert import_cvat(ctx,archive,review)["approved"]==4
    assert validate(ctx)["approved_images"]==4
    write_json(ctx.dataset/"manifests/taxonomy_approval.json",{"reviewer":"fixture-human","approved_at":"2026-11-05","taxonomy_sha256":ctx.taxhash})
    release=export_dataset(ctx)
    assert release["test_frozen"]
    assert export_dataset(ctx)["resumed"]
    r=ctx.pilot()[0];meta=json.loads((ctx.dataset/"annotations/reviewed"/(r["sha256"]+".json")).read_text());p=Path(meta["mask"])
    save_mask(p,np.full((32,48),8,dtype=np.uint8))
    assert not review_valid(meta,r,p,ctx.taxhash)
    with pytest.raises(ValueError):export_dataset(ctx)


def test_resume_artifact_integrity_and_mocked_inference(project):
    ctx=project
    import torch
    names={0:"road",1:"sidewalk",2:"building",3:"wall",4:"fence",5:"pole",6:"traffic light",7:"traffic sign",8:"vegetation",9:"terrain",10:"sky",11:"person",12:"rider",13:"car",14:"truck",15:"bus",16:"train",17:"motorcycle",18:"bicycle"}
    class Fake:
        calls=0
        def predict(self,source,**kwargs):
            self.calls+=1
            assert isinstance(source,Image.Image) # RGB, no implicit ndarray BGR swap.
            return [SimpleNamespace(names=names,semantic_mask=SimpleNamespace(data=torch.ones((32,48),dtype=torch.uint8)))]
    backend=Fake()
    first=propose(ctx,backend=backend)
    assert first["generated"]==4 and not first["errors"]
    second=propose(ctx,backend=backend)
    assert second["resumed"]==4 and backend.calls==4
    r=ctx.pilot()[0];p=ctx.annotation_dir("semantic")/(r["sha256"]+".png")
    p.write_bytes(b"interrupted/corrupt")
    repaired=propose(ctx,backend=backend)
    assert repaired["generated"]==1 and repaired["resumed"]==3
    ctx.cfg["semantic"]["imgsz"]=128
    changed=propose(ctx,backend=backend)
    assert len(changed["errors"])==4


def test_mock_sam_keeps_instances_and_does_not_fill_boxes(project):
    import torch
    class Fake:
        def predict(self,source,bboxes,**kwargs):
            mask=torch.zeros((1,32,48));mask[:,12:14,22:24]=1
            return [SimpleNamespace(masks=SimpleNamespace(data=mask))]
    result=propose(project,kind="sam",backend=Fake())
    assert result["generated"]==4 and not result["errors"]
    row=project.pilot()[0];path=project.annotation_dir("sam")/(row["sha256"]+".json")
    meta=json.loads(path.read_text())
    assert meta["instances"][0]["detection_class"]=="person"
    mask=load_mask(meta["mask"],project.classes)
    assert (mask==7).sum()==4 and (mask==255).sum()==32*48-4


def test_real_framework_minibatch_fixture(project):
    add_proposals(project)
    rows=project.pilot()[:2]
    samples=[(r,json.loads((project.annotation_dir("semantic")/(r["sha256"]+".json")).read_text())) for r in rows]
    batch=load_framework_batch(project,samples,project.dataset/"smoke")
    assert batch["samples"]==2 and batch["trained_steps"]==0
    assert batch["tensors"]["semantic_mask"]["shape"]==[2,512,512]


def test_mobile_geometry_and_nearest_mask():
    rgb=np.full((20,40,3),[255,0,0],dtype=np.uint8)
    tensor,t=preprocess_rgb(rgb,(64,64))
    assert tensor.shape==(1,3,64,64) and t.pad_top==16
    assert tensor[0,0,32,32]==1 and tensor[0,2,32,32]==0
    logits=np.zeros((1,11,64,64),dtype=np.float32);logits[:,3]=1
    mask=decode_logits(logits,t,11)
    assert mask.shape==(20,40) and set(np.unique(mask))=={3}


def test_dry_run_has_no_writes(project):
    before={str(p):sha(p) for p in project.root.rglob("*") if p.is_file()}
    assert main(["propose","--config",str(project.config_file),"--dry-run"])==0
    assert before=={str(p):sha(p) for p in project.root.rglob("*") if p.is_file()}
    config=dataset_yaml(project,project.dataset)
    assert config["names"][0]=="indoor_floor" and config["names"][10]=="other_background" and config["masks_dir"]=="masks"


def test_cross_split_components_excluded_without_reassigning_originals(project):
    ctx=project
    inventory=read_rows(ctx.reports/"image_inventory.jsonl")
    inventory[0]["group"]=inventory[2]["group"]="same_capture"
    write_rows(ctx.reports/"image_inventory.jsonl",inventory)
    cfg=dict(ctx.cfg);cfg["dataset"]="second_pilot"
    file=ctx.config_file.parent/"second.yaml";file.write_text(yaml.safe_dump(cfg))
    ctx2=Context(file)
    # Source grouping evidence is taken from the audited inventory.
    report=select(ctx2,300)
    assert report["excluded_cross_split_components"]==1
    assert len(ctx2.pilot())==2
    original=read_rows(ctx.source/"manifest.jsonl")
    assert [r["split"] for r in original]==["train","train","val","test"]


def test_fake_approval_rejected(project):
    ctx=project;add_proposals(ctx)
    row=ctx.pilot()[0];p=ctx.annotation_dir("semantic")/(row["sha256"]+".json")
    meta=json.loads(p.read_text());meta["state"]="approved";write_json(p,meta)
    report=validate(ctx)
    assert any("review" in e["error"].lower() for e in report["errors"])


def test_followup_review_keeps_prior_pending_metadata(project):
    ctx=project;add_proposals(ctx)
    exported=export_cvat(ctx)
    archive=exported["annotations_zip"]
    import_cvat(ctx,archive)
    row=ctx.pilot()[0]
    with zipfile.ZipFile(archive) as z:
        source_hash=__import__("hashlib").sha256(z.read("SegmentationClass/"+row["sha256"]+".png")).hexdigest()
    receipt={"id":row["id"],"reviewer":"fixture reviewer","reviewed_at":"2026-11-05T12:00:00-05:00",
             "coverage_complete":True,"decision":"reviewed","image_sha256":row["sha256"],
             "source_mask_sha256":source_hash,"taxonomy_sha256":ctx.taxhash}
    path=ctx.root/"real_review_fixture.json";write_json(path,{"records":[receipt]})
    import_cvat(ctx,archive,path)
    report=validate(ctx)
    assert report["reviewed_images"]==1 and report["approved_images"]==0
    history=list((ctx.dataset/"annotations/reviewed/history").glob("*.json"))
    assert len(history)==1
    previous=json.loads(history[0].read_text())
    assert previous["state"]=="pending_review" and Path(previous["mask"]).exists()

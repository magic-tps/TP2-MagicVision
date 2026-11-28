"""Release only explicitly approved human-reviewed masks into a new snapshot."""
from collections import Counter
from pathlib import Path
import shutil

import yaml

from .common import (sha, now, read_json, write_json, write_rows, review_valid, load_mask, SPLITS, digest)
from .import_cvat_annotations import preferred
from .training_images import prepare_training_image,TRAINING_IMAGE_POLICY


def dataset_yaml(ctx, root):
    return {"path":str(Path(root).resolve()),"train":"images/train","val":"images/val","test":"images/test",
            "masks_dir":"masks","names":{c["id"]:c["name"] for c in ctx.taxonomy["classes"]}}


def build_manifest(ctx):
    manifest=[]
    for row in ctx.pilot():
        meta,path=preferred(ctx,row)
        manifest.append({"id":row["id"],"image":row["image"],"image_sha256":row["sha256"],"split":row["split"],
                         "group":row.get("pilot_group",row.get("group")),"source":row["source"],"source_label":row["label"],
                         "source_label_sha256":row["label_sha256"],"taxonomy_sha256":ctx.taxhash,
                         "annotation":str(path) if path else None,"annotation_sha256":sha(path) if path else None,
                         "mask":meta["mask"] if meta else None,"mask_sha256":sha(meta["mask"]) if meta else None,
                         "state":meta["state"] if meta else "unannotated","review":meta.get("review") if meta else None})
    write_rows(ctx.dataset/"manifests/annotation_manifest.jsonl",manifest)
    write_rows(ctx.dataset/"manifests/annotation_manifest.csv",manifest)
    config=dataset_yaml(ctx,ctx.dataset)
    (ctx.dataset/"dataset.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    return {"records":len(manifest),"states":dict(Counter(r["state"] for r in manifest))}


def export_dataset(ctx, output=None):
    approval=ctx.dataset/"manifests/taxonomy_approval.json"
    if not approval.is_file():
        raise ValueError("Candidate taxonomy requires a real human approval receipt before release")
    receipt=read_json(approval)
    if not (receipt.get("reviewer") and receipt.get("approved_at") and receipt.get("taxonomy_sha256")==ctx.taxhash):
        raise ValueError("Missing/stale taxonomy approval")
    output=Path(output or ctx.dataset/"releases/approved_v1").resolve()
    if output==ctx.source or ctx.source in output.parents:
        raise ValueError("Cannot export into original dataset")
    allrows=ctx.pilot()
    groups={}
    for row in allrows:
        for value in ('image:'+row['sha256'],'group:'+str(row.get('pilot_group',row.get('group')))):
            groups.setdefault(value,set()).add(row['split'])
    if any(len(splits)>1 for splits in groups.values()):
        raise ValueError('Cross-split image or source group leakage must be resolved before release')
    approved=[]
    for row in allrows:
        meta,p=preferred(ctx,row)
        if meta and meta["state"]=="approved":
            if not review_valid(meta,row,meta["mask"],ctx.taxhash):
                raise ValueError("Approval evidence invalid")
            if (load_mask(meta["mask"],ctx.classes,(row["width"],row["height"]))==255).all():
                raise ValueError("Approved mask has no supervised pixels")
            approved.append((row,meta,p))
    from tools.cvat_review.release_checks import verify_native_approvals
    verify_native_approvals(ctx,[(r,m,'semantic') for r,m,_ in approved])
    counts=Counter(r["split"] for r,_,_ in approved)
    if not all(counts[s] for s in SPLITS):
        raise ValueError("At least one genuinely approved sample per split required")
    if counts["test"]!=sum(r["split"]=="test" for r in allrows):
        raise ValueError("Review all test images before freezing the test set")
    rules=ctx.cfg.get('training_release',{})
    if rules.get('require_all_validation') and counts['val']!=sum(r['split']=='val' for r in allrows):
        raise ValueError('Review all validation images before release')
    if rules.get('require_all_semantic_classes'):
        coverage={split:Counter() for split in SPLITS}
        for row,meta,_ in approved:
            import numpy as np
            for cid in np.unique(load_mask(meta['mask'],ctx.classes,(row['width'],row['height']))):
                if cid!=255:coverage[row['split']][int(cid)]+=1
        missing={split:[c['name'] for cid,c in ctx.classes.items() if not coverage[split][cid]] for split in SPLITS}
        if any(missing.values()):raise ValueError('Approved semantic classes missing from splits: '+str(missing))
    fingerprint=digest({'image_preparation_policy':TRAINING_IMAGE_POLICY,'samples':[
        {"id":r["id"],"split":r["split"],"image":r["sha256"],"mask":sha(m["mask"]),
         "review":m["review"]} for r,m,_ in approved]})
    lock=output/"release_lock.json"
    if output.exists() and any(output.iterdir()):
        if lock.exists() and read_json(lock).get("fingerprint")==fingerprint:
            for r in __import__("tools.semantic_preparation.common",fromlist=["read_rows"]).read_rows(output/"manifest.jsonl"):
                if sha(r["image"])!=r["sha256"] or sha(r["mask"])!=r["mask_sha256"]:
                    raise ValueError("Frozen release artifact changed")
            return {"resumed":True,"output":str(output),"approved":len(approved)}
        raise ValueError("Release directory is immutable; choose a new output")
    release=[]
    for row,meta,p in approved:
        prepared=prepare_training_image(row,output/"images"/row["split"])
        mask=output/"masks"/row["split"]/(row["sha256"]+".png")
        mask.parent.mkdir(parents=True,exist_ok=True)
        # Copies are limited to approved pilot data. Avoid hardlink mutations of historical files on Windows.
        shutil.copy2(meta["mask"],mask)
        release.append({**row,**prepared,"mask":str(mask),"mask_sha256":sha(mask),"annotation":str(p),"review":meta["review"]})
    write_rows(output/"manifest.jsonl",release)
    (output/"dataset.yaml").write_text(yaml.safe_dump(dataset_yaml(ctx,output),sort_keys=False),encoding="utf-8")
    write_json(lock,{"created_at":now(),"fingerprint":fingerprint,"taxonomy_sha256":ctx.taxhash,
                     'image_preparation_policy':TRAINING_IMAGE_POLICY,
                     "manifest_sha256":sha(output/"manifest.jsonl"),"test_frozen":True,"counts":counts})
    return {"output":str(output),"approved":len(release),"counts":counts,"test_frozen":True}

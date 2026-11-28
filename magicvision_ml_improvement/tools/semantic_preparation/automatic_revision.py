"""Conservative correction of fusion conflicts; never declares visual approval."""
from pathlib import Path
import math

import numpy as np
from PIL import Image

from .common import sha, read_json, write_json, save_mask, digest, now
from .import_cvat_annotations import preferred

POLICY = {"version":"specific_surface_fusion_v1","minimum_sam_score":.9,
          "minimum_prompt_containment":.9,"minimum_area_ratio":.15,"maximum_area_ratio":1.2}
IMPLEMENTATION_SHA256=sha(__file__)


def restore_specific_surfaces(base, raw, proposals):
    """Restore only unknown pixels where a specific surface refines road/sidewalk/wall."""
    result=base.copy()
    proposed=np.full(base.shape,255,dtype=np.uint8)
    conflict=np.zeros(base.shape,dtype=bool)
    for target, region in proposals:
        allowed={3:(1,2),4:(1,2),9:(5,)}[target]
        eligible=region & (base==255) & np.isin(raw,allowed)
        conflict|=eligible & (proposed!=255) & (proposed!=target)
        proposed[eligible & ~conflict]=target
        proposed[conflict]=255
    changed=(proposed!=255) & ~conflict
    result[changed]=proposed[changed]
    return result,int(conflict.sum())


def inspect_and_correct(ctx,row):
    meta,_=preferred(ctx,row,automatic_revisions=False)
    if sha(row["image"])!=row["sha256"]:
        raise ValueError("Original image changed")
    with Image.open(meta["mask"]) as im:
        base=np.array(im)
    if base.shape!=(row["height"],row["width"]) or base.dtype!=np.uint8:
        raise ValueError("Semantic mask shape or type differs")
    if set(np.unique(base))-(set(ctx.classes)|{255}):
        raise ValueError("Unknown semantic class")
    with Image.open(ctx.annotation_dir("semantic")/(row["sha256"]+".png")) as im:
        raw=np.array(im)
    sam=read_json(ctx.annotation_dir("sam")/(row["sha256"]+".json"))
    if raw.shape!=base.shape or sam['image_sha256']!=row['sha256']:
        raise ValueError('Source mask metadata differs')
    flags=[]
    proposals=[]
    inspected=0
    for instance in sam["instances"]:
        with Image.open(instance["mask"]) as im:
            binary=np.array(im)
        if binary.shape!=base.shape or np.any((binary!=0)&(binary!=1)) or not binary.any():
            raise ValueError("Invalid instance mask")
        if sha(instance['mask'])!=instance['mask_sha256']:
            raise ValueError('Instance mask hash differs')
        inspected+=1
        area=int(binary.sum())
        x1,y1,x2,y2=instance["prompt_xyxy"]
        ix1,iy1=max(0,math.floor(x1)),max(0,math.floor(y1))
        ix2,iy2=min(row["width"],math.ceil(x2)),min(row["height"],math.ceil(y2))
        containment=float(binary[iy1:iy2,ix1:ix2].sum())/area
        ratio=area/max(1.,(x2-x1)*(y2-y1))
        score=instance.get("sam_quality_score")
        if containment<.9:
            flags.append("instance_outside_prompt")
        if score is not None and score<.5:
            flags.append("low_mask_quality")
        target=instance.get("semantic_id",255)
        if target in (3,4,9) and score is not None and score>=POLICY["minimum_sam_score"] and containment>=POLICY["minimum_prompt_containment"] and POLICY["minimum_area_ratio"]<=ratio<=POLICY["maximum_area_ratio"]:
            proposals.append((target,binary==1))
    finding=ctx.dataset/"annotations/assistant_findings"/(row["sha256"]+".json")
    existing_draft=meta.get("kind") not in ("fused","semantic","sam")
    if finding.exists():
        flags.append("non_photo_candidate")
        revised=base.copy()
        conflicts=0
    elif existing_draft:
        revised=base.copy()
        conflicts=0
    else:
        revised,conflicts=restore_specific_surfaces(base,raw,proposals)
    if (base==8).sum()>.25*base.size and not set(row["classes"])&{"car","bus","motorcycle","bicycle"}:
        flags.append("vehicle_without_box_reference")
    if conflicts:
        flags.append("surface_conflict_retained_as_unknown")
    changed=int((base!=revised).sum())
    out=ctx.dataset/"annotations/auto_corrected"
    path=out/(row["sha256"]+".png")
    if changed:
        save_mask(path,revised)
    else:
        path=Path(meta["mask"])
    record={"id":row["id"],"image_sha256":row["sha256"],"created_at":now(),
        "kind":"automatic_fusion_revision","state":"pending_review","policy":POLICY,
        "implementation_sha256":IMPLEMENTATION_SHA256,"taxonomy_sha256":ctx.taxhash,
        "previous_mask":meta["mask"],"previous_mask_sha256":sha(meta["mask"]),
        "mask":str(path.resolve()),"mask_sha256":sha(path),"changed_pixels":changed,
        "restored_pixels_by_class":{ctx.classes[c]["name"]:int(((base!=revised)&(revised==c)).sum()) for c in (3,4,9)},
        "instances_checked":inspected,"flags":sorted(set(flags)),"existing_draft_preserved":existing_draft,
        "visually_reviewed":False,"human_approved":False,
        "note":"Checks geometry and class hierarchy; does not establish semantic ground truth."}
    write_json(out/(row["sha256"]+".json"),record)
    return record

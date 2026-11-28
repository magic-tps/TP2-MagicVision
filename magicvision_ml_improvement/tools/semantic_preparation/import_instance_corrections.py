"""Import corrected COCO masks as versioned, unapproved instance annotations."""
from pathlib import Path, PurePosixPath
import json
import math
import shutil
import zipfile

import numpy as np
from pycocotools import mask as coco_masks
import yaml

from .common import read_json, sha, digest, now, save_mask, write_json


def decode_segmentation(segmentation, height, width):
    if isinstance(segmentation,dict):
        if segmentation.get("size") != [height,width]:
            raise ValueError("COCO mask dimensions differ from source image")
        counts=segmentation.get("counts")
        if isinstance(counts,list):
            if not all(isinstance(x,int) and x>=0 for x in counts) or sum(counts)!=height*width:
                raise ValueError("Invalid uncompressed COCO RLE")
            encoded=coco_masks.frPyObjects(segmentation,height,width)
        elif isinstance(counts,str):
            runs=[]
            position=0
            while position<len(counts):
                value=0
                shift=0
                while True:
                    if position>=len(counts) or shift>60:
                        raise ValueError("Invalid compressed COCO RLE")
                    char=ord(counts[position])-48
                    position+=1
                    if not 0<=char<=63:
                        raise ValueError("Invalid compressed COCO RLE character")
                    value|=(char&31)<<shift
                    shift+=5
                    if not char&32:
                        if char&16:
                            value|=-1<<shift
                        break
                if len(runs)>2:
                    value+=runs[-2]
                if value<0:
                    raise ValueError("Negative COCO RLE run")
                runs.append(value)
            if sum(runs)!=height*width:
                raise ValueError("COCO RLE area does not match image dimensions")
            encoded={"size":[height,width],"counts":counts.encode("ascii")}
        else:
            raise ValueError("Unsupported COCO RLE counts")
    elif isinstance(segmentation,list) and segmentation:
        if any(len(polygon)<6 or len(polygon)%2 or
               not all(isinstance(x,(int,float)) and math.isfinite(x) for x in polygon)
               for polygon in segmentation):
            raise ValueError("Invalid COCO polygon")
        encoded=coco_masks.merge(coco_masks.frPyObjects(segmentation,height,width))
    else:
        raise ValueError("Empty or unsupported COCO segmentation")
    mask=coco_masks.decode(encoded)
    if mask.shape!=(height,width) or not mask.any():
        raise ValueError("Empty or incorrectly sized instance mask")
    return (mask!=0).astype(np.uint8)


def import_instances(ctx, archive, *, provenance=None):
    archive=Path(archive).resolve()
    archive_hash=sha(archive)
    by_stem={row["sha256"]:row for row in ctx.pilot()}
    names=yaml.safe_load((ctx.source/"data.yaml").read_text(encoding="utf-8"))["names"]
    by_name={name:cid for cid,name in names.items()}
    with zipfile.ZipFile(archive) as z:
        members=z.namelist()
        if len(members)!=len(set(members)) or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in members):
            raise ValueError("Unsafe or duplicate ZIP members")
        candidates=[n for n in members if PurePosixPath(n).parent.name=="annotations"
                    and PurePosixPath(n).name.startswith("instances_") and n.endswith(".json")]
        if len(candidates)!=1:
            raise ValueError("Expected one COCO instances JSON in annotations/")
        if z.getinfo(candidates[0]).file_size>512*1024*1024:
            raise ValueError("COCO file is too large; export smaller CVAT jobs")
        coco=json.loads(z.read(candidates[0]))
    categories={}
    for category in coco["categories"]:
        if category["id"] in categories or category["name"] not in by_name:
            raise ValueError("Duplicate or unknown instance category")
        categories[category["id"]]=by_name[category["name"]]
    images={}
    stems=set()
    for image in coco["images"]:
        name=PurePosixPath(image["file_name"])
        if name.is_absolute() or ".." in name.parts or "\\" in image["file_name"]:
            raise ValueError("Unsafe COCO image name")
        stem=name.stem
        if stem not in by_stem or stem in stems or image["id"] in images:
            raise ValueError("Unknown or duplicate COCO image")
        row=by_stem[stem]
        if (image["width"],image["height"])!=(row["width"],row["height"]):
            raise ValueError("COCO image dimensions differ")
        if sha(row["image"])!=row["sha256"]:
            raise ValueError("Original image changed")
        images[image["id"]]=row
        stems.add(stem)
    annotation_ids=set()
    staged={image_id:[] for image_id in images}
    root=ctx.dataset/"annotations/instance_corrections"
    for annotation in coco["annotations"]:
        aid=annotation["id"]
        if aid in annotation_ids or annotation["image_id"] not in images or annotation["category_id"] not in categories:
            raise ValueError("Unknown or duplicate COCO annotation IDs")
        annotation_ids.add(aid)
        row=images[annotation["image_id"]]
        mask=decode_segmentation(annotation["segmentation"],row["height"],row["width"])
        class_id=categories[annotation["category_id"]]
        number=len(staged[annotation["image_id"]])
        path=root/"versions"/archive_hash/row["sha256"]/f"{number:05d}.png"
        save_mask(path,mask)
        staged[annotation["image_id"]].append({"imported_annotation_id":aid,"detection_class_id":class_id,
            "detection_class":names[class_id],"mask":str(path.resolve()),"mask_sha256":sha(path),
            "pixels":int(mask.sum()),"state":"pending_review"})
    imported=[]
    for image_id,row in images.items():
        instances=staged[image_id]
        path=root/(row["sha256"]+".json")
        if path.exists():
            old=read_json(path)
            if old.get("source_archive_sha256")==archive_hash:
                imported.append({"id":row["id"],"instances":len(instances),"resumed":True})
                continue
            history=root/"history"/(row["sha256"]+"."+sha(path)+".json")
            history.parent.mkdir(parents=True,exist_ok=True)
            if not history.exists():
                shutil.copy2(path,history)
        meta={"id":row["id"],"kind":"cvat_instance_correction_import","state":"pending_review",
            "created_at":now(),"image_sha256":row["sha256"],"source_archive":str(archive),
            "source_archive_sha256":archive_hash,"detection_classes":names,"instances":instances,
            "instance_set_sha256":digest([(x["detection_class_id"],x["mask_sha256"]) for x in instances]),
            "human_approved":False,"review":None,"provenance":provenance,
            "note":"An empty annotation set is not a verified negative. Import does not approve image coverage."}
        write_json(path,meta)
        imported.append({"id":row["id"],"instances":len(instances),"resumed":False})
    result={"created_at":now(),"source_archive_sha256":archive_hash,"images":len(imported),
            "instances":sum(r["instances"] for r in imported),"human_approved":0,"records":imported}
    write_json(ctx.reports/"cvat_review/instance_import_report.json",result)
    return result

"""Send assistant drafts to matching CVAT frames after checking for user edits."""
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from pycocotools import mask as coco_masks
from cvat_sdk import models
from cvat_sdk.masks import encode_mask, decode_mask
from cvat_sdk.core.proxies.annotations import AnnotationUpdateAction

from manage import DATASET, REPORTS, read, write, connect, digest_file, semantic_labels


def decode_live(shapes, frame, width, height, label_to_class):
    result = np.full((height,width),255,dtype=np.uint8)
    for shape in sorted((s for s in shapes if s.frame==frame),key=lambda s:s.z_order):
        if shape.type.value != "mask":
            raise ValueError("Frame contains a different shape type; human merge required")
        result[decode_mask(shape.points,image_width=width,image_height=height)] = label_to_class[shape.label_id]
    return result


def imported_baseline(record, stem, width, height, name_to_class):
    matches = [p for p in (REPORTS/"working_annotations").glob(record["batch"]+"_*semantic_coco.zip")
               if digest_file(p)==record["annotation_file_sha256"]]
    if len(matches)!=1:
        raise ValueError("Cannot establish the initially imported mask; refusing to overwrite")
    with zipfile.ZipFile(matches[0]) as archive:
        coco=json.loads(archive.read("annotations/instances_default.json"))
    image_id=next(i["id"] for i in coco["images"] if Path(i["file_name"]).stem==stem)
    categories={c["id"]:name_to_class[c["name"]] for c in coco["categories"]}
    result=np.full((height,width),255,dtype=np.uint8)
    for annotation in coco["annotations"]:
        if annotation["image_id"]==image_id:
            result[coco_masks.decode(annotation["segmentation"])==1]=categories[annotation["category_id"]]
    return result


def sync():
    batches=read(DATASET/"manifests/batches.json")
    batch_for={rid:b["name"] for b in batches for rid in b["ids"]}
    names={label["name"]:i for i,label in enumerate(semantic_labels())}
    result={"updated":[],"already_current":[],"waiting_for_load":[],"needs_merge":[]}
    with connect() as client:
        for meta_path in (DATASET/"annotations/reviewed").glob("*.json"):
            meta=read(meta_path)
            if meta.get("kind")!="assistant_visual_correction":
                continue
            state_path=REPORTS/"tasks"/(batch_for[meta["id"]]+"_semantic.json")
            if not state_path.exists() or read(state_path).get("state")!="ready":
                result["waiting_for_load"].append(meta["id"])
                continue
            record=read(state_path)
            try:
                with Image.open(meta["mask"]) as image:
                    target=np.asarray(image)
                if digest_file(meta["mask"])!=meta["artifacts"][0]["sha256"]:
                    raise ValueError("Assistant draft hash changed")
                task=client.tasks.retrieve(record["task_id"])
                frames=read(REPORTS/"frames"/f"{task.id}.json")
                frame=next(f["frame"] for f in frames if f["sha256"]==meta["image_sha256"])
                label_to_class={label.id:names[label.name] for label in task.get_labels()}
                class_to_label={v:k for k,v in label_to_class.items()}
                annotations=task.get_annotations()
                live=decode_live(annotations.shapes,frame,target.shape[1],target.shape[0],label_to_class)
                if np.array_equal(live,target):
                    result["already_current"].append(meta["id"])
                    continue
                protection_db=REPORTS.parent/'live_review/review.sqlite3'
                if protection_db.exists():
                    with sqlite3.connect(protection_db,timeout=20) as database:
                        if database.execute('SELECT 1 FROM holds WHERE sha=?',(meta['image_sha256'],)).fetchone():
                            raise ValueError('Image is protected for editing; preserve the CVAT frame and merge the assistant draft manually')
                baseline=imported_baseline(record,meta["image_sha256"],target.shape[1],target.shape[0],names)
                if not np.array_equal(live,baseline):
                    prior=meta.get('assistant_correction',{})
                    previous_mask=prior.get('previous_mask')
                    if not previous_mask or digest_file(previous_mask)!=prior.get('previous_mask_sha256'):
                        raise ValueError("CVAT frame changed since import; preserve user changes and merge manually")
                    with Image.open(previous_mask) as image:previous_revision=np.array(image)
                    if not np.array_equal(live,previous_revision):
                        raise ValueError("CVAT frame differs from both import and versioned previous mask; preserve user changes")
                latest=task.get_annotations()
                latest_live=decode_live(latest.shapes,frame,target.shape[1],target.shape[0],label_to_class)
                if not np.array_equal(latest_live,live):
                    raise ValueError('Concurrent CVAT frame change; preserve user changes')
                annotations=latest
                previous=[s.to_dict() for s in annotations.shapes if s.frame==frame]
                version=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                write(REPORTS/"sync_history"/f"{task.id}_{frame}_{version}.json",
                    {"task":task.id,"frame":frame,"previous_shapes":previous,"new_mask_sha256":digest_file(meta["mask"]),
                     "actor_type":"assistant","human_approved":False})
                shape_ids=[s["id"] for s in previous]
                if shape_ids:
                    task.remove_annotations(ids=shape_ids)
                try:
                    shapes=[models.LabeledShapeRequest(type="mask",frame=frame,label_id=class_to_label[int(cid)],
                        points=encode_mask(target==cid),source="auto",occluded=False,z_order=0,attributes=[])
                        for cid in np.unique(target) if cid!=255]
                    task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes),action=AnnotationUpdateAction.CREATE)
                    check=decode_live(task.get_annotations().shapes,frame,target.shape[1],target.shape[0],label_to_class)
                    if not np.array_equal(check,target):
                        raise ValueError("Updated CVAT frame differs from saved correction")
                except Exception:
                    current=[s.id for s in task.get_annotations().shapes if s.frame==frame]
                    if current:
                        task.remove_annotations(ids=current)
                    keys=set(models.LabeledShapeRequest.openapi_types)-{"id"}
                    restore=[models.LabeledShapeRequest(**{k:v for k,v in shape.items() if k in keys}) for shape in previous]
                    task.update_annotations(models.PatchedLabeledDataRequest(shapes=restore),action=AnnotationUpdateAction.CREATE)
                    raise
                record.setdefault("assistant_corrected_frames",[])
                if meta["image_sha256"] not in record["assistant_corrected_frames"]:
                    record["assistant_corrected_frames"].append(meta["image_sha256"])
                record.setdefault("assistant_frame_mask_hashes",{})[meta["image_sha256"]]=digest_file(meta["mask"])
                write(state_path,record)
                result["updated"].append(meta["id"])
                print(f"SYNCED {meta['id']}: task {task.id}, frame {frame}",flush=True)
            except Exception as exc:
                result["needs_merge"].append({"id":meta["id"],"reason":str(exc)})
    write(REPORTS/"assistant_sync.json",result)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if not result["needs_merge"] else 2


if __name__=="__main__":
    raise SystemExit(sync())

"""CVAT Segmentation Mask ZIP interchange with explicit palette/ID translation."""
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
import shutil

import numpy as np
from PIL import Image

from .common import (sha, digest, now, write_json, read_json, load_mask, save_mask,
                     review_valid, load_rgb)


def preferred(ctx, row, reviewed=True, automatic_revisions=True):
    roots = [ctx.dataset/"annotations/reviewed"] if reviewed else []
    if automatic_revisions:
        roots.append(ctx.dataset/"annotations/auto_corrected")
    roots += [ctx.annotation_dir(k) for k in ("fused","semantic","sam")]
    for root in roots:
        p = root/(row["sha256"]+".json")
        if p.exists():
            meta = read_json(p)
            if meta.get("image_sha256") != row["sha256"] or meta.get("taxonomy_sha256") != ctx.taxhash:
                raise ValueError("Stale annotation: " + str(p))
            load_mask(meta["mask"], ctx.classes, (row["width"],row["height"]))
            expected = next((a["sha256"] for a in meta.get("artifacts",[]) if a["path"]==meta["mask"]), None)
            if meta.get('kind')=='automatic_fusion_revision':
                if meta.get('state')!='pending_review' or meta.get('human_approved') is not False:
                    raise ValueError('Automatic revision cannot claim approval')
                expected=meta.get('mask_sha256')
            if not expected or sha(meta["mask"]) != expected:
                raise ValueError("Annotation hash mismatch: " + str(p))
            return meta, p
    return None, None


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf,format="PNG")
    return buf.getvalue()


def export_cvat(ctx, output=None, split=None):
    output = Path(output or ctx.dataset/"cvat/pilot")
    rows = [r for r in ctx.pilot() if not split or r["split"]==split]
    images_zip = output.with_name(output.name+"_images.zip")
    masks_zip = output.with_name(output.name+"_annotations.zip")
    if images_zip.exists() or masks_zip.exists():
        raise ValueError("CVAT package exists; choose a new --output to preserve review provenance")
    output.parent.mkdir(parents=True,exist_ok=True)
    labelmap = "# label:color_rgb:parts:actions\nbackground:0,0,0::\n" + "".join(
        f"{c['name']}:{','.join(map(str,c['color']))}::\n" for c in ctx.classes.values())
    mapping = {"background":255, **{c["name"]:c["id"] for c in ctx.classes.values()}}
    records = []
    with zipfile.ZipFile(images_zip,"w",zipfile.ZIP_STORED) as zi, zipfile.ZipFile(masks_zip,"w",zipfile.ZIP_DEFLATED) as zm:
        zm.writestr("labelmap.txt",labelmap)
        zm.writestr("ImageSets/Segmentation/default.txt","\n".join(r["sha256"] for r in rows)+"\n")
        for row in rows:
            if sha(row["image"]) != row["sha256"]:
                raise ValueError("Image changed")
            zi.write(row["image"],row["sha256"]+Path(row["image"]).suffix.lower())
            meta, path = preferred(ctx,row)
            arr = load_mask(meta["mask"],ctx.classes,(row["width"],row["height"])) if meta else np.full((row["height"],row["width"]),255,dtype=np.uint8)
            rgb = np.zeros((*arr.shape,3),dtype=np.uint8)
            for cid,c in ctx.classes.items():
                rgb[arr==cid]=c["color"]
            zm.writestr("SegmentationClass/"+row["sha256"]+".png",png_bytes(rgb))
            records.append({"id":row["id"],"stem":row["sha256"],"split":row["split"],
                            "image_sha256":row["sha256"],"annotation_metadata":str(path) if path else None,
                            "annotation_sha256":sha(path) if path else None})
    write_json(output.with_name(output.name+"_exchange.json"),{"created_at":now(),"taxonomy_sha256":ctx.taxhash,
                "images_zip_sha256":sha(images_zip),"annotations_zip_sha256":sha(masks_zip),
                "mapping":mapping,"records":records,"unknown_color":[0,0,0]})
    write_json(output.with_name(output.name+"_labels.json"),[
        {"name":c["name"],"color":"#"+"".join(f"{x:02x}" for x in c["color"]),"type":"mask","attributes":[]}
        for c in ctx.classes.values()])
    write_json(output.with_name(output.name+"_review_receipts_TEMPLATE.json"),{"notice":"Fill only AFTER actual human review of exported corrected masks. Never auto-approve.",
        "records":[{"id":r["id"],"reviewer":None,"reviewed_at":None,"coverage_complete":False,
                    "decision":"pending_review","image_sha256":r["sha256"],"source_mask_sha256":None,
                    "taxonomy_sha256":ctx.taxhash} for r in rows]})
    return {"images":len(rows),"images_zip":str(images_zip),"annotations_zip":str(masks_zip)}


def parse_labelmap(text, taxonomy):
    by_name = {c["name"]:c["id"] for c in taxonomy["classes"]}
    by_name["background"] = 255
    result = []
    colors, names = set(), set()
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith("#"):
            continue
        parts=line.split(":")
        if len(parts)<2 or parts[0] not in by_name:
            raise ValueError("Unknown or malformed CVAT label: "+line)
        color=tuple(int(x) for x in parts[1].split(","))
        if len(color)!=3 or min(color)<0 or max(color)>255 or color in colors or parts[0] in names:
            raise ValueError("Invalid/ambiguous CVAT palette")
        colors.add(color); names.add(parts[0])
        result.append({"name":parts[0],"color":color,"id":by_name[parts[0]]})
    if not result:
        raise ValueError("CVAT labelmap is required")
    return result


def decode_cvat(data, palette):
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.format != "PNG":
            raise ValueError("CVAT masks must be PNG")
        raw=np.array(image)
        if image.mode=="P":
            rgb=np.array(image.convert("RGB"))
        elif image.mode=="RGB":
            rgb=raw
        elif image.mode=="L":
            # Grayscale CVAT values are LABELMAP indices, not MagicVision IDs.
            result=np.full(raw.shape,255,dtype=np.uint8)
            if set(np.unique(raw).tolist())-set(range(len(palette))):
                raise ValueError("Unknown CVAT palette index")
            for i,label in enumerate(palette):
                result[raw==i]=label["id"]
            return result
        else:
            raise ValueError("Unsupported CVAT mask mode")
    result=np.full(rgb.shape[:2],255,dtype=np.uint8)
    matched=np.zeros(result.shape,dtype=bool)
    for label in palette:
        region=np.all(rgb==label["color"],axis=2)
        result[region]=label["id"]; matched|=region
    if not matched.all():
        raise ValueError("Unknown RGB color in CVAT mask; explicit label mapping required")
    return result


def import_cvat(ctx, archive, reviews=None):
    archive=Path(archive)
    archive_hash=sha(archive)
    receipts = read_json(reviews).get("records",[]) if reviews else []
    if len({r["id"] for r in receipts}) != len(receipts):
        raise ValueError("Duplicate review receipt IDs")
    receipts={r["id"]:r for r in receipts}
    rows={r["sha256"]:r for r in ctx.pilot()}
    dest=ctx.dataset/"annotations/reviewed"
    dest.mkdir(parents=True,exist_ok=True)
    imported=[]
    staged=[]
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names):
            raise ValueError("Unsafe or duplicate ZIP members")
        labelmaps=[n for n in names if PurePosixPath(n).name=="labelmap.txt"]
        if len(labelmaps)!=1:
            raise ValueError("Exactly one explicit labelmap.txt required")
        palette=parse_labelmap(z.read(labelmaps[0]).decode("utf-8-sig"),ctx.taxonomy)
        seen=set()
        for member in names:
            p=PurePosixPath(member)
            if "SegmentationClass" not in p.parts or p.suffix.lower()!=".png":
                continue
            if p.stem not in rows or p.stem in seen:
                raise ValueError("Unknown/repeated image stem in CVAT: "+p.stem)
            seen.add(p.stem)
            row=rows[p.stem]
            data=z.read(member)
            source_hash=__import__("hashlib").sha256(data).hexdigest()
            arr=decode_cvat(data,palette)
            if arr.shape!=(row["height"],row["width"]):
                raise ValueError("CVAT dimensions differ")
            if sha(row["image"])!=row["sha256"]:
                raise ValueError("Image changed since pilot selection")
            receipt=receipts.get(row["id"])
            if receipt:
                if not (receipt.get("reviewer") and receipt.get("reviewed_at") and receipt.get("coverage_complete") is True
                        and receipt.get("decision") in {"reviewed","approved","needs_correction","rejected"}
                        and receipt.get("source_mask_sha256")==source_hash and receipt.get("image_sha256")==row["sha256"]
                        and receipt.get("taxonomy_sha256")==ctx.taxhash):
                    raise ValueError("Incomplete/stale human review receipt: "+row["id"])
                __import__("datetime").datetime.fromisoformat(receipt["reviewed_at"].replace("Z","+00:00"))
            # Immutable mask versions allow corrections and later review decisions
            # while preserving every earlier imported PNG and receipt.
            final=dest/"versions"/source_hash/(p.stem+".png")
            meta_path=dest/(p.stem+".json")
            if meta_path.exists():
                old=read_json(meta_path)
                if old.get("source_mask_sha256")==source_hash and old.get("review_source")==receipt:
                    imported.append({"id":row["id"],"state":old["state"],"resumed":True}); continue
            staged.append((row,arr,receipt,final,meta_path,source_hash,member))
    # Validate the entire archive before committing any annotations.
    for row,arr,receipt,final,meta_path,source_hash,member in staged:
        if meta_path.exists():
            history=dest/"history"/(meta_path.stem+"."+sha(meta_path)+".json")
            history.parent.mkdir(parents=True,exist_ok=True)
            if not history.exists():shutil.copy2(meta_path,history)
        save_mask(final,arr)
        review={**receipt,"mask_sha256":sha(final)} if receipt else None
        meta={"id":row["id"],"kind":"manual_cvat_import","state":receipt["decision"] if receipt else "pending_review",
              "image_sha256":row["sha256"],"taxonomy_sha256":ctx.taxhash,"mask":str(final),
              "source_archive":str(archive.resolve()),"source_archive_sha256":archive_hash,"source_member":member,
              "source_mask_sha256":source_hash,"review":review,"review_source":receipt,"created_at":now(),
              "artifacts":[{"path":str(final),"sha256":sha(final)}]}
        write_json(meta_path,meta)
        imported.append({"id":row["id"],"state":meta["state"]})
    write_json(ctx.reports/"cvat_import_report.json",{"archive":str(archive),"records":imported,"created_at":now()})
    return {"imported":len(imported),"approved":sum(r["state"]=="approved" for r in imported)}

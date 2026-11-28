"""Local semantic/SAM adapters and conservative fusion; never approves outputs."""
from pathlib import Path
import importlib.metadata
import traceback

import numpy as np
import yaml

from .common import (sha, digest, now, read_json, write_json, load_rgb, save_mask,
                     load_mask, read_boxes, xyxy, VERSION)


def mapped_mask(raw, names, taxonomy, mapping="cityscapes_train_names"):
    result = np.full(raw.shape, 255, dtype=np.uint8)
    if mapping == "cityscapes_train_names":
        labels = {n: c["id"] for c in taxonomy["classes"] for n in c.get("cityscapes", [])}
        # Name-based mapping avoids raw labelId/trainId confusion.
        expected = {"road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
                    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"}
        if set(names.values()) != expected:
            raise ValueError("Checkpoint taxonomy is not the verified 19-class Cityscapes taxonomy")
        for src, name in names.items():
            if name in labels:
                result[raw == int(src)] = labels[name]
    elif mapping == "ade20k_zero_based":
        if len(names) != 150:
            raise ValueError("Expected 150 ADE20K channels")
        for c in taxonomy["classes"]:
            # Floor requires indoor context; never infer this context from ADE floor alone.
            if c["name"] == "indoor_floor":
                continue
            for src in c.get("ade20k_zero_based", []):
                result[raw == src] = c["id"]
    else:
        raise ValueError("Unknown explicit mapping")
    return result


def signature(ctx, row, kind, cfg):
    return digest({"image": row["sha256"], "label": row["label_sha256"] if kind=="sam" else None,
                   "taxonomy": ctx.taxhash, "kind": kind, "config": cfg, "version": VERSION,
                   "implementation": sha(Path(__file__))})


def completed(meta_path, sig):
    if not meta_path.exists():
        return False
    m = read_json(meta_path)
    if m.get("signature") != sig:
        raise ValueError("Existing artifact has different inputs/configuration; select a new dataset version")
    for artifact in m.get("artifacts", []):
        if not Path(artifact["path"]).is_file() or sha(artifact["path"]) != artifact["sha256"]:
            return False
    return bool(m.get("artifacts"))


def propose(ctx, kind="semantic", split=None, limit=None, backend=None):
    cfg = dict(ctx.cfg["sam" if kind=="sam" else "semantic"])
    checkpoint = ctx.path(cfg["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Local checkpoint unavailable: {checkpoint}. Run fetch-models first.")
    cfg.update(checkpoint_sha256=sha(checkpoint), ultralytics=importlib.metadata.version("ultralytics"))
    rows = [r for r in ctx.pilot() if not split or r["split"]==split]
    if limit is not None:
        rows = rows[:limit]
    names = yaml.safe_load((ctx.source/"data.yaml").read_text(encoding="utf-8"))["names"]
    if backend is None:
        if kind == "sam":
            from ultralytics import SAM
            backend = SAM(str(checkpoint))
        elif cfg.get("backend", "ultralytics") == "segformer":
            return propose_segformer(ctx, rows, cfg)
        else:
            from ultralytics import YOLO
            backend = YOLO(str(checkpoint), task="semantic")
            if backend.task != "semantic":
                raise ValueError("Expected semantic model, not detection/instance segmentation")
    out = ctx.annotation_dir(kind)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"generated": 0, "resumed": 0, "errors": []}
    for i, row in enumerate(rows, 1):
        rid = row["sha256"]
        meta_path = out/(rid+".json")
        sig = signature(ctx, row, kind, cfg)
        try:
            if completed(meta_path, sig):
                counts["resumed"] += 1
                continue
            if sha(row["image"]) != row["sha256"]:
                raise ValueError("Image changed since audit")
            image = load_rgb(row["image"])
            artifacts = []
            def record(p):
                artifacts.append({"path": str(p.resolve()), "sha256": sha(p)})
            meta = {"id": row["id"], "image_sha256": row["sha256"], "state": "pending_review",
                    "created_at": now(), "tool_version": VERSION, "signature": sig,
                    "taxonomy_sha256": ctx.taxhash, "kind": kind, "model_config": cfg,
                    "width": image.width, "height": image.height, "artifacts": artifacts,
                    "human_review": None, "confidence": None}
            if kind == "semantic":
                results = backend.predict(source=image, imgsz=cfg["imgsz"], device=cfg["device"],
                                          verbose=False, save=False)
                result = results[0]
                raw = result.semantic_mask.data.cpu().numpy().astype(np.uint8)
                if raw.shape != (image.height, image.width):
                    raise ValueError("Semantic output must match original resolution")
                mapping_names = {int(k):v for k,v in result.names.items()}
                mapped = mapped_mask(raw, mapping_names, ctx.taxonomy, cfg.get("mapping", "cityscapes_train_names"))
                rawpath, maskpath = out/(rid+".raw.png"), out/(rid+".png")
                save_mask(rawpath, raw)
                save_mask(maskpath, mapped)
                record(rawpath); record(maskpath)
                meta.update(mask=str(maskpath.resolve()), raw_mask=str(rawpath.resolve()),
                            model_names=mapping_names, mapping=cfg.get("mapping"),
                            unmapped_policy="255; no synthetic background", preprocessing="Ultralytics PIL RGB letterbox /255")
            else:
                if sha(row["label"]) != row["label_sha256"]:
                    raise ValueError("Detection labels changed")
                boxes = read_boxes(row["label"], len(names))
                instances = []
                # Single-box calls keep explicit source-index correspondence; never rely on reordered NMS output.
                for j, box in enumerate(boxes):
                    prompt = xyxy(box, image.width, image.height)
                    result = backend.predict(source=image, bboxes=[prompt], imgsz=cfg["imgsz"],
                                             device=cfg["device"], verbose=False, save=False)[0]
                    if result.masks is None or len(result.masks.data) != 1:
                        raise ValueError(f"SAM returned no unique proposal for object {j}")
                    binary = result.masks.data[0].cpu().numpy()
                    if binary.shape != (image.height, image.width):
                        binary = np.asarray(__import__("PIL.Image", fromlist=["Image"]).fromarray(binary.astype(np.uint8)).resize(image.size, resample=0))
                    binary = (binary > .5).astype(np.uint8)
                    path = out/rid/f"{j:04d}.png"
                    save_mask(path, binary)
                    record(path)
                    name = names[box[0]]
                    instances.append({"source_box_index": j, "detection_class_id": box[0], "detection_class": name,
                                      "source_yolo_box": box, "prompt_xyxy": prompt, "mask": str(path.resolve()),
                                      "mask_sha256": sha(path), "semantic_id": ctx.taxonomy["sam_detection_mapping"].get(name, 255),
                                      "state": "pending_review"})
                # Explicit conversion: instances -> semantic proposal; incompatible overlaps stay ignored.
                mapped = np.full((image.height, image.width), 255, dtype=np.uint8)
                conflict = np.zeros(mapped.shape, dtype=bool)
                for instance in instances:
                    c = instance["semantic_id"]
                    if c == 255:
                        continue
                    region = load_mask(instance["mask"], {0,1}, image.size) == 1
                    conflict |= region & (mapped != 255) & (mapped != c)
                    mapped[region & ~conflict] = c
                    mapped[conflict] = 255
                maskpath = out/(rid+".png")
                save_mask(maskpath, mapped); record(maskpath)
                meta.update(mask=str(maskpath.resolve()), instances=instances, label_sha256=row["label_sha256"],
                            overlap_conflict_pixels=int(conflict.sum()), labels_are_detection_prompts=True)
            write_json(meta_path, meta)  # Commit marker only after all outputs succeed.
            counts["generated"] += 1
        except Exception as exc:
            counts["errors"].append({"id": row["id"], "error": str(exc)})
            print(f"{kind}: ERROR {row['id']}: {exc}", flush=True)
        if i % 10 == 0:
            print(f"{kind}: {i}/{len(rows)}", flush=True)
            write_json(ctx.reports/(kind+"_generation.json"), {**counts, "updated_at": now(), "config": cfg})
    write_json(ctx.reports/(kind+"_generation.json"), {**counts, "updated_at": now(), "config": cfg})
    return counts


def propose_segformer(ctx, rows, cfg):
    """Optional offline HF snapshot adapter; dependencies deliberately separate."""
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    checkpoint = ctx.path(cfg["checkpoint"])
    processor = AutoImageProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(str(checkpoint), local_files_only=True).eval()
    device = "cpu" if cfg["device"]=="cpu" else "cuda:"+str(cfg["device"])
    model.to(device)
    out = ctx.annotation_dir("semantic")
    out.mkdir(parents=True, exist_ok=True)
    generated, resumed = 0, 0
    for row in rows:
        sig = signature(ctx, row, "semantic", cfg)
        meta_path = out/(row["sha256"]+".json")
        if completed(meta_path, sig):
            resumed += 1; continue
        image = load_rgb(row["image"])
        if sha(row["image"]) != row["sha256"]:
            raise ValueError("Image changed")
        with torch.inference_mode():
            logits = model(**processor(images=image, return_tensors="pt").to(device)).logits
            raw = torch.nn.functional.interpolate(logits, size=(image.height,image.width), mode="bilinear", align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)
        mapped = mapped_mask(raw, model.config.id2label, ctx.taxonomy, "ade20k_zero_based")
        rawpath, maskpath = out/(row["sha256"]+".raw.png"), out/(row["sha256"]+".png")
        save_mask(rawpath,raw); save_mask(maskpath,mapped)
        write_json(meta_path, {"id":row["id"], "signature":sig, "state":"pending_review", "kind":"semantic",
                              "created_at":now(), "image_sha256":row["sha256"], "taxonomy_sha256":ctx.taxhash,
                              "mask":str(maskpath), "model_config":cfg, "model_names":model.config.id2label,
                              "artifacts":[{"path":str(p),"sha256":sha(p)} for p in (rawpath,maskpath)]})
        generated += 1
    return {"generated":generated,"resumed":resumed}


def fuse_arrays(semantic, sam):
    conflict = (semantic != 255) & (sam != 255) & (semantic != sam)
    result = semantic.copy()
    result[(semantic==255) & (sam!=255)] = sam[(semantic==255) & (sam!=255)]
    result[conflict] = 255
    provenance = np.zeros(result.shape, dtype=np.uint8)
    provenance[(semantic!=255) & (sam==255)] = 1
    provenance[(semantic==255) & (sam!=255)] = 2
    provenance[(semantic==sam) & (semantic!=255)] = 3
    provenance[conflict] = 4
    return result, conflict, provenance


def fuse(ctx):
    out = ctx.annotation_dir("fused")
    out.mkdir(parents=True, exist_ok=True)
    generated, pending, conflicts = 0, 0, 0
    for row in ctx.pilot():
        inputs = []
        arrays = []
        for kind in ("semantic", "sam"):
            p = ctx.annotation_dir(kind)/(row["sha256"]+".json")
            if p.exists():
                meta = read_json(p)
                if meta["image_sha256"] != row["sha256"] or meta["taxonomy_sha256"] != ctx.taxhash:
                    raise ValueError("Stale fusion input")
                if not completed(p, meta["signature"]):
                    raise ValueError("Fusion input artifacts changed")
                inputs.append({"kind":kind,"metadata":str(p),"sha256":sha(p)})
                arrays.append(load_mask(meta["mask"], ctx.classes, (row["width"],row["height"])))
            else:
                arrays.append(np.full((row["height"],row["width"]),255,dtype=np.uint8))
        if not inputs:
            pending += 1; continue
        sig = digest({"inputs":inputs,"taxonomy":ctx.taxhash,"implementation":sha(Path(__file__))})
        m = out/(row["sha256"]+".json")
        if completed(m,sig):
            continue
        result, conflict, provenance = fuse_arrays(*arrays)
        maskpath = out/(row["sha256"]+".png")
        cpath, ppath = out/(row["sha256"]+".conflicts.png"), out/(row["sha256"]+".provenance.png")
        save_mask(maskpath,result); save_mask(cpath,conflict.astype(np.uint8)); save_mask(ppath,provenance)
        write_json(m, {"id":row["id"], "image_sha256":row["sha256"], "taxonomy_sha256":ctx.taxhash,
                       "signature":sig,"kind":"fused","created_at":now(),"state":"pending_review",
                       "mask":str(maskpath),"inputs":inputs,"conflict_pixels":int(conflict.sum()),
                       "policy":"incompatible known labels -> 255; originals preserved; no box rasterization",
                       "provenance_legend":{"0":"unknown","1":"semantic","2":"sam","3":"agreement","4":"conflict"},
                       "artifacts":[{"path":str(p),"sha256":sha(p)} for p in (maskpath,cpath,ppath)]})
        generated += 1; conflicts += int(conflict.sum())
    return {"generated":generated,"without_proposals":pending,"conflict_pixels":conflicts}

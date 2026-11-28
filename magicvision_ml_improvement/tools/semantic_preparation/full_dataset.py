"""Full, resumable semantic and instance proposals; retains every source image.

python -m tools.semantic_preparation.full_dataset prepare|run|status
Automatic masks never acquire human approval. The pilot is not modified.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import importlib.metadata
import inspect as inspect_module
from html import escape
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
from PIL import Image
import yaml

from .common import (Context, ROOT, SPLITS, check_rows, digest, load_mask, load_rgb,
                     now, read_boxes, read_json, read_rows, save_mask, sha,
                     write_json, write_rows, xyxy)
from .audit_dataset import inspect
from .generate_pseudomasks import completed, fuse, mapped_mask
from .import_cvat_annotations import export_cvat, preferred


class FullContext(Context):
    def pilot(self):
        """Compatibility with existing mask/review tools, with a full manifest."""
        rows = read_rows(self.dataset / self.cfg["selection_manifest"])
        check_rows(rows)
        return rows


class BatchContext:
    def __init__(self, ctx, rows):
        self.ctx, self.rows = ctx, rows

    def __getattr__(self, key):
        return getattr(self.ctx, key)

    def pilot(self):
        return self.rows


def prepare(ctx):
    ctx.initialize()
    original = read_rows(ctx.source / "manifest.jsonl")
    check_rows(original)
    source_hash = sha(ctx.source / "manifest.jsonl")
    inventory_path = ctx.path(ctx.cfg["audit_inventory"])
    inventory = {r["id"]: r for r in read_rows(inventory_path)}
    names = yaml.safe_load((ctx.source / "data.yaml").read_text(encoding="utf-8"))["names"]
    rows = []
    for i, raw in enumerate(original, 1):
        old = inventory.get(raw["id"])
        stats = {k: [Path(raw[k]).stat().st_size, Path(raw[k]).stat().st_mtime_ns]
                 if Path(raw[k]).is_file() else None for k in ("image", "label")}
        if (old and not old["errors"] and old["sha256"] == raw["sha256"]
                and old.get("audit_fingerprint") == stats
                and old["label_sha256"] == raw["input_label_sha256"]):
            audited = old
        else:
            audited = inspect(raw, names)
        if audited["errors"]:
            raise ValueError(f"Source needs correction: {raw['id']}: {audited['errors']}")
        rows.append({**audited, "source_metadata": raw,
                     "source_manifest_sha256": source_hash,
                     "taxonomy_sha256": ctx.taxhash,
                     "semantic_state": "pending_review", "selection_scope": "all_source_images"})
        if i % 2000 == 0:
            print(f"prepare: {i}/{len(original)}", flush=True)
    dest = ctx.dataset / ctx.cfg["selection_manifest"]
    if dest.exists() and digest(read_rows(dest)) != digest(rows):
        raise ValueError("Full manifest already exists with different inputs; use a new dataset version")
    write_rows(dest, rows)
    batches = []
    batch_size = ctx.cfg.get("batch_images", 250)
    for split in SPLITS:
        split_rows = [r for r in rows if r["split"] == split]
        for start in range(0, len(split_rows), batch_size):
            part = split_rows[start:start + batch_size]
            batches.append({"name": f"{split}_{start // batch_size + 1:04d}", "split": split,
                            "images": len(part), "ids": [r["id"] for r in part]})
    write_json(ctx.dataset / "manifests/batches.json", batches)
    report = {"created_at": now(), "source_manifest_sha256": source_hash,
              "taxonomy_sha256": ctx.taxhash, "images": len(rows),
              "boxes": sum(r["objects"] for r in rows),
              "splits": dict(Counter(r["split"] for r in rows)),
              "batches": len(batches), "sampled": False, "excluded": 0,
              "semantic_classes": [c["name"] for c in ctx.classes.values()],
              "instance_classes": list(names.values()), "training_started": False,
              "warnings": dict(Counter(w for r in rows for w in r["warnings"])),
              "limitation": "Automatic semantic/instance proposals require correction; missing objects in source boxes are not discovered by SAM."}
    write_json(ctx.reports / "preparation.json", report)
    (ctx.dataset / "README.md").write_text(
        "# Segmentación del conjunto completo\n\n"
        f"{len(rows)} imágenes, {report['boxes']} cajas. No se muestreó ni se cambiaron los splits.\n\n"
        "Las imágenes originales se referencian desde manifests/full_manifest.jsonl.\n"
        "annotations/auto/semantic: mapas de superficies; sam: máscaras binarias por objeto; fused: mapas combinados.\n"
        "Todas las máscaras automáticas son propuestas pendientes de revisión.\n"
        "cvat/: paquetes por split/lote, con imágenes compartidas para las dos tareas.\n"
        "El COCO de instancias conserva las 22 clases. Los mapas semánticos usan las 11 clases de la taxonomía candidata.\n"
        "255 significa desconocido; indoor_floor y ramp requieren revisión específica.\n\n"
        "Para reanudar: ejecutar SEGMENTAR_TODA_LA_DATA.cmd desde la raíz de Tesis.\n"
        "Para detener al terminar la imagen actual: crear un archivo STOP en reports/segmentation_full/.\n",
        encoding="utf-8")
    return report


def model_config(ctx, kind):
    cfg = dict(ctx.cfg[kind])
    cfg.update(checkpoint_sha256=sha(ctx.path(cfg["checkpoint"])),
               ultralytics=importlib.metadata.version("ultralytics"))
    if kind == "sam" and cfg.get("precision") == "mixed_fp16":
        cfg["precision_implementation"] = digest(inspect_module.getsource(AutocastSam))
    return cfg


def proposal_signature(ctx, row, kind, cfg):
    implementation = [semantic_proposal, mapped_mask] if kind == "semantic" else [instance_proposal, CachedSam]
    return digest({"image": row["sha256"], "label": row["label_sha256"] if kind == "sam" else None,
                   "taxonomy": ctx.taxhash, "kind": kind, "config": cfg,
                   "implementation": digest([inspect_module.getsource(f) for f in implementation])})


def metadata(ctx, row, kind, sig, cfg):
    return {"id": row["id"], "image_sha256": row["sha256"], "signature": sig,
            "taxonomy_sha256": ctx.taxhash, "kind": kind, "created_at": now(),
            "state": "pending_review", "human_review": None, "model_config": cfg,
            "width": row["width"], "height": row["height"], "artifacts": []}


def record(meta, path):
    meta["artifacts"].append({"path": str(Path(path).resolve()), "sha256": sha(path)})


def semantic_proposal(ctx, row, image, cfg, backend):
    out = ctx.annotation_dir("semantic")
    out.mkdir(parents=True, exist_ok=True)
    path = out / (row["sha256"] + ".json")
    sig = proposal_signature(ctx, row, "semantic", cfg)
    if completed(path, sig):
        return read_json(path), True
    result = backend.predict(source=image, imgsz=cfg["imgsz"], device=cfg["device"],
                             verbose=False, save=False)[0]
    raw = result.semantic_mask.data.cpu().numpy().astype(np.uint8)
    if raw.shape != (image.height, image.width):
        raise ValueError("Semantic mask dimensions differ from source")
    names = {int(k): v for k, v in result.names.items()}
    mapped = mapped_mask(raw, names, ctx.taxonomy, cfg["mapping"])
    raw_path, mask_path = out / (row["sha256"] + ".raw.png"), out / (row["sha256"] + ".png")
    save_mask(raw_path, raw)
    save_mask(mask_path, mapped)
    meta = metadata(ctx, row, "semantic", sig, cfg)
    meta.update(mask=str(mask_path.resolve()), raw_mask=str(raw_path.resolve()), model_names=names,
                mapping=cfg["mapping"], unmapped_policy="255; never synthetic background")
    for p in (raw_path, mask_path):
        record(meta, p)
    write_json(path, meta)
    return meta, False


class CachedSam:
    """Cache image embeddings while keeping explicit one-box/one-instance correspondence."""
    def __init__(self, ctx, cfg):
        from ultralytics.models.sam.predict import Predictor
        self.predictor = Predictor(overrides={"model": str(ctx.path(cfg["checkpoint"])),
            "task": "segment", "mode": "predict", "imgsz": cfg["imgsz"],
            "device": cfg["device"], "conf": 0.0, "save": False, "verbose": False})

    def set_image(self, image):
        self.image = np.ascontiguousarray(np.asarray(image)[..., ::-1])
        self.predictor.reset_image()
        self.predictor.set_image(self.image)

    def mask(self, prompt):
        result = self.predictor(source=self.image, bboxes=[prompt])[0]
        if result.masks is None or len(result.masks.data) != 1:
            raise ValueError("SAM returned no unique mask for this source box")
        binary = result.masks.data[0].cpu().numpy().astype(np.uint8)
        if not binary.any():
            raise ValueError("SAM returned an empty mask")
        return binary, float(result.boxes.conf[0].cpu())

    def reset(self):
        self.predictor.reset_image()
        self.image = None


def instance_proposal(ctx, row, image, cfg, backend, names, retry_failures=False):
    out = ctx.annotation_dir("sam")
    out.mkdir(parents=True, exist_ok=True)
    path = out / (row["sha256"] + ".json")
    sig = proposal_signature(ctx, row, "sam", cfg)
    if completed(path, sig):
        old = read_json(path)
        if not retry_failures or not old.get("instance_errors"):
            return old, True
    boxes = read_boxes(row["label"], len(names))
    meta = metadata(ctx, row, "sam", sig, cfg)
    instances, errors = [], []
    mapped = np.full((image.height, image.width), 255, dtype=np.uint8)
    conflict = np.zeros(mapped.shape, dtype=bool)
    backend.set_image(image)
    try:
        for j, box in enumerate(boxes):
            prompt = xyxy(box, image.width, image.height)
            try:
                binary, score = backend.mask(prompt)
                if binary.shape != mapped.shape:
                    raise ValueError("SAM mask dimensions differ from source")
                p = out / row["sha256"] / f"{j:04d}.png"
                save_mask(p, binary)
                record(meta, p)
                name = names[box[0]]
                semantic_id = ctx.taxonomy["sam_detection_mapping"].get(name, 255)
                instances.append({"source_box_index": j, "detection_class_id": box[0],
                    "detection_class": name, "source_yolo_box": box, "prompt_xyxy": prompt,
                    "mask": str(p.resolve()), "mask_sha256": sha(p), "sam_quality_score": score,
                    "semantic_id": semantic_id, "state": "pending_review"})
                if semantic_id != 255:
                    region = binary == 1
                    conflict |= region & (mapped != 255) & (mapped != semantic_id)
                    mapped[region & ~conflict] = semantic_id
                    mapped[conflict] = 255
            except Exception as exc:
                if "out of memory" in str(exc).lower():
                    import torch
                    torch.cuda.empty_cache()
                errors.append({"source_box_index": j, "class_id": box[0], "error": str(exc)})
    finally:
        backend.reset()
    mask_path = out / (row["sha256"] + ".png")
    save_mask(mask_path, mapped)
    record(meta, mask_path)
    meta.update(mask=str(mask_path.resolve()), instances=instances, instance_errors=errors,
                source_boxes=len(boxes), label_sha256=row["label_sha256"],
                overlap_conflict_pixels=int(conflict.sum()), labels_are_detection_prompts=True,
                preprocessing="Raw encoded image coordinates; one SAM embedding per image; one prompt per box")
    write_json(path, meta)
    return meta, False


def coco_rle(mask):
    """COCO's own lossless RLE encoder preserves holes and disconnected parts."""
    from pycocotools import mask as mask_utils
    encoded = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}


def export_batch(ctx, rows, name, names):
    """CVAT semantic mask ZIP plus COCO instance RLE; both reference one image ZIP."""
    output = ctx.dataset / "cvat" / name
    exchange_path = output.with_name(output.name + "_exchange.json")
    if exchange_path.exists():
        exchange = read_json(exchange_path)
        if (exchange["taxonomy_sha256"] != ctx.taxhash
                or [r["id"] for r in exchange["records"]] != [r["id"] for r in rows]):
            raise ValueError("Existing CVAT package differs from manifest")
        for suffix, key in (("_images.zip", "images_zip_sha256"),
                            ("_annotations.zip", "annotations_zip_sha256")):
            if sha(output.with_name(output.name + suffix)) != exchange[key]:
                raise ValueError("Existing CVAT package hash differs from exchange metadata")
    else:
        # Build outside the published files and publish the exchange marker last.
        staging = ctx.dataset / "cvat" / ".building" / name
        staging.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("_images.zip", "_annotations.zip", "_exchange.json", "_labels.json",
                       "_review_receipts_TEMPLATE.json"):
            staging.with_name(staging.name + suffix).unlink(missing_ok=True)
        export_cvat(BatchContext(ctx, rows), staging)
        for suffix in ("_images.zip", "_annotations.zip", "_labels.json",
                       "_review_receipts_TEMPLATE.json", "_exchange.json"):
            os.replace(staging.with_name(staging.name + suffix), output.with_name(output.name + suffix))
    instance_zip = output.with_name(output.name + "_instances_coco.zip")
    if instance_zip.exists():
        with zipfile.ZipFile(instance_zip) as z:
            manifest = json.loads(z.read("proposal_metadata.json"))
        input_signatures = [read_json(ctx.annotation_dir("sam") / (r["sha256"] + ".json"))["signature"]
                            for r in rows]
        if (manifest["taxonomy_sha256"] != ctx.taxhash
                or manifest["input_signatures"] != input_signatures
                or manifest["images"] != [r["sha256"] for r in rows]):
            raise ValueError("Existing instance package differs from manifest")
        return
    coco = {"info": {"description": "Unreviewed SAM proposals for manual correction", "date_created": now()},
            "licenses": [], "images": [], "annotations": [],
            "categories": [{"id": cid + 1, "name": n, "supercategory": "object"} for cid, n in names.items()]}
    failures = []
    for image_id, row in enumerate(rows, 1):
        coco["images"].append({"id": image_id, "file_name": row["sha256"] + Path(row["image"]).suffix.lower(),
                               "width": row["width"], "height": row["height"]})
        meta = read_json(ctx.annotation_dir("sam") / (row["sha256"] + ".json"))
        failures.extend({"image_sha256": row["sha256"], **e} for e in meta.get("instance_errors", []))
        for instance in meta["instances"]:
            mask = load_mask(instance["mask"], {0, 1}, (row["width"], row["height"]))
            yy, xx = np.nonzero(mask)
            if not len(xx):
                raise ValueError("Cannot export an empty instance")
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": image_id,
                "category_id": instance["detection_class_id"] + 1, "segmentation": coco_rle(mask),
                "area": int(mask.sum()), "bbox": [int(xx.min()), int(yy.min()),
                    int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)], "iscrowd": 0})
    temporary = instance_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("annotations/instances_default.json", json.dumps(coco, ensure_ascii=False))
        z.writestr("proposal_metadata.json", json.dumps({"state": "pending_review", "human_approved": False,
            "taxonomy_sha256": ctx.taxhash, "images": [r["sha256"] for r in rows],
            "input_signatures": [read_json(ctx.annotation_dir("sam") / (r["sha256"] + ".json"))["signature"] for r in rows],
            "instance_errors": failures, "source": "SAM box-prompted; missing boxes require manual annotation"}))
    os.replace(temporary, instance_zip)


@contextmanager
def process_lock(ctx):
    lock = ctx.reports / "run.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"Run lock exists: {lock}. Check its PID before removing a stale lock.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "started_at": now()}, f)
        yield
    finally:
        lock.unlink(missing_ok=True)


def progress_page(ctx, progress):
    done, total = progress["processed_images"], progress["total_images"]
    percent = done / total * 100 if total else 0
    remaining = progress.get("estimated_remaining_seconds")
    eta = f"{remaining / 3600:.1f} horas" if remaining is not None else "Calculando"
    html = f'''<!doctype html><html lang="es"><meta charset="utf-8">
<meta http-equiv="refresh" content="15"><title>Segmentación completa MagicVision</title>
<style>body{{font:18px system-ui;max-width:900px;margin:60px auto;padding:20px;background:#101927;color:#eaf2ff}}
progress{{width:100%;height:32px}}a{{color:#8acbff}}table{{width:100%;border-collapse:collapse}}td{{padding:12px;border-bottom:1px solid #344157}}</style>
<h1>Segmentación de toda la data</h1><p>Estado: <b>{escape(progress['state'])}</b>. Actualizado: {escape(progress['updated_at'])} UTC.</p>
<progress value="{done}" max="{total}"></progress><p>{done:,} / {total:,} imágenes ({percent:.2f} %).</p>
<table><tr><td>Máscaras de objetos generadas</td><td>{progress['generated_instances']:,}</td></tr>
<tr><td>Cajas sin máscara válida</td><td>{progress['instance_failures']:,}</td></tr>
<tr><td>Imágenes con error</td><td>{len(progress['image_failures']):,}</td></tr>
<tr><td>Lotes CVAT exportados</td><td>{progress['exported_batches']}</td></tr>
<tr><td>Tiempo restante estimado</td><td>{eta}</td></tr></table>
<p>La estimación cambia según el tamaño y el número de objetos de cada imagen. Las máscaras son propuestas pendientes de revisión.</p>
<p><a href="../../datasets/magicvision_segmentation_full_v1/cvat/">Abrir lotes para CVAT</a> · <a href="progress.json">Ver registro detallado</a></p>
<p>Para detener al terminar la imagen actual, crear el archivo STOP en esta carpeta. Para reanudar, ejecutar SEGMENTAR_TODA_LA_DATA.cmd.</p>
</html>'''
    path = ctx.reports / "PROGRESO.html"
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, path)


def publish_progress(ctx, progress):
    """An open Windows viewer must never stop mask generation."""
    saved = True
    for label, operation in (
        ("JSON", lambda: write_json(ctx.reports / "progress.json", progress)),
        ("HTML", lambda: progress_page(ctx, progress)),
    ):
        try:
            operation()
        except OSError as exc:
            saved = False
            print(f"PROGRESS WARNING ({label}): {exc}; segmentation continues", flush=True)
    return saved


class AutocastSam(CachedSam):
    """Mixed precision for new proposals, recorded in each proposal's model config."""
    def set_image(self, image):
        import torch
        with torch.autocast("cuda", dtype=torch.float16):
            super().set_image(image)

    def mask(self, prompt):
        import torch
        with torch.autocast("cuda", dtype=torch.float16):
            return super().mask(prompt)


def existing_sam_config(ctx, row, requested):
    """Keep the recorded precision of already generated masks when resuming."""
    path = ctx.annotation_dir("sam") / (row["sha256"] + ".json")
    if not path.exists():
        return requested
    stored = read_json(path)["model_config"]
    precision_keys = {"precision", "precision_implementation"}
    if {k:v for k,v in stored.items() if k not in precision_keys} != {k:v for k,v in requested.items() if k not in precision_keys}:
        raise ValueError("Existing SAM checkpoint/settings differ from requested run")
    return stored


def run(ctx, limit=None, export=True, retry_failures=False):
    import torch
    from ultralytics import YOLO
    rows = ctx.pilot()
    if limit:
        rows = rows[:limit]
    batches = read_json(ctx.dataset / "manifests/batches.json")
    batch_for_last = {b["ids"][-1]: b for b in batches}
    by_id = {r["id"]: r for r in rows}
    names = yaml.safe_load((ctx.source / "data.yaml").read_text(encoding="utf-8"))["names"]
    semantic_cfg, sam_cfg = model_config(ctx, "semantic"), model_config(ctx, "sam")
    progress = {"state": "starting", "pid": os.getpid(), "started_at": now(), "total_images": len(rows),
                "processed_images": 0, "generated_instances": 0, "instance_failures": 0,
                "resumed_images": 0, "image_failures": [], "export_failures": [], "exported_batches": 0,
                "resume_seconds": 0.0,
                "training_started": False, "all_masks_approved": False}
    started = time.monotonic()
    last_published = 0.0
    def publish(force=False):
        nonlocal last_published
        if not force and time.monotonic() - last_published < 5:
            return
        elapsed = time.monotonic() - started
        done = progress["processed_images"] + len(progress["image_failures"])
        progress.update(updated_at=now(), elapsed_seconds=round(elapsed, 2))
        fresh = done - progress["resumed_images"]
        progress["estimated_remaining_seconds"] = round((elapsed - progress["resume_seconds"]) / fresh * (len(rows) - done)) if fresh else None
        publish_progress(ctx, progress)
        last_published = time.monotonic()
    with process_lock(ctx):
        publish()
        try:
            semantic_backend = YOLO(str(ctx.path(semantic_cfg["checkpoint"])), task="semantic")
            sam_backends = {}
            progress["state"] = "running"
            with torch.inference_mode():
                for row in rows:
                    if (ctx.reports / "STOP").exists():
                        progress["state"] = "stopped_by_request"
                        break
                    if shutil.disk_usage(ctx.dataset).free < ctx.cfg.get("minimum_free_gib", 15) * 2**30:
                        raise RuntimeError("Free disk space below configured minimum")
                    progress["current_id"] = row["id"]
                    try:
                        row_started = time.monotonic()
                        if sha(row["image"]) != row["sha256"] or sha(row["label"]) != row["label_sha256"]:
                            raise ValueError("Source image or labels changed since manifest preparation")
                        image = load_rgb(row["image"])
                        _, resumed_semantic = semantic_proposal(ctx, row, image, semantic_cfg, semantic_backend)
                        row_sam_cfg = existing_sam_config(ctx, row, sam_cfg)
                        precision = row_sam_cfg.get("precision", "fp32")
                        if precision not in sam_backends:
                            sam_backends[precision] = AutocastSam(ctx, row_sam_cfg) if precision == "mixed_fp16" else CachedSam(ctx, row_sam_cfg)
                        inst, resumed_sam = instance_proposal(ctx, row, image, row_sam_cfg, sam_backends[precision], names, retry_failures)
                        fuse(BatchContext(ctx, [row]))
                        progress["processed_images"] += 1
                        progress["resumed_images"] += int(resumed_semantic and resumed_sam)
                        if resumed_semantic and resumed_sam:
                            progress["resume_seconds"] += time.monotonic() - row_started
                        progress["generated_instances"] += len(inst["instances"])
                        progress["instance_failures"] += len(inst["instance_errors"])
                    except Exception as exc:
                        progress["image_failures"].append({"id": row["id"], "error": str(exc)})
                        print(f"ERROR {row['id']}: {exc}", flush=True)
                        if "out of memory" in str(exc).lower():
                            torch.cuda.empty_cache()
                    batch = batch_for_last.get(row["id"])
                    if export and batch and all(rid in by_id for rid in batch["ids"]):
                        try:
                            export_batch(ctx, [by_id[rid] for rid in batch["ids"]], batch["name"], names)
                            progress["exported_batches"] += 1
                        except Exception as exc:
                            progress["export_failures"].append({"batch": batch["name"], "error": str(exc)})
                    publish()
                    if (progress["processed_images"] + len(progress["image_failures"])) % 10 == 0:
                        print(f"FULL: {progress['processed_images']}/{len(rows)} images; "
                              f"{progress['generated_instances']} instances; {progress['instance_failures']} missing", flush=True)
                else:
                    progress["state"] = "completed_with_errors" if (progress["image_failures"] or
                        progress["instance_failures"] or progress["export_failures"]) else "completed_proposals"
        except BaseException as exc:
            progress.update(state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            publish(force=True)
            raise
        publish(force=True)
    return progress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "status"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/segmentation_full.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    ctx = FullContext(args.config)
    if args.command == "prepare":
        result = prepare(ctx)
    elif args.command == "run":
        result = run(ctx, args.limit, not args.no_export, args.retry_failures)
    else:
        path = ctx.reports / "progress.json"
        result = read_json(path) if path.exists() else {"state": "not_started"}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

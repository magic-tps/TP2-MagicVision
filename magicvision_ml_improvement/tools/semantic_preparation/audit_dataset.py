"""Decode/hash every active image and audit detection labels without changing sources."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.metadata
import shutil

import imagehash
import numpy as np
import yaml
from PIL import Image, ImageFilter

from .common import sha, now, read_rows, write_rows, write_json, read_json, read_boxes, near_pairs, VERSION


def inspect(row, names):
    out = {"id": row["id"], "image": row["image"], "label": row["label"],
           "split": row["split"], "original_split": row.get("original_split"),
           "source": row.get("source", "unknown"), "group": row.get("group_id", row.get("group")),
           "session_known": row.get("session_known", False),
           "session": row.get("source_video_info") or row.get("source_camera") or None,
           "original_name": row.get("source_image_filename") or row.get("source_image_id") or row["id"],
           "input_image": row.get("input_image"), "annotation_usage": row.get("annotation_usage"),
           "detection_review_status": row.get("review_status"), "semantic_review_status": "unannotated",
           "reviewer": row.get("reviewer"), "reviewed_at": row.get("reviewed_at"),
           "license": row.get("license"), "license_status": row.get("license_status", "unknown"),
           "indoor_outdoor": "unknown", "scenario": "unknown", "errors": [], "warnings": []}
    try:
        p = Path(row["image"])
        out.update(bytes=p.stat().st_size, sha256=sha(p))
        if out["sha256"] != row["sha256"]:
            out["errors"].append("image_hash_mismatch")
        with Image.open(p) as im:
            im.load()
            out.update(width=im.width, height=im.height, format=im.format, phash=str(imagehash.phash(im)))
            if (im.width, im.height) != (row.get("width"), row.get("height")):
                out["errors"].append("manifest_dimensions_mismatch")
            if im.getexif().get(274, 1) != 1:
                out["warnings"].append("exif_orientation_requires_coordinate_review")
            thumb = im.convert("L").resize((128, 128))
            pixels = np.asarray(thumb, dtype=np.float32)
            out.update(brightness=round(float(pixels.mean()), 3), contrast=round(float(pixels.std()), 3),
                       edge_variance=round(float(np.asarray(thumb.filter(ImageFilter.FIND_EDGES), dtype=np.float32).var()), 3))
    except Exception as exc:
        out["errors"].append("image_read: " + str(exc))
    try:
        out["label_sha256"] = sha(row["label"])
        if row.get("input_label_sha256") and row["input_label_sha256"] != out["label_sha256"]:
            out["errors"].append("label_hash_mismatch")
        boxes = read_boxes(row["label"], len(names))
        out.update(classes=sorted({names[b[0]] for b in boxes}), objects=len(boxes))
        if not boxes and not row.get("verified_negative"):
            out["warnings"].append("empty_label_not_verified_negative")
        if len({tuple(b) for b in boxes}) != len(boxes):
            out["warnings"].append("duplicate_box_geometry")
        if any(b[3]*b[4] < .0001 for b in boxes):
            out["warnings"].append("tiny_boxes")
        out["box_counts"] = dict(Counter(names[b[0]] for b in boxes))
    except Exception as exc:
        out["errors"].append("label_read: " + str(exc))
    out["audit_fingerprint"] = {k: [Path(row[k]).stat().st_size, Path(row[k]).stat().st_mtime_ns]
                                if Path(row[k]).is_file() else None for k in ("image", "label")}
    return out


def audit(ctx, workers=8, resume=False):
    ctx.initialize()
    manifest = ctx.source / "manifest.jsonl"
    rows = read_rows(manifest)
    names = yaml.safe_load((ctx.source / "data.yaml").read_text(encoding="utf-8"))["names"]
    cache_file = ctx.reports / "audit_cache.jsonl"
    cached = {r["id"]: r for r in read_rows(cache_file)} if resume and cache_file.exists() else {}
    audited = []
    def run(row):
        old = cached.get(row["id"])
        stats = {k: [Path(row[k]).stat().st_size, Path(row[k]).stat().st_mtime_ns]
                 if Path(row[k]).is_file() else None for k in ("image", "label")}
        if old and not old["errors"] and old.get("audit_fingerprint") == stats and old["sha256"] == row["sha256"]:
            return old
        return inspect(row, names)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, out in enumerate(pool.map(run, rows), 1):
            audited.append(out)
            if i % 2000 == 0:
                write_rows(cache_file, audited)
                print(f"Audit: {i}/{len(rows)} decoded and hashed", flush=True)
    write_rows(cache_file, audited)
    write_rows(ctx.reports / "image_inventory.csv", audited)
    write_rows(ctx.reports / "image_inventory.jsonl", audited)
    pairs = near_pairs(audited, ctx.cfg.get("phash_radius", 4))
    write_rows(ctx.reports / "visual_similarity_pairs.jsonl", pairs)
    bysha, bygroup = defaultdict(list), defaultdict(list)
    for r in audited:
        bysha[r.get("sha256", "missing:"+r["id"])].append(r)
        if r.get("group"):
            bygroup[r["group"]].append(r)
    exact = [[r["id"] for r in rs] for rs in bysha.values() if len(rs)>1]
    leaks = [[r["id"] for r in rs] for rs in bysha.values() if len({r["split"] for r in rs})>1]
    group_leaks = [g for g, rs in bygroup.items() if len({r["split"] for r in rs})>1]
    sourcefiles = []
    # Catalog manifests/YAML/review/preflight/results, not every historical image copy.
    for base in (ctx.root / "datasets", ctx.root / "configs", ctx.root / "reports", ctx.root / "training"):
        for p in base.rglob("*"):
            if ctx.dataset in p.parents or ctx.reports in p.parents or not p.is_file():
                continue
            if p.name in {"manifest.jsonl", "data.yaml", "dataset.yaml", "results.csv", "args.yaml", "excluded.jsonl", "preparation_report.json"} or (p.suffix in {".json", ".md"} and any(s in p.name for s in ("preflight", "audit", "review"))):
                sourcefiles.append({"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)})
    write_json(ctx.reports / "source_artifacts.json", sourcefiles)
    expected_images = {str(Path(r["image"]).resolve()) for r in rows}
    expected_labels = {str(Path(r["label"]).resolve()) for r in rows}
    disk_images = {str(p.resolve()) for p in (ctx.source/"images").rglob("*") if p.is_file()}
    disk_labels = {str(p.resolve()) for p in (ctx.source/"labels").rglob("*.txt")}
    report = {"created_at": now(), "tool_version": VERSION, "source_manifest_sha256": sha(manifest),
              "config_sha256": sha(ctx.config_file), "images": len(rows), "labels_on_disk": len(disk_labels),
              "decoded_images": sum("width" in r for r in audited),
              "images_by_split": dict(Counter(r["split"] for r in audited)),
              "images_by_source": dict(Counter(r["source"] for r in audited)),
              "detection_human_reviewed": sum(r.get("annotation_usage")=="human_reviewed" for r in audited),
              "detection_inherited": sum(r.get("annotation_usage")!="human_reviewed" for r in audited),
              "semantic_approved": 0, "boxes": sum(r.get("objects", 0) for r in audited),
              "class_box_counts": dict(sum((Counter(r.get("box_counts", {})) for r in audited), Counter())),
              "class_image_counts": dict(Counter(c for r in audited for c in r.get("classes", []))),
              "errors": [{"id": r["id"], "errors": r["errors"]} for r in audited if r["errors"]],
              "warning_counts": dict(Counter(w for r in audited for w in r["warnings"])),
              "exact_duplicate_groups": exact, "exact_cross_split_groups": leaks, "group_cross_split": group_leaks,
              "similar_pairs": len(pairs), "similar_cross_split_pairs": sum(p["cross_split"] for p in pairs),
              "unknown_session_images": sum(not r["session_known"] for r in audited),
              "orphan_images": sorted(disk_images-expected_images), "orphan_labels": sorted(disk_labels-expected_labels),
              "missing_images": sorted(expected_images-disk_images), "missing_labels": sorted(expected_labels-disk_labels),
              "limitations": ["pHash similarity is a review heuristic, not proven duplication or semantic correctness.",
                              "Unknown capture sessions remain unknown; no certification of session independence.",
                              "Detection review does not approve semantic masks; inherited labels may be incomplete.",
                              "All active files decoded; historical source copies catalogued through manifests and hashes, not all decoded again."]}
    write_json(ctx.reports / "dataset_audit.json", report)
    text = f"# Auditoría semántica del dataset activo\n\n{len(rows)} imágenes; {report['labels_on_disk']} etiquetas; {report['boxes']} cajas.\n\n"
    text += f"Errores: {len(report['errors'])}. Duplicados exactos: {len(exact)} grupos. Similitud pHash: {len(pairs)} pares ({report['similar_cross_split_pairs']} entre splits).\n\n"
    text += f"Revisión humana de detección: {report['detection_human_reviewed']}; heredadas: {report['detection_inherited']}. Máscaras semánticas aprobadas: 0.\n\n"
    text += "| Clase detección | Imágenes | Cajas |\n|---|---:|---:|\n"
    text += "".join(f"| {c} | {report['class_image_counts'].get(c,0)} | {report['class_box_counts'].get(c,0)} |\n" for c in names.values())
    text += "\n" + "\n".join("- " + s for s in report["limitations"]) + "\n\nEvidencia: dataset_audit.json, image_inventory.csv, source_artifacts.json y visual_similarity_pairs.jsonl.\n"
    (ctx.reports/"dataset_audit.md").write_text(text, encoding="utf-8")
    from .source_provenance import source_provenance
    source_provenance(ctx)
    return {k: report[k] for k in ("images", "boxes", "similar_pairs", "similar_cross_split_pairs", "errors")}

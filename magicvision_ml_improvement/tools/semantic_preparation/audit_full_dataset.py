"""Verify full segmentation coverage, artifacts and all CVAT batches after generation."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import argparse
import json
import zipfile

import numpy as np
import yaml

from .common import ROOT, now, read_json, read_rows, sha, load_mask, write_json, write_rows
from .full_dataset import FullContext


def inspect_proposals(ctx, row, names):
    errors = []
    result = {"id": row["id"], "sha256": row["sha256"], "split": row["split"],
              "expected_instances": row["objects"], "instances": 0, "missing_box_indices": [],
              "semantic": False, "fused": False, "review_state": "pending_review"}
    try:
        if sha(row["image"]) != row["sha256"] or sha(row["label"]) != row["label_sha256"]:
            errors.append("source_changed")
        for kind in ("semantic", "sam", "fused"):
            meta = read_json(ctx.annotation_dir(kind) / (row["sha256"] + ".json"))
            if meta["image_sha256"] != row["sha256"] or meta["taxonomy_sha256"] != ctx.taxhash:
                errors.append(kind + ":input_identity_mismatch")
            if meta["state"] != "pending_review" or meta.get("human_review"):
                errors.append(kind + ":unexpected_review_state")
            for artifact in meta["artifacts"]:
                if sha(artifact["path"]) != artifact["sha256"]:
                    errors.append(kind + ":artifact_hash_mismatch:" + artifact["path"])
            arr = load_mask(meta["mask"], ctx.classes, (row["width"], row["height"]))
            if kind == "semantic":
                result["semantic"] = True
            if kind == "fused":
                result["fused"] = True
                result["ignored_fraction"] = round(float((arr == 255).mean()), 6)
            if kind == "sam":
                result["instances"] = len(meta["instances"])
                indices = [i["source_box_index"] for i in meta["instances"]]
                if len(indices) != len(set(indices)):
                    errors.append("sam:duplicate_box_index")
                result["missing_box_indices"] = sorted(set(range(row["objects"])) - set(indices))
                for instance in meta["instances"]:
                    if names[instance["detection_class_id"]] != instance["detection_class"]:
                        errors.append("sam:class_name_mismatch")
                    mask = load_mask(instance["mask"], {0, 1}, (row["width"], row["height"]))
                    if not mask.any():
                        errors.append("sam:empty_instance")
                result["instance_errors"] = meta.get("instance_errors", [])
    except Exception as exc:
        errors.append(str(exc))
    result["errors"] = errors
    return result


def audit_full(ctx, workers=6):
    rows = ctx.pilot()
    names = yaml.safe_load((ctx.source / "data.yaml").read_text(encoding="utf-8"))["names"]
    details = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, detail in enumerate(pool.map(lambda row: inspect_proposals(ctx, row, names), rows), 1):
            details.append(detail)
            if i % 1000 == 0:
                print(f"VERIFY: {i}/{len(rows)} images", flush=True)
    write_rows(ctx.reports / "completion_image_inventory.jsonl", details)
    write_rows(ctx.reports / "completion_image_inventory.csv", details)
    batch_details = []
    for batch in read_json(ctx.dataset / "manifests/batches.json"):
        item = {"name": batch["name"], "images": batch["images"], "errors": []}
        root = ctx.dataset / "cvat"
        try:
            exchange = read_json(root / (batch["name"] + "_exchange.json"))
            if [r["id"] for r in exchange["records"]] != batch["ids"]:
                item["errors"].append("batch_image_identity_mismatch")
            for suffix, hashkey in (("_images.zip", "images_zip_sha256"),
                                    ("_annotations.zip", "annotations_zip_sha256")):
                if sha(root / (batch["name"] + suffix)) != exchange[hashkey]:
                    item["errors"].append("zip_hash_mismatch:" + suffix)
            with zipfile.ZipFile(root / (batch["name"] + "_instances_coco.zip")) as z:
                coco = json.loads(z.read("annotations/instances_default.json"))
                proposal = json.loads(z.read("proposal_metadata.json"))
            if len(coco["images"]) != batch["images"]:
                item["errors"].append("instance_image_count_mismatch")
            if {c["id"]: c["name"] for c in coco["categories"]} != {i+1: n for i, n in names.items()}:
                item["errors"].append("instance_categories_mismatch")
            if len(proposal["images"]) != batch["images"]:
                item["errors"].append("instance_provenance_missing")
            item["instances"] = len(coco["annotations"])
        except Exception as exc:
            item["errors"].append(str(exc))
        batch_details.append(item)
        print(f"VERIFY BATCH: {batch['name']} {'ERROR' if item['errors'] else 'OK'}", flush=True)
    write_json(ctx.reports / "completion_batch_inventory.json", batch_details)
    expected = sum(r["objects"] for r in rows)
    instances = sum(r["instances"] for r in details)
    missing = sum(len(r["missing_box_indices"]) for r in details)
    errors = [{"id": r["id"], "errors": r["errors"]} for r in details if r["errors"]]
    batch_errors = [r for r in batch_details if r["errors"]]
    summary = {"created_at": now(), "images": len(rows),
               "source_manifest_sha256": sha(ctx.source / "manifest.jsonl"),
               "selection_manifest_sha256": sha(ctx.dataset / ctx.cfg["selection_manifest"]),
               "taxonomy_sha256": ctx.taxhash,
               "semantic_masks": sum(r["semantic"] for r in details),
               "fused_masks": sum(r["fused"] for r in details),
               "expected_instances": expected, "instance_masks": instances,
               "missing_instances": missing, "images_with_errors": errors,
               "cvat_batches": len(batch_details), "batch_errors": batch_errors,
               "exported_instances": sum(r.get("instances", 0) for r in batch_details),
               "splits": dict(Counter(r["split"] for r in rows)),
               "all_images_processed": not errors and all(r["semantic"] and r["fused"] for r in details),
               "all_boxes_have_masks": not errors and missing == 0 and instances == expected,
               "all_batches_exported": not batch_errors,
               "human_approved_masks": 0, "training_started": False}
    summary["generation_complete"] = (summary["all_images_processed"] and summary["all_boxes_have_masks"]
                                      and summary["all_batches_exported"]
                                      and summary["exported_instances"] == expected)
    write_json(ctx.reports / "COMPLETION_AUDIT.json", summary)
    state = "COMPLETA" if summary["generation_complete"] else "CON PENDIENTES"
    (ctx.reports / "RESULTADO_FINAL.md").write_text(
        f"# Segmentación automática: {state}\n\n"
        f"Imágenes: {len(rows):,}. Mapas semánticos: {summary['semantic_masks']:,}. "
        f"Mapas combinados: {summary['fused_masks']:,}.\n\n"
        f"Máscaras de objetos: {instances:,}/{expected:,}. Cajas sin máscara: {missing:,}.\n\n"
        f"Lotes CVAT: {len(batch_details)}; lotes con errores: {len(batch_errors)}. "
        f"Imágenes con errores: {len(errors)}.\n\n"
        "Se verificaron hashes de originales y artefactos, dimensiones, IDs de clases, cobertura "
        "de cajas y paquetes para CVAT. Las máscaras son propuestas automáticas para revisión "
        "manual; esta comprobación no mide exactitud semántica. No se entrenó un modelo.\n",
        encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/segmentation_full.yaml")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    summary = audit_full(FullContext(args.config), args.workers)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["generation_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

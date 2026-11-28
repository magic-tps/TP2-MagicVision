"""Retry failed images in FP32 and rebuild affected proposal packages with history."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import shutil

import yaml

from .common import ROOT, now, read_json, sha, load_rgb, write_json
from .full_dataset import (FullContext, CachedSam, model_config, instance_proposal,
                          semantic_proposal, BatchContext, export_batch)
from .generate_pseudomasks import fuse


def archive_proposal(ctx, path, version):
    if not path.exists():
        return None
    meta = read_json(path)
    root = ctx.dataset.resolve()
    destination = root / "annotations" / "versions" / version
    paths = [Path(a["path"]) for a in meta.get("artifacts", [])] + [path]
    for source in paths:
        source = source.resolve()
        relative = source.relative_to(root)
        target = destination / relative
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    path.resolve().relative_to(root)
    path.unlink()
    return meta


def repair(ctx, backend=None, ids=None, rebuild_batches=True):
    import torch
    if (ctx.reports / "run.lock").exists():
        raise RuntimeError("Wait for the generator to finish before repairing and repackaging")
    rows = ctx.pilot()
    names = yaml.safe_load((ctx.source / "data.yaml").read_text(encoding="utf-8"))["names"]
    cfg = model_config(ctx, "sam")
    cfg.pop("precision_implementation", None)
    cfg["precision"] = "fp32"
    semcfg = model_config(ctx, "semantic")
    version = "fp32_retry_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = {"created_at": now(), "version": version, "repaired": [], "unresolved": [], "rebuilt_batches": []}
    semantic_backend = None
    with torch.inference_mode():
        for row in rows:
            if ids is not None and row["id"] not in ids:
                continue
            path = ctx.annotation_dir("sam") / (row["sha256"] + ".json")
            previous = read_json(path) if path.exists() else None
            missing_semantic = not (ctx.annotation_dir("semantic") / (row["sha256"] + ".json")).exists()
            missing_fused = not (ctx.annotation_dir("fused") / (row["sha256"] + ".json")).exists()
            retry_sam = previous is None or bool(previous.get("instance_errors"))
            if not retry_sam and not missing_semantic and not missing_fused:
                continue
            try:
                if sha(row["image"]) != row["sha256"] or sha(row["label"]) != row["label_sha256"]:
                    raise ValueError("Original image or labels changed")
                image = load_rgb(row["image"])
                if missing_semantic:
                    from ultralytics import YOLO
                    if semantic_backend is None:
                        semantic_backend = YOLO(str(ctx.path(semcfg["checkpoint"])), task="semantic")
                    semantic_proposal(ctx, row, image, semcfg, semantic_backend)
                if retry_sam:
                    old_hash = sha(path) if path.exists() else None
                    archive_proposal(ctx, path, version)
                    if backend is None:
                        backend = CachedSam(ctx, cfg)
                    updated, _ = instance_proposal(ctx, row, image, cfg, backend, names)
                    updated["recovery"] = {"at": now(), "reason": "retry_missing_instances_in_fp32",
                        "previous_metadata_sha256": old_hash, "archived_version": version}
                    write_json(path, updated)
                    if updated.get("instance_errors"):
                        report["unresolved"].append({"id":row["id"], "errors":updated["instance_errors"]})
                archive_proposal(ctx, ctx.annotation_dir("fused") / (row["sha256"] + ".json"), version)
                fuse(BatchContext(ctx, [row]))
                report["repaired"].append(row["id"])
                print(f"RETRY FP32: {row['id']}", flush=True)
            except Exception as exc:
                report["unresolved"].append({"id": row["id"], "error": str(exc)})
    if rebuild_batches:
        affected = set(report["repaired"])
        by_id = {r["id"]:r for r in rows}
        for batch in read_json(ctx.dataset / "manifests/batches.json"):
            if not affected.intersection(batch["ids"]):
                continue
            root = (ctx.dataset / "cvat").resolve()
            archive = root / "versions" / version / batch["name"]
            archive.mkdir(parents=True, exist_ok=True)
            for suffix in ("_images.zip", "_annotations.zip", "_labels.json", "_exchange.json",
                           "_review_receipts_TEMPLATE.json", "_instances_coco.zip"):
                source = (root / (batch["name"] + suffix)).resolve()
                target = (archive / source.name).resolve()
                source.relative_to(root)
                target.relative_to(root)
                if source.exists():
                    source.replace(target)
            export_batch(ctx, [by_id[rid] for rid in batch["ids"]], batch["name"], names)
            report["rebuilt_batches"].append(batch["name"])
    write_json(ctx.reports / "fp32_recovery.json", report)
    return report


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/segmentation_full.yaml")
    args = parser.parse_args()
    result = repair(FullContext(args.config))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if not result["unresolved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Full coverage, lossless instance export and recovery on controlled images."""
import json
from pathlib import Path
import zipfile

import numpy as np
from pycocotools import mask as mask_utils
import pytest
import yaml

from test_semantic_preparation import project
from tools.semantic_preparation.common import read_json, read_rows, sha, write_rows
from tools.semantic_preparation.full_dataset import (
    FullContext, BatchContext, prepare, instance_proposal, export_batch, coco_rle, process_lock)
from tools.semantic_preparation.generate_pseudomasks import fuse


@pytest.fixture
def full(project):
    cfg = dict(project.cfg)
    cfg.update(dataset="full", selection_manifest="manifests/full_manifest.jsonl",
               audit_inventory="reports/image_inventory.jsonl", batch_images=2)
    path = project.config_file.with_name("full.yaml")
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    ctx = FullContext(path)
    prepare(ctx)
    return ctx


def test_prepare_keeps_every_image_split_and_box(full):
    rows = full.pilot()
    originals = read_rows(full.source / "manifest.jsonl")
    assert [r["id"] for r in rows] == [r["id"] for r in originals]
    assert [r["split"] for r in rows] == [r["split"] for r in originals]
    assert sum(r["objects"] for r in rows) == 4
    assert read_json(full.reports / "preparation.json")["excluded"] == 0
    assert prepare(full)["images"] == 4  # Exact rerun retains the manifest.
    assert (full.root / "semantic/manifests/pilot_300_manifest.jsonl").is_file()


def test_prepare_rechecks_changed_source_instead_of_dropping_it(full):
    Path(full.pilot()[0]["label"]).write_text("0 .5 .5 .2 .2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Source needs correction"):
        prepare(full)


class FakeSam:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def set_image(self, image):
        self.size = image.size

    def mask(self, prompt):
        self.calls += 1
        if self.fail and self.calls == 1:
            raise ValueError("Empty proposal")
        result = np.zeros(self.size[::-1], dtype=np.uint8)
        result[3:15, 4:20] = 1
        result[6:8, 7:9] = 0  # Hole must survive export.
        return result, .9

    def reset(self):
        pass


def test_instance_failure_is_recorded_and_other_boxes_survive(full):
    from PIL import Image
    row = dict(full.pilot()[0])
    Path(row["label"]).write_text("0 .5 .5 .5 .5\n0 .3 .3 .1 .1\n", encoding="utf-8")
    row["label_sha256"] = sha(row["label"])
    fake = FakeSam(fail=True)
    with Image.open(row["image"]) as image:
        meta, resumed = instance_proposal(full, row, image, {}, fake, {0: "person"})
        again, resumed_again = instance_proposal(full, row, image, {}, fake, {0: "person"})
    assert not resumed and resumed_again and fake.calls == 2
    assert len(meta["instance_errors"]) == 1 and len(meta["instances"]) == 1
    assert meta["instances"][0]["source_box_index"] == 1
    assert meta["state"] == again["state"] == "pending_review"


def test_coco_rle_preserves_holes_and_components():
    mask = np.zeros((27, 31), dtype=np.uint8)
    mask[1:20, 1:20] = 1
    mask[5:10, 7:11] = 0
    mask[24:26, 25:29] = 1
    np.testing.assert_array_equal(mask_utils.decode(coco_rle(mask)), mask)


def test_full_cvat_export_contains_instance_masks_and_semantic_package(full):
    from PIL import Image
    rows = full.pilot()[:2]
    before = {r["image"]: sha(r["image"]) for r in rows}
    for row in rows:
        with Image.open(row["image"]) as image:
            instance_proposal(full, row, image, {}, FakeSam(), {0: "person"})
        fuse(BatchContext(full, [row]))
    export_batch(full, rows, "train_0001", {0: "person"})
    export_batch(full, rows, "train_0001", {0: "person"})  # Reuse immutable package.
    root = full.dataset / "cvat"
    assert (root / "train_0001_images.zip").is_file()
    assert (root / "train_0001_annotations.zip").is_file()
    with zipfile.ZipFile(root / "train_0001_instances_coco.zip") as z:
        coco = json.loads(z.read("annotations/instances_default.json"))
    assert len(coco["images"]) == len(coco["annotations"]) == 2
    assert coco["annotations"][0]["category_id"] == 1
    decoded = mask_utils.decode(coco["annotations"][0]["segmentation"])
    assert decoded[6, 7] == 0 and decoded[3, 4] == 1
    assert before == {r["image"]: sha(r["image"]) for r in rows}


def test_duplicate_run_is_rejected_and_lock_removed(full):
    with process_lock(full):
        with pytest.raises(RuntimeError, match="Run lock exists"):
            with process_lock(full):
                pass
    assert not (full.reports / "run.lock").exists()


def test_locked_progress_page_does_not_stop_generation(full, monkeypatch):
    from tools.semantic_preparation import full_dataset
    def locked(*args, **kwargs):
        raise PermissionError("Windows viewer has the file open")
    monkeypatch.setattr(full_dataset, "progress_page", locked)
    assert full_dataset.publish_progress(full, {"state": "running"}) is False
    assert read_json(full.reports / "progress.json")["state"] == "running"


def test_locked_progress_json_does_not_stop_generation(full, monkeypatch):
    from tools.semantic_preparation import full_dataset
    calls = []
    def locked(*args, **kwargs):
        raise PermissionError("JSON is locked")
    monkeypatch.setattr(full_dataset, "write_json", locked)
    monkeypatch.setattr(full_dataset, "progress_page", lambda *args: calls.append(True))
    assert full_dataset.publish_progress(full, {"state": "running"}) is False
    assert calls == [True]


def test_resume_preserves_recorded_sam_precision(full):
    from PIL import Image
    from tools.semantic_preparation.full_dataset import existing_sam_config
    row = full.pilot()[0]
    with Image.open(row["image"]) as image:
        instance_proposal(full, row, image, {"checkpoint_sha256": "same"}, FakeSam(), {0: "person"})
    chosen = existing_sam_config(full, row, {"checkpoint_sha256": "same", "precision": "mixed_fp16"})
    assert chosen == {"checkpoint_sha256": "same"}
    with pytest.raises(ValueError, match="settings differ"):
        existing_sam_config(full, row, {"checkpoint_sha256": "different"})


def test_completion_audit_requires_every_mask_and_batch(full):
    from PIL import Image
    from tools.semantic_preparation.audit_full_dataset import audit_full
    from tools.semantic_preparation.common import save_mask, write_json
    for row in full.pilot():
        with Image.open(row["image"]) as image:
            instance_proposal(full, row, image, {}, FakeSam(), {0: "person"})
        path = full.annotation_dir("semantic") / (row["sha256"] + ".png")
        save_mask(path, np.full((row["height"], row["width"]), 7, dtype=np.uint8))
        write_json(path.with_suffix(".json"), {"image_sha256":row["sha256"],
            "taxonomy_sha256":full.taxhash,"kind":"semantic","state":"pending_review",
            "signature":"fixture", "mask":str(path),"artifacts":[{"path":str(path),"sha256":sha(path)}]})
        fuse(BatchContext(full, [row]))
    by_id = {row["id"]:row for row in full.pilot()}
    for batch in read_json(full.dataset / "manifests/batches.json"):
        export_batch(full, [by_id[rid] for rid in batch["ids"]], batch["name"], {0:"person"})
    summary = audit_full(full, workers=1)
    assert summary["generation_complete"]
    assert summary["semantic_masks"] == summary["fused_masks"] == summary["instance_masks"] == 4
    victim = full.pilot()[0]
    (full.annotation_dir("sam") / (victim["sha256"] + ".json")).unlink()
    summary = audit_full(full, workers=1)
    assert not summary["generation_complete"] and summary["images_with_errors"]


def test_fp32_recovery_keeps_previous_proposals_and_fills_missing_box(full):
    from PIL import Image
    from tools.semantic_preparation.repair_full_dataset import repair
    from tools.semantic_preparation.common import save_mask, write_json
    row = full.pilot()[0]
    sem = full.annotation_dir("semantic") / (row["sha256"] + ".png")
    save_mask(sem, np.full((row["height"],row["width"]),7,dtype=np.uint8))
    write_json(sem.with_suffix(".json"), {"image_sha256":row["sha256"], "taxonomy_sha256":full.taxhash,
        "kind":"semantic","state":"pending_review","signature":"fixture","mask":str(sem),
        "artifacts":[{"path":str(sem),"sha256":sha(sem)}]})
    with Image.open(row["image"]) as image:
        meta, _ = instance_proposal(full, row, image, {}, FakeSam(fail=True), {0:"person"})
    assert len(meta["instance_errors"]) == 1
    fuse(BatchContext(full, [row]))
    result = repair(full, backend=FakeSam(), ids={row["id"]}, rebuild_batches=False)
    assert result["repaired"] == [row["id"]] and not result["unresolved"]
    new_meta = read_json(full.annotation_dir("sam") / (row["sha256"] + ".json"))
    assert len(new_meta["instances"]) == 1 and not new_meta["instance_errors"]
    assert new_meta["model_config"]["precision"] == "fp32"
    assert new_meta["state"] == "pending_review"
    archived = full.dataset / "annotations/versions" / result["version"] / "annotations/auto/sam" / (row["sha256"] + ".json")
    assert read_json(archived)["instance_errors"]

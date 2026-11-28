"""Version visually guided corrections as drafts, without human review receipts."""
from datetime import datetime, timezone
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .common import sha, now, write_json, read_json, load_mask, load_rgb, save_mask
from .import_cvat_annotations import import_cvat, preferred
from .generate_previews import colorize


def apply_semantic_correction(ctx, row, corrected, *, operations, note, coverage_complete=False):
    if coverage_complete:
        raise ValueError("Assistant corrections cannot claim complete human review")
    original, _ = preferred(ctx, row)
    before = load_mask(original["mask"], ctx.classes, (row["width"], row["height"]))
    if corrected.dtype != np.uint8 or corrected.shape != before.shape:
        raise ValueError("Expected an original-size uint8 class map")
    if set(np.unique(corrected)) - (set(ctx.classes) | {255}):
        raise ValueError("Unknown semantic class ID")
    if sha(row["image"]) != row["sha256"]:
        raise ValueError("Source image changed")
    changed = int((before != corrected).sum())
    if not changed:
        raise ValueError("Correction has no changed pixels")
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = ctx.dataset / "annotations/correction_packages" / version
    dest.mkdir(parents=True, exist_ok=True)
    save_mask(dest / "before.png", before)
    rgb = np.zeros((*corrected.shape, 3), dtype=np.uint8)
    for cid, cls in ctx.classes.items():
        rgb[corrected == cid] = cls["color"]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    palette = "# label:color_rgb:parts:actions\nbackground:0,0,0::\n" + "".join(
        f"{cls['name']}:{','.join(map(str,cls['color']))}::\n" for cls in ctx.classes.values())
    provenance = {"created_at": now(), "actor": "Codex", "actor_type": "assistant",
        "id":row["id"], "image_sha256":row["sha256"], "taxonomy_sha256":ctx.taxhash,
        "previous_mask":original["mask"], "previous_mask_sha256":sha(original["mask"]),
        "changed_pixels":changed, "operations":operations, "note":note,
        "state":"pending_human_review", "coverage_complete":False, "human_approved":False}
    archive = dest / (row["sha256"] + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("labelmap.txt", palette)
        z.writestr("ImageSets/Segmentation/default.txt", row["sha256"] + "\n")
        z.writestr("SegmentationClass/" + row["sha256"] + ".png", buf.getvalue())
        z.writestr("assistant_provenance.json", __import__("json").dumps(provenance, ensure_ascii=False))
    import_cvat(ctx, archive)  # No review receipt, so it stays pending_review.
    meta_path = ctx.dataset / "annotations/reviewed" / (row["sha256"] + ".json")
    meta = read_json(meta_path)
    meta.update(kind="assistant_visual_correction", assistant_correction=provenance)
    write_json(meta_path, meta)
    provenance["corrected_mask"] = meta["mask"]
    provenance["corrected_mask_sha256"] = sha(meta["mask"])
    write_json(dest / "correction.json", provenance)
    report = ctx.reports / "correction_review"
    report.mkdir(exist_ok=True)
    write_json(report / (row["sha256"] + ".json"), provenance)
    image = load_rgb(row["image"])
    panels = [("Original", image), ("Antes: propuesta", Image.blend(image, colorize(before,ctx.classes),.45)),
              ("Correccion asistida: por revisar", Image.blend(image,colorize(corrected,ctx.classes),.45))]
    sheet = Image.new("RGB", (1920,480), "white")
    draw = ImageDraw.Draw(sheet)
    for i,(title,panel) in enumerate(panels):
        display = ImageOps.contain(panel,(632,426))
        sheet.paste(display,(i*640+4,35))
        draw.text((i*640+6,8),title,fill="black")
    draw.text((8,462),row["id"]+f" | {changed:,} pixeles modificados | sin aprobacion humana",fill="black")
    sheet.save(report / (row["sha256"] + "_before_after.jpg"),quality=94)
    return provenance

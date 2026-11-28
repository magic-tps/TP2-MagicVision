"""Traceable reprojection of unreviewed proposals after candidate mapping changes."""
from pathlib import Path
import shutil
import numpy as np
import yaml

from .common import sha, read_json, read_rows, write_json, write_rows, load_mask, now
from .generate_pseudomasks import mapped_mask, signature


def revise_unchanged_proposals(ctx, previous_taxonomy):
    """Only reuse identical masks when the ACTIVE source mappings are unchanged.

    This is not an approval operation. Original generation metadata and taxonomy
    remain immutable evidence; no inference rerun or changed model claim is made.
    """
    previous_taxonomy=Path(previous_taxonomy)
    oldhash=sha(previous_taxonomy)
    old=yaml.safe_load(previous_taxonomy.read_text(encoding="utf-8"))
    if {k:v for k,v in old.items() if k!="classes"}!={k:v for k,v in ctx.taxonomy.items() if k!="classes"}:
        raise ValueError("Annotation policy changes require a new dataset version")
    for key in ("sam_detection_mapping",):
        if old[key]!=ctx.taxonomy[key]:raise ValueError("SAM remapping requires a fresh proposal version")
    for a,b in zip(old["classes"],ctx.taxonomy["classes"],strict=True):
        if {k:v for k,v in a.items() if k!="ade20k_zero_based"}!={k:v for k,v in b.items() if k!="ade20k_zero_based"}:
            raise ValueError("Only inactive alternative-model mappings may change in this revision")
    rows=read_rows(ctx.dataset/"manifests/pilot_300_manifest.jsonl")
    if any(r["taxonomy_sha256"] not in {oldhash,ctx.taxhash} for r in rows):raise ValueError("Unexpected pilot taxonomy")
    if any((ctx.dataset/"annotations/reviewed").glob("*.json")):
        raise ValueError("Cannot revise a dataset with human review; use a new dataset version")
    archive=ctx.dataset/"annotations/versions"/oldhash
    archive.mkdir(parents=True,exist_ok=True)
    copied_tax=archive/"taxonomy.yaml"
    if not copied_tax.exists():shutil.copy2(previous_taxonomy,copied_tax)
    source_rows={r["sha256"]:r for r in rows}
    staged=[]
    for kind in ("semantic","sam"):
        for p in ctx.annotation_dir(kind).glob("*.json"):
            meta=read_json(p)
            if meta["taxonomy_sha256"]==ctx.taxhash:continue
            if meta["taxonomy_sha256"]!=oldhash or meta["state"]!="pending_review":raise ValueError("Cannot revise reviewed or unrelated artifact")
            row=source_rows[meta["image_sha256"]]
            if kind=="semantic":
                if meta.get("mapping")!="cityscapes_train_names":raise ValueError("Only verified Cityscapes proposals may be reused")
                raw=load_mask(meta["raw_mask"],set(range(19)),(row["width"],row["height"]))
                projected=mapped_mask(raw,{int(k):v for k,v in meta["model_names"].items()},ctx.taxonomy)
                if not np.array_equal(projected,load_mask(meta["mask"],ctx.classes)):
                    raise ValueError("Taxonomy revision changes pixels; new version required")
            backup=archive/kind/p.name
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():shutil.copy2(p,backup)
            revised={**meta,"taxonomy_sha256":ctx.taxhash,"signature":signature(ctx,row,kind,meta["model_config"]),
                     "taxonomy_revision":{"created_at":now(),"previous_taxonomy_sha256":oldhash,
                         "original_metadata":str(backup),"original_metadata_sha256":sha(backup),
                         "reason":"Correct inactive ADE20K vehicle correspondence: boat(76) removed; minibike(116) included.",
                         "inference_repeated":False,"pixels_changed":False}}
            staged.append((p,revised))
    oldpilot=archive/"pilot_manifest.jsonl"
    if not oldpilot.exists():shutil.copy2(ctx.dataset/"manifests/pilot_300_manifest.jsonl",oldpilot)
    for row in rows:row["taxonomy_sha256"]=ctx.taxhash
    write_rows(ctx.dataset/"manifests/pilot_300_manifest.jsonl",rows)
    write_rows(ctx.dataset/"manifests/pilot_300_manifest.csv",[{k:v for k,v in r.items() if k!="source_metadata"} for r in rows])
    for p,meta in staged:write_json(p,meta)
    evidence={"created_at":now(),"previous_taxonomy_sha256":oldhash,"taxonomy_sha256":ctx.taxhash,
              "reprojected_unchanged_proposals":len(staged),"pixels_changed":False,"human_approved":False,
              "history":str(archive)}
    write_json(ctx.reports/"taxonomy_revision.json",evidence)
    return evidence

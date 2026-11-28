"""Real pilot ZIP roundtrip in an isolated directory, never a human review."""
from pathlib import Path
import shutil
import numpy as np
import yaml
from .common import Context,read_json,write_json,load_mask,now
from .import_cvat_annotations import import_cvat,preferred


def check_roundtrip(ctx):
    cfg=dict(ctx.cfg)
    cfg.update(root=str(ctx.root),dataset=str(ctx.dataset/"cvat_roundtrip_check"),
               reports=str(ctx.reports/"cvat_roundtrip_check"))
    file=ctx.reports/"cvat_roundtrip_config.yaml"
    file.write_text(yaml.safe_dump(cfg),encoding="utf-8")
    isolated=Context(file)
    isolated.initialize()
    shutil.copy2(ctx.dataset/"manifests/pilot_300_manifest.jsonl",isolated.dataset/"manifests/pilot_300_manifest.jsonl")
    imported=import_cvat(isolated,ctx.dataset/"cvat/pilot_annotations.zip")
    mismatches=[]
    for row in ctx.pilot():
        before,_=preferred(ctx,row)
        after,_=preferred(isolated,row)
        if not np.array_equal(load_mask(before["mask"],ctx.classes),load_mask(after["mask"],ctx.classes)):
            mismatches.append(row["id"])
        if after["state"]!="pending_review" or after["review"] is not None:
            raise ValueError("Roundtrip must not invent human review")
    result={"created_at":now(),"images":imported["imported"],"pixel_mismatches":mismatches,
            "human_approved":0,"isolated_output":str(isolated.dataset),"live_cvat_session_tested":False}
    write_json(ctx.reports/"cvat_roundtrip.json",result)
    return result

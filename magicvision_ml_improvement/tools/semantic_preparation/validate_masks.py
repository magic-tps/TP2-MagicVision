"""Structural checks and review provenance, distinct from semantic accuracy."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from .common import (read_json, write_json, write_rows, sha, now, load_mask, near_pairs,
                     review_valid, STATES, SPLITS)
from .import_cvat_annotations import preferred


def validate(ctx, allow_missing=True):
    rows=ctx.pilot()
    errors, warnings, details=[],[],[]
    states=Counter()
    kinds=Counter()
    pixel_counts={s:Counter() for s in SPLITS}
    coverage={s:Counter() for s in SPLITS}
    ignored=total=0
    for row in rows:
        try:
            if sha(row["image"])!=row["sha256"]:
                raise ValueError("Image hash changed")
            if row["taxonomy_sha256"]!=ctx.taxhash:
                raise ValueError("Pilot taxonomy version mismatch")
            for root in [ctx.annotation_dir(k) for k in ("semantic","sam","fused")]+[ctx.dataset/"annotations/reviewed"]:
                p=root/(row["sha256"]+".json")
                if not p.exists():
                    continue
                meta=read_json(p)
                if meta.get("state") not in STATES:
                    raise ValueError("Invalid annotation state")
                if meta.get("image_sha256")!=row["sha256"] or meta.get("taxonomy_sha256")!=ctx.taxhash:
                    raise ValueError("Annotation input version mismatch")
                for a in meta.get("artifacts",[]):
                    if sha(a["path"])!=a["sha256"]:
                        raise ValueError("Artifact hash mismatch: "+a["path"])
                load_mask(meta["mask"],ctx.classes,(row["width"],row["height"]))
                kinds[meta["kind"]]+=1
                if meta["state"] in {"reviewed","approved"} and not review_valid(meta,row,meta["mask"],ctx.taxhash):
                    raise ValueError("Missing or stale human review evidence")
                if meta["kind"] in {"semantic","sam","fused"} and meta["state"] in {"reviewed","approved"}:
                    raise ValueError("Automatic proposal must not be approved in place; import a reviewed version")
            meta,p=preferred(ctx,row)
            if meta is None:
                states["unannotated"]+=1
                if not allow_missing:
                    errors.append({"id":row["id"],"error":"missing_mask"})
                continue
            states[meta["state"]]+=1
            arr=load_mask(meta["mask"],ctx.classes,(row["width"],row["height"]))
            ids,counts=np.unique(arr,return_counts=True)
            pixels=dict(zip(ids.tolist(),counts.tolist()))
            ignored+=pixels.get(255,0); total+=arr.size
            for c,n in pixels.items():
                if c!=255:
                    pixel_counts[row["split"]][ctx.classes[c]["name"]]+=n
                    coverage[row["split"]][ctx.classes[c]["name"]]+=1
            flags=[]
            if pixels.get(255,0)==arr.size:
                flags.append("all_ignore_no_supervision")
            if len(pixels)==1 and 255 not in pixels:
                flags.append("single_class_full_image_check")
            small=0
            for cid in pixels.keys()-{255}:
                components,n=label(arr==cid)
                areas=np.bincount(components.ravel())[1:]
                small+=int((areas<ctx.cfg.get("small_region_pixels",8)).sum())
            if small:
                flags.append(f"small_components:{small}")
            warnings.extend({"id":row["id"],"warning":s} for s in flags)
            details.append({"id":row["id"],"split":row["split"],"mask":meta["mask"],"state":meta["state"],
                            "ignore_fraction":pixels.get(255,0)/arr.size,"pixels":pixels,"flags":flags})
        except Exception as exc:
            errors.append({"id":row["id"],"error":str(exc)})
    for key in ("sha256","group"):
        grouped=defaultdict(set)
        for row in rows:
            value=row['sha256'] if key=='sha256' else row.get('pilot_group',row.get('group'))
            if value is None:
                errors.append({'id':row['id'],'error':'missing_split_group'})
                continue
            grouped[value].add(row["split"])
        errors.extend({"error":"cross_split_"+key,"value":k} for k,splits in grouped.items() if len(splits)>1)
    similar=near_pairs(rows,ctx.cfg.get("phash_radius",4))
    errors.extend({"error":"cross_split_similarity",**p} for p in similar if p["cross_split"])
    report={"created_at":now(),"images":len(rows),"processed_images":len(details),"annotation_artifacts_by_kind":dict(kinds),
            "preferred_mask_states":dict(states),"pending_images":states["unannotated"]+states["pending_review"]+states["generated"]+states["needs_correction"],
            "reviewed_images":states["reviewed"],"approved_images":states["approved"],"rejected_images":states["rejected"],
            "errors":errors,"warnings":warnings,"ignored_pixels":ignored,"total_pixels":total,
            "ignore_fraction":ignored/total if total else None,"class_pixel_counts_by_split":pixel_counts,
            "class_image_coverage_by_split":coverage,"structurally_valid":not errors,
            "semantic_accuracy_measured":False,"taxonomy_sha256":ctx.taxhash,
            "note":"Processed/structurally valid is not human approval, mIoU or prediction accuracy."}
    write_json(ctx.reports/"mask_validation.json",report)
    write_rows(ctx.reports/"mask_inventory.jsonl",details)
    (ctx.reports/"mask_validation.md").write_text(
        f"# Validación de máscaras\n\nImágenes: {len(rows)}; con máscara: {len(details)}; aprobadas: {states['approved']}; pendientes: {report['pending_images']}.\n\n"+
        f"Errores estructurales/procedencia: {len(errors)}; advertencias: {len(warnings)}. Fracción ignore: {report['ignore_fraction']}.\n\n"+
        "La validación estructural no mide calidad semántica ni reemplaza revisión humana. Detalles: mask_validation.json.\n",encoding="utf-8")
    return report

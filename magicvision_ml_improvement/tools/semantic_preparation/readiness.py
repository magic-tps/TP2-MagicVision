"""Load a real framework minibatch without training or constructing a trainer."""
from pathlib import Path
import importlib.metadata
import platform
import shutil
import subprocess
import sys

from .common import sha, now, write_json, read_json, read_rows, load_mask, review_valid
from .import_cvat_annotations import preferred
from .export_dataset import dataset_yaml
from .training_images import prepare_training_image,TRAINING_IMAGE_POLICY


def environment(ctx):
    import psutil
    import torch
    versions={}
    for name in ("torch","torchvision","ultralytics","numpy","Pillow","PyYAML","ImageHash","scipy","pytest","transformers","onnx","onnxruntime"):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    try:
        gpu=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],capture_output=True,text=True,timeout=15).stdout.strip()
    except (OSError,subprocess.TimeoutExpired):gpu=None
    report={"created_at":now(),"python":sys.version,"executable":sys.executable,"platform":platform.platform(),
            "packages":versions,"cuda_runtime":torch.version.cuda,"cuda_available":torch.cuda.is_available(),
            "gpu":gpu,"ram_bytes":psutil.virtual_memory().total,"disk_free_bytes":shutil.disk_usage(ctx.root).free,
            "training_started":False}
    write_json(ctx.reports/"environment.json",report)
    return report


def load_framework_batch(ctx, samples, output):
    import torch
    from torch.utils.data import DataLoader
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import SemanticDataset
    output=Path(output)
    prepared_images=[]
    for row,meta in samples:
        prepared=prepare_training_image(row,output/'images/train')
        mask=output/"masks/train"/(row["sha256"]+".png")
        mask.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(meta["mask"],mask)
        prepared_images.append({**prepared,'id':row['id'],'mask':str(mask.resolve()),'mask_sha256':sha(mask)})
    names={c["id"]:c["name"] for c in ctx.taxonomy["classes"]}
    data={**dataset_yaml(ctx,output),"names":names,"nc":len(names),"channels":3}
    ds=SemanticDataset(img_path=str(output/"images/train"),imgsz=512,batch_size=len(samples),augment=False,
                       hyp=get_cfg(),rect=False,cache=False,data=data,task="semantic")
    if len(ds)!=len(samples):raise ValueError('Framework sample count differs; use a fresh smoke-test output directory')
    batch=next(iter(DataLoader(ds,batch_size=len(samples),num_workers=0,collate_fn=ds.collate_fn)))
    tensors={k:{"shape":list(v.shape),"dtype":str(v.dtype)} for k,v in batch.items() if isinstance(v,torch.Tensor)}
    # Loader uses semantic_mask in installed Ultralytics; record actual keys rather than inventing a contract.
    masks=[v for k,v in batch.items() if isinstance(v,torch.Tensor) and ("mask" in k)]
    if not masks:
        raise ValueError("Framework minibatch has no semantic targets")
    valid=set(ctx.classes)|{255}
    for mask in masks:
        if set(torch.unique(mask).tolist())-valid:
            raise ValueError("Framework transform introduced invalid IDs")
    return {"samples":len(samples),"tensors":tensors,"trained_steps":0,
        'image_preparation_policy':TRAINING_IMAGE_POLICY,'prepared_images':prepared_images}


def readiness(ctx, allow_proposals=False):
    environment(ctx)
    candidates=[]
    approved_by_split={s:0 for s in ("train","val","test")}
    approved_samples=[]
    rows=ctx.pilot()
    by_sha={row['sha256']:row for row in rows}
    # Pending proposals are already audited and cannot establish approval. Read
    # only review metadata here, then fully validate actual approved candidates.
    for path in (ctx.dataset/'annotations/reviewed').glob('*.json'):
        draft=read_json(path)
        if draft.get('state')!='approved':continue
        if path.stem not in by_sha:raise ValueError('Approved review refers to an unknown source image')
        row=by_sha[path.stem]
        meta,_=preferred(ctx,row)
        if meta and meta["state"]=="approved" and review_valid(meta,row,meta["mask"],ctx.taxhash):
            approved_by_split[row["split"]]+=1
            approved_samples.append((row,meta,'semantic'))
            if row["split"]=="train": candidates.append((row,meta))
    blockers=[]
    if approved_samples:
        from tools.cvat_review.release_checks import verify_native_approvals
        try:verify_native_approvals(ctx,approved_samples)
        except Exception as exc:
            blockers.append('Native CVAT approval verification failed: '+str(exc))
            candidates=[]
    if not all(approved_by_split.values()):blockers.append("No approved human-reviewed masks in every split")
    receipt=ctx.dataset/"manifests/taxonomy_approval.json"
    taxreview=read_json(receipt) if receipt.exists() else {}
    if not (taxreview.get("taxonomy_sha256")==ctx.taxhash and taxreview.get("reviewer") and taxreview.get("approved_at")):
        blockers.append("Candidate taxonomy not yet human-approved")
    lock=ctx.dataset/"releases/approved_v1/release_lock.json"
    if not lock.exists():blockers.append("No frozen approved release")
    else:
        release=read_json(lock)
        release_manifest=lock.parent/"manifest.jsonl"
        if (not release.get("test_frozen") or release.get("taxonomy_sha256")!=ctx.taxhash
                or sha(release_manifest)!=release.get("manifest_sha256")):
            blockers.append("Frozen release metadata changed or taxonomy differs")
        else:
            for r in read_rows(release_manifest):
                if sha(r["image"])!=r["sha256"] or sha(r["mask"])!=r["mask_sha256"]:
                    blockers.append("Frozen release artifact changed");break
    if not candidates and allow_proposals:
        for row in rows:
            if row["split"]!="train":continue
            meta,_=preferred(ctx,row)
            if meta and (load_mask(meta["mask"],ctx.classes,(row["width"],row["height"]))!=255).any():
                candidates.append((row,meta))
            if len(candidates)>=2:break
    batch=None
    if candidates:
        batch=load_framework_batch(ctx,candidates[:2],ctx.dataset/("readiness_proposals" if allow_proposals else "readiness_approved"))
    else:blockers.append("No eligible real minibatch available")
    report={"created_at":now(),"framework_batch_loaded":batch is not None,"batch":batch,
            "proposal_smoke_only":allow_proposals,"approved_by_split":approved_by_split,
            "ready_for_training":not blockers and not allow_proposals,"blockers":blockers,"training_started":False,
            "note":"Proposal smoke test verifies IO/transform compatibility only; it does not approve targets."}
    write_json(ctx.reports/("readiness_proposals.json" if allow_proposals else "readiness.json"),report)
    return report

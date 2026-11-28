"""Optional offline adapter with snapshot and ADE20K channel verification."""
import importlib.metadata
from .common import sha, digest, read_json
from .generate_pseudomasks import propose_segformer


def propose(ctx, split=None, limit=None):
    cfg=dict(ctx.cfg["semantic"])
    path=ctx.path(cfg["checkpoint"])
    if not path.is_dir():raise ValueError("SegFormer needs a local Hugging Face snapshot directory")
    reference=read_json(ctx.root/"configs/segformer_b0_ade20k_source_config.json")["id2label"]
    actual=read_json(path/"config.json").get("id2label")
    if reference!=actual:raise ValueError("Snapshot channels differ from the verified ADE20K model taxonomy")
    files={str(p.relative_to(path)):sha(p) for p in path.rglob("*") if p.is_file()}
    if not any(p.endswith((".safetensors",".bin")) for p in files):raise ValueError("Snapshot lacks model weights")
    cfg.update(checkpoint_sha256=digest(files),snapshot_files=files,
               transformers=importlib.metadata.version("transformers"),mapping="ade20k_zero_based")
    rows=[r for r in ctx.pilot() if not split or r["split"]==split]
    if limit is not None:rows=rows[:limit]
    return propose_segformer(ctx,rows,cfg)

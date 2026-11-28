"""Importable SAM entrypoint; CLI: python -m tools.semantic_preparation sam."""
from .generate_pseudomasks import propose


def boxes_to_sam_masks(ctx, split=None, limit=None, backend=None):
    return propose(ctx,kind="sam",split=split,limit=limit,backend=backend)

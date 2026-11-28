"""Assistant edits preserve original evidence and never create human approvals."""
import numpy as np
import pytest

from test_full_segmentation import full
from test_semantic_preparation import add_proposals, project
from tools.semantic_preparation.assistant_corrections import apply_semantic_correction
from tools.semantic_preparation.common import read_json, sha


def test_assistant_edit_keeps_original_masks_and_stays_unapproved(full):
    add_proposals(full)
    row = full.pilot()[0]
    original = full.annotation_dir("semantic") / (row["sha256"] + ".png")
    before = sha(original)
    corrected = np.full((row["height"],row["width"]),7,dtype=np.uint8)
    corrected[20:,:] = 0
    result = apply_semantic_correction(full,row,corrected,operations=[{"operation":"fixture"}],note="Fixture visual correction")
    meta = read_json(full.dataset / "annotations/reviewed" / (row["sha256"] + ".json"))
    assert sha(original) == before
    assert meta["state"] == "pending_review" and meta["review"] is None
    assert not result["coverage_complete"] and not result["human_approved"]
    assert result["changed_pixels"] == 12*row["width"]
    assert sha(row["image"]) == row["sha256"]


def test_assistant_cannot_claim_complete_human_review(full):
    with pytest.raises(ValueError,match="cannot claim complete human review"):
        apply_semantic_correction(full,full.pilot()[0],np.zeros((32,48),dtype=np.uint8),
            operations=[],note="",coverage_complete=True)

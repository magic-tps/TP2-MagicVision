import json
import zipfile

import numpy as np
from PIL import Image
from pycocotools import mask as coco_masks
import pytest

from test_full_segmentation import full
from test_semantic_preparation import project
from tools.semantic_preparation.common import read_json,sha
from tools.semantic_preparation.import_instance_corrections import import_instances,decode_segmentation


def test_instance_correction_roundtrip_preserves_holes_and_stays_unapproved(full,tmp_path):
    row=full.pilot()[0]
    mask=np.zeros((row["height"],row["width"]),dtype=np.uint8)
    mask[3:20,4:25]=1
    mask[8:12,9:13]=0
    encoded=coco_masks.encode(np.asfortranarray(mask))
    encoded["counts"]=encoded["counts"].decode("ascii")
    coco={"images":[{"id":20,"file_name":row["sha256"]+".png","width":row["width"],"height":row["height"]}],
        "categories":[{"id":101,"name":"person"}],
        "annotations":[{"id":1,"image_id":20,"category_id":101,"segmentation":encoded}]}
    archive=tmp_path/"corrections.zip"
    with zipfile.ZipFile(archive,"w") as z:z.writestr("annotations/instances_default.json",json.dumps(coco))
    before=sha(row["image"])
    result=import_instances(full,archive)
    meta=read_json(full.dataset/"annotations/instance_corrections"/(row["sha256"]+".json"))
    assert result["images"]==result["instances"]==1
    assert meta["state"]=="pending_review" and meta["review"] is None and not meta["human_approved"]
    assert meta["instances"][0]["detection_class_id"]==0
    np.testing.assert_array_equal(np.array(Image.open(meta["instances"][0]["mask"])),mask)
    assert sha(row["image"])==before
    assert import_instances(full,archive)["records"][0]["resumed"]


@pytest.mark.parametrize("rle",[{"size":[32,48],"counts":[1]},
    {"size":[32,48],"counts":"!"},{"size":[1,1],"counts":"0"}])
def test_invalid_rle_is_rejected_before_native_decode(rle):
    with pytest.raises(ValueError):decode_segmentation(rle,32,48)


def test_polygon_decode_supports_manual_coco_edits():
    mask=decode_segmentation([[2,2,15,2,15,15,2,15]],32,48)
    assert mask[5,5]==1 and mask[20,20]==0

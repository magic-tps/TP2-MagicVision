"""Seven visually inspected, conservative floor-region drafts; no approval claims.

Regions cover only clearly visible interior floor. Remaining boundaries and all
other classes are still pending visual review. No source box is rasterized.
"""
from pathlib import Path
import json

import numpy as np
from PIL import Image,ImageDraw

from .full_dataset import FullContext
from .common import read_json,write_json,sha
from .import_cvat_annotations import preferred
from .assistant_corrections import apply_semantic_correction

# Normalized vertices were chosen after viewing these exact original images.
CASES={
 'firenet_0004':[(0,.24),(.05,.24),(.13,.34),(.29,.49),(.41,.60),(.47,.64),(.50,.72),(.67,.78),(.96,1),(0,1)],
 'firenet_0012':[(0,.607),(.25,.607),(.25,.73),(.72,.73),(.72,.61),(.82,.60),(.82,.56),(1,.56),(1,1),(0,1)],
 'trans10k_glass_validation-00000-of-00001_00093':[(0,.76),(.33,.76),(.67,.766),(.96,.755),(1,.765),(1,1),(0,1)],
 'openimages_campus_v4_1126ac02bda60eaa':[(.36,.73),(.683,.73),(.84,1),(.2,1)],
 'trans10k_glass_test-00000-of-00001_00258':[(.13,.70),(.79,.70),(.79,.79),(1,.79),(1,1),(0,1),(0,.91),(.13,.82)],
 'trans10k_glass_test-00000-of-00001_00341':[(0,.82),(.35,.82),(.37,.818),(.63,.818),(.65,.82),(1,.82),(1,1),(0,1)],
 'trans10k_glass_test-00000-of-00001_00386':[(0,.936),(1,.936),(1,1),(0,1)],
}


def repair(ctx):
    rows={r['id']:r for r in ctx.pilot()}
    records=[]
    for rid,vertices in CASES.items():
        row=rows[rid]
        prior,_=preferred(ctx,row)
        previous=read_json(ctx.reports/'correction_review'/(row['sha256']+'.json')) if (ctx.reports/'correction_review'/(row['sha256']+'.json')).exists() else {}
        if any(op.get('operation')=='visible_interior_floor_region_v1' for op in previous.get('operations',[])):
            records.append({'id':rid,'resumed':True});continue
        with Image.open(prior['mask']) as im:corrected=np.array(im)
        region=Image.new('L',(row['width'],row['height']))
        ImageDraw.Draw(region).polygon([(round(x*(row['width']-1)),round(y*(row['height']-1))) for x,y in vertices],fill=1)
        selected=np.array(region)==1
        # Restrict the label to the inspected visible region; no hidden surfaces.
        corrected[selected]=0
        operations=[{'operation':'visible_interior_floor_region_v1','class_id':0,'vertices_normalized':vertices,
                     'input_image_sha256':sha(row['image']),'pixels_in_region':int(selected.sum()),
                     'coverage':'partial conservative visible region; object/door edges avoided'}]
        result=apply_semantic_correction(ctx,row,corrected,operations=operations,
            note='Original visually inspected by assistant. Interior context is clear; region excludes foreground objects and door thresholds. Partial floor draft, not human ground truth.')
        records.append({'id':rid,'split':row['split'],'changed_pixels':result['changed_pixels'],'human_approved':False})
        print(rid,result['changed_pixels'],flush=True)
    write_json(ctx.reports/'training_visual_review/FLOOR_REPAIRS.json',records)
    return records


if __name__=='__main__':
    print(json.dumps(repair(FullContext(Path(__file__).resolve().parents[2]/'configs/segmentation_full.yaml')),indent=2))

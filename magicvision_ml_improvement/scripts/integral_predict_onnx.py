"""Inspect one image with the staged ADE150 ONNX model; outputs are not labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image,ImageOps
import torch
from ultralytics.data.augment import LetterBox

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'))
from integral_inference import decode_native_logits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=ROOT/'models/integral_l_ade150/semantic_fp32.onnx')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--raw-priority',action='store_true',help='Show raw priorities without the frozen640 trash filter')
    args=parser.parse_args()
    report=json.loads((args.model.parent/'export_report.json').read_text(encoding='utf-8'))
    if not report['parity_passed'] or hashlib.sha256(args.model.read_bytes()).hexdigest()!=report['onnx_sha256']:
        raise ValueError('Use the unchanged parity-verified FP32 export')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    rgb=np.array(ImageOps.exif_transpose(Image.open(args.image)).convert('RGB'))
    side=report['input_shape'][2]
    boxed=LetterBox((side,side),auto=False)(image=rgb)
    tensor=np.ascontiguousarray(boxed.transpose(2,0,1)[None]).astype(np.float32)/255
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(args.model),sess_options=options,providers=['CPUExecutionProvider'])
    logits=session.run(None,{'rgb_nchw_0_1':tensor})[0]
    torch.set_num_threads(2)
    policy_path=ROOT/'reports/integral_optimization_20261118/trash_component_validation/frozen_selection.json'
    policy=json.loads(policy_path.read_text(encoding='utf-8'))
    apply_policy=(not args.raw_priority and side==640 and policy['selection']['mode']=='native_L'
        and report['checkpoint_sha256']==policy['registered_plan']['L_weights_sha256'])
    native,priority,confidence=decode_native_logits(torch.from_numpy(logits),rgb.shape[:2],(side,side),with_confidence=apply_policy)
    Image.fromarray(native).save(out/'prediction_ade150.png');Image.fromarray(priority).save(out/'prediction_priority4_raw.png')
    review=priority.copy()
    if apply_policy:
        threshold=round(policy['selection']['threshold']*1000)
        bins=np.minimum((confidence*1000).astype(int),999)
        review[(priority==2)&(bins<threshold)]=255
    Image.fromarray(review).save(out/'prediction_priority4.png')
    palette=np.array([[0,0,0],[20,190,245],[30,230,90],[255,165,30],[185,80,235]],dtype=np.uint8)
    overlay=rgb.copy();visible=(review>0)&(review<5)
    overlay[visible]=(rgb[visible]*.4+palette[review[visible]]*.6).astype(np.uint8)
    Image.fromarray(overlay).save(out/'overlay.jpg',quality=92)
    (out/'PREDICTION_USAGE.json').write_text(json.dumps({'annotation_origin':'automatic_prediction_inspection_only',
        'training_eligible':False,'human_approved':False,'ground_truth':False,'source_image':str(args.image.resolve()),
        'model_sha256':report['onnx_sha256'],'class_names_ade150':report['classes'],
        'priority_names':['background','person','trash_can','stairs','door'],'unknown_id':255,
        'trash_policy_applied':apply_policy,'trash_policy_threshold':policy['selection']['threshold'] if apply_policy else None,
        'native150_output_is_raw':True,'other_priority_classes_are_raw':True,
        'android_integrated':False},indent=2),encoding='utf-8')
    print(str(out))


if __name__=='__main__':main()

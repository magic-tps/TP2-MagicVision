"""Apply the frozen threshold to the actual ONNX on all257 validation photos."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from ultralytics.data.augment import LetterBox

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'training'),str(ROOT/'scripts'),str(ROOT/'evaluation')]
from integral_inference import decode_native_logits
from verified_data import rows,read
from integral_trash_suite import one,statistics


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    report=ROOT/'reports/integral_optimization_20261118';validation=report/'trash_component_validation'
    frozen=read(validation/'frozen_selection.json');export=read(ROOT/'models/integral_l_ade150/export_report.json')
    assert frozen['selection']=={'mode':'native_L','threshold':.985,'imgsz':640}
    assert export['checkpoint_sha256']==frozen['registered_plan']['L_weights_sha256'] and export['parity_passed']
    path=Path(export['onnx']);assert sha(path)==export['onnx_sha256']
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    selected=[r for r in rows(ROOT/'datasets/verified_trash_train_v1/manifest.jsonl') if r['split']=='val']
    assert len(selected)==257
    torch.set_num_threads(2);records=[];mismatches=0;pixels=0;intersection=0;union=0
    for i,row in enumerate(selected):
        rgb=np.array(Image.open(row['image']).convert('RGB'));image=LetterBox((640,640),auto=False)(image=rgb)
        x=np.ascontiguousarray(image.transpose(2,0,1)[None]).astype(np.float32)/255
        raw=session.run(None,{'rgb_nchw_0_1':x})[0]
        native,_,confidence=decode_native_logits(torch.from_numpy(raw),rgb.shape[:2],(640,640),with_confidence=True)
        bins=np.minimum((confidence*1000).astype(int),999);mask=(native==138)&(bins>=985)
        with np.load(validation/'cache'/(row['id']+'__L.npz')) as old:reference=old['score_bins']>=985
        mismatches+=int((reference!=mask).sum());pixels+=mask.size
        intersection+=int((reference&mask).sum());union+=int((reference|mask).sum())
        records.append(one(mask,np.array(Image.open(row['mask']))==1,row))
        if i%50==0:print(f'Calibrated ONNX {i+1}/{len(selected)}',flush=True)
    metric=statistics(records);base=read(validation/'comparison.json')['baseline']
    passed=(metric['precision']>=.90 and metric['recall']>=.98*base['recall'] and metric['fp_pixels']<=base['fp_pixels']
        and metric['negative_image_positive_rate']<=base['negative_image_positive_rate'] and 1-mismatches/pixels>=.9999)
    result={'images':len(selected),'split':'val','onnx_sha256':sha(path),'frozen_selection_sha256':sha(validation/'frozen_selection.json'),
        'threshold':.985,'threshold_retuned':False,'metrics':metric,'pixel_agreement_pytorch':1-mismatches/pixels,
        'foreground_mask_iou_pytorch':intersection/max(union,1),'mismatched_pixels':mismatches,
        'calibrated_onnx_passed':passed,'test281_used':False,'physical_android_tested':False}
    (report/'calibrated_onnx_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    if not passed:raise RuntimeError('Calibrated ONNX gate failed')


if __name__=='__main__':main()

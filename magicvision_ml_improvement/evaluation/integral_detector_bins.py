"""Actual22-class detector trash_can10 against exhaustive original LVIS boxes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics.data.augment import LetterBox

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'evaluation')]
from verified_data import rows,read
from verified_trash_dataset import verify_parent_data
from integral_actual_detector_video import score


def main(model,output):
    records,prep=verify_parent_data(ROOT/'datasets/verified_lvis_trash_v1')
    admissible={r['parent_id'] for r in rows(ROOT/'datasets/verified_trash_train_v1/manifest.jsonl') if r['split']=='val'}
    selected=[r for r in records if r['id'] in admissible]
    assert len(selected)==257
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
    predictions={};truth={};ignored={};times=[]
    for i,row in enumerate(selected):
        rgb=np.array(Image.open(row['image']).convert('RGB'));h,w=rgb.shape[:2]
        image=LetterBox((640,640),auto=False)(image=rgb)
        tensor=np.ascontiguousarray(image.transpose(2,0,1)[None]).astype(np.float32)/255
        start=time.perf_counter();raw=session.run(None,{session.get_inputs()[0].name:tensor})[0][0];times.append(1000*(time.perf_counter()-start))
        gain=min(640/h,640/w);nh,nw=round(h*gain),round(w*gain)
        top,left=round((640-nh)/2-.1),round((640-nw)/2-.1)
        boxes=[]
        for value in raw:
            if not np.isfinite(value).all() or round(float(value[5]))!=10 or value[4]<=0:continue
            coordinates=value[:4].copy();coordinates[[0,2]]=(coordinates[[0,2]]-left)/gain/w;coordinates[[1,3]]=(coordinates[[1,3]]-top)/gain/h
            coordinates=np.clip(coordinates,0,1)
            if coordinates[2]>coordinates[0] and coordinates[3]>coordinates[1]:boxes.append([*coordinates.tolist(),float(value[4])])
        predictions[row['id']]=boxes
        truth[row['id']]=np.array([[x/w,y/h,(x+bw)/w,(y+bh)/h] for x,y,bw,bh in row['target_boxes']]).reshape(-1,4)
        ignored[row['id']]=np.zeros((0,4))
        if i%50==0:print(f'Actual trash detector {i+1}/{len(selected)}',flush=True)
    fixed={str(c):score(predictions,truth,ignored,.5,c) for c in (.3,.5,.6,.7)}
    ap=[score(predictions,truth,ignored,float(level),0.0)['ap101'] for level in np.linspace(.5,.95,10)]
    negative=[r['id'] for r in selected if r['verified_negative']]
    result={'images':len(selected),'source_manifest_sha256':prep['manifest_sha256'],'model':str(Path(model).resolve()),
        'model_sha256':hashlib.sha256(Path(model).read_bytes()).hexdigest(),'class_id':10,'class_name':'trash_can',
        'ground_truth':'Original human LVIS category23 bboxes, exhaustive positive photos and explicit negatives only',
        'ap50':ap[0],'ap50_95':float(np.mean(ap)),'fixed_thresholds':fixed,
        'negative_images':len(negative),'negative_photo_detection_rate_at_0.3':float(np.mean([any(p[4]>=.3 for p in predictions[sid]) for sid in negative])),
        'desktop_ort_threads':4,'desktop_network_median_ms':float(np.median(times[5:])),
        'scope':'Validation-only object boxes, different from pixel segmentation metrics; Python reference preprocessor matching documented tensor convention.',
        'threshold_tuned':False,'test281_used':False,'campus_validated':False,'android_device_tested':False}
    Path(output).write_text(json.dumps(result,indent=2),encoding='utf-8')
    Path(output).with_suffix('.predictions.json').write_text(json.dumps(predictions),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT.parent/'01_app_magicvision_final/app_flutter_magicvision/assets/models/best.onnx')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/integral_optimization_20261118/actual_trash_detector.json')
    args=parser.parse_args();main(args.model,args.output)

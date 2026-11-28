"""Fixed paired detector evaluation on public MOT human boxes, host ORT only."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/integral_optimization_20261118/actual_detector_video'


def overlaps(box,boxes):
    box=np.asarray(box,dtype=float)
    boxes=np.asarray(boxes,dtype=float)
    if not len(boxes):return np.zeros(0)
    inter=np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0).prod(1)
    area=np.maximum(box[2:]-box[:2],0).prod();others=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1)
    return inter/np.maximum(area+others-inter,1e-12)


def score(predictions,truth,ignored,iou=.5,confidence=.30):
    ordered=[];support=sum(len(v) for v in truth.values())
    for key,values in predictions.items():
        used=set();gt=truth[key];ignore=ignored[key]
        for pred in sorted(values,key=lambda r:r[4],reverse=True):
            if pred[4]<confidence:continue
            match=overlaps(pred[:4],gt)
            choices=[i for i,v in enumerate(match) if v>=iou and i not in used]
            if choices:
                best=max(choices,key=lambda i:match[i]);used.add(best);ordered.append((pred[4],1,0))
            elif len(ignore) and overlaps(pred[:4],ignore).max()>=iou:continue
            else:ordered.append((pred[4],0,1))
    ordered.sort(reverse=True,key=lambda r:r[0])
    tp=int(sum(v[1] for v in ordered));fp=int(sum(v[2] for v in ordered));fn=support-tp
    cumulative=np.cumsum(np.array([[r[1],r[2]] for r in ordered],dtype=float).reshape(-1,2),axis=0)
    if len(cumulative):
        recall=cumulative[:,0]/max(support,1);precision=cumulative[:,0]/np.maximum(cumulative.sum(1),1)
        ap=float(np.mean([precision[recall>=level].max(initial=0) for level in np.linspace(0,1,101)]))
    else:ap=0.0
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(tp+fp,1),'recall':tp/max(support,1),
            'f1':2*tp/max(2*tp+fp+fn,1),'ap101':ap,'ground_truth_boxes':support}


def run(model=None,output=None):
    plan=json.loads((REPORT/'plan.json').read_text());records=json.loads((REPORT/'prepared_pairs.json').read_text())
    truths={};ignores={}
    for source in plan['sources']:
        gt=np.loadtxt(source['gt'],delimiter=',',ndmin=2)
        for row in plan['frames']:
            if row['sequence']!=source['sequence']:continue
            key=(row['sequence'],row['frame']);visible=gt[gt[:,0]==row['frame']]
            dimensions=np.array([source['gt_width'],source['gt_height'],source['gt_width'],source['gt_height']])
            a=[];b=[]
            for item in visible:
                x,y,w,h=item[2:6];box=np.clip(np.array([x,y,x+w,y+h])/dimensions,0,1)
                (a if item[6]==1 and item[7]==1 else b).append(box)
            truths[key]=np.array(a).reshape(-1,4);ignores[key]=np.array(b).reshape(-1,4)
    path=Path(model) if model else ROOT.parent/'01_app_magicvision_final/app_flutter_magicvision/assets/models/best.onnx'
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    predictions={'before':{},'after':{}};timings=[]
    for i,row in enumerate(records):
        data=np.fromfile(row['tensor_u8'],dtype=np.uint8).reshape(1,3,640,640).astype(np.float32)/255
        start=time.perf_counter();raw=session.run(None,{session.get_inputs()[0].name:data})[0][0];timings.append(1000*(time.perf_counter()-start))
        boxes=[]
        for detection in raw:
            if not np.isfinite(detection).all() or round(float(detection[5]))!=0 or detection[4]<=0:continue
            coordinates=detection[:4].copy()
            coordinates[[0,2]]=(coordinates[[0,2]]-row['pad_left'])/row['gain']/row['width']
            coordinates[[1,3]]=(coordinates[[1,3]]-row['pad_top'])/row['gain']/row['height']
            coordinates=np.clip(coordinates,0,1)
            if coordinates[2]<=coordinates[0] or coordinates[3]<=coordinates[1]:continue
            boxes.append([*coordinates.tolist(),float(detection[4])])
        predictions[row['variant']][(row['sequence'],row['frame'])]=boxes
        if i%35==0:print(f'Actual detector video {i+1}/{len(records)}',flush=True)
    summaries={}
    for variant,values in predictions.items():
        overall=score(values,truths,ignores,.5,.30)
        aps=[score(values,truths,ignores,float(level),0.0)['ap101'] for level in np.linspace(.5,.95,10)]
        overall['ap50_person']=aps[0];overall['ap50_95_person']=float(np.mean(aps))
        overall['by_sequence']={source['sequence']:score({k:v for k,v in values.items() if k[0]==source['sequence']},
            {k:v for k,v in truths.items() if k[0]==source['sequence']},{k:v for k,v in ignores.items() if k[0]==source['sequence']},.5,.30) for source in plan['sources']}
        summaries[variant]=overall
    result={'model':str(path.resolve()),'frames_per_variant':len(truths),'raw_confidence_threshold':.30,'match_iou':.5,
        'scope':'Actual detector person0 on70 sampled public video frames; custom AP101/MOT-ignore handling, not official COCO/MOT score or full22-class evaluation.',
        'ground_truth':'Original MOT valid human class1 boxes; other marked classes ignored when overlapping.',
        'model_weights_changed':bool(model),'threshold_tuned':False,'results':summaries,
        'desktop_network_median_ms':float(np.median(timings[5:])), 'desktop_network_p95_ms':float(np.percentile(timings[5:],95)),
        'android_device_tested':False,'campus_validated':False}
    target=Path(output) if output else REPORT/'actual_detector_comparison.json'
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    (target.with_suffix('.predictions.json')).write_text(json.dumps({variant:[{'sequence':k[0],'frame':k[1],'boxes':v} for k,v in values.items()] for variant,values in predictions.items()}),encoding='utf-8')
    print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args();run(args.model,args.output)

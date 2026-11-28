"""Export native semantic logits and verify desktop ORT/PyTorch parity.

Never exports label argmax in place of logits and never writes Android assets.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'training'),str(ROOT/'scripts')]
from integral_inference import decode_native_logits
from verified_data import read,rows,POLICY


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


class Logits(torch.nn.Module):
    def __init__(self,network):
        super().__init__();self.network=network
    def forward(self,x):
        value=self.network(x)
        return value[0] if isinstance(value,(tuple,list)) else value


def export(weights,output,imgsz=640):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    model=YOLO(str(weights),task='semantic')
    names=list(model.names.values())
    if len(names)!=150 or names[138]!='ashcan':raise ValueError('Unexpected native ADE150 contract')
    wrapper=Logits(model.model.cpu().float().eval()).eval()
    dummy=torch.zeros(1,3,imgsz,imgsz)
    path=out/'semantic_fp32.onnx'
    with torch.inference_mode():
        shape=list(wrapper(dummy).shape)
        torch.onnx.export(wrapper,dummy,str(path),input_names=['rgb_nchw_0_1'],output_names=['native_class_logits'],
            opset_version=17,dynamo=False,do_constant_folding=True)
    graph=onnx.load(str(path));onnx.checker.check_model(graph)
    properties={'task':'semantic','classes':json.dumps(names),'input_spec':'RGB NCHW float32 /255, OpenCV INTER_LINEAR letterbox padding114',
                'output_spec':'Uncollapsed native ADE150 floating logits; bilinear reconstruction before argmax',
                'checkpoint_sha256':sha(weights),'android_integrated':'false'}
    onnx.helper.set_model_props(graph,properties);onnx.save(graph,str(path))
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    selected=[r for r in rows(ROOT/'datasets/verified_ade150_v1/manifest.jsonl') if r['split']=='val'][:4]
    checks=[];inputs=[]
    for row in selected:
        assert sha(row['image'])==row['sha256']
        rgb=np.array(Image.open(row['image']).convert('RGB'))
        boxed=LetterBox((imgsz,imgsz),auto=False)(image=rgb)
        tensor=np.ascontiguousarray(boxed.transpose(2,0,1)[None]).astype(np.float32)/255
        inputs.append(tensor)
        with torch.inference_mode():expected=wrapper(torch.from_numpy(tensor)).numpy()
        actual=session.run(None,{'rgb_nchw_0_1':tensor})[0]
        delta=np.abs(expected-actual)
        native_a,_,_=decode_native_logits(torch.from_numpy(expected),rgb.shape[:2],(imgsz,imgsz))
        native_b,_,_=decode_native_logits(torch.from_numpy(actual),rgb.shape[:2],(imgsz,imgsz))
        agreement=float(np.mean(native_a==native_b))
        check={'id':row['id'],'photo_sha256':row['sha256'],'max_abs_logit_error':float(delta.max()),
               'mean_abs_logit_error':float(delta.mean()),'native_pixel_agreement':agreement}
        check['passed']=check['max_abs_logit_error']<1e-3 and check['mean_abs_logit_error']<1e-4 and agreement>=.9999
        checks.append(check)
    timings={}
    for threads in (2,4):
        options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
        candidate=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        for _ in range(3):candidate.run(None,{'rgb_nchw_0_1':inputs[0]})
        values=[]
        for i in range(20):
            start=time.perf_counter();candidate.run(None,{'rgb_nchw_0_1':inputs[i%4]});values.append(1000*(time.perf_counter()-start))
        timings[str(threads)]={'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95))}
    result={'at':datetime.now(timezone.utc).isoformat(),'checkpoint':str(Path(weights).resolve()),'checkpoint_sha256':sha(weights),
        'onnx':str(path),'onnx_sha256':sha(path),'onnx_bytes':path.stat().st_size,'input_shape':[1,3,imgsz,imgsz],
        'output_shape':shape,'output_is_logits':True,'opset':17,'onnx_checker_passed':True,
        'parity_checks':checks,'parity_passed':all(r['passed'] for r in checks),
        'desktop_cpu_network_latency':timings,'onnxruntime_version':ort.__version__,'torch_version':torch.__version__,
        'source_policy_sha256':sha(POLICY),'classes':names,'ignore_label':255,
        'decoder':'training/integral_inference.py decode_native_logits; class chunks16; align_corners=False; undo letterbox; argmax150; optional priority lookup',
        'staged_only':True,'android_integrated':False,'android_detector_contract_compatible':False,'phone_validated':False,
        'latency_scope':'Desktop CPU network only, concurrently with GPU-training host work; excludes decoding and does not estimate Android FPS.',
        'license':'AGPL-3.0 source Ultralytics; retained models/semantic_preparation/ultralytics_license.txt'}
    (out/'export_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if not result['parity_passed']:raise ValueError('Export parity gate failed; artifact is not approved')
    print(json.dumps({'parity_passed':True,'onnx_bytes':result['onnx_bytes'],'desktop_latency':timings}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--imgsz',type=int,default=640);args=parser.parse_args()
    export(args.weights,args.output,args.imgsz)

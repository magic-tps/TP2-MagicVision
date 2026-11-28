"""Static QDQ experiment calibrated on original TRAIN photographs only."""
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
from onnxruntime.quantization import CalibrationDataReader,quantize_static,QuantFormat,QuantType,CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
import torch
from ultralytics.data.augment import LetterBox

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'training'),str(ROOT/'scripts'),str(ROOT/'evaluation')]
from verified_data import read,rows
from integral_inference import decode_native_logits
from integral_suite import counts,metrics,NAMES


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def tensor(row):
    assert sha(row['image'])==row['sha256']
    rgb=np.array(Image.open(row['image']).convert('RGB'))
    boxed=LetterBox((640,640),auto=False)(image=rgb)
    return np.ascontiguousarray(boxed.transpose(2,0,1)[None]).astype(np.float32)/255,rgb.shape[:2]


class Reader(CalibrationDataReader):
    def __init__(self,selected):self.selected=iter(selected)
    def get_next(self):
        row=next(self.selected,None)
        return {'rgb_nchw_0_1':tensor(row)[0]} if row else None


def run(source,output,conv_only=False):
    source=Path(source);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    report=read(source.parent/'export_report.json')
    if sha(source)!=report['onnx_sha256'] or not report['parity_passed']:raise ValueError('Unverified source export')
    data=rows(ROOT/'datasets/verified_ade150_replay_v2/manifest.jsonl')
    train=[r for r in data if r['split']=='train']
    rng=np.random.default_rng(20261118)
    selected=[train[i] for i in rng.choice(len(train),32,replace=False)]
    plan={'at':datetime.now(timezone.utc).isoformat(),'calibration_images':[{'id':r['id'],'sha256':r['sha256']} for r in selected],
          'calibration_split':'train only','validation_used_for_calibration':False,'source_onnx_sha256':sha(source),
          'format':'QDQ','activation':'QInt8','weights':'QInt8 perchannel','method':'MinMax',
          'operator_coverage':'Conv only' if conv_only else 'ORT supported quantizable operators',
          'acceptance':'native150 and priority4 mIoU drop<=0.002; priority-class IoU drop<=0.01; interleaved CPU median improves',
          'test_used':False,'android_integration':False}
    (out/'quantization_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    preprocessed=out/'preprocessed_fp32.onnx';quantized=out/'semantic_int8_qdq.onnx'
    quant_pre_process(source,preprocessed,skip_symbolic_shape=True)
    quantize_static(preprocessed,quantized,Reader(selected),quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,
        op_types_to_quantize=['Conv'] if conv_only else None,
        calibrate_method=CalibrationMethod.MinMax,calibration_providers=['CPUExecutionProvider'],
        extra_options={'ActivationSymmetric':False,'WeightSymmetric':True})
    onnx.checker.check_model(onnx.load(str(quantized)))
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    fp=ort.InferenceSession(str(source),sess_options=options,providers=['CPUExecutionProvider'])
    qp=ort.InferenceSession(str(quantized),sess_options=options,providers=['CPUExecutionProvider'])
    input_name=qp.get_inputs()[0].name
    validation=[r for r in rows(ROOT/'datasets/verified_ade150_v1/manifest.jsonl') if r['split']=='val']
    timings={'fp32':[],'int8':[]}
    example=tensor(validation[0])[0]
    for session in (fp,qp):
        for _ in range(3):session.run(None,{input_name:example})
    for i in range(20):
        for key,session in [('fp32',fp),('int8',qp)] if i%2 else [('int8',qp),('fp32',fp)]:
            start=time.perf_counter();session.run(None,{input_name:example});timings[key].append(1000*(time.perf_counter()-start))
    torch.set_num_threads(2)
    cm=np.zeros((150,150),dtype=np.int64);pc=np.zeros((5,5),dtype=np.int64)
    agrees=[];priority_lut=np.zeros(256,dtype=np.uint8);priority_lut[255]=255
    for n,p in {12:1,138:2,53:3,59:3,14:4,58:4}.items():priority_lut[n]=p
    (out/'predictions').mkdir()
    for i,row in enumerate(validation):
        x,shape=tensor(row)
        logits=qp.run(None,{input_name:x})[0]
        prediction,priority,_=decode_native_logits(torch.from_numpy(logits),shape,(640,640))
        truth=np.array(Image.open(row['mask']))
        cm+=counts(prediction,truth,150);pc+=counts(priority,priority_lut[truth],5)
        Image.fromarray(prediction).save(out/'predictions'/(row['id']+'.png'))
        reference=np.array(Image.open(ROOT/'reports/integral_optimization_20261118/l_native640/predictions'/(row['id']+'.png')))
        agrees.append(float(np.mean(prediction==reference)))
        if i%50==0:print(f'INT8 validation {i+1}/{len(validation)}',flush=True)
    native=metrics(cm,report['classes']);priority=metrics(pc,NAMES)
    baseline=read(ROOT/'reports/integral_optimization_20261118/l_native640/metrics.json')
    delta_native=native['miou_all_declared_classes']-baseline['ade150']['miou_all_declared_classes']
    delta_priority=priority['priority4_miou']-baseline['priority4']['priority4_miou']
    t={k:{'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95))} for k,v in timings.items()}
    passed=(delta_native>=-.002 and delta_priority>=-.002 and
        all(priority['classes'][c]['iou']>=baseline['priority4']['classes'][c]['iou']-.01 for c in NAMES[1:])
        and t['int8']['median_ms']<t['fp32']['median_ms'])
    result={'onnx':str(quantized.resolve()),'onnx_sha256':sha(quantized),'bytes':quantized.stat().st_size,
        'ade150':native,'priority4':priority,'native150_miou_delta':delta_native,'priority4_miou_delta':delta_priority,
        'mean_image_pixel_agreement_fp32':float(np.mean(agrees)),'interleaved_cpu_network_latency':t,
        'accepted_for_staging':bool(passed),'staged_only':True,'android_integrated':False,'phone_validated':False,
        'validation_images':len(validation),'test_used':False,'calibration_train_only':True,
        'latency_scope':'Same host2threads/interleaved; concurrent GPU training host load; no Android FPS claim.'}
    (out/'quantization_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['bytes','native150_miou_delta','priority4_miou_delta','interleaved_cpu_network_latency','accepted_for_staging']}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--conv-only',action='store_true')
    args=parser.parse_args();run(args.source,args.output,args.conv_only)

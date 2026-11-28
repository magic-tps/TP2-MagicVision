"""Run the real unchanged Android graphs on before/after/reference tensors.

Desktop network parity and RAM measurements only, never Android performance
or object accuracy estimates. The source photo has no campus22 box reference.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import psutil

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/integral_optimization_20261118'


def iou(a,b):
    intersection=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
    aa=np.maximum(a[2:]-a[:2],0).prod();bb=np.maximum(b[2:]-b[:2],0).prod()
    return float(intersection/max(aa+bb-intersection,1e-12))


def match(reference,candidate):
    a=reference[0][reference[0,:,4]>=.30];b=candidate[0][candidate[0,:,4]>=.30]
    options=sorted([(iou(x[:4],y[:4]),i,j) for i,x in enumerate(a) for j,y in enumerate(b) if round(x[5])==round(y[5])],reverse=True)
    used_a=set();used_b=set();values=[]
    for overlap,i,j in options:
        if overlap>=.50 and i not in used_a and j not in used_b:
            used_a.add(i);used_b.add(j);values.append((overlap,float(abs(a[i,4]-b[j,4]))))
    return {'reference_boxes_at_0.30':len(a),'candidate_boxes_at_0.30':len(b),'matched_same_class_iou_at_least_0.5':len(values),
        'mean_matched_iou':float(np.mean([v[0] for v in values])) if values else None,
        'mean_matched_confidence_difference':float(np.mean([v[1] for v in values])) if values else None}


def main():
    folder=REPORT/'android_preprocessing_tensors'
    inputs={name:np.fromfile(folder/file,dtype='<f4').reshape(1,3,640,640)
        for name,file in {'before':'ade_before.f32','after':'ade_after.f32','reference':'ade_opencv_reference.f32'}.items()}
    for value in inputs.values():assert np.isfinite(value).all() and value.min()>=0 and value.max()<=1
    graphs=ROOT.parent/'01_app_magicvision_final/app_flutter_magicvision/assets/models'
    process=psutil.Process();result={}
    for task,name in [('detection','best.onnx'),('depth','yolo26m-depth.onnx')]:
        path=graphs/name
        before=process.memory_info().rss
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        loaded=process.memory_info().rss
        input_name=session.get_inputs()[0].name
        output={k:session.run(None,{input_name:v})[0] for k,v in inputs.items()}
        for _ in range(3):session.run(None,{input_name:inputs['reference']})
        durations=[]
        for _ in range(12):
            start=time.perf_counter();session.run(None,{input_name:inputs['reference']});durations.append((time.perf_counter()-start)*1000)
        entry={'model':name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'input_shape':session.get_inputs()[0].shape,
            'output_shape':list(output['reference'].shape),'desktop_cpu_threads':4,
            'network_median_ms':float(np.median(durations)),'network_p95_ms':float(np.percentile(durations,95)),
            'resident_mib_before_session':before/2**20,'resident_mib_after_session':loaded/2**20,
            'resident_mib_after_inference':process.memory_info().rss/2**20,
            'memory_note':'Process RSS snapshots include allocator history and loaded libraries; not peak or Android RAM.'}
        for variant in ('before','after'):
            if task=='detection':entry[variant+'_vs_reference']=match(output['reference'],output[variant])
            else:
                delta=np.abs(output[variant]-output['reference'])
                entry[variant+'_vs_reference']={'raw_output_mae':float(delta.mean()),'raw_output_max_abs':float(delta.max()),'distance_accuracy_measured':False}
        result[task]=entry
        del session
    report={'scope':'Real APK model graphs on host CPU and same photo tensors; no campus22 GT boxes or physical Android measurements.',
        'onnxruntime_version':ort.__version__,'cpu':'Intel Core i9-14900K','concurrent_gpu_training_host_load':True,
        'results':result,'android_device_tested':False,'object_detection_accuracy_measured':False}
    target=REPORT/'android_actual_graph_host_comparison.json'
    target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()

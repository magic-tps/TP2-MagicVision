"""Low-cost pretrained COCO person alternative; never replace campus22 assets."""
import hashlib
import json
from pathlib import Path
import ssl
import subprocess
import sys
import urllib.request

import onnxruntime as ort
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'models/integral_person_coco26n'


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    url='https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt'
    target=OUT/'yolo26n.pt'
    with urllib.request.urlopen(url,context=ssl.create_default_context(),timeout=60) as response:payload=response.read()
    if len(payload)<1000000:raise ValueError('Unexpected checkpoint payload')
    target.write_bytes(payload)
    torch.set_num_threads(2)
    model=YOLO(str(target),task='detect')
    assert len(model.names)==80 and model.names[0]=='person'
    exported=Path(model.export(format='onnx',imgsz=640,batch=1,device='cpu',opset=17,simplify=False,nms=False,dynamic=False))
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(exported),sess_options=options,providers=['CPUExecutionProvider'])
    output=session.get_outputs()[0].shape
    if output!=[1,300,6]:raise ValueError('Candidate output needs a separate decoder; not silently reinterpreted')
    report={'source_url':url,'checkpoint_sha256':hashlib.sha256(payload).hexdigest(),
        'onnx_sha256':hashlib.sha256(exported.read_bytes()).hexdigest(),'onnx_bytes':exported.stat().st_size,
        'class_contract':'Original COCO80; only person0 evaluated on MOT human boxes',
        'android_detector_contract_compatible':False,'android_integrated':False,'locally_trained':False,
        'license':'AGPL-3.0','models_original_unchanged':True}
    (OUT/'provenance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    result=subprocess.run([sys.executable,str(ROOT/'evaluation/integral_actual_detector_video.py'),'--model',str(exported),
        '--output',str(ROOT/'reports/integral_optimization_20261118/actual_detector_video/coco26n_comparison.json')],cwd=ROOT)
    if result.returncode:raise RuntimeError('Person candidate evaluation failed')


if __name__=='__main__':main()

"""Controlled human-source fine-tuning after the warmup and decoder audit."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'training')]
from verified_ade150 import VerifiedTrainer
from verified_point_loss import VerifiedPointLoss
from verified_data import verify_dataset, read, POLICY
from integral_ade_replay import verify_dataset as verify_replay
from public_priority_segmentation import sha, save_json


def train(data, output, epochs=6, batch=12, lr=1e-5, pretrained=None):
    data = Path(data).resolve()
    prepared = read(data.parent / 'preparation.json')
    verifier = verify_replay if prepared['task'] == 'ADE150_dense_human_only_replay' else verify_dataset
    _, records, preparation = verifier(data)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable; no CPU training claimed')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    weights = Path(pretrained).resolve() if pretrained else ROOT / 'models/semantic_preparation/yolo26s-sem-ade20k.pt'
    pinned = {'yolo26s-sem-ade20k.pt':'feb2bd47eed6f721a4588213c670ccdad69c0ba29b4b5f97892df222b18c6c3a',
              'yolo26l-sem-ade20k.pt':'65ecf5868462685379ef9ef4f1c484867980c3736cd299cf0665b2d25c49235d'}
    if weights.name not in pinned or sha(weights) != pinned[weights.name]:
        raise ValueError('Only the audited original ADE source checkpoints are allowed')
    model = YOLO(str(weights), task='semantic')
    arguments = dict(data=str(data), epochs=epochs, patience=4, batch=batch, imgsz=640,
        device=0, workers=4, optimizer='AdamW', lr0=lr, lrf=.1, warmup_epochs=1,
        warmup_bias_lr=0.0, weight_decay=.0001, freeze=10, amp=True, seed=20261118,
        deterministic=False, cache=False, mosaic=0.0, mixup=0.0, copy_paste=0.0,
        degrees=0.0, translate=.02, scale=.10, perspective=0.0, fliplr=.5, flipud=0.0,
        hsv_h=.01, hsv_s=.15, hsv_v=.15, cls_pw=.25,
        project=str(out), name='fit', exist_ok=False, plots=False, save=True, save_period=2)
    started = time.monotonic()
    save_json(out / 'protocol.json', {'at':datetime.now(timezone.utc).isoformat(),
        'hypothesis':'Remove the inherited 0.1 bias warmup shock; replay experiment additionally restores omitted original ADE contexts.',
        'arguments':arguments,'pretrained_sha256':sha(weights),'data_preparation':preparation,
        'source_policy_sha256':sha(POLICY),'automatic_targets':0,'assistant_targets':0,
        'campus_images':0,'test_used':False,'warmup_bias_fix':True,
        'checkpoint_selection':'Full native150 prediction then grouped priority4 mIoU at validation input resolution',
        'checkpoint_limitations':'Final original-resolution external evaluation is separate; checkpoint fitness is computed on resized validation masks.'})
    def criterion(trainer):
        trainer.model.criterion = VerifiedPointLoss(trainer.model)
    def progress(trainer):
        save_json(out / 'status.json', {'status':'training','epoch_completed':trainer.epoch+1,
            'max_epochs':epochs,'elapsed_seconds':time.monotonic()-started,
            'metrics':{k:float(v) for k,v in trainer.metrics.items()},
            'automatic_targets':0,'test_used':False})
    model.add_callback('on_train_start', criterion)
    model.add_callback('on_fit_epoch_end', progress)
    save_json(out / 'status.json', {'status':'starting','verified_images':len(records)})
    try:
        model.train(trainer=VerifiedTrainer, **arguments)
    except BaseException as exc:
        save_json(out / 'status.json', {'status':'failed','error':str(exc),'elapsed_seconds':time.monotonic()-started})
        raise
    result={'status':'trained','best_weights':str(out/'fit/weights/best.pt'),
        'elapsed_seconds':time.monotonic()-started,'epochs_requested':epochs,
        'automatic_targets':0,'test_used':False,'deployed':False,'phone_validated':False}
    save_json(out/'status.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--epochs',type=int,default=6)
    parser.add_argument('--batch',type=int,default=12)
    parser.add_argument('--lr',type=float,default=1e-5)
    parser.add_argument('--pretrained',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        prepared=read(args.data.parent/'preparation.json')
        verifier=verify_replay if prepared['task']=='ADE150_dense_human_only_replay' else verify_dataset
        print(json.dumps(verifier(args.data)[2],indent=2))
    else:
        if args.output is None:parser.error('Training requires --output with a fresh experiment directory')
        print(json.dumps(train(args.data,args.output,args.epochs,args.batch,args.lr,args.pretrained),indent=2))

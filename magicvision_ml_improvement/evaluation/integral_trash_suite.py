"""Validation-only calibrated bin/component comparisons; frozen negative audit.

Previously viewed LVIS test281 is intentionally unavailable to this runner.
Cached decision features use float32 inference; float16 maps are visual aids.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import io
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'training'), str(ROOT / 'evaluation')]
from verified_data import read, rows, POLICY, ADE_ARCHIVE, ADE_SHA
from verified_trash_dataset import verify_dataset
from verified_evaluate import BinaryTrashPredictor
from priority_inference import PriorityPredictor, model_sha
from integral_inference import NativeSemanticPredictor
from integral_component_veto import component_features, apply_component_features


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def statistics(records):
    counts = np.array([[r['tp'], r['fp'], r['fn']] for r in records], dtype=np.int64)
    tp, fp, fn = counts.sum(0)
    p, r = float(tp / max(tp + fp, 1)), float(tp / max(tp + fn, 1))
    negative = [r for r in records if r['negative']]
    return {'precision':p,'recall':r,'iou':float(tp/max(tp+fp+fn,1)),
        'f1':float(2*tp/max(2*tp+fp+fn,1)), 'tp_pixels':int(tp),'fp_pixels':int(fp),'fn_pixels':int(fn),
        'negative_images':len(negative),'negative_image_positive_rate':float(np.mean([r['fp']>=8 for r in negative])) if negative else 0.0}


def one(pred, truth, row):
    return {'id':row['id'],'negative':bool(row['verified_negative']),
        'tp':int((pred & truth).sum()),'fp':int((pred & ~truth).sum()),'fn':int((~pred & truth).sum())}


def eligible(candidate, baseline):
    return (candidate['precision'] >= baseline['precision'] and candidate['precision'] >= .90
        and candidate['recall'] >= .98 * baseline['recall'] and candidate['fp_pixels'] <= baseline['fp_pixels']
        and candidate['negative_image_positive_rate'] <= baseline['negative_image_positive_rate'] + 1e-12)


def paired_interval(a, b):
    aa=np.array([[r['tp'],r['fp'],r['fn']] for r in a],dtype=np.int64)
    bb=np.array([[r['tp'],r['fp'],r['fn']] for r in b],dtype=np.int64)
    assert [r['id'] for r in a] == [r['id'] for r in b]
    rng=np.random.default_rng(20261118)
    values=[]
    for _ in range(2000):
        index=rng.integers(0,len(aa),len(aa))
        ap,af,an=aa[index].sum(0); bp,bf,bn=bb[index].sum(0)
        values.append([bp/max(bp+bf,1)-ap/max(ap+af,1),bp/max(bp+bn,1)-ap/max(ap+an,1)])
    return {'precision_delta_95_percent':np.percentile(np.array(values)[:,0],[2.5,97.5]).tolist(),
            'recall_delta_95_percent':np.percentile(np.array(values)[:,1],[2.5,97.5]).tolist(),
            'unit':'whole photograph, paired resampling','resamples':2000}


def accepted_baseline(predictor, rgb):
    labels,confidence,_=predictor.predict(rgb)
    return (labels==2) & (np.minimum((confidence*1000).astype(np.int32),999)>=553)


def known_reference_pixels(prediction, reference):
    if prediction.shape!=reference.shape:
        raise ValueError('Prediction and original reference geometry differ')
    return prediction & (reference!=255)


def validate(experts, output):
    _, all_rows, preparation=verify_dataset(ROOT/'datasets/verified_trash_train_v1/dataset.yaml')
    selected=[r for r in all_rows if r['split']=='val']
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'cache').mkdir()
    grid_path=ROOT/'reports/integral_optimization_20261118/component_veto_grid.json'
    grid=read(grid_path)['grid']
    background=ROOT/'datasets/verified_ade150_replay_v2/background_audit.jsonl'
    registered={'at':datetime.now(timezone.utc).isoformat(),'selection_split':'val','images':len(selected),
        'expert_sha256':{name:sha(path) for name,path in experts.items()},'component_grid_sha256':sha(grid_path),
        'background_audit_manifest_sha256':sha(background),'source_policy_sha256':sha(POLICY),
        'data_manifest_sha256':preparation['manifest_sha256'],'historical_test281_used':False,
        'alternatives':['frozen baseline','frozen old pixel veto0.05','whole-component registered18grid perexpert',
                        'official L native ashcan confidence thresholds0.001..0.999'],
        'L_weights_sha256':'65ecf5868462685379ef9ef4f1c484867980c3736cd299cf0665b2d25c49235d',
        'gate':'P>=max(90%,baselineP); recall>=98%baseline; FPpixels and negative-photo positive rate cannot increase',
        'pretraining_overlap_cannot_be_excluded':True}
    save(out/'registered_plan.json',registered)
    cases={'baseline':[]}
    definitions={'baseline':{'mode':'baseline'}}
    baseline=PriorityPredictor(ROOT/'configs/priority4_consensus_v1.json')
    for i,row in enumerate(selected):
        rgb=np.array(Image.open(row['image']).convert('RGB'))
        truth=np.array(Image.open(row['mask']))==1
        mask=accepted_baseline(baseline,rgb)
        cases['baseline'].append(one(mask,truth,row))
        np.savez_compressed(out/'cache'/(row['id']+'.npz'),baseline=mask,truth=truth)
        if i%50==0:print(f'Trash baseline {i+1}/{len(selected)}',flush=True)
    del baseline
    torch.cuda.empty_cache()
    for name,weights in experts.items():
        predictor=BinaryTrashPredictor(weights)
        for setting in grid:
            key=f"{name}:component:{setting['feature']}:{setting['cutoff']}"
            cases[key]=[];definitions[key]={'mode':'component','expert':name,**setting}
        pixel_key=name+':pixel:0.05'
        cases[pixel_key]=[];definitions[pixel_key]={'mode':'pixel','expert':name,'cutoff':.05}
        maximum_error=0.0
        for i,row in enumerate(selected):
            cache_path=out/'cache'/(row['id']+'.npz')
            with np.load(cache_path) as cache:
                mask,truth=cache['baseline'],cache['truth']
            rgb=np.array(Image.open(row['image']).convert('RGB'))
            probability=predictor.predict(rgb)
            labels,features=component_features(mask,probability)
            features_json=out/'cache'/(row['id']+'__'+name+'_features.json')
            save(features_json,features)
            pixel=mask & (np.minimum((probability*1000).astype(int),999)>=50)
            cases[pixel_key].append(one(pixel,truth,row))
            for setting in grid:
                key=f"{name}:component:{setting['feature']}:{setting['cutoff']}"
                prediction=apply_component_features(labels,features,**setting)
                cases[key].append(one(prediction,truth,row))
            reduced=probability.astype(np.float16)
            maximum_error=max(maximum_error,float(np.abs(probability-reduced.astype(np.float32)).max()))
            np.savez_compressed(out/'cache'/(row['id']+'__'+name+'.npz'),probability_visualization_float16=reduced,
                                component_labels=labels,pixel_veto=pixel)
            if i%50==0:print(f'Trash {name} {i+1}/{len(selected)}',flush=True)
        save(out/(name+'_cache_spec.json'),{'decision_features_from_float32':True,'visualization_probability_float16_max_error':maximum_error,
            'model_sha256':sha(weights),'pixel_veto_decision_stored_exactly':True})
        del predictor
        torch.cuda.empty_cache()
    # Native L is an independent semantic alternative, calibrated only on val.
    native=NativeSemanticPredictor(ROOT/'models/semantic_preparation/yolo26l-sem-ade20k.pt',imgsz=640)
    hist=np.zeros((2,1000),dtype=np.int64);negative_hists=[];per_image_hists=[]
    for i,row in enumerate(selected):
        rgb=np.array(Image.open(row['image']).convert('RGB'))
        truth=np.array(Image.open(row['mask']))==1
        pred=native.predict(rgb,with_confidence=True)
        score=np.where(pred.native==138,pred.confidence,0.0)
        bins=np.minimum((score*1000).astype(int),999)
        all_count=np.bincount(bins.ravel(),minlength=1000);tp_count=np.bincount(bins[truth],minlength=1000)
        image_hist=np.stack((all_count,tp_count));hist+=image_hist;per_image_hists.append(image_hist)
        if row['verified_negative']:negative_hists.append(all_count)
        np.savez_compressed(out/'cache'/(row['id']+'__L.npz'),score_bins=bins.astype(np.uint16))
        if i%50==0:print(f'Trash native L {i+1}/{len(selected)}',flush=True)
    del native;torch.cuda.empty_cache()
    from verified_evaluate import histogram_metrics
    support=sum(r['tp']+r['fn'] for r in cases['baseline'])
    p,r,fpr,predicted,tp=histogram_metrics(hist,support,np.array(negative_hists))
    base_stats=statistics(cases['baseline'])
    feasible=np.flatnonzero((np.arange(1000)>0)&(p>=max(.90,base_stats['precision']))&
        (r>=.98*base_stats['recall'])&((predicted-tp)<=base_stats['fp_pixels'])&
        (fpr<=base_stats['negative_image_positive_rate']+1e-12))
    if len(feasible):cut=int(feasible[np.argmax(r[feasible])])
    else:
        f1=np.divide(2*p*r,p+r,out=np.zeros(1000),where=p+r>0);f1[0]=-1;cut=int(f1.argmax())
    key='native_L:'+str(cut/1000)
    cases[key]=[];definitions[key]={'mode':'native_L','threshold':cut/1000,'imgsz':640}
    for row,image_hist in zip(selected,per_image_hists):
        tp_i=int(image_hist[1,cut:].sum());pred_i=int(image_hist[0,cut:].sum())
        cases[key].append({'id':row['id'],'negative':row['verified_negative'],'tp':tp_i,'fp':pred_i-tp_i,
                           'fn':int(np.array(Image.open(row['mask'])).sum())-tp_i})
    result_rows={name:{**statistics(records),'definition':definitions[name]} for name,records in cases.items()}
    for name,value in result_rows.items():value['passed']=name!='baseline' and eligible(value,base_stats)
    acceptable=[name for name,value in result_rows.items() if value['passed']]
    winner=max(acceptable,key=lambda name:(result_rows[name]['recall'],-result_rows[name]['fp_pixels'])) if acceptable else 'baseline'
    result={'registered_plan_sha256':sha(out/'registered_plan.json'),'split':'val','images':len(selected),
        'baseline':base_stats,'alternatives':result_rows,'selected_name':winner,'selected':result_rows[winner],
        'selected_definition':definitions[winner],'paired_uncertainty':paired_interval(cases['baseline'],cases[winner]),
        'test281_used':False,'deployed':False,'campus_validated':False,'android_validated':False}
    save(out/'comparison.json',result)
    save(out/'per_image.json',cases)
    frozen={'frozen_at':datetime.now(timezone.utc).isoformat(),'selection_comparison_sha256':sha(out/'comparison.json'),
        'selection':definitions[winner],'selected_name':winner,'expert_paths':{k:str(Path(v).resolve()) for k,v in experts.items()},
        'registered_plan':registered,'background_audit_predictions_seen':False,'test281_used':False}
    save(out/'frozen_selection.json',frozen)
    create_visuals(out,selected,cases,winner,definitions[winner])
    print(json.dumps({'selected':winner,'baseline':base_stats,'candidate':result_rows[winner]}),flush=True)
    return result


def create_visuals(out,selected,cases,winner,definition):
    records={r['id']:r for r in selected}
    baseline={r['id']:r for r in cases['baseline']};chosen={r['id']:r for r in cases[winner]}
    improved=sorted(records,key=lambda sid:baseline[sid]['fp']-chosen[sid]['fp'],reverse=True)[:4]
    lost=sorted(records,key=lambda sid:chosen[sid]['fn']-baseline[sid]['fn'],reverse=True)[:4]
    false=sorted(records,key=lambda sid:chosen[sid]['fp'],reverse=True)[:4]
    missed=sorted(records,key=lambda sid:chosen[sid]['fn'],reverse=True)[:4]
    ids=list(dict.fromkeys(improved+lost+false+missed))
    save(out/'visual_selection.json',{'rule':'First4 ranked by FP reduction, FN increase, remaining FP, remaining FN; deterministic source-ID tie order',
                                    'image_ids':ids,'selected':winner})
    (out/'visuals').mkdir()
    for sid in ids:
        row=records[sid];rgb=np.array(Image.open(row['image']).convert('RGB'))
        with np.load(out/'cache'/(sid+'.npz')) as cache:base,truth=cache['baseline'],cache['truth']
        if definition['mode']=='component':
            expert=definition['expert']
            with np.load(out/'cache'/(sid+'__'+expert+'.npz')) as cache:labels=cache['component_labels']
            candidate=apply_component_features(labels,read(out/'cache'/(sid+'__'+expert+'_features.json')),
                definition['feature'],definition['cutoff'],definition['min_area'])
        elif definition['mode']=='pixel':
            with np.load(out/'cache'/(sid+'__'+definition['expert']+'.npz')) as cache:candidate=cache['pixel_veto']
        elif definition['mode']=='native_L':
            with np.load(out/'cache'/(sid+'__L.npz')) as cache:candidate=cache['score_bins']>=round(definition['threshold']*1000)
        else:candidate=base
        panels=[]
        for title,mask in [('RGB',None),('Human reference',truth),('Frozen baseline',base),('Selected',candidate)]:
            colored=rgb.copy()
            if mask is not None:colored[mask]=(colored[mask]*.45+np.array([0,230,120])*.55).astype(np.uint8)
            panel=Image.fromarray(colored);panel.thumbnail((400,320))
            canvas=Image.new('RGB',(400,350),'white');canvas.paste(panel,(0,26));ImageDraw.Draw(canvas).text((8,6),title,fill='black');panels.append(canvas)
        combined=Image.new('RGB',(1600,380),'white')
        for index,panel in enumerate(panels):combined.paste(panel,(400*index,25))
        ImageDraw.Draw(combined).text((8,5),sid+' | '+winner,fill='black')
        combined.save(out/'visuals'/(sid+'.jpg'),quality=90)


def background_audit(selection,manifest,output):
    frozen=read(selection)
    comparison=Path(selection).parent/'comparison.json'
    if sha(comparison)!=frozen['selection_comparison_sha256']:
        raise ValueError('Validation selection evidence changed')
    if sha(manifest)!=frozen['registered_plan']['background_audit_manifest_sha256']:
        raise ValueError('Background audit differs from registered unseen photographs')
    if sha(POLICY)!=frozen['registered_plan']['source_policy_sha256']:
        raise ValueError('Source policy changed after selection')
    for name,path in frozen['expert_paths'].items():
        if sha(path)!=frozen['registered_plan']['expert_sha256'][name]:raise ValueError('Expert changed after threshold freeze')
    if sha(ADE_ARCHIVE)!=ADE_SHA:raise ValueError('Official ADE archive changed')
    selected=rows(manifest)
    # Verify against the original annotation pixels before opening this audit.
    from verified_data import remap_ade150
    with zipfile.ZipFile(ADE_ARCHIVE) as archive:
        for row in selected:
            if row['source_split']!='validation' or row['priority_classes']:
                raise ValueError('Audit must contain source-original additional ADE negatives')
            source=archive.read(row['source_mask_member'])
            expected=remap_ade150(np.array(Image.open(io.BytesIO(source))))
            actual=np.array(Image.open(row['mask']))
            if not np.array_equal(expected,actual) or np.any(actual==138):raise ValueError('Invalid negative ground truth')
            if sha(row['image'])!=row['sha256'] or sha(row['mask'])!=row['mask_sha256']:
                raise ValueError('Audit photograph or mask changed')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    definition=frozen['selection']
    baseline=PriorityPredictor(ROOT/'configs/priority4_consensus_v1.json')
    expert=None;native=None
    if definition['mode'] in ('component','pixel'):expert=BinaryTrashPredictor(frozen['expert_paths'][definition['expert']])
    if definition['mode']=='native_L':native=NativeSemanticPredictor(ROOT/'models/semantic_preparation/yolo26l-sem-ade20k.pt')
    before=[];after=[];unknown_pixels=0;unknown_images=0
    for i,row in enumerate(selected):
        rgb=np.array(Image.open(row['image']).convert('RGB'))
        original=accepted_baseline(baseline,rgb)
        if definition['mode']=='component':
            labels,features=component_features(original,expert.predict(rgb))
            candidate=apply_component_features(labels,features,definition['feature'],definition['cutoff'],definition['min_area'])
        elif definition['mode']=='pixel':candidate=original & (expert.predict(rgb)>=definition['cutoff'])
        elif definition['mode']=='native_L':
            value=native.predict(rgb,with_confidence=True)
            bins=np.minimum((value.confidence*1000).astype(int),999)
            candidate=(value.native==138)&(bins>=round(definition['threshold']*1000))
        else:candidate=original
        # ADE is dense but may still contain explicitly unannotated pixels.
        # Absence of ashcan in known labels does not make those void pixels
        # verified negatives. Exclude them from both methods before scoring.
        reference=np.array(Image.open(row['mask']))
        unknown_pixels+=int((reference==255).sum())
        unknown_images+=int(np.any(reference==255))
        original=known_reference_pixels(original,reference)
        candidate=known_reference_pixels(candidate,reference)
        before.append({'id':row['id'],'positive_pixels':int(original.sum())})
        after.append({'id':row['id'],'positive_pixels':int(candidate.sum())})
        if i%50==0:print(f'Frozen negative audit {i+1}/{len(selected)}',flush=True)
    summarize=lambda rr:{'false_positive_pixels':sum(r['positive_pixels'] for r in rr),
        'negative_photo_positive_rate':float(np.mean([r['positive_pixels']>=8 for r in rr])),
        'negative_photos_with_>=8_positive_pixels':sum(r['positive_pixels']>=8 for r in rr)}
    result={'at':datetime.now(timezone.utc).isoformat(),'images':len(selected),'selection':definition,
        'selection_sha256':sha(selection),'manifest_sha256':sha(manifest),
        'threshold_frozen_before_predictions':True,'baseline':summarize(before),'candidate':summarize(after),
        'scope':'Known annotated regions of source-original ADE photographs without ashcan labels; void255 excluded. No positive recall or pixel precision estimate is possible.',
        'unknown_pixels_excluded':unknown_pixels,'images_with_unknown_pixels':unknown_images,
        'test281_used':False,'threshold_retuned':False,'deployed':False}
    result['false_positive_audit_passed']=(result['candidate']['false_positive_pixels']<=result['baseline']['false_positive_pixels']
        and result['candidate']['negative_photo_positive_rate']<=result['baseline']['negative_photo_positive_rate'])
    save(out/'comparison.json',result);save(out/'per_image.json',{'baseline':before,'candidate':after})
    print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    validation=sub.add_parser('validate');validation.add_argument('--expert',action='append',required=True)
    validation.add_argument('--output',type=Path,required=True)
    audit=sub.add_parser('background-audit');audit.add_argument('--selection',type=Path,required=True)
    audit.add_argument('--manifest',type=Path,required=True);audit.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='validate':
        experts=dict(value.split('=',1) for value in args.expert)
        validate(experts,args.output)
    else:background_audit(args.selection,args.manifest,args.output)

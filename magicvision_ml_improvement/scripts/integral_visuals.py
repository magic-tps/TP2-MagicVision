"""Cached-mask analysis: paired comparisons, boundaries and reproducible figures."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'evaluation')]
from verified_data import rows,read
from integral_suite import lut,boundary_counts,boundary_metrics,paired_compare


def main():
    cv2.setNumThreads(2)
    report=ROOT/'reports/integral_optimization_20261118'
    selected=[r for r in rows(ROOT/'datasets/verified_ade150_v1/manifest.jsonl') if r['split']=='val']
    mapping=lut()
    runs=[p for p in report.iterdir() if p.is_dir() and (p/'metrics.json').is_file()]
    for directory in runs:
        metadata=read(directory/'metrics.json')
        if metadata.get('boundary_definition_version')==2:continue
        boundary=[]
        for row in selected:
            original=np.array(Image.open(directory/'predictions'/(row['id']+'.png')))
            prediction=mapping[original] if metadata['decoder']=='native' else original
            truth=mapping[np.array(Image.open(row['mask']))]
            boundary.append(boundary_counts(prediction,truth))
        backup=directory/'metrics_before_boundary_mask_fix.json'
        if not backup.exists():backup.write_bytes((directory/'metrics.json').read_bytes())
        metadata['boundary_priority']=boundary_metrics(np.array(boundary).sum(0))
        metadata['boundary_definition_version']=2
        metadata['boundary_note']='Contours extracted before ignore masking; no fabricated ignored-hole contours. IoU/counts/latencies unchanged.'
        (directory/'metrics.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    baseline=report/'s_native640_retry';candidate=report/'l_native640'
    paired_compare(baseline,candidate,report/'paired_s_vs_l_priority.json')
    aa=np.load(baseline/'per_image.npz')['native_counts'];bb=np.load(candidate/'per_image.npz')['native_counts']
    rng=np.random.default_rng(20261118);delta=[]
    for _ in range(2000):
        index=rng.integers(0,len(aa),len(aa))
        means=[]
        for data in (aa,bb):
            tp,pred,true=data[index].sum(0);union=pred+true-tp
            means.append(np.divide(tp,union,out=np.zeros(150),where=union>0).mean())
        delta.append(means[1]-means[0])
    (report/'paired_s_vs_l_native150.json').write_text(json.dumps({'delta_95_percent_paired_image_bootstrap':np.percentile(delta,[2.5,97.5]).tolist(),
        'resamples':2000,'unit':'whole photograph','selection_split':'val','independent_test':False},indent=2),encoding='utf-8')
    # Keep the original640 comparison for its paired statistics; show the
    # subsequently selected higher-resolution candidate in the visual gallery.
    visual_candidate=(report/'x_native640' if (report/'x_native640/metrics.json').exists()
        else report/'l_native768' if (report/'l_native768/metrics.json').exists() else candidate)
    visual_side=read(visual_candidate/'metrics.json')['imgsz']
    visual_scale='X' if visual_candidate.name.startswith('x_') else 'L'
    a={r['id']:r for r in rows(baseline/'per_image.jsonl')};b={r['id']:r for r in rows(visual_candidate/'per_image.jsonl')}
    picks=[]
    for name in ('person','trash_can','stairs','door'):
        present=[r['id'] for r in selected if b[r['id']]['priority_classes'][name]['support_pixels']>0]
        picks.extend(sorted(present,key=lambda sid:b[sid]['priority_classes'][name]['iou']-a[sid]['priority_classes'][name]['iou'],reverse=True)[:1])
        picks.extend(sorted(present,key=lambda sid:b[sid]['priority_classes'][name]['fn_pixels'],reverse=True)[:1])
        picks.extend(sorted(a,key=lambda sid:b[sid]['priority_classes'][name]['fp_pixels'],reverse=True)[:1])
    picks=list(dict.fromkeys(picks))
    source={r['id']:r for r in selected}
    visual=report/'semantic_visuals';visual.mkdir(exist_ok=True)
    palette=np.array([[0,0,0],[20,190,245],[30,230,90],[255,165,30],[185,80,235]],dtype=np.uint8)
    for sid in picks:
        row=source[sid];rgb=np.array(Image.open(row['image']).convert('RGB'))
        truth=mapping[np.array(Image.open(row['mask']))]
        pa=mapping[np.array(Image.open(baseline/'predictions'/(sid+'.png')))];pb=mapping[np.array(Image.open(visual_candidate/'predictions'/(sid+'.png')))]
        panels=[]
        for title,labels in [('RGB original',None),('Referencia humana',truth),('YOLO26-S nativo640',pa),(f'YOLO26-{visual_scale} nativo{visual_side}',pb)]:
            pixels=rgb.copy()
            if labels is not None:
                foreground=(labels>0)&(labels<5)
                pixels[foreground]=(pixels[foreground]*.4+palette[labels[foreground]]*.6).astype(np.uint8)
                pixels[labels==255]=(pixels[labels==255]*.25).astype(np.uint8)
            frame=Image.fromarray(pixels);frame.thumbnail((400,320))
            panel=Image.new('RGB',(400,350),'white');panel.paste(frame,(0,26));ImageDraw.Draw(panel).text((8,6),title,fill='black');panels.append(panel)
        canvas=Image.new('RGB',(1600,400),'white')
        for i,panel in enumerate(panels):canvas.paste(panel,(400*i,25))
        draw=ImageDraw.Draw(canvas);draw.text((8,5),sid,fill='black')
        draw.text((8,382),'cyan:person | green:trash can | orange:stairs | purple:door | dark:unannotated',fill='black')
        canvas.save(visual/(sid+'.jpg'),quality=91)
    (visual/'selection.json').write_text(json.dumps({'rule':'Per priority class: maximum IoU improvement, maximum remaining FN, maximum remaining FP; stable source order on ties',
        'images':picks,'reference':'s_native640_retry','candidate':visual_candidate.name,'test_used':False},indent=2),encoding='utf-8')
    html='<html><meta charset="utf-8"><title>MagicVision validation masks</title><body><h1>Original human masks and native predictions</h1><p>Validation only; selected by fixed error-ranking rule.</p>'
    html+=''.join(f'<h2>{sid}</h2><img style="max-width:100%" src="{sid}.jpg">' for sid in picks)+'</body></html>'
    (visual/'index.html').write_text(html,encoding='utf-8')
    print('Cached boundary audit and visual cases:',len(runs),len(picks),flush=True)


if __name__=='__main__':main()

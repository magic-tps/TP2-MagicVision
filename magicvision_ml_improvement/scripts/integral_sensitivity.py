"""Keep the580 benchmark and separately assess known pretraining overlaps."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'evaluation')]
from verified_data import read,rows
from integral_suite import metrics,NAMES


def miou(counts):
    tp,pred,true=counts.sum(0);union=pred+true-tp
    return float(np.divide(tp,union,out=np.zeros(150),where=union>0).mean())


def main():
    report=ROOT/'reports/integral_optimization_20261118'
    prepared=read(ROOT/'datasets/verified_ade150_replay_v2/preparation.json')
    ids=prepared['fixed_val_excluded_from_training_validation']
    result=[]
    for path in sorted(report.glob('*/metrics.json')):
        item=read(path)
        if item['decoder']!='native':continue
        records=rows(path.parent/'per_image.jsonl')
        keep=np.array([r['id'] not in ids for r in records])
        with np.load(path.parent/'per_image.npz') as data:
            native=data['native_counts'];priority=data['priority_matrices']
            assert abs(miou(native)-item['ade150']['miou_all_declared_classes'])<1e-12
            result.append({'run':path.parent.name,'fixed_benchmark_images':len(records),'sensitivity_images':int(keep.sum()),
                'native150_miou_580':miou(native),'native150_miou_577':miou(native[keep]),
                'priority4_miou_580':item['priority4']['priority4_miou'],
                'priority4_miou_577':metrics(priority[keep].sum(0),NAMES)['priority4_miou']})
    value={'excluded_known_near_duplicate_validation_ids':ids,'original_benchmark_changed':False,
        'reason':'Sensitivity only: upstream pretraining may have seen train near-duplicates of these validation photos. New fine-tuning excludes all cross-fold pairs.',
        'thresholds_or_models_selected_using_this_sensitivity':False,'results':result}
    (report/'pretraining_overlap_sensitivity.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print('Sensitivity completed; unchanged benchmark retained:',len(result),'models')


if __name__=='__main__':main()

"""Serial GPU experiment schedule with immutable run directories and logs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/integral_optimization_20261118'
RUNS = ROOT / 'training/semantic_runs'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stage(name, arguments, expected):
    if Path(expected).is_file():
        value = read(expected)
        if value.get('status') == 'trained' or 'priority4' in value:
            return
        raise ValueError(f'Existing stage is incomplete: {name}')
    command = [sys.executable, *[str(v) for v in arguments]]
    (REPORT / 'training_cycle_status.json').write_text(json.dumps({'stage':name,'status':'running',
        'command':command,'test_used':False,'at':datetime.now(timezone.utc).isoformat()},indent=2),encoding='utf-8')
    print('Starting', name, flush=True)
    with (REPORT / (name+'.log')).open('w',encoding='utf-8') as log:
        result = subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        (REPORT / 'training_cycle_status.json').write_text(json.dumps({'stage':name,'status':'failed',
            'exit_code':result.returncode,'test_used':False,'at':datetime.now(timezone.utc).isoformat()},indent=2),encoding='utf-8')
        raise RuntimeError(f'{name} failed with exit{result.returncode}')
    if not Path(expected).is_file():
        raise RuntimeError(f'{name} did not produce its declared evidence')
    print('Completed',name,flush=True)


def evaluate(name, weights, imgsz=640):
    target = REPORT / name
    stage(name,[ROOT/'evaluation/integral_suite.py','--weights',weights,'--output',target,'--imgsz',imgsz],target/'metrics.json')


def main():
    waiting = RUNS / 'integral_warmup_fix_s_v1/status.json'
    while True:
        state = read(waiting)
        if state['status']=='trained':break
        if state['status'] in ('failed','interrupted'):raise RuntimeError('First warmup control did not complete')
        time.sleep(3)
    evaluate('warmup_fixed_s_native640',RUNS/'integral_warmup_fix_s_v1/fit/weights/best.pt')
    evaluate('bias_restore_s_native640',RUNS/'integral_bias_restore/weights/bias_restored.pt')
    specialist = RUNS/'integral_trash_warmup_s_v2'
    stage('trash_warmup_train',[ROOT/'training/verified_trash_train.py','--data',ROOT/'datasets/verified_trash_train_v1/dataset.yaml',
        '--output',specialist,'--epochs',6],specialist/'status.json')
    data = ROOT/'datasets/verified_ade150_replay_v2/dataset.yaml'
    for name,pretrained,epochs,lr in (
        ('integral_replay_s_v1','yolo26s-sem-ade20k.pt',6,'0.00001'),
        ('integral_replay_l_v1','yolo26l-sem-ade20k.pt',4,'0.000002')):
        output=RUNS/name
        stage(name,[ROOT/'training/integral_train.py','--data',data,'--output',output,'--epochs',epochs,
                    '--lr',lr,'--pretrained',ROOT/'models/semantic_preparation'/pretrained],output/'status.json')
        evaluate(name+'_native640',output/'fit/weights/best.pt')
    # All evaluation comparisons and thresholds use validation, never old test281.
    trash_output = REPORT/'trash_component_validation'
    stage('trash_component_validation',[ROOT/'evaluation/integral_trash_suite.py','validate',
        '--expert','old='+str(RUNS/'verified_trash_s_v1/fit/weights/best.pt'),
        '--expert','warmup='+str(specialist/'fit/weights/best.pt'),
        '--output',trash_output],trash_output/'comparison.json')
    (REPORT/'training_cycle_status.json').write_text(json.dumps({'status':'completed','test_used':False,
        'at':datetime.now(timezone.utc).isoformat()},indent=2),encoding='utf-8')


if __name__=='__main__':main()

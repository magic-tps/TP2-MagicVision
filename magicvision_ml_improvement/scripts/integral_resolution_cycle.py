"""Wait for the serial GPU cycle and run the registered L resolution study."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/integral_optimization_20261118'


def main():
    while True:
        status=json.loads((REPORT/'training_cycle_status.json').read_text())
        if status['status']=='completed':break
        if status['status']=='failed':raise RuntimeError('Previous GPU cycle failed; inspect before continuing')
        time.sleep(3)
    config=json.loads((ROOT/'configs/integral_cycle2_resolution.json').read_text())
    assert not config['test_used']
    for side in config['input_sizes']:
        target=REPORT/('l_native'+str(side))
        if (target/'metrics.json').exists():continue
        command=[sys.executable,str(ROOT/'evaluation/integral_suite.py'),'--weights',str(ROOT/config['weights']),
            '--output',str(target),'--imgsz',str(side)]
        with (REPORT/('l_native'+str(side)+'.log')).open('w',encoding='utf-8') as stream:
            result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'L resolution{side} failed')
        print('L resolution completed',side,flush=True)
    (REPORT/'resolution_cycle_status.json').write_text(json.dumps({'status':'completed','test_used':False}),encoding='utf-8')


if __name__=='__main__':main()

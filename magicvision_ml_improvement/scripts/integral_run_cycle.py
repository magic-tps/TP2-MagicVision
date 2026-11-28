"""Run the registered inference ablations serially on one GPU; never touch test."""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/integral_optimization_20261118'


def main():
    config = json.loads((ROOT / 'configs/integral_cycle1.json').read_text(encoding='utf-8'))
    assert not config['test_opening_allowed']
    OUT.mkdir(parents=True, exist_ok=True)
    for item in config['experiments']:
        target = OUT / item['name']
        if (target / 'metrics.json').exists():
            print('Already evaluated:', item['name'], flush=True)
            continue
        if target.exists():
            raise FileExistsError(f'Incomplete output needs review, not overwrite: {target}')
        command = [sys.executable, str(ROOT / 'evaluation/integral_suite.py'), '--weights', str(ROOT / item['weights']),
                   '--output', str(target), '--imgsz', str(item['imgsz'])]
        (OUT / 'cycle_status.json').write_text(json.dumps({'status':'evaluating','experiment':item,
            'command':command,'at':datetime.now(timezone.utc).isoformat(),'test_used':False},indent=2),encoding='utf-8')
        with (OUT / (item['name'] + '.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Evaluation failed: {item['name']}, code{result.returncode}")
        metric = json.loads((target / 'metrics.json').read_text(encoding='utf-8'))
        print(item['name'], metric['priority4']['priority4_miou'], metric['ade150']['miou_all_declared_classes'], flush=True)
    (OUT / 'cycle_status.json').write_text(json.dumps({'status':'inference_cycle_completed',
        'at':datetime.now(timezone.utc).isoformat(),'test_used':False},indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()

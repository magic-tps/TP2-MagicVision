"""Read inference metadata only; retain aggregate timings, never camera images."""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

APP = Path(__file__).resolve().parents[2]


def collect(label, count):
    result = subprocess.run(
        ['adb', 'shell', 'run-as', 'com.example.mi_app', 'cat',
         'files/experiments/inference.jsonl'],
        capture_output=True, text=True, check=True, encoding='utf-8',
    )
    rows = []
    for line in result.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if label == 'after' and not isinstance(event.get('depth_skipped'), bool):
            continue  # Earlier builds cannot enter the new-version sample.
        if event.get('status') == 'success' and event.get('inference_mode') == 'local':
            rows.append(event)
    rows = rows[-count:]
    if not rows:
        raise RuntimeError('No successful local samples')

    def summary(events):
        timings = {}
        for key in ['total_ms', 'capture_ms', 'image_preparation_ms',
                    'preprocess_ms', 'inference_ms', 'depth_ms', 'postprocess_ms']:
            values = [r[key] for r in events if isinstance(r.get(key), (int, float))]
            if values:
                timings[key] = {'median': round(statistics.median(values), 3),
                                'min': round(min(values), 3), 'max': round(max(values), 3)}
        return {'samples': len(events), 'timings': timings}

    report = {
        'label': label, 'build_mode': 'debug',
        'first_timestamp': rows[0]['timestamp'], 'last_timestamp': rows[-1]['timestamp'],
        'model_hashes': sorted({r['onnx_sha256'] for r in rows}),
        'depth_model_hashes': sorted({r['depth_onnx_sha256'] for r in rows}),
        'all': summary(rows),
        'without_detections': summary([r for r in rows if r.get('detections_count') == 0]),
        'with_detections': summary([r for r in rows if r.get('detections_count', 0) > 0]),
        'estimated_distance_samples': sum(
            any(d.get('depth_status') == 'estimated' for d in r.get('detections', []))
            for r in rows),
        'distance_speech_samples': sum('aproximadamente' in r.get('cerm_description', '') for r in rows),
        'note': 'Short camera sample, scenes are uncontrolled; not an accuracy or sustained-performance benchmark.',
    }
    target = APP / 'tools/local_inference/artifacts' / f'phone_latency_{label}.json'
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['before', 'after'])
    parser.add_argument('--count', type=int, default=10)
    args = parser.parse_args()
    collect(args.label, args.count)

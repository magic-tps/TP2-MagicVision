"""Paired detector evaluation on frozen, fully reviewed images using app cutoffs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from campus22_schema import CLASSES, sha, save_json, read_labels
from evaluate_models import match, xyxy

PRIORITY = {0, 5, 10, 13, 14}
CAMPUS = set(range(22)) - {8, 9, 19, 21}


def score(records, thresholds, enabled):
    counts = [Counter() for _ in CLASSES]
    for row in records:
        truth = [g for g in row['truth'] if g['class_id'] in enabled]
        predictions = [p for p in row['predictions'][:100] if p['class_id'] in enabled
                       and p['confidence'] > float(np.float32(thresholds[CLASSES[p['class_id']]]))]
        matches, used = match(predictions, truth)
        for prediction, ok in matches:
            counts[prediction['class_id']]['tp' if ok else 'fp'] += 1
        for index, item in enumerate(truth):
            if index not in used:
                counts[item['class_id']]['fn'] += 1
    def metrics(v):
        tp, fp, fn = v['tp'], v['fp'], v['fn']
        return {**dict(v), 'precision': tp / (tp + fp) if tp + fp else None,
                'recall': tp / (tp + fn) if tp + fn else None,
                'f0_5': 1.25 * tp / (1.25 * tp + fp + .25 * fn) if tp + fp + fn else None}
    total = Counter()
    for c in enabled:
        total.update(counts[c])
    return {'micro': metrics(total), 'classes': {CLASSES[c]: metrics(counts[c]) for c in sorted(enabled)}}


def evaluate(baseline, candidate, data, policy_path, output, split='val', device=None):
    import torch
    from ultralytics import YOLO
    root = Path(data).resolve().parent
    prep = json.loads((root / 'preparation.json').read_text(encoding='utf-8'))
    if sha(root / 'manifest.jsonl') != prep['manifest_sha256']:
        raise ValueError('Reviewed manifest changed')
    rows = [json.loads(line) for line in (root / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = [r for r in rows if r['split'] == split]
    for row in rows:
        if sha(row['image']) != row['sha256'] or sha(row['label']) != row['label_sha256']:
            raise ValueError('Held-out content changed')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2 if device == 'cpu' else 4)
    policy = json.loads(Path(policy_path).read_text(encoding='utf-8'))
    result = {'split': split, 'images': len(rows), 'same_images_sha256': [r['sha256'] for r in rows],
              'human_reviewed': True, 'imgsz': 640, 'rect': False, 'iou_match': .5,
              'policy_sha256': sha(policy_path), 'thresholds_identical': True, 'phone_validated': False,
              'device': str(device if device is not None else (0 if torch.cuda.is_available() else 'cpu'))}
    for label, weights in (('baseline', baseline), ('candidate', candidate)):
        network = YOLO(str(weights), task='detect')
        if list(network.names.values()) != CLASSES:
            raise ValueError('Detector taxonomy mismatch')
        records = []
        for index, row in enumerate(rows):
            prediction = network.predict(row['image'], imgsz=640, rect=False, conf=.001, max_det=100,
                                         device=device if device is not None else (0 if torch.cuda.is_available() else 'cpu'), verbose=False)[0]
            record = {'sha256': row['sha256'], 'truth': [{'class_id': b[0], 'bbox': xyxy(b[1:])}
                                                      for b in read_labels(row['label'])],
                      'predictions': [{'class_id': int(b.cls.item()), 'confidence': float(b.conf.item()),
                                       'bbox': b.xyxyn[0].tolist()} for b in prediction.boxes]}
            records.append(record)
            if index % 50 == 0:
                print(f'{label}: {index + 1}/{len(rows)}', flush=True)
        (out / (label + '_predictions.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
        result[label] = {'checkpoint': str(Path(weights).resolve()), 'sha256': sha(weights),
                         'campus18': score(records, policy['thresholds'], CAMPUS),
                         'priorities': score(records, policy['thresholds'], PRIORITY)}
        del network
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    a = result['baseline']['campus18']['micro']
    b = result['candidate']['campus18']['micro']
    pa = result['baseline']['priorities']['micro']
    pb = result['candidate']['priorities']['micro']
    result['candidate_passes_validation_gate'] = bool(b['precision'] >= a['precision'] and
        b['recall'] >= .98 * a['recall'] and pb['f0_5'] >= pa['f0_5'] and
        all((result['candidate']['priorities']['classes'][CLASSES[c]]['f0_5'] or 0) >=
            (result['baseline']['priorities']['classes'][CLASSES[c]]['f0_5'] or 0) - .03 for c in PRIORITY))
    result['gate'] = 'Campus18 precision improves, recall retains 98%; priority micro F0.5 improves and no priority loses >.03 F0.5'
    result['model_promoted'] = False
    save_json(out / 'comparison.json', result)
    print(json.dumps({k: {m: result[k][m]['micro'] for m in ('campus18', 'priorities')}
                      for k in ('baseline', 'candidate')}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt')
    parser.add_argument('--candidate', type=Path, default=ROOT / 'training/runs/reviewed_detector_hard_v1/fit/weights/best.pt')
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/reviewed_detector_hard_v1/data.yaml')
    parser.add_argument('--policy', type=Path, default=ROOT.parent / '01_app_magicvision_final/app_flutter_magicvision/assets/models/confidence_policy.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    evaluate(args.baseline, args.candidate, args.data, args.policy, args.output, args.split, args.device)

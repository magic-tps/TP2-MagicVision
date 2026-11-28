"""Measure automatic-mask precision and coverage, counting abstention as missed GT."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'training'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tools/semantic_preparation'))
from priority_inference import PriorityPredictor, model_sha
from priority_semantic import verify_dataset, confusion_metrics
from priority_auto import threshold_mask
from public_priority_segmentation import NAMES, sha, save_json


def metrics(matrix):
    # Rows: five predictions + abstention; columns: five true classes.
    classes = {}
    for c, name in enumerate(NAMES):
        tp = int(matrix[c, c])
        predicted = int(matrix[c].sum())
        truth = int(matrix[:, c].sum())
        classes[name] = {'tp_pixels': tp, 'fp_pixels': predicted - tp, 'fn_pixels': truth - tp,
                         'precision': tp / predicted if predicted else None,
                         'recall': tp / truth if truth else None,
                         'iou': tp / (predicted + truth - tp) if predicted + truth - tp else None}
    return {'classes': classes, 'accepted_pixel_fraction': float(matrix[:5].sum() / matrix.sum()),
            'unknown_pixel_fraction': float(matrix[5].sum() / matrix.sum()),
            'priority_miou_counting_unknown_as_misses': float(np.mean([classes[n]['iou'] or 0 for n in NAMES[1:]])),
            'matrix_predicted_rows_true_columns_last_row_abstention': matrix.tolist()}


def evaluate(weights, policy_path, data, output, split='test', device=None, threads=None):
    _, rows, _ = verify_dataset(data)
    policy = json.loads(Path(policy_path).read_text(encoding='utf-8'))
    if policy['checkpoint_sha256'] != model_sha(weights) or policy['names'] != NAMES:
        raise ValueError('Policy checkpoint mismatch')
    rows = [r for r in rows if r['split'] == split]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    predictor = PriorityPredictor(weights, device=device)
    if threads:
        import torch
        torch.set_num_threads(threads)
    raw = {}
    filtered = {}
    for index, row in enumerate(rows):
        rgb = np.array(Image.open(row['image']).convert('RGB'))
        truth = np.array(Image.open(row['mask']))
        prediction, confidence, _ = predictor.predict(rgb)
        accepted = threshold_mask(prediction, confidence, policy)
        valid = truth != 255
        raw.setdefault(row['source'], np.zeros((5, 5), dtype=np.int64))
        filtered.setdefault(row['source'], np.zeros((6, 5), dtype=np.int64))
        raw[row['source']] += np.bincount((prediction[valid].astype(np.int64) * 5 + truth[valid]).ravel(), minlength=25).reshape(5, 5)
        abstaining = np.where(accepted == 255, 5, accepted)
        filtered[row['source']] += np.bincount((abstaining[valid].astype(np.int64) * 5 + truth[valid]).ravel(), minlength=30).reshape(6, 5)
        if index % 100 == 0:
            print(f'Evaluando politica {split}: {index + 1}/{len(rows)}', flush=True)
    result = {'split': split, 'images': len(rows), 'checkpoint_sha256': model_sha(weights),
              'device': predictor.device,
              'policy_sha256': sha(policy_path), 'same_image_sha256': [r['sha256'] for r in rows],
              'thresholds_tuned_on_this_split': split == 'val', 'campus_validated': False,
              'raw_per_source': {s: confusion_metrics(m) for s, m in raw.items()},
              'filtered_per_source': {s: metrics(m) for s, m in filtered.items()},
              'note': 'Dense ADE20K establishes precision. Trans10K supplies only annotated door pixels; unknown pixels are not scored. Abstentions count as false negatives, never correct background.'}
    if predictor.ensemble:
        result['raw_prediction_note'] = 'Raw labels are the primary teacher. The second model changes confidence by agreement; policy-filtered metrics measure consensus.'
    save_json(out / 'metrics.json', result)
    print(json.dumps(result['filtered_per_source']['ADE20K'], indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/priority4_public_v2/dataset.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--final-test', action='store_true')
    parser.add_argument('--device', default=None)
    parser.add_argument('--threads', type=int)
    args = parser.parse_args()
    if args.split == 'test' and not args.final_test:
        parser.error('Test only after freezing the model and policy; pass --final-test')
    evaluate(args.weights, args.policy, args.data, args.output, args.split, args.device, args.threads)

"""Evaluate verified-data candidates without admitting predictions as targets."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'training'))
from public_priority_segmentation import NAMES, ADE_IDS, sha, save_json
from verified_data import verify_dataset as verify_ade, read, rows
from verified_trash_dataset import verify_dataset as verify_trash
from priority_inference import PriorityPredictor, model_sha
from priority_semantic import confusion_metrics


def project_ade150(mask):
    result = np.zeros(mask.shape, dtype=np.uint8)
    result[mask == 255] = 255
    for original, target in ADE_IDS.items():
        result[mask == original - 1] = target
    return result


def ade_candidate(weights, data, output):
    _, all_rows, preparation = verify_ade(data)
    selected = [r for r in all_rows if r['split'] == 'val']
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    old_rows = rows(ROOT / 'datasets/priority4_public_v2/manifest.jsonl')
    old_rows = [r for r in old_rows if r['source'] == 'ADE20K' and r['split'] == 'val']
    if {r['sha256'] for r in selected} != {r['sha256'] for r in old_rows}:
        raise ValueError('Baseline cache has different validation images')
    baseline_run = read(ROOT / 'reports/priority4_public_evaluation/ade_pretrained_val/metrics.json')
    expected_source = read(ROOT / 'configs/priority4_consensus_v1.json')['secondary']
    if baseline_run['checkpoint_sha256'] != expected_source['sha256']:
        raise ValueError('Baseline cache has a different original checkpoint')
    baseline = baseline_run['per_source']['ADE20K']
    predictor = PriorityPredictor(weights)
    matrix = np.zeros((5, 5), dtype=np.int64)
    for index, row in enumerate(selected):
        rgb = np.array(Image.open(row['image']).convert('RGB'))
        truth = project_ade150(np.array(Image.open(row['mask'])))
        prediction, _, _ = predictor.predict(rgb)
        valid = truth != 255
        matrix += np.bincount((prediction[valid].astype(np.int64) * 5 + truth[valid]).ravel(), minlength=25).reshape(5, 5)
        if index % 100 == 0:
            print(f'Comparacion ADE verificado: {index + 1}/{len(selected)}', flush=True)
    candidate = confusion_metrics(matrix)
    base_matrix = np.array(baseline['matrix_predicted_rows_true_columns'])
    checks = {}
    for c, name in enumerate(NAMES[1:], 1):
        a, b = baseline['classes'][name], candidate['classes'][name]
        old_fp = int(base_matrix[c].sum() - base_matrix[c, c])
        new_fp = int(matrix[c].sum() - matrix[c, c])
        checks[name] = {'false_positive_pixels_before': old_fp, 'false_positive_pixels_after': new_fp,
                       'precision_not_lower': b['precision'] >= a['precision'],
                       'recall_retains_98_percent': b['recall'] >= .98 * a['recall'],
                       'false_positive_pixels_not_higher': new_fp <= old_fp}
    passed = (candidate['priority_miou'] >= baseline['priority_miou'] + .005
              and all(all(v[k] for k in ('precision_not_lower', 'recall_retains_98_percent', 'false_positive_pixels_not_higher')) for v in checks.values()))
    result = {'split': 'val', 'images': len(selected), 'same_image_sha256': [r['sha256'] for r in selected],
        'checkpoint_sha256': model_sha(weights), 'baseline': baseline, 'candidate': candidate,
        'per_class_checks': checks, 'candidate_passed': bool(passed),
        'gate': 'priority mIoU +.005; no per-class precision/FP regression; retain 98% of recall',
        'ground_truth': 'Original verified MIT human masks only', 'automatic_targets_used': 0,
        'campus_validated': False, 'deployed': False, 'test_used_for_selection': False}
    save_json(out / 'comparison.json', result)
    print(json.dumps({'candidate_passed': passed, 'baseline_miou': baseline['priority_miou'],
                      'candidate_miou': candidate['priority_miou'], 'classes': candidate['classes']}), flush=True)
    return result


class BinaryTrashPredictor:
    def __init__(self, weights, imgsz=768, device=None):
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.imgsz = imgsz
        model = YOLO(str(weights), task='semantic')
        if list(model.names.values()) != ['not_trash_can', 'trash_can']:
            raise ValueError('Unexpected bin specialist class map')
        self.network = model.model.to(self.device).float().eval()
        torch.set_num_threads(4)

    def predict(self, rgb):
        h, w = rgb.shape[:2]
        side = self.imgsz
        image = LetterBox((side, side), auto=False)(image=rgb)
        x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)[None])).to(self.device).float() / 255
        with torch.inference_mode():
            logits = self.network(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            logits = F.interpolate(logits, (side, side), mode='bilinear', align_corners=False)
            scale = min(side / h, side / w)
            nh, nw = round(h * scale), round(w * scale)
            top, left = round((side - nh) / 2 - .1), round((side - nw) / 2 - .1)
            logits = F.interpolate(logits[:, :, top:top+nh, left:left+nw], (h, w), mode='bilinear', align_corners=False)
            return logits.softmax(1)[0, 1].cpu().numpy()


def histogram_metrics(histogram, support, negatives):
    predicted = np.cumsum(histogram[0, ::-1])[::-1]
    true = np.cumsum(histogram[1, ::-1])[::-1]
    precision = np.divide(true, predicted, out=np.zeros(1000), where=predicted > 0)
    recall = true / max(support, 1)
    negative_counts = np.cumsum(negatives[:, ::-1], axis=1)[:, ::-1] if len(negatives) else np.zeros((0, 1000))
    rate = (negative_counts >= 8).mean(0) if len(negatives) else np.zeros(1000)
    return precision, recall, rate, predicted, true


def select_threshold(histogram, support, negatives, baseline_recall, baseline_negative_rate,
                     baseline_precision=0.0, baseline_false_pixels=None, minimum_cutoff=500,
                     absolute_recall_floor=.25):
    p, r, fpr, predicted, true = histogram_metrics(histogram, support, negatives)
    false_pixels = predicted - true
    cap = np.ones(1000, dtype=bool) if baseline_false_pixels is None else false_pixels <= baseline_false_pixels
    eligible = np.flatnonzero((np.arange(1000) >= minimum_cutoff) & (p >= max(.90, baseline_precision + .01)) &
        (r >= max(absolute_recall_floor, .95 * baseline_recall)) & (fpr <= baseline_negative_rate + 1e-12) & (predicted >= 1000) & cap)
    if len(eligible):
        cutoff = int(eligible[np.argmax(r[eligible])])
        passed = True
    else:
        f05 = np.divide(1.25 * p * r, .25 * p + r, out=np.zeros(1000), where=(.25 * p + r) > 0)
        f05[:minimum_cutoff] = -1
        cutoff = int(f05.argmax())
        passed = False
    return {'threshold': cutoff / 1000, 'precision': float(p[cutoff]), 'recall': float(r[cutoff]),
            'negative_image_positive_rate': float(fpr[cutoff]), 'passed': passed,
            'tp_pixels': int(true[cutoff]), 'fp_pixels': int(predicted[cutoff] - true[cutoff]),
            'absolute_recall_floor': absolute_recall_floor,
            'gate': 'P>=max(90%, baseline+1 percentage point); retain >=95% of baseline recall; raw replacement also requires >=25% absolute recall; no increase in FP pixels or negative photos with >=8 positive pixels'}


def trash_predictions(weights, selected, output, baseline=False, mode='raw', baseline_threshold=None):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    predictor = PriorityPredictor(weights) if baseline else BinaryTrashPredictor(weights)
    verifier_baseline = PriorityPredictor(ROOT / 'configs/priority4_consensus_v1.json') if mode == 'veto' else None
    histogram = np.zeros((2, 1000), dtype=np.int64)
    support = 0
    negatives = []
    per_image = []
    image_support = []
    for index, row in enumerate(selected):
        rgb = np.array(Image.open(row['image']).convert('RGB'))
        truth = np.array(Image.open(row['mask']))
        if baseline:
            labels, confidence, _ = predictor.predict(rgb)
            score = np.where(labels == 2, confidence, 0.0)
        else:
            score = predictor.predict(rgb)
            if mode == 'veto':
                labels, confidence, _ = verifier_baseline.predict(rgb)
                quantized = np.minimum((confidence * 1000).astype(int), 999)
                accepted = (labels == 2) & (quantized >= round(baseline_threshold * 1000))
                score = np.where(accepted, score, 0.0)
        bins = np.minimum((score * 1000).astype(int), 999)
        all_counts = np.bincount(bins.ravel(), minlength=1000)
        correct = np.bincount(bins[truth == 1], minlength=1000)
        histogram[0] += all_counts
        histogram[1] += correct
        support += int((truth == 1).sum())
        per_image.append(np.stack((all_counts, correct)))
        image_support.append(int((truth == 1).sum()))
        if row['verified_negative']:
            if truth.any():
                raise ValueError('Invalid verified-negative reference')
            negatives.append(all_counts)
        if index % 50 == 0:
            print(f'Tachos {"referencia" if baseline else "candidato"}: {index + 1}/{len(selected)}', flush=True)
    negatives = np.array(negatives, dtype=np.int64).reshape(-1, 1000)
    np.savez_compressed(out / 'histograms.npz', histogram=histogram, support=np.array(support), negatives=negatives,
                        per_image=np.array(per_image), image_support=np.array(image_support))
    return histogram, support, negatives


def bootstrap_precision_recall(path, threshold):
    with np.load(path) as cache:
        hist = cache['per_image']
        support = cache['image_support']
    cutoff = round(threshold * 1000)
    predicted = hist[:, 0, cutoff:].sum(1)
    true = hist[:, 1, cutoff:].sum(1)
    rng = np.random.default_rng(20261118)
    samples = rng.integers(0, len(hist), (2000, len(hist)))
    tp = true[samples].sum(1)
    pred = predicted[samples].sum(1)
    gt = support[samples].sum(1)
    precision = np.divide(tp, pred, out=np.zeros(2000), where=pred > 0)
    recall = np.divide(tp, gt, out=np.zeros(2000), where=gt > 0)
    return {'precision_95_percent_image_bootstrap': np.percentile(precision, [2.5, 97.5]).tolist(),
            'recall_95_percent_image_bootstrap': np.percentile(recall, [2.5, 97.5]).tolist(),
            'unit': 'whole source photograph', 'resamples': 2000,
            'note': 'Intervals describe sampled public photographs, not independent pixels or campus performance.'}


def trash_evaluate(weights, data, output, split='val', policy_path=None):
    _, all_rows, preparation = verify_trash(data)
    selected = [r for r in all_rows if r['split'] == split]
    if any(r['crop_rectangle'] is not None for r in selected):
        raise ValueError('Evaluation must use original full photos')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    baseline_config = ROOT / 'configs/priority4_consensus_v1.json'
    original_policy_path = ROOT / 'reports/priority4_public_evaluation/consensus_v1_pixel_policy.json'
    original_policy = read(original_policy_path)
    if split == 'test':
        frozen = read(policy_path)
        if (not frozen['candidate']['passed'] or frozen['data_manifest_sha256'] != preparation['manifest_sha256']
                or frozen['checkpoint_sha256'] != sha(weights)
                or frozen['baseline_checkpoint_sha256'] != model_sha(baseline_config)
                or frozen['baseline_policy_sha256'] != sha(original_policy_path)):
            raise ValueError('Model, data, baseline or policy differs from frozen validation selection')
    baseline_threshold = original_policy['classes']['trash_can']['threshold']
    base = trash_predictions(baseline_config, selected, out / 'baseline', baseline=True)
    p, r, fpr, predicted, true = histogram_metrics(*base)
    cut = round(baseline_threshold * 1000)
    baseline = {'threshold': baseline_threshold, 'precision': float(p[cut]), 'recall': float(r[cut]),
                'negative_image_positive_rate': float(fpr[cut]), 'tp_pixels': int(true[cut]),
                'fp_pixels': int(predicted[cut] - true[cut])}
    if split == 'val':
        candidate_hist = trash_predictions(weights, selected, out / 'candidate')
        raw = select_threshold(*candidate_hist, baseline['recall'], baseline['negative_image_positive_rate'],
                               baseline['precision'], baseline['fp_pixels'])
        raw['mode'] = 'raw'
        veto_hist = trash_predictions(weights, selected, out / 'veto', mode='veto', baseline_threshold=baseline_threshold)
        veto = select_threshold(*veto_hist, baseline['recall'], baseline['negative_image_positive_rate'],
                                baseline['precision'], baseline['fp_pixels'], minimum_cutoff=1, absolute_recall_floor=0)
        veto['mode'] = 'veto'
        alternatives = [raw, veto]
        eligible = [r for r in alternatives if r['passed']]
        candidate = max(eligible or alternatives, key=lambda x: (x['passed'], x['recall'], x['precision']))
    else:
        policy = read(policy_path)
        if policy['checkpoint_sha256'] != sha(weights):
            raise ValueError('Frozen threshold uses another checkpoint')
        mode = policy['candidate']['mode']
        if mode == 'veto':
            candidate_hist = trash_predictions(weights, selected, out / 'veto', mode='veto', baseline_threshold=baseline_threshold)
        else:
            candidate_hist = trash_predictions(weights, selected, out / 'candidate')
        p, r, fpr, predicted, true = histogram_metrics(*candidate_hist)
        cut = round(policy['candidate']['threshold'] * 1000)
        candidate = {'threshold': cut / 1000, 'precision': float(p[cut]), 'recall': float(r[cut]),
            'negative_image_positive_rate': float(fpr[cut]), 'tp_pixels': int(true[cut]),
            'fp_pixels': int(predicted[cut] - true[cut]),
            'mode': mode,
            'passed': bool(p[cut] >= max(.90, baseline['precision']) and r[cut] >= .95 * baseline['recall']
                           and fpr[cut] <= baseline['negative_image_positive_rate'] + 1e-12
                           and int(predicted[cut] - true[cut]) <= baseline['fp_pixels'])}
    result = {'split': split, 'images': len(selected), 'verified_negative_images': len(candidate_hist[2]),
        'checkpoint': str(Path(weights).resolve()), 'checkpoint_sha256': sha(weights),
        'data_manifest_sha256': preparation['manifest_sha256'], 'source_policy_sha256': preparation['policy_sha256'],
        'baseline_checkpoint_sha256': model_sha(baseline_config), 'baseline_policy_sha256': sha(original_policy_path),
        'same_image_sha256': [r['sha256'] for r in selected], 'baseline': baseline, 'candidate': candidate,
        'automatic_ground_truth_used': 0, 'ground_truth': 'Exhaustive original human LVIS masks and explicit negatives',
        'frozen_before_test': True, 'threshold_selection_split': 'val',
        'frozen_validation_policy_sha256': sha(policy_path) if split == 'test' else None,
        'threshold_tuned_on_this_split': split == 'val',
        'deployed': False, 'campus_validated': False,
        'scope': 'Pixel precision/recall and negative-photo positive-pixel rate; not Android object-detection accuracy.'}
    result['baseline_uncertainty'] = bootstrap_precision_recall(out / 'baseline/histograms.npz', baseline['threshold'])
    result['candidate_uncertainty'] = bootstrap_precision_recall(out / ('veto' if candidate['mode'] == 'veto' else 'candidate') / 'histograms.npz', candidate['threshold'])
    if split == 'val':
        result['predeclared_alternatives'] = alternatives
    result['confidence_quantization'] = 'floor(score*1000), capped at999'
    result['veto_monotonicity'] = 'Veto only removes pixels from the frozen baseline foreground; it never creates new bin pixels.'
    save_json(out / 'comparison.json', result)
    print(json.dumps({'baseline': baseline, 'candidate': candidate}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['ade', 'trash'])
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--policy', type=Path)
    args = parser.parse_args()
    if args.task == 'ade':
        ade_candidate(args.weights, args.data or ROOT / 'datasets/verified_ade150_v1/dataset.yaml', args.output)
    else:
        if args.split == 'test' and not args.policy:
            parser.error('Test requires the frozen validation policy')
        if args.split == 'test' and not read(args.policy)['candidate']['passed']:
            parser.error('Candidate failed validation; preserve the held-out test')
        trash_evaluate(args.weights, args.data or ROOT / 'datasets/verified_trash_train_v1/dataset.yaml', args.output, args.split, args.policy)

"""CPU-only audit of semantic warmup, metric scope and checkpoint drift.

Optional bias restoration is a parameter ablation, never a new training claim.
All original checkpoints and source annotations remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'models/semantic_preparation/yolo26s-sem-ade20k.pt'
CANDIDATE = ROOT / 'training/semantic_runs/verified_ade150_s_v3/fit/weights/best.pt'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def audit(output, bias_restore_output=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = YOLO(str(SOURCE), task='semantic')
    candidate = YOLO(str(CANDIDATE), task='semantic')
    source.model.cpu().float().eval()
    candidate.model.cpu().float().eval()
    original = dict(source.model.named_parameters())
    proposed = dict(candidate.model.named_parameters())
    if original.keys() != proposed.keys() or any(original[k].shape != proposed[k].shape for k in original):
        raise ValueError('Ablation requires identical native architecture and class head')
    parameters = []
    for key, initial in original.items():
        difference = (proposed[key] - initial).detach()
        parameters.append({'parameter': key, 'elements': initial.numel(),
            'delta_l2': difference.norm().item(), 'source_l2': initial.detach().norm().item(),
            'delta_maxabs': difference.abs().max().item(), 'delta_meanabs': difference.abs().mean().item(),
            'relative_l2': difference.norm().item() / max(initial.detach().norm().item(), 1e-12)})
    parameters.sort(key=lambda r: r['delta_meanabs'], reverse=True)
    head = {}
    for key, initial in original.items():
        if key.endswith('.bias') and initial.numel() == 150 and 'classifier' in key:
            head[key] = {str(c): {'source': initial[c].item(), 'candidate': proposed[key][c].item(),
                                 'delta': (proposed[key][c] - initial[c]).item()}
                         for c in [0, 12, 14, 53, 58, 59, 138]}
    write(output / 'parameter_drift_audit.json', {
        'source_sha256': sha(SOURCE), 'candidate_sha256': sha(CANDIDATE),
        'parameters_by_mean_absolute_drift': parameters, 'classifier_biases': head,
        'notes': 'CPU parameter comparison only; identifies drift but does not prove causal attribution.'})
    args = yaml.safe_load((CANDIDATE.parents[1] / 'args.yaml').read_text(encoding='utf-8'))
    preparation = read(ROOT / 'datasets/verified_ade150_v1/preparation.json')
    batches = math.ceil(preparation['images_by_split']['train'] / args['batch'])
    warmup = round(min(args['warmup_epochs'], max(args['epochs'] - 1, 0)) * batches)
    old = np.interp(np.arange(warmup), [0, warmup], [args['warmup_bias_lr'], args['lr0']])
    fixed = np.interp(np.arange(warmup), [0, warmup], [0.0, args['lr0']])
    sample = sorted(set([0, 1, warmup // 4, warmup // 2, 3 * warmup // 4, warmup - 1]))
    schedule = {'source_args_sha256': sha(CANDIDATE.parents[1] / 'args.yaml'),
        'optimizer': args['optimizer'], 'lr0': args['lr0'], 'batch': args['batch'],
        'warmup_batches': warmup, 'original_warmup_bias_lr': args['warmup_bias_lr'],
        'corrected_warmup_bias_lr': 0.0,
        'first_bias_lr_divided_by_lr0': args['warmup_bias_lr'] / args['lr0'],
        'samples': [{'batch_index': int(i), 'original_bias_lr': float(old[i]),
                     'corrected_bias_lr': float(fixed[i])} for i in sample],
        'matches_recorded_first_epoch_last_bias_lr': bool(abs(old[-1] - .000129605) < 1e-9),
        'caveat': 'This reconstructs the per-batch schedule, not realized optimizer-step weighting or a causal proof.'}
    assert schedule['matches_recorded_first_epoch_last_bias_lr']
    write(output / 'warmup_schedule_audit.json', schedule)
    manifest = [json.loads(line) for line in (ROOT / 'datasets/verified_ade150_v1/manifest.jsonl').read_text(encoding='utf-8').splitlines() if line]
    composition = {s: {'images': sum(r['split'] == s for r in manifest),
                       'images_with_priority': sum(r['split'] == s and bool(r['priority_classes']) for r in manifest),
                       'images_without_priority': sum(r['split'] == s and not r['priority_classes'] for r in manifest),
                       'images_by_priority_presence': dict(Counter(c for r in manifest if r['split'] == s for c in r['priority_classes']))}
                   for s in ('train', 'val', 'test')}
    comparison = read(ROOT / 'reports/verified_training_20261118/ade_candidate_val/comparison.json')
    metric = {'reported_51_45_metric': 'Mean IoU over person, trash_can, merged stairs, merged doors only; excludes background.',
        'not_general_ADE150_miou': True, 'baseline_priority_miou': comparison['baseline']['priority_miou'],
        'candidate_priority_miou': comparison['candidate']['priority_miou'],
        'per_class_delta_iou': {c: comparison['candidate']['classes'][c]['iou'] - comparison['baseline']['classes'][c]['iou'] for c in ('person', 'trash_can', 'stairs', 'door')},
        'composition': composition,
        'data_selection': 'All scenes with priority objects plus a stable 10% of other scenes; inherited from public_priority_segmentation.py.',
        'source_original_training_images': 20210,
        'checkpoint_selection_path': 'Native150 interpolate/argmax on resized letterboxed validation, then fold confusion matrix.',
        'historical_external_evaluation_path': 'Collapse native logits with groupwise max before interpolation and restore original photo coordinates.',
        'new_path': 'integral_inference.py reconstructs each native channel before native argmax and priority mapping.'}
    write(output / 'metric_scope_and_data_audit.json', metric)
    if bias_restore_output is not None:
        target = Path(bias_restore_output).resolve()
        if target.exists():
            raise FileExistsError('Never overwrite an existing checkpoint ablation')
        target.parent.mkdir(parents=True, exist_ok=True)
        before = {key: value.clone() for key, value in candidate.model.state_dict().items()}
        restored = []
        with torch.no_grad():
            for key, parameter in proposed.items():
                if key.endswith('.bias'):
                    parameter.copy_(original[key])
                    restored.append(key)
        candidate.save(str(target))
        loaded = YOLO(str(target), task='semantic').model.cpu().float().eval().state_dict()
        for key, value in before.items():
            expected = original[key].detach() if key in restored else value
            if not torch.equal(loaded[key], expected):
                raise ValueError('Unexpected serialized parameter/buffer mutation: ' + key)
        provenance = {'created_at': datetime.now(timezone.utc).isoformat(), 'kind': 'controlled_parameter_ablation',
            'training_performed': False, 'source_original': str(SOURCE), 'source_original_sha256': sha(SOURCE),
            'candidate_parent': str(CANDIDATE), 'candidate_parent_sha256': sha(CANDIDATE),
            'checkpoint': str(target), 'checkpoint_sha256': sha(target), 'restored_parameters': restored,
            'restored_parameter_count': len(restored), 'all_non_bias_parameters_unchanged': True,
            'all_buffers_unchanged': True, 'automatic_training_targets_used': 0,
            'release_approved': False, 'deployed': False,
            'hypothesis': 'Restore original biases to probe sensitivity to the aggressive inherited AdamW bias warmup; this ablation alone does not establish causality.'}
        write(target.with_suffix('.provenance.json'), provenance)
        print(json.dumps({'checkpoint': str(target), 'sha256': provenance['checkpoint_sha256'], 'restored_bias_parameters': len(restored)}))
    return metric


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/integral_optimization_20261118')
    parser.add_argument('--bias-restore-output', type=Path)
    options = parser.parse_args()
    audit(options.output, options.bias_restore_output)

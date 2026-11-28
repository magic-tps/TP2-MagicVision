"""Compare a reduced candidate with the bundled model on identical validation images.

Without --candidate, writes the projected baseline only. A class projection is
explicitly not reported as a retrained-model improvement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import campus22_schema as schema
from prepare_precision_data import mapping, project
from precision_workflow import sweep
from evaluate_models import xyxy


def project_record(row, old_to_new):
    # The original app caps the full 22-class output before class exclusions.
    source_predictions = sorted(row['predictions'], key=lambda p: p['confidence'], reverse=True)[:100]
    return {**row,
            'truth': [{**b, 'class_id': old_to_new[b['class_id']]} for b in row['truth'] if b['class_id'] in old_to_new],
            'predictions': [{**b, 'class_id': old_to_new[b['class_id']]} for b in source_predictions if b['class_id'] in old_to_new]}


def compare(evaluation, dataset, output, candidate=None):
    root = Path(dataset).resolve().parent
    projection = json.loads((root / 'projection.json').read_text(encoding='utf-8'))
    run = json.loads((Path(evaluation) / 'run.json').read_text(encoding='utf-8'))
    if run['split'] != 'val' or run['names'] != schema.CLASSES:
        raise ValueError('Expected Campus22 validation baseline')
    if schema.sha(root / 'manifest.jsonl') != projection['manifest_sha256']:
        raise ValueError('Candidate manifest changed')
    _, _, names, old_to_new = mapping(projection['variant'])
    images = [r for r in schema.read_manifest(root / 'manifest.jsonl') if r['split'] == 'val']
    by_hash = {r['sha256']: r for r in schema.read_manifest(Path(evaluation) / 'predictions.jsonl')}
    baseline = []
    for image in images:
        if image['sha256'] not in by_hash:
            raise ValueError('Baseline predictions missing for candidate validation image')
        if schema.sha(image['image']) != image['sha256'] or schema.sha(image['label']) != image['projected_label_sha256']:
            raise ValueError('Validation data changed')
        # Use the same current corrected truth for both models, not an older cache's truth.
        truth = [{'class_id': b[0], 'bbox': xyxy(b[1:])} for b in schema.read_labels(image['label'])]
        row = project_record(by_hash[image['sha256']], old_to_new)
        row['truth'] = truth
        baseline.append(row)
    out = Path(output)
    if out.exists():
        raise ValueError('Use a new comparison directory')
    out.mkdir(parents=True)
    report = {'split': 'val', 'images': len(images), 'taxonomy': projection['taxonomy'],
              'same_image_sha256': [r['sha256'] for r in images], 'class_names': names,
              'baseline_checkpoint_sha256': run['checkpoint_sha256'],
              'baseline_projected': sweep(baseline, names=names), 'candidate_evaluated': candidate is not None,
              'note': 'Baseline class projection is not evidence that a smaller trained model improves accuracy.'}
    if candidate is not None:
        import torch
        from ultralytics import YOLO
        model = YOLO(str(candidate), task='detect')
        if list(model.names.values()) != names:
            raise ValueError('Candidate labels differ from reduced taxonomy')
        records = []
        for original, truth_row in zip(images, baseline):
            prediction = model.predict(original['image'], imgsz=640, conf=.001, max_det=300,
                                       device=0 if torch.cuda.is_available() else 'cpu', verbose=False)[0]
            records.append({**truth_row, 'predictions': [
                {'class_id': int(b.cls.item()), 'confidence': float(b.conf.item()), 'bbox': b.xyxyn[0].tolist()}
                for b in prediction.boxes]})
        schema.write_manifest(out / 'candidate_predictions.jsonl', records)
        report['candidate'] = sweep(records, names=names)
        report['candidate_checkpoint_sha256'] = schema.sha(candidate)
    schema.save_json(out / 'comparison.json', report)
    return {'images': len(images), 'candidate_evaluated': candidate is not None,
            'output': str(out / 'comparison.json')}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-evaluation', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--candidate', type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.baseline_evaluation, args.data, args.output, args.candidate), indent=2))

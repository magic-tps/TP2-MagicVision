"""Build real error/release-gap review packages and import explicit phone reports."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import html
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageOps
import imagehash
import campus22_schema as schema
from data_pipeline import record
from review_dataset import export

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))
from evaluate_models import match


def pending(source, reason):
    return {**source, 'previous_review_status': source.get('review_status'),
            'review_status': 'needs_review', 'coverage_complete': False,
            'review_reason': reason, 'problem_detected': reason, 'verified_negative': False}


def error_queue(evaluation, manifest, output, limit=120):
    out = Path(output)
    if out.exists():
        raise ValueError('Use a new review output')
    evidence = json.loads((Path(evaluation) / 'threshold_comparison.json').read_text(encoding='utf-8'))
    if evidence['run']['split'] != 'val':
        raise ValueError('Use validation errors, not test data, for development')
    by_hash = {r['sha256']: r for r in schema.read_manifest(manifest)}
    rows = schema.read_manifest(Path(evaluation) / 'predictions.jsonl')
    buckets = defaultdict(list)
    for row in rows:
        predictions = sorted((p for p in row['predictions'] if p['confidence'] > .30),
                             key=lambda p: p['confidence'], reverse=True)[:100]
        accepted = [p for p in predictions if p['confidence'] > evidence['selected'][schema.CLASSES[p['class_id']]]['threshold']]
        matched, _ = match(accepted, row['truth'])
        for p, correct in matched:
            if not correct and p['class_id'] not in {8, 9, 19, 21}:
                buckets[p['class_id']].append((p['confidence'], row['sha256']))
    for values in buckets.values():
        values.sort(reverse=True)
    selected = []
    used = set()
    while len(selected) < limit:
        changed = False
        for cls in sorted(buckets):
            values = buckets[cls]
            while values and values[0][1] in used:
                values.pop(0)
            if not values:
                continue
            confidence, digest = values.pop(0)
            source = by_hash[digest]
            if source['split'] != 'val':
                raise ValueError('Evaluation manifest split mismatch')
            selected.append(pending(source, f'Possible false positive or missing label: {schema.CLASSES[cls]} ({confidence:.3f}). Keep this image in validation.'))
            used.add(digest)
            changed = True
            if len(selected) == limit:
                break
        if not changed:
            break
    out.mkdir(parents=True)
    queue_manifest = out / 'manifest.jsonl'
    schema.write_manifest(queue_manifest, selected)
    package = out / 'editor'
    info = export([queue_manifest], package, limit=limit, selection='manifest-order', taxonomy='campus22')
    predictions_by_hash = {r['sha256']: r for r in rows}
    (package / 'model_previews').mkdir()
    cards = []
    for item in info['items']:
        row = predictions_by_hash[item['source_image_sha256']]
        with Image.open(package / item['image']) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
        image.thumbnail((900, 650))
        draw = ImageDraw.Draw(image)
        for p in row['predictions']:
            name = schema.CLASSES[p['class_id']]
            if p['confidence'] <= evidence['selected'][name]['threshold']:
                continue
            x1, y1, x2, y2 = p['bbox']
            box = (int(x1 * image.width), int(y1 * image.height), int(x2 * image.width), int(y2 * image.height))
            draw.rectangle(box, outline='red', width=3)
            draw.text(box[:2], f'{name} {p["confidence"]:.2f}', fill='red', stroke_width=1, stroke_fill='white')
        preview = f'model_previews/{item["key"]}.jpg'
        image.save(package / preview, quality=90)
        cards.append(f'<article><h2>{html.escape(item["id"])}</h2><p>{html.escape(item["problem_detected"])}</p><img src="{preview}" alt="Detecciones propuestas"><a href="index.html">Abrir editor de etiquetas</a></article>')
    (package / 'ERRORES.html').write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8"><title>Posibles errores</title>'
        '<style>body{font:16px system-ui;max-width:1100px;margin:30px auto}article{border:1px solid #bbb;padding:16px;margin:16px 0}img{display:block;max-width:100%}h2{font-size:16px}</style>'
        '<h1>Falsas detecciones o etiquetas faltantes</h1><p>Rojo: predicciones del modelo. Comprueba todos los objetos antes de corregir. Estas imagenes permanecen en validacion.</p>'
        + ''.join(cards) + '</html>', encoding='utf-8')
    return {'images': len(selected), 'editor': str(package / 'index.html'), 'gallery': str(package / 'ERRORES.html')}


def gap_queue(manifest, output):
    rows = schema.read_manifest(manifest)
    # More than the minimum permits rejecting bad examples during review.
    targets = [('train', 'cone', 40), ('train', 'construction_barrier', 8),
               ('test', 'construction_barrier', 6), ('test', 'cone', 6)]
    selected, used = [], set()
    for subset, name, count in targets:
        candidates = [r for r in rows if r['split'] == subset and r.get('review_status') != 'approved']
        chosen = 0
        for source in candidates:
            if source['sha256'] in used:
                continue
            if schema.CLASSES.index(name) not in {b[0] for b in schema.read_labels(source['label'])}:
                continue
            selected.append(pending(source, f'Release coverage gap: {name}, {subset}. Review every retained class and preserve split.'))
            used.add(source['sha256'])
            chosen += 1
            if chosen >= count:
                break
    out = Path(output)
    if out.exists():
        raise ValueError('Use a new review output')
    out.mkdir(parents=True)
    schema.write_manifest(out / 'manifest.jsonl', selected)
    info = export([out / 'manifest.jsonl'], out / 'editor', limit=max(1, len(selected)),
                  selection='manifest-order', taxonomy='campus22')
    return {'images': len(info['items']), 'by_split': dict(Counter(r['split'] for r in selected)),
            'editor': str(out / 'editor/index.html'),
            'note': 'Test images are for annotation completeness only; never use test errors to select thresholds or models.'}


def import_reports(folder, output):
    out = Path(output)
    if out.exists():
        raise ValueError('Use a new import directory')
    files = sorted(Path(folder).rglob('*.json'))
    if not files:
        raise ValueError('No phone reports found')
    rows = []
    seen = set()
    for metadata_path in files:
        data = json.loads(metadata_path.read_text(encoding='utf-8'))
        image_path = metadata_path.with_suffix('.jpg') if metadata_path.name != 'metadata.json' else metadata_path.parent / 'detector.jpg'
        if (data.get('schema_version') != 1 or data.get('explicit_user_save') is not True
                or data.get('issue_type') not in {'false_positive', 'wrong_class', 'missed_object'}):
            raise ValueError('Expected an explicit MagicVision detection report')
        import re
        session = data['session_id']
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', session):
            raise ValueError('Invalid session identifier')
        digest = schema.sha(image_path)
        if digest in seen:
            raise ValueError('Duplicate report image')
        seen.add(digest)
        with Image.open(image_path) as image:
            if image.size != (data['image_width'], data['image_height']):
                raise ValueError('Report dimensions differ from image')
        target = out / 'images' / (digest + '.jpg')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, target)
        boxes = []
        for detection in data.get('raw_detections', data['detections']):
            cls = detection['class_id']
            if not isinstance(cls, int) or not 0 <= cls < len(schema.CLASSES):
                raise ValueError('Invalid proposal class')
            if detection['label'] != schema.CLASSES[cls]:
                raise ValueError('Proposal label does not match class')
            bbox = detection['bbox']
            left, top, right, bottom = (bbox[k] for k in ('left', 'top', 'right', 'bottom'))
            boxes.append([cls, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top])
        label = out / 'labels' / (digest + '.txt')
        schema.write_labels(label, schema.dedup_boxes(boxes))
        row = record(target, label, 'campus_phone_report', group='campus-session:' + session,
                     review_status='needs_review', coverage_complete=False)
        row.update(taxonomy=schema.TAXONOMY, session_id=session, session_known=True,
                   verified_negative=False, provenance_reviewed=False,
                   label_origin='model_proposals_not_ground_truth', issue_type=data['issue_type'],
                   review_reason=str(data.get('note', ''))[:1000],
                   reported_detections=data['detections'], suspected_detection_indices=data.get('suspected_detection_indices', []),
                   model_version=data.get('model_version'), detection_policy=data.get('detection_policy'),
                   phash=str(imagehash.phash(Image.open(target))))
        rows.append(row)
    schema.write_manifest(out / 'manifest.jsonl', rows)
    export([out / 'manifest.jsonl'], out / 'editor', limit=len(rows), taxonomy='campus22', selection='manifest-order')
    return {'images': len(rows), 'training_ready': False, 'editor': str(out / 'editor/index.html')}


def merge_reviewed(manifest, corrections, output):
    out = Path(output)
    if out.exists():
        raise ValueError('Use a new output manifest')
    rows = schema.read_manifest(manifest)
    by_id = {r['id']: r for r in rows}
    changed = 0
    for path in corrections:
        for row in schema.read_manifest(path):
            if not row.get('review_package_id') or row.get('review_status') != 'approved':
                continue
            original = by_id.get(row['id'])
            if original is None:
                raise ValueError('New phone sessions require a grouped split; this command only merges existing split corrections')
            if any(row.get(k) != original.get(k) for k in ('sha256', 'split', 'group', 'original_split')):
                raise ValueError('A correction changed the image identity or source split')
            if (schema.sha(row['image']) != row.get('reviewed_image_sha256')
                    or schema.sha(row['label']) != row.get('reviewed_label_sha256')
                    or row.get('coverage_complete') is not True or row.get('provenance_reviewed') is not True
                    or not row.get('reviewer') or not row.get('reviewed_at')):
                raise ValueError('Correction lacks complete hash-bound review evidence')
            by_id[row['id']] = {**row, 'previous_input_label_sha256': row.get('input_label_sha256'),
                                'input_label_sha256': schema.sha(row['label']), 'annotation_usage': 'human_reviewed'}
            changed += 1
    schema.write_manifest(out, [by_id[r['id']] for r in rows])
    return {'records': len(rows), 'corrections_applied': changed, 'output': str(out)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['errors', 'gaps', 'import', 'merge'])
    p.add_argument('--manifest', type=Path, default=ROOT / 'datasets/campus22_full_existing_v1/manifest.jsonl')
    p.add_argument('--evaluation', type=Path)
    p.add_argument('--folder', type=Path)
    p.add_argument('--corrections', type=Path, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=120)
    args = p.parse_args()
    if args.command == 'errors':
        if not args.evaluation:
            p.error('--evaluation required')
        result = error_queue(args.evaluation, args.manifest, args.output, args.limit)
    elif args.command == 'gaps':
        result = gap_queue(args.manifest, args.output)
    elif args.command == 'import':
        if not args.folder:
            p.error('--folder required')
        result = import_reports(args.folder, args.output)
    else:
        if not args.corrections:
            p.error('--corrections required')
        result = merge_reviewed(args.manifest, args.corrections, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

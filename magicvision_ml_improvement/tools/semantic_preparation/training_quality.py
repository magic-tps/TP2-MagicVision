"""Audit all local mask candidates without approving, changing splits or training.

python -m tools.semantic_preparation.training_quality --config configs/segmentation_full.yaml
The report measures integrity and coverage, never semantic accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math

from PIL import Image
import yaml

from .common import (ROOT, SPLITS, digest, near_pairs, now, read_boxes, read_json,
                     read_rows, review_valid, sha, write_json, write_rows)
from .full_dataset import FullContext
from .import_cvat_annotations import preferred
from tools.cvat_review.review_receipts import instance_review_valid


def select_candidate(ctx, row):
    """Manual/imported versions win; a broken newer candidate never falls back silently."""
    stem = row['sha256']
    for root in ('annotations/reviewed', 'annotations/auto_corrected'):
        path = ctx.dataset / root / (stem + '.json')
        if path.exists():
            meta = read_json(path)
            break
    else:
        meta, path = preferred(ctx, row, reviewed=False)
    if meta is None:
        raise ValueError('missing_semantic_mask')
    if meta.get('image_sha256') != stem or meta.get('taxonomy_sha256') != ctx.taxhash:
        raise ValueError('candidate_input_identity_mismatch')
    expected = meta.get('mask_sha256') or next(
        (a['sha256'] for a in meta.get('artifacts', []) if a['path'] == meta['mask']), None)
    actual = sha(meta['mask'])
    if not expected or actual != expected:
        raise ValueError('candidate_mask_hash_mismatch')
    return meta, path, actual


def mask_statistics(path, classes, width, height):
    """PNG histograms avoid materializing full class maps for each audit."""
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode != 'L' or image.size != (width, height):
            raise ValueError('invalid_mask_format_or_dimensions')
        counts = image.histogram()
    bad = [cid for cid, count in enumerate(counts) if count and cid not in classes and cid != 255]
    if bad:
        raise ValueError('unknown_semantic_ids:' + ','.join(map(str, bad)))
    pixels = {classes[cid]['name']: counts[cid] for cid in classes if counts[cid]}
    total = width * height
    ignored = counts[255]
    flags = []
    if ignored == total:
        flags.append('all_ignore_no_supervision')
    elif ignored / total > .7:
        flags.append('over_70_percent_unknown')
    if len(pixels) == 1 and ignored == 0:
        flags.append('single_class_full_image_check')
    return {'pixels': pixels, 'ignored_pixels': ignored, 'total_pixels': total,
            'ignored_fraction': round(ignored / total, 6), 'flags': flags}


def leakage_checks(rows, radius=4):
    """Exact identity/group leakage is confirmed; pHash similarity is only triage."""
    confirmed = []
    for key in ('sha256', 'group'):
        groups = defaultdict(list)
        for row in rows:
            value = row.get(key) or (row.get('source_metadata', {}).get('group') if key == 'group' else None)
            if value:
                groups[value].append(row)
        for value, members in groups.items():
            if len({r['split'] for r in members}) > 1:
                confirmed.append({'type': 'exact_image' if key == 'sha256' else 'source_group',
                                  'value': value, 'ids': [r['id'] for r in members],
                                  'splits': sorted({r['split'] for r in members})})
    pairs = near_pairs(rows, radius)
    by_id = {r['id']: r for r in rows}
    potential = [p for p in pairs if p['cross_split'] and by_id[p['a']]['sha256'] != by_id[p['b']]['sha256']]
    return {'confirmed_cross_split_groups': confirmed, 'potential_cross_split_near_duplicates': potential,
            'all_near_duplicate_pairs': len(pairs), 'phash_radius': radius,
            'note': 'Perceptual similarity alone does not prove duplicate identity or leakage.'}


def cvat_links(ctx):
    result = {}
    review = ctx.reports / 'cvat_review'
    for path in (review / 'tasks').glob('*.json'):
        task = read_json(path)
        frames = review / 'frames' / f"{task['task_id']}.json"
        if task.get('state') != 'ready' or not frames.exists():
            continue
        for frame in read_json(frames):
            job = next(j for j in task['jobs'] if j['start_frame'] <= frame['frame'] <= j['stop_frame'])
            result.setdefault(frame['sha256'], {})[task['kind']] = job['url'] + f"?frame={frame['frame']}"
    return result


def approved_instance_set(ctx, row, detection_names):
    """Recognize an explicit human receipt tied to the current corrected mask set."""
    path = ctx.dataset / 'annotations/instance_corrections' / (row['sha256'] + '.json')
    if not path.exists():
        return False
    meta = read_json(path)
    if meta.get('state') not in ('approved', 'reviewed'):
        return False
    if not instance_review_valid(meta, row, ctx):
        raise ValueError('invalid_instance_human_review_evidence')
    if meta['state'] != 'approved':
        return False
    instances = meta.get('instances', [])
    for instance in instances:
        if detection_names.get(instance['detection_class_id']) != instance['detection_class']:
            raise ValueError('approved_instance_class_mismatch')
        if sha(instance['mask']) != instance['mask_sha256']:
            raise ValueError('approved_instance_mask_changed')
        # Current approved artifacts are rechecked, independent of the earlier SAM audit.
        with Image.open(instance['mask']) as image:
            if image.format != 'PNG' or image.mode != 'L' or image.size != (row['width'], row['height']):
                raise ValueError('approved_instance_dimensions_or_format_changed')
            counts = image.histogram()
        if not counts[1] or any(counts[2:]):
            raise ValueError('approved_instance_empty_or_nonbinary')
    return True


def inspect_candidate(ctx, row, detection_names):
    result = {'id': row['id'], 'sha256': row['sha256'], 'split': row['split'],
              'classes': row['classes'], 'expected_instances': row['objects'],
              'semantic_approved': False, 'instance_approved': False, 'flags': [], 'errors': []}
    try:
        if sha(row['image']) != row['sha256'] or sha(row['label']) != row['label_sha256']:
            raise ValueError('source_image_or_label_changed')
        boxes = read_boxes(row['label'], len(detection_names))
        if len(boxes) != row['objects']:
            raise ValueError('source_box_count_changed')
        meta, path, mask_hash = select_candidate(ctx, row)
        result.update(mask=meta['mask'], mask_sha256=mask_hash, metadata=str(path),
                      metadata_sha256=sha(path), kind=meta.get('kind'), state=meta.get('state'),
                      automatic_changed_pixels=meta.get('changed_pixels', 0))
        if meta.get('kind') in ('semantic', 'sam', 'fused', 'automatic_fusion_revision') and meta.get('state') in ('approved', 'reviewed'):
            raise ValueError('automatic_annotation_cannot_be_approved_in_place')
        stats = mask_statistics(meta['mask'], ctx.classes, row['width'], row['height'])
        result['flags'].extend(stats.pop('flags'))
        result.update(stats)
        result['semantic_approved'] = meta.get('state') == 'approved' and review_valid(meta, row, meta['mask'], ctx.taxhash)
        if meta.get('state') in ('approved', 'reviewed') and not review_valid(meta, row, meta['mask'], ctx.taxhash):
            raise ValueError('invalid_human_review_evidence')
        if meta.get('kind') == 'assistant_visual_correction':
            result['flags'].append('assistant_partial_correction_requires_review')
        if meta.get('state') == 'needs_correction':
            result['flags'].append('current_editor_changes_require_re_review')
        result['flags'].extend(meta.get('flags', []))
    except Exception as exc:
        result['errors'].append(str(exc))
    try:
        sam_path = ctx.annotation_dir('sam') / (row['sha256'] + '.json')
        sam = read_json(sam_path)
        if sam.get('image_sha256') != row['sha256'] or sam.get('taxonomy_sha256') != ctx.taxhash:
            raise ValueError('sam_input_identity_mismatch')
        instances = sam['instances']
        indices = [i['source_box_index'] for i in instances]
        result['instance_masks_declared'] = len(instances)
        result['missing_box_indices'] = sorted(set(range(row['objects'])) - set(indices))
        if len(indices) != len(set(indices)) or result['missing_box_indices'] or set(indices) - set(range(row['objects'])):
            raise ValueError('missing_or_duplicate_instance_box_indices')
        scores = []
        for instance in instances:
            if detection_names[instance['detection_class_id']] != instance['detection_class']:
                raise ValueError('instance_class_name_mismatch')
            if not Path(instance['mask']).is_file() or not instance.get('mask_sha256'):
                raise ValueError('missing_instance_mask_or_hash')
            score = instance.get('sam_quality_score')
            if score is not None:
                if not math.isfinite(float(score)):
                    raise ValueError('non_finite_sam_quality_score')
                scores.append(float(score))
        result['minimum_sam_score'] = min(scores) if scores else None
        result['low_sam_score_instances'] = sum(score < .5 for score in scores)
        if result['low_sam_score_instances']:
            result['flags'].append('low_sam_quality_score')
        result['sam_metadata_sha256'] = sha(sam_path)
        fingerprints = [(i['detection_class_id'], i['mask_sha256']) for i in instances]
        if len(set(fingerprints)) != len(fingerprints):
            result['flags'].append('duplicate_instance_masks_check')
    except Exception as exc:
        result['errors'].append(str(exc))
    finding = ctx.dataset / 'annotations/assistant_findings' / (row['sha256'] + '.json')
    if finding.exists():
        result['flags'].append('assistant_non_photo_candidate')
        result['assistant_finding'] = read_json(finding)
    if 'tiny_boxes' in row.get('warnings', []):
        result['flags'].append('very_small_objects')
    if 'exif_orientation_requires_coordinate_review' in row.get('warnings', []):
        result['flags'].append('verify_orientation')
    try:
        result['instance_approved'] = approved_instance_set(ctx, row, detection_names)
    except Exception as exc:
        result['errors'].append(str(exc))
    result['flags'] = sorted(set(result['flags']))
    result['automatic_check_passed'] = not result['errors']
    result['semantic_accuracy_measured'] = False
    result['requires_visual_review'] = not (result['semantic_approved'] and result['instance_approved'])
    return result


def prioritize(detail):
    score = {'train': 20, 'val': 80, 'test': 100}[detail['split']]
    if detail['errors']:
        score += 1000
    if 'assistant_non_photo_candidate' in detail['flags'] or 'non_photo_candidate' in detail['flags']:
        score += 500
    if 'all_ignore_no_supervision' in detail['flags']:
        score += 150
    if 'ramp' in detail['classes'] or 'glass_door' in detail['classes']:
        score += 50
    if 'stairs' in detail['classes']:
        score += 30
    score += 10 * len(detail['flags'])
    return score


def audit_training_quality(ctx, workers=6):
    started = now()
    rows = ctx.pilot()
    output = ctx.reports / 'training_quality'
    output.mkdir(parents=True, exist_ok=True)
    links = cvat_links(ctx)
    detection_names = yaml.safe_load((ctx.source / 'data.yaml').read_text(encoding='utf-8'))['names']
    details = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, result in enumerate(executor.map(lambda row: inspect_candidate(ctx, row, detection_names), rows), 1):
            result.update(semantic_url=links.get(result['sha256'], {}).get('semantic'),
                          instance_url=links.get(result['sha256'], {}).get('instances'))
            result['priority'] = prioritize(result)
            details.append(result)
            if i % 1000 == 0:
                print(f'QUALITY {i}/{len(rows)}', flush=True)
                write_json(output / 'progress.json', {'state': 'running', 'processed': i, 'total': len(rows), 'updated_at': now()})
    leakage = leakage_checks(rows, ctx.cfg.get('phash_radius', 4))
    write_json(output / 'split_integrity.json', leakage)
    pixel_counts = {split: Counter() for split in SPLITS}
    coverage = {split: Counter() for split in SPLITS}
    approved_coverage = {split: Counter() for split in SPLITS}
    approved = {split: 0 for split in SPLITS}
    for detail in details:
        pixel_counts[detail['split']].update(detail.get('pixels', {}))
        coverage[detail['split']].update(detail.get('pixels', {}).keys())
        approved[detail['split']] += detail['semantic_approved']
        if detail['semantic_approved']:
            approved_coverage[detail['split']].update(detail.get('pixels', {}).keys())
    class_rows = [{'id': cid, 'class': cls['name'], **{f'{split}_images': coverage[split][cls['name']] for split in SPLITS},
                   **{f'{split}_pixels': pixel_counts[split][cls['name']] for split in SPLITS}}
                  for cid, cls in ctx.classes.items()]
    missing = {split: [cls['name'] for cls in ctx.classes.values() if not coverage[split][cls['name']]] for split in SPLITS}
    tax_path = ctx.dataset / 'manifests/taxonomy_approval.json'
    tax = read_json(tax_path) if tax_path.exists() else {}
    tax_approved = bool(tax.get('taxonomy_sha256') == ctx.taxhash and tax.get('reviewer') and tax.get('approved_at'))
    errors = [{'id': d['id'], 'errors': d['errors']} for d in details if d['errors']]
    blockers = []
    blocker_codes = []
    def block(code, text):
        blocker_codes.append(code)
        blockers.append(text)
    if errors:
        block('integrity_errors', 'Quedan errores de integridad en archivos, metadatos u originales.')
    if any('all_ignore_no_supervision' in detail['flags'] for detail in details):
        block('all_ignore_masks', 'Hay imágenes sin píxeles supervisados: deben corregirse o excluirse de la versión para entrenar.')
    if not tax_approved:
        block('taxonomy_pending', 'La taxonomía candidata no tiene una aprobación humana vigente.')
    if leakage['confirmed_cross_split_groups']:
        block('confirmed_split_leakage', 'Hay imágenes o grupos de origen compartidos entre particiones.')
    if any(missing.values()):
        block('semantic_class_without_pixels', 'Hay clases semánticas sin píxeles candidatos en alguna partición.')
    counts = Counter(r['split'] for r in rows)
    if any(approved[split] != counts[split] for split in ('val', 'test')):
        block('evaluation_masks_pending', 'Falta aprobar visualmente todas las máscaras semánticas de validación y prueba.')
    if not approved['train']:
        block('training_masks_pending', 'Todavía no hay máscaras semánticas de entrenamiento con aprobación humana.')
    elif any(not approved_coverage['train'][cls['name']] for cls in ctx.classes.values()):
        block('approved_training_class_coverage', 'Faltan clases entre las máscaras de entrenamiento aprobadas.')
    instance_approved = sum(d['instance_approved'] for d in details)
    if instance_approved != len(rows):
        block('instance_coverage_pending', 'Falta aprobar la cobertura completa de objetos; SAM hereda las omisiones de las cajas originales.')
    total_pixels = sum(d.get('total_pixels', 0) for d in details)
    prior_path = ctx.reports / 'COMPLETION_AUDIT.json'
    prior = read_json(prior_path) if prior_path.exists() else {}
    prior_matches = (prior.get('selection_manifest_sha256') == sha(ctx.dataset / ctx.cfg['selection_manifest'])
                     and prior.get('taxonomy_sha256') == ctx.taxhash and prior.get('generation_complete') is True)
    summary = {'started_at': started, 'created_at': now(), 'images': len(rows), 'processed_images': len(details),
               'all_images_audited': len(rows) == len(details), 'splits': dict(counts),
               'selection_manifest_sha256': sha(ctx.dataset / ctx.cfg['selection_manifest']),
               'taxonomy_sha256': ctx.taxhash, 'taxonomy_human_approved': tax_approved,
               'selected_mask_kinds': dict(Counter(d.get('kind', 'missing') for d in details)),
               'images_with_integrity_errors': len(errors), 'errors': errors,
               'expected_instances': sum(r['objects'] for r in rows),
               'instance_masks_declared': sum(d.get('instance_masks_declared', 0) for d in details),
               'missing_instance_box_indices': sum(len(d.get('missing_box_indices', [])) for d in details),
               'instance_mask_pixel_hashes_rechecked': False, 'prior_complete_instance_pixel_audit_matches_manifest': bool(prior_matches),
               'prior_instance_pixel_audit': str(prior_path) if prior_matches else None,
               'class_pixel_counts_by_split': pixel_counts, 'class_image_coverage_by_split': coverage,
               'approved_class_image_coverage_by_split': approved_coverage,
               'classes_without_candidate_pixels': missing, 'approved_semantic_images_by_split': approved,
               'approved_instance_images': instance_approved, 'flag_counts': dict(Counter(f for d in details for f in d['flags'])),
               'images_with_flags': sum(bool(d['flags']) for d in details),
               'ignored_pixel_fraction': sum(d.get('ignored_pixels', 0) for d in details) / total_pixels if total_pixels else None,
               'confirmed_cross_split_groups': len(leakage['confirmed_cross_split_groups']),
               'potential_cross_split_near_duplicate_pairs': len(leakage['potential_cross_split_near_duplicates']),
               'images_without_known_capture_session': sum(not r.get('session_known', False) for r in rows),
               'ready_for_training': not blockers, 'blockers': blockers, 'blocker_codes': blocker_codes, 'training_started': False,
               'semantic_accuracy_measured': False, 'visually_perfect': False,
               'scope': 'Local versioned mask candidates; native CVAT edits must be imported before release.',
               'limitations': ['SAM quality scores are not measured pixel accuracy.',
                              'Unknown pixels remain ignore=255; no fabricated background or negative objects.',
                              'This audit rechecks every selected semantic PNG hash and dimensions; instance pixel checks use the separately recorded prior audit.',
                              'Unknown capture sessions limit source-group independence checks; zero detected leakage is not a guarantee of scene independence.',
                              'No images are deleted, no splits are reassigned, and no approval is generated.']}
    write_rows(output / 'image_quality.jsonl', details)
    write_json(output / 'review_index.json', {d['sha256']: {
        'flags': d['flags'], 'priority': d['priority'],
        'modified': bool(d.get('automatic_changed_pixels')),
        'approved': d['semantic_approved'] and d['instance_approved']} for d in details})
    write_rows(output / 'review_priority.csv', sorted(details, key=lambda d: (-d['priority'], d['id'])))
    write_rows(output / 'class_coverage.csv', class_rows)
    write_json(output / 'QUALITY_REPORT.json', summary)
    write_json(output / 'progress.json', {'state': 'completed', 'processed': len(details), 'total': len(rows), 'updated_at': now()})
    table = '\n'.join(f"| {r['class']} | {r['train_images']:,} | {r['val_images']:,} | {r['test_images']:,} |" for r in class_rows)
    (output / 'CALIDAD_PARA_ENTRENAR.md').write_text(
        '# Calidad de la segmentación para entrenar\n\n'
        f"Auditadas {len(details):,}/{len(rows):,} imágenes. Errores de integridad: {len(errors):,}. "
        f"Instancias declaradas: {summary['instance_masks_declared']:,}/{summary['expected_instances']:,}.\n\n"
        'La auditoría es estructural y de cobertura: no mide exactitud visual ni convierte propuestas en etiquetas validadas.\n\n'
        '| Clase semántica | Train con píxeles | Val con píxeles | Test con píxeles |\n| --- | ---: | ---: | ---: |\n' + table + '\n\n'
        '## Pendientes antes del entrenamiento\n\n' + '\n'.join('- ' + b for b in blockers) + '\n\n'
        'Revisar primero `review_priority.csv`. Los enlaces permiten corregir en CVAT. '
        'No se ha entrenado ni aprobado automáticamente ninguna máscara.\n', encoding='utf-8')
    print(json.dumps({key: summary[key] for key in ('images', 'processed_images', 'images_with_integrity_errors', 'instance_masks_declared', 'ready_for_training', 'classes_without_candidate_pixels')}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/segmentation_full.yaml')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    audit_training_quality(FullContext(args.config), max(1, args.workers))


if __name__ == '__main__':
    main()

import json
from pathlib import Path
import struct
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'evaluation'))
import campus22_schema as schema
from prepare_precision_data import mapping, project, prepare, check
from precision_workflow import sweep, select, analyze
from precision_review import import_reports, merge_reviewed
from compare_precision_models import project_record


def prediction(cls, score, box=(.1, .1, .9, .9)):
    return {'class_id': cls, 'confidence': score, 'bbox': list(box)}


def test_projection_merges_doors_keeps_vehicles_only_outside_and_deduplicates():
    _, _, campus, outside = mapping('campus')
    _, _, indoor, inside = mapping('indoors')
    assert len(campus) == 17 and len(indoor) == 13
    assert outside[13] == outside[14] == campus.index('door')
    assert 1 in outside and 1 not in inside
    assert not ({8, 9, 19, 21} & set(outside))
    boxes = [[13, .5, .5, .2, .2], [14, .5, .5, .2, .2], [9, .5, .5, .2, .2]]
    assert len(project(boxes, outside)) == 1


def test_sweep_counts_duplicates_wrong_classes_and_strict_float32_boundary():
    boundary = struct.unpack('<f', struct.pack('<f', .55))[0]
    rows = [{'truth': [prediction(0, 1)], 'predictions': [prediction(0, .9), prediction(0, boundary), prediction(1, .8)]}]
    table = sweep(rows, cutoffs=(.30, .55), names=['person', 'car'])
    assert table['person'][0]['tp'] == 1 and table['person'][0]['fp'] == 1
    assert table['person'][1]['tp'] == 1 and table['person'][1]['fp'] == 0
    assert table['car'][1]['fp'] == 1


def test_threshold_selection_preserves_recall_constraint_and_avoids_unsupported_classes():
    rows = [{'threshold': .30, 'support': 100, 'tp': 50, 'recall': .50, 'f0_5': .5},
            {'threshold': .55, 'support': 100, 'tp': 42, 'recall': .42, 'f0_5': .7},
            {'threshold': .85, 'support': 100, 'tp': 20, 'recall': .20, 'f0_5': .9}]
    assert select({'person': rows})['person']['threshold'] == .55
    small = [{**r, 'support': 5} for r in rows]
    assert select({'ramp': small})['ramp']['supported'] is False
    assert select({'ramp': small})['ramp']['threshold'] == .30


def test_threshold_analysis_rejects_test_data(tmp_path):
    schema.save_json(tmp_path / 'run.json', {'split': 'test', 'names': schema.CLASSES})
    with pytest.raises(ValueError, match='validation'):
        analyze(tmp_path)


def source_row(tmp_path, subset, *, approved=True, cls=0):
    image = tmp_path / f'{subset}.jpg'
    Image.new('RGB', (60, 40), {'train': 'red', 'val': 'blue', 'test': 'green'}[subset]).save(image)
    label = tmp_path / f'{subset}.txt'
    schema.write_labels(label, [[cls, .5, .5, .2, .2]])
    return {'id': subset, 'image': str(image), 'label': str(label), 'split': subset,
            'original_split': subset, 'resolved_split': subset, 'sha256': schema.sha(image),
            'source': 'fixture', 'group': subset, 'group_id': subset,
            'phash': {'train': '0' * 16, 'val': 'f' * 16, 'test': 'a' * 16}[subset],
            'review_status': 'approved' if approved else 'needs_review', 'coverage_complete': approved,
            'provenance_reviewed': approved, 'reviewer': 'Reviewer' if approved else None,
            'reviewed_at': '2026-11-17T12:00:00+00:00', 'reviewed_image_sha256': schema.sha(image),
            'reviewed_label_sha256': schema.sha(label), 'input_label_sha256': schema.sha(label)}


def test_preparation_preserves_holdouts_and_rejects_inherited_empty_negatives(tmp_path):
    rows = [source_row(tmp_path, 'train'), source_row(tmp_path, 'val', approved=False, cls=21), source_row(tmp_path, 'test')]
    schema.write_manifest(tmp_path / 'source.jsonl', rows)
    out = tmp_path / 'candidate'
    result = prepare(tmp_path / 'source.jsonl', out, include_inherited=True)
    assert not result['ready']
    prepared = schema.read_manifest(out / 'manifest.jsonl')
    assert [r['split'] for r in prepared] == ['train', 'test']
    assert prepared[0]['reviewed_label_sha256'] == rows[0]['reviewed_label_sha256']
    assert schema.read_manifest(out / 'excluded.jsonl')[0]['reason'] == 'unreviewed_empty_projection'
    Path(prepared[0]['label']).write_text('0 .5 .5 .3 .3\n')
    assert any('content changed' in e for e in check(out / 'data.yaml')['errors'])


def test_explicit_phone_report_is_only_a_review_proposal_and_keeps_session_group(tmp_path):
    folder = tmp_path / 'phone'
    folder.mkdir()
    Image.new('RGB', (60, 40), 'red').save(folder / 'capture-1.jpg')
    detection = {'class_id': 0, 'label': 'person', 'confidence': .9,
                 'bbox': {'left': .1, 'top': .1, 'right': .9, 'bottom': .9}}
    schema.save_json(folder / 'capture-1.json', {'schema_version': 1, 'explicit_user_save': True,
        'session_id': 'route_01', 'issue_type': 'false_positive', 'image_width': 60, 'image_height': 40,
        'detections': [detection], 'raw_detections': [detection]})
    result = import_reports(folder, tmp_path / 'imported')
    assert not result['training_ready']
    row = schema.read_manifest(tmp_path / 'imported/manifest.jsonl')[0]
    assert row['review_status'] == 'needs_review' and not row['verified_negative']
    assert not row['coverage_complete'] and row['group'] == 'campus-session:route_01'
    assert len(schema.read_labels(row['label'])) == 1


def test_merge_refuses_moving_a_validation_image_into_training(tmp_path):
    source = source_row(tmp_path, 'val')
    schema.write_manifest(tmp_path / 'source.jsonl', [source])
    correction = {**source, 'split': 'train', 'review_package_id': 'review-1'}
    schema.write_manifest(tmp_path / 'correction.jsonl', [correction])
    with pytest.raises(ValueError, match='source split'):
        merge_reviewed(tmp_path / 'source.jsonl', [tmp_path / 'correction.jsonl'], tmp_path / 'merged.jsonl')


def test_comparison_projects_truth_and_predictions_using_same_class_mapping():
    _, _, names, old_to_new = mapping('campus')
    result = project_record({'truth': [prediction(13, 1), prediction(21, 1)],
                             'predictions': [prediction(14, .9), prediction(21, .9)]}, old_to_new)
    assert len(result['truth']) == len(result['predictions']) == 1
    assert result['truth'][0]['class_id'] == result['predictions'][0]['class_id'] == names.index('door')

"""Integrity, conservative quality claims and full-manifest audit coverage."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from test_full_segmentation import full
from test_semantic_preparation import project, add_proposals
from tools.semantic_preparation.common import read_json, save_mask, sha, write_json
from tools.semantic_preparation.training_quality import (
    select_candidate, mask_statistics, leakage_checks, inspect_candidate, audit_training_quality, approved_instance_set)
from tools.cvat_review.review_receipts import persist_frame_review


def test_manual_candidate_wins_over_automatic_and_bad_manual_hash_does_not_fall_back(full):
    add_proposals(full)
    row = full.pilot()[0]
    original, _, _ = select_candidate(full, row)
    mask = full.dataset / 'manual.png'
    save_mask(mask, np.zeros((32, 48), dtype=np.uint8))
    record = {**original, 'mask': str(mask), 'mask_sha256': sha(mask)}
    path = full.dataset / 'annotations/reviewed' / (row['sha256'] + '.json')
    write_json(path, record)
    assert select_candidate(full, row)[0]['mask'] == str(mask)
    save_mask(mask, np.ones((32, 48), dtype=np.uint8))
    with pytest.raises(ValueError, match='hash_mismatch'):
        select_candidate(full, row)


def test_auto_corrected_candidate_is_used_and_taxonomy_checked(full):
    add_proposals(full)
    row = full.pilot()[0]
    original, _, _ = select_candidate(full, row)
    path = full.dataset / 'annotations/auto_corrected' / (row['sha256'] + '.json')
    write_json(path, {**original, 'kind': 'automatic_fusion_revision', 'mask_sha256': sha(original['mask'])})
    assert select_candidate(full, row)[0]['kind'] == 'automatic_fusion_revision'
    write_json(path, {**original, 'taxonomy_sha256': 'stale'})
    with pytest.raises(ValueError, match='identity_mismatch'):
        select_candidate(full, row)


def test_mask_statistics_never_treats_ignore_as_background(tmp_path):
    mask = tmp_path / 'mask.png'
    save_mask(mask, np.array([[255,255],[255,7]], dtype=np.uint8))
    detail = mask_statistics(mask, {7: {'name': 'person'}}, 2, 2)
    assert detail['pixels'] == {'person': 1}
    assert detail['ignored_fraction'] == .75
    assert detail['flags'] == ['over_70_percent_unknown']
    save_mask(mask, np.full((2,2),255,dtype=np.uint8))
    assert mask_statistics(mask, {7: {'name': 'person'}}, 2, 2)['flags'] == ['all_ignore_no_supervision']
    Image.new('RGB',(2,2)).save(mask)
    with pytest.raises(ValueError, match='format_or_dimensions'):
        mask_statistics(mask, {7: {'name': 'person'}}, 2, 2)


def test_near_similarity_is_triage_and_exact_or_group_leakage_is_confirmed():
    rows = [{'id':'a','sha256':'aaa','group':'a','split':'train','phash':'0'},
            {'id':'b','sha256':'bbb','group':'b','split':'test','phash':'1'}]
    detail = leakage_checks(rows, 1)
    assert not detail['confirmed_cross_split_groups']
    assert len(detail['potential_cross_split_near_duplicates']) == 1
    rows[1]['sha256'] = 'aaa'
    detail = leakage_checks(rows, 1)
    assert detail['confirmed_cross_split_groups'][0]['type'] == 'exact_image'
    assert not detail['potential_cross_split_near_duplicates']
    rows[1].update(sha256='bbb', group='a')
    assert leakage_checks(rows, 1)['confirmed_cross_split_groups'][0]['type'] == 'source_group'


def test_full_audit_records_every_image_even_when_instance_metadata_missing(full):
    add_proposals(full)
    summary = audit_training_quality(full, workers=2)
    assert summary['images'] == summary['processed_images'] == 4
    assert summary['images_with_integrity_errors'] == 4
    assert not summary['ready_for_training'] and not summary['training_started']
    assert summary['approved_semantic_images_by_split'] == {'train':0,'val':0,'test':0}
    assert summary['approved_instance_images'] == 0
    assert 'indoor_floor' in summary['classes_without_candidate_pixels']['train']
    lines = (full.reports/'training_quality/image_quality.jsonl').read_text().splitlines()
    assert len(lines) == 4
    assert (full.reports/'training_quality/review_priority.csv').exists()
    index = read_json(full.reports/'training_quality/review_index.json')
    assert len(index) == 4
    assert set(next(iter(index.values()))) == {'flags','priority','modified','approved'}
    assert all(value['approved'] is False for value in index.values())


def test_instance_approval_uses_receipt_and_current_mask_hash(full):
    row = full.pilot()[0]
    shape = SimpleNamespace(frame=0, label_id=7, z_order=0, id=1,
        to_dict=lambda: {'type':'mask', 'points':[1,2,3], 'label_id':7, 'z_order':0})
    location = {'frame':0, 'sha256':row['sha256'], 'width':48, 'height':32}
    labels = [SimpleNamespace(id=7,name='person')]
    meta = persist_frame_review(full,row,'instances',location,[shape],labels,
        rasterize=lambda *_: np.ones((32,48),dtype=np.uint8),
        decision='approved',reviewer='fixture reviewer',confirmed=True,approve_for_training=True)
    assert approved_instance_set(full,row,{0:'person'})
    save_mask(meta['instances'][0]['mask'],np.zeros((32,48),dtype=np.uint8))
    with pytest.raises(ValueError,match='invalid_instance_human_review'):
        approved_instance_set(full,row,{0:'person'})

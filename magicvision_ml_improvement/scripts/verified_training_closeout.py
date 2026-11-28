"""Close the human-source experiment with an evidence-bound release decision.

This does not train, predict, choose thresholds, or modify the deployed model.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/verified_training_20261118'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def training_details(name):
    run = ROOT / 'training/semantic_runs' / name
    status = read(run / 'status.json')
    if status['status'] != 'trained':
        raise ValueError('Cannot close an incomplete training run')
    with (run / 'fit/results.csv').open(encoding='utf-8', newline='') as stream:
        epochs = list(csv.DictReader(stream))
    weights = Path(status['best_weights'])
    return {'run': name, 'completed_epochs': len(epochs), 'weights': str(weights),
            'weights_sha256': sha(weights), 'elapsed_seconds': status['elapsed_seconds'],
            'training_protocol_sha256': sha(run / 'protocol.json'),
            'results_csv_sha256': sha(run / 'fit/results.csv')}


def closeout():
    ade = read(ROOT / 'datasets/verified_ade150_v1/preparation.json')
    trash = read(ROOT / 'datasets/verified_trash_train_v1/preparation.json')
    policy_path = ROOT / 'configs/verified_training_policy.json'
    assert ade['policy_sha256'] == trash['policy_sha256'] == sha(policy_path)
    ade_result = read(REPORT / 'ade_candidate_val/comparison.json')
    validation_path = REPORT / 'trash_val/comparison.json'
    validation = read(validation_path)
    frozen = read(REPORT / 'trash_frozen_selection.json')
    test_path = REPORT / 'trash_test/comparison.json'
    test = read(test_path)
    assert sha(validation_path) == frozen['validation_comparison_sha256']
    assert frozen['LVIS_test_predictions_seen'] is False
    assert validation['candidate']['passed']
    assert frozen['checkpoint_sha256'] == validation['checkpoint_sha256'] == test['checkpoint_sha256']
    assert frozen['data_manifest_sha256'] == test['data_manifest_sha256'] == trash['manifest_sha256']
    assert frozen['threshold'] == validation['candidate']['threshold'] == test['candidate']['threshold']
    assert frozen['mode'] == validation['candidate']['mode'] == test['candidate']['mode']
    assert not test['threshold_tuned_on_this_split']
    # Preserve the raw evaluator artifact before correcting only its provenance flag.
    if not test['frozen_before_test']:
        backup = test_path.with_name('comparison_before_metadata_correction.json')
        if backup.exists():
            raise FileExistsError(backup)
        backup.write_bytes(test_path.read_bytes())
        test['frozen_before_test'] = True
        test['threshold_selection_split'] = 'val'
        test['frozen_validation_policy_sha256'] = sha(validation_path)
        write(test_path, test)
        write(test_path.with_name('metadata_correction.json'), {
            'at': datetime.now(timezone.utc).isoformat(),
            'original_artifact_sha256': sha(backup),
            'corrected_artifact_sha256': sha(test_path),
            'reason': 'The original flag reported split==val rather than actual threshold freezing. Test inputs matched the saved freeze before inference.',
            'metrics_thresholds_and_acceptance_unchanged': True,
            'predictions_rerun': False})
    snapshot = read(ROOT / 'reports/priority4_public_evaluation/manual_files_before.json')
    manual = [{'path': p, 'unchanged': Path(p).is_file() and sha(p) == expected}
              for p, expected in snapshot.items()]
    if not all(r['unchanged'] for r in manual):
        raise ValueError('A preserved manual/history file changed')
    write(REPORT / 'manual_files_preserved.json', manual)
    apk = ROOT.parent / '01_app_magicvision_final/MagicVision_1.1.3_PRIORIDADES.apk'
    apk_sha = sha(apk)
    assert apk_sha == 'a8f98338b045416ccd915b5d4b987a5af42467e21a8216f201564eca5c1539a0'
    assert ade_result['candidate_passed'] is False
    assert test['candidate']['passed'] is False
    checks = {}
    for filename, expected in (('verified_ade150_final_check.log', ade), ('verified_trash_final_check.log', trash)):
        path = ROOT / 'reports' / filename
        content = path.read_text(encoding='utf-16')
        parsed = json.loads(content[content.index('{'):])
        assert parsed['manifest_sha256'] == expected['manifest_sha256']
        checks[filename] = {'passed': True, 'sha256': sha(path)}
    test_log = ROOT / 'reports/verified_training_tests.log'
    test_text = test_log.read_text(encoding='utf-16')
    count = re.search(r'(\d+) passed', test_text)
    assert count and 'failed' not in test_text
    checks['focused_tests'] = {'passed': int(count.group(1)), 'sha256': sha(test_log)}
    decisions = []
    for name, evidence, reason in (
        ('verified_ade150_s_v3', REPORT / 'ade_candidate_val/comparison.json',
         'Failed the fixed validation improvement and per-class regression gates.'),
        ('verified_trash_s_v1', test_path,
         'Frozen veto improved pixel precision but failed the independent-test 90% minimum. Raw replacement already failed validation.')):
        details = training_details(name)
        decision = {**details, 'release_approved': False, 'decision': 'reject_for_release',
                    'reason': reason, 'evidence': str(evidence), 'evidence_sha256': sha(evidence),
                    'source_policy_sha256': sha(policy_path), 'deployed': False,
                    'android_detector_contract_compatible': False, 'phone_validated': False,
                    'usage': 'Research checkpoint only; do not replace app detection assets.'}
        write(ROOT / 'training/semantic_runs' / name / 'release_decision.json', decision)
        decisions.append(decision)
    before, after = test['baseline'], test['candidate']
    result = {
        'closed_at': datetime.now(timezone.utc).isoformat(),
        'decision': 'Both completed candidates rejected for app release',
        'source_policy': str(policy_path), 'source_policy_sha256': sha(policy_path),
        'human_original_source_photographs': ade['images'] + trash['source_images'],
        'ade150': ade, 'lvis_trash_training': trash,
        'automatic_training_targets': 0, 'assistant_training_targets': 0,
        'eligible_exported_campus_manual_masks_used': 0,
        'manual_history_files_preserved': len(manual),
        'ade_validation': {'images': ade_result['images'],
            'baseline_priority_miou': ade_result['baseline']['priority_miou'],
            'candidate_priority_miou': ade_result['candidate']['priority_miou'],
            'passed': ade_result['candidate_passed']},
        'trash_validation': {'baseline': validation['baseline'], 'selected': validation['candidate'],
                             'alternatives': validation['predeclared_alternatives']},
        'trash_test': {'images': test['images'], 'verified_negative_images': test['verified_negative_images'],
            'baseline': before, 'candidate': after,
            'false_positive_pixel_reduction_percent': 100 * (1 - after['fp_pixels'] / before['fp_pixels']),
            'retained_true_positive_pixels_percent': 100 * after['tp_pixels'] / before['tp_pixels'],
            'baseline_uncertainty': test['baseline_uncertainty'],
            'candidate_uncertainty': test['candidate_uncertainty'],
            'threshold_frozen_before_test': True, 'test_reused_for_tuning': False},
        'validation_protocol_amendment': read(REPORT / 'selection_plan_amendment.json'),
        'release_decisions': decisions,
        'final_verification': checks,
        'app': {'apk': str(apk), 'sha256': apk_sha, 'modified_in_this_experiment': False,
                'phone_validated': False},
        'evidence_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (
            validation_path, test_path, REPORT / 'trash_frozen_selection.json',
            REPORT / 'selection_plan.json', REPORT / 'selection_plan_amendment.json',
            REPORT / 'ade_candidate_val/comparison.json', REPORT / 'manual_files_preserved.json')},
        'limits': [
            'Source provenance verified against original public human annotations; not every boundary independently reviewed locally.',
            'ADE test is a previously used public benchmark; it was not reopened for this candidate.',
            'LVIS experiment partitions are source-photo isolated; foundation pretraining image exclusion cannot be guaranteed.',
            'Pixel precision and recall are not mobile object-detection accuracy or campus validation.',
            'No newly verified separate glass-door labels; generic glass masks were not relabelled as doors.',
            'No guarantee of zero false positives.']}
    write(REPORT / 'summary.json', result)
    print(json.dumps({'decision': result['decision'], 'human_original_source_photographs': result['human_original_source_photographs'],
                      'manual_files_preserved': len(manual), 'apk_unchanged': True}, ensure_ascii=False))
    return result


if __name__ == '__main__':
    closeout()

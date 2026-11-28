"""Fixed association audit on official DPM detections and human MOT17 GT.

This is not an official MOTChallenge score and does not use GT as predictions.
No image, box, or model-generated label from this audit is a training target.
"""
from __future__ import annotations
import argparse
import configparser
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'datasets/public_segmented_sources/mot17_temporal/MOT17-05-DPM'
OUT = ROOT / 'reports/integral_optimization_20261118'
PREFIX = 'android_temporal'
WIDTH, HEIGHT, FRAME_RATE, FRAME_COUNT = 640, 480, 14, 837
TRACKS_PATH = None


def artifact(name):
    return OUT / (PREFIX + '_' + name)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.array(a), np.array(b)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    return inter / ((a[:, 2:] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:] - b[:, :2]).prod(-1)[None] - inter).clip(1e-12)


def normalized_box(row):
    x, y, w, h = row[2:6]
    # MOTChallenge coordinates are one-based.
    return [max(0., (x-1) / WIDTH), max(0., (y-1) / HEIGHT), min(1., (x+w-1) / WIDTH), min(1., (y+h-1) / HEIGHT)]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = artifact('protocol.json')
    if protocol.exists():
        raise FileExistsError('Preserve the frozen sequence audit protocol')
    save(protocol, {'frozen_at': datetime.now(timezone.utc).isoformat(),
        'source_sequence': SOURCE.name, 'frames': FRAME_COUNT, 'source_fps': FRAME_RATE, 'coordinate_width': WIDTH, 'coordinate_height': HEIGHT,
        'detector': 'Official public DPM detections; NOT MagicVision YOLO',
        'ground_truth': 'Official human MOT17 pedestrian trajectories; class1, marked valid',
        'dpm_confidence_floor': 0.0, 'sampling_steps': [1, FRAME_RATE // 2, FRAME_RATE],
        'iou_match_threshold': .5, 'visibility_threshold': 0.0,
        'semantics': 'Same observed detections for both trackers; same .3 association IoU; predictions used only to identify currently observed boxes.',
        'selection': 'Do not change thresholds after reading this evaluation. Compare ID changes, current detection FP/FN, and persistent false tracks; document tradeoffs.',
        'det_sha256': sha(SOURCE / 'det.txt'), 'gt_sha256': sha(SOURCE / 'gt.txt'),
        'not_official_MOTChallenge_score': True, 'training_data_used': False,
        'campus_validation': False, 'android_device_tested': False})
    det = np.loadtxt(SOURCE / 'det.txt', delimiter=',')
    sequences = {}
    for step in [1, FRAME_RATE // 2, FRAME_RATE]:
        frames = []
        for frame in range(1, FRAME_COUNT + 1, step):
            selected = det[(det[:, 0] == frame) & (det[:, 6] >= 0)]
            items = []
            for row in selected:
                box = normalized_box(row)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                items.append({'class_id': 0, 'label': 'person', 'confidence': 1 / (1+math.exp(-float(row[6]))),
                    'bbox': dict(zip(['left', 'top', 'right', 'bottom'], box))})
            frames.append({'frame': frame, 'time_ms': round((frame - 1) * 1000 / FRAME_RATE), 'detections': items})
        sequences[str(FRAME_RATE / step) + '_fps'] = frames
    save(artifact('input.json'), {'sequences': sequences})
    print('Frozen protocol and DPM observation input prepared')


def summarize():
    protocol = read(artifact('protocol.json'))
    assert protocol['det_sha256'] == sha(SOURCE / 'det.txt')
    assert protocol['gt_sha256'] == sha(SOURCE / 'gt.txt')
    input_data = read(artifact('input.json'))['sequences']
    output = read(TRACKS_PATH or artifact('tracks.json'))['sequences']
    gt = np.loadtxt(SOURCE / 'gt.txt', delimiter=',')
    results = {}
    for name, frames in input_data.items():
        result = {'frames': len(frames), 'detector': protocol['detector'],
                  'actual_person_alerts_20s_by_direction': output[name].get('actual_person_alerts_20s_by_direction'),
                  'theoretical_per_track_7s_counter': output[name].get('theoretical_per_track_7s_counter')}
        for mode in ['baseline', 'motion_association']:
            history, fragments, interruptions, matched_before = {}, 0, set(), set()
            id_changes = tp = fp = fn = ignored_count = 0
            false_tracks = {}
            tracked = {r['frame']: r['track_ids'] for r in output[name][mode]}
            for row in frames:
                frame, observations = row['frame'], row['detections']
                all_gt = gt[gt[:, 0] == frame]
                truth = all_gt[(all_gt[:, 6] == 1) & (all_gt[:, 7] == 1)]
                ignored = all_gt[(all_gt[:, 6] != 1) | (all_gt[:, 7] != 1)]
                boxes = [[r['bbox'][k] for k in ['left', 'top', 'right', 'bottom']] for r in observations]
                true_boxes = [normalized_box(r) for r in truth]
                overlap = iou(boxes, true_boxes)
                matched = {}
                if overlap.size:
                    ii, jj = linear_sum_assignment(np.where(overlap >= .5, -overlap, 10))
                    matched = {int(i): int(j) for i, j in zip(ii, jj) if overlap[i, j] >= .5}
                tp += len(matched)
                fn += len(truth) - len(matched)
                seen = set()
                for pred_index, gt_index in matched.items():
                    gt_id = int(truth[gt_index, 1]); track_id = tracked[frame][pred_index]
                    if gt_id in history and history[gt_id] != track_id:
                        id_changes += 1
                    if gt_id in matched_before and gt_id in interruptions:
                        fragments += 1
                    history[gt_id] = track_id
                    matched_before.add(gt_id); interruptions.discard(gt_id); seen.add(gt_id)
                interruptions.update(int(r[1]) for r in truth if int(r[1]) in matched_before and int(r[1]) not in seen)
                ignore_overlap = iou(boxes, [normalized_box(r) for r in ignored])
                for index in range(len(observations)):
                    if index in matched:
                        continue
                    if ignore_overlap.shape[1] and ignore_overlap[index].max() >= .5:
                        ignored_count += 1
                        continue
                    fp += 1
                    track = tracked[frame][index]
                    false_tracks.setdefault(track, []).append(row['time_ms'])
            persistent = [times for times in false_tracks.values() if len(times) >= 2 and times[-1] - times[0] >= 1000]
            result[mode] = {'matched_detection_observations': tp, 'false_detection_observations': fp,
                'missed_human_boxes': fn, 'ignored_detection_observations': ignored_count,
                'ground_truth_identity_track_id_changes': id_changes,
                'detection_visibility_fragments': fragments,
                'false_track_ids_with_>=1s_span_and_>=2_observations': len(persistent),
                'maximum_false_track_span_ms': max((t[-1]-t[0] for t in false_tracks.values()), default=0),
                'host_association_ms': output[name]['baseline_host_ms' if mode == 'baseline' else 'motion_host_ms']}
        assert result['baseline']['false_detection_observations'] == result['motion_association']['false_detection_observations']
        assert result['baseline']['matched_detection_observations'] == result['motion_association']['matched_detection_observations']
        results[name] = result
    save(artifact('mot_results.json'), {'protocol_sha256': sha(artifact('protocol.json')),
        'results': results, 'not_official_MOTChallenge_score': True,
        'scope': 'Real moving-camera sequence and official DPM observations, not MagicVision detection accuracy; simplified fixed-IoU GT matching.',
        'predicted_boxes_emitted': 0, 'new_positive_detections_created': 0,
        'android_device_tested': False})
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['prepare', 'summarize'])
    parser.add_argument('--sequence', default='MOT17-05-DPM', choices=['MOT17-05-DPM', 'MOT17-09-DPM'])
    parser.add_argument('--prefix', default='android_temporal')
    parser.add_argument('--tracks', type=Path)
    args = parser.parse_args()
    SOURCE = SOURCE.parent / args.sequence
    PREFIX = args.prefix
    TRACKS_PATH = args.tracks
    config = configparser.ConfigParser()
    config.read(SOURCE / 'seqinfo.ini')
    info = config['Sequence']
    WIDTH, HEIGHT, FRAME_RATE, FRAME_COUNT = (int(info[k]) for k in ['imWidth', 'imHeight', 'frameRate', 'seqLength'])
    prepare() if args.operation == 'prepare' else summarize()

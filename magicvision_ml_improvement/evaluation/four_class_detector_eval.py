"""Offline box evaluation and Android-ID adapter for an actual four-class detector.

Semantic connected components are not accepted as instance ground truth. Each
validation photograph declares the classes with exhaustive original human box
coverage; other classes are excluded rather than treated as verified negatives.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from evaluation.four_class_eval import letterbox_geometry, preprocess_rgb


NAMES = ('person', 'trash_can', 'stairs', 'door')
MODEL_TO_CANONICAL = (0, 10, 5, 13)
CANONICAL_TO_MODEL = {canonical: model for model, canonical in enumerate(MODEL_TO_CANONICAL)}
HUMAN_ORIGINS = {'public_original_human_bbox', 'public_original_human_polygon'}


def _thresholds(value):
    if isinstance(value, Mapping):
        if set(value) != set(NAMES):
            raise ValueError('Threshold dictionary must declare exactly the four model classes')
        value = [value[name] for name in NAMES]
    values = np.asarray(value, dtype=np.float32).reshape(-1)
    if len(values) == 1:
        values = np.repeat(values, 4)
    if len(values) != 4 or not np.isfinite(values).all() or np.any((values < 0) | (values >= 1)):
        raise ValueError('Supply one or four finite thresholds in [0,1)')
    return values


def remap_model_class(model_class):
    """Four model IDs -> stable app IDs; door maps to13, never glass_door14."""
    if isinstance(model_class, bool) or not isinstance(model_class, (int, np.integer)) or model_class not in range(4):
        raise ValueError('Four-class model IDs must be integers 0..3')
    return MODEL_TO_CANONICAL[int(model_class)]


def decode_end2end_detections(raw, image_shape, imgsz=640, *, confidence_floor=.30,
                             thresholds=None, max_detections=100, class_space='four_class'):
    """Decode xyxy/conf/class rows with the app's strict float32 score boundary.

    No extra NMS is applied. The original22 baseline is first limited globally
    to max_detections, then projected to the same four classes, matching the app
    decoder followed by its class policy. Returned boxes use original pixels.
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != 6 or not np.issubdtype(raw.dtype, np.floating):
        raise ValueError('Expected floating [N,6] xyxy/conf/class end-to-end rows')
    if class_space not in ('four_class', 'canonical22') or int(max_detections) < 1:
        raise ValueError('Invalid detector class space or maximum detection count')
    floor = np.float32(confidence_floor)
    limits = _thresholds(confidence_floor if thresholds is None else thresholds)
    if not np.isfinite(floor) or floor < 0 or floor >= 1:
        raise ValueError('Confidence floor must be in [0,1)')
    h, w = map(int, image_shape)
    input_shape = (int(imgsz), int(imgsz)) if isinstance(imgsz, int) else tuple(imgsz)
    _, _, top, left = letterbox_geometry((h, w), input_shape)
    gain = min(input_shape[0] / h, input_shape[1] / w)
    candidates = []
    maximum_class = 4 if class_space == 'four_class' else 22
    for row in raw:
        if not np.isfinite(row).all():
            continue
        x1, y1, x2, y2, score, category = row
        if (score <= floor or score > 1 or category != int(category) or category < 0
                or category >= maximum_class or x2 <= x1 or y2 <= y1):
            continue
        box = np.array([(x1 - left) / gain, (y1 - top) / gain,
                        (x2 - left) / gain, (y2 - top) / gain], dtype=np.float64)
        box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        candidates.append((float(score), int(category), box.tolist()))
    candidates.sort(key=lambda value: value[0], reverse=True)
    result = []
    for score, category, box in candidates[:int(max_detections)]:
        model_class = category if class_space == 'four_class' else CANONICAL_TO_MODEL.get(category)
        if model_class is None or score <= limits[model_class]:
            continue
        result.append({'class_id': model_class, 'canonical_class_id': remap_model_class(model_class),
                       'bbox_xyxy': box, 'score': score})
    return result


def validate_rows(rows, *, verify_image_hashes=False):
    """Require source human box lineage and explicit class completeness on val."""
    rows = list(rows)
    seen_ids, seen_photos = set(), set()
    for row in rows:
        if row.get('split') != 'val' or row.get('annotation_origin') not in HUMAN_ORIGINS:
            raise ValueError('Detector evaluation accepts only original human box/polygon validation annotations')
        if row.get('automatic_targets_used', 0) or row.get('derived_from_semantic_components', False):
            raise ValueError('Semantic components and automatic targets are not original instance-box annotations')
        if (not row.get('source') or not isinstance(row.get('source_annotation_sha256'), str)
                or len(row['source_annotation_sha256']) != 64):
            raise ValueError('Original box source and annotation checksum are required')
        if row.get('id') in seen_ids or row.get('sha256') in seen_photos:
            raise ValueError('Validation photograph IDs and hashes must be unique')
        if not isinstance(row.get('id'), str) or not isinstance(row.get('sha256'), str) or len(row['sha256']) != 64:
            raise ValueError('Validation photographs require an ID and SHA256')
        seen_ids.add(row['id']); seen_photos.add(row['sha256'])
        if (not isinstance(row.get('width'), int) or not isinstance(row.get('height'), int)
                or min(row['width'], row['height']) < 1):
            raise ValueError('Original image dimensions must be positive integers')
        exhaustive = row.get('exhaustive_classes')
        if (not isinstance(exhaustive, list) or not exhaustive or len(set(exhaustive)) != len(exhaustive)
                or any(isinstance(value, bool) or not isinstance(value, int) or value not in range(4) for value in exhaustive)):
            raise ValueError('Declare a nonempty set of exhaustively annotated class IDs0..3')
        for box in row.get('boxes', []):
            remap_model_class(box['class_id'])
            coordinates = np.asarray(box['bbox_xyxy'], dtype=float)
            if (coordinates.shape != (4,) or not np.isfinite(coordinates).all()
                    or np.any(coordinates < 0) or coordinates[2] > row['width'] or coordinates[3] > row['height']
                    or coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]):
                raise ValueError('Human GT boxes must use valid original pixel xyxy coordinates')
        if verify_image_hashes:
            with Path(row['image']).open('rb') as image:
                actual = hashlib.file_digest(image, 'sha256').hexdigest()
            if actual != row['sha256']:
                raise ValueError('Original validation photograph hash changed: ' + row['id'])
    if not rows:
        raise ValueError('Supply nonempty original human detector validation rows')
    return rows


def _iou(box, others):
    others = np.asarray(others, dtype=np.float64).reshape(-1, 4)
    if not len(others):
        return np.zeros(0)
    box = np.asarray(box, dtype=np.float64)
    intersection = np.maximum(np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2]), 0).prod(1)
    union = np.maximum(box[2:] - box[:2], 0).prod() + np.maximum(others[:, 2:] - others[:, :2], 0).prod(1) - intersection
    return intersection / np.maximum(union, 1e-12)


def _class_score(predictions, rows, class_id, iou_threshold, confidence):
    ordered, support, valid_images, negative_images, negative_images_with_fp = [], 0, 0, 0, 0
    boundary = np.float32(confidence)
    for row in rows:
        if class_id not in row['exhaustive_classes']:
            continue
        valid_images += 1
        truth = [box['bbox_xyxy'] for box in row.get('boxes', []) if box['class_id'] == class_id]
        support += len(truth)
        negative_images += not bool(truth)
        used, image_fp = set(), 0
        for prediction in sorted(predictions[row['id']], key=lambda value: value['score'], reverse=True):
            if prediction['class_id'] != class_id or prediction['score'] <= boundary:
                continue
            overlaps = _iou(prediction['bbox_xyxy'], truth)
            choices = [index for index, value in enumerate(overlaps) if value >= iou_threshold and index not in used]
            if choices:
                used.add(max(choices, key=lambda index: overlaps[index]))
                ordered.append((prediction['score'], 1, 0))
            else:
                image_fp += 1
                ordered.append((prediction['score'], 0, 1))
        negative_images_with_fp += not bool(truth) and image_fp > 0
    ordered.sort(key=lambda value: value[0], reverse=True)
    tp, fp = sum(value[1] for value in ordered), sum(value[2] for value in ordered)
    fn = support - tp
    cumulative = np.cumsum(np.asarray([[value[1], value[2]] for value in ordered], dtype=float).reshape(-1, 2), axis=0)
    if len(cumulative) and support:
        recall = cumulative[:, 0] / support
        precision = cumulative[:, 0] / np.maximum(cumulative.sum(1), 1)
        ap = float(np.mean([precision[recall >= level].max(initial=0) for level in np.linspace(0, 1, 101)]))
    else:
        ap = 0.0 if support else None
    return {'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'precision': tp / max(tp + fp, 1),
            'recall': tp / max(support, 1), 'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'ap101': ap,
            'ground_truth_boxes': support, 'evaluated_images': valid_images,
            'unknown_class_images_excluded': len(rows) - valid_images,
            'verified_negative_images': negative_images, 'verified_negative_images_with_fp': negative_images_with_fp}


def evaluate_predictions(predictions, rows, *, thresholds=.30, iou_threshold=.5):
    """Score frozen predictions on val; excluded unknown classes never add FP."""
    rows = validate_rows(rows)
    if set(predictions) != {row['id'] for row in rows}:
        raise ValueError('Predictions and original validation photographs must match exactly')
    limits = _thresholds(thresholds)
    if not np.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError('Matching IoU threshold must be in (0,1]')
    for row in rows:
        for prediction in predictions[row['id']]:
            category = prediction['class_id']
            if prediction.get('canonical_class_id', remap_model_class(category)) != remap_model_class(category):
                raise ValueError('Detector-to-app class remap mismatch')
            box = np.asarray(prediction['bbox_xyxy'], dtype=float)
            if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box < 0)
                    or box[2] > row['width'] or box[3] > row['height'] or box[2] <= box[0] or box[3] <= box[1]
                    or not np.isfinite(prediction['score']) or not 0 <= prediction['score'] <= 1):
                raise ValueError('Invalid original-coordinate detector prediction')
    classes = {}
    for class_id, name in enumerate(NAMES):
        values = _class_score(predictions, rows, class_id, float(iou_threshold), limits[class_id])
        aps = [_class_score(predictions, rows, class_id, float(level), 0)['ap101'] for level in np.linspace(.5, .95, 10)]
        values['ap50'] = aps[0]
        values['ap50_95'] = float(np.mean(aps)) if aps[0] is not None else None
        classes[name] = values
    complete = all(classes[name]['ground_truth_boxes'] > 0 for name in NAMES)
    signature_rows = [{'id': row['id'], 'sha256': row['sha256'],
                       'source_annotation_sha256': row['source_annotation_sha256'],
                       'width': row['width'], 'height': row['height'],
                       'exhaustive_classes': sorted(row['exhaustive_classes']),
                       'boxes': [{'class_id': box['class_id'], 'bbox_xyxy': [float(value) for value in box['bbox_xyxy']]}
                                 for box in sorted(row.get('boxes', []), key=lambda box: (box['class_id'], *box['bbox_xyxy']))]}
                      for row in sorted(rows, key=lambda value: value['id'])]
    return {
        'images': len(rows), 'split': 'val', 'class_names': list(NAMES), 'output_classes': 4,
        'model_to_canonical22': list(MODEL_TO_CANONICAL), 'classes': classes,
        'thresholds': dict(zip(NAMES, limits.astype(float).tolist())), 'threshold_comparison': 'strictly_greater_than_float32',
        'match_iou': float(iou_threshold), 'all_four_classes_have_ground_truth': complete,
        'map50_over_four_classes': float(np.mean([classes[name]['ap50'] for name in NAMES])) if complete else None,
        'map50_95_over_four_classes': float(np.mean([classes[name]['ap50_95'] for name in NAMES])) if complete else None,
        'photographs_and_annotation_coverage': signature_rows,
        'paired_validation_signature': hashlib.sha256(json.dumps(signature_rows, sort_keys=True).encode()).hexdigest(),
        'metric_scope': 'Custom greedy IoU AP101 on original human box val annotations; not official COCO metrics or semantic pixel IoU',
        'unknown_class_images_are_negatives': False, 'test_used': False, 'android_device_tested': False,
        'automatic_targets_used': 0, 'promoted': False,
    }


def compare_results(source, candidate):
    if source['paired_validation_signature'] != candidate['paired_validation_signature']:
        raise ValueError('Paired detector comparison requires identical photographs, original annotations and class completeness')
    if (source['class_names'] != candidate['class_names'] or source['thresholds'] != candidate['thresholds']
            or source['match_iou'] != candidate['match_iou']):
        raise ValueError('Declare the same four classes and frozen thresholds for a paired raw comparison')
    return {name: {metric: candidate['classes'][name][metric] - source['classes'][name][metric]
                   for metric in ('precision', 'recall', 'f1', 'tp', 'fp', 'fn')} for name in NAMES}


@torch.inference_mode()
def predict_model(network, rows, *, device='cpu', imgsz=640, batch=1, class_space='four_class',
                  confidence_floor=0., max_detections=300):
    """Optional one-to-one forward runner; caller decides when compute is free."""
    rows = validate_rows(rows, verify_image_hashes=True)
    if int(batch) < 1:
        raise ValueError('Batch size must be positive')
    was_training = network.training
    network.eval()
    predictions = {}
    try:
        for offset in range(0, len(rows), int(batch)):
            subset = rows[offset:offset + int(batch)]
            images = []
            for row in subset:
                with Image.open(row['image']) as image:
                    rgb = np.array(image.convert('RGB'))
                if rgb.shape[:2] != (row['height'], row['width']):
                    raise ValueError('Validation photograph dimensions changed')
                images.append(preprocess_rgb(rgb, imgsz))
            output = network(torch.stack(images).to(device))
            output = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(output, torch.Tensor) or tuple(output.shape) != (len(subset), 300, 6):
                raise ValueError('Expected actual four-class one-to-one [B,300,6] output')
            output = output.cpu().numpy()
            for index, row in enumerate(subset):
                predictions[row['id']] = decode_end2end_detections(
                    output[index], (row['height'], row['width']), imgsz, confidence_floor=confidence_floor,
                    max_detections=max_detections, class_space=class_space)
    finally:
        network.train(was_training)
    return predictions

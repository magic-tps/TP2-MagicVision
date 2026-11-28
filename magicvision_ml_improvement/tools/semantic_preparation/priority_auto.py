"""Confidence-calibrated priority proposals in a new dataset, preserving edits.

Calibrate on public dense validation masks. Generated campus masks remain model
proposals, with uncertain pixels explicitly set to 255 and no human approvals.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html import escape
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
sys.path.insert(0, str(ROOT / 'scripts'))
from priority_inference import PriorityPredictor, model_sha
from priority_semantic import verify_dataset
from public_priority_segmentation import NAMES, sha, save_json, relocated

COLORS = np.array([[65, 65, 65], [235, 60, 80], [0, 210, 220], [255, 150, 0], [145, 100, 245]], dtype=np.uint8)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def choose_thresholds(histograms, support, target_precision=.90):
    policy = {}
    for cls, name in enumerate(NAMES):
        total, correct = histograms[cls]
        predicted = np.cumsum(total[::-1])[::-1]
        true = np.cumsum(correct[::-1])[::-1]
        precision = np.divide(true, predicted, out=np.zeros(1000, dtype=float), where=predicted > 0)
        recall = true / max(support[cls], 1)
        eligible = np.flatnonzero((precision >= target_precision) & (predicted >= 1000) & (recall >= .20))
        if eligible.size:
            threshold = int(eligible[0])
            attained = True
        else:
            # Keep the outcome honest if the requested precision is unattainable.
            f05 = np.divide(1.25 * precision * recall, .25 * precision + recall,
                            out=np.zeros_like(precision), where=(.25 * precision + recall) > 0)
            f05[predicted < 1000] = -1
            threshold = int(f05.argmax())
            attained = False
        # Never lower the automatic annotation floor beneath 0.50.
        threshold = max(threshold, 500)
        policy[name] = {'threshold': threshold / 1000, 'precision_on_public_validation': float(precision[threshold]),
                        'recall_on_public_validation': float(recall[threshold]),
                        'annotated_reference_pixels': int(support[cls]), 'accepted_prediction_pixels': int(predicted[threshold]),
                        'target_precision_met': bool(attained and precision[threshold] >= target_precision)}
    return policy


def calibrate(weights, data, output, device=None):
    _, manifest, _ = verify_dataset(data)
    selected = [row for row in manifest if row['split'] == 'val' and not row['partial_supervision']]
    predictor = PriorityPredictor(weights, device=device)
    histogram = np.zeros((len(NAMES), 2, 1000), dtype=np.int64)
    support = np.zeros(len(NAMES), dtype=np.int64)
    for index, row in enumerate(selected):
        with Image.open(row['image']) as image:
            rgb = np.array(image.convert('RGB'))
        prediction, confidence, _ = predictor.predict(rgb)
        with Image.open(row['mask']) as image:
            truth = np.array(image)
        valid = truth != 255
        for cls in range(len(NAMES)):
            support[cls] += int(((truth == cls) & valid).sum())
            region = (prediction == cls) & valid
            bins = np.minimum((confidence[region] * 1000).astype(int), 999)
            correct = truth[region] == cls
            histogram[cls, 0] += np.bincount(bins, minlength=1000)
            histogram[cls, 1] += np.bincount(bins[correct], minlength=1000)
        if index % 100 == 0:
            print(f'Calibrando umbrales de pixeles: {index + 1}/{len(selected)}', flush=True)
    result = {'schema_version': 1, 'taxonomy': 'magicvision-priority4-semantic-v1', 'names': NAMES,
              'checkpoint': str(Path(weights).resolve()), 'checkpoint_sha256': model_sha(weights),
              'split': 'val', 'source': 'ADE20K_dense_public_annotations', 'images': len(selected),
              'target_pixel_precision': .90, 'classes': choose_thresholds(histogram, support),
              'campus_validated': False, 'unknown_id': 255,
              'note': 'Pixel confidence is calibrated on public validation only. Campus proposals are not ground truth.'}
    save_json(output, result)
    np.savez_compressed(Path(output).with_suffix('.histograms.npz'), histograms=histogram, support=support)
    return result


def threshold_mask(prediction, confidence, policy):
    result = np.full(prediction.shape, 255, dtype=np.uint8)
    for cls, name in enumerate(NAMES):
        accepted = (prediction == cls) & (confidence >= policy['classes'][name]['threshold'])
        result[accepted] = cls
    return result


def overlay(rgb, mask):
    color = COLORS[np.minimum(mask, len(NAMES) - 1)]
    blended = (.55 * rgb.astype(float) + .45 * color).astype(np.uint8)
    blended[mask == 255] = rgb[mask == 255]
    return Image.fromarray(blended)


def generate(weights, policy_path, output, source_manifest=None, limit=0, device=None, preview_count=96, batch=4):
    if batch < 1 or batch > 8:
        raise ValueError('Batch must be 1..8')
    policy = json.loads(Path(policy_path).read_text(encoding='utf-8'))
    if policy['checkpoint_sha256'] != model_sha(weights) or policy['names'] != NAMES:
        raise ValueError('Pixel confidence policy does not match the model')
    source_manifest = Path(source_manifest or ROOT / 'datasets/campus22_full_existing_v1/manifest.jsonl')
    sources = rows(source_manifest)
    if limit:
        sources = sources[:limit]
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    signature = {'checkpoint_sha256': model_sha(weights), 'policy_sha256': sha(policy_path),
                 'source_manifest_sha256': sha(source_manifest), 'classes': NAMES,
                 'partial_subset': bool(limit), 'implementation_sha256': sha(__file__),
                 'inference_implementation_sha256': sha(ROOT / 'training/priority_inference.py'), 'batch': batch}
    signature_path = out / 'signature.json'
    if signature_path.exists():
        if json.loads(signature_path.read_text(encoding='utf-8')) != signature:
            raise ValueError('Existing annotation run has other inputs; use a new output directory')
    else:
        save_json(signature_path, signature)
    predictor = PriorityPredictor(weights, device=device)
    (out / 'metadata').mkdir(exist_ok=True)
    (out / 'previews').mkdir(exist_ok=True)
    successful = []
    issues = []
    preview_counts = Counter()
    previews_saved = 0
    batch_cache = {}
    loader = ThreadPoolExecutor(max_workers=4)
    def load_source(source):
        try:
            path = relocated(source['image'])
            if sha(path) != source['sha256']:
                raise ValueError('Source image changed')
            with Image.open(path) as image:
                pixels = np.array(image.convert('RGB'))
            return path, pixels, None
        except Exception as exc:
            return None, None, exc
    manual = ROOT / 'datasets/magicvision_segmentation_full_v1/annotations/reviewed'
    started = time.monotonic()
    for index, source in enumerate(sources):
        digest = source['sha256']
        metadata_path = out / 'metadata' / (digest + '.json')
        raw_path = out / 'masks_raw' / source['split'] / (digest + '.png')
        mask_path = out / 'masks' / source['split'] / (digest + '.png')
        if metadata_path.exists():
            old = json.loads(metadata_path.read_text(encoding='utf-8'))
            if mask_path.exists() and sha(mask_path) == old['mask_sha256'] and raw_path.exists() and sha(raw_path) == old['raw_mask_sha256']:
                successful.append(old)
                continue
        try:
            if index not in batch_cache:
                batch_cache.clear()
                loaded = list(loader.map(load_source, sources[index:index + batch]))
                valid_inputs = [rgb for _, rgb, error in loaded if error is None]
                inferred = iter(predictor.predict_many(valid_inputs))
                for offset, (path, pixels, error) in enumerate(loaded):
                    batch_cache[index + offset] = (path, pixels, None if error else next(inferred), error)
            image_path, rgb, inferred, error = batch_cache.pop(index)
            if error:
                raise error
            prediction, confidence, elapsed = inferred
            mask = threshold_mask(prediction, confidence, policy)
            for path, content in ((raw_path, prediction), (mask_path, mask)):
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(content).save(path)
            count, amounts = np.unique(mask, return_counts=True)
            record = {'id': source['id'], 'image': str(image_path), 'sha256': digest, 'split': source['split'],
                      'source': source['source'], 'mask': str(mask_path), 'mask_sha256': sha(mask_path),
                      'raw_mask': str(raw_path), 'raw_mask_sha256': sha(raw_path),
                      'width': rgb.shape[1], 'height': rgb.shape[0],
                      'taxonomy': 'magicvision-priority4-semantic-v1', 'names': NAMES,
                      'annotation_origin': 'trained_model_proposal', 'human_approved': False,
                      'state': 'automatic_proposal', 'unknown_fraction': float((mask == 255).mean()),
                      'pixels': {('unknown' if c == 255 else NAMES[int(c)]): int(n) for c, n in zip(count, amounts)},
                      'checkpoint_sha256': signature['checkpoint_sha256'], 'policy_sha256': signature['policy_sha256'],
                      'prior_reviewed_mask_metadata': str(manual / (digest + '.json')) if (manual / (digest + '.json')).exists() else None,
                      'prior_manual_files_changed': False, 'inference_ms': elapsed}
            save_json(metadata_path, record)
            successful.append(record)
            present = [name for name in NAMES[1:] if record['pixels'].get(name, 0) > 0]
            needs_preview = index < 16 or any(preview_counts[name] < 20 for name in present)
            if needs_preview and previews_saved < preview_count:
                panels = [Image.fromarray(rgb), overlay(rgb, prediction), overlay(rgb, mask)]
                sheet = Image.new('RGB', (1440, 420), 'white')
                draw = ImageDraw.Draw(sheet)
                for j, (title, panel) in enumerate(zip(['Original', 'Modelo entrenado', 'Automatico: incierto sin pintar'], panels)):
                    panel.thumbnail((472, 370))
                    sheet.paste(panel, (j * 480 + 4, 28))
                    draw.text((j * 480 + 5, 5), title, fill='black')
                draw.text((6, 400), source['id'], fill='black')
                sheet.save(out / 'previews' / (digest + '.jpg'), quality=92)
                previews_saved += 1
                preview_counts.update(present)
        except Exception as exc:
            issues.append({'id': source['id'], 'error': str(exc)})
        if index % 100 == 0 or index == len(sources) - 1:
            save_json(out / 'progress.json', {'processed': index + 1, 'total': len(sources), 'successful': len(successful),
                      'errors': len(issues), 'elapsed_seconds': time.monotonic() - started,
                      'status': 'running', 'training_used_proposals': False})
            print(f'Segmentacion prioritaria: {index + 1}/{len(sources)}, errores={len(issues)}', flush=True)
    loader.shutdown(wait=True)
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in successful), encoding='utf-8')
    save_json(out / 'errors.json', issues)
    result = {'status': 'completed' if not issues else 'completed_with_errors', 'images': len(successful),
              'requested_images': len(sources), 'errors': len(issues), 'classes': NAMES,
              'source_splits_preserved': True, 'prior_manual_files_changed': False, 'human_approvals_created': 0,
              'checkpoint_sha256': signature['checkpoint_sha256'], 'elapsed_seconds': time.monotonic() - started,
              'images_with_class': {name: sum(row['pixels'].get(name, 0) > 0 for row in successful) for name in NAMES[1:]},
              'mean_unknown_fraction': float(np.mean([row['unknown_fraction'] for row in successful])) if successful else None,
              'note': 'Other/background does not mean walkable. These are automatic proposals, not reference masks.'}
    save_json(out / 'progress.json', result)
    cards = []
    for row in successful:
        preview = out / 'previews' / (row['sha256'] + '.jpg')
        if preview.exists():
            cards.append('<article><h2>' + escape(row['id']) + '</h2><img loading="lazy" src="previews/' + row['sha256'] + '.jpg"><p>Pixeles inciertos: ' + f'{100 * row["unknown_fraction"]:.1f} %' + '</p></article>')
    (out / 'index.html').write_text('<!doctype html><html lang="es"><meta charset="utf-8"><title>Segmentacion prioritaria</title><style>body{font:16px system-ui;margin:24px;background:#131923;color:#eef2f8}article{margin:24px 0}img{max-width:100%}h2{font-size:15px}</style><h1>Personas, tachos, escaleras y puertas</h1><p>Rojo: personas. Turquesa: tachos. Naranja: escaleras. Violeta: puertas. Sin pintar: incertidumbre. Fondo no significa camino libre.</p><p>Propuestas del modelo entrenado; las correcciones anteriores permanecen intactas.</p>' + ''.join(cards) + '</html>', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['calibrate', 'generate'])
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/priority4_public_v2/dataset.yaml')
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    if args.command == 'calibrate':
        result = calibrate(args.weights, args.data, args.output, args.device)
    else:
        if not args.policy:
            parser.error('--policy required')
        result = generate(args.weights, args.policy, args.output, args.source_manifest, args.limit, args.device, batch=args.batch)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

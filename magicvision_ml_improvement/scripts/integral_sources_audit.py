"""Fetch small original-source metadata and an evaluation-only MOT sequence.

Does not change training policy, import machine proposals, or train any model.
"""
from __future__ import annotations
import ast
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import ssl
import urllib.request
import zipfile

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/public_segmented_sources/integral_metadata'
TEMPORAL = ROOT / 'datasets/public_segmented_sources/mot17_temporal'


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def fetch(url, path, max_bytes=50_000_000):
    path = Path(path)
    receipt_path = path.with_name(path.name + '.acquisition.json')
    if path.exists():
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        if receipt['url'] != url or sha(path.read_bytes()) != receipt['sha256']:
            raise ValueError('Cached source identity changed: ' + str(path))
        return path.read_bytes(), receipt
    request = urllib.request.Request(url, headers={'User-Agent': 'MagicVision-research-source-audit/1.0'})
    with urllib.request.urlopen(request, timeout=45, context=ssl.create_default_context()) as response:
        length = response.headers.get('Content-Length')
        if length and int(length) > max_bytes:
            raise ValueError('Download exceeds bounded metadata/video limit')
        payload = response.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise ValueError('Download exceeds bounded metadata/video limit')
        receipt = {'url': url, 'final_url': response.url, 'status': response.status,
                   'bytes': len(payload), 'sha256': sha(payload),
                   'content_type': response.headers.get('Content-Type'),
                   'acquired_at': datetime.now(timezone.utc).isoformat()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    write(receipt_path, receipt)
    return payload, receipt


def main():
    receipts = {}
    def get(name, url):
        payload, receipt = fetch(url, OUT / name)
        receipts[name] = receipt
        return payload
    segments = get('oidv7-classes-segmentation.txt', 'https://storage.googleapis.com/openimages/v7/oidv7-classes-segmentation.txt').decode().splitlines()
    descriptions = dict(csv.reader(io.StringIO(get('oid-class-descriptions-boxable.csv', 'https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv').decode())))
    target_words = ('waste', 'trash', 'stair', 'door', 'person', 'plant', 'pot', 'box', 'bench', 'pole', 'chair', 'table')
    oid = [{'mid': mid, 'name': name, 'has_segmentation': mid in segments}
           for mid, name in descriptions.items() if any(w in name.lower() for w in target_words)]
    taco = json.loads(get('TACO_annotations.json', 'https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json'))
    get('TACO_LICENSE.txt', 'https://raw.githubusercontent.com/pedropro/TACO/master/LICENSE')
    mapillary = get('Mask2Former_register_mapillary_vistas.py', 'https://raw.githubusercontent.com/facebookresearch/Mask2Former/main/mask2former/data/datasets/register_mapillary_vistas.py').decode()
    tree = ast.parse(mapillary)
    categories = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'MAPILLARY_VISTAS_SEM_SEG_CATEGORIES' for t in node.targets):
            categories = ast.literal_eval(node.value)
    mapillary_targets = [{'config_index': i, **c} for i, c in enumerate(categories or [])
                         if c['readable'] in ['Trash Can', 'Person', 'Sidewalk', 'Road', 'Wall', 'Bench', 'Pole']]
    mapillary_access = get('Mapillary_download_access.html', 'https://www.mapillary.com/dataset/vistas').decode()
    bundle_url = 'https://www.mapillary.com/dataset/main.5ecfe71f88656797.js'
    bundle = get('Mapillary_dataset_bundle.js', bundle_url).decode()
    source_result = {'audited_at': datetime.now(timezone.utc).isoformat(), 'receipts': receipts,
        'open_images': {'v7_segmentation_class_count': len(segments), 'target_classes': oid,
            'annotation_method': 'Human-guided interactive segmentation with model-generated masks; PredictedIoU is model-estimated quality, not human verification of every pixel.',
            'license_annotations': 'CC BY 4.0', 'license_photographs': 'Listed CC BY 2.0; original source requires checking each image license.',
            'eligible_under_current_policy': False, 'imported_training_masks': 0},
        'taco': {'original_annotations_images': len(taco['images']), 'original_annotations_instances': len(taco['annotations']),
            'category_names': [c['name'] for c in taco['categories']],
            'trash_can_category_present': any(c['name'].lower() in {'trash can', 'waste container', 'trash bin', 'garbage bin'} for c in taco['categories']),
            'code_license': 'MIT', 'photograph_licenses_in_source': taco.get('licenses'),
            'annotation_method': 'Human polygon segmentation of litter; official annotations only, not annotations_unofficial.json.',
            'eligible_as_trash_can_positive': False, 'eligible_as_verified_trash_can_negative': False,
            'reason': 'Litter presence does not prove absence of a container elsewhere in the image.', 'imported_training_masks': 0},
        'mapillary': {'access_requires_login': 'Login to download dataset' in bundle,
            'download_access_receipt': receipts['Mapillary_download_access.html'],
            'class_registration_primary_research_code': mapillary_targets,
            'class_registration_scope': 'Mask2Former MVD65 registration, not authoritative Vistas v2.0 archive config. Match each archive config before conversion.',
            'dataset_license': 'CC BY-NC-SA 4.0, verified from the original Mapillary dataset-page application bundle Vistas section.',
            'dataset_license_source': bundle_url,
            'public_sample_query_attempt': 'Unauthenticated official request_sample_dataset GraphQL query returned HTTP500; no sample archive obtained.',
            'eligible_under_current_policy': False, 'downloaded_dataset_photographs': 0}}
    write(ROOT / 'reports/integral_optimization_20261118/verified_sources_metadata.json', source_result)
    labels, labels_receipt = fetch('https://motchallenge.net/data/MOT17Labels.zip', TEMPORAL / 'MOT17Labels.zip')
    video, video_receipt = fetch('https://motchallenge.net/sequenceVideos/MOT17-05-DPM-raw.mp4', TEMPORAL / 'MOT17-05-DPM-raw.mp4')
    extracted = []
    with zipfile.ZipFile(io.BytesIO(labels)) as archive:
        for name in archive.namelist():
            if 'MOT17-05-DPM/' in name and (name.endswith('/gt/gt.txt') or name.endswith('/seqinfo.ini') or name.endswith('/det/det.txt')):
                # Extract only known basenames into a fixed path, never trust an archive path.
                kind = 'gt.txt' if name.endswith('/gt/gt.txt') else 'det.txt' if name.endswith('/det/det.txt') else 'seqinfo.ini'
                target = TEMPORAL / 'MOT17-05-DPM' / kind
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = archive.read(name)
                target.write_bytes(payload)
                extracted.append({'archive_member': name, 'path': str(target), 'sha256': sha(payload)})
    capture = cv2.VideoCapture(str(TEMPORAL / 'MOT17-05-DPM-raw.mp4'))
    decoded = 0
    while True:
        success, frame = capture.read()
        if not success:
            break
        decoded += 1
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    capture.release()
    assert decoded == 837 and (int(width), int(height)) == (640, 480)
    temporal = {'purpose': 'Public human-box temporal evaluation only; not segmentation training or campus evaluation.',
        'official_benchmark_url': 'https://motchallenge.net/data/MOT17/',
        'sequence': 'MOT17-05-DPM', 'moving_camera': True, 'decoded_frames': decoded,
        'fps': fps, 'width': int(width), 'height': int(height),
        'labels_receipt': labels_receipt, 'raw_video_receipt': video_receipt, 'extracted': extracted,
        'det_file_is_model_output_not_ground_truth': True,
        'raw_video_has_no_gt_overlays': True,
        'limitation': 'Official raw MP4 is a presentation encoding. Check frame alignment against source GT; do not assume independent mask or trash-can labels.'}
    write(TEMPORAL / 'preparation.json', temporal)
    print(json.dumps({'open_images_targets': oid, 'taco_images': len(taco['images']),
        'taco_bin_category': source_result['taco']['trash_can_category_present'],
        'mapillary_login': source_result['mapillary']['access_requires_login'],
        'mot_frames': decoded, 'mot_extracted': extracted}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

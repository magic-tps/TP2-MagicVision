"""Acquire a second official temporal sequence, reserved before evaluation."""
import io
import json
from pathlib import Path
import zipfile
import cv2
from integral_sources_audit import fetch, sha, write, TEMPORAL


def main():
    sequence = 'MOT17-09-DPM'
    labels, receipt = fetch('https://motchallenge.net/data/MOT17Labels.zip', TEMPORAL / 'MOT17Labels.zip')
    video_path = TEMPORAL / (sequence + '-raw.mp4')
    video, video_receipt = fetch('https://motchallenge.net/sequenceVideos/' + sequence + '-raw.mp4', video_path, max_bytes=250_000_000)
    extracted = []
    with zipfile.ZipFile(io.BytesIO(labels)) as archive:
        for name in archive.namelist():
            if sequence + '/' in name and (name.endswith('/gt/gt.txt') or name.endswith('/seqinfo.ini') or name.endswith('/det/det.txt')):
                kind = 'gt.txt' if name.endswith('/gt/gt.txt') else 'det.txt' if name.endswith('/det/det.txt') else 'seqinfo.ini'
                target = TEMPORAL / sequence / kind
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = archive.read(name)
                target.write_bytes(payload)
                extracted.append({'archive_member': name, 'path': str(target), 'sha256': sha(payload)})
    cap = cv2.VideoCapture(str(video_path))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    fps, width, height = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    assert decoded == 525 and fps == 30
    result = {'sequence': sequence, 'purpose': 'Second temporal audit after selection on MOT17-05; no retuning on this sequence.',
        'official_benchmark_url': 'https://motchallenge.net/data/MOT17/', 'decoded_frames': decoded,
        'fps': fps, 'width': width, 'height': height, 'labels_receipt': receipt,
        'ground_truth_coordinate_size': [1920, 1080],
        'raw_video_coordinate_scale_from_ground_truth': [width / 1920, height / 1080],
        'raw_video_is_downscaled_official_presentation': True,
        'video_receipt': video_receipt, 'extracted': extracted,
        'ground_truth': 'Original human bounding boxes and identities; DPM detections are model predictions, not GT.',
        'segmentation_training_eligible': False, 'campus_validation': False}
    write(TEMPORAL / sequence / 'preparation.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

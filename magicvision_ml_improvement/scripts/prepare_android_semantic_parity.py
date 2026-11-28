"""Create a reproducible Android decoder fixture from the verified semantic ONNX.

This checks transport/decoding parity on an original ADE validation photograph;
it is not an independent quality evaluation or a phone speed benchmark.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'staging/android_detector4_candidate/app_flutter_magicvision'
OUT = APP / 'test/fixtures/semantic_reference'


def main(image_id='ADE_val_00000009', output=OUT):
    rows = [json.loads(line) for line in
            (ROOT / 'datasets/verified_ade150_v1/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    row = next(r for r in rows if r['id'] == image_id and r['split'] == 'val')
    assert row['annotation_origin'] == 'public_original_human_mask'
    photo = Path(row['image'])
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == row['sha256']
    config = json.loads((APP / 'assets/models/priority4_segmentation/model_config.json').read_text(encoding='utf-8'))
    model = APP / config['model_asset']
    assert hashlib.sha256(model.read_bytes()).hexdigest() == config['onnx_sha256']
    rgb = np.asarray(Image.open(photo).convert('RGB'))
    gain = min(640 / rgb.shape[1], 640 / rgb.shape[0], 1)
    width, height = round(rgb.shape[1] * gain), round(rgb.shape[0] * gain)
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    # PreparedInferenceImage's longest side is 640, so the second letterbox has gain 1.
    left, top = round((640 - width) / 2 - .1), round((640 - height) / 2 - .1)
    boxed = np.full((640, 640, 3), 114, dtype=np.uint8)
    boxed[top:top + height, left:left + width] = rgb
    tensor = np.ascontiguousarray(boxed.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
    started = time.perf_counter()
    logits = session.run(['four_class_logits'], {'rgb_nchw_0_1': tensor})[0]
    network_ms = (time.perf_counter() - started) * 1000
    assert logits.shape == (1, 4, 80, 80) and np.isfinite(logits).all()
    full = F.interpolate(torch.from_numpy(logits), size=(640, 640), mode='bilinear', align_corners=False)
    cropped = full[:, :, top:top + height, left:left + width]
    probabilities = cropped.sigmoid()
    thresholds = torch.tensor(config['thresholds'], dtype=torch.float32).reshape(1, 4, 1, 1)
    scores = probabilities.masked_fill(probabilities < thresholds, -1)
    confidence, channels = scores.max(dim=1)
    mask = torch.where(confidence >= 0, channels + 1, 0)[0].to(torch.uint8).numpy()
    detector_config = json.loads((APP / 'assets/models/priority4/model_config.json').read_text(encoding='utf-8'))
    detector_file = APP / 'assets/models/priority4/best.onnx'
    assert hashlib.sha256(detector_file.read_bytes()).hexdigest() == detector_config['onnx_sha256']
    detector = ort.InferenceSession(str(detector_file), sess_options=options, providers=['CPUExecutionProvider'])
    boxes = detector.run(['output0'], {'images': tensor})[0]
    accepted = []
    policy = json.loads((APP / 'assets/models/priority4/confidence_policy.json').read_text(encoding='utf-8'))
    # The UI fixture keeps network detections as diagnostics; app policy is applied by Dart.
    for x1, y1, x2, y2, score, class_id in boxes[0]:
        if score <= detector_config['confidence_threshold'] or int(class_id) not in range(4):
            continue
        rect = [(float(x1)-left)/width, (float(y1)-top)/height,
                (float(x2)-left)/width, (float(y2)-top)/height]
        rect = [max(0., min(1., x)) for x in rect]
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue
        accepted.append({'class_id': detector_config['model_to_canonical_class_ids'][int(class_id)],
                         'label': detector_config['labels'][int(class_id)],
                         'confidence': float(score),
                         'bbox': dict(zip(['left','top','right','bottom'], rect))})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logits.f32le').write_bytes(logits.astype('<f4').tobytes())
    (output / 'expected.u8').write_bytes(mask.tobytes())
    Image.fromarray(rgb).save(output / 'photo.png')
    meta = {'id': row['id'], 'source_sha256': row['sha256'], 'model_sha256': config['onnx_sha256'],
            'width': width, 'height': height, 'image_width': width, 'image_height': height,
            'gain': 1., 'pad_left': left, 'pad_top': top, 'thresholds': config['thresholds'],
            'class_pixel_counts': np.bincount(mask.ravel(), minlength=5).tolist(),
            'raw_detector_detections': accepted, 'detector_policy': policy,
            'network_ms': network_ms, 'scope': 'Desktop ONNX logits and PyTorch decoder parity, no accuracy or phone FPS claim'}
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: meta[k] for k in ['id','width','height','class_pixel_counts','network_ms']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-id', default='ADE_val_00000009')
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    main(args.image_id, args.output)

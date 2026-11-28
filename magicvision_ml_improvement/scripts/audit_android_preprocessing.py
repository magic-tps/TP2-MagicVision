"""Create fixed OpenCV RGB letterbox fixtures; never creates training labels."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT.parent / '01_app_magicvision_final/app_flutter_magicvision'
OUT = APP / 'test/fixtures/opencv_preprocessing'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[:853, :1280]
    gradient = np.stack(((x * 7 + y * 3) % 256,
                         (x * 11 + y * 13) % 256,
                         ((x // 3 + y // 3) % 2) * 255), axis=2).astype(np.uint8)
    small = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                      [[10, 50, 90], [200, 140, 80], [255, 255, 255]]], dtype=np.uint8)
    candidates = [json.loads(line) for line in (ROOT / 'datasets/verified_ade150_v1/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    source = next(row for row in candidates if row['split'] == 'val' and max(row['width'], row['height']) > 640)
    real = np.array(Image.open(source['image']).convert('RGB'))
    fixtures = []
    for name, rgb, origin in [('odd_1280x853', gradient, {'source': 'synthetic geometry/RGB fixture'}),
                              ('upscale_rgb', small, {'source': 'synthetic geometry/RGB fixture'}),
                              ('ade_validation_photo', real, {'source': 'ADE20K_original', 'id': source['id'], 'source_jpeg_sha256': source['sha256'], 'source_archive_sha256': source['source_archive_sha256']})]:
        height, width = rgb.shape[:2]
        gain = min(640 / height, 640 / width)
        nw, nh = round(width * gain), round(height * gain)
        left, top = round((640 - nw) / 2 - .1), round((640 - nh) / 2 - .1)
        expected = np.full((640, 640, 3), 114, dtype=np.uint8)
        expected[top:top+nh, left:left+nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        input_path, output_path = OUT / (name + '_input.png'), OUT / (name + '_opencv.png')
        Image.fromarray(rgb).save(input_path)
        Image.fromarray(expected).save(output_path)
        fixtures.append({'name': name, 'input': input_path.name, 'expected': output_path.name,
                         'input_sha256': sha(input_path), 'expected_sha256': sha(output_path),
                         'source_width': width, 'source_height': height, 'opencv_resized_width': nw,
                         'opencv_resized_height': nh, 'pad_left': left, 'pad_top': top, 'origin': origin})
    result = {'opencv_version': cv2.__version__, 'reference': 'cv2.resize INTER_LINEAR; Python round; RGB uint8; letterbox640 padding114',
              'scope': 'Preprocessing parity only, never segmentation annotations or model accuracy.', 'fixtures': fixtures}
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

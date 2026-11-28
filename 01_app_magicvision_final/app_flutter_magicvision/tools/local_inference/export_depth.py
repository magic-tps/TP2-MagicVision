"""Export the existing YOLO26m Depth checkpoint for Android, and check FP32 parity."""
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import onnxruntime as ort
import torch
import ultralytics
from ultralytics import YOLO

APP = Path(__file__).resolve().parents[2]
ROOT = APP.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(4)
    source = ROOT / 'magicvision_ml_improvement/models/yolo26m-depth.pt'
    source_hash = digest(source)
    model = YOLO(str(source), task='depth')
    head = model.model.model[-1]
    pretrained_calibration = {'cal_a': float(head.cal_a.float().item()),
                              'cal_b': float(head.cal_b.float().item())}
    # These buffers were inspected in the exact released checkpoint. Keep a
    # changed/custom checkpoint unverified until its absolute scale is checked.
    metric_scale_verified = (
        source_hash == 'c0ff310571f0f159436e95a2a4fa3f8c40e1fbf36fac66a211347bd189990165'
        and pretrained_calibration['cal_a'] == 1.0
        and pretrained_calibration['cal_b'] == 1.630859375
        and all(math.isfinite(v) for v in pretrained_calibration.values()))
    exported = Path(model.export(format='onnx', imgsz=640, batch=1,
                                 dynamic=False, simplify=False, opset=17,
                                 half=False, device='cpu'))
    destination = APP / 'assets/models/yolo26m-depth.onnx'
    shutil.copy2(exported, destination)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(destination), options,
                                   providers=['CPUExecutionProvider'])
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    assert inp.shape == [1, 3, 640, 640], inp.shape
    assert out.shape in ([1, 640, 640], [1, 1, 640, 640]), out.shape
    model.model.eval()
    rng = np.random.default_rng(42)
    checks = []
    import cv2
    frame = cv2.imread(str(APP / 'tools/local_inference/artifacts/validation_image.jpg'))
    gain = min(640 / frame.shape[1], 640 / frame.shape[0])
    resized = cv2.resize(frame, (round(frame.shape[1]*gain), round(frame.shape[0]*gain)))
    top = round((640-resized.shape[0])/2-.1)
    left = round((640-resized.shape[1])/2-.1)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top+resized.shape[0], left:left+resized.shape[1]] = resized
    real_tensor = np.ascontiguousarray(canvas[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)/255
    for name, tensor in [('zeros', np.zeros(inp.shape, dtype=np.float32)),
                         ('random', rng.random(inp.shape, dtype=np.float32)),
                         ('real_frame', real_tensor)]:
        with torch.inference_mode():
            expected = model.model(torch.from_numpy(tensor))
        if isinstance(expected, (tuple, list)):
            expected = expected[0]
        expected = torch.nn.functional.interpolate(expected, size=(640, 640),
                                                    mode='bilinear', align_corners=False)
        expected = expected.cpu().numpy().reshape(out.shape)
        actual = session.run([out.name], {inp.name: tensor})[0]
        assert np.isfinite(actual).all() and (actual > 0).all()
        np.testing.assert_allclose(actual, expected, rtol=0.002, atol=0.002)
        checks.append({'input': name, 'max_absolute_error': float(np.max(np.abs(actual-expected))),
                       'mean_absolute_error': float(np.mean(np.abs(actual-expected)))})
        if name == 'real_frame':
            actual.astype('<f4').tofile(APP / 'tools/local_inference/artifacts/depth_validation_output.bin')
    assert digest(source) == source_hash, 'Original checkpoint changed'
    config = {'schema_version': 1, 'model_name': 'YOLO26m Depth',
              'source_sha256': source_hash, 'onnx_sha256': digest(destination),
              'onnx_size_bytes': destination.stat().st_size,
              'runtime_version': '1.23.2', 'precision': 'FP32',
              'input': {'name': inp.name, 'shape': inp.shape},
              'output': {'name': out.name, 'shape': out.shape},
              'distance_units': 'uncalibrated', 'camera_calibration': None,
              'pretrained_metric_scale': metric_scale_verified,
              'distance_estimation': 'model_estimate' if metric_scale_verified else None,
              'pretrained_calibration': pretrained_calibration}
    (destination.parent / 'depth_config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    report = {'ultralytics': ultralytics.__version__, 'torch': torch.__version__,
              'onnxruntime': ort.__version__, 'config': config, 'checks': checks,
              'scope': 'Tensor export parity only; camera metric accuracy remains unvalidated.'}
    (APP / 'tools/local_inference/artifacts/depth_validation.json').write_text(
        json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

"""Optional same-image metric depth for the existing detector (any label set).

Ultralytics >=8.4.104 has DepthMap.data; the Depth image pins 8.4.159.
Distances are monocular estimates, not camera-calibrated measurements.
"""
import hashlib
import logging
import math
import os
from pathlib import Path
import time

import numpy as np


def estimate_object_distance(depth_map, bbox, max_distance_m=150.0):
    """Median of lower-central ROI; bbox is pixel xyxy on an aligned HxW map.

    Compute the ROI before clipping so a partly invisible box keeps its geometry.
    Empty, degenerate, off-image or invalid regions return None. The 150 m cap is
    an explicit plausibility filter, not an accuracy claim for this application.
    """
    values = np.asarray(depth_map)
    if values.ndim != 2:
        raise ValueError('Expected an aligned HxW depth map')
    coords = np.asarray(bbox, dtype=float)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        return None
    left, top, right, bottom = coords
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return None
    h, w = values.shape
    x1 = max(0, min(w, math.floor(left + .35 * width)))
    x2 = max(0, min(w, math.ceil(left + .65 * width)))
    y1 = max(0, min(h, math.floor(top + .60 * height)))
    y2 = max(0, min(h, math.ceil(top + .90 * height)))
    region = values[y1:y2, x1:x2]
    valid = region[np.isfinite(region) & (region > 0) & (region <= max_distance_m)]
    return float(np.median(valid)) if valid.size else None


def estimate_distance_for_class(class_name, depth_map, bbox):
    """Extension point for future validated stairs/door rules; same ROI today."""
    return estimate_object_distance(depth_map, bbox)


def depth_enabled():
    value = os.getenv('ENABLE_DEPTH', 'false').lower()
    if value not in {'true', 'false'}:
        raise ValueError('ENABLE_DEPTH must be true or false')
    return value == 'true'


def synchronize(device):
    if device == 'cuda':
        import torch
        torch.cuda.synchronize()


def gpu_memory(device):
    if device != 'cuda':
        return None
    import torch
    return {'allocated_mib': torch.cuda.memory_allocated() / 2**20,
            'reserved_mib': torch.cuda.memory_reserved() / 2**20}


class ObjectDepthEstimator:
    def __init__(self, weights, device, imgsz=768):
        # Validate before YOLO: missing paths must never trigger auto-downloads.
        path = Path(weights).resolve()
        if not path.is_file() or path.suffix.lower() != '.pt':
            raise FileNotFoundError(f'Depth checkpoint missing: {path}. Package it locally before startup.')
        import ultralytics
        from ultralytics import YOLO
        from packaging.version import Version
        if Version(ultralytics.__version__) < Version('8.4.104'):
            raise RuntimeError('YOLO26 Depth requires Ultralytics >=8.4.104; use requirements-depth.txt (8.4.159)')
        started = time.perf_counter()
        self.device, self.imgsz = device, imgsz
        # 8.4.159 renamed precision selection; avoid a warning on every request.
        self.precision = ({'quantize': None} if Version(ultralytics.__version__) >= Version('8.4.159')
                          else {'half': False})
        self.path = path
        with path.open('rb') as stream:
            self.model_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        self.model = YOLO(str(path), task='depth')
        if self.model.task != 'depth':
            raise ValueError('DEPTH_MODEL must contain a depth checkpoint')
        self.model.to(device)
        # Warm up before /ping is available; exercise the exact Results API.
        from PIL import Image
        self.estimate(Image.new('RGB', (640, 480)))
        synchronize(device)
        logging.getLogger('magicvision.serving').info(
            'depth_loaded model=%s sha256=%s device=%s load_and_warmup_ms=%.2f gpu_memory=%s',
            path, self.model_sha256, device, (time.perf_counter() - started) * 1000, gpu_memory(device))

    def estimate(self, image):
        import torch
        with torch.inference_mode():
            result = self.model.predict(image, imgsz=self.imgsz, device=self.device,
                                        **self.precision, verbose=False, save=False)[0]
            if result.depth is None:
                raise ValueError('Depth predictor returned no DepthMap')
            # Verified in ultralytics/engine/results.py and models/yolo/depth/predict.py.
            values = result.depth.data.detach().float().cpu().numpy()
        if values.shape != (image.height, image.width):
            raise ValueError('Depth map is not aligned with the decoded image')
        return values


def load_optional_depth(device, model_dir):
    if not depth_enabled():
        return None
    path = Path(os.getenv('DEPTH_MODEL', 'yolo26s-depth.pt'))
    if not path.is_absolute():
        path = Path(model_dir) / path
    return ObjectDepthEstimator(path, device)

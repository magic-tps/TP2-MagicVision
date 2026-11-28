"""Native ADE150 inference with class-preserving spatial reconstruction.

The historical priority predictor remains unchanged for reproducibility.  This
decoder interpolates each native channel before argmax and only then maps the
native winning label to a priority.  Channel chunks bound reconstruction memory.
It never treats an automatically predicted label as a training annotation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F


PRIORITY_LUT = np.zeros(150, dtype=np.uint8)
for _native, _priority in {12: 1, 138: 2, 53: 3, 59: 3, 14: 4, 58: 4}.items():
    PRIORITY_LUT[_native] = _priority


@dataclass(frozen=True)
class NativePrediction:
    native: np.ndarray
    priority: np.ndarray
    confidence: np.ndarray | None
    timing_ms: dict[str, float]


def letterbox_geometry(image_shape, input_shape):
    """Return content H,W and top,left padding, matching Ultralytics LetterBox."""
    h, w = (int(x) for x in image_shape)
    ih, iw = (int(x) for x in input_shape)
    if min(h, w, ih, iw) < 1:
        raise ValueError('Image and input dimensions must be positive')
    gain = min(ih / h, iw / w)
    nh, nw = round(h * gain), round(w * gain)
    top, left = round((ih - nh) / 2 - .1), round((iw - nw) / 2 - .1)
    if min(nh, nw) < 1:
        raise ValueError('Aspect ratio collapses a letterboxed dimension')
    return nh, nw, top, left


def reconstruct_logits(logits, image_shape, input_shape):
    """Restore a channel tensor to original coordinates; class-independent."""
    h, w = (int(x) for x in image_shape)
    nh, nw, top, left = letterbox_geometry(image_shape, input_shape)
    logits = F.interpolate(logits.float(), size=tuple(input_shape), mode='bilinear', align_corners=False)
    logits = logits[:, :, top:top + nh, left:left + nw]
    return F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)


@torch.inference_mode()
def decode_native_logits(logits, image_shape, input_shape, chunk_size=16, with_confidence=False):
    """Return native IDs, mapped priority IDs, and optional native softmax score.

    `logits` must contain uncollapsed [1,150,H',W'] floating logits. Confidence
    is the probability of the native winning class over all 150 classes. It is
    deliberately not interchangeable with the historical five-group score.
    Chunking keeps only `chunk_size` reconstructed channels plus scalar maps.
    """
    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 150:
        raise ValueError('Expected native [1,150,H,W] logits')
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    if not logits.is_floating_point():
        raise ValueError('Logits must be floating point, not baked label IDs')
    h, w = (int(x) for x in image_shape)
    best = torch.full((1, h, w), -torch.inf, dtype=torch.float32, device=logits.device)
    labels = torch.zeros((1, h, w), dtype=torch.int64, device=logits.device)
    denominator = None
    for start in range(0, 150, chunk_size):
        restored = reconstruct_logits(logits[:, start:start + chunk_size], image_shape, input_shape)
        values, local_labels = restored.max(1)
        # Strict > preserves argmax's first-index rule across chunk boundaries.
        better = values > best
        labels = torch.where(better, local_labels + start, labels)
        best = torch.maximum(best, values)
        if with_confidence:
            partial = torch.logsumexp(restored, dim=1)
            denominator = partial if denominator is None else torch.logaddexp(denominator, partial)
    native = labels[0].cpu().numpy().astype(np.uint8)
    confidence = (best - denominator).exp()[0].cpu().numpy() if with_confidence else None
    return native, PRIORITY_LUT[native], confidence


class NativeSemanticPredictor:
    """PyTorch ADE150 predictor using RGB /255 and scale-up square letterbox."""
    def __init__(self, weights, imgsz=640, device=None, chunk_size=16, mixed_precision=False):
        from ultralytics import YOLO
        if int(imgsz) < 32 or int(imgsz) % 32:
            raise ValueError('imgsz must be a positive multiple of 32')
        if int(chunk_size) < 1:
            raise ValueError('chunk_size must be positive')
        self.imgsz = int(imgsz)
        self.chunk_size = int(chunk_size)
        self.device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.mixed_precision = bool(mixed_precision and self.device.type == 'cuda')
        source = YOLO(str(Path(weights)), task='semantic')
        self.names = list(source.names.values())
        if (len(self.names) != 150 or self.names[12] != 'person'
                or self.names[14] != 'door' or self.names[138] != 'ashcan'):
            raise ValueError('This predictor requires the original ADE150 class contract')
        self.network = source.model.to(self.device).float().eval()
        torch.set_num_threads(4 if self.device.type == 'cuda' else 2)

    def _synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, rgb, with_confidence=False):
        from ultralytics.data.augment import LetterBox
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('Expected an HWC uint8 RGB photograph')
        self._synchronize()
        started = time.perf_counter()
        image = LetterBox((self.imgsz, self.imgsz), auto=False, scaleup=True)(image=rgb)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)[None])).to(self.device).float() / 255
        self._synchronize()
        preprocessed = time.perf_counter()
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.mixed_precision):
            logits = self.network(tensor)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        self._synchronize()
        inferred = time.perf_counter()
        native, priority, confidence = decode_native_logits(logits, rgb.shape[:2],
            (self.imgsz, self.imgsz), self.chunk_size, with_confidence)
        self._synchronize()
        finished = time.perf_counter()
        return NativePrediction(native, priority, confidence, {
            'preprocess': (preprocessed - started) * 1000,
            'network': (inferred - preprocessed) * 1000,
            'postprocess': (finished - inferred) * 1000,
            'total': (finished - started) * 1000})

    def predict_many(self, images, with_confidence=False):
        # Native-resolution reconstruction is intentionally source-photo bounded.
        return [self.predict(rgb, with_confidence) for rgb in images]

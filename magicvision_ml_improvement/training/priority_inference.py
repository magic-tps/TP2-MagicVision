"""Shared preprocessing for priority-mask evaluation and automatic annotation."""
from pathlib import Path
import hashlib
import json
from contextlib import nullcontext
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from public_priority_segmentation import NAMES, ADE_IDS

HIERARCHICAL_NAMES = ['background', 'person', 'trash_can', 'stair_steps', 'stairway', 'door']


def model_sha(path):
    """Fingerprint the exact local checkpoint, including transformer preprocessing."""
    path = Path(path)
    if path.suffix.lower() == '.json':
        config = json.loads(path.read_text(encoding='utf-8'))
        if config.get('kind') != 'priority_consensus':
            raise ValueError('Unknown inference configuration')
        digest = hashlib.sha256(path.read_bytes())
        for role in ('primary', 'secondary'):
            digest.update(model_sha(config[role]['path']).encode())
        return digest.hexdigest()
    if path.is_file():
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    digest = hashlib.sha256()
    for name in ('config.json', 'preprocessor_config.json', 'pytorch_model.bin'):
        with (path / name).open('rb') as stream:
            digest.update(name.encode())
            digest.update(hashlib.file_digest(stream, 'sha256').digest())
    return digest.hexdigest()


class PriorityPredictor:
    def __init__(self, weights, device=None, imgsz=640, mixed_precision=False):
        import torch
        from ultralytics import YOLO
        self.torch = torch
        self.imgsz = imgsz
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.mixed_precision = bool(mixed_precision and self.device.startswith('cuda'))
        self.ensemble = Path(weights).suffix.lower() == '.json'
        if self.ensemble:
            config = json.loads(Path(weights).read_text(encoding='utf-8'))
            if config.get('kind') != 'priority_consensus':
                raise ValueError('Unknown inference configuration')
            self.names = NAMES
            for role in ('primary', 'secondary'):
                if model_sha(config[role]['path']) != config[role]['sha256']:
                    raise ValueError('Consensus source checkpoint changed: ' + role)
                setattr(self, role, PriorityPredictor(config[role]['path'], self.device, imgsz, mixed_precision))
            return
        self.transformer = Path(weights).is_dir()
        if self.transformer:
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            preprocessing = json.loads((Path(weights) / 'preprocessor_config.json').read_text())
            options = {k: v for k, v in preprocessing.items() if k in (
                'do_normalize', 'do_resize', 'image_mean', 'image_std', 'resample', 'size')}
            options['do_reduce_labels'] = preprocessing.get('do_reduce_labels', preprocessing.get('reduce_labels', True))
            self.processor = SegformerImageProcessor(**options)
            self.network = SegformerForSemanticSegmentation.from_pretrained(
                str(weights), local_files_only=True, use_safetensors=False).to(self.device).float().eval()
            self.names = [self.network.config.id2label[i] for i in range(self.network.config.num_labels)]
        else:
            model = YOLO(str(weights), task='semantic')
            self.names = list(model.names.values())
            self.network = model.model.to(self.device).float().eval()
        if self.names == NAMES:
            self.lut = np.arange(len(NAMES), dtype=np.uint8)
        elif self.names == HIERARCHICAL_NAMES:
            self.lut = np.array([0, 1, 2, 3, 3, 4], dtype=np.uint8)
        elif len(self.names) == 150:
            self.lut = np.zeros(150, dtype=np.uint8)
            for original, target in ADE_IDS.items():
                self.lut[original - 1] = target
        elif len(self.names) == 19 and 'sidewalk' in self.names:
            self.lut = np.zeros(19, dtype=np.uint8)
            for name in ('person', 'rider'):
                if name in self.names:
                    self.lut[self.names.index(name)] = 1
        else:
            raise ValueError('Unknown native semantic class contract')
        self.is_priority = self.names == NAMES
        torch.set_num_threads(4 if self.device != 'cpu' else 2)
        self.groups = [np.flatnonzero(self.lut == c).tolist() for c in range(len(NAMES))]

    def predict(self, rgb):
        return self.predict_many([rgb])[0]

    def predict_many(self, images):
        if not images:
            return []
        if self.ensemble:
            primary = self.primary.predict_many(images)
            secondary = self.secondary.predict_many(images)
            return [(labels, np.where(labels == other, np.minimum(confidence, other_confidence), 0.0), elapsed + other_elapsed)
                    for (labels, confidence, elapsed), (other, other_confidence, other_elapsed) in zip(primary, secondary)]
        torch = self.torch
        import torch.nn.functional as F
        from ultralytics.data.augment import LetterBox
        side = self.imgsz
        if self.transformer:
            tensor = self.processor(images=images, return_tensors='pt')['pixel_values'].to(self.device)
        else:
            boxed = np.stack([LetterBox((side, side), auto=False, scaleup=True)(image=rgb) for rgb in images])
            tensor = torch.from_numpy(np.ascontiguousarray(boxed.transpose(0, 3, 1, 2))).to(self.device).float() / 255
        if self.device.startswith('cuda'):
            torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            autocast = torch.autocast('cuda', dtype=torch.float16) if self.mixed_precision else nullcontext()
            with autocast:
                logits = self.network(pixel_values=tensor).logits if self.transformer else self.network(tensor)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            logits = logits.float()
            if not self.is_priority:
                logits = torch.stack([
                    logits[:, indices].amax(1) if indices else torch.full_like(logits[:, 0], -1e6)
                    for indices in self.groups
                ], dim=1)
            outputs = []
            for index, rgb in enumerate(images):
                h, w = rgb.shape[:2]
                current = logits[index:index + 1]
                if self.transformer:
                    current = F.interpolate(current, size=(h, w), mode='bilinear', align_corners=False)
                else:
                    current = F.interpolate(current, size=(side, side), mode='bilinear', align_corners=False)
                    gain = min(side / h, side / w)
                    nh, nw = round(h * gain), round(w * gain)
                    top, left = round((side - nh) / 2 - .1), round((side - nw) / 2 - .1)
                    current = F.interpolate(current[:, :, top:top + nh, left:left + nw], size=(h, w),
                                           mode='bilinear', align_corners=False)
                confidence, labels = current.softmax(1).max(1)
                outputs.append((labels[0].cpu().numpy().astype(np.uint8), confidence[0].cpu().numpy()))
        if self.device.startswith('cuda'):
            torch.cuda.synchronize()
        amortized_ms = (time.monotonic() - started) * 1000 / len(images)
        return [(labels, confidence, amortized_ms) for labels, confidence in outputs]

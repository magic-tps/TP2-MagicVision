from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VERSION = "1.0.0"
SPLITS = ("train", "val", "test")
STATES = {"generated", "pending_review", "needs_correction", "reviewed", "approved", "rejected"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        if path.suffix == ".csv":
            keys = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()})
        else:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


class Context:
    def __init__(self, config=None):
        self.config_file = Path(config or ROOT / "configs/semantic_preparation.yaml").resolve()
        self.cfg = yaml.safe_load(self.config_file.read_text(encoding="utf-8"))
        self.root = (self.config_file.parent / self.cfg.get("root", "..")).resolve()
        self.source = self.path(self.cfg["source_dataset"])
        self.dataset = self.path(self.cfg["dataset"])
        self.reports = self.path(self.cfg["reports"])
        self.taxonomy_file = self.path(self.cfg["taxonomy"])
        self.taxonomy = yaml.safe_load(self.taxonomy_file.read_text(encoding="utf-8"))
        self.classes = {c["id"]: c for c in self.taxonomy["classes"]}
        if sorted(self.classes) != list(range(len(self.classes))) or 255 in self.classes:
            raise ValueError("Taxonomy requires unique contiguous IDs from 0; 255 is ignore")
        if len(self.classes) != len(self.taxonomy["classes"]):
            raise ValueError("Repeated taxonomy IDs")
        self.taxhash = sha(self.taxonomy_file)
        for p in (self.dataset, self.reports):
            if p == self.source or self.source in p.parents:
                raise ValueError("Outputs must be outside the original dataset")

    def path(self, value):
        p = Path(value)
        return (self.root / p).resolve() if not p.is_absolute() else p.resolve()

    def pilot(self):
        rows = read_rows(self.dataset / self.cfg.get("selection_manifest", "manifests/pilot_300_manifest.jsonl"))
        check_rows(rows)
        return rows

    def annotation_dir(self, kind="semantic"):
        return self.dataset / "annotations/auto" / kind

    def initialize(self):
        for base in ("images", "masks"):
            for split in SPLITS:
                (self.dataset / base / split).mkdir(parents=True, exist_ok=True)
        for sub in ("annotations/auto", "annotations/reviewed", "previews", "manifests"):
            (self.dataset / sub).mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)


def check_rows(rows):
    ids = set()
    for r in rows:
        if r["id"] in ids:
            raise ValueError("Repeated manifest ID: " + r["id"])
        ids.add(r["id"])
        if r["split"] not in SPLITS or len(r["sha256"]) != 64:
            raise ValueError("Invalid split or image hash")


def read_boxes(path, nclasses):
    boxes = []
    for line, text in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        values = [float(s) for s in text.split()]
        if len(values) != 5 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Line {line}: expected five finite detection values")
        c, x, y, w, h = values
        if c != int(c) or not 0 <= c < nclasses:
            raise ValueError(f"Line {line}: invalid class ID")
        if min(w, h) <= 0 or min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6:
            raise ValueError(f"Line {line}: box outside normalized image")
        boxes.append([int(c), x, y, w, h])
    return boxes


def xyxy(box, width, height):
    _, x, y, w, h = box
    return [max(0., (x-w/2)*width), max(0., (y-h/2)*height),
            min(float(width), (x+w/2)*width), min(float(height), (y+h/2)*height)]


def load_rgb(path):
    # Raw encoded coordinates match historical YOLO labels; no implicit EXIF rotation.
    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


def load_mask(path, classes, size=None):
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode != "L":
            raise ValueError("Training masks must be lossless 8-bit L-mode PNGs")
        arr = np.array(im)
    if arr.dtype != np.uint8 or arr.ndim != 2:
        raise ValueError("Expected uint8 HxW mask")
    if size and (arr.shape[1], arr.shape[0]) != tuple(size):
        raise ValueError("Image/mask dimensions differ")
    bad = set(np.unique(arr).tolist()) - (set(classes) | {255})
    if bad:
        raise ValueError(f"Invalid mask IDs: {sorted(bad)}")
    return arr


def save_mask(path, arr):
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError("Expected uint8 HxW")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, path)


def review_valid(meta, row, mask, taxhash):
    if meta.get("state") not in {"reviewed", "approved"}:
        return False
    receipt = meta.get("review", {})
    return bool(receipt.get("reviewer") and receipt.get("reviewed_at")
                and receipt.get("coverage_complete") is True
                and receipt.get("image_sha256") == row["sha256"] == sha(row["image"])
                and receipt.get("mask_sha256") == sha(mask)
                and receipt.get("taxonomy_sha256") == taxhash
                and receipt.get("decision") == meta["state"])


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def near_pairs(rows, radius=4):
    """Multi-index Hamming search: radius+1 bands guarantees candidate recall."""
    buckets, pairs = {}, []
    bands = radius + 1
    for i, r in enumerate(rows):
        if not r.get("phash"):
            continue
        value = int(r["phash"], 16)
        candidates = set()
        keys = []
        for b in range(bands):
            lo, hi = b*64//bands, (b+1)*64//bands
            key = (b, (value >> lo) & ((1 << (hi-lo))-1))
            candidates.update(buckets.get(key, []))
            keys.append(key)
        for j in sorted(candidates):
            distance = (value ^ int(rows[j]["phash"], 16)).bit_count()
            if distance <= radius:
                pairs.append({"a": rows[j]["id"], "b": r["id"], "distance": distance,
                              "cross_split": rows[j]["split"] != r["split"]})
        for key in keys:
            buckets.setdefault(key, []).append(i)
    return pairs

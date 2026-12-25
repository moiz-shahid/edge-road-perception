"""Synthetic "road scenes" written in the BDD100K folder and label layout.

This is NOT a research dataset. It exists so that the whole pipeline (conversion, training, distillation,
quantization, evaluation, benchmark, report, demo) can be exercised in minutes on any machine, before
the multi-gigabyte BDD100K download. Objects are flat coloured shapes:
    car = red block, pedestrian = green tall block, traffic sign = small blue square,
    traffic light = small yellow block, truck = purple block (a distractor class that must be filtered out).
Night frames are darkened, so the day/night split has something to show.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 1280, 720
COLORS = {
    "car": (217, 38, 38),
    "pedestrian": (38, 191, 51),
    "traffic sign": (38, 64, 230),
    "traffic light": (242, 217, 26),
    "truck": (150, 60, 170),
}
SIZES = {  # (w_min, w_max, h_min, h_max) in pixels of the 1280x720 frame
    "car": (80, 320, 50, 180),
    "pedestrian": (18, 60, 45, 150),
    "traffic sign": (14, 48, 14, 48),
    "traffic light": (10, 26, 22, 56),
    "truck": (160, 380, 110, 240),
}
COUNTS = {"car": (2, 6), "pedestrian": (0, 3), "traffic sign": (1, 5), "traffic light": (1, 5), "truck": (0, 1)}


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _scene(rng: np.random.Generator, night: bool):
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    sky = np.array([150, 170, 190], np.float32)
    road = np.array([105, 105, 110], np.float32)
    img = np.where(yy < 0.45, sky * (0.8 + 0.4 * yy), road * (0.8 + 0.3 * yy)) * np.ones((H, W, 1), np.float32)
    img += rng.normal(0, 6, (H, W, 3)).astype(np.float32)
    pil = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    boxes, labels = [], []
    for cat, (lo, hi) in COUNTS.items():
        for _ in range(int(rng.integers(lo, hi + 1))):
            w0, w1, h0, h1 = SIZES[cat]
            for _try in range(20):
                bw, bh = int(rng.integers(w0, w1 + 1)), int(rng.integers(h0, h1 + 1))
                if cat == "traffic sign":
                    bh = bw
                x1 = int(rng.integers(0, W - bw))
                y_lo, y_hi = (40, 330) if cat in ("traffic sign", "traffic light") else (300, H - bh - 1)
                y1 = int(rng.integers(y_lo, max(y_lo + 1, min(y_hi, H - bh - 1))))
                box = [x1, y1, x1 + bw, y1 + bh]
                if all(_iou(box, b) < 0.05 for b in boxes):
                    break
            else:
                continue
            jitter = rng.integers(-18, 19, 3)
            col = tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(COLORS[cat], jitter))
            draw.rectangle(box, fill=col)
            boxes.append(box)
            labels.append(cat)
    arr = np.asarray(pil).astype(np.float32)
    if night:
        arr *= 0.42
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8)), boxes, labels


def make_synthetic_bdd(root, n_train: int = 64, n_val: int = 32, seed: int = 0) -> Path:
    """Create <root>/images/100k/{train,val}/*.jpg and <root>/labels/det_20/det_{train,val}.json."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        img_dir = root / "images" / "100k" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for i in range(n):
            night = bool(rng.random() < 0.4)
            pil, boxes, labels = _scene(rng, night)
            name = f"synth_{split}_{i:05d}.jpg"
            pil.save(img_dir / name, quality=92)
            frame = {
                "name": name,
                "attributes": {"weather": "clear", "scene": "city street", "timeofday": "night" if night else "daytime"},
                "timestamp": 10000,
                "labels": [
                    {
                        "id": str(k),
                        "category": cat,
                        "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "NA"},
                        "box2d": {"x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3])},
                    }
                    for k, (b, cat) in enumerate(zip(boxes, labels))
                ],
            }
            if i == 0:
                frame.pop("labels")  # BDD100K has frames without a "labels" key; the converter must cope
                frame["_synthetic_note"] = "labels deliberately removed"
            frames.append(frame)
        lab_dir = root / "labels" / "det_20"
        lab_dir.mkdir(parents=True, exist_ok=True)
        with open(lab_dir / f"det_{split}.json", "w", encoding="utf-8") as f:
            json.dump(frames, f)
    return root

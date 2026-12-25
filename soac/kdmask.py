"""Spatial weight maps for feature distillation - the "small-object-aware" part of the method.

Feature distillation makes the student's neck (FPN/PAN) features imitate the teacher's. A plain version
averages the imitation error over every cell of the feature map, so the few cells that cover a traffic
light or a distant sign contribute almost nothing. Here each cell gets a weight:

    uniform   w = 1 everywhere                              (baseline distillation, no prior)
    fg        w = 1 + alpha inside every ground-truth box   (ablation: "objects matter", size-blind)
    small     w = 1 + alpha * s(box)                        (ours: emphasis grows as objects get smaller)

with   s(box) = clip((tau_hi - sqrt(w*h)) / (tau_hi - tau_lo), 0, 1)   and sizes in network-input pixels.
So an object of 16 px or less gets the full boost, one of 64 px or more gets none, linearly in between.
Each box is enlarged by `dilate` cells so that a little context around tiny objects is included, and it
always covers at least one cell on every pyramid level.

Pure NumPy on purpose: this file is unit-tested without PyTorch.
"""
from __future__ import annotations

import numpy as np

MODES = ("uniform", "fg", "small")


def size_score(w_px: np.ndarray, h_px: np.ndarray, tau_lo: float = 16.0, tau_hi: float = 64.0) -> np.ndarray:
    """1 for objects of tau_lo pixels or less, 0 for tau_hi or more (size = sqrt(area))."""
    size = np.sqrt(np.maximum(w_px, 0) * np.maximum(h_px, 0))
    return np.clip((tau_hi - size) / max(tau_hi - tau_lo, 1e-6), 0.0, 1.0)


def build_weight_maps(bboxes_xywhn, batch_idx, batch_size: int, img_hw, map_hws, mode: str = "small", alpha: float = 8.0, tau_lo: float = 16.0, tau_hi: float = 64.0, dilate: int = 1):
    """Weight maps for one training batch.

    bboxes_xywhn [N, 4]  normalised centre boxes (Ultralytics batch["bboxes"])
    batch_idx    [N]     image index of each box (Ultralytics batch["batch_idx"])
    img_hw       (H, W)  network input size of this batch
    map_hws      [(h, w), ...] spatial size of each pyramid level
    Returns a list of float32 arrays [B, 1, h, w], one per level.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    maps = [np.ones((batch_size, 1, int(h), int(w)), dtype=np.float32) for h, w in map_hws]
    if mode == "uniform":
        return maps
    boxes = np.asarray(bboxes_xywhn, dtype=np.float32).reshape(-1, 4)
    idx = np.asarray(batch_idx).reshape(-1).astype(np.int64)
    if not len(boxes):
        return maps
    H, W = float(img_hw[0]), float(img_hw[1])
    w_px, h_px = boxes[:, 2] * W, boxes[:, 3] * H
    x1, y1 = boxes[:, 0] * W - w_px / 2, boxes[:, 1] * H - h_px / 2
    x2, y2 = x1 + w_px, y1 + h_px
    boost = np.full(len(boxes), alpha, np.float32) if mode == "fg" else (alpha * size_score(w_px, h_px, tau_lo, tau_hi)).astype(np.float32)
    for m in maps:
        h, w = m.shape[2], m.shape[3]
        sy, sx = H / h, W / w  # stride of this level
        j0 = np.clip(np.floor(x1 / sx).astype(np.int64) - dilate, 0, w - 1)
        i0 = np.clip(np.floor(y1 / sy).astype(np.int64) - dilate, 0, h - 1)
        j1 = np.clip(np.ceil(x2 / sx).astype(np.int64) + dilate, 1, w)
        i1 = np.clip(np.ceil(y2 / sy).astype(np.int64) + dilate, 1, h)
        j1, i1 = np.maximum(j1, j0 + 1), np.maximum(i1, i0 + 1)  # at least one cell
        for k in np.nonzero(boost > 0)[0]:
            b = idx[k]
            if 0 <= b < batch_size:
                region = m[b, 0, i0[k] : i1[k], j0[k] : j1[k]]
                np.maximum(region, 1.0 + boost[k], out=region)  # overlapping boxes: keep the larger weight
    return maps


def emphasis_share(maps) -> float:
    """Fraction of the total weight that sits on boosted cells (a quick sanity number for logs)."""
    tot = sum(float(m.sum()) for m in maps)
    boosted = sum(float(m[m > 1.0].sum()) for m in maps)
    return boosted / max(tot, 1e-9)

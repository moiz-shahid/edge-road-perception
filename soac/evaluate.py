"""COCO-style detection evaluation in NumPy, with the object-size breakdown this project is about.

Why our own evaluator instead of pycocotools:
  * it reports AP for small / medium / large objects per class (pycocotools only prints them averaged),
  * detections are matched once per image and can then be re-summarised for any subset of images
    (day / night) or any bootstrap resample without running the model again,
  * it has no compiled dependency, so the same file runs on a Raspberry Pi.

Protocol (identical to COCO bbox evaluation): per class and per image, detections sorted by score
(top 100) are matched greedily to ground truth at IoU 0.50:0.05:0.95; ground truth outside the area
range is "ignored"; AP is the 101-point interpolated area under the precision-recall curve.
Object size uses the COCO convention on ORIGINAL image pixels: small < 32^2, medium < 96^2, large above.
"""
from __future__ import annotations

import time

import numpy as np

from .common import AREA_RANGES, log

IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a [D, 4] and b [G, 4] in x1, y1, x2, y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.maximum(iw, 0) * np.maximum(ih, 0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return (inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)).astype(np.float32)


def _match(ious: np.ndarray, gt_ignore: np.ndarray, thrs: np.ndarray):
    """COCO greedy matching for all IoU thresholds at once.

    ious [D, G] with detections already sorted by descending score. Returns two boolean arrays [T, D]:
    matched (to any ground truth) and matched_to_ignored.
    """
    D, G = ious.shape
    T = len(thrs)
    matched = np.zeros((T, D), dtype=bool)
    to_ignored = np.zeros((T, D), dtype=bool)
    if D == 0 or G == 0:
        return matched, to_ignored
    free = np.ones((T, G), dtype=bool)  # each ground truth can be matched once per threshold
    rows = np.arange(T)
    keep_gt = ~gt_ignore[None, :]
    for d in range(D):
        iou_d = ious[d][None, :]
        ok = (iou_d >= thrs[:, None]) & free
        if not ok.any():
            continue
        v1 = np.where(ok & keep_gt, iou_d, -1.0)  # real ground truth is preferred ...
        j1 = v1.argmax(1)
        has1 = v1[rows, j1] >= 0
        v2 = np.where(ok & ~keep_gt, iou_d, -1.0)  # ... over ignored (out-of-size-range) ground truth
        j2 = v2.argmax(1)
        has2 = v2[rows, j2] >= 0
        j = np.where(has1, j1, j2)
        tt = np.nonzero(has1 | has2)[0]
        free[tt, j[tt]] = False
        matched[tt, d] = True
        to_ignored[tt, d] = gt_ignore[j[tt]]
    return matched, to_ignored


def _pack(bits: np.ndarray) -> np.ndarray:
    """[T, D] booleans -> [D] uint16 bit field (bit t = threshold t)."""
    weights = (1 << np.arange(bits.shape[0], dtype=np.uint16))[:, None]
    return (bits.astype(np.uint16) * weights).sum(0).astype(np.uint16)


class DetEvaluator:
    def __init__(self, classes, area_ranges=None, max_dets: int = 100):
        self.classes = list(classes)
        self.areas = dict(area_ranges or AREA_RANGES)
        self.area_names = list(self.areas)
        self.max_dets = max_dets
        self.T = len(IOU_THRS)
        C, A = len(self.classes), len(self.areas)
        self._score = [[[] for _ in range(A)] for _ in range(C)]
        self._tp = [[[] for _ in range(A)] for _ in range(C)]
        self._ig = [[[] for _ in range(A)] for _ in range(C)]
        self._img = [[[] for _ in range(A)] for _ in range(C)]
        self._npos = [[[] for _ in range(A)] for _ in range(C)]  # per image
        self.meta = []  # per-image metadata (e.g. timeofday)
        self._final = None

    # ------------------------------------------------------------------ accumulate
    def add(self, gt_boxes, gt_labels, dets, meta: dict | None = None) -> None:
        """Add one image. gt_boxes [G, 4] xyxy, gt_labels [G], dets [D, 6] = x1, y1, x2, y2, score, class."""
        self._final = None
        img_i = len(self.meta)
        self.meta.append(meta or {})
        gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        gt_labels = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
        dets = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
        for c in range(len(self.classes)):
            g = gt_boxes[gt_labels == c]
            d = dets[dets[:, 5] == c]
            if len(d):
                d = d[np.argsort(-d[:, 4], kind="stable")[: self.max_dets]]
            g_area = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
            d_area = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
            ious = box_iou(d[:, :4], g)
            for a, (lo, hi) in enumerate(self.areas.values()):
                g_ig = (g_area < lo) | (g_area > hi)
                self._npos[c][a].append(int((~g_ig).sum()))
                if not len(d):
                    continue
                matched, to_ig = _match(ious, g_ig, IOU_THRS)
                d_out = (d_area < lo) | (d_area > hi)
                ignored = to_ig | (~matched & d_out[None, :])  # unmatched detections outside the size range do not count
                self._score[c][a].append(d[:, 4])
                self._tp[c][a].append(_pack(matched & ~to_ig))
                self._ig[c][a].append(_pack(ignored))
                self._img[c][a].append(np.full(len(d), img_i, dtype=np.int32))

    @property
    def n_images(self) -> int:
        return len(self.meta)

    def _finalize(self):
        if self._final is not None:
            return self._final
        C, A, T = len(self.classes), len(self.areas), self.T
        shifts = np.arange(T, dtype=np.uint16)[:, None]
        fin = {}
        for c in range(C):
            for a in range(A):
                if self._score[c][a]:
                    score = np.concatenate(self._score[c][a])
                    order = np.argsort(-score, kind="mergesort")
                    tp_bits = np.concatenate(self._tp[c][a])[order]
                    ig_bits = np.concatenate(self._ig[c][a])[order]
                    img = np.concatenate(self._img[c][a])[order]
                    score = score[order]
                else:
                    score = np.zeros(0, np.float32)
                    tp_bits = ig_bits = np.zeros(0, np.uint16)
                    img = np.zeros(0, np.int32)
                tp = ((tp_bits[None, :] >> shifts) & 1).astype(np.float32)  # [T, N]
                valid = 1.0 - ((ig_bits[None, :] >> shifts) & 1).astype(np.float32)
                fin[(c, a)] = dict(score=score, img=img, tp=tp * valid, fp=(1.0 - tp) * valid, npos=np.asarray(self._npos[c][a], dtype=np.float64))
        self._final = fin
        return fin

    # ------------------------------------------------------------------ summarise
    def _curves(self, weights, areas=None, conf_op: float = 0.25):
        """AP [C, A, T], recall [C, A, T] and operating-point stats for image weights (multiplicities)."""
        fin = self._finalize()
        C, A, T = len(self.classes), len(self.areas), self.T
        ap = np.full((C, A, T), np.nan)
        rec = np.full((C, A, T), np.nan)
        op = np.full((C, A, 3), np.nan)  # recall, precision, npos at score >= conf_op and IoU 0.5
        a_sel = range(A) if areas is None else [self.area_names.index(x) for x in areas]
        for c in range(C):
            for a in a_sel:
                f = fin[(c, a)]
                npos = float((weights * f["npos"]).sum()) if len(f["npos"]) else 0.0
                if npos <= 0:
                    continue
                N = len(f["score"])
                if N == 0:
                    ap[c, a], rec[c, a], op[c, a] = 0.0, 0.0, (0.0, np.nan, npos)
                    continue
                wd = weights[f["img"]].astype(np.float32)[None, :]
                tps = np.cumsum(f["tp"] * wd, axis=1, dtype=np.float64)
                fps = np.cumsum(f["fp"] * wd, axis=1, dtype=np.float64)
                rc = tps / npos
                pr = tps / np.maximum(tps + fps, 1e-12)
                pr_env = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]  # precision envelope
                for t in range(T):
                    idx = np.searchsorted(rc[t], REC_THRS, side="left")
                    q = np.where(idx < N, pr_env[t][np.minimum(idx, N - 1)], 0.0)
                    ap[c, a, t] = q.mean()
                rec[c, a] = rc[:, -1]
                k = int(np.searchsorted(-f["score"], -conf_op, side="right"))  # detections with score >= conf_op
                if k > 0:
                    op[c, a] = (tps[0, k - 1] / npos, tps[0, k - 1] / max(tps[0, k - 1] + fps[0, k - 1], 1e-12), npos)
                else:
                    op[c, a] = (0.0, np.nan, npos)
        return ap, rec, op

    def summarize(self, weights=None, conf_op: float = 0.25) -> dict:
        """Metrics for all images (weights=None) or a weighted subset (e.g. a 0/1 day mask)."""
        w = np.ones(self.n_images) if weights is None else np.asarray(weights, dtype=np.float64)
        ap, rec, op = self._curves(w, conf_op=conf_op)
        ai = {n: i for i, n in enumerate(self.area_names)}

        def mean(x):
            x = x[~np.isnan(x)]
            return float(x.mean()) if x.size else float("nan")

        out = {
            "n_images": int((w > 0).sum()),
            "mAP": mean(ap[:, ai["all"], :]),
            "AP50": mean(ap[:, ai["all"], 0]),
            "AP75": mean(ap[:, ai["all"], 5]),
            "AR100": mean(rec[:, ai["all"], :]),
        }
        for n in self.area_names:
            if n != "all":
                out[f"AP_{n}"] = mean(ap[:, ai[n], :])
                out[f"AP50_{n}"] = mean(ap[:, ai[n], 0])
        per = {}
        for c, name in enumerate(self.classes):
            row = {"AP": mean(ap[c, ai["all"], :]), "AP50": mean(ap[c, ai["all"], 0])}
            for n in self.area_names:
                row[f"n_gt_{n}"] = None if np.isnan(op[c, ai[n], 2]) else float(op[c, ai[n], 2])
                row[f"recall_{n}"] = None if np.isnan(op[c, ai[n], 0]) else float(op[c, ai[n], 0])
                if n != "all":
                    row[f"AP_{n}"] = mean(ap[c, ai[n], :])
                    row[f"AP50_{n}"] = mean(ap[c, ai[n], 0])
            p = op[c, ai["all"], 1]
            row["precision_all"] = None if np.isnan(p) else float(p)
            per[name] = row
        out["per_class"] = per
        out["conf_op"] = conf_op
        return _clean(out)

    def headline(self, weights) -> dict:
        """The few numbers used for bootstrap confidence intervals (cheap to recompute)."""
        ap, _, _ = self._curves(weights, areas=("all", "small"))
        ai = {n: i for i, n in enumerate(self.area_names)}

        def mean(x):
            x = x[~np.isnan(x)]
            return float(x.mean()) if x.size else float("nan")

        out = {"mAP": mean(ap[:, ai["all"], :]), "AP50": mean(ap[:, ai["all"], 0]), "AP_small": mean(ap[:, ai["small"], :]), "AP50_small": mean(ap[:, ai["small"], 0])}
        for c, name in enumerate(self.classes):
            out[f"AP50_small/{name}"] = mean(ap[c, ai["small"], 0])
        return out

    def subset_weights(self, key: str, value) -> np.ndarray:
        return np.asarray([1.0 if m.get(key) == value else 0.0 for m in self.meta])


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def bootstrap_ci(ev: DetEvaluator, n: int = 200, seed: int = 0) -> dict:
    """Percentile 95% confidence intervals for the headline metrics, resampling images with replacement."""
    rng = np.random.default_rng(seed)
    N = ev.n_images
    rows = [ev.headline(np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float64)) for _ in range(n)]
    return {k: _ci([r[k] for r in rows]) for k in rows[0]}


def bootstrap_diff(ev_a: DetEvaluator, ev_b: DetEvaluator, n: int = 200, seed: int = 0) -> dict:
    """Paired bootstrap of (b - a): the same resampled images are used for both models.

    If the 95% interval excludes zero, the difference is unlikely to be an artefact of which
    validation images happened to be drawn. It says nothing about training-seed variance.
    """
    assert ev_a.n_images == ev_b.n_images, "both models must be evaluated on the same images"
    rng = np.random.default_rng(seed)
    N = ev_a.n_images
    ones = np.ones(N)
    pa, pb = ev_a.headline(ones), ev_b.headline(ones)
    deltas = {k: [] for k in pa}
    for _ in range(n):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float64)
        ha, hb = ev_a.headline(w), ev_b.headline(w)
        for k in deltas:
            deltas[k].append(hb[k] - ha[k])
    out = {}
    for k, v in deltas.items():
        ci = _ci(v)
        ci["delta"] = None if (np.isnan(pa[k]) or np.isnan(pb[k])) else float(pb[k] - pa[k])
        out[k] = ci
    return out


def _ci(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if not v.size:
        return {"lo": None, "hi": None}
    return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


def evaluate_detector(detector, gt: dict, limit: int | None = None, conf: float = 0.001, iou: float = 0.7, max_det: int = 300, tag: str = "") -> DetEvaluator:
    """Run a detector over the ground-truth image list and return the filled evaluator."""
    from .ortrun import imread_rgb

    images = gt["images"][: limit or None]
    ev = DetEvaluator(gt["classes"])
    t0 = time.time()
    for i, im in enumerate(images):
        img = imread_rgb(im["file"])
        dets, _ = detector(img, conf=conf, iou=iou, max_det=max_det)
        ev.add(im["boxes"], im["labels"], dets, meta={"timeofday": im.get("timeofday"), "file": im["file"]})
        if (i + 1) % 250 == 0:
            log.info(f"  {tag} {i + 1}/{len(images)} images ({(time.time() - t0) / (i + 1) * 1e3:.0f} ms/img incl. I/O)")
    return ev

"""ONNX Runtime detector used for every accuracy and speed number in this project.

The same code runs on a laptop, a Raspberry Pi (pip install onnxruntime) or a Jetson, so the numbers
measured in the emulation phase and later on the real boards come from one implementation.

Pipeline per frame:  letterbox -> session.run -> decode -> NMS -> boxes in original image pixels.
Supported model outputs (Ultralytics ONNX exports):
  * (1, 4+nc, N)   raw detect head: xywh centre boxes in network pixels + per-class probabilities
  * (1, K, 6)      end-to-end / NMS-embedded exports: x1, y1, x2, y2, score, class
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import numpy as np

try:  # OpenCV is installed together with Ultralytics; Pillow is the fallback.
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def imread_rgb(path) -> np.ndarray:
    """Read an image file as HxWx3 uint8 RGB."""
    if cv2 is not None:
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def letterbox(img: np.ndarray, new_hw: tuple[int, int], pad_value: int = 114):
    """Resize keeping the aspect ratio and pad to (H, W) with grey, as Ultralytics does.

    Returns the padded image, the resize ratio and the (left, top) padding in pixels.
    """
    h, w = img.shape[:2]
    H, W = new_hw
    r = min(H / h, W / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = _resize(img, nw, nh)
    dw, dh = (W - nw) / 2, (H - nh) / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    canvas = np.full((H, W, 3), pad_value, dtype=np.uint8)
    canvas[top : top + nh, left : left + nw] = img
    return canvas, r, (left, top)


def xywh2xyxy(b: np.ndarray) -> np.ndarray:
    out = np.empty_like(b)
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, max_det: int) -> np.ndarray:
    """Greedy non-maximum suppression. Returns indices of kept boxes, best score first."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size and len(keep) < max_det:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not rest.size:
            break
        iw = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        ih = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        inter = np.maximum(iw, 0) * np.maximum(ih, 0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def decode(output: np.ndarray, nc: int, conf: float, pre_nms_topk: int = 3000):
    """Turn a raw model output into candidate (boxes_xyxy, scores, classes) in network pixels.

    Returns (boxes, scores, classes, needs_nms).
    """
    o = np.asarray(output)
    if o.ndim == 3:
        o = o[0]
    o = o.astype(np.float32, copy=False)
    if o.shape[0] == 4 + nc and o.shape[1] != 4 + nc:
        o = o.T  # (4+nc, N) -> (N, 4+nc)
    if o.shape[1] == 4 + nc:
        cls_scores = o[:, 4:]
        ai, ci = np.nonzero(cls_scores > conf)  # multi-label: every (anchor, class) pair above conf
        scores = cls_scores[ai, ci]
        if scores.size > pre_nms_topk:
            top = np.argpartition(-scores, pre_nms_topk)[:pre_nms_topk]
            ai, ci, scores = ai[top], ci[top], scores[top]
        return xywh2xyxy(o[ai, :4]), scores, ci.astype(np.int64), True
    if o.shape[1] == 6:  # already final detections
        m = o[:, 4] > conf
        return o[m, :4], o[m, 4], o[m, 5].astype(np.int64), False
    raise ValueError(f"unsupported model output shape {tuple(np.asarray(output).shape)} for nc={nc}")


def read_sidecar(onnx_path) -> dict:
    p = Path(onnx_path).with_suffix(".json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


class OrtDetector:
    """A detector backed by one ONNX file.

    threads    intra-op thread count (0 = ONNX Runtime default); this is how a device profile limits compute
    provider   "cpu" or "cuda"
    class_map  optional {model_class_id: new_class_id}; other classes are dropped (used for COCO-pretrained demos)
    display_names  names of the new class ids when class_map is used
    """

    def __init__(self, onnx_path, threads: int = 0, provider: str = "cpu", names=None, class_map: dict | None = None, display_names=None):
        import onnxruntime as ort

        self.path = Path(onnx_path)
        so = ort.SessionOptions()
        if threads and threads > 0:
            so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if provider == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDAExecutionProvider is not available in this onnxruntime build")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(str(self.path), so, providers=providers)
        self.load_ms = (time.perf_counter() - t0) * 1e3
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        side = read_sidecar(self.path)
        meta = {}
        try:
            meta = self.sess.get_modelmeta().custom_metadata_map or {}
        except Exception:
            pass
        shape = inp.shape
        if isinstance(shape[2], int) and isinstance(shape[3], int):
            self.hw = (int(shape[2]), int(shape[3]))
        elif side.get("imgsz"):
            self.hw = tuple(int(v) for v in side["imgsz"])
        elif meta.get("imgsz"):
            self.hw = tuple(int(v) for v in ast.literal_eval(meta["imgsz"]))
        else:
            self.hw = (640, 640)
        if names is None:
            names = side.get("names")
        if names is None and meta.get("names"):
            parsed = ast.literal_eval(meta["names"])
            names = [parsed[k] for k in sorted(parsed)] if isinstance(parsed, dict) else list(parsed)
        if names is None:
            raise ValueError(f"class names not found for {self.path}; pass names=[...]")
        self.model_names = list(names)
        self.nc = len(self.model_names)
        self.class_map = {int(k): int(v) for k, v in class_map.items()} if class_map else None
        self.names = list(display_names) if display_names else self.model_names
        self.meta = side

    # -- the three stages, separately callable so the benchmark can time them --------------------------
    def preprocess(self, img_rgb: np.ndarray):
        canvas, r, pad = letterbox(img_rgb, self.hw)
        x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        if self.input_dtype is not np.float32:
            x = x.astype(self.input_dtype)
        return x, r, pad

    def infer(self, x: np.ndarray):
        return self.sess.run(None, {self.input_name: x})

    def postprocess(self, outputs, r, pad, orig_hw, conf=0.25, iou=0.7, max_det=300) -> np.ndarray:
        boxes, scores, cls, needs_nms = decode(outputs[0], self.nc, conf)
        if self.class_map is not None and len(cls):
            keep = np.isin(cls, list(self.class_map))
            boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
            cls = np.vectorize(self.class_map.get, otypes=[np.int64])(cls) if len(cls) else cls
        if needs_nms and len(boxes):
            k = nms(boxes + cls[:, None].astype(np.float32) * 7680.0, scores, iou, max_det)  # class-aware
            boxes, scores, cls = boxes[k], scores[k], cls[k]
        elif len(boxes) > max_det:
            k = np.argsort(-scores)[:max_det]
            boxes, scores, cls = boxes[k], scores[k], cls[k]
        if len(boxes):
            boxes = boxes.astype(np.float32, copy=True)
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / r
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / r
            h, w = orig_hw
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return np.concatenate([boxes.reshape(-1, 4), scores.reshape(-1, 1), cls.reshape(-1, 1)], axis=1).astype(np.float32)

    def __call__(self, img_rgb: np.ndarray, conf=0.25, iou=0.7, max_det=300):
        """Detect objects. Returns (dets [n, 6] = x1, y1, x2, y2, score, class, timings in ms)."""
        t0 = time.perf_counter()
        x, r, pad = self.preprocess(img_rgb)
        t1 = time.perf_counter()
        out = self.infer(x)
        t2 = time.perf_counter()
        dets = self.postprocess(out, r, pad, img_rgb.shape[:2], conf, iou, max_det)
        t3 = time.perf_counter()
        return dets, {"pre": (t1 - t0) * 1e3, "infer": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3}

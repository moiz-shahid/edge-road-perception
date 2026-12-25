"""Dependency-free ONNX writer + a hand-made "colour detector" used ONLY as a test fixture.

The measurement harness (ONNX Runtime inference, decoding, NMS, evaluation, benchmark, co-design,
report, demo) can be tested without PyTorch if we have some ONNX model that produces the same output
layout as an Ultralytics detect export: (1, 4 + nc, N). This file builds such a model by hand:
it average-pools the image and fires on the flat colours used by soac/synth.py. It is not a neural
network that learned anything and it must never be reported as a result.

The protobuf encoding is written out manually so the tests need neither `onnx` nor `torch`.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


# ---- minimal protobuf wire format -------------------------------------------------------------------
def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _bytes(field: int, payload: bytes) -> bytes:
    return _key(field, 2) + _varint(len(payload)) + payload


def _str(field: int, text: str) -> bytes:
    return _bytes(field, text.encode("utf-8"))


# ---- ONNX messages (field numbers from onnx.proto) ---------------------------------------------------
def tensor(name: str, arr) -> bytes:
    arr = np.ascontiguousarray(arr)
    dtype = {"float32": 1, "int64": 7}[arr.dtype.name]
    return b"".join(_int(1, d) for d in arr.shape) + _int(2, dtype) + _str(8, name) + _bytes(9, arr.tobytes())


def attr_ints(name: str, values) -> bytes:
    return _str(1, name) + b"".join(_int(8, v) for v in values) + _int(20, 7)


def attr_int(name: str, value: int) -> bytes:
    return _str(1, name) + _int(3, value) + _int(20, 2)


def node(op: str, inputs, outputs, name: str = "", attrs=()) -> bytes:
    out = b"".join(_str(1, i) for i in inputs) + b"".join(_str(2, o) for o in outputs)
    if name:
        out += _str(3, name)
    return out + _str(4, op) + b"".join(_bytes(5, a) for a in attrs)


def value_info(name: str, shape, elem_type: int = 1) -> bytes:
    dims = b"".join(_bytes(1, _int(1, d)) for d in shape)
    return _str(1, name) + _bytes(2, _bytes(1, _int(1, elem_type) + _bytes(2, dims)))


def model(nodes, inputs, outputs, initializers, opset: int = 13, metadata: dict | None = None) -> bytes:
    graph = b"".join(_bytes(1, n) for n in nodes) + _str(2, "graph")
    graph += b"".join(_bytes(5, t) for t in initializers)
    graph += b"".join(_bytes(11, i) for i in inputs) + b"".join(_bytes(12, o) for o in outputs)
    m = _int(1, 8) + _str(2, "soac-test-fixture") + _bytes(7, graph) + _bytes(8, _str(1, "") + _int(2, opset))
    for k, v in (metadata or {}).items():
        m += _bytes(14, _str(1, k) + _str(2, str(v)))
    return m


# ---- the fixture detector ---------------------------------------------------------------------------
NAMES = ["car", "pedestrian", "traffic sign", "traffic light"]


def make_fake_detector(path, hw=(384, 640), gain: float = 20.0, noise: float = 0.0, seed: int = 0, heavy: int = 0, sidecar: dict | None = None) -> Path:
    """Write an ONNX "detector" with output (1, 8, N) for the synthetic colour scenes.

    noise > 0 perturbs the colour weights (a stand-in for a degraded model), heavy > 0 adds that many
    extra 3x3 convolutions that do not change the result but cost time (a stand-in for a bigger model).
    """
    H, W = hw
    rng = np.random.default_rng(seed)
    g = gain
    # class order: car, pedestrian, traffic sign, traffic light ; input channels R, G, B in [0, 1]
    w_small = np.array([[0, 0, 0], [0, 0, 0], [-g, -g, g], [g, g, -2 * g]], np.float32)
    b_small = np.array([-20, -20, -0.2 * g, -1.2 * g], np.float32)
    w_big = np.array([[g, -g, -g], [-g, g, -g], [0, 0, 0], [0, 0, 0]], np.float32)
    b_big = np.array([-0.25 * g, -0.1 * g, -20, -20], np.float32)
    if noise > 0:
        w_small = w_small + rng.normal(0, noise * g, w_small.shape).astype(np.float32) * (w_small != 0)
        w_big = w_big + rng.normal(0, noise * g, w_big.shape).astype(np.float32) * (w_big != 0)

    nodes, inits = [], []
    src = "images"
    for k in range(heavy):  # identity 3x3 convolutions: same output, more compute
        wk = np.zeros((3, 3, 3, 3), np.float32)
        for c in range(3):
            wk[c, c, 1, 1] = 1.0
        inits.append(tensor(f"heavy_w{k}", wk))
        nodes.append(node("Conv", [src, f"heavy_w{k}"], [f"heavy{k}"], f"/heavy/{k}/Conv", [attr_ints("kernel_shape", [3, 3]), attr_ints("pads", [1, 1, 1, 1])]))
        src = f"heavy{k}"

    box_parts, cls_names = [], []
    for tag, stride, wts, bias, (bw, bh) in (("s8", 8, w_small, b_small, (14.0, 14.0)), ("s32", 32, w_big, b_big, (80.0, 48.0))):
        h, w = H // stride, W // stride
        n = h * w
        nodes.append(node("AveragePool", [src], [f"pool_{tag}"], f"/pool/{tag}", [attr_ints("kernel_shape", [stride, stride]), attr_ints("strides", [stride, stride])]))
        inits.append(tensor(f"w_{tag}", wts.reshape(4, 3, 1, 1)))
        inits.append(tensor(f"b_{tag}", bias))
        nodes.append(node("Conv", [f"pool_{tag}", f"w_{tag}", f"b_{tag}"], [f"logit_{tag}"], f"/head/{tag}/Conv", [attr_ints("kernel_shape", [1, 1])]))
        nodes.append(node("Sigmoid", [f"logit_{tag}"], [f"prob_{tag}"], f"/head/{tag}/Sigmoid"))
        inits.append(tensor(f"shape_{tag}", np.array([1, 4, n], np.int64)))
        nodes.append(node("Reshape", [f"prob_{tag}", f"shape_{tag}"], [f"cls_{tag}"], f"/head/{tag}/Reshape"))
        cls_names.append(f"cls_{tag}")
        jj, ii = np.meshgrid(np.arange(w), np.arange(h))
        cx, cy = (jj.reshape(-1) + 0.5) * stride, (ii.reshape(-1) + 0.5) * stride
        box_parts.append(np.stack([cx, cy, np.full(n, bw), np.full(n, bh)]).astype(np.float32))
    boxes = np.concatenate(box_parts, axis=1)[None]  # (1, 4, N) xywh in network pixels
    inits.append(tensor("boxes", boxes))
    nodes.append(node("Concat", cls_names, ["cls"], "/head/Concat", [attr_int("axis", 2)]))
    nodes.append(node("Concat", ["boxes", "cls"], ["output0"], "/head/Concat_1", [attr_int("axis", 1)]))

    names = {i: n for i, n in enumerate(NAMES)}
    blob = model(nodes, [value_info("images", [1, 3, H, W])], [value_info("output0", [1, 8, boxes.shape[2]])], inits, metadata={"names": names, "imgsz": [H, W], "task": "detect"})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    if sidecar is not None:
        meta = {"names": NAMES, "imgsz": [H, W], "fixture": True}
        meta.update(sidecar)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


if __name__ == "__main__":  # quick manual check
    p = make_fake_detector("/tmp/fake.onnx")
    import onnxruntime as ort

    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    out = s.run(None, {"images": np.random.rand(1, 3, 384, 640).astype(np.float32)})
    print("ok", out[0].shape, struct.calcsize("<f"))

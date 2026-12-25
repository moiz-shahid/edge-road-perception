"""INT8 post-training quantization with ONNX Runtime, in the recipes compared by tools/int8_study.py.

Why this file exists: the Ultralytics INT8 ONNX export uses signed 8-bit activations (S8S8) and quantizes
convolutions only. Measured on an x86 laptop (i5-13420H, ONNX Runtime 1.32, YOLO11n at 192x320), that file
ran at about half the speed of FP32: ONNX Runtime does not execute S8S8 convolutions as integer
convolutions on x86, and every convolution is wrapped in quantize / dequantize steps. x86 has a fast
integer path only for unsigned activations with signed weights (U8S8).

Recipes (export.int8_recipe):
    u8s8_full_qop   default. Unsigned activations, signed per-channel weights, QOperator format.
                    Convolutions AND activation functions, additions, concatenations, pooling and resizing
                    are quantized, so data stays in integers between layers ("fully integer" backbone and
                    neck, as an edge runtime would run it).
    u8s8_conv       Only convolutions quantized (the node choice Ultralytics makes), unsigned activations.
    ultralytics     The Ultralytics exporter's own INT8 file (S8S8, convolutions only).

In the first two, three groups of nodes stay in float:
    * the box-decoding tail of the Detect head (pixel coordinates and probabilities cannot share one 8-bit scale),
    * the final 1x1 prediction convolutions of the head,
    * the attention MatMul / Softmax of the C2PSA block.
Calibration is MinMax over images letterboxed exactly as the detector does at run time.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

RECIPES = ("u8s8_full_qop", "u8s8_conv", "ultralytics")
_SPEC = {  # recipe: (activation type, convolutions only, QOperator format)
    "u8s8_full_qop": ("u8", False, True),
    "u8s8_full": ("u8", False, False),
    "u8s8_conv": ("u8", True, False),
    "s8s8_full": ("s8", False, False),
}


class CalibrationReader:
    """Feeds calibration images to ONNX Runtime's calibrator."""

    def __init__(self, files, hw, input_name: str):
        self.files, self.hw, self.input_name, self.i = list(files), tuple(hw), input_name, 0

    def get_next(self):
        from .ortrun import imread_rgb, letterbox

        if self.i >= len(self.files):
            return None
        img = imread_rgb(self.files[self.i])
        self.i += 1
        canvas, _, _ = letterbox(img, self.hw)
        return {self.input_name: np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0}

    def rewind(self):
        self.i = 0


def float_nodes(onnx_path, conv_only: bool) -> list:
    """Names of the nodes that must stay in float (see module docstring)."""
    import onnx

    nodes = onnx.load(str(onnx_path), load_external_data=False).graph.node
    head = [int(m.group(1)) for n in nodes for m in [re.match(r"/model\.(\d+)/", n.name)] if m]
    if not head:
        raise RuntimeError("node names do not look like an Ultralytics export (/model.N/...); use int8_recipe: ultralytics")
    idx = max(head)  # the Detect head is the last module
    keep = []
    for n in nodes:
        in_head = n.name.startswith(f"/model.{idx}/")
        in_branch = re.match(rf"/model\.{idx}/cv[23]\.\d+/", n.name) is not None
        last_conv = in_branch and n.op_type == "Conv" and "/conv/" not in n.name
        attention = "/attn/" in n.name and n.op_type in ("MatMul", "Softmax")
        if (in_head and not in_branch) or last_conv or attention:
            keep.append(n.name)
        elif conv_only and n.op_type != "Conv":
            keep.append(n.name)
    return keep


def count_quant_nodes(onnx_path) -> int:
    """Number of quantization / integer operators in a file (0 means it is a plain float model)."""
    import onnx

    m = onnx.load(str(onnx_path), load_external_data=False)
    return sum(1 for n in m.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear", "ConvInteger", "MatMulInteger") or n.op_type.startswith("QLinear"))


def quantize_onnx(fp32_path, out_path, calib_files, hw, recipe: str = "u8s8_full_qop") -> Path:
    """Quantize an FP32 Ultralytics ONNX export to INT8 with the given recipe."""
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    if recipe not in _SPEC:
        raise ValueError(f"unknown INT8 recipe {recipe!r}; choose from {sorted(_SPEC)} or 'ultralytics'")
    activation, conv_only, qoperator = _SPEC[recipe]
    calib_files = [f for f in calib_files if Path(f).is_file()]
    if not calib_files:
        raise RuntimeError("no calibration images found")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src, pre = Path(fp32_path), out_path.with_name(out_path.stem + "_pre.tmp.onnx")
    try:  # shape inference and graph clean-up that ONNX Runtime recommends before quantizing
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        src = pre
    except Exception:
        src = Path(fp32_path)
    try:
        name = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).get_inputs()[0].name
        quantize_static(
            str(src),
            str(out_path),
            CalibrationReader(calib_files, hw, name),
            quant_format=QuantFormat.QOperator if qoperator else QuantFormat.QDQ,
            per_channel=True,
            reduce_range=False,
            activation_type=QuantType.QUInt8 if activation == "u8" else QuantType.QInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=float_nodes(src, conv_only),
            calibrate_method=CalibrationMethod.MinMax,
        )
    finally:
        if pre.exists():
            try:
                os.remove(pre)
            except OSError:
                pass
    return out_path

"""Export stage: every trained variant -> ONNX in FP32 and INT8, at each resolution of the sweep.

  FP32   Ultralytics exporter, format="onnx".
  INT8   by default the FP32 file is quantized with ONNX Runtime directly (soac/quant.py, recipe
         "u8s8_full_qop": unsigned activations, signed per-channel weights, activations and convolutions
         both in integers, MinMax calibration). The Ultralytics exporter's own INT8 file
         (export.int8_recipe: ultralytics) is still available; on x86 CPUs it measured about half the
         speed of FP32, which is why it is no longer the default. See tools/int8_study.py.
The calibration images come from the TRAINING subset, so validation images never choose quantization ranges.

Each .onnx gets a .json sidecar (classes, input size, precision, recipe, source weights, number of
quantization nodes). A file with no quantization nodes is never labelled INT8.
"""
from __future__ import annotations

import os
import shutil
import traceback
from pathlib import Path

from .common import Paths, load_json, log, record_status, relocate, rect_hw, save_json
from .pipeline import model_key
from .quant import count_quant_nodes, quantize_onnx


def _ultralytics_export(weights, hw, int8: bool = False, calib_yaml=None):
    """Run the Ultralytics exporter; return (path of the produced .onnx, class names)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = model.names
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    kwargs = dict(format="onnx", imgsz=[int(hw[0]), int(hw[1])], batch=1, device="cpu", simplify=True, dynamic=False)
    if int8:
        kwargs.update(quantize=8, data=str(calib_yaml))
    try:
        produced = model.export(**kwargs)
    except Exception as ex:
        if int8 and "quantize" in str(ex):  # Ultralytics before 8.4.80 called the switch int8
            kwargs.pop("quantize")
            kwargs["int8"] = True
            produced = YOLO(str(weights)).export(**kwargs)
        else:
            raise
    produced = Path(str(produced))
    if not produced.exists() or produced.suffix != ".onnx":
        raise RuntimeError(f"export did not produce an .onnx file (got {produced})")
    return produced, names


def export_one(weights, hw, precision: str, calib_yaml, out_path, extra_meta: dict | None = None, recipe: str = "u8s8_full_qop", calib_files=None, fp32_source=None) -> Path:
    """Export one checkpoint to ONNX at input size hw = (height, width).

    recipe       INT8 only: "ultralytics" or a soac.quant recipe
    calib_files  INT8 with a soac.quant recipe: list of calibration image paths
    fp32_source  INT8 with a soac.quant recipe: an already exported FP32 file of the same model and size to reuse
    """
    import ultralytics

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_recipe = None
    if precision == "fp32" or recipe == "ultralytics":
        produced, names = _ultralytics_export(weights, hw, int8=(precision == "int8"), calib_yaml=calib_yaml)
        shutil.move(str(produced), str(out_path))
        meta_recipe = "ultralytics" if precision == "int8" else None
    else:
        tmp = None
        side = load_json(Path(fp32_source).with_suffix(".json"), {}) if fp32_source else {}
        if fp32_source and Path(fp32_source).exists() and side.get("names"):
            src, names = Path(fp32_source), side["names"]
        else:
            produced, names = _ultralytics_export(weights, hw)
            tmp = out_path.with_name(out_path.stem + "_fp32.tmp.onnx")
            shutil.move(str(produced), str(tmp))
            src = tmp
        try:
            quantize_onnx(src, out_path, calib_files or [], hw, recipe)
        finally:
            if tmp is not None and tmp.exists():
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        meta_recipe = recipe
    qn = count_quant_nodes(out_path)
    if precision == "int8" and qn == 0:
        raise RuntimeError(f"INT8 export of {weights} contains no quantization nodes; refusing to label it INT8")
    if precision == "fp32" and qn:
        raise RuntimeError(f"FP32 export of {weights} unexpectedly contains quantization nodes")
    meta = {"names": names, "imgsz": [int(hw[0]), int(hw[1])], "precision": precision, "int8_recipe": meta_recipe, "weights": str(weights), "quant_nodes": qn, "ultralytics": ultralytics.__version__}
    meta.update(extra_meta or {})
    save_json(meta, out_path.with_suffix(".json"))
    return out_path


def calibration_files(paths: Paths) -> list:
    f = paths.data / "calib.txt"
    if not f.exists():
        return []
    return [relocate(x.strip(), paths, paths.data / "images") for x in f.read_text(encoding="utf-8").split("\n") if x.strip()]


def run_all(cfg: dict, paths: Paths, force: bool = False) -> dict:
    weights = load_json(paths.weights_index, {})
    if not weights:
        log.warning("export: no trained weights found (run the train stage first)")
        return {}
    e = cfg["export"]
    main = int(e["main_imgsz"])
    recipe = e.get("int8_recipe", "u8s8_full_qop")
    calib = calibration_files(paths)
    index = {} if force else load_json(paths.models_index, {})
    index = {k: v for k, v in index.items() if Path(v["path"]).exists()}
    for variant, w in weights.items():
        sizes = [main] + [int(s) for s in (e.get("sweep_imgsz") or []) if variant in (e.get("sweep_variants") or [])]
        precisions = ["int8"] if variant.endswith("_qat") else list(e.get("precisions") or ["fp32", "int8"])
        for s in sizes:
            hw = rect_hw(s, bool(e.get("rect", True)))
            for prec in precisions:
                key = model_key(variant, prec, s)
                if key in index:
                    continue
                try:
                    log.info(f"export: {key} ({hw[0]}x{hw[1]})" + (f" [{recipe}]" if prec == "int8" else ""))
                    fp32_key = model_key(variant, "fp32", s)
                    p = export_one(w["weights"], hw, prec, paths.calib_yaml, paths.models / f"{key}.onnx", {"variant": variant}, recipe=recipe, calib_files=calib, fp32_source=index.get(fp32_key, {}).get("path"))
                    index[key] = {"path": str(p), "variant": variant, "precision": prec, "imgsz": s, "hw": list(hw), "weights": w["weights"]}
                    if prec == "int8":
                        index[key]["int8_recipe"] = recipe
                    save_json(index, paths.models_index)
                    record_status(paths, "export", key, True)
                except Exception as ex:
                    log.error(f"export: {key} FAILED: {ex}")
                    record_status(paths, "export", key, False, traceback.format_exc())
    save_json(index, paths.models_index)
    return index


def make_calibration_set(frames_bgr: list, out_dir, names: list) -> Path:
    """Write a tiny label-free dataset (images + empty label files) usable as INT8 calibration data."""
    import cv2
    import yaml

    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames_bgr):
        cv2.imwrite(str(out_dir / "images" / f"frame_{i:04d}.jpg"), f)
        (out_dir / "labels" / f"frame_{i:04d}.txt").write_text("")
    y = out_dir / "calib.yaml"
    with open(y, "w", encoding="utf-8") as fh:
        yaml.safe_dump({"path": str(out_dir), "train": "images", "val": "images", "test": "images", "names": {i: n for i, n in enumerate(names)}}, fh, sort_keys=False)
    return y

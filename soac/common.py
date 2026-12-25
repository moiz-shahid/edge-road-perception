"""Shared helpers: configuration, paths, logging, JSON I/O, host information."""
from __future__ import annotations

import copy
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["car", "pedestrian", "traffic sign", "traffic light"]
# COCO object-size convention, in pixels of the ORIGINAL image (BDD100K frames are 1280x720).
AREA_RANGES = {"all": (0.0, 1e12), "small": (0.0, 32.0**2), "medium": (32.0**2, 96.0**2), "large": (96.0**2, 1e12)}

log = logging.getLogger("soac")


def setup_logging(level: int = logging.INFO) -> None:
    if log.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False


def load_yaml(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def deep_update(base: dict, new: dict) -> dict:
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(preset: str, overrides: dict | None = None) -> dict:
    """Load configs/<preset>.yaml (or a path to a yaml file) on top of configs/defaults.yaml."""
    cfg = load_yaml(ROOT / "configs" / "defaults.yaml")
    path = Path(preset)
    if not path.suffix:
        path = ROOT / "configs" / f"{preset}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    deep_update(cfg, load_yaml(path))
    deep_update(cfg, copy.deepcopy(overrides or {}))
    cfg.setdefault("name", path.stem)
    work = Path(cfg.get("work_dir") or f"work/{cfg['name']}")
    cfg["work_dir"] = str(work if work.is_absolute() else (ROOT / work))
    return cfg


class Paths:
    """All files the pipeline reads or writes live under one work directory."""

    def __init__(self, cfg: dict):
        self.work = Path(cfg["work_dir"])
        self.data = self.work / "data"  # converted dataset: lists, yaml, ground truth
        self.runs = self.work / "runs"  # Ultralytics training runs
        self.models = self.work / "models"  # exported ONNX files + sidecar json
        self.results = self.work / "results"  # evaluation / benchmark / co-design json
        self.report = self.work / "report"  # html report and figures
        for p in (self.work, self.data, self.runs, self.models, self.results, self.report):
            p.mkdir(parents=True, exist_ok=True)

    @property
    def data_yaml(self):
        return self.data / "data.yaml"

    @property
    def calib_yaml(self):
        return self.data / "calib.yaml"

    @property
    def gt_val(self):
        return self.data / "gt_val.json"

    @property
    def weights_index(self):
        return self.results / "weights.json"

    @property
    def models_index(self):
        return self.results / "models.json"

    @property
    def status(self):
        return self.results / "status.json"


def record_status(paths: Paths, stage: str, item: str, ok: bool, detail: str = "") -> None:
    """Append one line to the run log that the report shows (what ran, what failed and why)."""
    st = load_json(paths.status, [])
    st.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "item": item, "ok": bool(ok), "detail": detail[-2000:]})
    save_json(st, paths.status)


def cpu_name() -> str:
    try:
        board = Path("/proc/device-tree/model")  # Raspberry Pi, Jetson and other ARM boards name themselves here
        if board.exists():
            return board.read_text(errors="ignore").strip("\x00\n ")
    except Exception:
        pass
    try:
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
                if line.lower().startswith(("model name", "hardware", "cpu model")):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess

            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def sysinfo() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        import psutil

        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    for mod in ("numpy", "onnxruntime", "onnx", "cv2", "torch", "ultralytics"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch

        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["cuda"] = None
    return info


def rect_hw(long_side: int, rect: bool = True, aspect: float = 9 / 16, stride: int = 32) -> tuple[int, int]:
    """Network input (height, width) for a given long side.

    BDD100K frames are 16:9. With rect=True the short side is the smallest multiple of the stride that
    holds the letterboxed frame (640 -> 384x640), which avoids spending ~40% of the compute on grey padding.
    """
    w = int(long_side)
    if not rect:
        return w, w
    h = int(-(-(w * aspect) // stride) * stride)
    return h, w


def _exists(p) -> bool:
    try:
        return Path(p).exists()
    except OSError:  # e.g. a Windows path looked up on Linux
        return False


def relocate(stored: str, paths: Paths, fallback_dir: Path) -> str:
    """Find a file whose stored absolute path came from another machine or operating system.

    Tries the stored path, then every trailing part of it under the work folder
    (.../work/quick/models/a.onnx -> <work>/models/a.onnx), then <fallback_dir>/<file name>.
    """
    if _exists(stored):
        return stored
    parts = [x for x in str(stored).replace("\\", "/").split("/") if x]
    for i in range(1, len(parts)):
        cand = paths.work.joinpath(*parts[i:])
        if _exists(cand):
            return str(cand)
    cand = fallback_dir / parts[-1] if parts else None
    return str(cand) if cand is not None and _exists(cand) else stored


def load_models(paths: Paths) -> dict:
    """models.json with paths that work on this machine (see relocate)."""
    models = load_json(paths.models_index, {})
    for m in models.values():
        m["path"] = relocate(m["path"], paths, paths.models)
    return models


def load_gt(paths: Paths, default=None):
    """gt_val.json with image paths that work on this machine (see relocate)."""
    gt = load_json(paths.gt_val, default)
    if not gt or not gt.get("images"):
        return gt
    if not _exists(gt["images"][0]["file"]):
        for im in gt["images"]:
            im["file"] = relocate(im["file"], paths, paths.data / "images")
    return gt

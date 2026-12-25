"""Pack the exported models and a few validation images into one folder for a Raspberry Pi (or any
other computer that should only measure, not train).

    on the training PC :  python run.py pack --preset quick --n-images 200
                          -> work/quick_pi/  and  work/quick_pi.zip
    on the Pi          :  copy the project folder, unzip the bundle into <project>/work/, then
                          python run.py bench    --preset work/quick_pi/pi.yaml
                          python run.py codesign --preset work/quick_pi/pi.yaml
                          python run.py report   --preset work/quick_pi/pi.yaml
                          python run.py demo     --preset work/quick_pi/pi.yaml

The bundle holds:  models/*.onnx + sidecars, data/images/*.jpg (the first N evaluation images),
data/gt_val.json (their ground truth), the accuracy results measured on the PC, and pi.yaml - a preset
with a single device profile "pi" that is labelled as measured on the device. Nothing in it needs PyTorch.
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import yaml

from .common import Paths, load_gt, load_models, log, save_json


def make_bundle(cfg: dict, paths: Paths, out_dir=None, n_images: int = 200, threads: int = 4) -> Path:
    models = load_models(paths)
    if not models:
        raise SystemExit(f"nothing to pack: no exported models in {paths.models} (run the export stage first)")
    gt = load_gt(paths)
    out = Path(out_dir) if out_dir else paths.work.parent / f"{paths.work.name}_pi"
    if out.exists():
        shutil.rmtree(out)
    for sub in ("models", "data/images", "results"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    index = {}
    for key, m in models.items():
        src = Path(m["path"])
        if not src.exists():
            log.warning(f"pack: {key} skipped, file missing: {src}")
            continue
        shutil.copy2(src, out / "models" / src.name)
        if src.with_suffix(".json").exists():
            shutil.copy2(src.with_suffix(".json"), out / "models" / src.with_suffix(".json").name)
        entry = dict(m)
        entry["path"] = src.name  # resolved against <work>/models on the target machine
        index[key] = entry
    save_json(index, out / "results" / "models.json")

    images = []
    for im in gt["images"][: int(n_images)]:
        src = Path(im["file"])
        if not src.exists():
            continue
        shutil.copy2(src, out / "data" / "images" / src.name)
        rec = dict(im)
        rec["file"] = src.name  # resolved against <work>/data/images on the target machine
        images.append(rec)
    if not images:
        raise SystemExit("pack: none of the validation images could be found on this machine")
    save_json({"classes": gt["classes"], "images": images}, out / "data" / "gt_val.json")
    for name in ("stats.json",):
        if (paths.data / name).exists():
            shutil.copy2(paths.data / name, out / "data" / name)
    for name in ("eval.json", "pairs.json", "weights.json"):  # accuracy measured on the PC travels with the models
        if (paths.results / name).exists():
            shutil.copy2(paths.results / name, out / "results" / name)

    pi = copy.deepcopy(cfg)
    for k in ("work_dir", "fixture"):
        pi.pop(k, None)
    if cfg.get("fixture"):
        pi["fixture"] = True
    pi["name"] = out.name
    pi["work_dir"] = f"work/{out.name}"  # relative to the project folder on the target machine
    pi["on_device"] = True
    pi.setdefault("eval", {})["images"] = None  # if evaluation is re-run on the device, use every packed image
    profiles = {name: {"enabled": False} for name in (cfg.get("profiles") or {})}
    profiles["pi"] = {
        "label": "Measured on this device",
        "provider": "cpu",
        "threads": int(threads),
        "budget": {"relative_to_baseline": 0.60},  # or an absolute budget: {ms: 150}
    }
    pi["profiles"] = profiles
    with open(out / "pi.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(pi, f, sort_keys=False)
    (out / "README.txt").write_text(
        "Bundle made by `python run.py pack`.\n"
        "1. Copy the whole project folder (run.py, soac/, configs/, ...) to the device.\n"
        f"2. Put this folder at <project>/work/{out.name}/\n"
        "3. pip install -r requirements-pi.txt\n"
        f"4. python run.py bench --preset work/{out.name}/pi.yaml   (then codesign, report, demo)\n",
        encoding="utf-8",
    )
    archive = shutil.make_archive(str(out), "zip", root_dir=str(out.parent), base_dir=out.name)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20
    log.info(f"pack: {len(index)} models and {len(images)} images -> {out} ({size:.0f} MB), archive {archive}")
    log.info(f"pack: on the device run   python run.py bench --preset work/{out.name}/pi.yaml")
    return out

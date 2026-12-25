"""BDD100K -> the files this project needs.

Input (official layout, also what the common mirrors contain):
    <root>/images/100k/{train,val}/*.jpg
    <root>/labels/det_20/det_{train,val}.json            (2020 detection labels)
 or <root>/labels/bdd100k_labels_images_{train,val}.json  (2018 release; "person" instead of "pedestrian")

Output (under <work>/data):
    data.yaml, train.txt, val.txt   Ultralytics dataset definition (4 classes)
    calib.yaml, calib.txt           INT8 calibration images, drawn from TRAIN so validation stays unseen
    gt_val.json                     ground truth in pixels + time of day, used by our evaluator
    stats.json                      object counts per class and size bucket
YOLO label files are written where Ultralytics looks for them: the image path with /images/ replaced
by /labels/. If the dataset folder is read-only, images are linked (or copied) into the work directory.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import yaml

from .common import AREA_RANGES, CLASSES, Paths, log, save_json

# BDD100K category names differ between label releases.
CATEGORY_ALIASES = {"person": "pedestrian", "pedestrian": "pedestrian", "car": "car", "traffic sign": "traffic sign", "traffic light": "traffic light"}
LABEL_FILE_NAMES = ("det_{split}.json", "bdd100k_labels_images_{split}.json")


def find_bdd(root) -> dict:
    """Locate image folders and label files for train and val under root."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"BDD100K folder not found: {root}")
    found = {}
    for split in ("train", "val"):
        img_dir = None
        for cand in (root / "images" / "100k" / split, root / "bdd100k" / "images" / "100k" / split, root / "100k" / split):
            if cand.is_dir():
                img_dir = cand
                break
        if img_dir is None:
            # A folder named <split> under .../100k/. The YOLO label folders this project writes next to
            # the images (.../labels/100k/<split>) match that too and must never be taken for the images.
            hits = [p for p in root.rglob(split) if p.is_dir() and p.parent.name == "100k"]
            hits = [p for p in hits if "labels" not in p.relative_to(root).parts]
            hits.sort(key=lambda p: ("images" not in p.relative_to(root).parts, len(p.parts)))
            img_dir = hits[0] if hits else None
        lab = None
        for pattern in LABEL_FILE_NAMES:
            hits = sorted(root.rglob(pattern.format(split=split)))
            if hits:
                lab = hits[0]
                break
        if img_dir is None or lab is None:
            raise FileNotFoundError(
                f"could not find BDD100K {split} data under {root}.\n"
                f"  expected images in  images/100k/{split}/\n"
                f"  expected labels in  labels/det_20/det_{split}.json (or bdd100k_labels_images_{split}.json)\n"
                f"  found images: {img_dir}   found labels: {lab}"
            )
        found[split] = (img_dir, lab)
    return found


def load_frames(label_json, classes) -> list:
    """Parse a BDD100K label file into [{name, attrs, boxes[[x1,y1,x2,y2]], labels[int]}]."""
    cls_id = {c: i for i, c in enumerate(classes)}
    with open(label_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    frames = []
    for fr in raw:
        boxes, labels = [], []
        for lab in fr.get("labels") or []:
            b = lab.get("box2d")
            cat = CATEGORY_ALIASES.get(lab.get("category"))
            if b is None or cat not in cls_id:
                continue
            boxes.append([float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])])
            labels.append(cls_id[cat])
        frames.append({"name": fr["name"], "attrs": fr.get("attributes") or {}, "boxes": boxes, "labels": labels})
    return frames


def _image_size(path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size  # (w, h)


def _label_path_for(image_path: Path) -> Path | None:
    """Ultralytics rule: last '/images/' -> '/labels/', extension -> .txt."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return None


def _writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".soac_write_test"
        probe.write_text("ok")
        probe.unlink()
        return True
    except Exception:
        return False


def _size_bucket(area: float) -> str:
    for name in ("small", "medium", "large"):
        lo, hi = AREA_RANGES[name]
        if lo <= area < hi:
            return name
    return "large"


def _index_images(img_dir: Path) -> dict:
    """File name -> path for every image under img_dir. Some mirrors keep part of a split in
    sub-folders; a file directly in img_dir wins over a copy with the same name further down."""
    index = {}
    for dirpath, _dirs, files in os.walk(img_dir):  # top-down: img_dir itself is visited first
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                index.setdefault(f, Path(dirpath) / f)
    return index


def _write_split(frames, index: dict, split: str, paths: Paths, classes, inplace: bool):
    """Write YOLO labels for the chosen frames; return (image paths, ground-truth records, stats)."""
    probe = [index[fr["name"]] for fr in frames[:8] if fr["name"] in index]
    sizes = {_image_size(p) for p in probe}
    const_size = sizes.pop() if len(sizes) == 1 else None
    images, gts = [], []
    stats = {c: {"small": 0, "medium": 0, "large": 0} for c in classes}
    tod = {}
    missing = 0
    for fr in frames:
        src = index.get(fr["name"])
        if src is None:
            missing += 1
            continue
        w, h = const_size or _image_size(src)
        if inplace:
            img_path, lab_path = src, _label_path_for(src)
        else:
            img_path = paths.data / "images" / split / fr["name"]
            lab_path = paths.data / "labels" / split / (Path(fr["name"]).stem + ".txt")
            img_path.parent.mkdir(parents=True, exist_ok=True)
            if not img_path.exists():
                try:
                    os.symlink(src, img_path)
                except Exception:
                    shutil.copy2(src, img_path)
        lab_path.parent.mkdir(parents=True, exist_ok=True)
        lines, boxes, labels = [], [], []
        for (x1, y1, x2, y2), c in zip(fr["boxes"], fr["labels"]):
            x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
            bw, bh = x2 - x1, y2 - y1
            if bw < 1.0 or bh < 1.0:
                continue
            lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw / w:.6f} {bh / h:.6f}")
            boxes.append([x1, y1, x2, y2])
            labels.append(c)
            stats[classes[c]][_size_bucket(bw * bh)] += 1
        lab_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        t = fr["attrs"].get("timeofday", "undefined")
        tod[t] = tod.get(t, 0) + 1
        images.append(str(img_path))
        gts.append({"file": str(img_path), "width": w, "height": h, "timeofday": t, "weather": fr["attrs"].get("weather"), "scene": fr["attrs"].get("scene"), "boxes": boxes, "labels": labels})
    if missing:
        log.warning(f"{missing} {split} images listed in the labels were not found on disk and were skipped")
    return images, gts, {"images": len(images), "objects": stats, "timeofday": tod}


def prepare_bdd(bdd_root, paths: Paths, classes=None, n_train: int | None = None, n_val: int | None = None, n_calib: int = 300, seed: int = 0,
                allow_missing: bool = False) -> dict:
    classes = list(classes or CLASSES)
    found = find_bdd(bdd_root)
    rng = np.random.default_rng(seed)
    out, stats = {}, {}
    for split, n in (("train", n_train), ("val", n_val)):
        img_dir, lab = found[split]
        log.info(f"reading {lab} (large files take a minute and a few GB of RAM)")
        frames = load_frames(lab, classes)
        index = _index_images(img_dir)
        available = [fr for fr in frames if fr["name"] in index]
        wanted = min(int(n), len(frames)) if n else len(frames)
        log.info(f"{split}: the label file lists {len(frames)} images; {len(available)} of them are on disk under {img_dir} ({len(index)} image files there)")
        if len(available) < 0.9 * wanted and not allow_missing:
            raise RuntimeError(
                f"BDD100K {split} images are missing: {wanted} are needed, the label file lists {len(frames)}, "
                f"but only {len(available)} of those exist under {img_dir}.\n"
                f"  Usual cause: the dataset zip was not fully extracted (or is still extracting). Extract it again and "
                f"wait until it has finished; images/100k/train should hold about 70,000 .jpg files and val 10,000.\n"
                f"  To run on the images that are there anyway, add:  --set data.allow_missing=true"
            )
        order = rng.permutation(len(available))
        if n:
            order = order[: int(n)]
        chosen = [available[i] for i in order]
        lab_probe = _label_path_for(img_dir / "x.jpg")
        inplace = lab_probe is not None and _writable(lab_probe.parent)
        if not inplace:
            log.info(f"{img_dir} is read-only or has no /images/ folder: linking images into {paths.data}")
        images, gts, st = _write_split(chosen, index, split, paths, classes, inplace)
        if not images:
            raise RuntimeError(f"no {split} images found in {img_dir}")
        out[split] = (images, gts)
        stats[split] = st
        log.info(f"{split}: {len(images)} images, objects per class/size: {st['objects']}")

    train_images, _ = out["train"]
    val_images, val_gt = out["val"]
    calib = train_images[: max(1, min(int(n_calib), len(train_images)))]
    for name, lst in (("train.txt", train_images), ("val.txt", val_images), ("calib.txt", calib)):
        (paths.data / name).write_text("\n".join(lst) + "\n", encoding="utf-8")
    names = {i: c for i, c in enumerate(classes)}
    with open(paths.data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump({"path": str(paths.data), "train": "train.txt", "val": "val.txt", "names": names}, f, sort_keys=False)
    with open(paths.calib_yaml, "w", encoding="utf-8") as f:  # every split points at the calibration list
        yaml.safe_dump({"path": str(paths.data), "train": "calib.txt", "val": "calib.txt", "test": "calib.txt", "names": names}, f, sort_keys=False)
    save_json({"classes": classes, "images": val_gt}, paths.gt_val)
    stats["calib_images"] = len(calib)
    stats["source"] = str(Path(bdd_root).resolve())
    save_json(stats, paths.data / "stats.json")
    return stats

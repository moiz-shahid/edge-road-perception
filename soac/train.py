"""Training stage: teacher, baseline student, distilled students, quantization-aware fine-tunes.

All students start from the same COCO-pretrained weights and use identical data, schedule, augmentation
and seed; the only difference between `base`, `kd`, `fgkd` and `sokd` is the distillation term. That is
what makes the comparison between them meaningful.

    teacher    larger model fine-tuned on the same data (also a "wider model" candidate in co-design)
    base       student, detection loss only
    kd         + uniform feature distillation
    fgkd       + foreground-weighted distillation (size-blind ablation, optional)
    sokd       + small-object-aware distillation (ours)
    *_qat      short quantization-aware fine-tune of base / sokd (sokd keeps the distillation term on)
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

from .common import Paths, load_json, log, record_status, save_json
from .distill import KD_MODES, make_trainer


def pick_device(cfg: dict):
    dev = cfg.get("device", "auto")
    if dev != "auto":
        return dev
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def _train_one(name: str, init, cfg: dict, paths: Paths, epochs: int, trainer_cls=None, overrides: dict | None = None, use_last: bool = False, force: bool = False) -> dict:
    """Run (or resume, or skip) one Ultralytics training and return {weights, ultralytics_val, ...}."""
    from ultralytics import YOLO

    run_dir = paths.runs / name
    done = run_dir / "DONE.json"
    if done.exists() and not force:
        info = load_json(done)
        if Path(info["weights"]).exists():
            log.info(f"train: {name} already finished -> {info['weights']}")
            return info
    t = cfg["train"]
    kwargs = dict(
        data=str(paths.data_yaml),
        epochs=int(epochs),
        imgsz=int(t["imgsz"]),
        batch=int(t["batch"]),
        workers=int(t["workers"]),
        device=pick_device(cfg),
        project=str(paths.runs),
        name=name,
        exist_ok=True,
        seed=int(cfg["seed"]),
        optimizer=t["optimizer"],
        lr0=float(t["lr0"]),
        cos_lr=bool(t["cos_lr"]),
        patience=int(t["patience"]),
        plots=False,
    )
    kwargs.update(t.get("extra") or {})
    kwargs.update(overrides or {})
    if trainer_cls is not None:
        kwargs["trainer"] = trainer_cls
    t0 = time.time()
    model, trained = None, False
    last = run_dir / "weights" / "last.pt"
    if last.exists() and trainer_cls is None and not force:
        try:  # an interrupted plain run (e.g. a Colab disconnect) continues where it stopped
            log.info(f"train: resuming {name} from {last}")
            model = YOLO(str(last))
            model.train(resume=True)
            trained = True
        except Exception as ex:
            best = run_dir / "weights" / "best.pt"
            if best.exists() and any(w in str(ex).lower() for w in ("finished", "nothing to resume")):
                log.info(f"train: {name} had already completed; using {best}")
                info = {"weights": str(last if use_last else best), "init": str(init), "epochs": int(epochs), "minutes": None, "ultralytics_val": {}, "save_dir": str(run_dir)}
                save_json(info, done)
                return info
            log.warning(f"train: could not resume {name} ({ex}); starting it again")
    if not trained:
        model = YOLO(str(init))
        model.train(**kwargs)
    trainer = model.trainer
    best, last = Path(trainer.best), Path(trainer.last)
    weights = last if (use_last and last.exists()) else (best if best.exists() else last)
    metrics = {}
    for k, v in (getattr(trainer, "metrics", None) or {}).items():
        try:
            metrics[k] = float(v)
        except Exception:
            pass
    info = {"weights": str(weights), "init": str(init), "epochs": int(epochs), "minutes": (time.time() - t0) / 60.0, "ultralytics_val": metrics, "save_dir": str(trainer.save_dir)}
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(info, done)
    return info


def run_all(cfg: dict, paths: Paths, force: bool = False, only: list | None = None) -> dict:
    index = load_json(paths.weights_index, {})
    t, kd_cfg, qat_cfg = cfg["train"], cfg["kd"], cfg.get("qat") or {}

    def want(v):
        return only is None or v in only

    def attempt(variant, fn):
        if not want(variant):
            return variant in index
        try:
            log.info(f"train: --- {variant} ---")
            index[variant] = fn()
            save_json(index, paths.weights_index)
            um = index[variant].get("ultralytics_val", {})
            record_status(paths, "train", variant, True, f"mAP50-95 {um.get('metrics/mAP50-95(B)')}")
            return True
        except Exception as ex:
            log.error(f"train: {variant} FAILED: {ex}")
            record_status(paths, "train", variant, False, traceback.format_exc())
            return variant in index

    def kd_args(variant):
        return dict(teacher_weights=index["teacher"]["weights"], mode=KD_MODES[variant], weight=kd_cfg["weight"], alpha=kd_cfg["alpha"], tau_lo=kd_cfg["tau_lo"], tau_hi=kd_cfg["tau_hi"], dilate=kd_cfg["dilate"])

    student, teacher = cfg["models"]["student"], cfg["models"]["teacher"]
    variants = [v for v in (kd_cfg.get("variants") or []) if v in KD_MODES]
    have_teacher = attempt("teacher", lambda: _train_one("teacher", teacher, cfg, paths, t["teacher_epochs"], force=force)) if (variants or want("teacher")) else False
    attempt("base", lambda: _train_one("base", student, cfg, paths, t["epochs"], force=force))
    for v in variants:
        if not have_teacher:
            log.error(f"train: {v} skipped because the teacher is not available")
            continue
        attempt(v, lambda v=v: _train_one(v, student, cfg, paths, t["epochs"], trainer_cls=make_trainer(kd=kd_args(v)), force=force))

    if qat_cfg.get("enabled"):
        q_over = dict(optimizer="AdamW", lr0=float(qat_cfg["lr0"]), cos_lr=True, warmup_epochs=0.0)
        for src in qat_cfg.get("from") or []:
            name = f"{src}_qat"
            if src not in index:
                if want(name):
                    log.error(f"train: {name} skipped because {src} is not available")
                continue
            use_kd = src in (qat_cfg.get("kd_for") or []) and src in KD_MODES and have_teacher
            attempt(
                name,
                lambda src=src, name=name, use_kd=use_kd: _train_one(
                    name, index[src]["weights"], cfg, paths, qat_cfg["epochs"], trainer_cls=make_trainer(kd=kd_args(src) if use_kd else None, qat=True), overrides=q_over, use_last=True, force=force
                ),
            )
    return index

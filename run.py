#!/usr/bin/env python3
"""Command line entry point.

    python run.py doctor                                   check the installation
    python run.py selftest                                 measurement code on fixture models (no PyTorch, ~1 min)
    python run.py all --preset smoke                       whole pipeline on synthetic scenes (CPU, est. 20-30 min)
    python run.py all --preset quick --bdd-root PATH       the demo-sized BDD100K experiment
    python run.py <stage> --preset quick [--force]         one stage: prepare train export evaluate bench codesign report
    python run.py demo --preset quick [--source video.mp4] live side-by-side demo of the trained models
    python run.py instant --source video.mp4               10-minute demo with the COCO-pretrained model, no training
    python run.py pack --preset quick                      bundle models + images for a Raspberry Pi (see docs/HARDWARE.md)

Any setting can be overridden:  --set train.epochs=30 --set kd.alpha=12 --set eval.images=null
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from soac.common import Paths, load_config, load_gt, load_json, load_models, log, setup_logging, sysinfo  # noqa: E402
from soac.pipeline import STAGES, build_fixture_models, model_key, run  # noqa: E402


def _overrides(args) -> dict:
    out: dict = {}
    for item in args.set or []:
        key, _, value = item.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    if args.bdd_root:
        out.setdefault("data", {})["bdd_root"] = args.bdd_root
    if args.device:
        out["device"] = yaml.safe_load(args.device)
    if args.work_dir:
        out["work_dir"] = args.work_dir
    return out


def cmd_doctor(args) -> int:
    info = sysinfo()
    for k, v in info.items():
        print(f"  {k:16s} {v}")
    ok = True
    training = ("onnx", "torch", "ultralytics")
    for mod, why in (("numpy", "everything"), ("cv2", "image and video I/O"), ("onnxruntime", "all measurements"), ("onnx", "INT8 export"), ("torch", "training"), ("ultralytics", "training and export")):
        if info.get(mod) is None:
            if args.runtime_only and mod in training:
                print(f"  not installed: {mod} (only needed for {why}; fine on a measurement-only device)")
                continue
            print(f"  MISSING: {mod} (needed for {why}) -> pip install -r requirements.txt")
            ok = False
    for mod in ("matplotlib", "PIL", "psutil", "yaml"):
        try:
            __import__(mod)
        except Exception:
            print(f"  MISSING: {mod} -> pip install -r requirements{'-pi' if args.runtime_only else ''}.txt")
            ok = False
    ver = info.get("ultralytics")
    if ver:
        parts = tuple(int(x) for x in ver.split(".")[:3] if x.isdigit())
        if parts < (8, 4, 80):
            print(f"  WARNING: ultralytics {ver} is older than 8.4.80; this project was written for the 8.4 export/QAT interface")
            ok = False
    if info.get("torch") and not info.get("cuda") and not args.runtime_only:
        print("  NOTE: no CUDA GPU found. The smoke preset runs on CPU; the quick and full presets need a GPU (e.g. Colab).")
    if args.bdd_root:
        from soac.bdd import find_bdd

        try:
            for split, (img, lab) in find_bdd(args.bdd_root).items():
                print(f"  BDD100K {split}: images {img} | labels {lab}")
        except Exception as ex:
            print(f"  BDD100K: {ex}")
            ok = False
    print("doctor: OK" if ok else "doctor: problems found (see above)")
    return 0 if ok else 1


def cmd_selftest(args) -> int:
    import shutil

    from soac import pipeline as P

    cfg = load_config("smoke", {"name": "selftest", "work_dir": args.work_dir or "work/selftest", "fixture": True, "data": {"n_train": 16, "n_val": 60}, "export": {"main_imgsz": 640, "sweep_imgsz": [320, 480]}, "eval": {"bootstrap": 40}, "bench": {"runs": 30, "passes": 2}})
    shutil.rmtree(cfg["work_dir"], ignore_errors=True)
    paths = Paths(cfg)
    P.stage_prepare(cfg, paths)
    build_fixture_models(cfg, paths)
    for stage in ("evaluate", "bench", "codesign", "report"):
        log.info(f"=== stage: {stage} " + "=" * 50)
        getattr(P, f"stage_{stage}")(cfg, paths)
    from soac.demo import run_demo
    from soac.ortrun import OrtDetector

    models = load_models(paths)
    keys = [model_key("base", "fp32", 640), model_key("base", "int8", 640), model_key("sokd", "int8", 640)]
    gt = load_gt(paths)
    run_demo([OrtDetector(models[k]["path"]) for k in keys], [(k, "fixture") for k in keys], gt_images=[im["file"] for im in gt["images"]], show=False, save=str(paths.report / "demo_check.png"), max_frames=1)
    failed = [s for s in load_json(paths.status, []) if not s["ok"]]
    if failed:
        print(f"SELF-TEST FAILED: {len(failed)} item(s), see {paths.status}")
        return 1
    print(f"SELF-TEST PASSED (fixture models, numbers are meaningless). Report: {paths.report / 'index.html'}")
    return 0


def cmd_demo(args) -> int:
    from soac.demo import run_demo
    from soac.ortrun import OrtDetector
    from soac.report import _label

    cfg = load_config(args.preset, _overrides(args))
    paths = Paths(cfg)
    models = load_models(paths)
    if not models:
        raise SystemExit(f"no exported models in {paths.models}. Run the pipeline first, or try:  python run.py instant --source <video>")
    main = int(cfg["export"]["main_imgsz"])
    if cfg.get("data", {}).get("source") == "synthetic":
        print("NOTE: this preset uses synthetic test shapes (coloured rectangles). It only checks that the program runs;\n"
              "      do not present it. For the trained models use:  --preset work\\quick_pi\\pi.yaml")
    default = ("base", "fp32"), ("base", "int8"), ("sokd", "int8")
    if not args.detail:
        default = ("base", "fp32"), ("sokd", "int8")
    keys = args.models or [k for k in (model_key(v, p, main) for v, p in default) if k in models]
    missing = [k for k in keys if k not in models]
    if missing or not keys:
        raise SystemExit(f"unknown model key(s) {missing}. Available: {', '.join(sorted(models))}")
    dets = [OrtDetector(models[k]["path"], threads=args.threads) for k in keys]
    gt = load_gt(paths, {"images": []})
    if not args.source and not (gt or {}).get("images"):
        raise SystemExit("this bundle has no test images: give a video, an image folder or a webcam index, e.g.  --source road.mp4")
    footer = "Timings: this computer, ONNX Runtime CPU. Not a Raspberry Pi / Jetson measurement."
    if args.detail:
        labels = [(_label(models[k]), f"{models[k]['hw'][0]}x{models[k]['hw'][1]} input, {args.threads or 'all'} threads") for k in keys]
        facts = None
    else:
        plain = {("base", "fp32"): "Original model", ("base", "int8"): "Compressed, standard way", ("sokd", "int8"): "Compressed with our method",
                 ("sokd", "fp32"): "Our method, not compressed", ("teacher", "fp32"): "Large teacher model", ("teacher", "int8"): "Large teacher model, compressed"}
        titles = [plain.get((models[k].get("variant"), models[k].get("precision")), _label(models[k])) for k in keys]
        if len(set(titles)) < len(titles):  # same model at different input sizes
            titles = [f"{t} ({models[k]['hw'][1]} px input)" for t, k in zip(titles, keys)]
        labels = [(t, "") for t in titles]
        evals = load_json(paths.results / "eval.json", {})
        facts = []
        for k in keys:
            a = (evals.get(k) or {}).get("all") or {}
            facts.append({"size_mb": os.path.getsize(models[k]["path"]) / 2**20, "AP_small": a.get("AP_small"), "mAP": a.get("mAP")})
    avg = run_demo(dets, labels, source=args.source, gt_images=[im["file"] for im in gt["images"]], conf=args.conf, show=not args.no_show, save=args.save, max_frames=args.max_frames, footer=footer, display_w=args.width,
                   detail=args.detail, facts=facts, note="running on this computer's CPU")
    for name, ms in avg.items():
        print(f"  {name}: {ms:.1f} ms per frame" if ms else f"  {name}: no frames")
    return 0


def cmd_instant(args) -> int:
    """COCO-pretrained student, FP32 next to INT8, on your own video. No training, no dataset."""
    from soac.common import rect_hw
    from soac.demo import frame_source, run_demo
    from soac.export import export_one, make_calibration_set
    from soac.ortrun import OrtDetector

    if args.source is None:
        raise SystemExit("instant needs --source (a video file, an image folder, or a webcam index)")
    work = Path(args.work_dir or ROOT / "work" / "instant")
    frames = []
    for i, f in enumerate(frame_source(args.source)):
        if i % max(args.calib_stride, 1) == 0:
            frames.append(f)
        if len(frames) >= args.calib_frames:
            break
    if not frames:
        raise SystemExit("no frames could be read from the source")
    log.info(f"instant: {len(frames)} calibration frames taken from the source")
    hw = rect_hw(args.imgsz, True, aspect=frames[0].shape[0] / frames[0].shape[1])
    weights = args.weights
    from ultralytics import YOLO

    coco = YOLO(weights).names
    calib = make_calibration_set(frames, work / "calib", [coco[k] for k in sorted(coco)])
    stem = Path(weights).stem
    fp32, int8 = work / f"{stem}_fp32.onnx", work / f"{stem}_int8.onnx"
    if not fp32.exists():
        export_one(weights, hw, "fp32", calib, fp32)
    if not int8.exists():
        frames_on_disk = sorted(str(f) for f in (calib.parent / "images").glob("*.jpg"))
        export_one(weights, hw, "int8", calib, int8, calib_files=frames_on_disk, fp32_source=fp32)
    # COCO ids -> the four road classes of this project (COCO only knows stop signs)
    class_map = {2: 0, 0: 1, 11: 2, 9: 3}
    names = ["car", "pedestrian", "stop sign", "traffic light"]
    dets = [OrtDetector(p, threads=args.threads, class_map=class_map, display_names=names) for p in (fp32, int8)]
    labels = [(f"{stem} COCO-pretrained | FP32", f"{hw[0]}x{hw[1]} input"), (f"{stem} COCO-pretrained | INT8 (PTQ)", f"{hw[0]}x{hw[1]} input, calibrated on {len(frames)} frames of this video")]
    run_demo(dets, labels, source=args.source, conf=args.conf, show=not args.no_show, save=args.save, max_frames=args.max_frames, footer="Pretrained on COCO, not fine-tuned. Timings: this computer, ONNX Runtime CPU.", display_w=args.width)
    return 0


def cmd_pack(args) -> int:
    from soac.pack import make_bundle

    cfg = load_config(args.preset, _overrides(args))
    make_bundle(cfg, Paths(cfg), out_dir=args.out, n_images=args.n_images, threads=args.threads or 4)
    return 0


def main(argv=None) -> int:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["doctor", "selftest", "all", *STAGES, "demo", "instant", "pack"])
    ap.add_argument("--preset", default="quick", help="smoke | quick | full | path to a yaml file")
    ap.add_argument("--bdd-root", help="BDD100K folder (contains images/100k and labels)")
    ap.add_argument("--device", help="cpu, 0, mps ... (default: auto)")
    ap.add_argument("--work-dir", help="where everything is written (default: work/<preset>)")
    ap.add_argument("--force", action="store_true", help="redo the stage even if its outputs exist")
    ap.add_argument("--only", nargs="+", help="train stage: only these variants (teacher base kd sokd base_qat ...)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value, e.g. train.epochs=30")
    ap.add_argument("--models", nargs="+", help="demo: model keys to show, e.g. base_fp32_640 sokd_int8_640")
    ap.add_argument("--source", help="demo: video file, image folder, glob or webcam index (default: validation images)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=0, help="demo: ONNX Runtime threads (0 = all cores)")
    ap.add_argument("--save", help="demo: write the output to this .mp4 (or .png)")
    ap.add_argument("--no-show", action="store_true", help="demo: do not open a window (servers, Colab)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--detail", action="store_true", help="demo: analysis view (three models, per-box scores, magnified small detections)")
    ap.add_argument("--width", type=int, help="demo/instant: open a window this many pixels wide instead of full screen")
    ap.add_argument("--imgsz", type=int, default=640, help="instant: long side of the network input")
    ap.add_argument("--weights", default="yolo11n.pt", help="instant: pretrained checkpoint")
    ap.add_argument("--runtime-only", action="store_true", help="doctor: this machine only measures (Raspberry Pi); PyTorch is not required")
    ap.add_argument("--n-images", type=int, default=200, help="pack: number of validation images to include")
    ap.add_argument("--out", help="pack: output folder (default: work/<preset>_pi)")
    ap.add_argument("--calib-frames", type=int, default=64)
    ap.add_argument("--calib-stride", type=int, default=15)
    args = ap.parse_args(argv)

    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "selftest":
        return cmd_selftest(args)
    if args.command == "demo":
        return cmd_demo(args)
    if args.command == "instant":
        return cmd_instant(args)
    if args.command == "pack":
        return cmd_pack(args)
    cfg = load_config(args.preset, _overrides(args))
    stages = STAGES if args.command == "all" else (args.command,)
    paths = run(cfg, stages, force=args.force, only=args.only)
    failed = [s for s in load_json(paths.status, []) if not s["ok"]]
    if failed:
        log.warning(f"{len(failed)} item(s) failed so far in this work directory; they are listed at the end of the report and in {paths.status}")
    if "report" in stages:
        log.info(f"done. Report: {paths.report / 'index.html'}")
    return 0


if __name__ == "__main__":  # the guard matters on Windows, where data-loader workers re-import this file
    try:
        code = main()
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception:  # keep a copy of an unexpected crash where it can be found and shared
        import traceback

        (ROOT / "last_error.txt").write_text(" ".join(sys.argv) + "\n\n" + traceback.format_exc(), encoding="utf-8")
        raise
    raise SystemExit(code)

"""Why is the INT8 model slower than FP32 on this PC, and which INT8 recipe is actually fast here?

Background (measured on the smoke-run models): the Ultralytics INT8 ONNX export uses signed 8-bit
activations ("S8S8"). ONNX Runtime does not turn such convolutions into integer convolutions on x86
CPUs by default, so the file is INT8 on disk but runs as float with extra quantize/dequantize steps.
x86 has a fast path only for unsigned activations with signed weights ("U8S8"). ARM boards such as
the Raspberry Pi do accept S8S8.

This script re-quantizes one FP32 model with ONNX Runtime directly, in several recipes, and measures
each one's speed and accuracy with the project's own detector and evaluator:

    ultralytics_s8s8   the INT8 file the pipeline exported (reference)
    s8s8_int8allowed   the same file, with ONNX Runtime told to use integer convolutions anyway
    u8s8_conv          only convolutions quantized (as Ultralytics does), unsigned activations
    u8s8_full          convolutions AND activations / add / concat / pooling quantized, unsigned activations
    u8s8_full_qop      the same in the older QOperator format
    s8s8_full          everything quantized, signed activations (expected to be slow on x86)

In every recipe the box-decoding tail of the detection head, the last prediction convolutions and the
attention MatMul/Softmax stay in float, and weights are per-channel.

    python tools/int8_study.py --preset smoke            (needs onnx + onnxruntime, no GPU)

Results: work/<preset>/int8_study/results.json and log.txt
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soac.common import Paths, load_config, load_gt, load_json, load_models, relocate, save_json, sysinfo  # noqa: E402
from soac.evaluate import evaluate_detector  # noqa: E402
from soac.ortrun import OrtDetector, imread_rgb  # noqa: E402
from soac.pipeline import model_key  # noqa: E402
from soac.quant import quantize_onnx  # noqa: E402

LOG = []


def say(text: str = "") -> None:
    print(text, flush=True)
    LOG.append(text)


def measure(path, names, gt, images, threads_list, runs, int8_allowed: bool = False) -> dict:
    import onnxruntime as ort

    out = {"size_mb": Path(path).stat().st_size / 2**20}
    for threads in threads_list:
        det = OrtDetector(path, threads=threads, names=names)
        if int8_allowed:  # rebuild the session with integer convolutions allowed for signed activations
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            so.add_session_config_entry("session.qdqisint8allowed", "1")
            det.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        xs = [det.preprocess(imread_rgb(f))[0] for f in images]
        for i in range(15):
            det.infer(xs[i % len(xs)])
        ts = []
        for i in range(runs):
            t = time.perf_counter()
            det.infer(xs[i % len(xs)])
            ts.append((time.perf_counter() - t) * 1e3)
        out[f"infer_ms_{threads}t"] = float(np.median(ts))
    ev = evaluate_detector(det, gt, conf=0.001, iou=0.7, tag=Path(path).stem)
    s = ev.summarize()
    out.update({"mAP": s["mAP"], "AP50": s["AP50"], "AP_small": s["AP_small"], "n_images": ev.n_images})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="smoke")
    ap.add_argument("--work-dir")
    ap.add_argument("--variant", default="base", help="which trained variant to study (default: base)")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 1])
    ap.add_argument("--imgsz", type=int, help="study this input size instead of the run's main size (the FP32 file is exported if missing)")
    ap.add_argument("--only-existing", action="store_true", help="measure the exported FP32/INT8 files only (no re-quantization)")
    args = ap.parse_args()

    cfg = load_config(args.preset, {"work_dir": args.work_dir} if args.work_dir else None)
    paths = Paths(cfg)
    models, gt = load_models(paths), load_gt(paths)
    saved = load_json(paths.results / "config.json", {})  # the settings the work folder was actually built with
    main_size = int((saved.get("export") or cfg["export"])["main_imgsz"])
    if args.imgsz:
        main_size = int(args.imgsz)
    k32, k8 = model_key(args.variant, "fp32", main_size), model_key(args.variant, "int8", main_size)
    out_dir = paths.work / "int8_study"
    out_dir.mkdir(exist_ok=True)
    if k32 in models:
        fp32, hw = models[k32]["path"], tuple(models[k32]["hw"])
        ref_int8 = models[k8]["path"] if k8 in models and models[k8].get("int8_recipe", "ultralytics") == "ultralytics" else None
    else:  # export this size from the trained checkpoint
        from soac.common import rect_hw
        from soac.export import export_one

        weights = load_json(paths.weights_index, {})
        if args.variant not in weights:
            raise SystemExit(f"{k32} is not exported and no trained '{args.variant}' checkpoint is listed in {paths.weights_index}")
        hw = rect_hw(main_size, bool((saved.get("export") or cfg["export"]).get("rect", True)))
        fp32 = out_dir / f"{k32}.onnx"
        if not fp32.exists():
            export_one(weights[args.variant]["weights"], hw, "fp32", paths.calib_yaml, fp32)
        ref_int8 = None
    if ref_int8 is None:  # the Ultralytics exporter's own INT8 file, as the reference
        ref = out_dir / f"{args.variant}_ultralytics_{main_size}.onnx"
        weights = load_json(paths.weights_index, {})
        if not ref.exists() and args.variant in weights and not args.only_existing:
            try:
                from soac.export import export_one

                export_one(weights[args.variant]["weights"], hw, "int8", paths.calib_yaml, ref, recipe="ultralytics")
            except Exception as ex:
                print(f"(reference Ultralytics INT8 export failed: {type(ex).__name__}: {str(ex)[:150]})")
        ref_int8 = ref if ref.exists() else None
    names = gt["classes"]
    calib = [f for f in (paths.data / "calib.txt").read_text(encoding="utf-8").split("\n") if f.strip()] if (paths.data / "calib.txt").exists() else []
    calib = [relocate(f, paths, paths.data / "images") for f in calib]
    calib = [f for f in calib if Path(f).is_file()] or [im["file"] for im in gt["images"][:32]]
    bench_images = [im["file"] for im in gt["images"][:8]]
    info = sysinfo()
    say(f"host: {info.get('cpu')} | {info.get('logical_cores')} logical cores | onnxruntime {info.get('onnxruntime')} | onnx {info.get('onnx')}")
    say(f"model: {k32} ({hw[0]}x{hw[1]}), {len(calib)} calibration images, {len(gt['images'])} evaluation images, {args.runs} timed runs")

    results = {}

    def record(label, fn):
        try:
            results[label] = fn()
            r = results[label]
            t = "  ".join(f"{th}t {r[f'infer_ms_{th}t']:7.2f} ms" for th in args.threads)
            say(f"  {label:18s} {t}   mAP {r['mAP'] * 100:5.1f}  AP_small {(r['AP_small'] or 0) * 100:5.1f}  {r['size_mb']:5.1f} MB")
        except Exception as ex:
            results[label] = {"error": traceback.format_exc()[-1500:]}
            say(f"  {label:18s} FAILED: {type(ex).__name__}: {str(ex)[:200]}")

    def m(path, **kw):
        return measure(path, names, gt, bench_images, args.threads, args.runs, **kw)

    say("recipe              forward-pass time (median)        accuracy on the evaluation images")
    record("fp32", lambda: m(fp32))
    if ref_int8 is not None:
        record("ultralytics_s8s8", lambda: m(ref_int8))
        record("s8s8_int8allowed", lambda: m(ref_int8, int8_allowed=True))
    if not args.only_existing:
        for label in ("u8s8_conv", "u8s8_full", "u8s8_full_qop", "s8s8_full"):
            dst = out_dir / f"{args.variant}_{label}_{main_size}.onnx"

            def job(dst=dst, label=label):
                quantize_onnx(fp32, dst, calib, hw, label)
                return m(dst)

            record(label, job)

    base = results.get("fp32", {})
    if "error" not in base and base:
        say("")
        th = args.threads[0]
        for label, r in results.items():
            if "error" in r or label == "fp32":
                continue
            speed = base[f"infer_ms_{th}t"] / r[f"infer_ms_{th}t"]
            say(f"  {label:18s} {speed:4.2f}x the FP32 speed at {th} threads, mAP {(r['mAP'] - base['mAP']) * 100:+.1f}, AP_small {((r['AP_small'] or 0) - (base['AP_small'] or 0)) * 100:+.1f} points vs FP32")
    tag = f"_{main_size}" if args.imgsz else ""
    save_json({"host": info, "model": k32, "hw": list(hw), "threads": args.threads, "results": results}, out_dir / f"results{tag}.json")
    (out_dir / f"log{tag}.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    say(f"\nsaved: {out_dir / f'results{tag}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

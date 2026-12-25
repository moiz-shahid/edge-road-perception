"""Latency, throughput and memory of one ONNX model under one device profile.

Each measurement runs in a fresh Python process so that peak memory belongs to that model alone and
thread limits are applied before any numerical library starts. The worker is plain onnxruntime + numpy:
copy the exported .onnx files to a Raspberry Pi or Jetson and the same command measures the real board.

    python -m soac.bench --worker --model m.onnx --threads 4 --images a.jpg b.jpg

Reported per model:
    infer_*   model forward pass only (what most published tables report)
    e2e_*     letterbox + forward + decode + NMS at conf 0.25 (what an application experiences;
              image decoding / camera capture is excluded)
    median and 95th percentile in ms, FPS = 1000 / median, peak resident memory, file size,
    and package energy per frame where the OS exposes RAPL counters (Linux, usually needs root).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MARK = "BENCH_JSON:"


# ------------------------------------------------------------------------------------------ worker
def _peak_rss_mb() -> float | None:
    try:
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 2**20 if sys.platform == "darwin" else v / 1024.0
    except Exception:
        try:
            import psutil

            return psutil.Process().memory_info().peak_wset / 2**20
        except Exception:
            return None


def _rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return None


def _rapl_uj() -> float | None:
    """Sum of CPU package energy counters in micro-joules, or None when not readable."""
    total, found = 0.0, False
    for d in glob.glob("/sys/class/powercap/intel-rapl:*"):
        if os.path.basename(d).count(":") != 1:  # packages only, not sub-domains
            continue
        try:
            with open(os.path.join(d, "energy_uj")) as f:
                total += float(f.read())
            found = True
        except Exception:
            return None
    return total if found else None


def _stats(ms: list) -> dict:
    import numpy as np

    a = np.asarray(ms, dtype=np.float64)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean()), "min": float(a.min())}


def _worker(args) -> None:
    affinity = None
    if args.pin:
        # Optional: restrict the whole process to the first `threads` logical CPUs. Off by default, because
        # on CPUs with hyper-threading or mixed performance/efficiency cores the first N logical CPUs are
        # not N physical cores (measured on an i5-13420H: pinning made the 4-thread profile slower and noisier).
        try:
            import psutil

            proc = psutil.Process()
            cores = proc.cpu_affinity()
            if args.threads and len(cores) > args.threads:
                proc.cpu_affinity(cores[: args.threads])
            affinity = len(proc.cpu_affinity())
        except Exception:
            pass
    from soac.ortrun import OrtDetector, imread_rgb

    rss0 = _rss_mb()
    det = OrtDetector(args.model, threads=args.threads, provider=args.provider)
    imgs = [imread_rgb(p) for p in args.images]
    pre = [det.preprocess(im)[0] for im in imgs]
    n = len(imgs)
    for i in range(args.warmup):
        det.infer(pre[i % n])
    e0, t_start = _rapl_uj(), time.perf_counter()
    infer = []
    for i in range(args.runs):
        t = time.perf_counter()
        det.infer(pre[i % n])
        infer.append((time.perf_counter() - t) * 1e3)
    e1, t_infer = _rapl_uj(), time.perf_counter() - t_start
    e2e, n_det = [], 0
    for i in range(args.runs):
        t = time.perf_counter()
        d, _ = det(imgs[i % n], conf=0.25)
        e2e.append((time.perf_counter() - t) * 1e3)
        n_det += len(d)
    out = {
        "infer": _stats(infer),
        "e2e": _stats(e2e),
        "fps_infer": 1000.0 / _stats(infer)["median"],
        "fps_e2e": 1000.0 / _stats(e2e)["median"],
        "load_ms": det.load_ms,
        "peak_rss_mb": _peak_rss_mb(),
        "rss_before_load_mb": rss0,
        "size_mb": os.path.getsize(args.model) / 2**20,
        "input_hw": list(det.hw),
        "threads": args.threads,
        "affinity_cores": affinity,
        "provider": det.sess.get_providers()[0],
        "runs": args.runs,
        "mean_dets_per_frame": n_det / max(args.runs, 1),
        "energy_mj_per_frame": None,
    }
    if e0 is not None and e1 is not None and e1 >= e0:
        out["energy_mj_per_frame"] = (e1 - e0) / 1e3 / args.runs
        out["avg_power_w"] = (e1 - e0) / 1e6 / max(t_infer, 1e-9)
    print(MARK + json.dumps(out))


# ------------------------------------------------------------------------------------ orchestrator
def benchmark_model(onnx_path, profile: dict, images: list, warmup: int = 20, runs: int = 100, timeout: int = 1800) -> dict:
    """Run the worker for one model under one profile and return its measurements."""
    root = Path(__file__).resolve().parent.parent
    requested = int(profile.get("threads") or 0)
    host = os.cpu_count() or 1
    threads = min(requested, host)  # never oversubscribe: a 4-thread profile on a 2-core host runs with 2
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    if threads:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(threads)
    cmd = [sys.executable, "-m", "soac.bench", "--worker", "--model", str(onnx_path), "--threads", str(threads), "--provider", profile.get("provider", "cpu"), "--warmup", str(warmup), "--runs", str(runs), "--images", *[str(p) for p in images]]
    if profile.get("pin_cores"):
        cmd.append("--pin")
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(root), timeout=timeout)
    for line in reversed(res.stdout.splitlines()):
        if line.startswith(MARK):
            out = json.loads(line[len(MARK) :])
            out["host_cores"] = host
            out["threads_requested"] = requested
            out["threads_capped"] = bool(requested > host)
            return out
    raise RuntimeError(f"benchmark worker failed for {onnx_path}:\n{res.stdout[-800:]}\n{res.stderr[-1500:]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark one ONNX detector (use --worker; see module docstring).")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--pin", action="store_true", help="pin the process to the first `threads` logical CPUs")
    a = ap.parse_args()
    _worker(a)

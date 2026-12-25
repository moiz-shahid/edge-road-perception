"""Stage orchestration. Every stage reads and writes files under the work directory, skips what is
already done, and never lets one failed item stop the rest (failures are logged to results/status.json
and shown in the report).

    prepare  -> data/           dataset lists, ground truth, calibration list
    train    -> runs/           teacher, base, kd, sokd, QAT fine-tunes          (PyTorch + Ultralytics)
    export   -> models/*.onnx   FP32 and INT8 at each resolution                 (PyTorch + Ultralytics)
    evaluate -> results/eval.json, pairs.json                                    (ONNX Runtime only)
    bench    -> results/bench.json                                               (ONNX Runtime only)
    codesign -> results/codesign.json
    report   -> report/index.html
"""
from __future__ import annotations

import os
import pickle
import traceback

from .common import Paths, load_gt, load_json, load_models, log, record_status, save_json

STAGES = ("prepare", "train", "export", "evaluate", "bench", "codesign", "report")


def model_key(variant: str, precision: str, imgsz: int) -> str:
    return f"{variant}_{precision}_{imgsz}"


def comparison_pairs(main: int) -> list:
    """(model a, model b, the question the comparison b - a answers)."""
    k = lambda v, p: model_key(v, p, main)  # noqa: E731
    return [
        (k("base", "fp32"), k("base", "int8"), "What does INT8 post-training quantization cost the baseline?"),
        (k("kd", "fp32"), k("kd", "int8"), "What does INT8 cost the uniformly distilled student?"),
        (k("sokd", "fp32"), k("sokd", "int8"), "What does INT8 cost the small-object-aware student?"),
        (k("base", "fp32"), k("kd", "fp32"), "Does uniform distillation help before quantization?"),
        (k("base", "fp32"), k("sokd", "fp32"), "Does small-object-aware distillation help before quantization?"),
        (k("kd", "fp32"), k("sokd", "fp32"), "Size-aware vs uniform distillation, before quantization"),
        (k("base", "int8"), k("kd", "int8"), "Does uniform distillation still help after INT8?"),
        (k("base", "int8"), k("sokd", "int8"), "Does small-object-aware distillation still help after INT8?"),
        (k("kd", "int8"), k("sokd", "int8"), "Size-aware vs uniform distillation, after INT8 (the key ablation)"),
        (k("fgkd", "int8"), k("sokd", "int8"), "Size-aware vs size-blind foreground weighting, after INT8"),
        (k("base", "int8"), k("base_qat", "int8"), "Does QAT recover what PTQ lost (baseline)?"),
        (k("sokd", "int8"), k("sokd_qat", "int8"), "Does QAT with distillation beat PTQ (small-object-aware student)?"),
    ]


# --------------------------------------------------------------------------------------------- prepare
def stage_prepare(cfg: dict, paths: Paths, force: bool = False) -> None:
    from .bdd import prepare_bdd

    d = cfg["data"]
    if paths.gt_val.exists() and paths.data_yaml.exists() and not force:
        log.info("prepare: dataset already converted (use --force to redo)")
        return
    if d["source"] == "synthetic":
        from .synth import make_synthetic_bdd

        root = make_synthetic_bdd(paths.work / "synthetic_bdd", int(d["n_train"]), int(d["n_val"]), int(cfg["seed"]))
        log.info(f"prepare: generated synthetic scenes in {root} (pipeline check only)")
    else:
        root = d.get("bdd_root")
        if not root:
            raise SystemExit(
                "BDD100K location is not set. Download the 100K images (train + val) and the detection labels,\n"
                "unzip them into one folder, then pass  --bdd-root /path/to/bdd100k  (see README, 'Get the data').\n"
                "To check the pipeline without the dataset run:  python run.py all --preset smoke"
            )
    stats = prepare_bdd(root, paths, cfg["classes"], d.get("n_train"), d.get("n_val"), int(d.get("n_calib") or 300), int(cfg["seed"]),
                        allow_missing=bool(d.get("allow_missing")))
    record_status(paths, "prepare", d["source"], True, f"train {stats['train']['images']} / val {stats['val']['images']} images")


# ------------------------------------------------------------------------------------- train / export
def stage_train(cfg: dict, paths: Paths, force: bool = False, only: list | None = None) -> None:
    from . import train

    train.run_all(cfg, paths, force=force, only=only)


def stage_export(cfg: dict, paths: Paths, force: bool = False) -> None:
    from . import export

    export.run_all(cfg, paths, force=force)


# -------------------------------------------------------------------------------------------- evaluate
def stage_evaluate(cfg: dict, paths: Paths, force: bool = False) -> None:
    from .evaluate import bootstrap_ci, bootstrap_diff, evaluate_detector
    from .ortrun import OrtDetector

    models = load_models(paths)
    if not models:
        log.warning("evaluate: no exported models found (run the export stage first)")
        return
    gt = load_gt(paths)
    e = cfg["eval"]
    main = int(cfg["export"]["main_imgsz"])
    nboot = int(e.get("bootstrap") or 0)
    res_path = paths.results / "eval.json"
    res = {} if force else load_json(res_path, {})
    ev_dir = paths.results / "evals"
    ev_dir.mkdir(exist_ok=True)
    for key in sorted(models):
        m = models[key]
        if key in res:
            continue
        try:
            log.info(f"evaluate: {key}")
            det = OrtDetector(m["path"], threads=int(e.get("threads") or 0))
            ev = evaluate_detector(det, gt, limit=e.get("images"), conf=float(e["conf"]), iou=float(e["iou"]), tag=key)
            entry = {
                "all": ev.summarize(),
                "daytime": ev.summarize(ev.subset_weights("timeofday", "daytime")),
                "night": ev.summarize(ev.subset_weights("timeofday", "night")),
                "n_images": ev.n_images,
            }
            if int(m["imgsz"]) == main:
                if nboot:
                    entry["ci"] = bootstrap_ci(ev, nboot, int(cfg["seed"]))
                ev._final = None  # drop the expanded matrices before pickling
                with open(ev_dir / f"{key}.pkl", "wb") as f:
                    pickle.dump(ev, f, protocol=4)
            res[key] = entry
            save_json(res, res_path)
            a = entry["all"]
            log.info(f"  mAP {a['mAP']:.4f}  AP50 {a['AP50']:.4f}  AP_small {a['AP_small'] if a['AP_small'] is None else round(a['AP_small'], 4)}")
            record_status(paths, "evaluate", key, True)
        except Exception as ex:  # keep going: one broken model must not cost the whole run
            log.error(f"evaluate: {key} FAILED: {ex}")
            record_status(paths, "evaluate", key, False, traceback.format_exc())

    pairs = {}
    if nboot:
        for a, b, question in comparison_pairs(main):
            pa, pb = ev_dir / f"{a}.pkl", ev_dir / f"{b}.pkl"
            if not (pa.exists() and pb.exists()):
                continue
            try:
                with open(pa, "rb") as f:
                    ea = pickle.load(f)
                with open(pb, "rb") as f:
                    eb = pickle.load(f)
                pairs[f"{a}|{b}"] = {"a": a, "b": b, "question": question, "diff": bootstrap_diff(ea, eb, nboot, int(cfg["seed"]))}
            except Exception as ex:
                log.error(f"evaluate: comparison {a} vs {b} failed: {ex}")
    save_json(pairs, paths.results / "pairs.json")


# ----------------------------------------------------------------------------------------------- bench
def pick_bench_pass(trials: list) -> dict:
    """Of several measurements of one model keep the one with the lowest end-to-end median. `unstable`
    is set when even the two best passes differ by more than 15 %, i.e. no two rounds agree."""
    order = sorted(trials, key=lambda r: r["e2e"]["median"])
    best = dict(order[0])
    # the forward-pass timing is a separate loop and can be disturbed in a round whose end-to-end loop was not
    quiet = min(trials, key=lambda r: r["infer"]["median"])
    best["infer"] = quiet["infer"]
    if "fps_infer" in quiet:
        best["fps_infer"] = quiet["fps_infer"]
    meds = [r["e2e"]["median"] for r in trials]
    best["passes"] = len(trials)
    best["pass_e2e_medians"] = meds
    best["unstable"] = bool(len(order) > 1 and order[1]["e2e"]["median"] > 1.15 * order[0]["e2e"]["median"])
    return best


def stage_bench(cfg: dict, paths: Paths, force: bool = False) -> None:
    from .bench import benchmark_model

    models = load_models(paths)
    if not models:
        log.warning("bench: no exported models found")
        return
    gt = load_gt(paths)
    b = cfg["bench"]
    images = [im["file"] for im in gt["images"][: int(b.get("images") or 8)]]
    res_path = paths.results / "bench.json"
    res = {} if force else load_json(res_path, {})
    host = os.cpu_count() or 1
    for pname, prof in cfg["profiles"].items():
        if prof.get("enabled") is False:
            continue
        if prof.get("provider") == "cuda":
            import onnxruntime as ort

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                log.info(f"bench: profile '{pname}' skipped (onnxruntime has no CUDA provider on this machine)")
                continue
        if prof.get("threads") and int(prof["threads"]) > host:
            log.warning(f"bench: profile '{pname}' asks for {prof['threads']} threads but this machine has {host} cores; it will run with {host} and be flagged in the report")
        res.setdefault(pname, {})
        # Laptops throttle and run background work in bursts that last longer than one model's measurement,
        # so a single pass can report one model several times slower than an identical one. Every model is
        # therefore measured in `passes` separate rounds over all models and the least-disturbed round
        # (lowest end-to-end median) is kept; the other rounds are stored next to it.
        passes = max(1, int(b.get("passes", 3)))
        todo = [k for k in sorted(models) if k not in res[pname] and not (prof.get("provider") == "cuda" and models[k]["precision"] != "fp32")]
        # (QDQ INT8 graphs are not accelerated by the CUDA provider, so they are not timed there)
        trials: dict = {k: [] for k in todo}
        for i in range(passes):
            for key in todo:
                try:
                    r = benchmark_model(models[key]["path"], prof, images, int(b["warmup"]), int(b["runs"]))
                    trials[key].append(r)
                    if passes > 1:
                        log.info(f"bench: {pname:5s} pass {i + 1}/{passes}  {key:24s} e2e {r['e2e']['median']:7.1f} ms")
                except Exception as ex:
                    log.error(f"bench: {pname} {key} FAILED: {ex}")
                    record_status(paths, "bench", f"{pname}/{key}", False, traceback.format_exc())
        for key in todo:
            if not trials[key]:
                continue
            r = pick_bench_pass(trials[key])
            res[pname][key] = r
            note = "" if r["passes"] == 1 else f"  best of {r['passes']}" + ("  UNSTABLE: passes disagree" if r["unstable"] else "")
            log.info(f"bench: {pname:5s} {key:24s} infer {r['infer']['median']:7.1f} ms  e2e {r['e2e']['median']:7.1f} ms (p95 {r['e2e']['p95']:.1f})  {r['size_mb']:.1f} MB{note}")
        save_json(res, res_path)
        if not res[pname]:
            res.pop(pname)
    save_json(res, res_path)


# -------------------------------------------------------------------------------------------- codesign
def stage_codesign(cfg: dict, paths: Paths, force: bool = False) -> None:
    from .codesign import codesign_profile

    models = load_models(paths)
    evals = load_json(paths.results / "eval.json", {})
    bench = load_json(paths.results / "bench.json", {})
    main = int(cfg["export"]["main_imgsz"])
    c = cfg.get("codesign", {})
    out = {}
    for pname, prof in cfg["profiles"].items():
        if pname not in bench:
            continue
        out[pname] = codesign_profile(prof, models, evals, bench[pname], model_key("base", "fp32", main), c.get("objective", "AP_small"), c.get("latency_stat", "p95"))
        r = out[pname]
        log.info(f"codesign: {pname}: budget {r['budget_text']} -> {r['recommended']} ({r['reason']})")
    save_json(out, paths.results / "codesign.json")


def stage_report(cfg: dict, paths: Paths, force: bool = False) -> None:
    from . import report

    out = report.build(cfg, paths)
    log.info(f"report: open {out}")


# ---------------------------------------------------------------------------------------------- driver
def run(cfg: dict, stages, force: bool = False, only: list | None = None) -> Paths:
    paths = Paths(cfg)
    save_json(cfg, paths.results / "config.json")
    for s in stages:
        log.info(f"=== stage: {s} " + "=" * 50)
        if s == "train":
            stage_train(cfg, paths, force, only)
        else:
            globals()[f"stage_{s}"](cfg, paths, force)
    return paths


# -------------------------------------------------------------------------------------------- selftest
def build_fixture_models(cfg: dict, paths: Paths) -> None:
    """Hand-made stand-in "models" so the measurement half can be tested without PyTorch."""
    from .common import rect_hw
    from .fixtures import make_fake_detector

    main = int(cfg["export"]["main_imgsz"])
    sizes = [main] + [int(s) for s in cfg["export"].get("sweep_imgsz") or []]
    spec = {  # variant: (noise fp32, noise int8, extra convs)
        "teacher": (0.00, 0.06, 6),
        "base": (0.10, 0.24, 2),
        "kd": (0.08, 0.18, 2),
        "sokd": (0.06, 0.11, 2),
    }
    index, seed = {}, 0
    for variant, (n32, n8, heavy) in spec.items():
        for s in sizes:
            for prec, noise, extra in (("fp32", n32, heavy), ("int8", n8, max(heavy - 2, 0))):
                seed += 1
                key = model_key(variant, prec, s)
                hw = rect_hw(s, cfg["export"].get("rect", True))
                p = make_fake_detector(paths.models / f"{key}.onnx", hw, noise=noise, seed=seed, heavy=extra, sidecar={"variant": variant, "precision": prec})
                index[key] = {"path": str(p), "variant": variant, "precision": prec, "imgsz": s, "hw": list(hw), "fixture": True}
    for variant, noise in (("base_qat", 0.15), ("sokd_qat", 0.08)):
        seed += 1
        key = model_key(variant, "int8", main)
        hw = rect_hw(main, cfg["export"].get("rect", True))
        p = make_fake_detector(paths.models / f"{key}.onnx", hw, noise=noise, seed=seed, sidecar={"variant": variant, "precision": "int8"})
        index[key] = {"path": str(p), "variant": variant, "precision": "int8", "imgsz": main, "hw": list(hw), "fixture": True}
    save_json(index, paths.models_index)

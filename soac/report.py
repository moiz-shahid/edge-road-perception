"""Build report/index.html from the result files: tables, three figures, findings stated as numbers.

Nothing here is hard-coded: every sentence and cell is computed from results/*.json of this run.
Accuracy values are AP x 100. Colours encode precision everywhere (FP32 blue, INT8-PTQ orange,
INT8-QAT aqua) and are a colour-blind-validated order; text is never coloured.
"""
from __future__ import annotations

import base64
import html
import time
from pathlib import Path

from .common import Paths, load_gt, load_json, load_models, log, sysinfo
from .pipeline import model_key

C_FP32, C_PTQ, C_QAT = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
VARIANT_NAMES = {"teacher": "Teacher", "base": "Baseline", "kd": "KD (uniform)", "fgkd": "KD (foreground)", "sokd": "SO-KD (ours)", "base_qat": "Baseline + QAT", "sokd_qat": "SO-KD + QAT"}
VARIANT_ORDER = list(VARIANT_NAMES)


def _vname(v):
    return VARIANT_NAMES.get(v, v)


def _pname(m):
    if m["precision"] == "fp32":
        return "FP32"
    return "INT8 (QAT)" if m["variant"].endswith("_qat") else "INT8 (PTQ)"


def _color(m):
    return C_FP32 if m["precision"] == "fp32" else (C_QAT if m["variant"].endswith("_qat") else C_PTQ)


def _label(m, with_size=False):
    s = f"{_vname(m['variant'])} · {_pname(m)}"
    return s + f" · {m['imgsz']}" if with_size else s


def _f(v, digits=1, scale=100.0):
    return "–" if v is None else f"{v * scale:.{digits}f}"


def _d(v, digits=1):
    return "–" if v is None else f"{v * 100:+.{digits}f}"


def _ci(d):
    if not d or d.get("lo") is None:
        return ""
    return f" [{d['lo'] * 100:+.1f}, {d['hi'] * 100:+.1f}]"


def _sort_key(item):
    k, m = item
    v = m["variant"]
    return (VARIANT_ORDER.index(v) if v in VARIANT_ORDER else 99, m["precision"] != "fp32", m["imgsz"])


# ------------------------------------------------------------------------------------------- figures
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#cfcfcf",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )
    return plt


def fig_size_breakdown(models, evals, main, out):
    """Small multiples: AP by object size, FP32 next to INT8, one panel per student."""
    plt = _mpl()
    fams = [v for v in ("base", "kd", "fgkd", "sokd") if model_key(v, "fp32", main) in evals and model_key(v, "int8", main) in evals]
    if not fams:
        return None
    sizes = [("AP_small", "small\n< 32² px"), ("AP_medium", "medium"), ("AP_large", "large\n> 96² px")]
    vals = {v: [((evals[model_key(v, "fp32", main)]["all"].get(k) or 0) * 100, (evals[model_key(v, "int8", main)]["all"].get(k) or 0) * 100) for k, _ in sizes] for v in fams}
    top = max(max(max(p) for p in ps) for ps in vals.values()) or 1.0
    fig, axes = plt.subplots(1, len(fams), figsize=(3.5 * len(fams) + 0.6, 3.6), sharey=True, squeeze=False)
    for ax, v in zip(axes[0], fams):
        for i, (va, vb) in enumerate(vals[v]):
            ha = ax.bar(i - 0.2, va, 0.4, color=C_FP32, edgecolor="white", linewidth=2)
            hb = ax.bar(i + 0.2, vb, 0.4, color=C_PTQ, edgecolor="white", linewidth=2)
            ax.text(i - 0.2, va + top * 0.01, f"{va:.1f}", ha="center", va="bottom", fontsize=8.5)
            ax.text(i + 0.2, vb + top * 0.01, f"{vb:.1f}", ha="center", va="bottom", fontsize=8.5)
            if va > 0:
                ax.text(i, max(va, vb) + top * 0.09, f"{(vb - va) / va * 100:+.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(sizes)), [s[1] for s in sizes])
        ax.set_title(_vname(v), fontsize=10.5, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, top * 1.24)
    axes[0][0].set_ylabel("AP × 100 (IoU 0.50:0.95)")
    fig.legend([ha, hb], ["FP32", "INT8 (PTQ)"], loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 1.08))
    fig.suptitle("What INT8 costs, by object size (bold: relative change from FP32)", x=0.01, y=1.07, ha="left", fontsize=11.5)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_small_ap(models, evals, main, out):
    """Small-object AP of every variant at the main resolution, with bootstrap intervals when present."""
    plt = _mpl()
    items = sorted(((k, m) for k, m in models.items() if m["imgsz"] == main and k in evals and m["variant"] != "teacher"), key=_sort_key)
    if not items:
        return None
    fig, ax = plt.subplots(figsize=(max(6.5, 0.95 * len(items) + 2), 3.8))
    seen = set()
    for i, (k, m) in enumerate(items):
        v = (evals[k]["all"].get("AP_small") or 0) * 100
        lab = _pname(m) if _pname(m) not in seen else None
        seen.add(_pname(m))
        ax.bar(i, v, 0.62, color=_color(m), edgecolor="white", linewidth=2, label=lab)
        ci = (evals[k].get("ci") or {}).get("AP_small")
        top = v
        if ci and ci.get("lo") is not None:
            ax.plot([i, i], [ci["lo"] * 100, ci["hi"] * 100], color=INK, linewidth=1.2)
            top = max(v, ci["hi"] * 100)
        ax.annotate(f"{v:.1f}", (i, top), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(items)), [_vname(m["variant"]).replace(" (", "\n(").replace(" + ", "\n+ ") + ("\nFP32" if m["precision"] == "fp32" else "\nINT8") for _, m in items], fontsize=8.5)
    ax.set_ylabel("small-object AP × 100")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax.set_title(f"Small-object AP at {main} px (thin line: 95% bootstrap interval over images)", loc="left", fontsize=11.5)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_tradeoff(models, prof_name, prof, out):
    """Accuracy against latency for one device profile, with the Pareto front and the budget."""
    plt = _mpl()
    cands = prof["candidates"]
    if not cands:
        return None
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    present = set()
    for c in cands:
        m = models[c["key"]]
        present.add(_pname(m))
        ax.scatter(c["latency_ms"], c["objective"] * 100, s=62, color=_color(m), edgecolor="white", linewidth=1.5, zorder=3)
    front = sorted((c for c in cands if c["pareto"]), key=lambda c: c["latency_ms"])
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, color=col, label=name) for name, col in (("FP32", C_FP32), ("INT8 (PTQ)", C_PTQ), ("INT8 (QAT)", C_QAT)) if name in present]
    if len(front) > 1:
        ax.step([c["latency_ms"] for c in front], [c["objective"] * 100 for c in front], where="post", color="#9a9a9a", linewidth=1.4, zorder=2)
        handles.append(Line2D([], [], color="#9a9a9a", linewidth=1.4, label="Pareto front"))
    rec = prof.get("recommended")
    labelled = sorted((c for c in cands if c["pareto"] or c["key"] == rec), key=lambda c: c["latency_ms"])
    for n, c in enumerate(labelled):
        m = models[c["key"]]
        txt = f"{_vname(m['variant'])} {m['precision'].upper()} {m['imgsz']}"
        if c["key"] == rec:
            ax.scatter(c["latency_ms"], c["objective"] * 100, s=210, facecolor="none", edgecolor=INK, linewidth=1.6, zorder=4)
            handles.append(Line2D([], [], marker="o", linestyle="", markersize=12, markerfacecolor="none", markeredgecolor=INK, label="recommended"))
        ax.annotate(txt, (c["latency_ms"], c["objective"] * 100), xytext=(9, -13 if n % 2 else 7), textcoords="offset points", fontsize=8.5, fontweight="bold" if c["key"] == rec else "normal", zorder=5)
    ax.set_xlim(left=0)
    ax.margins(y=0.12)
    if prof.get("budget_ms"):
        ax.axvline(prof["budget_ms"], color=INK, linewidth=1.1, zorder=1)
        handles.append(Line2D([], [], color=INK, linewidth=1.1, label=f"budget {prof['budget_ms']:.1f} ms"))
    ax.set_xlabel(f"{prof['latency_stat']} latency on this profile (ms)")
    ax.set_ylabel(f"{prof['objective']} × 100")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax.set_title(f"{prof_name}: {prof['label']}", loc="left", fontsize=11.5)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_qualitative(models, evals, gt, main, out, n_images=3):
    """The same validation frames through FP32 baseline, INT8 baseline and INT8 SO-KD."""
    import cv2
    import numpy as np

    from .demo import compose, render_panel
    from .ortrun import OrtDetector

    keys = [k for k in (model_key("base", "fp32", main), model_key("base", "int8", main), model_key("sokd", "int8", main)) if k in models]
    if len(keys) < 2:
        return None
    dets = [OrtDetector(models[k]["path"]) for k in keys]

    def n_small(im):
        b = np.asarray(im["boxes"], dtype=np.float32).reshape(-1, 4)
        return int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) < 32**2).sum())

    limit = min(len(gt["images"]), 300)
    picks = sorted(gt["images"][:limit], key=n_small, reverse=True)[:n_images]
    rows = []
    for im in picks:
        frame = cv2.imread(im["file"], cv2.IMREAD_COLOR)
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        panels = [render_panel(frame, d(rgb, conf=0.25)[0], d.names, _label(models[k]), f"{models[k]['hw'][0]}x{models[k]['hw'][1]} input", None, 560) for k, d in zip(keys, dets)]
        rows.append(compose(panels))
    if not rows:
        return None
    w = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]) if r.shape[1] < w else r for r in rows]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


# ---------------------------------------------------------------------------------------------- html
CSS = """
body{font:15px/1.5 -apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#191919;max-width:1180px;margin:28px auto;padding:0 22px}
h1{font-size:25px;margin:0 0 4px} h2{font-size:19px;margin:34px 0 8px;border-bottom:1px solid #e6e6e6;padding-bottom:5px}
p.sub{color:#666;margin:0 0 14px} table{border-collapse:collapse;margin:8px 0 6px;font-size:13.5px}
th,td{padding:5px 10px;border-bottom:1px solid #ececec;text-align:right;white-space:nowrap} th{color:#666;font-weight:600}
td.l,th.l{text-align:left} tr.rec td{background:#eef5fe;font-weight:600} .note{color:#666;font-size:13px;max-width:900px}
.warn{border:2px solid #dc3c3d;background:#fdf1f1;padding:10px 14px;border-radius:6px;margin:12px 0;font-weight:600}
.info{border:1px solid #cfcfcf;background:#f7f7f7;padding:10px 14px;border-radius:6px;margin:12px 0}
img{max-width:100%;margin:8px 0} li{margin:5px 0} .dot{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:6px}
.scroll{overflow-x:auto}
"""


def _table(head, rows, left=1, rec_rows=()):
    h = "".join(f"<th class='{'l' if i < left else ''}'>{html.escape(str(c))}</th>" for i, c in enumerate(head))
    body = ""
    for r_i, r in enumerate(rows):
        cells = "".join(f"<td class='{'l' if i < left else ''}'>{c}</td>" for i, c in enumerate(r))
        body += f"<tr class='{'rec' if r_i in rec_rows else ''}'>{cells}</tr>"
    return f"<div class='scroll'><table><tr>{h}</tr>{body}</table></div>"


def _img(path):
    if not path or not Path(path).exists():
        return ""
    mime = "jpeg" if str(path).lower().endswith((".jpg", ".jpeg")) else "png"
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f"<img src='data:image/{mime};base64,{data}' alt='figure'>"


def _dot(m):
    return f"<span class='dot' style='background:{_color(m)}'></span>"


def findings(models, evals, pairs, codesign, main) -> list:
    """Plain statements of what this run measured. No adjectives, no claims beyond the numbers."""
    out = []

    def pair(a, b):
        return (pairs.get(f"{a}|{b}") or {}).get("diff") or {}

    def sentence(a, b, what):
        if a not in evals or b not in evals:
            return None
        ea, eb = evals[a]["all"], evals[b]["all"]
        d = pair(a, b)
        parts = []
        for key, name in (("mAP", "overall mAP"), ("AP_small", "small-object AP"), ("AP_large", "large-object AP")):
            va, vb = ea.get(key), eb.get(key)
            if va is None or vb is None:
                continue
            rel = f", {(vb - va) / va * 100:+.0f}% relative" if va > 0 else ""
            ci = d.get(key)
            txt = f"{name} {va * 100:.1f} → {vb * 100:.1f} ({(vb - va) * 100:+.1f} points{rel})"
            if ci and ci.get("lo") is not None:
                txt += f"; 95% interval of the difference {_ci(ci).strip()}"
                if ci["lo"] <= 0 <= ci["hi"]:
                    txt += " <b>includes zero</b>"
            parts.append(txt)
        return f"<b>{what}</b> " + "; ".join(parts) + "." if parts else None

    k = lambda v, p: model_key(v, p, main)  # noqa: E731
    for a, b, what in (
        (k("base", "fp32"), k("base", "int8"), "INT8 post-training quantization of the baseline:"),
        (k("base", "int8"), k("kd", "int8"), "Uniform distillation, measured after INT8 (vs baseline INT8):"),
        (k("base", "int8"), k("sokd", "int8"), "Small-object-aware distillation, measured after INT8 (vs baseline INT8):"),
        (k("kd", "int8"), k("sokd", "int8"), "Size-aware vs uniform distillation, both after INT8:"),
        (k("base", "int8"), k("base_qat", "int8"), "QAT instead of PTQ on the baseline:"),
        (k("sokd", "int8"), k("sokd_qat", "int8"), "QAT with distillation instead of PTQ on the SO-KD student:"),
    ):
        s = sentence(a, b, what)
        if s:
            out.append(s)
    for pname, prof in (codesign or {}).items():
        if prof.get("recommended"):
            m = models[prof["recommended"]]
            c = next(c for c in prof["candidates"] if c["key"] == prof["recommended"])
            ok = "" if prof["recommended_within_budget"] else " <b>(over budget: nothing met it)</b>"
            out.append(f"<b>Profile {pname}</b> (budget {html.escape(prof['budget_text'])}): recommended {_label(m, True)}{ok}, {prof['objective']} {c['objective'] * 100:.1f}, {prof['latency_stat']} {c['latency_ms']:.1f} ms, {c['size_mb']:.1f} MB.")
    return out


def build(cfg: dict, paths: Paths) -> Path:
    models = load_models(paths)
    evals = load_json(paths.results / "eval.json", {})
    pairs = load_json(paths.results / "pairs.json", {})
    bench = load_json(paths.results / "bench.json", {})
    codesign = load_json(paths.results / "codesign.json", {})
    weights = load_json(paths.weights_index, {})
    stats = load_json(paths.data / "stats.json", {})
    status = load_json(paths.status, [])
    gt = load_gt(paths, {"images": [], "classes": cfg["classes"]})
    main = int(cfg["export"]["main_imgsz"])
    classes = cfg["classes"]
    info = sysinfo()
    fixture = bool(cfg.get("fixture")) or any(m.get("fixture") for m in models.values())
    synthetic = cfg["data"]["source"] == "synthetic"
    P = []

    P.append("<h1>Small-Object-Aware Model Compression for Road Perception</h1>")
    P.append(f"<p class='sub'>Run “{html.escape(cfg['name'])}” · generated {time.strftime('%Y-%m-%d %H:%M')} · every number below was measured by this run on this machine</p>")
    if fixture:
        P.append("<div class='warn'>SELF-TEST: the “models” in this report are hand-made fixtures, not trained networks. The numbers only show that the measurement code runs. Do not present them.</div>")
    elif synthetic:
        P.append("<div class='warn'>PIPELINE CHECK on synthetic coloured shapes, not BDD100K. These numbers say nothing about road perception. Do not present them as results.</div>")
    cores = info.get("logical_cores")
    host = f"<b>{html.escape(str(info.get('cpu')))}</b> ({cores} logical cores, {info.get('ram_gb', '?')} GB RAM, {html.escape(info.get('platform', ''))}) with ONNX Runtime {info.get('onnxruntime')}"
    if cfg.get("on_device"):
        P.append(
            f"<div class='info'><b>Where the speed numbers come from.</b> Latency, FPS and memory were measured <b>on this device</b>: {host}. "
            "Accuracy columns come from the same ONNX files; unless the evaluate stage was re-run here they are the values measured on the training computer.</div>"
        )
    else:
        P.append(
            f"<div class='info'><b>Where the speed numbers come from.</b> Latency, FPS and memory were measured on {host}. "
            "The device profiles limit threads on this host; they are stand-ins, <b>not measurements on a Raspberry Pi or a Jetson</b>. "
            "Accuracy of each ONNX file does not depend on the host. To measure a real board, pack the models with <code>python run.py pack</code> and run the benchmark there (docs/HARDWARE.md).</div>"
        )

    f = findings(models, evals, pairs, codesign, main)
    if f:
        P.append("<h2>What this run measured</h2><ul>" + "".join(f"<li>{x}</li>" for x in f) + "</ul>")
        n_eval = next((e.get("n_images") for e in evals.values()), None)
        P.append(f"<p class='note'>AP values are ×100. Intervals are 95% paired bootstrap intervals over the {n_eval} evaluation images: they cover which images were sampled, not run-to-run training variance (one seed per variant). A difference whose interval includes zero should be reported as “no measurable difference”.</p>")

    # ---- accuracy
    rows_m = sorted(((k, m) for k, m in models.items() if m["imgsz"] == main and k in evals), key=_sort_key)
    if rows_m:
        P.append(f"<h2>Accuracy at {main} px</h2>")
        head = ["model", "mAP", "AP50", "AP small", "AP medium", "AP large"] + [f"AP {c}" for c in classes] + ["small recall: sign", "small recall: light"]
        rows = []
        for k, m in rows_m:
            a = evals[k]["all"]
            per = a["per_class"]
            ci = (evals[k].get("ci") or {}).get("AP_small")
            small = _f(a.get("AP_small")) + (f" <span class='note'>[{ci['lo'] * 100:.1f}, {ci['hi'] * 100:.1f}]</span>" if ci and ci.get("lo") is not None else "")
            rows.append([_dot(m) + _label(m), _f(a["mAP"]), _f(a["AP50"]), small, _f(a.get("AP_medium")), _f(a.get("AP_large"))] + [_f(per[c]["AP"]) for c in classes if c in per] + [_f((per.get("traffic sign") or {}).get("recall_small"), 0), _f((per.get("traffic light") or {}).get("recall_small"), 0)])
        P.append(_table(head, rows))
        P.append("<p class='note'>COCO protocol (IoU 0.50:0.95, 101-point AP, top 100 detections per class) computed by soac/evaluate.py on the ONNX files. Object size follows COCO on original 1280×720 pixels: small &lt; 32², medium &lt; 96², large above. “Small recall” is the share of small ground-truth objects found at confidence ≥ 0.25 and IoU ≥ 0.5 (in %).</p>")
        P.append(_img(fig_size_breakdown(models, evals, main, paths.report / "fig_size_breakdown.png")))
        P.append(_img(fig_small_ap(models, evals, main, paths.report / "fig_small_ap.png")))

    if pairs:
        P.append("<h2>Paired comparisons</h2>")
        rows = []
        for p in pairs.values():
            d = p["diff"]
            rows.append([html.escape(p["question"])] + [_d(d[k]["delta"]) + f"<span class='note'>{_ci(d[k])}</span>" for k in ("mAP", "AP_small", "AP50_small", "AP50_small/traffic sign", "AP50_small/traffic light") if k in d])
        P.append(_table(["question (second model − first model)", "Δ mAP", "Δ AP small", "Δ AP50 small", "Δ AP50 small: sign", "Δ AP50 small: light"], rows))
        P.append("<p class='note'>Points of AP ×100, with the 95% paired bootstrap interval in brackets.</p>")

    # ---- day / night
    if rows_m and any(evals[k].get("night", {}).get("n_images") for k, _ in rows_m):
        P.append("<h2>Day and night</h2>")
        rows = [[_dot(m) + _label(m), _f(evals[k]["daytime"]["mAP"]), _f(evals[k]["night"]["mAP"]), _f(evals[k]["daytime"].get("AP_small")), _f(evals[k]["night"].get("AP_small"))] for k, m in rows_m]
        n_d, n_n = evals[rows_m[0][0]]["daytime"]["n_images"], evals[rows_m[0][0]]["night"]["n_images"]
        P.append(_table(["model", f"mAP day (n={n_d})", f"mAP night (n={n_n})", "AP small day", "AP small night"], rows))

    # ---- device profiles
    for pname, prof in codesign.items():
        P.append(f"<h2>Device profile “{html.escape(pname)}”: {html.escape(prof['label'])}</h2>")
        b = bench.get(pname, {})
        any_b = next(iter(b.values()), {})
        capped = f" <b>This host has only {any_b.get('host_cores')} cores, so the profile ran with {any_b.get('threads')} threads instead of {any_b.get('threads_requested')}.</b>" if any_b.get("threads_capped") else ""
        n_pass = int(any_b.get("passes") or 1)
        n_unstable = sum(1 for r in b.values() if r.get("unstable"))
        passes_txt = "" if n_pass == 1 else f"; each model was timed in {n_pass} separate rounds and the round with the lowest end-to-end median is shown" + (f" ({n_unstable} model(s) had no two rounds within 15 % of each other and are less certain)" if n_unstable else "")
        P.append(f"<p class='note'>Provider {html.escape(str(any_b.get('provider')))}, {any_b.get('threads') or 'default'} threads, batch 1, {any_b.get('runs')} timed runs after warm-up{passes_txt}.{capped} Budget: {html.escape(prof['budget_text'])}, applied to {prof['latency_stat']} latency. Objective: {prof['objective']}.</p>")
        rows, rec_rows = [], []
        energy = any(b.get(c["key"], {}).get("energy_mj_per_frame") is not None for c in prof["candidates"])
        for i, c in enumerate(prof["candidates"]):
            m, r = models[c["key"]], b[c["key"]]
            if c["key"] == prof.get("recommended"):
                rec_rows.append(i)
            row = [_dot(m) + _label(m, True), f"{m['hw'][0]}×{m['hw'][1]}", f"{r['size_mb']:.1f}", f"{r['infer']['median']:.1f}", f"{r['e2e']['median']:.1f}", f"{r['e2e']['p95']:.1f}", f"{r['fps_e2e']:.1f}", "–" if r.get("peak_rss_mb") is None else f"{r['peak_rss_mb']:.0f}"]
            if energy:
                row.append("–" if r.get("energy_mj_per_frame") is None else f"{r['energy_mj_per_frame']:.0f}")
            row += [_f(c["mAP"]), _f(c["AP_small"]), "yes" if c["feasible"] else "no", "●" if c["pareto"] else ""]
            rows.append(row)
        head = ["model", "input", "MB", "infer ms", "end-to-end ms", "p95 ms", "FPS", "peak RAM MB"] + (["mJ/frame"] if energy else []) + ["mAP", "AP small", "in budget", "Pareto"]
        P.append(_table(head, rows, rec_rows=rec_rows))
        P.append(f"<p class='note'>Highlighted row: recommended model ({html.escape(prof['reason'])}). “infer” is the network forward pass; “end-to-end” adds letterboxing, decoding and NMS (image decoding excluded). Peak RAM is the whole Python process." + (" Energy is CPU package energy from RAPL counters, idle power included." if energy else " Energy per frame was not measurable on this host (no readable RAPL counters).") + "</p>")
        P.append(_img(fig_tradeoff(models, pname, prof, paths.report / f"fig_tradeoff_{pname}.png")))

    # ---- qualitative
    if not fixture:
        try:
            q = fig_qualitative(models, evals, gt, main, paths.report / "fig_qualitative.jpg")
            if q:
                P.append("<h2>Same frames, three models</h2><p class='note'>Validation frames with the most small objects, confidence ≥ 0.25. Small objects are drawn with a white ring; the strip under each frame magnifies the smallest detections.</p>" + _img(q))
        except Exception as ex:
            log.warning(f"report: qualitative figure skipped: {ex}")

    # ---- dataset, sanity, environment, log
    if stats.get("train"):
        P.append("<h2>Data</h2>")
        rows = []
        for split in ("train", "val"):
            for c, d in stats[split]["objects"].items():
                tot = sum(d.values()) or 1
                rows.append([split, c, d["small"], d["medium"], d["large"], f"{d['small'] / tot * 100:.0f}%"])
        P.append(_table(["split", "class", "small", "medium", "large", "share small"], rows, left=2))
        P.append(f"<p class='note'>{stats['train']['images']} training and {stats['val']['images']} validation images (source: {html.escape(cfg['data']['source'])}); {stats.get('calib_images')} calibration images taken from the training subset. Time of day in validation: {html.escape(str(stats['val'].get('timeofday')))}.</p>")
    if weights:
        P.append("<h2>Training runs and evaluator cross-check</h2>")
        rows = []
        for v in sorted(weights, key=lambda x: VARIANT_ORDER.index(x) if x in VARIANT_ORDER else 99):
            w = weights[v]
            um = w.get("ultralytics_val") or {}
            ours = evals.get(model_key(v, "fp32", main), {}).get("all", {})
            rows.append([_vname(v), html.escape(str(w.get("init", ""))), w.get("epochs", "–"), "–" if w.get("minutes") is None else f"{w['minutes']:.0f}", _f(um.get("metrics/mAP50-95(B)")), _f(um.get("metrics/mAP50(B)")), _f(ours.get("mAP")), _f(ours.get("AP50"))])
        P.append(_table(["variant", "initialised from", "epochs", "minutes", "Ultralytics val mAP", "Ultralytics val AP50", "our ONNX FP32 mAP", "our ONNX FP32 AP50"], rows))
        P.append("<p class='note'>The two pairs of columns should be close but not identical: Ultralytics validates the PyTorch checkpoint on the whole validation subset with its own AP integration; ours evaluates the exported ONNX file on the evaluation images with the COCO protocol. QAT rows show the FP32 accuracy of the quantization-aware weights.</p>")
    P.append("<h2>Environment</h2>" + _table(["item", "value"], [[html.escape(str(k)), html.escape(str(v))] for k, v in info.items()], left=2))
    failed = [s for s in status if not s["ok"]]
    if failed:
        P.append("<h2>Items that failed in this run</h2>" + _table(["stage", "item", "last lines of the error"], [[s["stage"], html.escape(s["item"]), "<pre style='text-align:left;white-space:pre-wrap;margin:0'>" + html.escape(s["detail"][-600:]) + "</pre>"] for s in failed], left=3))
    out = paths.report / "index.html"
    out.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>SOAC report - {html.escape(cfg['name'])}</title><style>{CSS}</style></head><body>" + "\n".join(x for x in P if x) + "</body></html>", encoding="utf-8")
    return out

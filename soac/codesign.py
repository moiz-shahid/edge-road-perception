"""Hardware-algorithm co-design: choose, per device profile, the model that fits its latency budget.

The search space is what the pipeline exported: training variant x input resolution x precision.
Every candidate has a measured accuracy (our evaluator) and a measured latency on that profile
(soac.bench). For each profile:

    1. budget      either absolute ({"ms": 100}) or relative to the uncompressed baseline on the same
                   profile ({"relative_to_baseline": 0.6} = "must take at most 60% of the baseline's time").
                   Relative budgets keep the exercise meaningful on any host; on a real board use ms.
    2. feasible    candidates whose 95th-percentile end-to-end latency is within the budget
    3. recommend   the feasible candidate with the best objective (default: small-object AP),
                   ties broken by overall mAP, then by lower latency
    4. Pareto set  candidates not beaten on both latency and the objective (drawn in the report)

If nothing is feasible the fastest candidate is reported and flagged as over budget.
"""
from __future__ import annotations

OBJECTIVES = ("AP_small", "sign_light_AP", "mAP")


def objective_value(metrics: dict, objective: str):
    """Pull the objective out of an evaluation summary."""
    if objective == "sign_light_AP":
        per = metrics.get("per_class", {})
        vals = [per[c]["AP"] for c in ("traffic sign", "traffic light") if c in per and per[c].get("AP") is not None]
        return sum(vals) / len(vals) if vals else None
    return metrics.get(objective)


def pareto_front(points: list) -> set:
    """points: [(key, latency, score)]. Returns keys that are not dominated (lower latency, higher score)."""
    front = set()
    best = float("-inf")
    for key, _lat, score in sorted(points, key=lambda p: (p[1], -p[2])):
        if score > best:
            front.add(key)
            best = score
    return front


def resolve_budget(profile: dict, bench: dict, baseline_key: str | None, stat: str = "p95"):
    """Return (budget_ms, description)."""
    b = profile.get("budget") or {}
    if b.get("ms"):
        return float(b["ms"]), f"{float(b['ms']):.1f} ms (absolute)"
    rel = b.get("relative_to_baseline")
    if rel and baseline_key and baseline_key in bench:
        base = bench[baseline_key]["e2e"][stat]
        return float(rel) * base, f"{float(rel):.2f} x baseline {baseline_key} ({base:.1f} ms) = {float(rel) * base:.1f} ms"
    return None, "no budget (baseline not measured)"


def codesign_profile(profile: dict, models: dict, evals: dict, bench: dict, baseline_key: str | None, objective: str = "AP_small", stat: str = "p95") -> dict:
    budget, budget_text = resolve_budget(profile, bench, baseline_key, stat)
    cands = []
    for key, m in models.items():
        if key not in evals or key not in bench:
            continue
        metrics = evals[key]["all"]
        obj = objective_value(metrics, objective)
        if obj is None:
            continue
        lat = bench[key]["e2e"][stat]
        cands.append(
            {
                "key": key,
                "variant": m["variant"],
                "precision": m["precision"],
                "imgsz": m["imgsz"],
                "objective": obj,
                "mAP": metrics.get("mAP"),
                "AP_small": metrics.get("AP_small"),
                "latency_ms": lat,
                "latency_median_ms": bench[key]["e2e"]["median"],
                "fps": bench[key]["fps_e2e"],
                "size_mb": bench[key]["size_mb"],
                "peak_rss_mb": bench[key].get("peak_rss_mb"),
                "feasible": budget is None or lat <= budget,
            }
        )
    front = pareto_front([(c["key"], c["latency_ms"], c["objective"]) for c in cands])
    for c in cands:
        c["pareto"] = c["key"] in front
    cands.sort(key=lambda c: c["latency_ms"])
    feasible = [c for c in cands if c["feasible"]]
    rec, reason = None, "no candidates were both evaluated and benchmarked"
    if feasible:
        rec = max(feasible, key=lambda c: (c["objective"], c["mAP"] or 0.0, -c["latency_ms"]))
        reason = f"best {objective} among {len(feasible)} of {len(cands)} candidates within the budget"
    elif cands:
        rec = cands[0]
        reason = "NO candidate meets the budget; showing the fastest one (over budget)"
    return {
        "label": profile.get("label", ""),
        "provider": profile.get("provider", "cpu"),
        "threads": profile.get("threads"),
        "objective": objective,
        "latency_stat": f"end-to-end {stat}",
        "budget_ms": budget,
        "budget_text": budget_text,
        "baseline_key": baseline_key,
        "recommended": rec["key"] if rec else None,
        "recommended_within_budget": bool(feasible),
        "reason": reason,
        "candidates": cands,
    }

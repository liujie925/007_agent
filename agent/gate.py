"""Deterministic gates: correctness comparison and performance evaluation.

These functions never call an LLM; the agent cannot bypass them.
"""

from __future__ import annotations

from typing import Any

GUARDRAIL_METRICS = ("peak_gpu_used_mib", "peak_host_rss_mib")


def normalize_text(s: str) -> str:
    return " ".join((s or "").strip().split())


def summarize(values: list[float]) -> dict:
    vals = sorted(float(v) for v in values)
    if not vals:
        return {"n": 0, "median": None, "min": None, "max": None, "spread_pct": None}
    n = len(vals)
    med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
    spread = (vals[-1] - vals[0]) / med * 100.0 if med else 0.0
    return {
        "n": n,
        "median": round(med, 4),
        "min": round(vals[0], 4),
        "max": round(vals[-1], 4),
        "spread_pct": round(spread, 2),
    }


def evaluate_correctness(golden: dict[str, str], candidate: dict[str, str], min_match: float = 1.0) -> dict:
    items = []
    matched = 0
    for pid, g in golden.items():
        c = candidate.get(pid)
        ok = c is not None and normalize_text(c) == normalize_text(g)
        matched += int(ok)
        items.append(
            {
                "id": pid,
                "matched": ok,
                "golden": (g or "")[:200],
                "candidate": (c or "")[:200],
            }
        )
    total = len(golden)
    rate = matched / total if total else 0.0
    return {
        "pass": total > 0 and rate >= min_match - 1e-9,
        "match_rate": round(rate, 4),
        "matched": matched,
        "total": total,
        "items": items,
    }


def aggregate_bench(runs_by_profile: dict[str, list[dict]]) -> dict[str, dict]:
    """Turn raw per-run metric dicts into per-profile statistics."""
    out: dict[str, dict] = {}
    for pname, runs in runs_by_profile.items():
        keys: set[str] = set()
        for r in runs:
            keys.update(r.keys())
        metrics: dict[str, dict] = {}
        for k in sorted(keys):
            vals = [r[k] for r in runs if isinstance(r.get(k), (int, float))]
            if vals:
                metrics[k] = summarize(vals)
        out[pname] = {"runs": runs, "metrics": metrics}
    return out


def evaluate_bench(
    candidate: dict[str, dict],
    reference: dict[str, dict],
    profiles: dict,
    gates: dict,
    primary_profile: str,
) -> dict:
    """Compare candidate stats against reference (best) stats.

    Lower metric values are better (total_time_ms). Verdict is one of:
    improved | improved_non_primary | neutral | regressed
    """
    metric = str(gates.get("metric", "total_time_ms"))
    min_imp = float(gates.get("min_improve_pct", 3.0))
    max_reg = float(gates.get("max_regress_pct", 2.0))

    details: dict[str, dict] = {}
    regressions: list[str] = []
    improvements: list[str] = []

    for pname in profiles:
        cand = candidate.get(pname)
        ref = reference.get(pname)
        if not cand or not ref:
            details[pname] = {"status": "missing"}
            continue
        cm = cand["metrics"].get(metric)
        rm = ref["metrics"].get(metric)
        entry: dict[str, Any] = {"metric": metric}
        if cm and rm and rm.get("median"):
            delta = (cm["median"] - rm["median"]) / rm["median"] * 100.0
            entry.update(
                {
                    "candidate_median": cm["median"],
                    "reference_median": rm["median"],
                    "delta_pct": round(delta, 2),
                    "candidate_spread_pct": cm.get("spread_pct"),
                }
            )
            if delta <= -min_imp:
                entry["status"] = "improved"
                improvements.append(pname)
            elif delta >= max_reg:
                entry["status"] = "regressed"
                regressions.append(f"{pname}:{metric}")
            else:
                entry["status"] = "neutral"
        else:
            entry["status"] = "missing"
        for gm in GUARDRAIL_METRICS:
            cg = cand["metrics"].get(gm)
            rg = ref["metrics"].get(gm)
            if cg and rg and rg.get("median"):
                gd = (cg["median"] - rg["median"]) / rg["median"] * 100.0
                entry[f"{gm}_delta_pct"] = round(gd, 2)
                if gd >= max_reg:
                    regressions.append(f"{pname}:{gm}")
        details[pname] = entry

    if regressions:
        verdict = "regressed"
    elif primary_profile in improvements:
        verdict = "improved"
    elif improvements:
        verdict = "improved_non_primary"
    else:
        verdict = "neutral"

    return {
        "verdict": verdict,
        "primary_profile": primary_profile,
        "metric": metric,
        "profiles": details,
        "regressions": regressions,
        "improvements": improvements,
    }

"""Parse Nsight Compute (ncu) CSV output into a compact per-kernel metric summary."""

from __future__ import annotations

import csv
import io
import statistics

# ncu metric name -> short readable key
NCU_METRIC_KEYS = {
    "gpu__time_duration.sum": "duration",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_throughput_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct",
    "lts__t_sector_hit_rate.pct": "l2_hit_rate_pct",
    "dram__bytes.sum": "dram_bytes",
}

DEFAULT_NCU_METRICS = list(NCU_METRIC_KEYS)


def _to_float(raw: str):
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "")
    if not s or s.lower() in ("n/a", "nan", "none", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_ncu_csv(text: str) -> dict:
    """Parse `ncu --csv` stdout. Returns per-kernel aggregated metrics + overall means."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    header_idx = None
    header: list[str] = []
    for i, ln in enumerate(lines):
        if '"Kernel Name"' in ln and '"Metric Name"' in ln:
            header_idx = i
            header = next(csv.reader(io.StringIO(ln)))
            break
    if header_idx is None:
        return {"available": False, "reason": "no ncu CSV header found", "kernels": []}

    col = {name.strip(): idx for idx, name in enumerate(header)}

    def get(row: list[str], name: str) -> str:
        idx = col.get(name)
        if idx is None or idx >= len(row):
            return ""
        return row[idx]

    per_kernel: dict[str, dict] = {}
    seen_ids: dict[str, set[str]] = {}
    for ln in lines[header_idx + 1 :]:
        if not ln.startswith('"'):
            continue
        try:
            row = next(csv.reader(io.StringIO(ln)))
        except csv.Error:
            continue
        if len(row) < 4:
            continue
        kernel = get(row, "Kernel Name").strip()
        metric = get(row, "Metric Name").strip()
        unit = get(row, "Metric Unit").strip()
        value = _to_float(get(row, "Metric Value"))
        if not kernel or not metric or value is None:
            continue
        key = NCU_METRIC_KEYS.get(metric, metric)
        row_id = get(row, "ID").strip()
        seen_ids.setdefault(kernel, set()).add(row_id)
        entry = per_kernel.setdefault(kernel, {"name": kernel, "metrics": {}, "units": {}})
        entry["metrics"].setdefault(key, []).append(value)
        entry["units"].setdefault(key, unit)

    kernels = []
    overall_acc: dict[str, list[float]] = {}
    for kernel, entry in per_kernel.items():
        agg = {}
        for key, vals in entry["metrics"].items():
            mean_v = statistics.mean(vals)
            agg[key] = round(mean_v, 4)
            overall_acc.setdefault(key, []).extend(vals)
        kernels.append(
            {
                "name": kernel,
                "calls": len(seen_ids.get(kernel, ())) or len(entry["metrics"].get("duration", [])),
                "metrics": agg,
                "units": entry["units"],
            }
        )
    kernels.sort(key=lambda k: -float(k["metrics"].get("duration", 0.0) or 0.0))
    overall = {k: round(statistics.mean(v), 4) for k, v in overall_acc.items() if v}
    return {"available": True, "kernels": kernels[:20], "overall": overall}

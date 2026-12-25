"""Parse Nsight Systems (nsys) outputs into a compact profiling summary.

Inputs:
  * JSON reports produced by `nsys stats -f json -o <base> -r cuda_gpu_kern_sum,
    cuda_api_sum,cuda_gpu_mem_size_sum <report>`:
      <base>_cuda_gpu_kern_sum.json, <base>_cuda_api_sum.json,
      <base>_cuda_gpu_mem_size_sum.json
  * The exported SQLite database (<report>.sqlite) for timeline gap metrics.

All functions are pure/defensive: missing files or missing tables yield
``available: False`` instead of raising.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
from pathlib import Path

SHORT_KERNEL_NS = 10_000  # kernels shorter than 10 us are launch-overhead prone


def _load_json_rows(path: Path) -> list[dict]:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return []
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        return [data]
    return data if isinstance(data, list) else []


def _num(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_kernel_sum(rows: list[dict]) -> dict:
    kernels = []
    total_instances = 0
    total_ns = 0.0
    for r in rows:
        inst = int(_num(r.get("Instances", 0)))
        tot_ns = _num(r.get("Total Time (ns)", 0))
        avg_ns = _num(r.get("Avg (ns)", 0))
        total_instances += inst
        total_ns += tot_ns
        kernels.append(
            {
                "name": str(r.get("Name", "")),
                "instances": inst,
                "total_time_ms": round(tot_ns / 1e6, 3),
                "avg_us": round(avg_ns / 1e3, 2),
                "min_us": round(_num(r.get("Min (ns)", 0)) / 1e3, 2),
                "max_us": round(_num(r.get("Max (ns)", 0)) / 1e3, 2),
                "time_pct": r.get("Time (%)"),
            }
        )
    kernels.sort(key=lambda k: -k["total_time_ms"])
    return {
        "total_instances": total_instances,
        "total_kernel_time_ms": round(total_ns / 1e6, 3),
        "unique_kernels": len(kernels),
        "kernels": kernels,
    }


def parse_api_sum(rows: list[dict]) -> list[dict]:
    apis = []
    for r in rows:
        apis.append(
            {
                "name": str(r.get("Name", "")),
                "calls": int(_num(r.get("Num Calls", 0))),
                "total_time_ms": round(_num(r.get("Total Time (ns)", 0)) / 1e6, 3),
                "avg_us": round(_num(r.get("Avg (ns)", 0)) / 1e3, 2),
            }
        )
    apis.sort(key=lambda a: -a["total_time_ms"])
    return apis


def summarize_api(apis: list[dict]) -> dict:
    sync_breakdown: dict[str, int] = {}
    launch_calls = 0
    memcpy_calls = 0
    blocking_memcpy_calls = 0
    alloc_calls = 0
    for a in apis:
        name = a["name"]
        low = name.lower()
        calls = a["calls"]
        if "launch" in low:
            launch_calls += calls
        if "synchronize" in low or low in ("cudevicesynchronize",):
            sync_breakdown[name] = sync_breakdown.get(name, 0) + calls
        if "memcpy" in low or "memmove" in low:
            memcpy_calls += calls
            if "async" not in low:
                blocking_memcpy_calls += calls
        if "malloc" in low or "free" in low:
            alloc_calls += calls
    return {
        "launch_calls": launch_calls,
        "sync_calls": sum(sync_breakdown.values()),
        "sync_breakdown": sync_breakdown,
        "memcpy_calls": memcpy_calls,
        "blocking_memcpy_calls": blocking_memcpy_calls,
        "mem_alloc_calls": alloc_calls,
        "top_apis": apis[:12],
    }


def parse_mem_size_sum(rows: list[dict]) -> dict:
    ops = []
    buckets = {"htod_mb": 0.0, "dtoh_mb": 0.0, "dtod_mb": 0.0, "memset_count": 0, "memset_mb": 0.0}
    for r in rows:
        op = str(r.get("Operation", ""))
        count = int(_num(r.get("Count", 0)))
        total_mb = _num(r.get("Total (MB)", 0))
        ops.append({"operation": op, "count": count, "total_mb": round(total_mb, 4)})
        low = op.lower().replace("-", " ").replace("_", " ")
        if "memset" in low:
            buckets["memset_count"] += count
            buckets["memset_mb"] += total_mb
        elif "htod" in low or "h to d" in low or "host to device" in low or "h2d" in low:
            buckets["htod_mb"] += total_mb
        elif "dtoh" in low or "d to h" in low or "device to host" in low or "d2h" in low:
            buckets["dtoh_mb"] += total_mb
        elif "dtod" in low or "d to d" in low or "device to device" in low or "d2d" in low:
            buckets["dtod_mb"] += total_mb
    for k in ("htod_mb", "dtoh_mb", "dtod_mb", "memset_mb"):
        buckets[k] = round(buckets[k], 4)
    return {"operations": ops, **buckets}


def _table_names(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}


def _columns(con: sqlite3.Connection, table: str) -> list[str]:
    try:
        return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    except sqlite3.Error:
        return []


def parse_sqlite_timeline(sqlite_path: str | Path | None) -> dict:
    """Derive GPU busy/idle timeline metrics + kernel duration distribution from nsys sqlite."""
    out: dict = {"available": False}
    if not sqlite_path or not Path(sqlite_path).is_file():
        return out
    try:
        con = sqlite3.connect(f"file:{Path(sqlite_path)}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        out["error"] = str(exc)
        return out
    try:
        tables = _table_names(con)
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            cols = _columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
            if {"start", "end"} <= set(cols):
                rows = con.execute(
                    "SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > start ORDER BY start"
                ).fetchall()
                if rows:
                    durations = [e - s for s, e in rows]
                    span = rows[-1][1] - rows[0][0]
                    busy = 0
                    gaps: list[int] = []
                    cur_start, cur_end = rows[0]
                    for s, e in rows[1:]:
                        if s > cur_end:
                            busy += cur_end - cur_start
                            gaps.append(s - cur_end)
                            cur_start, cur_end = s, e
                        else:
                            cur_end = max(cur_end, e)
                    busy += cur_end - cur_start
                    short = sum(1 for d in durations if d < SHORT_KERNEL_NS)
                    out["kernels"] = {
                        "count": len(rows),
                        "span_ms": round(span / 1e6, 3),
                        "busy_ms": round(busy / 1e6, 3),
                        "busy_pct": round(busy / span * 100.0, 2) if span else None,
                        "gap_total_ms": round(sum(gaps) / 1e6, 3),
                        "gap_pct": round(sum(gaps) / span * 100.0, 2) if span else None,
                        "gap_count": len(gaps),
                        "avg_gap_us": round(statistics.mean(gaps) / 1e3, 2) if gaps else 0.0,
                        "median_gap_us": round(statistics.median(gaps) / 1e3, 2) if gaps else 0.0,
                        "max_gap_us": round(max(gaps) / 1e3, 2) if gaps else 0.0,
                        "short_kernels": short,
                        "short_kernel_pct": round(short / len(rows) * 100.0, 2),
                        "avg_kernel_us": round(statistics.mean(durations) / 1e3, 2),
                        "median_kernel_us": round(statistics.median(durations) / 1e3, 2),
                    }
                    out["available"] = True
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            cols = set(_columns(con, "CUPTI_ACTIVITY_KIND_MEMCPY"))
            if {"start", "end", "copyKind", "bytes"} <= cols:
                by_kind: dict[str, dict] = {}
                enum_map: dict[int, str] = {}
                if "ENUM_CUDA_MEMCPY_OPER" in tables:
                    ecols = _columns(con, "ENUM_CUDA_MEMCPY_OPER")
                    label_col = "label" if "label" in ecols else ("name" if "name" in ecols else None)
                    if label_col and "id" in ecols:
                        for row in con.execute(f"SELECT id, {label_col} FROM ENUM_CUDA_MEMCPY_OPER"):
                            enum_map[int(row[0])] = str(row[1])
                for kind, cnt, tot_bytes, tot_time in con.execute(
                    "SELECT copyKind, count(*), sum(bytes), sum(end - start) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind"
                ):
                    label = enum_map.get(int(kind), f"copyKind={kind}") if kind is not None else "copyKind=None"
                    by_kind[label] = {
                        "count": int(cnt),
                        "total_mb": round(_num(tot_bytes) / 1e6, 6),
                        "total_time_ms": round(_num(tot_time) / 1e6, 3),
                    }
                out["memcpy"] = by_kind
                out["available"] = True
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and "StringIds" in tables:
            rows = con.execute(
                "SELECT s.value, count(*), sum(r.end - r.start) "
                "FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON s.id = r.nameId "
                "GROUP BY r.nameId"
            ).fetchall()
            syncs: dict[str, dict] = {}
            for name, cnt, tot in rows:
                lname = str(name or "").lower()
                if "synchronize" in lname:
                    syncs[str(name)] = {"calls": int(cnt), "total_ms": round(_num(tot) / 1e6, 3)}
            out["runtime_sync_calls"] = syncs
            out["available"] = True
    except sqlite3.Error as exc:
        out["error"] = str(exc)
    finally:
        con.close()
    return out


def summarize_nsys(stats_base: str | Path, sqlite_path: str | Path | None = None) -> dict:
    """Build the compact nsys summary from stats JSON files (+ optional sqlite)."""
    base = Path(str(stats_base))
    kern_rows = _load_json_rows(Path(f"{base}_cuda_gpu_kern_sum.json"))
    api_rows = _load_json_rows(Path(f"{base}_cuda_api_sum.json"))
    mem_rows = _load_json_rows(Path(f"{base}_cuda_gpu_mem_size_sum.json"))
    kernel_summary = parse_kernel_sum(kern_rows)
    api_list = parse_api_sum(api_rows)
    api_summary = summarize_api(api_list)
    mem_summary = parse_mem_size_sum(mem_rows)
    timeline = parse_sqlite_timeline(sqlite_path)

    # The stats report rounds MB to 3 decimals; prefer exact byte totals from sqlite when available.
    if isinstance(timeline, dict) and timeline.get("memcpy"):
        for label, info in timeline["memcpy"].items():
            low = str(label).lower().replace("-", " ").replace("_", " ")
            mb = round(float(info.get("total_mb", 0.0) or 0.0), 6)
            if "htod" in low or "h to d" in low:
                mem_summary["htod_mb"] = max(mem_summary.get("htod_mb", 0.0), mb)
            elif "dtoh" in low or "d to h" in low:
                mem_summary["dtoh_mb"] = max(mem_summary.get("dtoh_mb", 0.0), mb)
            elif "dtod" in low or "d to d" in low:
                mem_summary["dtod_mb"] = max(mem_summary.get("dtod_mb", 0.0), mb)

    # Fold timeline duration statistics into kernel summary when available.
    tk = timeline.get("kernels") if isinstance(timeline, dict) else None
    if tk:
        kernel_summary["short_kernels"] = tk["short_kernels"]
        kernel_summary["short_kernel_pct"] = tk["short_kernel_pct"]
        kernel_summary["avg_kernel_us"] = tk["avg_kernel_us"]
        kernel_summary["median_kernel_us"] = tk["median_kernel_us"]
        kernel_summary["timeline"] = {
            k: tk[k]
            for k in ("span_ms", "busy_ms", "busy_pct", "gap_total_ms", "gap_pct", "gap_count",
                      "avg_gap_us", "median_gap_us", "max_gap_us")
        }
    return {
        "kernels": kernel_summary,
        "api": api_summary,
        "memory": mem_summary,
        "timeline": timeline if timeline.get("available") else {"available": False},
    }

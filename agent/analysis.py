"""Deterministic bottleneck diagnosis + repository knowledge index.

Consumes the structured JSON produced by harness/profile_run.py and turns it
into evidence-backed bottleneck signals and candidate optimization directions.
No LLM is involved here; the LLM planner reads the rendered diagnosis text.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .exec import run_cmd
from .workspace import Workspace

DTYPE_BYTES = {"bfloat16": 2, "bf16": 2, "float16": 2, "half": 2, "float32": 4, "float": 4}

# Strategy catalogue (mirrors configs/playbook.yaml; kept here so diagnosis works offline).
STRATEGY_CATALOG: dict[str, dict[str, str]] = {
    "s1_graph": {
        "title": "启用/复用 CUDA graph 等图执行路径（静态 decode）",
        "idea": "减少每步数百次 kernel launch 的 host 提交开销，用图回放替代逐 op dispatch。注意通过显式配置/bench profile 验证，不要篡改默认值作弊。",
    },
    "s2_fuse_ops": {
        "title": "算子/内核融合以减少每步 kernel 数",
        "idea": "检查已有融合分支是否因宏/构建未启用（如 fused qk norm），或在 C++/InfiniCore 侧融合相邻 elementwise/norm 算子。",
    },
    "s3_reduce_kernel_count": {
        "title": "削减每步多余 kernel 与调度",
        "idea": "合并/去掉冗余 kernel（多余 reshape/copy/fill），减少小 kernel 尾延迟。",
    },
    "s4_quantization": {
        "title": "量化/低精度降低每步权重读取字节",
        "idea": "W4/W8 权重或 KV cache（如 W4A16/GPTQ/AWQ 路径）降低带宽需求（目标模型 qwen3.8-27b 赛题要求 W4）。",
    },
    "s5_lm_head_opt": {
        "title": "lm_head / 大词表投影优化",
        "idea": "lm_head 常占每 token 权重读取的 20-30%；优化其 GEMV/融合、与采样衔接、greedy 快速路径。",
    },
    "s6_kernel_tuning": {
        "title": "InfiniCore kernel 配置/实现调优（M=1 GEMV 等）",
        "idea": "针对 memory-bound 小 M gemv 调 block/vectorization 或使用 InfiniOps 自动调优 tuning.json；需改 third_party/InfiniCore 并重建。",
    },
    "s7_reduce_metadata_copy": {
        "title": "复用/打包每步元数据设备缓冲，消除重复分配与 H2D 拷贝",
        "idea": "如 csrc/engine/infer_engine.cpp 每步为空张量分配设备内存并 H2D 拷贝；按 (shape,dtype) 缓存缓冲或打包一次拷贝。",
    },
    "s8_python_overhead": {
        "title": "减少 Python/调度层每步开销",
        "idea": "避免每步重建元数据/重复校验；减少 Python 侧对象与同步调用。",
    },
    "s9_sampling_fastpath": {
        "title": "greedy 采样快速路径",
        "idea": "top_k=1 贪心时跳过/简化通用 softmax+topk 排序，直接用 argmax 路径。",
    },
    "s_repo_analysis": {
        "title": "补充代码路径分析并运行 profile",
        "idea": "当前信号不足，先运行 profile（nsys/ncu）并结合 repo_kb 定位热点。",
    },
}


def load_model_config(model_path: str | Path) -> dict:
    p = Path(model_path) / "config.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _text_cfg(cfg: dict) -> dict:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


def model_summary(cfg: dict) -> dict:
    t = _text_cfg(cfg or {})
    out: dict[str, Any] = {}
    for k in (
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "tie_word_embeddings",
    ):
        v = t.get(k, (cfg or {}).get(k))
        if v is not None:
            out[k] = v
    out["torch_dtype"] = str(
        (cfg or {}).get("torch_dtype") or t.get("dtype") or t.get("torch_dtype") or "bfloat16"
    ).replace("torch.", "")
    return out


def estimate_weight_bytes(cfg: dict) -> dict:
    """Rough per-token weight read estimate from a HF config (dense transformer)."""
    cfg = cfg or {}
    t = _text_cfg(cfg)
    layers = int(t.get("num_hidden_layers") or 0)
    hidden = int(t.get("hidden_size") or 0)
    inter = int(t.get("intermediate_size") or 0)
    vocab = int(t.get("vocab_size") or 0)
    n_heads = int(t.get("num_attention_heads") or 0)
    n_kv = int(t.get("num_key_value_heads") or n_heads)
    head_dim = int(t.get("head_dim") or (hidden // n_heads if n_heads else 0))
    dtype = str(cfg.get("torch_dtype") or t.get("dtype") or "bfloat16").replace("torch.", "")
    bpe = DTYPE_BYTES.get(dtype, 2)
    if not (layers and hidden and inter and n_heads):
        return {"available": False, "reason": "incomplete config"}

    q_out = n_heads * head_dim * (2 if t.get("attn_output_gate") else 1)
    kv_out = n_kv * head_dim
    attn = hidden * q_out + 2 * hidden * kv_out + (n_heads * head_dim) * hidden
    mlp = 3 * hidden * inter  # gated MLP (gate/up/down) for Qwen/Llama families
    layer_params = attn + mlp
    transformer_bytes = layers * layer_params * bpe
    # lm_head matrix is read every step for logits (shared with embed when tied).
    lm_head_bytes = vocab * hidden * bpe
    per_token_bytes = transformer_bytes + lm_head_bytes
    total_params = layers * layer_params + vocab * hidden + (
        0 if t.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)) else vocab * hidden
    )
    return {
        "available": True,
        "dtype": dtype,
        "dtype_bytes": bpe,
        "params_estimate": int(total_params),
        "weight_bytes_estimate": int(total_params * bpe),
        "transformer_bytes_estimate": int(transformer_bytes),
        "lm_head_matrix_bytes_estimate": int(lm_head_bytes),
        "lm_head_share_pct": round(lm_head_bytes / per_token_bytes * 100.0, 1) if per_token_bytes else 0.0,
        "per_token_weight_bytes": int(per_token_bytes),
        "note": "rough estimate from HF config (excludes norms/buffers/vision towers)",
    }


def _profile_args_int(profile_args: list[str] | None, flag: str, default: int | None = None) -> int | None:
    args = list(profile_args or [])
    try:
        idx = args.index(flag)
    except ValueError:
        return default
    raw = str(args[idx + 1]).strip("[]").split(",")[0].strip()
    try:
        return int(raw)
    except ValueError:
        return default


def analyze_profile(
    profile: dict,
    model_cfg: dict | None,
    hardware: dict | None = None,
    profile_args: list[str] | None = None,
) -> dict:
    """Turn a raw profile_run.py JSON into structured signals and bottleneck diagnoses."""
    hw = hardware or {}
    model_cfg = model_cfg or {}
    eng = profile.get("engine") or {}
    nsys = profile.get("nsys") or {}
    ncu = profile.get("ncu") or {}
    profile_args = profile_args if profile_args is not None else (profile.get("profile_args") or [])
    input_len = _profile_args_int(profile_args, "--input-len", 128)
    output_len = _profile_args_int(profile_args, "--output-len", 128)
    batch = _profile_args_int(profile_args, "--batch-size", 1) or 1

    metrics: dict[str, Any] = {}
    signals: list[dict] = []
    w = estimate_weight_bytes(model_cfg)
    ms = model_summary(model_cfg)

    itl = eng.get("decode_avg_itl_ms")
    ttft = eng.get("prefill_ttft_ms")
    total_ms = eng.get("total_time_ms")
    if total_ms is not None:
        metrics["total_time_ms"] = total_ms
    if itl is not None:
        metrics["decode_ms_per_token"] = itl
        metrics["decode_tok_per_s"] = eng.get("decode_tok_per_s")
    if ttft is not None:
        metrics["prefill_ttft_ms"] = ttft
        metrics["prefill_tok_per_s"] = eng.get("prefill_tok_per_s")
    if input_len:
        metrics["input_len"] = input_len
    if output_len:
        metrics["output_len"] = output_len
    if batch and batch != 1:
        metrics["batch_size"] = batch

    if w.get("available") and itl:
        per_tok = w["per_token_weight_bytes"]
        achieved = per_tok / (itl / 1000.0) / 1e9
        metrics["per_token_weight_gb"] = round(per_tok / 1e9, 4)
        metrics["achieved_weight_bw_gbs"] = round(achieved, 1)
        metrics["lm_head_share_pct"] = w["lm_head_share_pct"]
        peak = float(hw.get("peak_memory_bw_gbs") or 0)
        if peak > 0:
            ratio = float(hw.get("realistic_bw_ratio", 0.8))
            metrics["peak_bw_gbs"] = peak
            metrics["bw_utilization_of_peak_pct"] = round(achieved / peak * 100.0, 1)
            metrics["decode_floor_ms_at_peak"] = round(per_tok / (peak * 1e9) * 1000.0, 3)
            metrics["decode_floor_ms_realistic"] = round(per_tok / (peak * ratio * 1e9) * 1000.0, 3)
        signals.append(
            {
                "name": "achieved_weight_bw",
                "value": round(achieved, 1),
                "unit": "GB/s",
                "evidence": f"per-token weight bytes ~{per_tok / 1e9:.2f}GB (lm_head {w['lm_head_share_pct']}%) / decode ITL {itl}ms",
            }
        )

    decode_steps = output_len if output_len else None

    if nsys.get("available"):
        kern = nsys.get("kernels") or {}
        api = nsys.get("api") or {}
        mem = nsys.get("memory") or {}
        tl = kern.get("timeline") or {}
        if kern.get("total_instances"):
            metrics["kernel_instances_total"] = kern["total_instances"]
            if decode_steps:
                metrics["kernel_instances_per_token_approx"] = round(kern["total_instances"] / max(decode_steps, 1), 1)
        if kern.get("total_kernel_time_ms") is not None:
            metrics["kernel_time_total_ms"] = kern["total_kernel_time_ms"]
        for k, key in (("short_kernel_pct", "short_kernel_pct_lt10us"), ("avg_kernel_us", "avg_kernel_us"),
                       ("median_kernel_us", "median_kernel_us"), ("unique_kernels", "unique_kernels")):
            if kern.get(k) is not None:
                metrics[key] = kern[k]
        for k in ("span_ms", "busy_ms", "busy_pct", "gap_total_ms", "gap_pct", "gap_count",
                  "avg_gap_us", "median_gap_us", "max_gap_us"):
            if tl.get(k) is not None:
                metrics[f"gpu_{k}"] = tl[k]
        for k in ("launch_calls", "sync_calls", "blocking_memcpy_calls", "memcpy_calls", "mem_alloc_calls"):
            if api.get(k) is not None:
                metrics[f"api_{k}"] = api[k]
        if api.get("sync_breakdown"):
            metrics["sync_breakdown"] = api["sync_breakdown"]
        if api.get("launch_calls") and decode_steps:
            metrics["api_launch_per_token_approx"] = round(api["launch_calls"] / max(decode_steps, 1), 1)
        for k in ("htod_mb", "dtoh_mb", "dtod_mb", "memset_count"):
            if mem.get(k) is not None:
                metrics[f"memcpy_{k}"] = mem[k]
        if decode_steps and mem.get("htod_mb") is not None:
            metrics["htod_mb_per_token_approx"] = round(mem["htod_mb"] / max(decode_steps, 1), 5)
        top = kern.get("kernels") or []
        if top:
            signals.append(
                {
                    "name": "top_kernels",
                    "value": [
                        f"{k['name'][:64]} x{k['instances']} {k['total_time_ms']}ms ({k['time_pct']}%)"
                        for k in top[:5]
                    ],
                    "evidence": "nsys cuda_gpu_kern_sum",
                }
            )
    if ncu.get("available"):
        ov = ncu.get("overall") or {}
        for k in ("dram_throughput_pct", "sm_throughput_pct", "occupancy_pct", "l2_hit_rate_pct"):
            if k in ov:
                metrics[f"ncu_{k}"] = ov[k]
        metrics["ncu_profiled_kernels"] = len(ncu.get("kernels") or [])
        if ov.get("dram_throughput_pct") is not None:
            signals.append(
                {
                    "name": "ncu_dram_throughput_pct",
                    "value": ov["dram_throughput_pct"],
                    "unit": "%",
                    "evidence": f"ncu sampled kernels (dram/sm/occupancy): {ov.get('dram_throughput_pct')}/{ov.get('sm_throughput_pct')}/{ov.get('occupancy_pct')}",
                }
            )

    # ------------------------------------------------------------------ rules
    bottlenecks: list[dict] = []

    def add(btype: str, confidence: float, rationale: str, directions: list[str], evidence: list[str] | str) -> None:
        bottlenecks.append(
            {
                "type": btype,
                "confidence": round(max(0.0, min(confidence, 0.95)), 2),
                "rationale": rationale,
                "directions": directions,
                "evidence": evidence if isinstance(evidence, str) else "; ".join(evidence),
            }
        )

    # launch / dispatch bound
    ev: list[str] = []
    if (metrics.get("short_kernel_pct_lt10us") or 0) >= 50:
        ev.append(f"short(<10us) kernels {metrics['short_kernel_pct_lt10us']}%")
    if metrics.get("avg_kernel_us") is not None and metrics["avg_kernel_us"] <= 20:
        ev.append(f"avg kernel {metrics['avg_kernel_us']}us")
    if (metrics.get("gpu_gap_pct") or 0) >= 20:
        ev.append(f"GPU idle gaps {metrics['gpu_gap_pct']}% (avg {metrics.get('gpu_avg_gap_us')}us, count {metrics.get('gpu_gap_count')})")
    if (metrics.get("kernel_instances_per_token_approx") or 0) >= 100:
        ev.append(f"~{metrics['kernel_instances_per_token_approx']} kernels/token")
    if len(ev) >= 2 or (metrics.get("short_kernel_pct_lt10us") or 0) >= 70:
        add(
            "launch_bound",
            0.45 + 0.15 * len(ev),
            "many tiny kernels and/or large CPU-GPU gaps: launch/dispatch overhead dominates decode time",
            ["s1_graph", "s2_fuse_ops", "s3_reduce_kernel_count", "s7_reduce_metadata_copy"],
            ev,
        )

    # memory bandwidth / headroom
    util = metrics.get("bw_utilization_of_peak_pct")
    dram_pct = metrics.get("ncu_dram_throughput_pct")
    if util is not None:
        if util >= 40 or (dram_pct is not None and dram_pct >= 40):
            ev = [f"achieved weight BW {metrics.get('achieved_weight_bw_gbs')}GB/s = {util}% of peak"]
            if dram_pct is not None:
                ev.append(f"ncu dram throughput {dram_pct}%")
            add(
                "memory_bound",
                0.8 if util >= 55 else 0.6,
                "decode is near the memory roofline: reduce bytes per token or saturate bandwidth better",
                ["s4_quantization", "s5_lm_head_opt", "s6_kernel_tuning", "s2_fuse_ops"],
                ev,
            )
        elif metrics.get("decode_ms_per_token") and metrics.get("decode_floor_ms_realistic"):
            add(
                "bandwidth_headroom",
                0.6,
                "decode time is well above the memory roofline floor: bandwidth is NOT saturated; launch/sync/other overhead dominates",
                ["s1_graph", "s2_fuse_ops", "s3_reduce_kernel_count", "s7_reduce_metadata_copy"],
                [
                    f"achieved weight BW {metrics.get('achieved_weight_bw_gbs')}GB/s = {util}% of peak "
                    f"(realistic floor {metrics.get('decode_floor_ms_realistic')}ms vs actual {metrics.get('decode_ms_per_token')}ms/token)"
                ],
            )

    # sync / copy / alloc
    ev = []
    if metrics.get("api_sync_calls"):
        ev.append(f"{metrics['api_sync_calls']} sync calls {metrics.get('sync_breakdown')}")
    if metrics.get("api_blocking_memcpy_calls"):
        ev.append(f"{metrics['api_blocking_memcpy_calls']} blocking memcpy calls")
    if metrics.get("api_mem_alloc_calls"):
        ev.append(f"{metrics['api_mem_alloc_calls']} malloc/free calls")
    if (metrics.get("memcpy_htod_mb") or 0) > 0:
        ev.append(
            f"H2D total {metrics['memcpy_htod_mb']}MB across run "
            f"(~{metrics.get('htod_mb_per_token_approx')}MB/token incl. one-time weight load)"
        )
    if ev:
        add(
            "sync_copy_alloc",
            0.7,
            "host-device synchronization, per-step copies or allocations detected",
            ["s7_reduce_metadata_copy", "s1_graph", "s8_python_overhead"],
            ev,
        )

    # compute bound (ncu)
    if (
        metrics.get("ncu_sm_throughput_pct") is not None
        and metrics["ncu_sm_throughput_pct"] >= 60
        and (metrics.get("ncu_dram_throughput_pct") or 0) < metrics["ncu_sm_throughput_pct"]
    ):
        add(
            "compute_bound",
            0.7,
            f"SM throughput {metrics['ncu_sm_throughput_pct']}% exceeds DRAM throughput",
            ["s6_kernel_tuning", "s2_fuse_ops"],
            f"ncu sm_throughput={metrics['ncu_sm_throughput_pct']}%, dram={metrics.get('ncu_dram_throughput_pct')}%",
        )

    # sampling / lm_head hint
    if (metrics.get("lm_head_share_pct") or 0) >= 20:
        add(
            "large_lm_head",
            0.4,
            f"lm_head matrix is ~{metrics['lm_head_share_pct']}% of per-token weight reads; greedy argmax/sampling path is worth checking",
            ["s5_lm_head_opt", "s9_sampling_fastpath"],
            f"lm_head_share_pct={metrics['lm_head_share_pct']} (vocab_size={ms.get('vocab_size')})",
        )

    if not bottlenecks:
        bottlenecks.append(
            {
                "type": "unknown",
                "confidence": 0.2,
                "rationale": "insufficient profiling signals; run profile with nsys/ncu and inspect the decode path with repo_kb",
                "directions": ["s_repo_analysis"],
                "evidence": "no diagnostic rule fired",
            }
        )
    bottlenecks.sort(key=lambda b: -b["confidence"])

    collector_notes = []
    for cname, cdata in (("engine", eng), ("nsys", nsys), ("ncu", ncu), ("vendor", profile.get("vendor") or {})):
        if cdata.get("available"):
            continue
        reason = cdata.get("reason") or (cdata.get("stderr_tail") or "")[-400:] or "not collected"
        collector_notes.append(f"{cname}: unavailable ({' '.join(str(reason).split())[:220]})")

    diag = {
        "profile_name": profile.get("profile_name"),
        "platform": profile.get("platform"),
        "model": ms,
        "weight_estimate": w,
        "engine_available": bool(eng.get("available")),
        "nsys_available": bool(nsys.get("available")),
        "ncu_available": bool(ncu.get("available")),
        "collector_notes": collector_notes,
        "metrics": metrics,
        "signals": signals,
        "bottlenecks": bottlenecks,
        "strategies": {sid: STRATEGY_CATALOG.get(sid, {"title": sid, "idea": ""}) for b in bottlenecks for sid in b["directions"]},
    }
    diag["text"] = render_diagnosis(diag)
    return diag


def render_diagnosis(diag: dict, max_chars: int = 3200) -> str:
    m = diag.get("metrics") or {}
    ms = diag.get("model") or {}
    lines = []
    lines.append(
        f"[profile diagnosis] profile={diag.get('profile_name')} platform={diag.get('platform')} "
        f"model={ms.get('model_type')} layers={ms.get('num_hidden_layers')} hidden={ms.get('hidden_size')} vocab={ms.get('vocab_size')} dtype={ms.get('torch_dtype')}"
    )
    eng_bits = []
    if m.get("decode_ms_per_token") is not None:
        eng_bits.append(f"decode_ms_per_token={m['decode_ms_per_token']} (decode_tok/s={m.get('decode_tok_per_s')})")
    if m.get("prefill_ttft_ms") is not None:
        eng_bits.append(f"prefill_ttft_ms={m['prefill_ttft_ms']} (prefill_tok/s={m.get('prefill_tok_per_s')})")
    if m.get("total_time_ms") is not None:
        eng_bits.append(f"total_time_ms={m['total_time_ms']}")
    if eng_bits:
        lines.append("engine: " + "; ".join(eng_bits))
    if diag.get("collector_notes"):
        lines.append("collector notes: " + " | ".join(diag["collector_notes"])[:400])
    keys = [
        "per_token_weight_gb", "achieved_weight_bw_gbs", "peak_bw_gbs", "bw_utilization_of_peak_pct",
        "decode_floor_ms_at_peak", "decode_floor_ms_realistic", "lm_head_share_pct",
        "kernel_instances_total", "kernel_instances_per_token_approx", "unique_kernels",
        "short_kernel_pct_lt10us", "avg_kernel_us", "median_kernel_us", "kernel_time_total_ms",
        "gpu_span_ms", "gpu_busy_pct", "gpu_gap_pct", "gpu_gap_count", "gpu_avg_gap_us", "gpu_max_gap_us",
        "api_launch_calls", "api_launch_per_token_approx", "api_sync_calls", "api_blocking_memcpy_calls",
        "api_mem_alloc_calls", "memcpy_htod_mb", "memcpy_dtoh_mb", "htod_mb_per_token_approx",
        "ncu_dram_throughput_pct", "ncu_sm_throughput_pct", "ncu_occupancy_pct", "ncu_l2_hit_rate_pct",
    ]
    present = [f"{k}={m[k]}" for k in keys if m.get(k) is not None]
    if present:
        lines.append("metrics: " + "; ".join(present))
    for s in diag.get("signals") or []:
        if s.get("name") == "top_kernels":
            lines.append("top_kernels: " + " | ".join(str(x) for x in s.get("value") or []))
    lines.append("bottlenecks (ranked):")
    for i, b in enumerate(diag.get("bottlenecks") or [], 1):
        dirs = ", ".join(
            f"{sid}({STRATEGY_CATALOG.get(sid, {}).get('title', sid)})" for sid in b.get("directions", [])
        )
        lines.append(
            f" {i}) {b['type']} (confidence {b['confidence']}): {b['rationale']}\n"
            f"    evidence: {b.get('evidence')}\n    directions: {dirs}"
        )
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 40] + "\n...[truncated, see diagnosis artifact]"
    return text


# --------------------------------------------------------------------------- repo knowledge index
def _git_grep(ws: Workspace, pattern: str, path_prefix: str = "", max_results: int = 6) -> list[dict]:
    cmd = ["git", "grep", "-n", "-I", "-E", "-e", pattern]
    if path_prefix:
        cmd += ["--", path_prefix]
    res = run_cmd(cmd, cwd=ws.path, timeout=60)
    out = []
    if res.exit_code not in (0, 1):
        return out
    for line in res.stdout.splitlines()[:max_results]:
        parts = line.split(":", 2)
        if len(parts) == 3:
            out.append({"path": parts[0], "line": int(parts[1]) if parts[1].isdigit() else 0, "text": parts[2].strip()[:160]})
    return out


def build_repo_kb(ws: Workspace, model_path: str) -> dict:
    """Static index of key code anchors, CLI/config flags and model facts."""
    kb: dict[str, Any] = {
        "generated_at": time.time(),
        "commit": ws.head(),
        "model_path": str(model_path),
    }
    cfg = load_model_config(model_path)
    kb["model"] = model_summary(cfg)
    kb["weight_estimate"] = estimate_weight_bytes(cfg)

    # CLI flags with descriptions from base_config.py (handles multi-line add_argument calls)
    flags: list[dict] = []
    seen_flags: set[str] = set()
    bc = ws.path / "python" / "infinilm" / "base_config.py"
    if bc.is_file():
        lines = bc.read_text(encoding="utf-8", errors="ignore").splitlines()
        for idx, line in enumerate(lines, 1):
            if "add_argument(" not in line:
                continue
            window = "\n".join(lines[idx - 1 : idx + 8])
            fm = re.search(r'["\'](--[A-Za-z][A-Za-z0-9-]*)["\']', window)
            if not fm or fm.group(1) in seen_flags:
                continue
            flag = fm.group(1)
            seen_flags.add(flag)
            # cut window at the next add_argument to avoid reading the following option's help
            cut = window.find("add_argument(", window.find("add_argument(") + 1)
            scope = window if cut < 0 else window[:cut]
            hm = re.search(r'help\s*=\s*["\']([^"\']{0,120})', scope)
            hint = hm.group(1) if hm else scope.split(flag, 1)[-1].strip()[:80].lstrip('", ')
            hint = " ".join(str(hint).split())[:90]
            flags.append({"flag": flag, "line": idx, "hint": hint})
    kb["config_flags"] = flags

    anchors: dict[str, list[dict]] = {}
    patterns = {
        "generate_loop": (r"for iter in range\(0, generation_config\.max_new_tokens\)", "python/infinilm/infer_engine.py"),
        "generate_def": (r"def generate\(", "python/infinilm/infer_engine.py"),
        "engine_step": (r"def step\(", "python/infinilm"),
        "metadata_to_device": (r"to_device", "csrc/engine/infer_engine.cpp"),
        "sampling": (r"argmax|top_k|topk|sample", "python/infinilm/infer_engine.py"),
        "decode_forward": (r"forward_decode_|decode", "csrc/layers"),
    }
    for name, (pat, prefix) in patterns.items():
        anchors[name] = _git_grep(ws, pat, prefix, max_results=5)
    kb["anchors"] = anchors

    attn_dir = ws.path / "csrc" / "layers" / "attention" / "backends"
    kb["attention_backends"] = sorted(p.name for p in attn_dir.glob("*") if p.is_file()) if attn_dir.is_dir() else []
    mtype = (kb["model"] or {}).get("model_type")
    model_dir = ws.path / "csrc" / "models" / str(mtype) if mtype else None
    kb["model_files"] = sorted(p.name for p in model_dir.glob("*") if p.is_file()) if model_dir and model_dir.is_dir() else []
    return kb


def render_repo_kb(kb: dict, max_chars: int = 3200) -> str:
    lines = [f"repo_kb: commit={str(kb.get('commit'))[:10]} model_path={kb.get('model_path')}"]
    ms = kb.get("model") or {}
    lines.append(
        "model: " + ", ".join(f"{k}={ms[k]}" for k in ("model_type", "num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads", "num_key_value_heads", "head_dim", "torch_dtype") if k in ms)
    )
    w = kb.get("weight_estimate") or {}
    if w.get("available"):
        lines.append(
            f"weights estimate: per_token~{w['per_token_weight_bytes']/1e9:.2f}GB (lm_head {w['lm_head_share_pct']}%), total~{w['weight_bytes_estimate']/1e9:.2f}GB dtype={w['dtype']}"
        )
    flags = kb.get("config_flags") or []
    if flags:
        lines.append("config flags (python/infinilm/base_config.py):")
        for f in flags[:24]:
            lines.append(f"  {f['flag']} (L{f['line']}): {f['hint'][:70]}")
        if len(flags) > 24:
            lines.append(f"  ... (+{len(flags) - 24} more)")
    lines.append("code anchors:")
    for name, items in (kb.get("anchors") or {}).items():
        if not items:
            continue
        first = items[0]
        lines.append(f"  {name}: {first['path']}:{first['line']}  {first['text'][:90]}")
        for it in items[1:3]:
            lines.append(f"    {it['path']}:{it['line']}  {it['text'][:80]}")
    if kb.get("attention_backends"):
        lines.append("attention backends: " + ", ".join(kb["attention_backends"]))
    if kb.get("model_files"):
        lines.append("model files (csrc/models/%s): %s" % (ms.get("model_type"), ", ".join(kb["model_files"])))
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 40] + "\n...[truncated]"
    return text


# --------------------------------------------------------------------------- recommendations
def build_recommendations(diagnoses: list[dict], experiments_history: list[dict] | None = None) -> dict:
    """Aggregate diagnosed bottlenecks into a ranked, structured recommendation list."""
    recs: dict[str, dict] = {}
    for diag in diagnoses:
        pname = diag.get("profile_name")
        for b in diag.get("bottlenecks") or []:
            for sid in b.get("directions") or []:
                entry = recs.setdefault(
                    sid,
                    {
                        "strategy_id": sid,
                        "title": STRATEGY_CATALOG.get(sid, {}).get("title", sid),
                        "idea": STRATEGY_CATALOG.get(sid, {}).get("idea", ""),
                        "confidence": 0.0,
                        "why": [],
                        "evidence": [],
                        "source_profiles": [],
                    },
                )
                entry["confidence"] = max(entry["confidence"], float(b.get("confidence", 0.0)))
                if b.get("rationale") and b["rationale"] not in entry["why"]:
                    entry["why"].append(b["rationale"])
                if b.get("evidence") and b["evidence"] not in entry["evidence"]:
                    entry["evidence"].append(b["evidence"])
                if pname and pname not in entry["source_profiles"]:
                    entry["source_profiles"].append(pname)
    ranked = sorted(recs.values(), key=lambda r: (-r["confidence"], r["strategy_id"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    return {
        "generated_at": time.time(),
        "recommendations": ranked,
        "experiments_summary": {
            "kept": sum(1 for h in (experiments_history or []) if h.get("decision") == "kept"),
            "discarded": sum(1 for h in (experiments_history or []) if h.get("decision") == "discarded"),
        },
    }

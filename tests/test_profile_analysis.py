"""Tests for fine-grained profiling parsers, bottleneck diagnosis and repo knowledge index."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "harness"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from agent import analysis  # noqa: E402
from agent.workspace import Workspace  # noqa: E402
from profilers import ncu_parser, nsys_parser  # noqa: E402
from profilers.adapters import get_profiler  # noqa: E402
import profile_run  # noqa: E402

QWEN06 = {
    "model_type": "qwen3",
    "num_hidden_layers": 28,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "vocab_size": 151936,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}

RAW_PROFILE = {
    "profile_name": "main",
    "profile_args": ["--input-len", "128", "--output-len", "128", "--batch-size", "1"],
    "platform": "nvidia",
    "engine": {
        "available": True,
        "total_time_ms": 508.0,
        "decode_avg_itl_ms": 3.9,
        "decode_tok_per_s": 256.0,
        "prefill_ttft_ms": 95.0,
        "prefill_tok_per_s": 1347.0,
    },
    "nsys": {
        "available": True,
        "kernels": {
            "total_instances": 5120,
            "total_kernel_time_ms": 120.0,
            "unique_kernels": 6,
            "short_kernel_pct": 80.0,
            "avg_kernel_us": 23.4,
            "median_kernel_us": 3.0,
            "kernels": [
                {"name": "gemm_kernel", "instances": 2048, "total_time_ms": 90.0, "time_pct": 75.0,
                 "avg_us": 44.0, "min_us": 30.0, "max_us": 60.0}
            ],
            "timeline": {
                "span_ms": 450.0, "busy_ms": 120.0, "busy_pct": 26.7, "gap_total_ms": 330.0,
                "gap_pct": 73.3, "gap_count": 4096, "avg_gap_us": 80.0, "median_gap_us": 70.0, "max_gap_us": 300.0,
            },
        },
        "api": {
            "launch_calls": 5120, "sync_calls": 128, "sync_breakdown": {"cudaStreamSynchronize": 128},
            "memcpy_calls": 128, "blocking_memcpy_calls": 0, "mem_alloc_calls": 256, "top_apis": [],
        },
        "memory": {"operations": [], "htod_mb": 1.28, "dtoh_mb": 0.0, "dtod_mb": 0.0, "memset_count": 0, "memset_mb": 0.0},
        "timeline": {"available": True},
    },
    "ncu": {
        "available": True,
        "overall": {"duration": 44.0, "dram_throughput_pct": 25.0, "sm_throughput_pct": 18.0,
                    "occupancy_pct": 12.0, "l2_hit_rate_pct": 60.0},
        "kernels": [{"name": "gemm_kernel", "calls": 5, "metrics": {"duration": 44.0, "dram_throughput_pct": 25.0}}],
    },
}


def _make_synth_nsys_sqlite(db: Path) -> None:
    con = sqlite3.connect(str(db))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        INSERT INTO StringIds VALUES (1,'gemm_kernel'),(2,'rmsnorm_kernel'),(3,'cudaLaunchKernel'),
            (4,'cudaStreamSynchronize'),(5,'cudaMemcpyAsync'),(6,'cudaMalloc');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
          start INTEGER, end INTEGER, demangledName INTEGER, correlationId INTEGER, globalPid INTEGER,
          streamId INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER,
          blockZ INTEGER, registersPerThread INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
          greenContextId INTEGER, deviceId INTEGER, contextId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER,
          correlationId INTEGER, globalTid INTEGER, threadId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER,
          correlationId INTEGER, globalPid INTEGER, streamId INTEGER, deviceId INTEGER, contextId INTEGER,
          greenContextId INTEGER);
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER PRIMARY KEY, label TEXT NOT NULL, name TEXT);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1,'HtoD','Host to Device'),(2,'DtoH','Device to Host'),(8,'DtoD','Device to Device');
        """
    )
    t = 1_000_000
    for i in range(40):
        dur = 30_000 if i % 2 == 0 else 3_000
        name_id = 1 if i % 2 == 0 else 2
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,1,1,1,128,1,1,32,0,0,0,0,1)",
            (t, t + dur, name_id, i + 1, 0, 7),
        )
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?,?)",
            (t - 4000, t - 3500, 3, i + 1, 123, 123),
        )
        t += dur + 5_000
    con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?,?,?,?,?)",
                (t, t + 2000, 1, 24, 1000, 0, 7, 0, 1, 0))
    con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?,?)", (t + 100, t + 3000, 4, 1001, 123, 123))
    con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?,?)", (t + 3100, t + 3500, 6, 1002, 123, 123))
    con.commit()
    con.close()


def test_engine_timing_parser():
    text = """
    total_time: 508.22 ms
    Generation completed in 507.9 ms
     Batchsize=1  Per_Batch_Input_Len=128  Per_Batch_New_Tokens=128
     Prefill TTFT: 95.1 ms  Throughput: 1345.9 tok/s
     Decode  Avg ITL: 3.9 ms   Throughput: 256.4 tok/s
    """
    eng = profile_run.parse_engine_timing(text)
    assert eng["available"]
    assert eng["total_time_ms"] == pytest.approx(508.22)
    assert eng["prefill_ttft_ms"] == pytest.approx(95.1)
    assert eng["decode_avg_itl_ms"] == pytest.approx(3.9)
    assert eng["decode_tok_per_s"] == pytest.approx(256.4)
    assert not profile_run.parse_engine_timing("garbage")["available"]


def test_nsys_parsers_json_and_sqlite(tmp_path: Path):
    db = tmp_path / "synth.sqlite"
    _make_synth_nsys_sqlite(db)
    tl = nsys_parser.parse_sqlite_timeline(db)
    assert tl["available"]
    k = tl["kernels"]
    assert k["count"] == 40
    assert k["short_kernels"] == 20 and k["short_kernel_pct"] == pytest.approx(50.0)
    # busy = 20*30us + 20*3us = 660us; 39 gaps * 5us = 195us -> span 855us
    assert k["busy_ms"] == pytest.approx(0.66, rel=0.01)
    assert k["gap_count"] == 39
    assert k["gap_pct"] == pytest.approx(22.8, abs=0.5)
    assert k["avg_gap_us"] == pytest.approx(5.0, abs=0.1)
    assert "HtoD" in tl["memcpy"] and tl["memcpy"]["HtoD"]["count"] == 1
    assert tl["runtime_sync_calls"]["cudaStreamSynchronize"]["calls"] == 1

    nsys_bin = shutil.which("nsys")
    stats_base = tmp_path / "stats"
    if nsys_bin:
        res = subprocess.run(
            [nsys_bin, "stats", "-r", "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_size_sum",
             "-f", "json", "-o", str(stats_base), str(db)],
            capture_output=True, text=True, timeout=120,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        summary = nsys_parser.summarize_nsys(stats_base, db)
    else:  # manual JSON fallback (same schema as nsys stats json output)
        (tmp_path / "stats_cuda_gpu_kern_sum.json").write_text(json.dumps([
            {"Time (%)": 90.9, "Total Time (ns)": 600000, "Instances": 20, "Avg (ns)": 30000.0,
             "Med (ns)": 30000, "Min (ns)": 30000, "Max (ns)": 30000, "StdDev (ns)": 0.0, "Name": "gemm_kernel"},
            {"Time (%)": 9.1, "Total Time (ns)": 60000, "Instances": 20, "Avg (ns)": 3000.0,
             "Med (ns)": 3000, "Min (ns)": 3000, "Max (ns)": 3000, "StdDev (ns)": 0.0, "Name": "rmsnorm_kernel"},
        ]))
        (tmp_path / "stats_cuda_api_sum.json").write_text(json.dumps([
            {"Time (%)": 85.0, "Total Time (ns)": 20000, "Num Calls": 40, "Avg (ns)": 500.0, "Name": "cudaLaunchKernel"},
            {"Time (%)": 10.0, "Total Time (ns)": 2900, "Num Calls": 1, "Avg (ns)": 2900.0, "Name": "cudaStreamSynchronize"},
            {"Time (%)": 2.0, "Total Time (ns)": 400, "Num Calls": 1, "Avg (ns)": 400.0, "Name": "cudaMalloc"},
        ]))
        (tmp_path / "stats_cuda_gpu_mem_size_sum.json").write_text(json.dumps([
            {"Total (MB)": 0.000024, "Count": 1, "Operation": "[CUDA memcpy HtoD]"}
        ]))
        summary = nsys_parser.summarize_nsys(stats_base, db)

    assert summary["kernels"]["total_instances"] == 40
    assert summary["kernels"]["total_kernel_time_ms"] == pytest.approx(0.66, rel=0.01)
    assert summary["kernels"]["short_kernel_pct"] == pytest.approx(50.0)
    assert summary["api"]["launch_calls"] == 40
    assert summary["api"]["sync_calls"] == 1
    assert summary["api"]["sync_breakdown"]["cudaStreamSynchronize"] == 1
    assert summary["api"]["mem_alloc_calls"] == 1
    assert summary["memory"]["htod_mb"] == pytest.approx(0.000024, rel=0.1)
    assert summary["kernels"]["timeline"]["gap_pct"] == pytest.approx(22.8, abs=0.5)


def test_ncu_csv_parser():
    csv_text = (
        "==PROF== Connected to process 123\n"
        '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","1","python","h","gemm_kernel","1","7","(128, 1, 1)","(1, 1, 1)","0","8.9","","gpu__time_duration.sum","usecond","30.5"\n'
        '"0","1","python","h","gemm_kernel","1","7","(128, 1, 1)","(1, 1, 1)","0","8.9","","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"\n'
        '"1","1","python","h","rmsnorm_kernel","1","7","(128, 1, 1)","(1, 1, 1)","0","8.9","","gpu__time_duration.sum","usecond","2.0"\n'
        '"1","1","python","h","rmsnorm_kernel","1","7","(128, 1, 1)","(1, 1, 1)","0","8.9","","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","10.0"\n'
    )
    parsed = ncu_parser.parse_ncu_csv(csv_text)
    assert parsed["available"]
    names = [k["name"] for k in parsed["kernels"]]
    assert names == ["gemm_kernel", "rmsnorm_kernel"]
    gemm = parsed["kernels"][0]
    assert gemm["calls"] == 1
    assert gemm["metrics"]["duration"] == pytest.approx(30.5)
    assert gemm["metrics"]["dram_throughput_pct"] == pytest.approx(40.0)
    assert parsed["overall"]["duration"] == pytest.approx(16.25)
    assert parsed["overall"]["dram_throughput_pct"] == pytest.approx(25.0)
    assert not ncu_parser.parse_ncu_csv("no header")["available"]


def test_model_weight_estimate_and_analysis_rules():
    w = analysis.estimate_weight_bytes(QWEN06)
    assert w["available"]
    # per-token read ~1.192 GB for Qwen3-0.6B bf16 (transformer 880.8MB + lm_head 311.2MB)
    assert w["per_token_weight_bytes"] / 1e9 == pytest.approx(1.192, abs=0.01)
    assert w["lm_head_share_pct"] == pytest.approx(26.1, abs=0.5)

    diag = analysis.analyze_profile(
        RAW_PROFILE, QWEN06, hardware={"peak_memory_bw_gbs": 1008, "realistic_bw_ratio": 0.8}
    )
    m = diag["metrics"]
    assert m["achieved_weight_bw_gbs"] == pytest.approx(305.6, abs=1.5)
    assert m["bw_utilization_of_peak_pct"] == pytest.approx(30.3, abs=0.5)
    assert m["decode_floor_ms_realistic"] == pytest.approx(1.48, abs=0.02)
    assert m["kernel_instances_per_token_approx"] == pytest.approx(40.0)
    assert m["gpu_gap_pct"] == pytest.approx(73.3)
    assert m["ncu_dram_throughput_pct"] == pytest.approx(25.0)
    types = [b["type"] for b in diag["bottlenecks"]]
    assert types[0] == "launch_bound"
    assert "bandwidth_headroom" in types
    assert "sync_copy_alloc" in types
    assert "large_lm_head" in types
    assert "launch_bound" in diag["text"] and "s1_graph" in diag["text"]
    assert diag["strategies"]["s1_graph"]["title"]


def test_build_recommendations():
    diag = analysis.analyze_profile(
        RAW_PROFILE, QWEN06, hardware={"peak_memory_bw_gbs": 1008, "realistic_bw_ratio": 0.8}
    )
    recs = analysis.build_recommendations([diag], [{"decision": "kept"}, {"decision": "discarded"}])
    ids = [r["strategy_id"] for r in recs["recommendations"]]
    assert ids[0] == "s1_graph"
    assert recs["recommendations"][0]["confidence"] == pytest.approx(0.75)
    assert recs["experiments_summary"] == {"kept": 1, "discarded": 1}
    assert "s7_reduce_metadata_copy" in ids


def test_profiler_adapter_selection():
    n = get_profiler("nvidia", {"ncu_launch_count": 5})
    assert n.name == "nvidia" and "nsys" in n.capabilities() and n.cfg["ncu_launch_count"] == 5
    m = get_profiler("metax", {})
    assert m.name == "metax" and "vendor" in m.capabilities()
    res = m.run_vendor(["python", "x.py"], ".", None, "/tmp/unused_profile_dir_test", timeout_s=5)
    assert not res["available"] and "vendor_cmd" in res["reason"]


def test_repo_kb_builder(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    files = {
        "python/infinilm/base_config.py": (
            'parser.add_argument("--enable-graph", action="store_true", help="enable graph compiling")\n'
            'parser.add_argument("--enable-paged-attn", action="store_true", help="use paged cache")\n'
        ),
        "python/infinilm/infer_engine.py": (
            "def generate(self, input_ids, generation_config):\n"
            "    for iter in range(0, generation_config.max_new_tokens):\n"
            "        pass\n"
        ),
        "csrc/engine/infer_engine.cpp": "void to_model_input() { auto t = to_device(a); }\n",
        "csrc/layers/attention/backends/flash_attn.cpp": "// backend\n",
        "csrc/layers/attention/backends/static_attn.cpp": "// backend\n",
        "csrc/models/qwen3/qwen3_attention.cpp": "// attn\n",
    }
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(QWEN06), encoding="utf-8")

    ws = Workspace(repo, submodules=())
    kb = analysis.build_repo_kb(ws, str(model_dir))
    flags = {f["flag"] for f in kb["config_flags"]}
    assert {"--enable-graph", "--enable-paged-attn"} <= flags
    assert kb["anchors"]["generate_def"][0]["path"] == "python/infinilm/infer_engine.py"
    assert kb["anchors"]["metadata_to_device"][0]["path"] == "csrc/engine/infer_engine.cpp"
    assert "flash_attn.cpp" in kb["attention_backends"]
    assert kb["model"]["model_type"] == "qwen3"
    assert kb["model_files"] == ["qwen3_attention.cpp"]
    text = analysis.render_repo_kb(kb)
    assert "--enable-graph" in text and "per_token~1.19GB" in text and "generate_def" in text


def test_parse_gpu_mem_used_htsmi_and_nvidia():
    import run_bench as bench_mod

    htsmi = """
| 0      Mars X203 | 0           Off | 0001:19:00.0        | 0%          Disabled |
| 51W / 450W       | 33C          P0 | 865/65536 MiB       | Available            |
| 1      Mars X203 | 1           Off | 0001:1c:00.0        | 0%          Disabled |
| 53W / 450W       | 36C          P0 | 1024/65536 MiB      | Available            |
"""
    assert bench_mod._parse_gpu_mem_used(htsmi, "table") == [865, 1024]
    assert bench_mod._parse_gpu_mem_used("2048\n2208\n", "csv") == [2048, 2208]
    assert bench_mod._parse_gpu_mem_used("no numbers here", "table") == []


def test_memcpy_label_classification_hyphenated():
    rows = [
        {"Total (MB)": 1543.13, "Count": 1504, "Operation": "[CUDA memcpy Host-to-Device]"},
        {"Total (MB)": 0.001, "Count": 128, "Operation": "[CUDA memcpy Device-to-Host]"},
        {"Total (MB)": 2.0, "Count": 4, "Operation": "[CUDA memcpy Device-to-Device]"},
    ]
    mem = nsys_parser.parse_mem_size_sum(rows)
    assert mem["htod_mb"] == pytest.approx(1543.13)
    assert mem["dtoh_mb"] == pytest.approx(0.001)
    assert mem["dtod_mb"] == pytest.approx(2.0)

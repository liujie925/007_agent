#!/usr/bin/env python3
"""Deterministic greedy generation over fixed prompts (correctness gate).

Runs inside the workspace virtualenv (which has the workspace InfiniLM installed)
and writes a JSON file: {"outputs": [{"id", "prompt", "text"}], "elapsed_ms"}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEVICE_MAP = {
    "nvidia": "cuda",
    "cuda": "cuda",
    "cpu": "cpu",
    "metax": "metax",
    "mars": "mars",
    "moore": "musa",
    "iluvatar": "iluvatar",
    "hygon": "hygon",
    "cambricon": "mlu",
    "ascend": "npu",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="nvidia")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    prompts = []
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    if not prompts:
        print("no prompts", file=sys.stderr)
        return 2

    device = DEVICE_MAP.get(args.device.lower(), args.device)

    # Imports happen inside the workspace venv.
    from infinilm.llm.llm import LLM
    from infinilm.moe_config import configure_moe_ep_backend

    moe_ep_backend, ep = configure_moe_ep_backend(1, 1, None, "auto", args.model)

    t0 = time.time()
    model = LLM(
        model_path=args.model,
        device=device,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        moe_ep_backend=moe_ep_backend,
        moe_ep_size=ep,
        cache_type="static",
        max_batch_size=len(prompts),
        max_tokens=args.max_new_tokens,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        enable_prefix_caching=True,
    )
    conversations = [
        [{"role": "user", "content": [{"type": "text", "text": p["prompt"]}]}] for p in prompts
    ]
    try:
        outputs = model.chat(messages=conversations)
    finally:
        model.close()
    elapsed_ms = round((time.time() - t0) * 1000.0, 2)

    results = []
    for p, out in zip(prompts, outputs):
        text = out.outputs[0].text if getattr(out, "outputs", None) else ""
        results.append({"id": p["id"], "prompt": p["prompt"], "text": text})

    payload = {"outputs": results, "elapsed_ms": elapsed_ms}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "count": len(results), "elapsed_ms": elapsed_ms}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

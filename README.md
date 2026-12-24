# 007_agent — 边端推理引擎自主进化智能体（MVP）

基于 InfiniLM 的自主优化 Agent：接收代码仓库与优化任务，以「分析 → 假设 → 修改 → 编译 → 正确性门禁 → 性能门禁 → 保留/回退 → 经验记录」的闭环自主优化推理引擎。
所有判定（编译、正确性、性能对比、回退）由确定性脚本完成，LLM（外部 API，默认阿里云百炼 `qwen3.8-27b`，可切换 DeepSeek Anthropic 兼容接口）只负责分析与写代码。

## 目录边界

**本项目目录只放 Agent 核心内容**；运行环境/被优化仓库/依赖/密钥都在项目外部的 `env_root`（默认同级目录 `../007_agent_env`，可用环境变量 `AGENT_ENV_ROOT` 或 `task.yaml` 的 `env_root` 覆盖）。

```
/data/project/
├── 007_agent/                      # ← Agent 项目（仅核心）
│   ├── agent/                      # 编排、工具、门禁、LLM 网关、记忆、git 工作区
│   │   ├── orchestrator.py         # 单 Agent 工具循环 + 上下文压缩 + 预算 + 报告
│   │   ├── experiment.py           # 实验生命周期：baseline/build/correctness/bench/keep/discard/finish
│   │   ├── tools_code.py           # 代码探索与修改工具
│   │   ├── registry.py             # 工具注册表（JSON Schema 校验 + function calling 格式）
│   │   ├── gate.py                 # 确定性门禁：正确性对比、性能统计与判定
│   │   ├── analysis.py             # 确定性瓶颈诊断器 + repo 知识索引 + 结构化建议
│   │   ├── llm.py                  # OpenAI 兼容 & Anthropic 兼容客户端（含费用计量）
│   │   ├── memory.py               # runs/ 轨迹日志 + memory/ 持久记忆
│   │   ├── workspace.py            # 工作区（revision 指纹、快照/恢复、子模块；不做 git 提交）
│   │   ├── context.py / config.py / exec.py
│   │   └── __main__.py             # CLI: baseline / run / status
│   ├── configs/
│   │   ├── task.yaml               # env_root、目标、约束、bench profiles、门禁阈值、预算
│   │   ├── llm.yaml                # 百炼 qwen3.8（OpenAI 兼容）
│   │   ├── llm_deepseek.yaml       # DeepSeek（Anthropic 兼容，临时切换用）
│   │   ├── prompts.jsonl           # 正确性门禁固定 prompt
│   │   ├── playbook.yaml           # 优化策略库（信号 → 优化方向）
│   │   └── platforms/nvidia.yaml / metax.yaml  # 平台 profile（device/venv/env/build/profiler/hardware）
│   ├── harness/                    # 确定性测量脚本（跑在 env venv 里）
│   │   ├── run_correctness.py      # 贪心解码正确性检查
│   │   ├── run_bench.py            # 性能基准封装（total_time、显存/RSS 采样）
│   │   ├── profile_run.py          # 细粒度 profile 采集（engine/nsys/ncu/vendor）
│   │   ├── profilers/              # nsys/ncu 解析器 + NVIDIA/MetaX 平台适配器
│   │   └── shims/infinicore.py     # 兼容 shim（examples/bench.py 仍 import infinicore）
│   ├── scripts/                    # install.sh / build_stack.sh / build_infinilm.sh / run_agent.sh
│   ├── tests/test_unit.py          # 单元测试 + 假 LLM 端到端闭环测试
│   ├── memory/                     # 跨运行记忆：baseline.json / golden.json / best.json / experiments.jsonl / best_snapshot/ / repo_kb.json
│   ├── runs/<run_id>/              # 每次运行：trace.jsonl、state.json、messages.json、artifacts/、patches/、report.md
│   └── docs/saitiwendang.txt       # 赛题文档
└── 007_agent_env/                  # ← 外部运行环境（由 install.sh 生成/管理）
    ├── InfiniLM/                   # 上游 InfiniTensor/InfiniLM 基线仓库（含子模块）
    ├── infini_stack/               # 已安装的 InfiniRT / InfiniOps / InfiniCCL
    ├── build_infini/               # InfiniCore 构建目录
    ├── .venv/                      # 安装了 InfiniLM 的 Python 虚拟环境
    ├── vendor/wheels/              # 离线轮子（pybind11 3.0.4）
    ├── logs/                       # 构建/运行日志
    └── api.txt                     # API Key（敏感，不入库）
```

## 从零复现（新环境）

需要：Linux + NVIDIA GPU（开发机为 RTX 4090，驱动 570 / CUDA 12.8），以及 `git`、`cmake>=3.18`、`ninja`、`gcc`（C++17）、`xmake>=3.1.2`、`python3.10+`。
Agent 运行依赖 `httpx`、`pyyaml`、`jsonschema`、`pytest`（系统 Python 环境提供）；InfiniLM 构建依赖 `pybind11==3.0.4`（`install.sh` 自动安装到 `.venv`）。

```bash
# 1) 获取本仓库
git clone https://github.com/liujie925/007_agent.git && cd 007_agent

# 2) 准备模型权重（本地验证用 Qwen3-0.6B 作为赛题目标模型 Qwen3.8-27B(W4) 的代理）
#    例如：huggingface-cli download Qwen/Qwen3-0.6B --local-dir /data/models/Qwen3-0.6B
#    若路径不同，请修改 configs/task.yaml 的 model 字段

# 3) 准备 API Key（二选一）
#    a. 百炼 qwen3.8（configs/llm.yaml）：写入 ../007_agent_env/api.txt（一行，含 sk-...），
#       或 export DASHSCOPE_API_KEY=sk-xxx
#    b. DeepSeek Anthropic 兼容（configs/llm_deepseek.yaml）：export ANTHROPIC_AUTH_TOKEN=sk-xxx
#       （或在配置中使用 api_key_file 指向你的密钥文件）

# 4) 一键安装并构建 + 生成黄金基线与性能基线（所有运行环境产物都在项目外的 ../007_agent_env）
PLATFORM=nvidia bash scripts/install.sh --with-baseline
#    install.sh 会：克隆 InfiniLM（默认固定提交 1510c26，可用 INFINILM_COMMIT 覆盖）及子模块
#    -> 创建 .venv 并安装 pybind11 3.0.4 -> 构建 InfiniCore 栈 -> 构建 InfiniLM
#    -> 运行 baseline（黄金输出 memory/golden.json + 性能基线 memory/baseline.json / best.json）

# 5) 运行 Agent / 仅分析 / 查看状态
python3 -m agent run --llm configs/llm_deepseek.yaml --run-id run_001 --max-llm-calls 80
python3 -m agent analyze --run-id analyze_001
python3 -m agent status
```

> `memory/` 与 `runs/` 是每次运行在本地生成的记忆与过程记录（已加入 `.gitignore`，不入库）；`memory/best_snapshot/`、`repo_kb.json` 等由程序自动生成。

## 快速开始

```bash
# 1. 一键安装并构建（在 $env_root 中克隆/构建 InfiniLM，构建 InfiniCore 栈与 venv）
PLATFORM=nvidia bash scripts/install.sh --with-baseline

# 2. 查看状态
python3 -m agent status

# 2b. 仅做细粒度 profile + 确定性瓶颈诊断（不调用 LLM，输出 recommendations.json）
python3 -m agent analyze --run-id analyze_001

# 3. 运行 Agent（百炼 qwen3.8-27b）
bash scripts/run_agent.sh --max-llm-calls 60 --max-tool-calls 200 --max-wall-minutes 60 --budget-cny 8

# 3b. 临时切换到 DeepSeek（Anthropic 兼容接口，凭据来自环境变量 ANTHROPIC_*）
python3 -m agent run --llm configs/llm_deepseek.yaml --run-id run_ds --max-llm-calls 80 --max-wall-minutes 90

# 4. 查看报告
cat runs/<run_id>/report.md

# 单元测试（不依赖 GPU / API）
python3 -m pytest tests/test_unit.py -q
```

## 实验协议（工具）

| 工具 | 作用 |
|---|---|
| `repo_overview` / `search_code` / `read_file` / `git_diff` / `git_status` / `get_status` | 只读探索与状态查询 |
| `start_experiment(hypothesis)` | 基于当前最优状态开始实验（直接改工作区，不建 git 分支/提交；修改代码前必须调用） |
| `edit_file` / `apply_patch` | 修改仓库内文件（含已初始化的 `third_party/InfiniCore` 子模块） |
| `build` | 编译工作区并安装到 env venv；返回错误日志尾部 |
| `run_correctness` | 贪心输出与 `memory/golden.json` 对比；必须 100% 匹配 |
| `run_bench` | 运行全部 bench profile，返回各指标中位数、相对最优变化与结论 |
| `repo_kb` | 仓库知识索引：模型权重估算、CLI 配置开关、关键代码锚点（只读，不计入探索预算） |
| `profile` | 细粒度性能画像 + 确定性瓶颈诊断：prefill TTFT/decode ITL、kernel 数量/时长、GPU 空闲间隙、H2D/D2H 拷贝、sync/alloc 调用、ncu DRAM/SM 吞吐与 occupancy |
| `keep_experiment(lesson)` | 仅当 build/正确性通过且 bench 覆盖全部 profile、结论为 `improved` 时允许：保留工作区修改并保存为新的最优快照 `memory/best_snapshot/`（**不做 git 提交**） |
| `discard_experiment(reason)` | 把工作区恢复为当前最优快照并记录原因与补丁 |
| `finish(summary)` | 结束任务（必须无活动实验） |

**硬门禁**（`agent/gate.py`，Agent 不可绕过）：
- 正确性：固定 prompt 的贪心输出与黄金基线文本完全一致（`greedy_match_min`）。
- 性能：主 profile `total_time_ms` 中位数相对当前最优提升 ≥ `min_improve_pct`（默认 5%），且其他 profile、峰值显存 `peak_gpu_used_mib`、峰值内存 `peak_host_rss_mib` 回退不超过 `max_regress_pct`（默认 4%）。
- `keep` 时校验 build/correctness/bench 记录与当前工作区指纹 `revision()` 一致（改代码后旧记录自动失效）。
- **keep 不做 git 提交**：保留工作区文件修改，并把它们快照到 `memory/best_snapshot/`（`meta.json` + `files/`，含新增/删除的跟踪文件与未跟踪文件）；`memory/best.json` 记录 `source`、`revision`、`snapshot`；后续实验的 `discard` 通过 `Workspace.restore()` 恢复到该快照。

**上下文与预算控制**：每条工具结果附 `[budget: ...]` 提示；当消息总量超过 60K 字符时，较早的大体积工具输出会被自动压缩为摘要桩（保留最近 6 条完整）；费用按输入/缓存命中/输出分别计价（`configs/llm.yaml`）。

## 指标采集

`harness/run_bench.py` 每次运行输出：
- `total_time_ms`（主指标，越低越好）、`output_tokens_per_s`、`total_tokens_per_s`
- `peak_gpu_used_mib`（nvidia-smi 100ms 采样峰值）、`peak_host_rss_mib`（子进程峰值 RSS）

## 细粒度 profile 与瓶颈诊断

`harness/profile_run.py`（Agent 工具 `profile` / CLI `python -m agent analyze`）对指定 bench profile 采集并解析：
- **engine**：Prefill TTFT、Decode Avg ITL、吞吐、total_time（所有平台统一，平台无关）
- **nsys（NVIDIA）**：`cuda_gpu_kern_sum`（kernel 数/时长/Top 列表）、`cuda_api_sum`（launch、同步、memcpy、malloc/free 调用次数）、`cuda_gpu_mem_size_sum`（H2D/D2H/D2D 字节）、sqlite 时间线（GPU busy/idle 间隙、<10µs 短 kernel 占比）
- **ncu（NVIDIA）**：限定 launch 数的 kernel 采样（DRAM/SM 吞吐、occupancy、L2 命中率、dram bytes），个别指标不可用时自动降级为 duration-only
- **MetaX（沐曦）**：engine 计时始终采集；厂商采样工具通过 `configs/platforms/metax.yaml` 的 `profiler.vendor_cmd`（`{output_dir}`/`{bench_cmd}` 占位）接入，未配置时明确提示

`agent/analysis.py` 将 profile JSON 转为确定性诊断（不依赖 LLM）：
- 由模型 config 估算每 token 权重读取字节（transformer + lm_head）、等效带宽、带宽利用率、roofline 理论下界
- 规则分类瓶颈：`launch_bound` / `bandwidth_headroom` / `memory_bound` / `sync_copy_alloc` / `compute_bound` / `large_lm_head`，每条含证据与优化方向（映射到 `configs/playbook.yaml` 策略 s1~s9）
- 输出写入 `runs/<id>/report.md` 的 **Profiling & Diagnosis** 与 **Recommendations** 章节，并生成结构化 `runs/<id>/recommendations.json`

## 平台适配

平台相关的一切（`device`、venv python、环境变量、构建脚本、构建超时）都在 `configs/platforms/<name>.yaml` 中；
`scripts/build_stack.sh` 按 `PLATFORM` 选择各后端的 CMake 开关（已实现 `nvidia`，预留 `metax`/`cpu`）。
新增平台只需增加一个 profile 与对应的构建开关，Agent 代码无需改动。

## 配置

- `configs/task.yaml`：`env_root`、目标 `goal`、`constraints`、模型、bench profiles、门禁阈值、预算（LLM 调用数/工具调用数/时长）
- `configs/llm.yaml`：百炼 OpenAI 兼容接口（base_url / model / 温度 / 计价 / `budget_cny` / API Key 文件 `{env_root}/api.txt`）
- `configs/llm_deepseek.yaml`：DeepSeek Anthropic 兼容接口（`api_key_env: ANTHROPIC_AUTH_TOKEN`）
- LLM 网关按 `provider` 字段选择客户端：`anthropic` → Anthropic Messages API；其他 → OpenAI Chat Completions

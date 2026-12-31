# 007_agent — 边端推理引擎自主进化智能体（MVP）

基于 InfiniLM 的自主优化 Agent：接收代码仓库与优化任务，以「分析 → 假设 → 修改 → 编译 → 正确性门禁 → 性能门禁 → 保留/回退 → 经验记录」的闭环自主优化推理引擎。
所有判定（编译、正确性、性能对比、回退）由确定性脚本完成，LLM 只负责分析与写代码。默认使用**本地部署**：由克隆的 InfiniLM 启动 OpenAI 兼容推理服务，运行 Qwen3.5-27B（`configs/llm.yaml`，`provider: infinilm-local`）；外部 API（百炼 / DeepSeek）配置仍保留为可选。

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
│   │   ├── llm.py                  # 本地 InfiniLM 推理服务客户端 + OpenAI/Anthropic 兼容客户端
│   │   ├── memory.py               # runs/ 轨迹日志 + memory/ 持久记忆
│   │   ├── workspace.py            # 工作区（revision 指纹、快照/恢复、子模块；不做 git 提交）
│   │   ├── context.py / config.py / exec.py
│   │   └── __main__.py             # CLI: baseline / run / status
│   ├── configs/
│   │   ├── task.yaml               # env_root、目标、约束、bench profiles、门禁阈值、预算
│   │   ├── llm.yaml                # 默认：本地 InfiniLM 服务 + Qwen3.5-27B（provider: infinilm-local）
│   │   ├── llm_dashscope.yaml      # 可选：百炼 qwen3.8（OpenAI 兼容）
│   │   ├── llm_deepseek.yaml       # 可选：DeepSeek（Anthropic 兼容）
│   │   ├── prompts.jsonl           # 正确性门禁固定 prompt
│   │   ├── playbook.yaml           # 优化策略库（信号 → 优化方向）
│   │   └── platforms/nvidia.yaml / metax.yaml / mars.yaml  # 平台 profile（device/venv/env/build/profiler/hardware）
│   ├── harness/                    # 确定性测量脚本（跑在 env venv 里）
│   │   ├── run_correctness.py      # 贪心解码正确性检查
│   │   ├── run_bench.py            # 性能基准封装（total_time、显存/RSS 采样）
│   │   ├── profile_run.py          # 细粒度 profile 采集（engine/nsys/ncu/vendor）
│   │   ├── profilers/              # nsys/ncu 解析器 + NVIDIA/MetaX 平台适配器
│   │   └── shims/infinicore.py     # 兼容 shim（examples/bench.py 仍 import infinicore）
│   ├── scripts/                    # install.sh / build_stack.sh / build_infinilm.sh / run_agent.sh / download_model.py
│   ├── tests/                      # test_unit.py（闭环测试）+ test_profile_analysis.py + test_local_llm.py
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

# 2) 准备模型权重
#    a. Agent 大脑模型：Qwen3.5-27B 由 install.sh 从 ModelScope 自动下载到
#       /data/models/Qwen3.5-27B（已存在且完整则跳过；可用 AGENT_MODEL_DIR 或 --model-dir 覆盖，
#       --skip-model 跳过；也可手动运行 python3 scripts/download_model.py）
#    b. 被优化任务模型（configs/task.yaml 的 model）：本地验证用 Qwen3-0.6B 作为赛题目标模型
#       Qwen3.8-27B(W4) 的代理，路径 /data/models/Qwen3-0.6B（路径不同请改 task.yaml）

# 3) 外部 API Key（可选）：默认本地 InfiniLM 推理不需要任何 Key。
#    仅当切换到 API 配置时需要：
#    a. 百炼 qwen3.8（configs/llm_dashscope.yaml）：../007_agent_env/api.txt 或 DASHSCOPE_API_KEY
#    b. DeepSeek（configs/llm_deepseek.yaml）：ANTHROPIC_AUTH_TOKEN 或 api_key_file

# 4) 一键安装并构建 + 生成黄金基线与性能基线（所有运行环境产物都在项目外的 ../007_agent_env）
PLATFORM=metax bash scripts/install.sh --with-baseline
#    install.sh 会：克隆 InfiniLM（默认固定提交 1510c26，可用 INFINILM_COMMIT 覆盖）及子模块
#    -> 创建 .venv 并安装 pybind11 3.0.4 -> 构建 InfiniCore 栈 -> 构建 InfiniLM
#    -> 安装推理服务依赖（fastapi/uvicorn/jsonschema）-> 确认 Qwen3.5-27B 模型权重
#    -> 运行 baseline（黄金输出 memory/golden.json + 性能基线 memory/baseline.json / best.json）

# 5) 运行 Agent / 仅分析 / 查看状态
#    默认 configs/llm.yaml：自动启动本地 InfiniLM 推理服务（Qwen3.5-27B），运行结束自动关闭
python3 -m agent run --run-id run_001 --max-llm-calls 80
python3 -m agent analyze --run-id analyze_001
python3 -m agent status
```

> `memory/` 与 `runs/` 是每次运行在本地生成的记忆与过程记录（已加入 `.gitignore`，不入库）；`memory/best_snapshot/`、`repo_kb.json` 等由程序自动生成。

## 快速开始

```bash
# 1. 一键安装并构建（在 $env_root 中克隆/构建 InfiniLM，构建 InfiniCore 栈与 venv）
# cd /data/project/007_agent && git pull && git log --oneline -1  拉取最新版本
# PLATFORM=nvidia bash scripts/install.sh --with-baseline
# PLATFORM=metax bash scripts/install.sh --with-baseline
PLATFORM=mars bash scripts/install.sh --with-baseline
# 2. 查看状态
python3 -m agent status

# 2b. 仅做细粒度 profile + 确定性瓶颈诊断（不调用 LLM，输出 recommendations.json）
python3 -m agent analyze --run-id analyze_001

# 3. 运行 Agent（本地 InfiniLM + Qwen3.5-27B，自动拉起/复用/关闭推理服务）
bash scripts/run_agent.sh --max-llm-calls 60 --max-tool-calls 200 --max-wall-minutes 60

# 3b. 可选：切换到外部 API 配置
python3 -m agent run --llm configs/llm_deepseek.yaml --run-id run_ds --max-llm-calls 80 --max-wall-minutes 90
python3 -m agent run --llm configs/llm_dashscope.yaml --run-id run_ds2 --max-llm-calls 80 --max-wall-minutes 90

# 4. 查看报告
cat runs/<run_id>/report.md

# 单元测试（不依赖 GPU / API）
python3 -m pytest tests -q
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

## 本地 LLM 部署（Agent 推理模型）

- 模型：`Qwen/Qwen3.5-27B`（ModelScope，`model_type: qwen3_5`，约 55.6 GB BF16），默认下载到 `/data/models/Qwen3.5-27B`。
  `scripts/install.sh` 调用 `scripts/download_model.py` 下载（纯标准库，支持断点续传、多线程、size+sha256 校验、磁盘空间预检；目录完整时直接跳过，不访问网络）。
- 服务：`python3 -m agent run` 首次调用 LLM 时，`LocalInfiniLMClient` 会检查 `http://<host>:<port>/health`；
  若没有运行中的服务，就用 `local.python` 启动 `python -m infinilm.server.inference_server`（模型 `local.model_path`，
  `--tool-call-parser qwen3_coder`，`--disable-prefix-caching`，静态 KV cache），等待健康后通过 OpenAI Chat Completions + tools 调用；
  运行结束自动停止由它启动的服务，已有外部服务则复用（日志：`{env_root}/logs/infinilm_llm_server.log`）。
- 平台环境：`configs/llm.yaml` 的 `local.python/device/cwd/env` 默认继承当前激活平台 profile
  （例如 Mars 的 `HPCC_PATH`/`LD_LIBRARY_PATH`/`INFINI_ROOT`，NVIDIA 的 `CUDA_VISIBLE_DEVICES`），
  也可在 `local.platforms.<platform>` 中按平台覆盖。
- Qwen3.5 的 chat template 支持 `enable_thinking`，`configs/llm.yaml` 通过 `extra_body.chat_template_kwargs.enable_thinking: false`
  在 Agent 循环中关闭思考模式（更快、避免思考 token 占满输出预算）。
- 如需改用小模型本地测试（例如 4090 上验证闭环）：复制一份 `configs/llm.yaml`，把 `model` 改为
  `/data/models/Qwen3-0.6B`、`local.tool_call_parser` 改为 `hermes`、并调小 `local.max_cache_len` 即可。

## 配置

- `configs/task.yaml`：`env_root`、目标 `goal`、`constraints`、被优化任务模型 `model`、bench profiles、门禁阈值、预算（LLM 调用数/工具调用数/时长）
- `configs/llm.yaml`：默认本地 InfiniLM 推理服务（`provider: infinilm-local`、模型路径、host/port、`extra_body`、`local` 服务启动参数）
- `configs/llm_dashscope.yaml`：可选百炼 OpenAI 兼容接口（`provider: dashscope`，API Key 文件 `{env_root}/api.txt`）
- `configs/llm_deepseek.yaml`：可选 DeepSeek Anthropic 兼容接口（`provider: anthropic`，`api_key_env: ANTHROPIC_AUTH_TOKEN`）
- LLM 网关按 `provider` 字段选择客户端：`infinilm-local`/`local` → 本地 InfiniLM 服务（自动拉起）；`anthropic` → Anthropic Messages API；其他 → OpenAI Chat Completions

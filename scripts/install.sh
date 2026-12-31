#!/usr/bin/env bash
# 007_agent one-shot environment installer.
#
# The agent project (this directory) holds only agent code/config/memory;
# everything runtime-related is installed into $ENV_ROOT
# (default: sibling directory ../007_agent_env, override with AGENT_ENV_ROOT):
#   $ENV_ROOT/
#   ├── InfiniLM/        pinned upstream checkout (with submodules)
#   ├── infini_stack/    installed InfiniRT / InfiniOps / InfiniCCL
#   ├── build_infini/    InfiniCore build tree
#   ├── .venv/           python venv with InfiniLM installed
#   ├── vendor/wheels/   offline wheels (pybind11 3.0.4)
#   ├── logs/            build logs
#   └── api.txt          API key (optional, secret)
#
# Usage:
#   PLATFORM=nvidia bash scripts/install.sh [--skip-stack] [--skip-model] [--model-dir DIR] [--with-baseline]
#
# The agent's local LLM (Qwen3.5-27B served by the cloned InfiniLM) is
# downloaded from ModelScope into /data/models/Qwen3.5-27B when missing
# (override with $AGENT_MODEL_DIR or --model-dir; skip with --skip-model).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${AGENT_ENV_ROOT:-$(dirname "$PROJECT_ROOT")/007_agent_env}"
PLATFORM="${PLATFORM:-nvidia}"
STACK_PREFIX="${INFINI_ROOT:-$ENV_ROOT/infini_stack}"
INFINILM_REPO_URL="${INFINILM_REPO_URL:-https://github.com/InfiniTensor/InfiniLM.git}"
INFINILM_BRANCH="${INFINILM_BRANCH:-main}"
# Pinned upstream commit used for the baseline (override with INFINILM_COMMIT=""). If empty, clone branch HEAD.
INFINILM_COMMIT="${INFINILM_COMMIT-1510c26127cefce87056cab15386e75e135e4aad}"
MODEL_DIR="${AGENT_MODEL_DIR:-/data/models/Qwen3.5-27B}"
MODEL_REPO_ID="${AGENT_MODEL_REPO_ID:-Qwen/Qwen3.5-27B}"
SKIP_STACK=0
SKIP_MODEL=0
WITH_BASELINE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-stack) SKIP_STACK=1 ;;
    --skip-model) SKIP_MODEL=1 ;;
    --model-dir) shift; [ $# -gt 0 ] || { echo "--model-dir needs a path" >&2; exit 2; }; MODEL_DIR="$1" ;;
    --with-baseline) WITH_BASELINE=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
export AGENT_ENV_ROOT="$ENV_ROOT"

log() { echo "[install] $*"; }

# ---------------------------------------------------------------- 1. preflight
for bin in git cmake ninja xmake gcc; do
  command -v "$bin" >/dev/null 2>&1 || { echo "[install] missing required tool: $bin" >&2; exit 1; }
done
command -v python3 >/dev/null 2>&1 || { echo "[install] missing python3" >&2; exit 1; }
if [ "$PLATFORM" = "nvidia" ]; then
  [ -d /usr/local/cuda ] || echo "[install] warning: /usr/local/cuda not found (needed to build the NVIDIA stack)" >&2
fi
log "project_root=$PROJECT_ROOT env_root=$ENV_ROOT platform=$PLATFORM stack_prefix=$STACK_PREFIX"
mkdir -p "$ENV_ROOT" "$ENV_ROOT/logs"

# ---------------------------------------------------------------- 2. InfiniLM checkout
if [ ! -d "$ENV_ROOT/InfiniLM/.git" ]; then
  log "cloning InfiniLM ($INFINILM_REPO_URL @ ${INFINILM_COMMIT:-$INFINILM_BRANCH}) into $ENV_ROOT/InfiniLM"
  try=0
  if [ -n "$INFINILM_COMMIT" ]; then
    until (
      rm -rf "$ENV_ROOT/InfiniLM" && mkdir -p "$ENV_ROOT/InfiniLM" &&
      git -C "$ENV_ROOT/InfiniLM" init -q &&
      git -C "$ENV_ROOT/InfiniLM" remote add origin "$INFINILM_REPO_URL" &&
      git -C "$ENV_ROOT/InfiniLM" -c http.version=HTTP/1.1 fetch --depth 1 origin "$INFINILM_COMMIT" &&
      git -C "$ENV_ROOT/InfiniLM" checkout -q FETCH_HEAD
    ); do
      try=$((try + 1)); [ "$try" -ge 3 ] && { echo "[install] git fetch of pinned commit failed" >&2; exit 1; }
      sleep 3
    done
  else
    until git -c http.version=HTTP/1.1 clone --depth 1 --branch "$INFINILM_BRANCH" "$INFINILM_REPO_URL" "$ENV_ROOT/InfiniLM"; do
      try=$((try + 1)); [ "$try" -ge 3 ] && { echo "[install] git clone failed" >&2; exit 1; }
      rm -rf "$ENV_ROOT/InfiniLM"
      sleep 3
    done
  fi
fi
# Enforce the pinned baseline commit on an existing checkout (e.g. created by an older
# install.sh that cloned main).  The platform patches and submodule pins target it.
if [ -n "$INFINILM_COMMIT" ] && [ -d "$ENV_ROOT/InfiniLM/.git" ]; then
  cur_commit="$(git -C "$ENV_ROOT/InfiniLM" rev-parse HEAD 2>/dev/null || true)"
  if [ "$cur_commit" != "$INFINILM_COMMIT" ]; then
    log "InfiniLM checkout is at ${cur_commit:-unknown}; switching to pinned $INFINILM_COMMIT"
    try=0
    until git -C "$ENV_ROOT/InfiniLM" cat-file -e "${INFINILM_COMMIT}^{commit}" 2>/dev/null || \
          git -C "$ENV_ROOT/InfiniLM" -c http.version=HTTP/1.1 fetch --depth 1 origin "$INFINILM_COMMIT"; do
      try=$((try + 1)); [ "$try" -ge 3 ] && { echo "[install] git fetch of pinned commit failed" >&2; exit 1; }
      sleep 3
    done
    git -C "$ENV_ROOT/InfiniLM" checkout -q -f --detach "$INFINILM_COMMIT"
  fi
fi

submodules_ready() {
  local repo="$1"
  [ -d "$repo/third_party/InfiniCore/submodules/InfiniOps/src" ] || return 1
  local st
  st="$(git -C "$repo" submodule status --recursive 2>/dev/null || true)"
  [ -n "$st" ] || return 1
  # '-' = not initialized, '+' = different commit, 'U' = merge conflict.
  # 'update = none' submodules (CANN-only ops-transformer) stay uninitialized by design.
  if printf '%s\n' "$st" | grep -v 'ops-transformer' | grep -Eq '^[-+U]'; then
    return 1
  fi
  return 0
}

if ! submodules_ready "$ENV_ROOT/InfiniLM"; then
  log "initializing InfiniLM submodules (pinned commits, retrying over flaky GitHub)"
  try=0
  while true; do
    # A killed/crashed git leaves shallow.lock / index.lock behind and blocks every retry.
    find "$ENV_ROOT/InfiniLM/.git/modules" -name '*.lock' -delete 2>/dev/null || true
    git -C "$ENV_ROOT/InfiniLM" -c http.version=HTTP/1.1 submodule sync --recursive >/dev/null 2>&1 || true
    if [ "$try" -lt 3 ]; then
      if git -C "$ENV_ROOT/InfiniLM" -c http.version=HTTP/1.1 submodule update --init --recursive --depth 1; then
        break
      fi
    else
      # Later attempts use full fetches: a shallow fetch can miss the pinned commit.
      if git -C "$ENV_ROOT/InfiniLM" -c http.version=HTTP/1.1 submodule update --init --recursive; then
        break
      fi
    fi
    try=$((try + 1))
    if [ "$try" -ge 5 ]; then
      echo "[install] submodule update failed after $try attempts." >&2
      echo "[install] Offline option: copy an initialized third_party/ tree (e.g. infinilm_third_party.tar.gz)" >&2
      echo "[install] into $ENV_ROOT/InfiniLM/ and rerun install.sh." >&2
      exit 1
    fi
    log "submodule update attempt $try failed; cleaning partial checkouts and retrying..."
    git -C "$ENV_ROOT/InfiniLM" submodule deinit -f --all >/dev/null 2>&1 || true
    find "$ENV_ROOT/InfiniLM/.git/modules" -name '*.lock' -delete 2>/dev/null || true
    rm -rf "$ENV_ROOT/InfiniLM/third_party/InfiniCore" \
           "$ENV_ROOT/InfiniLM/third_party/json" \
           "$ENV_ROOT/InfiniLM/third_party/spdlog" \
           "$ENV_ROOT/InfiniLM/.git/modules/third_party" || true
    sleep 5
  done
  if ! submodules_ready "$ENV_ROOT/InfiniLM"; then
    echo "[install] submodule update finished but pinned commits do not match; check 'git submodule status --recursive'" >&2
    exit 1
  fi
fi
log "InfiniLM baseline commit: $(git -C "$ENV_ROOT/InfiniLM" rev-parse HEAD)"

# ---------------------------------------------------------------- 2b. platform patches
apply_repo_patch() {
  local repo="$1" patch="$2"
  [ -f "$patch" ] || return 0
  if git -C "$repo" apply --reverse --check "$patch" >/dev/null 2>&1; then
    log "patch already applied: $(basename "$patch")"
  elif git -C "$repo" apply --check "$patch" >/dev/null 2>&1; then
    git -C "$repo" apply "$patch"
    log "applied patch: $(basename "$patch")"
  else
    log "WARNING: could not apply $(basename "$patch") to $repo (context mismatch)"
  fi
}
if [ "$PLATFORM" = "mars" ]; then
  export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
  apply_repo_patch "$ENV_ROOT/InfiniLM" "$PROJECT_ROOT/patches/infinilm_mars_device.patch"
  apply_repo_patch "$ENV_ROOT/InfiniLM/third_party/InfiniCore/submodules/InfiniOps" "$PROJECT_ROOT/patches/infiniops_mars_extra_ops.patch"
fi

# ---------------------------------------------------------------- 3. venv
VENV="$ENV_ROOT/.venv"
VENV_PYTHON="$VENV/bin/python"
if [ ! -x "$VENV_PYTHON" ]; then
  log "creating venv ($VENV, --system-site-packages)"
  python3 -m venv --system-site-packages "$VENV"
fi

# InfiniLM's pybind11 bindings require pybind11 3.0.4 (repo pins `pybind11 3.0.4`).
if ! "$VENV_PYTHON" -c 'import pybind11; assert pybind11.__version__ == "3.0.4"' 2>/dev/null; then
  log "installing pybind11==3.0.4 into venv"
  WHEEL="$(ls "$ENV_ROOT"/vendor/wheels/pybind11-3.0.4*.whl 2>/dev/null | head -1 || true)"
  if [ -n "$WHEEL" ]; then
    "$VENV_PYTHON" -m pip install --no-deps --no-index "$WHEEL"
  else
    "$VENV_PYTHON" -m pip install --no-deps "pybind11==3.0.4"
  fi
fi

# ---------------------------------------------------------------- 4. InfiniCore stack
stack_fingerprint() {
  {
    echo "platform=$PLATFORM"
    echo "build_stack=$(sha256sum "$PROJECT_ROOT/scripts/build_stack.sh" 2>/dev/null | cut -d' ' -f1)"
    echo "ops_profile=$(sha256sum "$PROJECT_ROOT/configs/ops/${PLATFORM}_infinilm.json" 2>/dev/null | cut -d' ' -f1)"
    echo "ops_patch=$(sha256sum "$PROJECT_ROOT/patches/infiniops_mars_extra_ops.patch" 2>/dev/null | cut -d' ' -f1)"
    for sub in "$ENV_ROOT/InfiniLM/third_party/InfiniCore" \
               "$ENV_ROOT/InfiniLM/third_party/InfiniCore/submodules/InfiniRT" \
               "$ENV_ROOT/InfiniLM/third_party/InfiniCore/submodules/InfiniOps" \
               "$ENV_ROOT/InfiniLM/third_party/InfiniCore/submodules/InfiniCCL"; do
      echo "$(basename "$sub")=$(git -C "$sub" rev-parse HEAD 2>/dev/null || echo unknown)"
    done
    echo "ops_diff=$(git -C "$ENV_ROOT/InfiniLM/third_party/InfiniCore/submodules/InfiniOps" diff HEAD 2>/dev/null | sha256sum | cut -d' ' -f1)"
    echo "rt_diff=$(git -C "$ENV_ROOT/InfiniLM/third_party/InfiniCore/submodules/InfiniRT" diff HEAD 2>/dev/null | sha256sum | cut -d' ' -f1)"
  } | sha256sum | awk '{print $1}'
}
STACK_FP_FILE="$STACK_PREFIX/.stack_fingerprint"
if [ "$SKIP_STACK" -eq 0 ]; then
  STACK_FP="$(stack_fingerprint)"
  if [ -f "$STACK_PREFIX/lib/libinfiniops.so" ] && [ -f "$STACK_PREFIX/lib/libinfinirt.so" ] && [ -f "$STACK_PREFIX/lib/libinfiniccl.so" ] \
     && [ -f "$STACK_FP_FILE" ] && [ "$(cat "$STACK_FP_FILE" 2>/dev/null)" = "$STACK_FP" ]; then
    log "InfiniCore stack already installed at $STACK_PREFIX (fingerprint unchanged)"
  else
    if [ -f "$STACK_PREFIX/lib/libinfiniops.so" ]; then
      log "InfiniCore stack at $STACK_PREFIX is stale (ops profile/patch/submodule changed); rebuilding"
    else
      log "building InfiniCore stack into $STACK_PREFIX"
    fi
    ENV_ROOT="$ENV_ROOT" PLATFORM="$PLATFORM" INFINI_ROOT="$STACK_PREFIX" \
      bash "$PROJECT_ROOT/scripts/build_stack.sh" all
    printf '%s\n' "$STACK_FP" > "$STACK_FP_FILE"
  fi
fi

# ---------------------------------------------------------------- 5. InfiniLM build
log "building InfiniLM workspace"
PROJECT_ROOT="$PROJECT_ROOT" ENV_ROOT="$ENV_ROOT" WORKSPACE="$ENV_ROOT/InfiniLM" \
  VENV_PYTHON="$VENV_PYTHON" INFINI_ROOT="$STACK_PREFIX" \
  bash "$PROJECT_ROOT/scripts/build_infinilm.sh"

# ---------------------------------------------------------------- 6. local LLM server deps + model
if ! "$VENV_PYTHON" -c 'import fastapi, uvicorn, jsonschema' >/dev/null 2>&1; then
  log "installing InfiniLM inference-server dependencies (fastapi, uvicorn, jsonschema) into venv"
  "$VENV_PYTHON" -m pip install --disable-pip-version-check -q fastapi uvicorn 'jsonschema>=4.18'
fi
if [ "$SKIP_MODEL" -eq 0 ]; then
  log "ensuring local LLM model $MODEL_REPO_ID at $MODEL_DIR (skipped if already complete)"
  "$VENV_PYTHON" "$PROJECT_ROOT/scripts/download_model.py" --repo-id "$MODEL_REPO_ID" --local-dir "$MODEL_DIR"
else
  log "skipping local LLM model download (--skip-model); agent expects weights at $MODEL_DIR"
fi

# ---------------------------------------------------------------- 7. smoke check
log "smoke check: import infinilm + local server deps"
"$VENV_PYTHON" -c "import infinilm, fastapi, uvicorn, jsonschema; print('[install] infinilm OK:', infinilm.__file__)"
if [ -d "$MODEL_DIR" ]; then
  log "local LLM model dir: $MODEL_DIR"
else
  log "WARNING: local LLM model dir not found: $MODEL_DIR (agent run will fail until it is downloaded)"
fi

# ---------------------------------------------------------------- 8. optional baseline
if [ "$WITH_BASELINE" -eq 1 ]; then
  log "measuring baseline (golden outputs + performance)"
  (cd "$PROJECT_ROOT" && python3 -m agent baseline)
fi

log "DONE (local LLM: Qwen3.5-27B via cloned InfiniLM; run: python3 -m agent run)"

#!/usr/bin/env bash
# Incremental build/install of the InfiniLM workspace into the environment venv.
# Environment (passed by the agent / install.sh; all default to paths under $ENV_ROOT):
#   ENV_ROOT        - external runtime environment dir (default: ../007_agent_env)
#   WORKSPACE       - path to InfiniLM checkout to build (default: $ENV_ROOT/InfiniLM)
#   INFINI_ROOT     - installed InfiniCore prefix (default: $ENV_ROOT/infini_stack)
#   VENV_PYTHON     - python of the environment venv (default: $ENV_ROOT/.venv/bin/python)
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ENV_ROOT="${AGENT_ENV_ROOT:-${ENV_ROOT:-$(dirname "$PROJECT_ROOT")/007_agent_env}}"
WORKSPACE="${WORKSPACE:-$ENV_ROOT/InfiniLM}"
VENV_PYTHON="${VENV_PYTHON:-$ENV_ROOT/.venv/bin/python}"
INFINI_ROOT="${INFINI_ROOT:-$ENV_ROOT/infini_stack}"
: "${INFINI_ROOT:?INFINI_ROOT must point to the installed InfiniCore prefix}"

if [ -d /usr/local/cuda/bin ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi

# Provision headers explicitly so xmake never tries to download packages.
# pybind11 3.0.4 is required (the repo uses py::release_gil_before_calling_cpp_dtor).
if [ -z "${PYBIND11_INCLUDE:-}" ]; then
  PYBIND11_INCLUDE="$("$VENV_PYTHON" -c 'import pybind11; print(pybind11.get_include())' 2>/dev/null || true)"
  export PYBIND11_INCLUDE
fi
if [ -z "${PYTHON_INCLUDE_DIR:-}" ]; then
  PYTHON_INCLUDE_DIR="$("$VENV_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
  export PYTHON_INCLUDE_DIR
fi
if [ -z "${PYBIND11_INCLUDE:-}" ] || [ ! -d "${PYBIND11_INCLUDE:-/nonexistent}" ]; then
  echo "[build] pybind11 headers not found; install pybind11 3.0.4 into the venv or set PYBIND11_INCLUDE" >&2
  exit 3
fi

export INFINI_ROOT
export INFINILM_CXX11_ABI="${INFINILM_CXX11_ABI:-1}"
# xmake refuses to run as root unless this is set (container environments).
export XMAKE_ROOT="${XMAKE_ROOT:-y}"

cd "$WORKSPACE"
# Keep compile parallelism bounded: each C++ translation unit can use ~1-2 GB RAM
# and the host may have far less RAM than CPU cores.
XMAKE_JOBS="${XMAKE_JOBS:-8}"
xmake f -y -m release --cxx11-abi="$INFINILM_CXX11_ABI"
xmake build -j "$XMAKE_JOBS" infinilm_runtime
xmake install infinilm_runtime
xmake build -j "$XMAKE_JOBS" _infinilm
xmake install _infinilm
# Editable install stages runtime libs and registers the package in the venv.
# xmake targets are already up to date here, so no extra compilation happens.
"$VENV_PYTHON" -m pip install -e . --no-build-isolation --no-deps
echo "BUILD_OK workspace=$WORKSPACE"

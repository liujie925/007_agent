#!/usr/bin/env bash
# Build InfiniRT / InfiniOps / InfiniCCL from the pinned InfiniCore submodules
# and install them into one shared prefix (INFINI_ROOT).
#
# All runtime artifacts live OUTSIDE the agent project in $ENV_ROOT
# (default: sibling directory ../007_agent_env, override with AGENT_ENV_ROOT).
#
# Usage:
#   PLATFORM=nvidia [ENV_ROOT=...] [INFINI_ROOT=...] [BUILD_ROOT=...] [JOBS=...] \
#       bash scripts/build_stack.sh [rt|ops|ccl|all]
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${AGENT_ENV_ROOT:-${ENV_ROOT:-$(dirname "$PROJECT_ROOT")/007_agent_env}}"
PLATFORM="${PLATFORM:-nvidia}"
PREFIX="${INFINI_ROOT:-$ENV_ROOT/infini_stack}"
BUILD_ROOT="${BUILD_ROOT:-$ENV_ROOT/build_infini}"
SRC="$ENV_ROOT/InfiniLM/third_party/InfiniCore"
JOBS="${JOBS:-$(nproc)}"
STAGE="${1:-all}"

# Make sure the CUDA toolchain is visible to CMake when it is not on PATH.
if [ -d /usr/local/cuda/bin ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi
if [ -z "${CUDACXX:-}" ] && command -v nvcc >/dev/null 2>&1; then
  export CUDACXX="$(command -v nvcc)"
fi

case "$PLATFORM" in
  nvidia)
    RT_FLAGS=(-DWITH_NVIDIA=ON -DWITH_CPU=ON -DCMAKE_CUDA_ARCHITECTURES=89)
    OPS_FLAGS=(-DWITH_NVIDIA=ON -DWITH_CPU=ON -DCMAKE_CUDA_ARCHITECTURES=89)
    CCL_FLAGS=(-DWITH_NVIDIA=ON -DWITH_NCCL=ON -DWITH_CPU=ON -DCMAKE_CUDA_ARCHITECTURES=52)
    ;;
  metax)
    # MetaX MACA (沐曦) backend; adjust flags to the installed MACA SDK version
    # (see third_party/InfiniCore/submodules/*/README for MetaX-specific CMake options).
    RT_FLAGS=(-DWITH_METAX=ON -DWITH_CPU=ON)
    OPS_FLAGS=(-DWITH_METAX=ON -DWITH_CPU=ON)
    CCL_FLAGS=(-DWITH_METAX=ON -DWITH_MCCL=ON -DWITH_CPU=ON)
    ;;
  mars)
    # Mars (HPCC) backend: HPCC toolkit at $HPCC_PATH (default /opt/hpcc).
    export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
    RT_FLAGS=(-DWITH_MARS=ON -DWITH_CPU=ON)
    OPS_FLAGS=(-DWITH_MARS=ON -DWITH_CPU=ON)
    # InfiniCCL has no Mars device backend; build default host/MPI collectives only.
    CCL_FLAGS=(-DAUTO_DETECT_DEVICES=OFF -DBUILD_EXAMPLES=OFF)
    ;;
  cpu)
    RT_FLAGS=(-DWITH_CPU=ON)
    OPS_FLAGS=(-DWITH_CPU=ON)
    CCL_FLAGS=(-DWITH_CPU=ON)
    ;;
  *)
    echo "Unknown PLATFORM=$PLATFORM (supported: nvidia, metax, mars, cpu)" >&2
    exit 2
    ;;
esac

build_component() {
  local stage="$1"; shift
  local name="$1"; shift
  if [ "$STAGE" != "all" ] && [ "$STAGE" != "$stage" ]; then return 0; fi
  local src="$1"; shift
  local build_dir="$BUILD_ROOT/$name"
  local flags=("$@")
  echo "===== [stack] configure $name ====="
  cmake -S "$src" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    "${flags[@]}"
  echo "===== [stack] build $name ====="
  cmake --build "$build_dir" -j "$JOBS"
  echo "===== [stack] install $name ====="
  cmake --install "$build_dir"
}

mkdir -p "$PREFIX" "$BUILD_ROOT"

case "$STAGE" in
  rt|all)
    build_component rt InfiniRT "$SRC/submodules/InfiniRT" "${RT_FLAGS[@]}"
    ;;
esac
case "$STAGE" in
  ops|all)
    # InfiniOps needs a matching InfiniRT in the same prefix.
    # Prefer the InfiniLM operator profile shipped with InfiniOps: it lists every
    # operator InfiniLM references (with `public_api_only` where a platform has
    # no provider) so InfiniLM compiles cleanly on lean builds.
    OPS_PROFILE="$SRC/submodules/InfiniOps/scripts/configs/infiniops_ops_${PLATFORM}_infinilm.json"
    PROJECT_OPS_PROFILE="$PROJECT_ROOT/configs/ops/${PLATFORM}_infinilm.json"
    if [ -f "$PROJECT_OPS_PROFILE" ]; then
      OPS_PROFILE="$PROJECT_OPS_PROFILE"
    fi
    if [ -f "$OPS_PROFILE" ]; then
      OPS_FLAGS+=(-DINFINI_OPS_OPS="$OPS_PROFILE")
    fi
    build_component ops InfiniOps "$SRC/submodules/InfiniOps" \
      -DINFINI_RT_ROOT="$PREFIX" "${OPS_FLAGS[@]}"
    ;;
esac
case "$STAGE" in
  ccl|all)
    build_component ccl InfiniCCL "$SRC/submodules/InfiniCCL" "${CCL_FLAGS[@]}"
    ;;
esac

echo "STACK_BUILD_OK prefix=$PREFIX platform=$PLATFORM stage=$STAGE"

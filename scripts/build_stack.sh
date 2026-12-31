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
    HTCC_WRAPPER="$SRC/submodules/InfiniOps/scripts/htcc_wrapper.sh"
    if [ ! -f "$HTCC_WRAPPER" ]; then
      echo "[stack] ERROR: htcc wrapper not found: $HTCC_WRAPPER" >&2
      exit 1
    fi
    chmod +x "$HTCC_WRAPPER" 2>/dev/null || true
    RT_FLAGS=(-DWITH_MARS=ON -DWITH_CPU=ON)
    # InfiniOps' WITH_MARS block sets CMAKE_CXX_COMPILER only after enable_language(CXX),
    # so pass the HPCC compiler explicitly before CMake initializes the CXX language.
    OPS_FLAGS=(-DWITH_MARS=ON -DWITH_CPU=ON
               -DCMAKE_C_COMPILER="$HTCC_WRAPPER" -DCMAKE_CXX_COMPILER="$HTCC_WRAPPER")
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
echo "[stack] prefix=$PREFIX platform=$PLATFORM stage=$STAGE"

case "$STAGE" in
  rt|all)
    build_component rt InfiniRT "$SRC/submodules/InfiniRT" "${RT_FLAGS[@]}"
    ;;
esac
case "$STAGE" in
  ops|all)
    # InfiniOps needs a matching installed InfiniRT. Resolve its files explicitly
    # instead of relying on CMake's cached find_path/find_library hints.
    RT_INC="$PREFIX/include"
    RT_LIB=""
    for d in "$PREFIX/lib" "$PREFIX/lib64" "$PREFIX"/lib/*-linux-gnu; do
      if [ -f "$d/libinfinirt.so" ]; then RT_LIB="$d/libinfinirt.so"; break; fi
    done
    if [ ! -f "$RT_INC/infini/rt.h" ] || [ -z "$RT_LIB" ]; then
      echo "[stack] ERROR: InfiniRT installation not found under $PREFIX" >&2
      echo "[stack]   expected: $RT_INC/infini/rt.h and lib*/libinfinirt.so" >&2
      echo "[stack]   build it first: PLATFORM=$PLATFORM ENV_ROOT=$ENV_ROOT bash scripts/build_stack.sh rt" >&2
      exit 1
    fi
    OPS_BUILD_DIR="$BUILD_ROOT/InfiniOps"
    if [ -f "$OPS_BUILD_DIR/CMakeCache.txt" ]; then
      cached_cxx="$(grep -E '^CMAKE_CXX_COMPILER:(FILEPATH|STRING)=' "$OPS_BUILD_DIR/CMakeCache.txt" | head -1 | cut -d= -f2- || true)"
      cached_rt_root="$(grep -E '^INFINI_RT_ROOT:(PATH|STRING)=' "$OPS_BUILD_DIR/CMakeCache.txt" | head -1 | cut -d= -f2- || true)"
      if [ "$PLATFORM" = "mars" ] && [ -n "$cached_cxx" ] && [ "$cached_cxx" != "$HTCC_WRAPPER" ]; then
        log_stack="[stack] InfiniOps build cache used compiler '$cached_cxx'; removing $OPS_BUILD_DIR to switch to htcc"
        echo "$log_stack"
        rm -rf "$OPS_BUILD_DIR"
      elif [ -n "$cached_rt_root" ] && [ "$cached_rt_root" != "$PREFIX" ]; then
        echo "[stack] InfiniOps build cache pointed at stale INFINI_RT_ROOT='$cached_rt_root'; removing $OPS_BUILD_DIR"
        rm -rf "$OPS_BUILD_DIR"
      elif grep -qE '^_INFINI_RT_INCLUDE_DIR:(PATH|FILEPATH)=.*-NOTFOUND' "$OPS_BUILD_DIR/CMakeCache.txt" 2>/dev/null; then
        echo "[stack] InfiniOps build cache had an unresolved InfiniRT include search; removing $OPS_BUILD_DIR"
        rm -rf "$OPS_BUILD_DIR"
      fi
    fi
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
      -DINFINI_RT_ROOT="$PREFIX" \
      -DINFINI_RT_INCLUDE_DIRS="$RT_INC" \
      -DINFINI_RT_LIBRARY="$RT_LIB" \
      "${OPS_FLAGS[@]}"
    ;;
esac
case "$STAGE" in
  ccl|all)
    build_component ccl InfiniCCL "$SRC/submodules/InfiniCCL" "${CCL_FLAGS[@]}"
    ;;
esac

echo "STACK_BUILD_OK prefix=$PREFIX platform=$PLATFORM stage=$STAGE"

#!/usr/bin/env bash
# Build portable gfx1151 ROCm 10.2 per-family engine plugins (libcrucible_qwen4.so, libcrucible_flashnext.so, libcrucible_glm5next.so, libcrucible_inkling2.so, libcrucible_deepseekv41.so)
# inside an Ubuntu 22.04 ROCm 10.2.0 container (glibc 2.35 <= 2.36, GCC 12 GLIBCXX <= 3.4.30, zero RPATH) or with
# an explicit host ROCm 10.2 toolchain (--rocm-dir) inside a Debian 12 bookworm container, and verify them with tools/m3c_link_gate.sh.
#
# Usage:
#   tools/build_release_plugins.sh --out OUT_DIR [--crucible-bin PATH] [--jobs N] [--image IMAGE] [--rocm-dir DIR] [--dry-run]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUT_DIR=""
CRUCIBLE_BIN=""
JOBS="${BUILD_JOBS:-4}"
ROCM_IMAGE="${ROCM_PLUGIN_IMAGE:-docker.io/rocm/dev-ubuntu-22.04:10.2.0-full}"
ROCM_DIR="${ROCM_PLUGIN_DIR:-}"
GPU_ARCH="${GPU_ARCH:-gfx1151}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: tools/build_release_plugins.sh --out OUT_DIR [--crucible-bin PATH] [--jobs N] [--image IMAGE] [--rocm-dir DIR] [--dry-run]

Builds portable libcrucible_qwen4.so, libcrucible_flashnext.so, libcrucible_glm5next.so, libcrucible_inkling2.so, and libcrucible_deepseekv41.so inside an Ubuntu 22.04 ROCm 10.2.0 container
(glibc 2.35 <= 2.36, GLIBCXX <= 3.4.30, CXXABI <= 1.3.13, zero RPATH/RUNPATH) and runs tools/m3c_link_gate.sh.
Pass --rocm-dir DIR to mount a host ROCm 10.2 toolchain (for example _rocm_sdk_devel) read-only at /rocm inside a slim bookworm image.
EOF
}

need_arg() {
  [ "$1" -ge 2 ] || { echo "error: $2 requires a value" >&2; usage >&2; exit 2; }
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out) need_arg "$#" "$1"; OUT_DIR="$2"; shift 2 ;;
    --crucible-bin) need_arg "$#" "$1"; CRUCIBLE_BIN="$2"; shift 2 ;;
    --jobs|-j) need_arg "$#" "$1"; JOBS="$2"; shift 2 ;;
    --image) need_arg "$#" "$1"; ROCM_IMAGE="$2"; shift 2 ;;
    --rocm-dir) need_arg "$#" "$1"; ROCM_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[ -n "$OUT_DIR" ] || { echo "error: --out OUT_DIR is required" >&2; usage >&2; exit 2; }
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "error: --jobs must be a positive integer (got $JOBS)" >&2; exit 2; }
[[ "$GPU_ARCH" =~ ^gfx[0-9a-f]+$ ]] || { echo "error: GPU_ARCH must match ^gfx[0-9a-f]+$ (got $GPU_ARCH)" >&2; exit 2; }
if [ -n "$CRUCIBLE_BIN" ] && [ ! -f "$CRUCIBLE_BIN" ]; then
  echo "error: --crucible-bin not found: $CRUCIBLE_BIN" >&2
  exit 2
fi
ROCM_ABS=""
if [ -n "$ROCM_DIR" ]; then
  if [ ! -d "$ROCM_DIR" ]; then
    echo "error: --rocm-dir not found: $ROCM_DIR" >&2
    exit 2
  fi
  ROCM_ABS="$(cd -- "$ROCM_DIR" && pwd -P)"
fi

RUNTIME="${CONTAINER_RUNTIME:-}"
if [ -z "$RUNTIME" ]; then
  if command -v podman >/dev/null 2>&1; then
    RUNTIME=podman
  elif command -v docker >/dev/null 2>&1; then
    RUNTIME=docker
  else
    echo "error: neither podman nor docker found on PATH" >&2
    exit 1
  fi
fi

if [ "$DRY_RUN" = 1 ]; then
  echo "DRY RUN: runtime=$RUNTIME image=$ROCM_IMAGE gpu_arch=$GPU_ARCH jobs=$JOBS"
  echo "  src: $ROOT"
  echo "  out: $OUT_DIR"
  if [ -n "$ROCM_ABS" ]; then
    echo "  rocm-dir: $ROCM_ABS -> /rocm"
  fi
  echo "  targets: libcrucible_qwen4.so, libcrucible_flashnext.so, libcrucible_glm5next.so, libcrucible_inkling2.so, libcrucible_deepseekv41.so (-DCRUCIBLE_EMBED_RPATH=OFF, g++-12)"
  if [ -n "$CRUCIBLE_BIN" ]; then
    echo "  link-gate: bash $ROOT/tools/m3c_link_gate.sh $CRUCIBLE_BIN $OUT_DIR/libcrucible_qwen4.so $OUT_DIR/libcrucible_flashnext.so $OUT_DIR/libcrucible_glm5next.so $OUT_DIR/libcrucible_inkling2.so $OUT_DIR/libcrucible_deepseekv41.so"
  fi
  exit 0
fi

mkdir -p -- "$OUT_DIR"
OUT_ABS="$(cd -- "$OUT_DIR" && pwd -P)"
case "$OUT_ABS" in
  / | "$HOME" | /tmp | /usr | /etc | /var | /opt)
    echo "error: refusing unsafe --out directory: $OUT_ABS" >&2
    exit 2
    ;;
esac

CONTAINER_SCRIPT=$(cat <<'EOS'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# Ubuntu 22.04 ships CMake 3.22 whose Ninja depfile parser fails on hipcc -MMD -MP depfiles; fetch pinned CMake 3.31.6.
apt-get install -y -qq --no-install-recommends curl ca-certificates ninja-build python3 g++-12 patchelf >/dev/null
CMAKE_VER="3.31.6"
CMAKE_TGZ="/tmp/cmake-${CMAKE_VER}-linux-x86_64.tar.gz"
CMAKE_SHA256="5a1133ff103c71eb5120e2cc3de922733e7d8a26a98ae716397e8676adb367bf"
curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VER}/cmake-${CMAKE_VER}-linux-x86_64.tar.gz" -o "$CMAKE_TGZ"
echo "${CMAKE_SHA256}  ${CMAKE_TGZ}" | sha256sum -c - >/dev/null
tar -xzf "$CMAKE_TGZ" --strip-components=1 -C /usr/local
rm -f -- "$CMAKE_TGZ"
export CXX=/usr/bin/g++-12
export CC=/usr/bin/gcc-12

for family in qwen4 flashnext glm5next inkling2 deepseekv41; do
  if [ "$family" = "qwen4" ]; then
    qflag="ON"
    target="crucible_plugin"
    so_name="libcrucible_qwen4.so"
  elif [ "$family" = "flashnext" ]; then
    qflag="OFF"
    target="crucible_plugin"
    so_name="libcrucible_flashnext.so"
  else
    qflag="OFF"
    target="crucible_plugin_${family}"
    so_name="libcrucible_${family}.so"
  fi
  dst="/out/${so_name}"
  tmp="/out/${so_name}.tmp"
  [ ! -L "$dst" ] || { echo "error: refusing symlink target $dst" >&2; exit 1; }
  bdir="/tmp/crucible-plugin-${family}"
  cmake_rocm=()
  if [ -n "${ROCM_MOUNT_PATH:-}" ]; then
    cmake_rocm=(-DROCM_PATH="${ROCM_MOUNT_PATH}")
  fi
  cmake -S /src -B "$bdir" -G Ninja \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DGPU_ARCH="$GPU_ARCH" \
    -DQWEN4_MODEL_TARGET="$qflag" \
    -DCRUCIBLE_EMBED_RPATH=OFF \
    "${cmake_rocm[@]}"
  ninja -C "$bdir" -j "$JOBS" "$target"
  rm -f -- "$tmp"
  cp -- "${bdir}/lib/${so_name}" "$tmp"
  # hipcc --hip-link injects RUNPATH=/opt/rocm/lib even with -DCRUCIBLE_EMBED_RPATH=OFF; strip it so runtime resolution
  # respects private .crucible/rocm-runtime/lib and LD_LIBRARY_PATH and passes tools/m3c_link_gate.sh.
  patchelf --remove-rpath "$tmp"
  chmod 755 "$tmp"
  if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ] && [ "$(id -u)" = 0 ] \
     && awk '$1 == 0 && $2 == 0 { ok = 1 } END { exit !ok }' /proc/self/uid_map 2>/dev/null; then
    chown "${HOST_UID}:${HOST_GID}" "$tmp" 2>/dev/null || true
  fi
  mv -f -- "$tmp" "$dst"
  rm -rf -- "$bdir"
done
EOS
)

EXTRA_ARGS=()
if [ -n "$ROCM_ABS" ]; then
  EXTRA_ARGS+=(-v "${ROCM_ABS}:/rocm:ro,z" -e "ROCM_MOUNT_PATH=/rocm")
fi

"$RUNTIME" run --rm \
  -v "${ROOT}:/src:ro,z" \
  -v "${OUT_ABS}:/out:z" \
  -e "GPU_ARCH=${GPU_ARCH}" \
  -e "JOBS=${JOBS}" \
  -e "HOST_UID=$(id -u)" \
  -e "HOST_GID=$(id -g)" \
  "${EXTRA_ARGS[@]}" \
  "$ROCM_IMAGE" \
  bash -c "$CONTAINER_SCRIPT"

if [ -n "$CRUCIBLE_BIN" ]; then
  bash "${ROOT}/tools/m3c_link_gate.sh" \
    "$CRUCIBLE_BIN" \
    "${OUT_ABS}/libcrucible_qwen4.so" \
    "${OUT_ABS}/libcrucible_flashnext.so" \
    "${OUT_ABS}/libcrucible_glm5next.so" \
    "${OUT_ABS}/libcrucible_inkling2.so" \
    "${OUT_ABS}/libcrucible_deepseekv41.so"
else
  echo "Built ${OUT_ABS}/libcrucible_qwen4.so, ${OUT_ABS}/libcrucible_flashnext.so, ${OUT_ABS}/libcrucible_glm5next.so, ${OUT_ABS}/libcrucible_inkling2.so, and ${OUT_ABS}/libcrucible_deepseekv41.so (pass --crucible-bin to run m3c_link_gate.sh)"
fi

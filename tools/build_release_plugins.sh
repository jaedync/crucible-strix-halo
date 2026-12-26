#!/usr/bin/env bash
# Build portable gfx1151 ROCm 10.2 per-family engine plugins
# inside an Ubuntu 22.04 ROCm 10.2.0 container (glibc 2.35 <= 2.36, GCC 12 GLIBCXX <= 3.4.30, zero RPATH) or with
# an explicit host ROCm 10.2 toolchain (--rocm-dir) inside a Debian 12 bookworm container, and verify them with tools/m3c_link_gate.sh.
#
# All selected families build inside ONE shared CMake/Ninja graph so xgrammar, crucible_constraint, crucible_host,
# crucible_c_api, and shared HIP TUs compile once and all family HIP TUs overlap across --jobs workers.
#
# Usage:
#   tools/build_release_plugins.sh --out OUT_DIR [--crucible-bin PATH] [--jobs N] [--image IMAGE]
#     [--rocm-dir DIR] [--cache-dir DIR] [--families LIST] [--dry-run]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUT_DIR=""
CRUCIBLE_BIN=""
JOBS="${BUILD_JOBS:-4}"
ROCM_IMAGE="${ROCM_PLUGIN_IMAGE:-docker.io/rocm/dev-ubuntu-22.04:10.2.0-full}"
ROCM_DIR="${ROCM_PLUGIN_DIR:-}"
CACHE_DIR="${CRUCIBLE_PLUGIN_CACHE_DIR:-}"
FAMILIES_ARG=""
FAMILIES_SET=0
GPU_ARCH="${GPU_ARCH:-gfx1151}"
DRY_RUN=0
ALL_FAMILIES=(qwen4 flashnext glm5next inkling2 deepseekv41 nemochonk muse_glimmer hy4flash)

usage() {
  cat <<'EOF'
Usage: tools/build_release_plugins.sh --out OUT_DIR [--crucible-bin PATH] [--jobs N] [--image IMAGE] [--rocm-dir DIR] [--cache-dir DIR] [--families LIST] [--dry-run]

Builds the plugins in one unified CMake/Ninja build inside an Ubuntu 22.04 ROCm 10.2.0 container
(glibc 2.35 <= 2.36, GLIBCXX <= 3.4.30, CXXABI <= 1.3.13, zero RPATH/RUNPATH) and runs tools/m3c_link_gate.sh.
Pass --rocm-dir DIR to mount a host ROCm 10.2 toolchain (for example _rocm_sdk_devel) read-only at /rocm inside a slim bookworm image.
Pass --cache-dir DIR to persist the verified CMake tarball and host C++ ccache across runs (hipcc stays uncached and direct).
Pass --families LIST (comma-separated) to build a subset of families.
EOF
  local all_plugins=()
  local fam
  for fam in "${ALL_FAMILIES[@]}"; do
    all_plugins+=("libcrucible_${fam}.so")
  done
  echo "Plugins: ${all_plugins[*]}"
}

need_arg() {
  [ "$1" -ge 2 ] || { echo "error: $2 requires a value" >&2; usage >&2; exit 2; }
}

check_safe_dir() {
  local flag="$1"
  local raw="$2"
  local clean="$raw"
  while [[ "$clean" == */ && "$clean" != "/" ]]; do
    clean="${clean%/}"
  done
  if [ -L "$clean" ]; then
    echo "error: refusing symlink ${flag} directory: ${raw}" >&2
    exit 2
  fi
  local norm
  if [ -d "$clean" ]; then
    norm="$(cd -- "$clean" && pwd -P)"
  elif command -v realpath >/dev/null 2>&1; then
    norm="$(realpath -m -- "$clean")"
  else
    norm="$clean"
  fi
  case "$norm" in
    / | /tmp | /usr | /etc | /var | /opt)
      echo "error: refusing unsafe ${flag} directory: ${norm}" >&2
      exit 2
      ;;
  esac
  if [ -n "${HOME:-}" ] && [ "$norm" = "$HOME" ]; then
    echo "error: refusing unsafe ${flag} directory: ${norm}" >&2
    exit 2
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out) need_arg "$#" "$1"; OUT_DIR="$2"; shift 2 ;;
    --crucible-bin) need_arg "$#" "$1"; CRUCIBLE_BIN="$2"; shift 2 ;;
    --jobs|-j) need_arg "$#" "$1"; JOBS="$2"; shift 2 ;;
    --image) need_arg "$#" "$1"; ROCM_IMAGE="$2"; shift 2 ;;
    --rocm-dir) need_arg "$#" "$1"; ROCM_DIR="$2"; shift 2 ;;
    --cache-dir) need_arg "$#" "$1"; CACHE_DIR="$2"; shift 2 ;;
    --families) need_arg "$#" "$1"; FAMILIES_ARG="$2"; FAMILIES_SET=1; shift 2 ;;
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
check_safe_dir "--out" "$OUT_DIR"

ROCM_ABS=""
if [ -n "$ROCM_DIR" ]; then
  if [ ! -d "$ROCM_DIR" ]; then
    echo "error: --rocm-dir not found: $ROCM_DIR" >&2
    exit 2
  fi
  ROCM_ABS="$(cd -- "$ROCM_DIR" && pwd -P)"
fi

if [ -n "$CACHE_DIR" ]; then
  check_safe_dir "--cache-dir" "$CACHE_DIR"
fi

FAMILIES=()
if [ "$FAMILIES_SET" = 1 ]; then
  if [ -z "$FAMILIES_ARG" ]; then
    echo "error: --families must list at least one family" >&2
    exit 2
  fi
  IFS=',' read -r -a requested_families <<< "$FAMILIES_ARG"
  if [ "${#requested_families[@]}" -eq 0 ]; then
    echo "error: --families must list at least one family" >&2
    exit 2
  fi
  for req in "${requested_families[@]}"; do
    valid=0
    for known in "${ALL_FAMILIES[@]}"; do
      if [ "$req" = "$known" ]; then
        valid=1
        break
      fi
    done
    if [ "$valid" -ne 1 ]; then
      echo "error: unknown family in --families: '$req' (valid: ${ALL_FAMILIES[*]})" >&2
      exit 2
    fi
    dup=0
    for existing in "${FAMILIES[@]}"; do
      if [ "$existing" = "$req" ]; then
        dup=1
        break
      fi
    done
    [ "$dup" -eq 0 ] && FAMILIES+=("$req")
  done
else
  FAMILIES=("${ALL_FAMILIES[@]}")
fi

PLUGINS=()
for family in "${FAMILIES[@]}"; do
  PLUGINS+=("libcrucible_${family}.so")
done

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
  if [ -n "$CACHE_DIR" ]; then
    echo "  cache-dir: $CACHE_DIR -> /cache"
  fi
  echo "  targets: ${PLUGINS[*]} (unified Ninja build, -DCRUCIBLE_EMBED_RPATH=OFF, g++-12)"
  if [ -n "$CRUCIBLE_BIN" ]; then
    echo "  link-gate: bash $ROOT/tools/m3c_link_gate.sh $CRUCIBLE_BIN ${PLUGINS[*]/#/"$OUT_DIR"/}"
  fi
  exit 0
fi

mkdir -p -- "$OUT_DIR"
OUT_ABS="$(cd -- "$OUT_DIR" && pwd -P)"
check_safe_dir "--out" "$OUT_ABS"

CACHE_ABS=""
if [ -n "$CACHE_DIR" ]; then
  mkdir -p -- "$CACHE_DIR"
  CACHE_ABS="$(cd -- "$CACHE_DIR" && pwd -P)"
  check_safe_dir "--cache-dir" "$CACHE_ABS"
fi

CONTAINER_SCRIPT=$(cat <<'EOS'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
APT_OPTS=(
  -o Acquire::Retries=3
  -o Acquire::http::Timeout=20
  -o Acquire::https::Timeout=20
  -o Acquire::ForceIPv4=true
)
apt-get update -qq "${APT_OPTS[@]}"
# Ubuntu 22.04 ships CMake 3.22 whose Ninja depfile parser fails on hipcc -MMD -MP depfiles; fetch pinned CMake 3.31.6.
EXTRA_PKGS=()
if [ -n "${CACHE_MOUNT_PATH:-}" ]; then
  EXTRA_PKGS+=(ccache)
fi
apt-get install -y -qq --no-install-recommends "${APT_OPTS[@]}" \
  curl ca-certificates ninja-build python3 g++-12 patchelf "${EXTRA_PKGS[@]}" >/dev/null

is_real_root=0
if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ] && [ "$(id -u)" = 0 ] \
   && awk '$1 == 0 && $2 == 0 { ok = 1 } END { exit !ok }' /proc/self/uid_map 2>/dev/null; then
  is_real_root=1
fi

bdir="/tmp/crucible-plugin-build"
cache_tmp=""
cleanup() {
  rm -rf -- "$bdir"
  [ -n "${cache_tmp:-}" ] && rm -f -- "$cache_tmp"
  if [ "$is_real_root" = 1 ] && [ -n "${CCACHE_DIR:-}" ] && [ -d "${CCACHE_DIR}" ]; then
    chown -R "${HOST_UID}:${HOST_GID}" "${CCACHE_DIR}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

CMAKE_VER="3.31.6"
CMAKE_NAME="cmake-${CMAKE_VER}-linux-x86_64.tar.gz"
CMAKE_SHA256="5a1133ff103c71eb5120e2cc3de922733e7d8a26a98ae716397e8676adb367bf"
CMAKE_TGZ="/tmp/${CMAKE_NAME}"
if [ -n "${CACHE_MOUNT_PATH:-}" ] && [ -f "${CACHE_MOUNT_PATH}/${CMAKE_NAME}" ] \
   && echo "${CMAKE_SHA256}  ${CACHE_MOUNT_PATH}/${CMAKE_NAME}" | sha256sum -c - >/dev/null 2>&1; then
  tar -xzf "${CACHE_MOUNT_PATH}/${CMAKE_NAME}" --strip-components=1 -C /usr/local
else
  curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VER}/${CMAKE_NAME}" -o "$CMAKE_TGZ"
  echo "${CMAKE_SHA256}  ${CMAKE_TGZ}" | sha256sum -c - >/dev/null
  tar -xzf "$CMAKE_TGZ" --strip-components=1 -C /usr/local
  if [ -n "${CACHE_MOUNT_PATH:-}" ]; then
    mkdir -p -- "${CACHE_MOUNT_PATH}"
    cache_tmp="$(mktemp "${CACHE_MOUNT_PATH}/${CMAKE_NAME}.tmp.XXXXXX")"
    cp -- "$CMAKE_TGZ" "$cache_tmp"
    [ "$is_real_root" = 1 ] && chown "${HOST_UID}:${HOST_GID}" "$cache_tmp" 2>/dev/null || true
    mv -f -- "$cache_tmp" "${CACHE_MOUNT_PATH}/${CMAKE_NAME}"
    cache_tmp=""
  fi
  rm -f -- "$CMAKE_TGZ"
fi

export CXX=/usr/bin/g++-12
export CC=/usr/bin/gcc-12

cmake_extra=()
if [ -n "${ROCM_MOUNT_PATH:-}" ]; then
  cmake_extra+=(-DROCM_PATH="${ROCM_MOUNT_PATH}")
fi
if [ -n "${CACHE_MOUNT_PATH:-}" ]; then
  # Cache only pure-host C++ TUs (xgrammar, crucible_host, crucible_c_api, plugin_v1.cc); hipcc remains direct.
  export CCACHE_DIR="${CACHE_MOUNT_PATH}/ccache"
  export CCACHE_COMPILERCHECK=content
  export CCACHE_NOHASHDIR=true
  export CCACHE_BASEDIR=/src
  mkdir -p -- "$CCACHE_DIR"
  cmake_extra+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

cmake -S /src -B "$bdir" -G Ninja \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DGPU_ARCH="$GPU_ARCH" \
  -DQWEN4_MODEL_TARGET=OFF \
  -DCRUCIBLE_EMBED_RPATH=OFF \
  "${cmake_extra[@]}"

# Order single-TU heavy family plugins ahead of the multi-TU Flash-Next/Qwen4 sets so Ninja launches long poles at t=0.
ordered_targets=()
for family in nemochonk deepseekv41 glm5next muse_glimmer inkling2 hy4flash qwen4 flashnext; do
  for wanted in "$@"; do
    if [ "$wanted" = "$family" ]; then
      if [ "$family" = hy4flash ] && ! ninja -C "$bdir" -t query crucible_plugin_hy4flash >/dev/null 2>&1; then
        echo 'error: CMake lacks crucible_plugin_hy4flash. Use --families for a partial build.' >&2
        exit 1
      fi
      if [ "$family" = "flashnext" ]; then
        ordered_targets+=(crucible_plugin)
      else
        ordered_targets+=("crucible_plugin_${family}")
      fi
      break
    fi
  done
done

ninja -C "$bdir" -j "$JOBS" "${ordered_targets[@]}"

for family in "$@"; do
  so_name="libcrucible_${family}.so"
  dst="/out/${so_name}"
  tmp="/out/${so_name}.tmp"
  [ ! -L "$dst" ] || { echo "error: refusing symlink target $dst" >&2; exit 1; }
  rm -f -- "$tmp"
  cp -- "${bdir}/lib/${so_name}" "$tmp"
  # hipcc --hip-link injects RUNPATH=/opt/rocm/lib even with -DCRUCIBLE_EMBED_RPATH=OFF; strip it so runtime resolution
  # respects private .crucible/rocm-runtime/lib and LD_LIBRARY_PATH and passes tools/m3c_link_gate.sh.
  patchelf --remove-rpath "$tmp"
  chmod 755 "$tmp"
  if [ "$is_real_root" = 1 ]; then
    chown "${HOST_UID}:${HOST_GID}" "$tmp" 2>/dev/null || true
  fi
  mv -f -- "$tmp" "$dst"
done

if [ -n "${CACHE_MOUNT_PATH:-}" ] && command -v ccache >/dev/null 2>&1; then
  ccache -s || true
fi
EOS
)

EXTRA_ARGS=()
if [ -n "$ROCM_ABS" ]; then
  EXTRA_ARGS+=(-v "${ROCM_ABS}:/rocm:ro,z" -e "ROCM_MOUNT_PATH=/rocm")
fi
if [ -n "$CACHE_ABS" ]; then
  EXTRA_ARGS+=(-v "${CACHE_ABS}:/cache:z" -e "CACHE_MOUNT_PATH=/cache")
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
  bash -c "$CONTAINER_SCRIPT" -- "${FAMILIES[@]}"

if [ -n "$CRUCIBLE_BIN" ]; then
  bash "${ROOT}/tools/m3c_link_gate.sh" "$CRUCIBLE_BIN" "${PLUGINS[@]/#/"$OUT_ABS"/}"
else
  echo "Built ${PLUGINS[*]} in $OUT_ABS (pass --crucible-bin to run m3c_link_gate.sh)"
fi

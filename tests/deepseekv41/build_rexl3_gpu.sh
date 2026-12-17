#!/usr/bin/env bash
# Build in the configured tree so the standalone test uses the plugin's HIP flags and link dependencies.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build=$(realpath "${1:-build}")
rocm=$(awk -F= '/^ROCM_PATH:PATH=/{print $2}' "$build/CMakeCache.txt")
hipcc=$(awk -F= '/^HIPCC:FILEPATH=/{print $2}' "$build/CMakeCache.txt")
name=test_deepseekv41_rexl3_v0452_gpu
cmake --build "$build" --target crucible_deepseekv41_vision_kernels crucible_host -j2
mkdir -p "$build/bin"
flags=(--offload-arch=gfx1151 --rocm-path="$rocm")
"$hipcc" "${flags[@]}" -std=c++20 -O3 -fPIC -DMODULAR_BUILD=1 -I"$rocm/include" \
  -ffile-prefix-map="$root"=. -ffile-prefix-map="$rocm"=/opt/rocm -ffile-prefix-map="$build"=build \
  -c "$root/tests/deepseekv41/$name.hip" -o "$build/hip_objs/$name.o"
"$hipcc" "${flags[@]}" "$build/hip_objs/$name.o" "$build/hip_objs/deepseekv41_vision_kernels_tu.hip.o" \
  "$build/libcrucible_host.a" -fno-rtlib-add-rpath -ldl -pthread -o "$build/bin/$name"

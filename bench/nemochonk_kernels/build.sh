#!/usr/bin/env bash
# Run from the repository root with ROCm 10.2 Clang and hipcc on PATH.
set -euo pipefail
out=${1:?usage: build.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
bench=bench/nemochonk_kernels
tests=tests/nemochonk
flags=(-std=c++20 -I. -Wall -Wextra -Werror -ffp-contract=off)
hip=(-O3 --offload-arch=gfx1151 "${flags[@]}")
for test in formats gdp_host dsa_host huffman_test mx8_host; do
  clang++ "${flags[@]}" -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined,leak \
    -fno-sanitize-recover=all "$tests/kernel_$test.cc" -o "$out/host_$test"
  for mode in 0 1; do
    ASAN_OPTIONS=detect_leaks=1 CRUCIBLE_EXACT=$mode "$out/host_$test"
  done
done
for test in linear gdp dsa mx8; do
  for mode in 0 1; do
    hipcc "${hip[@]}" -DCRUCIBLE_EXACT=$mode "$tests/kernel_$test.hip" -o "$out/$test$mode"
    python3 tools/kernel_regs.py check-spills --strict "$out/$test$mode"
  done
  hipcc "${hip[@]}" --cuda-device-only -S "$tests/kernel_$test.hip" -o "$out/$test.s"
done
for test in linear huffman mx8 trunk; do
  hipcc "${hip[@]}" "$bench/$test.hip" -o "$out/${test}_bench"
  python3 tools/kernel_regs.py check-spills --strict "$out/${test}_bench"
done
# Require both instruction families and the cold cache controls in actual ISA.
grep -q v_wmma_f32_16x16x16_f16 "$out/linear.s"
grep -q v_wmma_f32_16x16x16_bf16 "$out/linear.s"
for test in linear gdp dsa mx8; do
  grep -Eq 'buffer_load_.*slc dlc' "$out/$test.s"
done

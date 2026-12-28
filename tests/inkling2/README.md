# Inkling 2 GPU checks

Parent: [tests/README.md](../README.md).
See [engine/model/inkling2/README.md](../../engine/model/inkling2/README.md) for the module charter.

Use a `gfx1151` GPU with Wave32 and match the HIP runtime to the compiler.
The benchmark uses synthetic data and allocates two 4 GiB arenas for the draft comparison.

## Build

Start in the repository root. Set `ROCM_PATH` to the ROCm root and `OUT` to an empty build directory outside the repository.
Use the same compiler for both arms.

```bash
set -euo pipefail
mkdir -p "$OUT/base"
git archive c2ff412e engine | tar -x -C "$OUT/base"
cc="$ROCM_PATH/bin/hipcc"
flags=(-O3 -std=c++20 --offload-arch=gfx1151 --rocm-path="$ROCM_PATH"
       -DMODULAR_BUILD=1 -DMODULAR_SKIP_SHARED_GLOBALS=1)
"$cc" "${flags[@]}" -I. -c engine/exl3/head_screen_tu.hip -o "$OUT/head.o"
for name in kv_format_gpu flash_attn gpu_parity mtp_gpu exl3_gpu dflash_gpu; do
  "$cc" "${flags[@]}" -I. "tests/inkling2/test_inkling2_$name.hip" -x none "$OUT/head.o" -o "$OUT/$name"
done
src=tests/inkling2/bench_inkling2.hip
"$cc" "${flags[@]}" -I"$OUT/base" -Dinkling2=inkling2_before -DINKLING_BASELINE -c "$src" -o "$OUT/base.o"
"$cc" "${flags[@]}" -I. -c "$src" -o "$OUT/new.o"
"$cc" --offload-arch=gfx1151 --rocm-path="$ROCM_PATH" "$OUT/new.o" "$OUT/base.o" "$OUT/head.o" -o "$OUT/bench"
cmake -S . -B "$OUT/plugin" -G Ninja -DROCM_PATH="$ROCM_PATH" -DHIPCC="$cc"
cmake --build "$OUT/plugin" --target crucible_plugin_inkling2 inkling2_plugin_abi_test test_inkling2_prefix_cache_gpu
python3 tools/kernel_regs.py show "$OUT/plugin/lib/libcrucible_inkling2.so"
```

## Run

Use an exclusive GPU interval. Set `SCLK` to the GPU's `pp_dpm_sclk` file for clock readings.

```bash
export CRUCIBLE_EXACT=1
"$OUT/kv_format_gpu"
"$OUT/flash_attn"
"$OUT/gpu_parity"
"$OUT/mtp_gpu"
"$OUT/exl3_gpu"
"$OUT/dflash_gpu"
"$OUT/plugin/inkling2_plugin_abi_test" "$OUT/plugin/lib/libcrucible_inkling2.so" --gpu
"$OUT/plugin/bin/test_inkling2_prefix_cache_gpu"
"$OUT/bench" "$SCLK"
```

`test_inkling2_prefix_cache_gpu` serves each turn from the conversation cache and again with `cache_control: "bypass"`.
It compares all logit rows. With `CRUCIBLE_EXACT=1`, cached and cold logits match bit for bit.
Pass `--checkpoint DIR` and `--dflash DIR` to run the same check on an Inkling-2-Mini pack.
In fast mode, kernels round differently by pass width, so cached and cold turns can differ.
The test measures the spread between two cold runs of different pass widths and bounds cached turns to twice that spread.
All output tokens must match. `equal passes` and `live continuation` match bit for bit in both modes.

## Benchmark cases

Pass a second argument to `$OUT/bench` to select one case; omitting it runs all nine cases.
Pass `cold` to run the four block-FP cases with one call per sample after a 96 MiB flush read outside the timer.
Arm A uses the `c2ff412e` headers and arm B uses the current headers with the same seed.
The harness verifies output bytes before and after four ABBA cycles and reports wall time in microseconds per call.
Use the median of the eight adjacent A/B time ratios per case. The clock reading follows each sample.

- `attn`: one full-attention visit at layer 17, comparing Q, K, V, and the MLP message.
- `exl3`: eight routed `K=4` experts, comparing all gate and up outputs.
- `nv-gu`, `nv-down`, `mx-gu`, `mx-down`: eight active Mini experts comparing expanded FP32 reference weights against packed kernel decode.
- `draft7`: all three draft layers, 1,024 context positions, eight block positions, and a 200,058-row BF16 head, comparing seven tokens, final recurrent state, and last logits.
- `draft1`: first token for a one-token request (arm A computes seven and trims; arm B runs one recurrent step).
- `rollback8`: capture and restore eight positions across a ring wrap, overwriting pools outside the timer.

These are component measurements, not end-to-end generation throughput or model quality tests.

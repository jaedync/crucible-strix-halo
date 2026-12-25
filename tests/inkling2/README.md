# Inkling 2 GPU checks

Use a gfx1151 GPU with Wave32. Run the tests with the same HIP runtime as the compiler.
The benchmark uses synthetic data and allocates two 4 GiB arenas for the draft comparison.

## Build

Start in the repository root. Set `ROCM_PATH` to the selected ROCm root.
Set `OUT` to an empty build directory outside the repository.
Use the same compiler for both arms.

```bash
set -euo pipefail
mkdir -p "$OUT/base"
git archive c2ff412e engine | tar -x -C "$OUT/base"
cc="$ROCM_PATH/bin/hipcc"
flags=(-O3 -std=c++20 --offload-arch=gfx1151 --rocm-path="$ROCM_PATH"
       -DMODULAR_BUILD=1 -DMODULAR_SKIP_SHARED_GLOBALS=1)
"$cc" "${flags[@]}" -I. -c engine/exl3/head_screen_tu.hip -o "$OUT/head.o"
for name in kv_format_gpu gpu_parity mtp_gpu exl3_gpu dflash_gpu; do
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
"$OUT/gpu_parity"
"$OUT/mtp_gpu"
"$OUT/exl3_gpu"
"$OUT/dflash_gpu"
"$OUT/plugin/inkling2_plugin_abi_test" "$OUT/plugin/lib/libcrucible_inkling2.so" --gpu
"$OUT/plugin/bin/test_inkling2_prefix_cache_gpu"
"$OUT/bench" "$SCLK"
```

`test_inkling2_prefix_cache_gpu` serves each turn from the conversation cache and again with `cache_control: "bypass"`.
It compares all logit rows. With `CRUCIBLE_EXACT=1` they must be equal bit for bit.
Use `--checkpoint DIR` and `--dflash DIR` to run the same check on an Inkling-2-Mini pack.
In fast mode the kernels round differently for each pass width, so a cached and a cold turn of a real pack can differ.
The test measures the difference of two cold runs with different passes, and allows the cached turns twice as much.
All tokens must be equal. Two checks must be equal bit for bit in both modes: `equal passes` and `live continuation`.

The second benchmark argument selects one case. The default runs all nine cases.
Use `cold` for the four block FP cases with one call per sample.
This mode reads 96 MiB of unrelated data before each call, outside the timer.
A uses the original headers. B uses the current headers. Each case uses the same seed in both arms.
The benchmark checks the output bytes before and after four ABBA cycles.
It measures wall time in microseconds per call, including launch and synchronization costs.
Use the median of the eight adjacent A/B time ratios for each case.
The clock sample follows each measurement. It is not a time average.

- `attn`: one full-attention visit at layer 17. The test compares Q, K, V and the MLP message.
- `exl3`: eight routed K=4 experts. The test compares all gate and up outputs.
- `nv-gu`, `nv-down`, `mx-gu`, `mx-down`: the reference uses expanded FP32 weights. Setup excludes expansion and de-interleaving.
  The packed arm decodes the same values in the kernel. Each arm uses eight active experts with Mini dimensions.
- `draft7`: all three draft layers, 1,024 context positions, eight block positions and a 200,058-row BF16 output head.
  Compare all seven tokens, the final recurrent state and the last logits.
- `draft1`: compare the first token for a one-token request. A computes all seven before trimming. B runs one recurrent step.
- `rollback8`: capture and restore eight positions across a ring wrap. The parity check overwrites the pools outside the timer.

These are component measurements. They do not measure total generation speed or model quality.

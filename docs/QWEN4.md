# Qwen4-35B-A3B-FP8

Crucible supports `Qwen/Qwen4-35B-A3B-FP8` natively (FP8 E4M3FN 128x128 block-scaled routed MoE + BF16 dense + FP8/BF16
PLE) on AMD Strix Halo (`gfx1151`), including Qwen4 control-token chat encoding, reasoning effort (`off`, `low`,
`medium`, `high`, `xhigh`), XML tool-call parsing, and MTP speculative decoding with a zero-copy BF16 64K draft head.

## Build the Qwen4 engine

Build `build/engine/crucible-qwen4` from source with Make or CMake/Ninja:

```sh
make qwen4-engine
```

Or with CMake and Ninja (parallel multi-TU build):

```sh
cmake -S . -B build/qwen4 -G Ninja -DQWEN4_MODEL_TARGET=ON
ninja -C build/qwen4 crucible_qwen4
cp build/qwen4/bin/crucible-qwen4 build/engine/crucible-qwen4
```

You can also download the prebuilt `crucible-qwen4` binary from the `v0.41.2` GitHub release assets.

## Download the weights and start the server

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
CRUCIBLE_PLE_HOST=1 python3 -m server ~/models/Qwen4-35B-A3B-FP8 --port 8790
```

`python3 -m server` detects Qwen4 from `config.json`, selects `build/engine/crucible-qwen4`, sets the default model ID
to `qwen4-35b-a3b`, and enables the 1M native context limit.

## Measured results (v0.41.2 vs Day-0 v0.41.1)

Measured on Radeon 8060S (128 GB, ROCm 7.2.4, `CRUCIBLE_PLE_HOST=1`):

| Metric | Day-0 v0.41.1 | v0.41.2 | Gain |
|---|---:|---:|---:|
| GPU payload / host-mapped FP8 PLE | 39.17 GB / 20.48 GB | 39.17 GB / 20.48 GB | 85.6 GB free |
| Model load (warm / cold) | 2.0 s / 6.3 s | 2.0 s / 6.3 s | unchanged |
| Serial decode (`--spec 0`) | 24.03 tok/s | **31.22 tok/s** | **+29.9%** |
| Coding/thinking MTP (`--spec 7`) | 35.31 tok/s | **49.06 tok/s** | **+38.9%** |
| High-accept 4K MTP (`--spec 7`) | 46.06 tok/s | **65.47 tok/s** | **+42.1%** |
| 4K bulk prefill (BF16 + FP8 WMMA) | 1,368 tok/s | 1,364 tok/s | unchanged |

All Qwen4 kernels compile with zero scratch and zero register spills (`SCRATCH=0`, `VSPILL=0`, `SSPILL=0`).
Further roofline optimizations and BF16 KL verification follow in `v0.41.3`.

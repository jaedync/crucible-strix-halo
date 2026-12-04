# Qwen4-35B-A3B-FP8

Crucible v0.41.1 adds native FP8 and BF16 support for `Qwen/Qwen4-35B-A3B-FP8` on AMD Strix Halo (`gfx1151`),
including Qwen4 control-token chat encoding, reasoning effort (`off`, `low`, `medium`, `high`, `xhigh`),
XML tool-call parsing, and MTP speculative decoding.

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

You can also download the prebuilt `crucible-qwen4` binary from the `v0.41.1` GitHub release assets.

## Download the weights and start the server

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
CRUCIBLE_PLE_HOST=1 python3 -m server ~/models/Qwen4-35B-A3B-FP8 --port 8790
```

`python3 -m server` detects Qwen4 from `config.json`, selects `build/engine/crucible-qwen4`, sets the default model ID
to `qwen4-35b-a3b`, and enables the 1M native context limit.

## Day-0 measurements (v0.41.1)

Measured on Radeon 8060S (128 GB, ROCm 7.2.4, `CRUCIBLE_PLE_HOST=1`):

| Metric | Day-0 v0.41.1 |
|---|---|
| GPU payload / host-mapped FP8 PLE | 39.17 GB / 20.48 GB (85.6 GB free) |
| Model load (warm / cold) | 2.0 s / 6.3 s |
| Serial decode (`--spec 0`) | 24.6 to 27.6 tok/s |
| MTP speculation (`--spec 7`, exact) | 35.3 to 46.1 tok/s |
| 4K bulk prefill (BF16 + FP8 WMMA) | 1,368 tok/s |

All 33 Qwen4 kernels compile with zero scratch and zero register spills. Serial decode and `--spec 7` MTP match
bit-for-bit. Kernel throughput optimizations follow in `v0.41.2`.

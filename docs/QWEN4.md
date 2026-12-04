# Qwen4-35B-A3B

Crucible supports both `Qwen/Qwen4-35B-A3B-FP8` (native FP8 E4M3FN 128x128 block-scaled routed MoE + BF16 dense +
FP8/BF16 PLE) and Qwen4 EXL3 checkpoints (`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq`, 4.08 bpw EXL3 + 4-bit EXL3 PLE) on
AMD Strix Halo (`gfx1151`). Support includes Qwen4 control-token chat encoding, reasoning effort (`off`, `low`,
`medium`, `high`, `xhigh`), XML tool-call parsing, and MTP speculative decoding with a GPU-quantized draft head.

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

You can also download the prebuilt `crucible-qwen4` binary from the `v0.41.5` GitHub release assets.

## Download the weights and start the server

For native FP8:

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
CRUCIBLE_PLE_HOST=1 python3 -m server ~/models/Qwen4-35B-A3B-FP8 --port 8790
```

For EXL3 4.08bpw:

```sh
hf download heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq --local-dir ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq
CRUCIBLE_PLE_HOST=1 python3 -m server ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq --port 8790
```

`python3 -m server` detects Qwen4 from `config.json`, selects `build/engine/crucible-qwen4`, sets the default model ID
to `qwen4-35b-a3b`, and enables the 1M native context limit. If `mtp_fc_hidden_bf16.safetensors` is placed in a Qwen4
EXL3 model folder, the engine loads it automatically for higher MTP acceptance.

## Measured results (v0.41.5)

Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, `CRUCIBLE_PLE_HOST=1`):

### Qwen/Qwen4-35B-A3B-FP8

| Metric | Day-0 v0.41.1 | v0.41.2 | v0.41.5 | Gain vs v0.41.1 |
|---|---:|---:|---:|---:|
| Serial decode (`--spec 0`) | 24.03 tok/s | 31.22 tok/s | **37.0 to 38.3 tok/s** | **+59%** |
| Coding/thinking MTP (`--spec 7`) | 35.31 tok/s | 49.06 tok/s | **68.78 tok/s** | **+95%** |
| High-accept 4K MTP (`--spec 7`) | 46.06 tok/s | 65.47 tok/s | **87.19 tok/s** | **+89%** |

With `--mtp-prefix 0`, high-accept 4K FP8 MTP reaches `99.34 tok/s`. All outputs keep bit-exact greedy parity.

### heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq (EXL3 4.08bpw, K4 PLE)

| Metric | v0.41.5 |
|---|---:|
| Serial decode (`--spec 0`) | **68.91 tok/s** |
| Coding MTP (`--spec 7`, BF16 `mtp.fc_hidden`) | **120.40 tok/s** (75.0% accept) |
| High-accept 4K MTP (`--mtp-prefix 256` / `0`) | **139.72 tok/s** / **149.02 tok/s** |
| 4K bulk prefill | **3,421 to 3,424 tok/s** |
| Greedy parity vs FP8 | **64/64 identical tokens** (`KL = 0.087`) |

All Qwen4 kernels compile with zero scratch and zero register spills (`SCRATCH=0`, `VSPILL=0`, `SSPILL=0`).

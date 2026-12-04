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

`install.sh` and `./crucible update` install the prebuilt `build/engine/crucible-qwen4` binary alongside
`build/engine/crucible` automatically (verified by SHA-256 against `SHA256SUMS` and the release manifest). You can
also download `crucible-qwen4` directly from the `v0.41.8` GitHub release assets.

## Download the weights and start the server

For native FP8:

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
CRUCIBLE_PLE_HOST=1 python3 -m server ~/models/Qwen4-35B-A3B-FP8 \
  --port 8790 --ctx 131072 --conversation-cache-mib 9700 --host-reserve-mib 11264
```

For EXL3 4.08bpw:

```sh
hf download heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq --local-dir ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq
python3 tools/fetch_qwen4_mtp_bf16.py ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq
CRUCIBLE_PLE_HOST=1 python3 -m server ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq \
  --port 8790 --ctx 131072 --conversation-cache-mib 9700 --host-reserve-mib 11264
```

`python3 -m server` detects Qwen4 from `config.json`, selects `build/engine/crucible-qwen4`, sets the default model ID
to `qwen4-35b-a3b`, prepends `.crucible/rocm-runtime/lib` automatically when a private ROCm runtime is installed, and
allows native RoPE context up to 1M tokens without YaRN. Pass `--ctx` explicitly to raise the session context above
the default `32768` (for example `--ctx 131072` or `--ctx 262144`; avoid `--ctx 1048576` unless you need full 1M
context, as it allocates ~35 GB of KV cache per slot). Leave `CRUCIBLE_DRAFT_HEAD` unset so Qwen4 uses the fast
adaptive `q2` draft head instead of the larger `exl3` draft head.

`tools/fetch_qwen4_mtp_bf16.py` uses HTTP Range requests to fetch only the 8.4 MB BF16 `mtp.fc_hidden.weight` tensor
from `Qwen/Qwen4-35B-A3B-FP8` into `mtp_fc_hidden_bf16.safetensors` (or extracts it offline with `--from-local DIR`).
`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` quantizes `mtp.fc_hidden` to 5-bit EXL3, which lowers MTP acceptance; adding
this 8.4 MB file restores 75% to 96% MTP acceptance and 120 to 149 tok/s decode.

## Measured results (v0.41.5)

Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, `CRUCIBLE_PLE_HOST=1`):

### Qwen/Qwen4-35B-A3B-FP8

| Metric | Day-0 v0.41.1 | v0.41.2 | v0.41.5 | Gain vs v0.41.1 |
|---|---:|---:|---:|---:|
| Serial decode (`--spec 0`) | 24.03 tok/s | 31.22 tok/s | **37.0 to 38.3 tok/s** | **+54% to +59%** |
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

### Cold long-context server runs (EXL3 4.08bpw, `python3 -m server --ctx 135168 --streams 1 --prefill 4096`)

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/qwen4-prefill-by-context-dark.svg"><img src="img/qwen4-prefill-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B cold prefill by context length, in tokens per second: 4.08 bpw EXL3 from 3,523 at 32K to 3,530 at 64K and 3,382 at 130K. v0.41.5, Dec 4, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/qwen4-decode-by-context-dark.svg"><img src="img/qwen4-decode-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B decode by context length, in tokens per second: 4.08 bpw EXL3 from 95.4 at 32K to 90.0 at 64K and 86.7 at 130K. v0.41.5, Dec 4, 2026."></picture>
</p>

| Context length | Cold prefill time | Cold prefill speed | Decode speed (128 tok, MTP) |
|---:|---:|---:|---:|
| 32,692 tokens | 9.28 s | **3,523 tok/s** | **95.4 tok/s** |
| 65,492 tokens | 18.55 s | **3,530 tok/s** | **90.0 tok/s** |
| 130,929 tokens | 38.72 s | **3,382 tok/s** | **86.7 tok/s** |

End-to-end HTTP serving with `--vision` (EXL3 K6 vision tower, two 64K sessions, 89.7 GB free device memory) reached
140.5 tok/s non-streaming (TTFT 0.089 s) and 121.2 tok/s SSE streaming (TTFT 0.143 s).

All Qwen4 kernels compile with zero scratch and zero register spills (`SCRATCH=0`, `VSPILL=0`, `SSPILL=0`).

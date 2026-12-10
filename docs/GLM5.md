# GLM-5.3-Flash

Crucible supports `Glm5NextForConditionalGeneration` (GLM-5.3-Flash, `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw`, `101.437 GiB`) on AMD Strix Halo (`gfx1151`) through the standalone per-family plugin `libcrucible_glm5next.so`.
Support includes 4-stream mHC, 3:1 hybrid KDA linear attention and NoPE MLA/DSA sparse attention, 288-expert top-8 MoE (including half-integer `K=2.5` and `K=3.5` EXL3 experts), 1-layer MTP speculative decoding (`spec=1..3`), concurrent batched MTP, `hipGraph` decode capture, `glm5_next_vision` multimodal image input, reasoning effort control, and `<tool_call>` XML parsing.

## Build the GLM-5.3-Flash plugin

Build `libcrucible_glm5next.so` from source with CMake and Ninja:

```sh
cmake -S . -B build/glm5next -G Ninja -DQWEN4_MODEL_TARGET=OFF
ninja -C build/glm5next crucible_plugin_glm5next
mkdir -p build/lib
cp build/glm5next/lib/libcrucible_glm5next.so build/lib/libcrucible_glm5next.so
```

`install.sh` and `./crucible update` install the prebuilt `build/lib/libcrucible_glm5next.so` plugin alongside `build/crucible`, `build/lib/libcrucible_flashnext.so`, and `build/lib/libcrucible_qwen4.so` (verified by SHA-256 against `SHA256SUMS` and the release manifest).

## Download the weights and start the server

Check that you have at least 110 GB of free disk space and 128 GB of unified memory, then download the EXL3 checkpoint and start `build/crucible serve`:

```sh
hf download turboderp/GLM-5.3-Flash-exl3 --revision sc_2.60bpw \
  --local-dir ~/models/GLM-5.3-Flash-exl3-sc_2.60bpw
build/crucible serve ~/models/GLM-5.3-Flash-exl3-sc_2.60bpw --port 8790 --vision
```

`build/crucible serve` detects `glm5_next` from `config.json`, loads `build/lib/libcrucible_glm5next.so` in-process (`dlopen` with `RTLD_NOW | RTLD_LOCAL`), and auto-fits context slots in 128 GB unified memory (`4 x 256K` or `2 x 524K`, using `~1.76 GiB` per 256K slot; pass `--streams 1 --ctx 1048576` for `1 x 1M`).

- Pass `--vision` to enable `glm5_next_vision` multimodal image inputs (`image_token_id = 154854`).
- Pass `--mtp-window 0` to disable MTP speculative decoding at startup and run pure autoregressive decode (or pass `"spec": 0` per request).
- GLM-5.3-Flash renders reasoning and `<tool_call>` tags through `crucible-chat` automatically; the server separates thinking content from assistant text even when `enable_thinking` is false.

## Measured v0.44.0 performance and gates

Measured on AMD Radeon 8060S (`gfx1151`, 128 GB UMA, balanced power profile, greedy `T=0`) with `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw` (`101.437 GiB`, `4 x 256K` slots, `71.81 s` load, `10.57 GiB` RAM free):

| Workload | AR | MTP1 | MTP3 | Exact vs AR |
|---|---:|---:|---:|---|
| Code decode (80 tok, 1 stream) | 15.07 tok/s | 22.70 tok/s (95.0% acc) | 28.29 tok/s (78.6% acc) | Bit-exact |
| Prose decode (80 tok, 1 stream) | 15.30 tok/s | 22.75 tok/s (90.2% acc) | 22.82 tok/s (58.1% acc) | Bit-exact |
| Concurrent decode (4 streams, aggregate) | 42.01 tok/s | 43.95 tok/s (92.6% acc) | 31.75 tok/s (67.3% acc) | Bit-exact (0 mismatches) |

| Cold prefill length | Speed |
|---|---:|
| 512 tokens | 344.6 tok/s |
| 2,048 tokens | 436.6 tok/s |
| 8,192 tokens | 370.8 tok/s |
| 16,384 tokens | 342.6 tok/s |

- **Multimodal vision:** `224x224` red square input passes (`1.523 s`) and generates `"The image is red."`.
- **Register and isolation gates (`gfx1151`):** `112/112` kernels report `SCRATCH=0, VSPILL=0, SSPILL=0`; `libcrucible_glm5next.so` exports only `crucible_plugin_v1` with zero edits to `engine/engine.hip`.
- **Parity tests:** `tests/glm5next/test_glm5next_gpu_parity` (`50/50`) and `tests/glm5next/test_glm5next_e2e_synthetic` pass live on `gfx1151`.

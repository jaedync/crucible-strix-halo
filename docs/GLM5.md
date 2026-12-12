# GLM-5.3-Flash

Crucible supports `Glm5NextForConditionalGeneration` (GLM-5.3-Flash, `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw`, `101.437 GiB`) on AMD Strix Halo (`gfx1151`) through the standalone per-family plugin `libcrucible_glm5next.so`.
Support includes 4-stream mHC, 3:1 hybrid KDA linear attention and NoPE MLA/DSA sparse attention, 288-expert top-8 MoE (including half-integer `K=2.5` and `K=3.5` EXL3 experts), 1-layer MTP speculative decoding (`spec=1..3`), concurrent batched MTP, `hipGraph` decode capture, `glm5_next_vision` multimodal image input, reasoning effort control, and `<tool_call>` XML parsing.

## Text conversation cache

A positive `--conversation-cache-mib` gives the GLM HIP server a host RAM budget for text prompts.
A request can restore the longest saved prefix with matching rendered token IDs in its tenant.
Checkpoints sit on the original prefill chunk grid. A repeat still processes its final chunk
to produce logits with the same arithmetic as cold prefill. A prompt that fits in one chunk runs cold.

The server can save the shared system-and-tools prefix as well as a conversation's own prefix.
Both use the batch cache's existing retention and host-reserve policies. A shared prefix that serves
multiple branches gets eviction protection under pressure. The token comparison also covers changes to
the chat template, tools and reasoning effort wherever they affect the prefix. Each loaded engine session
owns a separate cache, so restarting the worker or loading another pack starts cold.

A checkpoint stores the KDA recurrent and convolution state, occupied MLA rows and scales, rolling index
state, the last hidden row, and MTP state when the producer used speculation. A speculative request
requires a checkpoint with warmed MTP state. Autoregressive requests can use either kind.
A larger `--prefill` can leave a larger suffix to evaluate.
The API reports actual reuse in `usage.prompt_tokens_details.cached_tokens`.
Image requests bypass the cache. Disk persistence and generated-tail replay are outside this path.
Tool-tail extension jobs default to off for GLM; ordinary tool conversations can still reuse text prefixes.

### Optional reserved prompt checkpoints for one serving slot

For a single-stream coding session, pass `--slot-checkpoints 1` with a nonzero
`--conversation-cache-mib` and session replay enabled. At startup the GLM GPU
backend tries to reserve two fixed-size pinned buffers. Together they use at
most three quarters of the configured cache budget. The remaining budget stays
with the ordinary cache for shared system/tool prefixes and other entries.
The startup log reports how many bytes were reserved. If the allocation would
cross the configured host reserve, or HIP declines it, all of the budget stays
with the ordinary cache.

Each buffer holds an exact token key and the state at a completed prefill
boundary. A tool follow-up can advance that state in the same memory even if
free non-CMA memory later falls below the threshold for new pinned allocations.
A different branch can use the second buffer. When both are occupied, the
least recently used branch is replaced. A checkpoint that exceeds the size of
one buffer goes through ordinary cache admission with the remaining budget.
For example, a 2 GiB budget gives each reserved buffer 768 MiB and the
ordinary cache 512 MiB. A checkpoint over 768 MiB cannot fit either tier at
that setting. A matching shorter checkpoint can still serve the request.
The buffers belong to the running engine. Each restore checks the tenant,
tokens and MTP state. With two or more engine slots, the GLM backend uses
ordinary cache admission.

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

## Measured performance and gates

Measured on AMD Radeon 8060S (`gfx1151`, 128 GB UMA, balanced power profile, greedy `T=0`) with `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw` (`101.437 GiB`, `4 x 256K` slots, `--vision`).

### v0.44.7 (ROCm 10.2.0, prefill turbo, fused MoE/mHC, and reserved checkpoints)

As of `v0.44.7` (ROCm 10.2.0 native runtime on `gfx1151`), GLM-5.3-Flash adds reserved pinned frontier buffers (`--slot-checkpoints 1`, PR `#64`), MALL-strip `K=6` prefill, 256-row split MoE prefill, Split-V KDA WY prefill, `BQ=2` FlashMLA prefill, and fused FP16 grouped MoE combine with the FP16 mHC update:

- **Prefill (vs `v0.44.6`):** `pf_2048` `550.13` to `559.70 tok/s` (`+1.74%`), `pf_16384` (`--prefill 4096`) `556.62` to `564.97 tok/s` (`+1.50%`), `pf_32768` `531.78` to `534.33 tok/s` (`+0.48%`).
- **Decode (vs `v0.44.6`):** 4-stream `c4_mtp3` `38.95` to `41.67 tok/s` (`+6.98%`); `C=1 AR >2K` `14.49` to `14.74 tok/s` (`+1.73%`); `C=1 AR <=2K` `15.45 tok/s`.
- **Parity and register gates (`gfx1151`, As of `v0.44.7`):** `CRUCIBLE_EXACT=1` stays `100%` exact vs `v0.44.6` across `c1_ar_le2k`, `c1_ar_gt2k`, `c1_mtp3_code`, `c4_mtp3`, and prefix cache `tok0`; `159/159` `libcrucible_glm5next.so` kernels report `SCRATCH=0, VSPILL=0, SSPILL=0` on both ROCm 10.2.0 and ROCm 7.2.4.

### v0.44.6 (prefill turbo and decode turbo)

As of `v0.44.6`, GLM-5.3-Flash adds 4-wave `NB=2` MoE WMMA, clamped FP16 prefill streams, `BQ=8` DSA scoring, 3-WG/CU MoE decode, zero-barrier EXL3 `StreamGemv`, split-head BF16 KDA decode, and device-chained adaptive MTP:

| Cold prefill length | v0.44.6 (`--prefill 2048`) | v0.44.5 baseline (`--prefill 2048`) | Gain |
|---|---:|---:|---:|
| 2,048 tokens | 552.0 tok/s | 503.3 tok/s | +9.68% |
| 8,192 tokens | 538.1 tok/s | 482.6 tok/s | +11.51% |
| 16,384 tokens | 528.7 tok/s | 473.6 tok/s | +11.61% |
| 32,768 tokens | 519.6 tok/s | 464.4 tok/s | +11.90% |

- **Opt-in `--prefill 4096` (`v0.44.6` vs `v0.44.5`):** `8,192` tokens `512.5` to `552.1 tok/s` (`+7.74%`); `16,384` tokens `511.7` to `552.8 tok/s` (`+8.04%`).

- **Decode speedups (`v0.44.6` vs `v0.44.5`, `0.000000` bit-exact):** up to `+19.5%` on 4-stream `c4_mtp3`, `+17.6%` on `c1_mtp3_think`, and `+13.0%` on `c1_mtp3_prose`.
- **Stacked live sanity (`v0.44.6`, `--prefill 2048`, 4 streams):** `pf_2048` `504.9` to `560.3 tok/s` (`+11.0%`), `c4_mtp3` `38.19` to `42.98 tok/s` (`+12.5%`).
- **Parity and register gates (`gfx1151`, As of `v0.44.6`):** `CRUCIBLE_EXACT=1` stays `0.000000` bit-exact; default prefill `KL <= 1.49e-6`; `147/147` `libcrucible_glm5next.so` kernels report `SCRATCH=0, VSPILL=0, SSPILL=0`.

### v0.44.2 (prefill and 4-stream concurrent MTP3)

Release `v0.44.2` adds Phases 7 and 8 prefill and concurrent MTP3 optimizations (`9.96 GiB` RAM available at `--prefill 2048`):

| Cold prefill length | v0.44.2 (`--prefill 2048`) | v0.44.2 (`--prefill 4096`, opt-in) | v0.44.0 baseline |
|---|---:|---:|---:|
| 2,048 tokens | 500.4 tok/s | 504.0 tok/s | 436.6 tok/s |
| 8,192 tokens | 479.9 tok/s | 515.1 tok/s | 370.8 tok/s |
| 16,384 tokens | 470.2 tok/s | 507.9 tok/s | 342.6 tok/s |

- **4-stream concurrent MTP3 (`CONC_M3_4`):** `41.68 tok/s` at `--prefill 2048` and `42.32 tok/s` at `--prefill 4096` (`+31.3%` / `+33.3%` over `v0.44.0` `31.75 tok/s`, `0` token mismatches).
- **Register and isolation gates (`gfx1151`, `v0.44.2`):** `124/124` `libcrucible_glm5next.so` kernels report `SCRATCH=0, VSPILL=0, SSPILL=0`, with `0` edits to `engine/engine.hip` and sole exported symbol `crucible_plugin_v1`.

### v0.44.0 (single-stream decode, baseline prefill, and vision)

As of `v0.44.0` (`71.81 s` load, `10.57 GiB` RAM free):

| Workload | AR | MTP1 | MTP3 | Exact vs AR |
|---|---:|---:|---:|---|
| Code decode (80 tok, 1 stream) | 15.07 tok/s | 22.70 tok/s (95.0% acc) | 28.29 tok/s (78.6% acc) | Bit-exact |
| Prose decode (80 tok, 1 stream) | 15.30 tok/s | 22.75 tok/s (90.2% acc) | 22.82 tok/s (58.1% acc) | Bit-exact |
| Concurrent decode (4 streams, aggregate) | 42.01 tok/s | 43.95 tok/s (92.6% acc) | 31.75 tok/s (67.3% acc) | Bit-exact (0 mismatches) |

- **512-token cold prefill (`v0.44.0`):** `344.6 tok/s`.
- **Multimodal vision (`v0.44.0`):** `224x224` red square input passes (`1.523 s`) and generates `"The image is red."`.
- **Parity tests (`gfx1151`):** `tests/glm5next/test_glm5next_gpu_parity` (`50/50`) and `tests/glm5next/test_glm5next_e2e_synthetic` pass live on `gfx1151`.

# GLM-5.3-Flash

Crucible runs `Glm5NextForConditionalGeneration` (`GLM-5.3-Flash`) on AMD Strix Halo (`gfx1151`) through the standalone plugin `libcrucible_glm5next.so`.
Supported EXL3 packs include `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw` (`101.437 GiB` weights, alias `glm5`) and `tekosML/GLM-5.3-Flash-EXL3-91GB` (`2.32 bpw`, alias `glm5-91g`).
The 45-layer text trunk uses 4-stream mHC, 34 KDA linear attention layers, and 11 NoPE MLA/DSA sparse attention layers.
Each MoE layer routes across 288 experts (top-8) plus 1 shared expert, after 3 dense initial layers.
EXL3 experts support integer widths (`K=2..8`) and half-integer widths (`K=2.5` and `K=3.5`).
One MTP layer supports speculative decoding up to seven draft tokens (`spec=1..7`), including concurrent batches.
The plugin also supports `hipGraph` decode capture, `glm5_next_vision` image inputs, reasoning effort control, dynamic thinking MoE routing, and `<tool_call>` XML parsing.
For quickstart commands, see [models/glm5.md](models/glm5.md).

## Conversation cache

The GLM HIP server runs on the unified dynamic paged KV pool (`Glm5NextPagedKvManager`).
See [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md) for segment sizing and eviction rules, and [CONVERSATION_CACHE.md](CONVERSATION_CACHE.md) for disk limits and SSD wear guards.

The pool stores 64-token KV and DSA index pages (`441,344` bytes per page) in dynamic GPU segments (`512` pages, `215.50 MiB` per segment).
Sessions start with `2` segments (`431.00 MiB`) and expand while host memory above `--host-reserve-mib` permits.
Each active slot holds `81,391,616` bytes (`77.62 MiB`) of fixed KDA, rolling-index, and hidden state.

A positive `--conversation-cache-mib` sets the host RAM budget for KDA checkpoints.
With `--conversation-cache-mib 0`, the GPU session keeps a floor of `max(512 MiB, 4 checkpoints)`.
On GLM-5.3-Flash, `512 MiB` holds 6 full `77.62 MiB` checkpoints.
A request restores the longest matching prefix in its tenant across rendered token IDs and image content digests.
The server then runs at least the final prompt token to produce logits.

The checkpoint store keeps both 64-token grid KDA checkpoints (`77.62 MiB`) and off-grid partial-tail checkpoints (KDA state plus 1 to 63 partial page rows).
Prefix isolation covers changes to the chat template, tools, reasoning effort, thinking MoE routing, and `spec=0` versus `spec>0`.
Multimodal requests key each image span by SHA-256 pixel digest and geometry.
Follow-up turns reuse cached KV past earlier images and encode only new images.
Swapped images with identical dimensions invalidate the cache at the changed image boundary.

`Glm5NextGpuSession` commits decode tokens into the paged KV pool and captures turn-end checkpoints for every cacheable request (`cache_control != "bypass"`).
`crucible serve` defaults `--session-replay` to `1` (required for `--state-dir`), while the shipped GPU session ignores `--session-replay 0`.
Tool-tail extension jobs (`--extend-tool-tails`) default to `0` for all paged families, including GLM-5.3-Flash.
They default to `1` only for unpaged Qwen4 and Flash-Next (`--short-streams > 0`, `CRUCIBLE_LOOP_ADAPTER`, or `--serial`).
Ordinary tool conversations still reuse cached prefixes.

Pass `--state-dir DIR` to spill 64-token KV pages (`.kvp`) and KDA checkpoints (`.gdp`) to SSD under `kv_pages_v1/<identity>/` (spill tag `glm5next-spill-v2`).
A restart reuses persisted pages and checkpoints, including image rows, for the same pack and state settings.
`./crucible setup` enables `--state-dir` by default on a local SSD; `crucible serve` uses memory only unless you pass `--state-dir`.
Loading another pack uses a different spill identity and starts cold until its own pages spill.

### Paged KV pool metrics

The shipped GPU session ignores `--slot-checkpoints` and allocates the whole host cache budget to the paged KV checkpoint store, with no pinned per-slot cut reservation.
The API reports actual prefix reuse in `usage.prompt_tokens_details.cached_tokens`.
`GET /v1/crucible/kv-pool` serves live pool telemetry (`schema_version: 1`, `model: "glm-5.3-flash"`).

In the engine `done` event, the GLM GPU session reports:

- `cache_bytes`: cold cached pages in the shared pool times `441,344` bytes per page.
- `slot_checkpoint_bytes`: fixed KDA checkpoint geometry size (`81,391,616` bytes, `77.62 MiB`).
- `slot_device_bytes`: allocated GPU segment bytes plus fixed per-slot state, overflow, and staging bytes.

## Sampled speculation

With positive temperature, GLM can use the target's keyed exponential race to select draft tokens.
The draft applies the request filters and penalties at each absolute token position.
It samples when the largest probability is in `[0.30, 0.85)` and entropy is in `[0.5, 2.5]` nats.
Other rows keep the largest raw logit.
Two net losses against that greedy choice disable draft sampling for eight draft chains.
The target computes its own token for every output position, and a rejection ends the speculative span.

Greedy draft chains stay on the device.
Sampled draft chains read confidence values and selected logit rows before the next proposal.
Those transfers add latency, so agreement on synthetic rows does not prove a hardware speedup.

## Build the GLM-5.3-Flash plugin

Build `libcrucible_glm5next.so` from source with CMake and Ninja (see [BUILD.md](BUILD.md) for build prerequisites):

```sh
cmake -S . -B build/glm5next -G Ninja -DQWEN4_MODEL_TARGET=OFF
ninja -C build/glm5next crucible_plugin_glm5next
mkdir -p build/lib
cp build/glm5next/lib/libcrucible_glm5next.so build/lib/libcrucible_glm5next.so
```

`install.sh` and `./crucible update` install all 8 prebuilt plugins alongside `build/crucible`: `build/lib/libcrucible_deepseekv41.so`, `build/lib/libcrucible_flashnext.so`, `build/lib/libcrucible_glm5next.so`, `build/lib/libcrucible_hy4flash.so`, `build/lib/libcrucible_inkling2.so`, `build/lib/libcrucible_muse_glimmer.so`, `build/lib/libcrucible_nemochonk.so`, and `build/lib/libcrucible_qwen4.so`.
Both tools verify each binary by SHA-256 against `SHA256SUMS` and the release manifest.

## Download the weights and start the server

Check that the host has at least `110 GB` of free disk space (`98 GB` for `glm5-91g`) and `128 GB` of unified memory.
Download the EXL3 checkpoint and start `build/crucible serve`:

```sh
hf download turboderp/GLM-5.3-Flash-exl3 --revision sc_2.60bpw \
  --local-dir ~/models/GLM-5.3-Flash-exl3-sc_2.60bpw
build/crucible serve ~/models/GLM-5.3-Flash-exl3-sc_2.60bpw --port 8790
```

`build/crucible serve` detects `glm5_next` from `config.json` and loads `build/lib/libcrucible_glm5next.so` in-process (`dlopen` with `RTLD_NOW | RTLD_LOCAL`).
After the `crucible_plugin_v1` handshake succeeds, it promotes the handle with `RTLD_NOLOAD | RTLD_NODELETE`; if the handshake fails, it calls `dlclose`.
The streaming loader reads one safetensors shard at a time (`1` open shard file descriptor) with bounded host staging and `POSIX_FADV_DONTNEED` eviction.
On `128 GB` unified memory, the auto-fit ladder tests `8`, `4`, `2`, and `1` streams at `256K` context (`262,144` tokens).
When memory is tighter, it steps down to `1 x 128K`, `1 x 64K`, and a fallback of `1 x 32K`.
Pass `--streams 1 --ctx 1048576` for `1 x 1M` context.

- **Vision:** The server loads `glm5_next_vision` (`image_token_id = 154854`) automatically when the checkpoint has a runnable vision tower and UMA memory allows it, using `PassWait` synchronization around vision encoding. Pass `--vision` to require the vision tower at startup, or pass `--no-vision` to disable image inputs and reclaim RAM.
- **Speculation and batched KDA:** Pass `--mtp-window 0` to disable MTP speculative decoding at startup, or send `"spec": 0` per request for autoregressive decode. `engine/ffi/glm5next_mtp_state.h` isolates per-slot MTP session state, and `Glm5NextKdaShortConvStepBatchKernel` batches KDA short-convolution steps across active slots.
- **Reasoning and tools:** `crucible-chat` renders reasoning and `<tool_call>` tags automatically. The server separates thinking content from assistant text even when `enable_thinking` is `false`. See [SERVER.md](SERVER.md) and [THINKING_GUARDS.md](THINKING_GUARDS.md) for request options and thinking budgets.

## Measured performance and gates

### Five-family sweep measurements

Measured on `v0.58.2` (Dec 25, 2026, commit `4450205`) using `tekosML/GLM-5.3-Flash-EXL3-91GB` (`2.32 bpw`) on Radeon 8060S (`gfx1151`, `128 GB` LPDDR5X UMA).
The host ran ROCm 10.2 and Linux `7.2.11-arch1-1` in `performance` profile.
Each rate is a 3-run median (`--conversation-cache-mib 0`; the `v0.58.2` sweep used `--lookup 0` except verbatim copy at `--lookup 7`):

| Workload | Mode | Throughput | Mean power | Median clock |
| --- | --- | ---: | ---: | ---: |
| Cold `16K` source prefill (`16,384` tok) | `cached=0` | `762.49 tok/s` (`21.488 s` TTFT) | `140.04 W` | `2,696 MHz` |
| Cold `32K` source prefill (`32,768` tok) | `cached=0` | `744.14 tok/s` (`44.034 s` TTFT) | `128.72 W` | `2,548 MHz` |
| Single-stream decode (`C=1`) | MTP-3 greedy (`T=0`) | `30.65 tok/s` | `113.08 W` | `2,898 MHz` |
| Single-stream decode (`C=1`) | MTP-3 sampled (`T=1.0, top_p=0.95`) | `29.91 tok/s` | `113.32 W` | `2,867 MHz` |
| 4-stream decode (`C=4`, aggregate) | MTP-3 greedy (`T=0`) | `48.74 tok/s` | `133.35 W` | `2,891 MHz` |
| 4-stream decode (`C=4`, aggregate) | MTP-3 sampled (`T=1.0, top_p=0.95`) | `47.35 tok/s` | `129.84 W` | `2,809 MHz` |
| Verbatim copy (`256` tok, `28` think tok) | `T=0`, `--lookup 7` | `63.58 tok/s` | `125.46 W` | `2,894 MHz` |

See [BENCHMARKS.md](BENCHMARKS.md) and [results.json](results.json) for full telemetry, corpus hashes, and artifact SHA-256 digests.

### Short-prompt prefill and single-stream pass width

- **Kernels:** Expert groups of 1 to 32 rows keep 4 weight tiles in flight per output column. `K=6` projections of 16 to 511 rows load the next activations one step ahead. The WMMA operands and their order stay identical.
- **Launcher default:** `crucible serve` selects `--prefill 4096` for one stream when `ctx >= 4096` in default mode. The layout must also fit with the larger workspace (`1.62 GiB` more peak GTT). An explicit `--prefill` value overrides this default. Multi-stream servers and `CRUCIBLE_EXACT=1` keep `2,048` rows. Other streams wait during each prefill pass, which takes `5.3 s` at `4,096` rows against `2.8 s` at `2,048` rows.

Measured on Dec 22, 2026 on Radeon 8060S (`gfx1151`, `128 GB` UMA, ROCm 10.2, `performance` profile) with `GLM-5.3-Flash-EXL3-91GB`.
Values are medians of 4 interleaved launches per arm with equal token IDs across all cells:

| Prefill | v0.53.0 | New kernels, `--prefill 2048` | New kernels, `--prefill 4096` |
| --- | ---: | ---: | ---: |
| Cold, 16 tokens | 94.8 tok/s | 94.8 tok/s (+0.0%) | 94.7 tok/s (-0.0%) |
| Cold, 32 tokens | 98.1 tok/s | 107.2 tok/s (+9.3%) | 106.9 tok/s (+9.0%) |
| Cold, 64 tokens | 155.9 tok/s | 164.6 tok/s (+5.6%) | 164.3 tok/s (+5.4%) |
| Cold, 128 tokens | 174.6 tok/s | 248.4 tok/s (+42.3%) | 247.9 tok/s (+42.0%) |
| Cold, 256 tokens | 272.8 tok/s | 412.4 tok/s (+51.2%) | 413.8 tok/s (+51.7%) |
| Cold, 512 tokens | 467.6 tok/s | 491.6 tok/s (+5.1%) | 491.9 tok/s (+5.2%) |
| Cold, 1,024 tokens | 616.6 tok/s | 629.8 tok/s (+2.1%) | 629.9 tok/s (+2.2%) |
| Cold, 4,096 tokens | 709.8 tok/s | 717.0 tok/s (+1.0%) | 771.9 tok/s (+8.8%) |
| Cold, 16,384 tokens | 695.3 tok/s | 703.0 tok/s (+1.1%) | 759.1 tok/s (+9.2%) |
| 256 tokens after 4,096 cached | 964 ms | 651 ms (+48.2%) | 652 ms (+47.9%) |
| 16,384 tokens after 4,096 cached | 24.75 s | 24.11 s (+2.7%) | 22.26 s (+11.2%) |

- **Decode and memory:** Single-stream and 4-stream MTP-3 decode rates stayed within 1% of `v0.53.0`. Peak GTT stayed `97.17 GiB` at `--prefill 2048`.
- **Parity:** `tests/glm5next/prefill_logits_gpu.cc` checks logits across 15 prompt lengths (`16` to `16,384` tokens) and 3 decode steps. All rows matched `v0.53.0` bit-for-bit in default and exact mode at both `2,048` and `4,096` rows.
- **2,048 against 4,096 rows:** 56 of 60 logit rows are bit-equal. The rows at `16,384` tokens stay within `KL <= 2.9e-7` with the same top token (default prefill KL limit: `1.49e-6`).
- **Registers:** `266/266` kernels reported `SCRATCH=0, VSPILL=0, SSPILL=0`.

### Vision encoding, cold load, and isolation gates

- **Tiled vision encoder (`v0.62.0`, standalone GPU encode on Radeon 8060S):** a `1,536 px` square image encodes in `1.35 s` (`4.41 s` exact). A `1,792 px` square image encodes in `2.07 s` (`7.28 s` exact).
- **Streaming cold load (`v0.44.10`, `sc_2.60bpw`, `108.92 GB`, evicted page cache):** peak host `VmRSS` is `982 MiB` and `VmSwap` is `0 MiB`. Cold start to ready averages `39.8 s` (`24.6` to `55.1 s`).
- **Isolation and parity:** `libcrucible_glm5next.so` exports only `crucible_plugin_v1` with zero edits to `engine/engine.hip`. GPU parity suites include `tests/glm5next/test_glm5next_gpu_parity.hip` and `tests/glm5next/test_glm5next_e2e_synthetic.hip`.
- **Historical records:** [BENCHMARKS.md](BENCHMARKS.md), [RESULTS.md](RESULTS.md), and [CHANGELOG.md](../CHANGELOG.md) record earlier release sweeps and milestones.

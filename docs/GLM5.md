# GLM-5.3-Flash

Crucible supports `Glm5NextForConditionalGeneration` (GLM-5.3-Flash, `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw`, `101.437 GiB`) on AMD Strix Halo (`gfx1151`) through the standalone per-family plugin `libcrucible_glm5next.so`.
The plugin supports 4-stream mHC, 3:1 hybrid KDA linear attention, NoPE MLA/DSA sparse attention and a 288-expert top-8 MoE.
The EXL3 experts include half-integer widths (`K=2.5` and `K=3.5`).
The single MTP layer supports speculative decoding with up to seven draft tokens (`spec=1..7`), including concurrent batches.
The plugin also supports `hipGraph` decode capture, `glm5_next_vision` image input, reasoning effort control and `<tool_call>` XML parsing.

## Conversation cache

A positive `--conversation-cache-mib` gives the GLM HIP server a host RAM budget for text and multimodal prompts.
A request can restore the longest saved prefix with matching rendered token IDs and image content digests in its tenant.
The ordinary host cache uses the original prefill grid. A repeat processes the final chunk again.
Slot checkpoints can also save the final logits.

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
As of `v0.45.1`, multimodal requests key image tokens by SHA-256 pixel digest and geometry so follow-up turns reuse cached KV past earlier images and encode only new images. Swapped images with the same dimensions invalidate at the changed image boundary. Disk persistence and generated-tail replay are outside this path.
Tool-tail extension jobs default to off for GLM; ordinary tool conversations can still reuse text prefixes.

### Optional slot checkpoints

Set `--slot-checkpoints 1` with a positive cache budget. Each slot can keep up to three cuts.
A cut contains the exact token IDs, recurrent state, convolution tails, rolling index, last hidden row and draft position.
The slot keeps the MLA rows and complete index blocks. The cut also includes each incomplete index block.
A full prompt match uses the saved logits and the new sampling options. It needs zero prefill rows.
An extension can use only a complete chunk. Before a branch overwrites rows, the server drops all later cuts.

Only an idle slot with the same capacity, tenant and matching tokens can supply a cut.
If all idle slots of that size contain other branches, the server replaces the least recently used branch.
Shared prefixes also use the ordinary cache when space permits.

The server reserves pinned space for two or three cuts per slot, up to 75% of the host cache budget.
It protects the configured host reserve and space for all slots and draft rollback buffers first.
If two cuts per slot do not fit, the ordinary cache gets the full budget.
The done event reports allocated host cache bytes in `cache_bytes`, including the pinned reservation.
The field `slot_checkpoint_bytes` gives the used part of that reservation.
The field `slot_device_bytes` counts active and idle device slots at prefill completion.

## Sampled speculation

With positive temperature, GLM can use the target's keyed exponential race for draft tokens.
The draft applies the request filters and penalties at each absolute position.
It samples when the largest probability is in [0.30, 0.85) and entropy is in [0.5, 2.5] nats.
Other rows keep the largest raw logit. Two net losses against that choice disable sampling for eight draft chains.
The target computes its own token for every output position. A rejection ends the speculative span.

Greedy chains stay on the device. Sampled chains read confidence and selected logit rows before the next proposal.
These transfers cost time. Agreement on synthetic rows does not establish a speed increase on hardware.

## Build the GLM-5.3-Flash plugin

Build `libcrucible_glm5next.so` from source with CMake and Ninja:

```sh
cmake -S . -B build/glm5next -G Ninja -DQWEN4_MODEL_TARGET=OFF
ninja -C build/glm5next crucible_plugin_glm5next
mkdir -p build/lib
cp build/glm5next/lib/libcrucible_glm5next.so build/lib/libcrucible_glm5next.so
```

`install.sh` and `./crucible update` install the prebuilt `build/lib/libcrucible_glm5next.so` plugin alongside `build/crucible`, `build/lib/libcrucible_flashnext.so`, `build/lib/libcrucible_qwen4.so`, `build/lib/libcrucible_inkling2.so`, and `build/lib/libcrucible_deepseekv41.so` (verified by SHA-256 against `SHA256SUMS` and the release manifest).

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

### After v0.53.0 (prefill of 32 to 511 rows, and `--prefill 4096` with one stream)

As of Dec 22, 2026 (Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `performance` profile, `GLM-5.3-Flash-EXL3-91GB`):

- **Kernels:** Expert groups of 1 to 32 rows keep 4 weight tiles in flight for each output column. `K=6` projections of
  16 to 511 rows load the next activations one step ahead. The WMMA operands and their order stay the same.
- **Launcher default:** `crucible serve` selects `--prefill 4096` when the server has one stream, the context has 4,096
  tokens or more, and the same context and cache also fit with the larger workspace (1.62 GiB more peak GTT). An explicit
  `--prefill` stays as given. With more streams the default stays 2,048: other streams wait for each prefill pass, and a
  pass of 4,096 rows takes 5.3 s against 2.8 s. `CRUCIBLE_EXACT=1` also keeps 2,048.

Medians of 4 process launches for each arm, in interleaved order, with equal token IDs in all cells:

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

- **Decode (MTP-3, 1 and 4 streams):** The rates stay within 1% of v0.53.0. Peak GTT stays 97.17 GiB at `--prefill 2048`.
- **Parity:** `tests/glm5next/prefill_logits_gpu.cc` writes all logits of 15 prompt lengths (16 to 16,384 tokens) and 3 decode
  steps. The files equal those of v0.53.0 bit for bit, in default and exact mode, with 2,048 and with 4,096 rows.
- **2,048 against 4,096 rows:** 56 of 60 logit rows are bit-equal. The rows at 16,384 tokens differ with `KL <= 2.9e-7`
  and the same top token. The KL limit of the default prefill is `1.49e-6`.
- **Registers:** `266/266` kernels report `SCRATCH=0, VSPILL=0, SSPILL=0`.

### v0.44.11 (decode WMMA, restore, and stream loader hardening)

As of `v0.44.11` (Dec 12, 2026, ROCm 10.2), GLM-5.3-Flash skips the unused `Glm5NextExl3InDirectKernel` launch before `K=6` WMMA (`gpu_exl3_kernels.h`), propagates `used_q2` explicitly in `RunMtpStepCoreGpu`, guards stream-loader thread spawning and partial OOM cleanup, adds per-chunk `POSIX_FADV_DONTNEED` eviction on dtype-converting ops, and enforces byte-tail and alignment checks in `Glm5NextRestoreVerifyKernel` (`188/188` zero-spill kernels, `7/7` `CRUCIBLE_EXACT=1` parity, ASan+UBSan `test_glm5next_stream_loader` pass; 2-round ABAB decode parity vs `v0.44.10`: `15.86` `C=1` AR, `25.51` `C=1` MTP-3 greedy, `41.28 tok/s` `C=4` MTP-3 sampled at `-0.8 W`).

### v0.44.10 (streaming cold start `#69`, prefill `+9.2%`, and MTP-3 decode `+8.1%`)

As of `v0.44.10` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`):

- **Streaming cold start (`Fixes #69`):** Reads one shard at a time with bounded host staging and `POSIX_FADV_DONTNEED` eviction (`1` open shard fd during upload). On `sc_2.60bpw` (`108.92 GB`, evicted page cache), peak host `VmRSS` drops from `20.0 GiB` to `982 MiB` (`20.8x` lower), `VmSwap` drops from `609 MiB` to `0 MiB`, and cold start to ready averages `39.8 s` (`24.6 to 55.1 s`).
- **Prefill (4-lease interleaved ABAB vs `v0.44.9`):** `16K` `609.4 -> 665.7 tok/s` (`+9.24%`, `24.28 s`), `32K` `606.5 -> 659.7 tok/s` (`+8.78%`, `49.39 s`).
- **Decode (4-round interleaved same-prompt ABAB vs prefill-only):** `C=4 MTP-3` (vendor-sampled `T=1.0, top_p=0.95`) `37.43 -> 40.45 tok/s` (`+8.07%`, `-0.7 W`), `C=1 MTP-3` (greedy) `24.54 -> 25.46 tok/s` (`+3.75%`, `-1.7 W`).
- **Gates (`gfx1151`, As of `v0.44.10`):** `188/188` `libcrucible_glm5next.so` kernels compile with `SCRATCH=0, VSPILL=0, SSPILL=0`, and `7/7` `CRUCIBLE_EXACT=1` raw token-ID SHA-256 parity checks match.

### v0.44.9 (exact-fit thinking-close guard and DSA pool ranking)

As of `v0.44.9` (Dec 12, 2026), GLM-5.3-Flash preserves exact-fit context bounds when reserving answers for open thinking blocks at `ctx - 1` or `ctx - 2` (`clamp_max_tokens = false`) and ranks complete DSA pools before appending the partial tail (`167/167` zero-spill ROCm 10.2 kernels).

### v0.44.8 (ROCm 10.2, Greedy vs Vendor Sampled, `performance` profile)

As of `v0.44.8` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`, full 102-arm report in [BENCHMARKS.md](BENCHMARKS.md)):

- **Cold prefill (vs `v0.44.7`):** `16K` `557.52` to `616.24 tok/s` (`+10.5%`, `26.131 s`, `135.5 W`, `2,804 MHz`); `32K` `545.83` to `611.97 tok/s` (`+12.1%`, `52.321 s`, `138.9 W`, `2,809 MHz`).
- **Decode (`384` tokens, MTP-3, Greedy / Vendor-Sampled `T=1.0, top_p=0.95`):** `C=1` `28.74 / 27.28 tok/s` (`104.2 / 104.7 W`, `2,900 / 2,883 MHz`); `C=4` `57.02 / 49.64 tok/s` (`+20.9%` greedy vs `47.15`, `+16.0%` sampled vs `42.79`, `125.7 / 123.5 W`, exact AR-vs-MTP token-ID SHA-256 parity).
- **Register gate (`gfx1151`, As of `v0.44.8`):** `167/167` `libcrucible_glm5next.so` kernels compile with `SCRATCH=0, VSPILL=0, SSPILL=0` on ROCm 10.2.

Earlier `balanced`-profile measurements on `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw` (`101.437 GiB`, `4 x 256K` slots, `--vision`, greedy `T=0`):

### v0.44.7 (ROCm 10.2.0, prefill optimizations, fused MoE/mHC, and reserved checkpoints)

As of `v0.44.7` (ROCm 10.2.0 native runtime on `gfx1151`), GLM-5.3-Flash adds reserved pinned frontier buffers (`--slot-checkpoints 1`, PR `#64`), MALL-strip `K=6` prefill, 256-row split MoE prefill, Split-V KDA WY prefill, `BQ=2` FlashMLA prefill, and fused FP16 grouped MoE combine with the FP16 mHC update:

- **Prefill (vs `v0.44.6`):** `pf_2048` `550.13` to `559.70 tok/s` (`+1.74%`), `pf_16384` (`--prefill 4096`) `556.62` to `564.97 tok/s` (`+1.50%`), `pf_32768` `531.78` to `534.33 tok/s` (`+0.48%`).
- **Decode (vs `v0.44.6`):** 4-stream `c4_mtp3` `38.95` to `41.67 tok/s` (`+6.98%`); `C=1 AR >2K` `14.49` to `14.74 tok/s` (`+1.73%`); `C=1 AR <=2K` `15.45 tok/s`.
- **Parity and register gates (`gfx1151`, As of `v0.44.7`):** `CRUCIBLE_EXACT=1` stays `100%` exact vs `v0.44.6` across `c1_ar_le2k`, `c1_ar_gt2k`, `c1_mtp3_code`, `c4_mtp3`, and prefix cache `tok0`; `159/159` `libcrucible_glm5next.so` kernels report `SCRATCH=0, VSPILL=0, SSPILL=0` on both ROCm 10.2.0 and ROCm 7.2.4.

### v0.44.6 (prefill and decode optimizations)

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

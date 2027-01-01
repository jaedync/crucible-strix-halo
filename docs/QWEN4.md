# Qwen4-35B-A3B

Crucible runs `Qwen/Qwen4-35B-A3B-FP8` (native FP8 E4M3FN 128x128 block-scaled MoE, BF16 dense, and FP8/BF16 PLE) on AMD Strix Halo (`gfx1151`).
It also runs Qwen4 EXL3 packs: `ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`, `heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` (`4.08 bpw`, 4-bit PLE), and Turboderp `3.17` and `2.17 bpw` packs with trellis `embed_tokens`.
Support includes Qwen4 control-token chat encoding, XML tool-call parsing, MTP-7 with a quantized draft head, and optional DFlash2 drafting (`RadixArk/Qwen4-35B-A3B-Dflash2`).
The Qwen4 chat template supports four reasoning effort levels: `off`, `low`, `high`, and `xhigh` (the HTTP API maps `medium` to `high`).

## Build the Qwen4 engine

`install.sh` and `./crucible update` install `build/lib/libcrucible_qwen4.so` with the server.
`build/crucible serve` loads this plugin in the server process.

To run standalone `gen` or `bench`, build `build/engine/crucible-qwen4` from source:

```sh
make qwen4-engine
```

Or build with CMake and Ninja for a parallel multi-TU compile:

```sh
cmake -S . -B build/qwen4 -G Ninja -DQWEN4_MODEL_TARGET=ON
ninja -C build/qwen4 crucible_qwen4
cp build/qwen4/bin/crucible-qwen4 build/engine/crucible-qwen4
```

## Download the weights and start the server

Download and serve EXL3 `5.05 bpw` (no `mtp_fc_hidden` sidecar needed):

```sh
hf download ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw --local-dir ~/models/Qwen4-35B-A3B-EXL3-5.05bpw
build/crucible serve ~/models/Qwen4-35B-A3B-EXL3-5.05bpw --port 8790
```

Download and serve EXL3 `4.08 bpw`.
`build/crucible serve` fetches the pinned `mtp_fc_hidden_bf16.safetensors` automatically.
For offline use, run `build/crucible fetch-mtp` or `tools/fetch_qwen4_mtp_bf16.py` ahead of time:

```sh
hf download heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq --local-dir ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq
build/crucible fetch-mtp ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq
build/crucible serve ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq --port 8790
```

Download and serve official FP8.
Pass `CRUCIBLE_PLE_HOST=1` so the sharded 19 GiB PLE table stays in host memory:

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
CRUCIBLE_PLE_HOST=1 build/crucible serve ~/models/Qwen4-35B-A3B-FP8 --port 8790
```

Serve with DFlash2 across four streams:

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
build/crucible serve ~/models/Qwen4-35B-A3B-EXL3-5.05bpw \
  --streams 4 --dflash ~/models/Qwen4-35B-A3B-Dflash2 --port 8790 --ctx 131072
```

Use `--serial` instead of `--streams 4` for single-request execution.
The target model verifies all proposals in both modes.

### Image input with native FP8 weights

The engine runs the vision tower only as EXL3.
The EXL3 packs above include that tower, so image input works without more steps.
The FP8 checkpoint stores its tower as BF16: the server starts without image input, and `--vision` stops with an error.

To use images, put an EXL3 tower in the model folder as `vision_k6.safetensors`.
The tower of Qwen3.8-Flash-Next does not fit: its output width is 2560, and Qwen4-35B-A3B needs 2048.
These commands download one `3.7 GB` file of the `4.08 bpw` pack and copy its 6-bit tower:

```sh
hf download heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq model-00003-of-00003.safetensors \
  --revision dcb026fade48763e2fa70eb56e6fb477589dee81 --local-dir ~/models/qwen4-tower
python3 - ~/models/qwen4-tower/model-00003-of-00003.safetensors \
  ~/models/Qwen4-35B-A3B-FP8/vision_k6.safetensors <<'PY'
import json, struct, sys
with open(sys.argv[1], "rb") as pack:
    size = struct.unpack("<Q", pack.read(8))[0]
    tower, data = {}, bytearray()
    for name, info in json.loads(pack.read(size)).items():
        if name.startswith("model.visual."):
            start, end = info["data_offsets"]
            tower[name] = {**info, "data_offsets": [len(data), len(data) + end - start]}
            pack.seek(8 + size + start)
            data += pack.read(end - start)
header = json.dumps(tower).encode()
header += b" " * (-len(header) % 8)
with open(sys.argv[2], "wb") as out:
    out.write(struct.pack("<Q", len(header)) + header + data)
PY
sha256sum ~/models/Qwen4-35B-A3B-FP8/vision_k6.safetensors
```

The result has `559,625,976` bytes and the SHA-256 `d028cd811b7acd0e11f0e225a9ae37c005d192c0763c04b7ea2d746203f398ff`.
Start the server again, and image input is on when the tower fits in memory.
Use this file only with the original Qwen4-35B-A3B tower weights: the engine does not compare the two towers.

### DFlash2 runtime behavior

- **Block size and packing:** The default block has eight rows (one anchor and seven proposals).
  In batched serve, explicit `CRUCIBLE_SPEC_SPAN` (`9` to `16`) expands both solo neural MTP and DFlash2 draft blocks to that span.
  `DraftCosts` calibrates spans through `R=16`.
  Leaving `CRUCIBLE_SPEC_SPAN` unset keeps neural drafting at 8 rows.
  Under concurrency, one eight-row draft pass packs two four-row prefixes or four two-row prefixes.
  Each prefix keeps its own convolution boundary, attention window, and selector.
- **Weight format and adaptive depth:** `--dflash` defaults to a hybrid `Q4_64` 5-layer draft body with `Q8_64` context and KV projections (`q4_body = true`).
  In standalone `crucible-qwen4 gen`, `--draft-q` defaults to calibrated `0.15` (`--draft-q 0` disables trimming).
  In HTTP serving, omitted `draft_q` routes to `0.15` for DFlash2.
  Sending `"draft_q": 0` disables trimming in `--serial` mode only; batched serve requires `draft_q > 0`.
- **Graph replay and cache:** On an EXL3 target with a quantized draft head, the engine replays a full draft block including vocabulary projection and selection.
  The host still chooses verification depth and accepted prefixes.
  Each slot uses about `10 MiB` of draft KV storage plus shared draft weights.
  Set `--conversation-cache-mib` to enable the host cache with DFlash2; on resume, the draft KV window starts from new rows.

### Server defaults and memory behavior

- **Auto-detection:** `build/crucible serve` detects Qwen4 from `config.json` and loads `libcrucible_qwen4.so` in process (or uses `--engine` when passed).
  It sets the default model ID to `qwen4-35b-a3b` and prepends `.crucible/rocm-runtime/lib` when a private ROCm runtime is installed.
- **Host PLE residency:** The server sets `CRUCIBLE_PLE_HOST=1` automatically when `ngram_embedding.safetensors` or sharded `ngram_embedding-*.safetensors` sidecars exist.
  Pass `CRUCIBLE_PLE_HOST=1` explicitly for official FP8 checkpoints, whose PLE weights are sharded inside `model-*.safetensors`.
  When whole grid chunks merge, prefill hints PLE rows for the next two launches (staying at two grid chunks when interleaved or replayed).
  Set `CRUCIBLE_PLE_FETCH=1,inflight=N` or `2,inflight=N` (`N` in `1..2048`) to cap concurrent SSD reads.
  That cap also pauses background hints while a gather runs.
- **Context and 1M slot size:** Default context is `262,144` tokens before memory fit, and native RoPE reaches `1M` tokens.
  In default batch mode without short slots, Qwen4 uses the unified paged KV pool ([UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md)).
  Serial mode, short slots, and loop adapters use static slots and a `2,048 MiB` host cache by default ([CONVERSATION_CACHE.md](CONVERSATION_CACHE.md)).
  At `--ctx 1048576` with default FP16 KV and compact state, a full-1M EXL3 slot uses `22.77 GiB` (`20.78 GiB` with bounded 37K MTP rows).
  An FP8 1M slot uses `23.46 GiB`.
  Passing `--kv-cache-dtype q8` or `q8-q4_1` cuts 1M KV slot memory nearly in half.
  Under `q8`, 1M slots use `11.37 GiB` (bounded EXL3), `12.46 GiB` (full EXL3), or `13.14 GiB` (full FP8).
- **Default switches and auto-fit:** `CRUCIBLE_COMPACT_STATE=1` and `CRUCIBLE_QSA_POOL_BF16=auto` (BF16 `ik_pool` on EXL3, FP32 on FP8) are enabled by default.
  `CRUCIBLE_GDN_STATE_BF16=auto` is also enabled by default (BF16 GDN state in DRAM with FP32 register math).
  Leave `CRUCIBLE_DRAFT_HEAD` unset to use the adaptive `q2` draft head instead of `exl3`.
  On a 128 GB UMA host with EXL3 `4.08 bpw`, default `build/crucible serve` auto-fits up to `12 x 262,144` sessions.
- **Request limits:** The server clamps oversized `max_tokens` by default and grants remaining context room when `max_tokens` is omitted.
  See [SERVER.md](SERVER.md#server-defaults) for `--no-clamp-max-tokens` and `--default-max-tokens`, and [CONVERSATION_CACHE.md](CONVERSATION_CACHE.md) for `--conversation-cache-mib`.
- **MTP sidecar fetch:** `build/crucible fetch-mtp` and `tools/fetch_qwen4_mtp_bf16.py` probe revision `pre-1207` vs Dec 7 (`1207`) first.
  They fetch the `8.4 MB` BF16 `mtp.fc_hidden.weight` tensor into `mtp_fc_hidden_bf16.safetensors` using pinned commits and SHA-256 checks (or `--from-local DIR` offline).
  Dropping an official `1207` `mtp4.safetensors` sidecar into an EXL3 folder overrides stale `mtp.*` index entries automatically.

### Batch exactness

Qwen4 decode rows stay independent of batch peers across three paths: `WaveSumScaled` (FP8 MoE), BF16 `o_proj` merge (`R=5..8`), and `LaunchHcQ8Rows` (`R<=16`).

- **Kernel row-invariance test (`tests/qwen4_batch_rows_test.hip`, `R = 1..16`):** Build and run with `make gpu-tests && ./build/tests/qwen4_batch_rows_test`.
  All 16 checks pass on the GPU, including square `O = I = 2048` row invariance (`qwen4_batch_rows_test: PASS (0 failed)`).
- **Batched server:** On 32 greedy prompts (256 tokens max), all 32 requests matched across `c1`, `c4`, and `c8`.
  This held with `--spec 0` and default speculation on FP8, EXL3 `4.08 bpw`, and EXL3 `5.05 bpw`.
  All 32 requests also matched across `c1` and `c4` on Turboderp `3.17 bpw` and `2.17 bpw`.
  Default speculation matched `--spec 0` at 1 session (32 of 32).
- **Batch CLI (`gen --batch-list`, `B=1..8`, 32 tokens):** All 39 streams matched `gen --chunk 8 --prefill 0` bit for bit across all 41 layers.
  This held on FP8, EXL3 `5.05 bpw`, EXL3 `4.08 bpw`, and abliterated EXL3 `5.05 bpw` (`2e7d929b...`).
  Compare batch streams only against single runs with the same prefill mode; plain `gen` uses automatic GEMM prefill.
- **Sampled and long-context batching:** On 32 fixed-seed prompts (`temperature 0.8`, `top_p 0.95`), 4 sessions matched 1 session (`32/32`) on FP8 and EXL3 `4.08 bpw`.
  At 16K prompts (`128` output tokens, `--spec 0 --prefill 0 --chunk 8`), all 4 streams on EXL3 `5.05 bpw` matched single-stream token IDs.
- **Turboderp checks:** Over `5,132` rows (`18` sequences), BF16-gold KL measured `0.11429` (`88.37%` top-1) on `3.17 bpw` and `0.27485` (`83.67%` top-1) on `2.17 bpw`.
  `packed16` matched `--spec 0` across `11,103/11,103` rows bit for bit (`max_abs = 0.000e+00`) on FP8 (including span 13), `3.17 bpw`, and `2.17 bpw`.
- **Verify spans of 9 to 16 rows (`CRUCIBLE_SPEC_SPAN`, default 16):** `tests/spec_span_parity_gpu_test.hip` checks all logits across 192 rows for spans 2 through 16.
  The test covers EXL3 `4.08 bpw`, EXL3 `5.05 bpw`, and FP8, including rejected drafts and state save/restore.
  In default mode, spans 9 to 16 match an 8-row span bit for bit.
  With `CRUCIBLE_EXACT=1`, every span of 2 to 16 rows matches one-row decode bit for bit.
  `tests/test_gdn_verify_qwen4_isa.py` guards `GdnVerifyKernel` against double rounding on span 13.
- **Wide copy depth:** One session copies up to 7 tokens per pass first, then grows to 11 and 15 while every copy is accepted.
  A miss resets copy depth to 7.
  After a wide copy that keeps 7 tokens or fewer, the next wide copy waits for 2 or 4 full copies.
  This backoff prevents wasted wide passes on short repeated JSON keys.

Run `tools/qwen4_batch_gate.py` (`Q4BATCH PASS`) for the fail-closed Qwen4 batch gate alongside `tools/gates.py` (which covers Flash-Next).

### DeepConf scores for greedy batches

Enable the optional confidence readout with `--deepconf 1` in the standalone batch command:

```sh
build/engine/crucible-qwen4 gen "$CKPT" --streams 1 --ids 1,2,3 --n 32 --deepconf 1
```

The command prints one JSON summary per stream using raw logits at temperature 1.
`mean_conf` is the mean negative log probability of the 20 highest finite logits in nats (or all finite logits when fewer than 20 exist).
A larger value indicates a sharper distribution.
The tracker also reports entropy, chosen log probability, and 128-token window statistics.

The GPU writes 16 bytes per target row.
The screened EXL3 head estimates unselected block mass and entropy, and recomputes full logits when estimated tail mass exceeds 15% of total mass.
That retry preserves the original token draw.
Set `CRUCIBLE_EXACT=1` to compute full logits on every row.

## Default sampling and greedy vs sampled speed

Qwen4 checkpoints run with thinking on by default (template effort `high`; pass `--default-thinking off` to disable it).
Omitted request fields use the Qwen4-35B-A3B model-card sampling defaults:

| Effective mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` |
|---|---:|---:|---:|---:|---:|
| Thinking (default) | `1.0` | `0.95` | `20` | `0.0` | `0.0` |
| Non-thinking (`enable_thinking: false`) | `0.7` | `0.80` | `20` | `0.0` | `1.5` |

Request fields override server flags, and omitted fields follow [SERVER.md](SERVER.md#server-defaults).
When the server skips thinking on a short request, it applies the non-thinking defaults.
For greedy decoding, pass `temperature: 0` or start the server with `--temperature 0`.
At `temperature <= 0.05` (including `0`), the server clears implicit vendor penalties unless a flag or request field sets them explicitly.

Speculative drafting accepts fewer tokens under sampling than under greedy decoding.
With model-card sampling defaults on 4K thinking prompts (balanced profile, `1,536`-token budget), sampled decode ran 11% to 12% slower than greedy on both EXL3 packs.
Draft acceptance dropped from 74% to 67% on `4.08 bpw` (with BF16 `mtp.fc_hidden`) and from 71% to 65% on `5.05 bpw`.

## Measured performance

Measured on `v0.58.2` (Dec 25, 2026, commit `4450205`) on AMD Radeon 8060S (`gfx1151`, 128 GB LPDDR5X UMA, ROCm 10.2).
The host used the `performance` profile (`120 W` sustained, `140 W` boost).
Rates below are 3-run medians on EXL3 `4.08 HQ` (`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq`) using shipped `v0.58.2` defaults with `--lookup 0` and `--conversation-cache-mib 0`.
Verbatim copy used the Qwen4 default `--lookup 7`.
See [BENCHMARKS.md](BENCHMARKS.md) and [results.json](results.json) for full telemetry, artifact hashes, and five-family comparisons.

| Workload (`v0.58.2`, EXL3 `4.08 HQ`) | Mode | Greedy (`T=0`) | Vendor-sampled | Mean power (W) | Median clock (MHz) |
|---|---|---:|---:|---:|---:|
| Cold `16K` source prefill (`cached=0`) | `spec=0` | `4,673.21 tok/s` (`3.506 s` TTFT) | n/a | `141.1` | `2,732` |
| Cold `32K` source prefill (`cached=0`) | `spec=0` | `4,547.70 tok/s` (`7.205 s` TTFT) | n/a | `140.3` | `2,687` |
| `C=1` decode | MTP-7 | `126.22 tok/s` | `117.88 tok/s` | `115.7 / 112.4` | `2,900 / 2,899` |
| `C=16` aggregate decode | MTP-7 | `513.42 tok/s` | `467.67 tok/s` | `122.4 / 125.6` | `2,898 / 2,899` |
| Verbatim copy (`256` tokens) | `--lookup 7` | `365.4 tok/s` | n/a | `98.0` | `2,484` |

Additional live Strix Halo measurements on EXL3 `4.08 HQ` (`performance` profile, ROCm 10.2):

- **Wide copy verification (`CRUCIBLE_SPEC_SPAN=16`, Dec 22, 2026 vs `v0.53.0`):** Tested on 384 tokens across 4 launches per arm with identical token IDs.
  Greedy edit rose `287.8 -> 343.9 tok/s` (`+19.5%`), refactor `304.7 -> 364.6` (`+19.7%`), copy `301.0 -> 377.3` (`+25.3%`), and 4K copy `268.2 -> 324.1` (`+20.8%`).
  Sampled (`T=0.7`) edit rose `+19.4%` and copy `+21.6%`; JSON rose `+0.8%`.
  Peak GTT rose `0.04 GiB` (`35.22 -> 35.26 GiB`).
- **DFlash2 hybrid `Q4_64` body (`v0.44.24`, ABBA):** Non-thinking reached `162.37 tok/s` greedy (`+39.1%`) and `152.69 tok/s` sampled (`+36.3%`).
  Thinking reached `158.62 tok/s` greedy (`+32.7%`) and `145.77 tok/s` sampled (`+30.7%`).
- **Hybrid `Q8/Q4_1` KV cache (`--kv-cache-dtype q8-q4_1`, `v0.44.20`, `C=16`):** At `128K`, peak UMA dropped from `72.16` (`fp16`) to `51.50` (`q8`) and `46.69 GiB` (`q8-q4_1`).
  At `256K`, peak UMA dropped from `76.53` (`q8`) to `66.88 GiB` (`q8-q4_1`).
  Quality held at `64/64` top-1 agreement each on `short_256` and `long_4k`, and `12/12` needle recall at `32K` and `128K`.
- **BF16 GDN state storage (`CRUCIBLE_GDN_STATE_BF16=auto`, `v0.44.16`):** `C=16` sampled MTP-7 rose `+8.31%` to `449.36 tok/s`.
  Quality held at `64/64` top-1 agreement each on `short_256` and `long_4k`, and `6/6` needle recall at `32K` and `128K`.

See [CHANGELOG.md](../CHANGELOG.md) and [RESULTS.md](RESULTS.md) for historical release progression.

## Reproducible long-context suite (4K to 1M, greedy)

Measured on Dec 4, 2026 on Radeon 8060S (`v0.42.6`, 128 GB UMA, ROCm 7.2.4, `performance` profile, `CRUCIBLE_PLE_HOST=1`).
Each cell is 1 greedy run (`temperature 0`, `--prefill 4096 --spec 7 --lookup 7 --n 256`, 255 decode tokens).
Prompts come from `tools/bench_prompts.py` across `prose`, `code`, and mid-context `copy` retrieval at 50% depth (summary in [BENCHMARKS.md](BENCHMARKS.md)).
Whole-prompt prefill is the median of the three workloads.
Depth-segment prefill is `(N1 - N0) / (T1 - T0)` between adjacent tiers.
Decode rates are measured at each context depth; every `copy` run matched all 255 generated tokens (including both edits) verbatim.

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/qwen4-prefill-by-context-dark.svg"><img src="img/qwen4-prefill-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B: Prefill (whole-prompt avg), average over the whole prompt (median of 3 workloads: prose, code, copy; 1 run each; performance profile, ROCm 7.2.4) in tokens per second: 5.05 bpw from 3,358 at 4K to 1,908 at 1M; FP8 from 1,385 at 4K to 1,059 at 1M. v0.42.6, Dec 4, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/qwen4-prefill-depth-by-context-dark.svg"><img src="img/qwen4-prefill-depth-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B: Prefill at depth (segment), incremental depth-segment prefill rate (N1-N0)/(T1-T0) derived from the runs at 2 tiers, in tokens per second: 5.05 bpw from 3,358 at 4K to 1,605 at 1M; FP8 from 1,385 at 4K to 942 at 1M. v0.42.6, Dec 4, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/qwen4-decode-by-context-dark.svg"><img src="img/qwen4-decode-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B: Decode at depth, greedy decode speed at this context depth (5.05 bpw · K8 MTP + lookup, --spec 7 --lookup 7), in tokens per second: copy from 178.3 at 4K to 140.5 at 1M; code from 107.7 at 4K to 73.7 at 1M; prose from 69.4 at 4K to 55.6 at 1M. v0.42.6, Dec 4, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/qwen4-fp8-decode-by-context-dark.svg"><img src="img/qwen4-fp8-decode-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B: Decode at depth, greedy decode speed at this context depth (FP8 · BF16 MTP + lookup, --spec 7 --lookup 7), in tokens per second: copy from 116.7 at 4K to 99.0 at 1M; code from 68.6 at 4K to 53.1 at 1M; prose from 55.3 at 4K to 40.9 at 1M. v0.42.6, Dec 4, 2026."></picture>
</p>

### EXL3 5.05 bpw (`ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`, K8 `mtp.fc_hidden` + prompt lookup, `--spec 7 --lookup 7`)

| Context | Prompt tokens | Prefill avg over whole prompt (median, 3 workloads, 1 run each) | Prefill segment at depth `(N1-N0)/(T1-T0)`, derived from 2 tiers | `prose` decode at depth (greedy) | `code` decode at depth (greedy) | `copy` decode at depth (greedy) |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3,584 | 3,358 tok/s | 3,358 tok/s | 69.4 tok/s | 107.7 tok/s | **178.3 tok/s** |
| 32K | 32,256 | **3,712 tok/s** | **3,761 tok/s** | 73.2 tok/s | 90.0 tok/s | **179.9 tok/s** |
| 128K | 130,560 | 3,487 tok/s | 3,419 tok/s | 65.8 tok/s | 89.6 tok/s | 160.2 tok/s |
| 256K | 261,632 | 2,986 tok/s | 2,612 tok/s | 58.8 tok/s | 99.2 tok/s | 178.4 tok/s |
| 512K | 523,776 | 2,353 tok/s | 1,942 tok/s | 63.2 tok/s | 92.2 tok/s | 156.5 tok/s |
| 1M | 1,048,064 | **1,908 tok/s** | **1,605 tok/s** | **55.6 tok/s** | **73.7 tok/s** | **140.5 tok/s** |

### Official FP8 (`Qwen/Qwen4-35B-A3B-FP8`, BF16 `mtp.fc_hidden` + prompt lookup, `--spec 7 --lookup 7`)

| Context | Prompt tokens | Prefill avg over whole prompt (median, 3 workloads, 1 run each) | Prefill segment at depth `(N1-N0)/(T1-T0)`, derived from 2 tiers | `prose` decode at depth (greedy) | `code` decode at depth (greedy) | `copy` decode at depth (greedy) |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3,584 | 1,385 tok/s | 1,385 tok/s | 55.3 tok/s | 68.6 tok/s | 116.7 tok/s |
| 32K | 32,256 | **1,521 tok/s** | **1,540 tok/s** | 52.3 tok/s | 64.4 tok/s | 116.8 tok/s |
| 128K | 130,560 | 1,482 tok/s | 1,470 tok/s | 51.6 tok/s | 66.9 tok/s | 110.9 tok/s |
| 256K | 261,632 | 1,347 tok/s | 1,235 tok/s | 48.4 tok/s | 60.1 tok/s | 109.1 tok/s |
| 512K | 523,776 | 1,208 tok/s | 1,096 tok/s | 46.5 tok/s | 57.8 tok/s | 106.9 tok/s |
| 1M | 1,048,064 | **1,059 tok/s** | **942 tok/s** | 40.9 tok/s | 53.1 tok/s | **99.0 tok/s** |

### MTP + lookup (`--spec 7 --lookup 7`) vs DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, `--dflash --spec 7 --lookup 0`, greedy)

On this `v0.42.6` greedy suite, `MTP + lookup` decoded faster than early `DFlash2` (`--dflash --spec 7 --lookup 0`, with `--ctx` set to each tier).

| Checkpoint | Context | `prose` decode at depth (MTP / DFlash2) | `code` decode at depth (MTP / DFlash2) | `copy` decode at depth (MTP / DFlash2) |
|---|---|---:|---:|---:|
| `5.05 bpw` | 4K | **69.4** / 41.4 tok/s | **107.7** / 64.6 tok/s | **178.3** / 72.5 tok/s |
| `5.05 bpw` | 32K | **73.2** / 42.5 tok/s | **90.0** / 72.7 tok/s | **179.9** / 68.9 tok/s |
| `5.05 bpw` | 128K | **65.8** / 37.7 tok/s | **89.6** / 77.8 tok/s | **160.2** / 68.3 tok/s |
| `FP8` | 4K | **55.3** / 26.8 tok/s | **68.6** / 41.6 tok/s | **116.7** / 43.0 tok/s |
| `FP8` | 32K | **52.3** / 24.5 tok/s | **64.4** / 50.2 tok/s | **116.8** / 48.3 tok/s |
| `FP8` | 128K | **51.6** / 27.5 tok/s | **66.9** / 47.3 tok/s | **110.9** / 46.4 tok/s |

Reproduce the Qwen4 long-context suite:

```sh
python3 tools/bench_prompts.py --suite-dir /tmp/qwen4-bench --tiers 4k,32k,128k,256k,512k,1m \
  --reserve 512 --checkpoint ~/models/Qwen4-35B-A3B-EXL3-5.05bpw
CRUCIBLE_PLE_HOST=1 build/engine/crucible-qwen4 gen ~/models/Qwen4-35B-A3B-EXL3-5.05bpw \
  --ids-file /tmp/qwen4-bench/copy_1m.ids --ctx 1048576 --prefill 4096 --spec 7 --lookup 7 --n 256
```

To test DFlash2 instead of native MTP with prompt lookup off, replace `--spec 7 --lookup 7` with `--dflash ~/models/Qwen4-35B-A3B-Dflash2 --spec 7 --lookup 0`.

## Quality against BF16

Measured on Dec 4, 2026 against the BF16 gold reference (`Qwen/Qwen4-35B-A3B`, revision `849378c8db0d4537b7c6731738147378729d8920`).
All Crucible rows match the `v0.42.5` release `crucible-qwen4` binary bit for bit.
Lower KL is closer to BF16.

| Candidate vs BF16 (mean KL [95% CI] / top-1) | short (14 seq, 4,059 rows) | 4K (2 seq, 537 rows) | 32K (2 seq, 536 rows) | all (18 seq, 5,132 rows) |
|---|---|---|---|---|
| Noise floor: BF16 weights, attention kernel order change only (short/4K: eager vs sdpa; 32K: sdpa vs eager, both in 1,024-row query blocks) | 0.0256 [0.0211, 0.0304] / 94.60% | 0.0382 [0.0231, 0.0558] / 94.41% | 0.0390 [0.0241, 0.0551] / 93.10% | n/a |
| Crucible FP8 (`Qwen/Qwen4-35B-A3B-FP8`) | 0.0376 [0.0307, 0.0457] / 93.94% | 0.0776 [0.0399, 0.1251] / 92.36% | 0.0645 [0.0385, 0.0960] / 91.04% | 0.0446 [0.0363, 0.0535] / 93.47% [92.56, 94.41] |
| Crucible EXL3 5.05 (`ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`) | 0.0370 [0.0305, 0.0443] / 93.69% | 0.0721 [0.0396, 0.1089] / 92.55% | 0.0598 [0.0393, 0.0843] / 91.60% | 0.0431 [0.0359, 0.0509] / 93.36% [92.46, 94.29] |
| Crucible EXL3 4.08 (`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq`) | 0.0625 [0.0526, 0.0731] / 91.55% | 0.1022 [0.0622, 0.1474] / 89.20% | 0.1015 [0.0538, 0.1594] / 89.37% | 0.0707 [0.0592, 0.0823] / 91.08% [89.90, 92.31] |
| HF FP8, dequantized (quantization only) | 0.0333 [0.0278, 0.0393] / 93.47% | 0.0701 [0.0381, 0.1037] / 92.92% | 0.0625 [0.0335, 0.1038] / 90.11% | 0.0402 [0.0329, 0.0477] / 93.06% [92.03, 94.06] |
| Crucible FP8 vs HF FP8 (engine only) | 0.0304 [0.0248, 0.0368] / 94.41% | 0.0571 [0.0317, 0.0854] / 91.99% | 0.0566 [0.0327, 0.0831] / 90.86% | 0.0360 [0.0296, 0.0428] / 93.78% [92.80, 94.74] |

The 95% confidence intervals use a cluster bootstrap over 32-row blocks inside each sequence (2,000 resamples).
Whole-sequence bootstraps give wider intervals (for example, Crucible FP8 across all rows: `0.030` to `0.061`).

Method and scope:

- **Scoring:** Teacher-forced next-token scoring over the full vocabulary at `--spec 0` through single-row decode.
  `KL(BF16 || X)` uses float64 from centered FP16 logits (FP16 storage changes per-row KL by at most `7.8e-5` and means by less than `1e-5`).
  Top-1 agreement compares FP32 argmax token IDs.
- **BF16 reference:** Hugging Face `transformers` (`5.26.0`, PyTorch `2.10` ROCm) ran with one-layer streaming and an FP32 `lm_head`.
  Short and 4K used SDPA; 32K used 1,024-row query-block eager attention.
- **Evaluation set:** 18 sequences (`5,132` rows) span five categories.
  Three short categories cover thinking chat (`3`, `977` rows), Chinese (`3`, `650` rows), and tool calls (`3`, `934` rows).
  It also includes public-domain prose (`2` short, `1` at 4K, `1` at 32K) and Python standard-library code (`3` short, `1` at 4K, `1` at 32K).
  The 4K and 32K tiers have 2 sequences each (about 17 blocks per tier), so their intervals are wide.
- **EXL3 vs FP8 reference:** Against Crucible FP8 over `5,132` rows, EXL3 `4.08 bpw` gives mean KL `0.0613 [0.0519, 0.0714]` (`92.15%` top-1).
  EXL3 `5.05 bpw` gives `0.0426 [0.0348, 0.0508]` (`93.30%` top-1).
  At `--spec 0`, the MTP head does not run.
- **Near-ties and router noise:** On short + 4K (`4,596` rows), Crucible FP8 reaches `98.23%` top-1 agreement at BF16 log-prob margin `0.5` or more.
  Agreement reaches `99.27%` at margin `1.0` or more.
  Across the 40 MoE layers, the top-8 expert set differs in `38.1%` of row-layers for HF FP8 vs BF16 (mean overlap `7.50` of `8`).
  The BF16 kernel-order noise floor differs in `31.6%` of row-layers (mean overlap `7.59` of `8`).
  Both rates rise with layer depth (`57.3%` at layer 31 for HF FP8; `53.3%` at layer 36 for the noise floor).
  Row KL shows near-zero correlation with flipped layer count (`-0.008` for HF FP8, `0.003` for the floor).
  Read every row in the table against the `0.0256` to `0.0390` KL noise floor.

## Head-to-head comparison (Radeon 8060S, balanced profile)

Measured on Dec 6, 2026 on one AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GB shared LPDDR5X, Arch ROCm `7.2.4`).
Every run used the `balanced` (~100 W) firmware power profile (`sclk` `2,774` to `2,899 MHz`).
Each cell is the median of 3 interleaved ABAB runs on identical `code` prompts from `tools/bench_prompts.py`.
Runs used `512` and `17,408` prompt tokens, `256` output tokens, `ctx = 32768`, FP16 KV cache, and `cached_tokens = 0`.

- **Engines and builds:** `Crucible v0.42.13` (`cdd0057f`, `CRUCIBLE_PLE_HOST=1`) and `Gufo v0.40.0` (`37f2000f`, `-DGUFO_EXTENSIONS=qwen4_35b_a3b`, ROCm `7.2.4`, `--sessions 1 --cache-ram-bytes off`).
  `llama.cpp` ran at commit `e339c7d3` on Vulkan (`-DGGML_VULKAN=ON`, Mesa RADV `1:26.2.5-1`, `-ngl 999 -fa on`) and ROCm (`-DGGML_HIP=ON -DGPU_TARGETS=gfx1151`, ROCm `7.2.4`, `-ngl 999 -fa on`).
- **Checkpoints:** Crucible ran `EXL3 4.08 bpw` (`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` + `mtp_fc_hidden_bf16.safetensors`, `28.98 GiB`) and `EXL3 5.05 bpw` (`ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`, `43.01 GiB`).
  Gufo and `llama.cpp` ran `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (`85a51187...`, `33.75 GiB`, built-in `blk.40` MTP head).
- **Metric definitions:** Acceptance (`17K` tier) is `accepted_draft_tokens / proposed_draft_tokens` (`%`), alongside `delivered_tokens / verify_forwards`.
  Crucible and `llama.cpp` divide decode speed by `N - 1` (`255`) tokens after prefill; Gufo divides `predicted_n` (`256`) by `predicted_ms` (about `0.4%` difference).

### Greedy (`temperature = 0`, `presence_penalty = 0`, `balanced` profile, median of `3` ABAB reps)

| Engine and pack | Spec / lookup | Short `512` decode (tok/s) | Cold `17K` prefill (tok/s) | `17K` prefill wall (s) | Post-`17K` decode (tok/s) | MTP accept (`17K`, %) | Delivered / fwd (`17K`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Crucible `v0.42.13` `EXL3 4.08+BF16` (default) | `--spec 7 --lookup 7` | 123.1 | **3,663.2** | **4.75** | 118.3 | 73.9% | 2.43 |
| Crucible `v0.42.13` `EXL3 4.08+BF16` (pure MTP) | `--spec 7 --lookup 0` | **128.3** | 3,657.2 | 4.76 | **118.4** | 75.8% | 2.43 |
| Crucible `v0.42.13` `EXL3 5.05` (default) | `--spec 7 --lookup 7` | 104.0 | 3,557.0 | 4.89 | 96.7 | 70.5% | 2.38 |
| Crucible `v0.42.13` `EXL3 5.05` (pure MTP) | `--spec 7 --lookup 0` | 100.6 | 3,569.1 | 4.88 | 96.4 | 75.1% | 2.38 |
| Gufo `v0.40.0` `UD-Q4_K_XL` (ROCm) | `--speculative mtp` (lookup on) | 107.0 | 3,069.2 | 5.67 | 96.3 | 69.6% | 2.64 |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (Vulkan) | `--spec-type draft-mtp` (depth 3) | 69.9 | 1,001.4 | 17.38 | 63.3 | 50.5% | 2.48 |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (ROCm) | `--spec-type draft-mtp` (depth 3) | 62.8 | 1,067.9 | 16.30 | 59.7 | 55.4% | 2.64 |
| Crucible `v0.42.13` `EXL3 4.08` (no spec) | `--spec 0 --lookup 0` | 68.3 | 3,673.5 | 4.74 | 65.8 | 0.0% | 1.00 |
| Crucible `v0.42.13` `EXL3 5.05` (no spec) | `--spec 0 --lookup 0` | 56.4 | 3,635.4 | 4.79 | 55.1 | 0.0% | 1.00 |
| Gufo `v0.40.0` `UD-Q4_K_XL` (ROCm, no spec) | `--speculative off` | 55.5 | 3,356.4 | 5.19 | 52.9 | 0.0% | 1.00 |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (Vulkan, no spec) | no `--spec-type` | 49.7 | 1,115.4 | 15.61 | 46.6 | 0.0% | 1.00 |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (ROCm, no spec) | no `--spec-type` | 43.4 | 1,111.2 | 15.67 | 39.3 | 0.0% | 1.00 |

### Sampled (`T = 0.7`, `top_p = 0.80`, `top_k = 20`, `min_p = 0.0`, `presence_penalty = 1.5`, `balanced` profile, median of `3` ABAB reps)

All engines ran with identical Qwen4 non-thinking model-card sampling settings (`seed = 42 + rep`):

| Engine and pack | Spec / lookup | Short `512` decode (tok/s) | Cold `17K` prefill (tok/s) | `17K` prefill wall (s) | Post-`17K` decode (tok/s) | MTP accept (`17K`, %) | Delivered / fwd (`17K`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Crucible `v0.42.13` `EXL3 4.08+BF16` (default) | `--spec 7 --lookup 7` | **114.2** | 3,705.1 | 4.70 | **106.8** | 64.4% | 2.28 |
| Crucible `v0.42.13` `EXL3 4.08+BF16` (pure MTP) | `--spec 7 --lookup 0` | 113.0 | **3,710.3** | **4.69** | 105.8 | 69.2% | 2.30 |
| Crucible `v0.42.13` `EXL3 5.05` (default) | `--spec 7 --lookup 7` | 93.4 | 3,600.2 | 4.83 | 85.9 | 62.5% | 2.24 |
| Crucible `v0.42.13` `EXL3 5.05` (pure MTP) | `--spec 7 --lookup 0` | 94.4 | 3,588.4 | 4.85 | 86.2 | 65.0% | 2.22 |
| Gufo `v0.40.0` `UD-Q4_K_XL` (ROCm) | `--speculative mtp` (lookup on) | 95.8 | 3,171.2 | 5.49 | 88.7 | 60.8% | 2.56 |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (Vulkan) | `--spec-type draft-mtp` (depth 3) | 65.9 | 1,008.9 | 17.25 | 61.7 | 47.9% | 2.42 |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (ROCm) | `--spec-type draft-mtp` (depth 3) | 59.9 | 1,074.8 | 16.20 | 54.1 | 49.5% | 2.46 |

### Quality and `32K + 256` unified memory across packs

Quality uses the 18-sequence (`5,132`-row) BF16-gold evaluation above (`Qwen/Qwen4-35B-A3B` `849378c8...`).
Runtime memory was measured on `code_32k` (`32,256` prompt + `256` decode tokens, `ctx = 32768`, FP16 KV cache, default speculation).
`GPU delta` is peak AMD DRM `vram + gtt` above idle, and host memory separates non-reclaimable `/proc/<pid>/smaps` `RssAnon` from clean file pages:

| Pack and engine | On-disk (GiB) | GPU delta (GiB) | Host `RssAnon` (GiB) | Clean file RSS (GiB) | GPU + non-reclaimable host (`+PLE`) (GiB) | BF16-gold mean KL `[95% CI]` | Top-1 |
|---|---:|---:|---:|---:|---:|---|---:|
| Crucible `v0.42.13` `EXL3 5.05` | 43.01 | 30.20 | 0.18 | 0.08 (PLE) | **30.46** | **`0.0431 [0.0359, 0.0509]`** | 93.36% |
| Crucible `FP8` (`v0.42.5`, bit-equal) | 56.03 | 42.68 | 0.19 | ~0.08* (sharded PLE) | **42.87*** | `0.0446 [0.0363, 0.0535]` | 93.47% |
| Gufo `v0.40.0` `UD-Q4_K_XL` (ROCm) | 33.75 | 32.06 | 1.11 | 5.63 (GGUF) | **33.17** (`38.78` incl. GGUF RSS) | `0.0528 [0.0448, 0.0608]` | 92.54% |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (Vulkan) | 33.75 | 24.71 | 11.06 | 0.00 | **35.77** | `0.0528 [0.0448, 0.0608]` | 92.54% |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (ROCm) | 33.75 | 24.43 | 11.71 | 0.00 | **36.14** | `0.0528 [0.0448, 0.0608]` | 92.54% |
| Crucible `v0.42.13` `EXL3 4.08+BF16` | 28.98 | 25.45 | 0.18 | 0.08 (PLE) | **25.71** | `0.0707 [0.0592, 0.0823]` | 91.08% |

`*` `Crucible FP8` shards its `19.07 GiB` PLE table across `model-00001..00011-of-00033.safetensors`.
`42.87 GiB` sums `GPU delta` (`42.68 GiB`) and `RssAnon` (`0.19 GiB`); demand-paged PLE RSS is ~`0.08 GiB`.

- **Paired quality ordering (18-cluster 95% CI, `5,132` rows):** `EXL3 5.05` beats `UD-Q4_K_XL` (`+0.00970`, CI `[+0.00422, +0.01599]`).
  `UD-Q4_K_XL` beats `EXL3 4.08` (`-0.01794`, CI `[-0.02508, -0.01121]`).
- **Host PLE residency:** With `CRUCIBLE_PLE_HOST=1`, Crucible demand-pages touched `ngram_embedding` pages (`0.08 GiB` reclaimable clean file RSS on `code_32k + 256`).
  `llama.cpp` Vulkan and ROCm keep the `10.73 GiB` PLE table in non-reclaimable anonymous RAM (`11.06` and `11.71 GiB` `RssAnon`).
- **TensorFold `1.3.10` (`TFQ Pro 4.00 bpw`, `60.81 GiB`):** BF16-gold KL measured `0.0568 [0.0482, 0.0655]` (`92.56%` top-1).
  The `1.3.10` Linux release ships CUDA only, and source `45aae07b` has no Qwen4 HIP path.
  Unmodified `vulkan_tf` refuses `TFQ Pro 4.00` (`error: VulkanTfq6UnsupportedFormat` on `6,576` rate-6 expert tensors).
  A locally patched RADV `vulkan_tf` build ran `n = 2` interleaved pairs against Crucible `v0.42.9` `EXL3 4.08` (balanced profile).
  On a `20`-token prompt and `256`-token reply, it decoded at `0.060x` of default spec (`4.6` / `5.0` vs `79.7` / `79.5 tok/s`).
  Against `--spec 0` (`69.7` / `69.3 tok/s`), it decoded at `0.069x`.
  On `2,048`-token prefill, it ran at `0.0021x` (`7.0` / `6.8` vs `3,337` / `3,346 tok/s`).

Reproduce the `512` and `17,408`-token `code` prompts:

```sh
python3 tools/bench_prompts.py --workload code --tokens 512 \
  --checkpoint ~/models/Qwen4-35B-A3B-EXL3-5.05bpw --out-ids /tmp/h2h/code_512.ids
python3 tools/bench_prompts.py --workload code --tokens 17408 \
  --checkpoint ~/models/Qwen4-35B-A3B-EXL3-5.05bpw --out-ids /tmp/h2h/code_17k.ids
CRUCIBLE_PLE_HOST=1 build/engine/crucible-qwen4 gen ~/models/Qwen4-35B-A3B-EXL3-5.05bpw \
  --ids-file /tmp/h2h/code_17k.ids --ctx 32768 --prefill 4096 --spec 7 --lookup 7 --n 256 \
  --temperature 0 --presence-penalty 0
```

All Qwen4 kernels compile with zero scratch and zero register spills (`SCRATCH=0`, `VSPILL=0`, `SSPILL=0`).

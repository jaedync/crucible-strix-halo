# Qwen4-35B-A3B

Crucible supports `Qwen/Qwen4-35B-A3B-FP8` (native FP8 E4M3FN 128x128 block-scaled routed MoE + BF16 dense +
FP8/BF16 PLE) and Qwen4 EXL3 checkpoints (`ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw` with K8 head/dense/shared/PLE
and K5 routed, `heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` 4.08 bpw EXL3 + 4-bit EXL3 PLE, and Turboderp `3.17 bpw` and
`2.17 bpw` EXL3 checkpoints with trellis-quantized `embed_tokens`) on AMD Strix Halo
(`gfx1151`). Support includes Qwen4 control-token chat encoding, reasoning effort (`off`, `low`, `medium`, `high`,
`xhigh`), XML tool-call parsing, MTP speculative decoding with a GPU-quantized draft head, and optional DFlash2
parallel block-diffusion drafting (`RadixArk/Qwen4-35B-A3B-Dflash2`).

## Build the Qwen4 engine

`install.sh` and `./crucible update` install `build/lib/libcrucible_qwen4.so` with the server.
`build/crucible serve` loads this plugin in the server process.

For standalone `gen` or `bench`, build `build/engine/crucible-qwen4` from source:

```sh
make qwen4-engine
```

Or with CMake and Ninja (parallel multi-TU build):

```sh
cmake -S . -B build/qwen4 -G Ninja -DQWEN4_MODEL_TARGET=ON
ninja -C build/qwen4 crucible_qwen4
cp build/qwen4/bin/crucible-qwen4 build/engine/crucible-qwen4
```

## Download the weights and start the server

For EXL3 5.05bpw (recommended quality and speed; no `mtp_fc_hidden` patch needed):

```sh
hf download ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw --local-dir ~/models/Qwen4-35B-A3B-EXL3-5.05bpw
build/crucible serve ~/models/Qwen4-35B-A3B-EXL3-5.05bpw --port 8790
```

For EXL3 4.08bpw (`build/crucible serve` fetches the pinned `mtp_fc_hidden_bf16.safetensors` automatically, or run
`build/crucible fetch-mtp` / `tools/fetch_qwen4_mtp_bf16.py` ahead of time for offline use):

```sh
hf download heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq --local-dir ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq
build/crucible fetch-mtp ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq
build/crucible serve ~/models/Qwen4-35B-A3B-exl3-4.0bpw-hq --port 8790
```

For native FP8 (pass `CRUCIBLE_PLE_HOST=1` so the sharded 19 GiB PLE table stays in host memory):

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
CRUCIBLE_PLE_HOST=1 build/crucible serve ~/models/Qwen4-35B-A3B-FP8 --port 8790
```

To use DFlash2 with four streams:

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
build/crucible serve ~/models/Qwen4-35B-A3B-EXL3-5.05bpw \
  --streams 4 --dflash ~/models/Qwen4-35B-A3B-Dflash2 --port 8790 --ctx 131072
```

Use `--serial` instead of `--streams 4` for a single request at a time.
The target verifies the proposals in both modes. The checkpoint has eight rows: one anchor and seven proposals.
With a four-row limit per request, two independent prefixes can share each draft pass.
Each prefix has its own convolution boundary, attention window and selector.

For an EXL3 target with a quantized draft head, the engine can replay a full draft block.
The draft graph includes the vocabulary projection and the selector.
The host still selects the verification depth and the accepted prefix.

Set `--conversation-cache-mib` to enable the cache with DFlash2.
Snapshots and slot checkpoints keep the target state. On resume, the draft KV window starts with the new rows.
The draft model needs about 10 MiB of KV storage per slot in addition to its shared weights.

`build/crucible serve` detects Qwen4 from `config.json`, loads `libcrucible_qwen4.so` in-process (or uses
`build/engine/crucible-qwen4` when passed via `--engine`), enables `CRUCIBLE_PLE_HOST=1` automatically when a standalone
`ngram_embedding.safetensors` file is present (pass `CRUCIBLE_PLE_HOST=1` explicitly for sharded FP8 checkpoints), sets
the default model ID to `qwen4-35b-a3b`, and prepends `.crucible/rocm-runtime/lib` automatically when a private ROCm
runtime is installed.
The default context is 262144 tokens before memory fit. Qwen4 supports native RoPE up to 1M tokens.
The paged pool shares prefixes without a separate host cache. Serial execution, fixed short slots and loop adapters use 2048 MiB by default.
Use `--conversation-cache-mib N` to change this budget. The server clamps oversized `max_tokens` by default.
Use `--no-clamp-max-tokens` to reject oversized values with HTTP 400. A request with no `max_tokens` gets all the context room after its prompt
(`--default-max-tokens max`; give a number to cap it). Avoid `--ctx 1048576` unless you need full 1M context, as it
allocates about 35 GB of KV cache per slot. Leave `CRUCIBLE_DRAFT_HEAD` unset so Qwen4 uses the fast adaptive `q2`
draft head instead of the larger `exl3` draft head.

`build/crucible fetch-mtp` and `tools/fetch_qwen4_mtp_bf16.py` probe the checkpoint's MTP revision (`pre-1207` vs
Dec 7 `1207`) before fetching the 8.4 MB BF16 `mtp.fc_hidden.weight` tensor into `mtp_fc_hidden_bf16.safetensors`
(using pinned Hugging Face commits and fail-closed SHA-256 verification, or `--from-local DIR` offline), so `1207`
packs are never overwritten with pre-1207 weights. You can also place an official Dec 7 (`1207`) BF16/FP8
`mtp4.safetensors` sidecar directly inside a Qwen4 EXL3 checkpoint folder; Crucible detects revision `1207`, skips
`mtp_fc_hidden_bf16.safetensors`, prunes stale `mtp.*` index entries, and loads the mixed-format MTP layer cleanly.
From `v0.43.2`, `CRUCIBLE_COMPACT_STATE=1` and `CRUCIBLE_QSA_POOL_BF16=auto` (BF16 `ik_pool` on EXL3, FP32 preserved on
FP8) are enabled by default, `--dflash` uses block-64 Q8 weights with calibrated `--draft-q 0.15` (`--draft-q 0`
disables trimming), and default-flag `build/crucible serve` auto-fits up to `12 x 262,144` sessions on a 128 GB UMA host
with `EXL3 4.08bpw`.

### Batch exactness

From `v0.42.9`, Qwen4 decode rows are independent of their batch peers across the three fixed paths (FP8 MoE down
projection `WaveSumScaled`, BF16 `o_proj` quarter-accumulator merge for `R = 5..8`, and int8 hyper-connection read
`LaunchHcQ8Rows` for `R <= 16`). Measured on the `v0.42.9` `crucible-qwen4` release binary:

- **Kernel row-invariance test (`tests/qwen4_batch_rows_test.hip`, R = 1..16):** build and run with
  `make gpu-tests && ./build/tests/qwen4_batch_rows_test` (expect `qwen4_batch_rows_test: PASS (0 failed)`). All 14 of
  14 checks pass on the GPU with the `v0.42.9` release binary (the `v0.42.8` kernels fail 6).
- **Batched server (greedy, 32 prompts, up to 256 tokens each):** 32 of 32 requests matched at 4 and 8 sessions against
  1 session, with both `--spec 0` and default speculation, and default speculation matched `--spec 0` at 1 session
  (32 of 32), on FP8, EXL3 `4.08 bpw`, and EXL3 `5.05 bpw`.
- **Batch CLI (`gen --batch-list`, B = 1..8, 32 tokens):** 39 of 39 streams matched single-stream
  `gen --chunk 8 --prefill 0` bit for bit across all 41 layer residual dumps and token IDs on FP8, EXL3 `5.05 bpw`, and
  EXL3 `4.08 bpw`. Compare batch streams only with single runs that use the same prefill mode; plain `gen` uses
  automatic GEMM prefill, whose bits differ by design.
- **Single-request baseline against `v0.42.8`:**
  - On EXL3 `4.08 bpw` and `5.05 bpw`, single-request output is unchanged at the default verify span (8 of 8 test
    prompts in every mode including `--prefill 0`, and 10 of 10 short prompts of 5 to 16 tokens).
  - On FP8, single-request `--spec 0` output with the default prefill is unchanged on the test prompts (8 of 8
    bit-identical step logits and IDs; 32 of 32 server requests).
  - On FP8, every pass of 2 to 16 rows now gives the one-row result, so output changes against `v0.42.8` where such
    passes occur: default speculation (5 of 8 test prompts kept the same IDs; it now equals the `--spec 0` output, 32 of
    32 server requests), `--prefill 0` and `gen --chunk` (3 of 8 kept the same IDs, 0 of 8 step logits), short prompts
    of 5 to 16 tokens under default prefill (3 of 10 kept the same IDs; a long prompt with 5 to 8 tokens past a multiple
    of 4096 gets new logits, while the measured 4,101-token prompt kept its IDs and a remainder of 12 tokens was
    unchanged), and session tail restore.
- **Additional measured modes (`v0.42.9` release binary):**
  - Abliterated mode: EXL3 `5.05 bpw` with the Heretic sidecar (`2e7d929b...`), `gen --batch-list` B = 1..8: 39 of 39
    streams exact across all 41 layer dumps.
  - Sampled requests with a fixed seed and default speculation (`temperature 0.8`, `top_p 0.95`, 32 prompts): on FP8 and
    EXL3 `4.08 bpw`, 4 sessions matched 1 session (32 of 32) and repeated 1-session runs matched (32 of 32).
  - Long-context batching: EXL3 `5.05 bpw`, 4 streams with 16K prompts (`128` output tokens, `--spec 0`,
    `--prefill 0 --chunk 8`): all 4 streams matched single-stream token IDs.
- **Verify spans of 9 to 16 rows (`CRUCIBLE_SPEC_SPAN`, default 16):** On EXL3 `4.08 bpw`, `5.05 bpw` and FP8,
  `tests/spec_span_parity_gpu_test.hip` compares all logits of 192 generated rows for each span of 2 to 16 rows, with rejected drafts and with a save and a
  restore of the conversation state. In default mode, each span of 9 to 16 rows gives the bits of an 8-row span. With
  `CRUCIBLE_EXACT=1`, each span of 2 to 16 rows gives the bits of one-row decode. In `v0.42.9`, a double rounding in
  `GdnVerifyKernel` made span 13 match span 8 on 1 of 32 requests (`tests/test_gdn_verify_qwen4_isa.py` guards it).
  One session copies up to 7 tokens in a pass at first. The next copy grows to 11 and then to 15 tokens while the target
  accepts all of them, and a miss gives 7 again. After a wide copy that keeps 7 tokens or fewer, the next wide copy waits
  for 2 or 4 full copies, because repeated JSON keys end early each time.
- **Speed of the wide copies (Dec 22, 2026, against v0.53.0, `performance` profile, `4.08 bpw`, MTP-7, 384 tokens, 4 process
  launches for each arm, equal token IDs in all cells):** greedy file edit `287.8 -> 343.9 tok/s` (`+19.5%`), refactor
  `304.7 -> 364.6` (`+19.7%`), copy `301.0 -> 377.3` (`+25.3%`), copy after a 4K prompt `268.2 -> 324.1` (`+20.8%`). Sampled
  (`T=0.7`) edit `+19.4%` and copy `+21.6%`. JSON `+0.8%`. Code, prose, poem, math and article stay within `0.3%`, greedy
  and sampled, and 4 sessions stay within `0.1%`. Peak GTT rises by `0.04 GiB` (`35.22 -> 35.26 GiB`).
- **Speed ratios (balanced profile, median of 4 interleaved pairs, `v0.42.9 / v0.42.8`):** batch decode `B = 1 / 4 / 8`:
  `1.000 / 1.000 / 0.996`; server at 1 session (default speculation): FP8 `0.995`, `4.08` `0.998`; server at 4 sessions
  (default speculation): FP8 `0.972`, `4.08` `1.017`. The FP8 ratios compare different generated text at 1 and 4
  sessions, because FP8 default-speculation output changed in this release (0 of 8 speed prompts equal). The `4.08 bpw`
  4-session ratio also compares different text, because `v0.42.8` output at 4 sessions differed from single runs (7 of
  8 prompts).

- **v0.42.10 additions and gate results:**
  - `tests/qwen4_batch_rows_test.hip` passes 16 of 16 checks (adds square `O = I = 2048` row invariance).
  - Greedy batched server (32 prompts): 32 of 32 matched across `c1/c4/c8` (`--spec 0` and default) on `FP8`, `4.08`,
    and `5.05` against `v0.42.9`, and 32 of 32 matched across `c1/c4` on Turboderp `3.17 bpw` and `2.17 bpw`.
  - Full-vocab BF16 gold KL (`18` sequences, `5,132` rows): `4.08 bpw` (`KL 0.07071`, `91.08%` top-1), `5.05 bpw`
    (`KL 0.04307`, `93.36%` top-1), and `FP8` (`KL 0.04459`, `93.47%` top-1) are unchanged against `v0.42.9`
    (`dKL = +0.000000`, `dTop1 = +0.000 pp`). Turboderp `3.17 bpw` measured `KL 0.11429` (`88.37%` top-1) and `2.17 bpw`
    measured `KL 0.27485` (`83.67%` top-1); `packed16` vs `--spec 0` matched `11,103/11,103` bit-exact
    (`max_abs = 0.000e+00`) on `FP8` (and FP8 span 13), `3.17 bpw`, and `2.17 bpw`.
  - Short-prompt and leftover-tail gate (`5, 6, 8, 12, 16` tokens, 2 each, plus `4101` and `4108` tokens; default prefill
    and `--prefill 0`): 12 of 12 IDs and 12 of 12 step logits matched vs `v0.42.9` on `FP8`, `4.08`, and `5.05`, and vs
    the pre-release Turboderp baseline on `3.17` and `2.17`.
  - Speed ratios (balanced profile, ratio only, median of 5 interleaved ABAB pairs, `v0.42.10 / v0.42.9`): FP8+BF16 prefill
    `1.242x / 1.449x / 1.455x` at `L = 512 / 2048 / 8192` (final prompt logit vector bit-exact, `max_abs = 0.000e+00`);
    concurrent decode (`--spec 7`, `B = 1 / 2 / 4`): FP8 `0.998x / 1.034x / 1.179x`, `5.05 bpw` `1.034x / 1.025x / 1.063x`,
    `4.08 bpw` `1.002x / 1.011x / 1.005x`.

Use `tools/qwen4_batch_gate.py` (`Q4BATCH PASS`) to run the fail-closed Qwen4 batch exactness gate alongside
`tools/gates.py` (which covers Flash-Next).

### DeepConf scores for greedy batches

Enable the optional readout with `--deepconf 1` in the standalone batch command:

```sh
build/engine/crucible-qwen4 gen "$CKPT" --streams 1 --ids 1,2,3 --n 32 --deepconf 1
```

The command prints a JSON summary for each stream. Scores use raw logits at temperature 1.
`mean_conf` is the mean negative log probability of the 20 highest finite logits, in nats.
With fewer finite logits, the score uses all of them. A larger score indicates a more concentrated distribution.
The tracker also reports entropy, the chosen log probability, and statistics for 128-token windows.

The GPU writes 16 bytes per target row. The screened EXL3 head estimates the mass and entropy of unselected blocks.
If the estimated tail exceeds 15% of the total mass, the engine recomputes the score with full logits.
This retry preserves the original token selection. Set `CRUCIBLE_EXACT=1` to use full logits for all rows.

## Default sampling and greedy vs sampled speed

From `v0.42.5`, Qwen4 checkpoints run with thinking on by default (template effort `high`; use `--default-thinking off`
to turn it off) and apply the Qwen4-35B-A3B model-card sampling defaults for any omitted request field:

| Effective mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` |
|---|---:|---:|---:|---:|---:|
| Thinking (default) | `1.0` | `0.95` | `20` | `0.0` | `0.0` |
| Non-thinking (`enable_thinking: false`) | `0.7` | `0.80` | `20` | `0.0` | `1.5` |

Request fields override server flags. The server uses the [sampling defaults](SERVER.md#server-defaults) for fields that the client omits.
If the server skips thinking for a short request, it uses the non-thinking defaults.
For pure greedy decoding, send `temperature: 0` or start the server with `--temperature 0`.
At zero temperature, the server applies only the penalties that you set with a flag or a request field.

Speculative drafting accepts fewer draft tokens under sampling than under greedy decoding. Default sampled Qwen4
requests therefore decode more slowly than the greedy MTP speeds in the tables below. With the model-card sampling
defaults, 4K decode was about 11% to 12% slower than greedy in thinking mode on both EXL3 packs (draft acceptance
dropped from 74% to 67% on 4.08bpw with the BF16 sidecar and from 71% to 65% on 5.05bpw; one request per mode,
balanced power profile, 1,536-token budget; each mode produced a different answer).

## Latest measured highlights (v0.43.2 to v0.44.12)

Measured live on AMD Radeon 8060S (`gfx1151`, 128 GB UMA):

- **MALL-preserving streaming GDN state and single-pass 32-row EXL3 ring (As of `v0.44.12`, 4-round same-prompt ABAB vs `v0.44.11` on `4.08 HQ`, vendor non-thinking sampled `T=0.7, top_p=0.80, top_k=20, P=1.5`, `performance` profile, `9/9` `CRUCIBLE_EXACT=1` parity):** Routes `>= 8`-span packed GDN verification to streaming loads/stores (`state_cache = 6`) and fuses `R=17..32` `G.a_out` into single-pass `LinRingRowsDyn32Kernel<true>`, cutting `C=16` no-stall `ms/pass` `62.41 -> 60.42 ms` (`-3.19%`, aggregate `389.37 -> 425.56 tok/s`, `+9.30%`, `110.4 W`) and `C=12` `57.81 -> 56.21 ms` (`-2.78%`, `107.1 W`) with `1,159/1,159` zero-spill ROCm 10.2 kernels.

- **Single-pass `R=17..32` INT8 WMMA hyper-connections (As of `v0.44.11`, 4-round same-prompt ABAB vs `v0.44.10` on `4.08 HQ`, vendor non-thinking sampled `T=0.7, top_p=0.80, top_k=20, P=1.5`, `performance` profile, `9/9` `CRUCIBLE_EXACT=1` parity):** Cuts HC time `1.62x` at `C=12` and `1.79x` at `C=16`, lifting `C=16 MTP-7` sampled `377.67 -> 406.57 tok/s` (`+7.65%`, `62.96 ms/pass`, `108.7 W`) and `C=12 MTP-7` sampled `335.00 -> 352.60 tok/s` (`+5.25%`, `57.05 ms/pass`, `107.1 W`) with `1,158/1,158` zero-spill ROCm 10.2 kernels.

- **Sampled solo MTP overlap and draft sync cleanup (As of `v0.44.10`, matched ROCm 10.2 runtime on `4.08 HQ`, `5/5` `CRUCIBLE_EXACT=1` parity):** Overlapped MTP KV catch-up in `Solo` and removed one redundant `choice_` D2H sync per draft step (`C=1` sampled `19.47 ms/round` vs `19.54 ms` greedy; `C=16` sampled `371.21 tok/s`; `1,155/1,155` zero-spill kernels).

- **Penalty-aware GPU shortlist and expert-ordered wide MoE routing (As of `v0.44.9`, paired ABAB on `4.08 HQ`, vendor `P=1.5`, `384` tokens, `performance` profile, `100%` raw token-ID SHA-256 parity across solo and `16/16` streams):** `C=1 MTP-7` `107.41 -> 111.82 tok/s` (`+4.1%` vs `v0.44.8`, `94.3 W`), `C=12 MTP-7` `309.07 -> 336.78 tok/s` (`+9.0%` vs `v0.44.8`, `111.5 W`), `C=16 MTP-7` `353.63 -> 368.98 tok/s` (`+4.3%` over shortlist, `111.9 W`), `1,155/1,155` zero-spill ROCm 10.2 kernels.

- **Zero-spill ROCm 10.2, 140 W boost prefill, and multi-stream sampled decode (As of `v0.44.8`, `performance` profile, 102-arm sweep, full matrix in [BENCHMARKS.md](BENCHMARKS.md)):**
  - `EXL3 4.08 HQ`: cold `140 W` boost prefill `4,615.5 tok/s` (`16K`, `3.42 s`, `140.1 W`), `4,498.5 tok/s` (`32K`, `7.04 s`), `4,119.1 tok/s` (`122K`, `29.59 s`, `140.0 W`); 4-minute soak (`52 x 16K`) held `139.9 W` (`2,676 to 2,690 MHz`). Decode (`384` tokens, MTP-7, greedy / vendor-sampled `T=0.7, top_p=0.80, top_k=20, pen=1.5` for thinking off): `C=1` `138.09 / 121.35 tok/s` (`112.1 W`), `C=1` thinking on (`T=1.0, top_p=0.95, top_k=20, pen=0`) `128.29 / 115.98`, `C=4` `245.67 / 241.39`, `C=8` `285.78 / 275.07`, `C=12` `386.74 / 370.49 tok/s` (`+22.1%` sampled vs `v0.44.7`), `C=16` `399.25 / 383.12 tok/s`.
  - `EXL3 5.05 bpw`: cold `140 W` boost prefill `4,578.8` (`16K`) / `4,443.6 tok/s` (`32K`); decode (greedy / sampled): `C=1` `101.18 / 98.51 tok/s` (`103.3 W`), `C=12` `331.56 / 313.54 tok/s` (`111.3 W`).
  - `libcrucible_qwen4.so` compiles `1,155/1,155` ROCm 10.2 kernels with `SCRATCH=0, VSPILL=0, SSPILL=0`.

The earlier `balanced`-profile rows below use `EXL3 4.08 bpw` with the official Dec 7 (`1207`) `mtp4.safetensors` sidecar:

- **ROCm 10.2.0 and unified `MoeSgStageKernel<1..4>` (As of `v0.44.7`, `CRUCIBLE_PLE_HOST=1`, `--prefill 4096 --n 128`, vs `v0.44.6`):** `code_5079` MTP prefill `3,835.0 tok/s` (`+3.11%`) and decode `122.53 tok/s` (`+0.54%`); `prose_3669` AR prefill `3,836.2 tok/s` (`+1.82%`) and decode `69.57 tok/s` (`+0.22%`); `code_43441` MTP prefill `3,850.2 tok/s` (`+1.83%`); `CRUCIBLE_EXACT=1` stays `0.000000` bit-exact (`bytes_equal=True`).

- **Long-context MTP and decode (As of `v0.44.6`, `--prefill 4096 --n 128`, default `--mtp-prefix 0`, stacked ABBA vs `v0.44.5`, `0.000000` bit-exact):** `code_130323` `115.91 tok/s` decode (`+51.08%`, `2/2`, `79.2%` accept); `code_43441` `114.97 tok/s` decode (`+11.77%`, `4/4`, `3,903.0 tok/s` full-prefix prefill); `code_5079` `123.83 tok/s` decode (`+4.88%`, `4/4`); `prose_3669` AR (`--spec 0`) `70.11 tok/s` (`+3.94%`, `4/4`).
- **Cold prefill (As of `v0.44.5`, `--prefill 4096 --mtp-prefix 4096`, `0.000000` bit-exact):** `code_43441` `4,048.3 tok/s` (`6/6`), `code_5079` `3,880.3 tok/s` (`5/6`), `prose_3669` `3,816.5 tok/s` (`4/4`).
- **EXL3 `1207` MTP sidecar quantizer (`tools/quantize_qwen4_mtp_exl3.py`, `v0.44.4`):** quantizes Qwen4 `1207` MTP sidecars to EXL3 while keeping `mtp.fc_embedding` and `mtp.fc_hidden` in BF16 (`-48%` sidecar size, `+5.35` / `+4.78 tok/s` single-stream, `+17.4%` C12 `decode_agg`).
- **12-stream concurrent decode (`v0.44.1`, `C12`, `MtpSpans=16`):** C12 Code `365.45 tok/s` `decode_agg` / `376.09 tok/s` `steady` (`+30.8%` / `+35.0%`); C12 Prose `312.61 tok/s` `decode_agg` / `318.90 tok/s` `steady` (`+13.7%` / `+16.3%`).
- **Single-stream decode (`v0.43.2`, `1207` + `CRUCIBLE_PLE_HOST=1 CRUCIBLE_PERSISTENT_DECODE=1`, `--prefill 4096 --n 128`, `128/128` bit-exact):** `code_5079` `129.60 tok/s` (`1.93x` AR), `prose_3669` `105.00 tok/s` (`1.56x` AR), `prose_31269` `110.18 tok/s` (`1.67x` AR), `code_43441` `109.27 tok/s` (`1.65x` AR), `prose_126126` `94.80 tok/s` (`1.46x` AR), `code_175533` `90.97 tok/s` MTP-3 (`1.42x` AR).

## Reproducible long-context suite (4K to 1M, v0.42.6, greedy)

Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, performance power profile, Dec 4, 2026, `v0.42.6`,
`CRUCIBLE_PLE_HOST=1`, greedy decoding at `temperature 0`, `--prefill 4096 --spec 7 --lookup 7 --n 256`, 1 run per
cell, 255 decode tokens) using deterministic prompts from `tools/bench_prompts.py` (`prose`, `code`, and mid-context
`copy` retrieval at 50% depth). Prefill rates are shown both as the **average over the whole prompt** (median of the
3 workloads `prose`, `code`, and `copy`, 1 run each) and as the incremental **depth-segment rate** `(N1 - N0) / (T1 -
T0)` derived from the runs at 2 tiers. Decode rates are measured **at this context depth**. In every `copy` run, all
255 generated tokens (about half of the 524-token block, including both edits) matched the edited target block
verbatim. The binary of the sweep is not recorded. The MTP code path is the same in v0.42.0 to v0.42.6. The DFlash2
rows finished before the v0.42.3 NaN-row fix. That fix does not change the tokens of normal rows.

The EXL3 `4.08 bpw` long-context sweep with the BF16 `mtp.fc_hidden` sidecar follows in a later release.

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

On these greedy workloads on `5.05 bpw` (K8 `mtp.fc_hidden`) and `FP8` (BF16 `mtp.fc_hidden`), `MTP + lookup` was
faster than `DFlash2` (`--dflash --spec 7`, which verifies up to 8 rows per step with prompt lookup off, `--lookup 0`;
the DFlash2 runs also used `--ctx` equal to each tier rather than `262,144`).

| Checkpoint | Context | `prose` decode at depth (MTP / DFlash2) | `code` decode at depth (MTP / DFlash2) | `copy` decode at depth (MTP / DFlash2) |
|---|---|---:|---:|---:|
| `5.05 bpw` | 4K | **69.4** / 41.4 tok/s | **107.7** / 64.6 tok/s | **178.3** / 72.5 tok/s |
| `5.05 bpw` | 32K | **73.2** / 42.5 tok/s | **90.0** / 72.7 tok/s | **179.9** / 68.9 tok/s |
| `5.05 bpw` | 128K | **65.8** / 37.7 tok/s | **89.6** / 77.8 tok/s | **160.2** / 68.3 tok/s |
| `FP8` | 4K | **55.3** / 26.8 tok/s | **68.6** / 41.6 tok/s | **116.7** / 43.0 tok/s |
| `FP8` | 32K | **52.3** / 24.5 tok/s | **64.4** / 50.2 tok/s | **116.8** / 48.3 tok/s |
| `FP8` | 128K | **51.6** / 27.5 tok/s | **66.9** / 47.3 tok/s | **110.9** / 46.4 tok/s |

Reproduce the Qwen4 suite:

```sh
python3 tools/bench_prompts.py --suite-dir /tmp/qwen4-bench --tiers 4k,32k,128k,256k,512k,1m \
  --reserve 512 --checkpoint ~/models/Qwen4-35B-A3B-EXL3-5.05bpw
CRUCIBLE_PLE_HOST=1 build/engine/crucible-qwen4 gen ~/models/Qwen4-35B-A3B-EXL3-5.05bpw \
  --ids-file /tmp/qwen4-bench/copy_1m.ids --ctx 1048576 --prefill 4096 --spec 7 --lookup 7 --n 256
```

To test `DFlash2` instead of native MTP, pass `--dflash ~/models/Qwen4-35B-A3B-Dflash2 --spec 7` to `crucible-qwen4 gen`.

## Quality against BF16

Measured on Dec 4, 2026 against the BF16 gold reference (`Qwen/Qwen4-35B-A3B`, revision
`849378c8db0d4537b7c6731738147378729d8920`). All Crucible rows are release-binary numbers (the measuring build gave
bit-equal logits to the `v0.42.5` release `crucible-qwen4` binary on FP8, EXL3 `5.05 bpw`, and EXL3 `4.08 bpw`, and the
engine code did not change in `v0.42.6` or `v0.42.7`). Lower KL is closer to BF16.

| Candidate vs BF16 (mean KL [95% CI] / top-1) | short (14 seq, 4,059 rows) | 4K (2 seq, 537 rows) | 32K (2 seq, 536 rows) | all (18 seq, 5,132 rows) |
|---|---|---|---|---|
| Noise floor: BF16 weights, attention kernel order change only (short/4K: eager vs sdpa; 32K: sdpa vs eager, both in 1,024-row query blocks) | 0.0256 [0.0211, 0.0304] / 94.60% | 0.0382 [0.0231, 0.0558] / 94.41% | 0.0390 [0.0241, 0.0551] / 93.10% | n/a |
| Crucible FP8 (`Qwen/Qwen4-35B-A3B-FP8`) | 0.0376 [0.0307, 0.0457] / 93.94% | 0.0776 [0.0399, 0.1251] / 92.36% | 0.0645 [0.0385, 0.0960] / 91.04% | 0.0446 [0.0363, 0.0535] / 93.47% [92.56, 94.41] |
| Crucible EXL3 5.05 (`ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`) | 0.0370 [0.0305, 0.0443] / 93.69% | 0.0721 [0.0396, 0.1089] / 92.55% | 0.0598 [0.0393, 0.0843] / 91.60% | 0.0431 [0.0359, 0.0509] / 93.36% [92.46, 94.29] |
| Crucible EXL3 4.08 (`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq`) | 0.0625 [0.0526, 0.0731] / 91.55% | 0.1022 [0.0622, 0.1474] / 89.20% | 0.1015 [0.0538, 0.1594] / 89.37% | 0.0707 [0.0592, 0.0823] / 91.08% [89.90, 92.31] |
| HF FP8, dequantized (quantization only) | 0.0333 [0.0278, 0.0393] / 93.47% | 0.0701 [0.0381, 0.1037] / 92.92% | 0.0625 [0.0335, 0.1038] / 90.11% | 0.0402 [0.0329, 0.0477] / 93.06% [92.03, 94.06] |
| Crucible FP8 vs HF FP8 (engine only) | 0.0304 [0.0248, 0.0368] / 94.41% | 0.0571 [0.0317, 0.0854] / 91.99% | 0.0566 [0.0327, 0.0831] / 90.86% | 0.0360 [0.0296, 0.0428] / 93.78% [92.80, 94.74] |

The 95% intervals come from a cluster bootstrap over 32-row blocks inside each text (2,000 resamples), so they do not
include the variation between texts; a bootstrap over whole texts gives wider intervals (for example, Crucible FP8 all
rows: 0.030 to 0.061).

Method and scope:

- **Scoring:** Teacher-forced next-token scoring over the full vocabulary. All Crucible rows ran at `--spec 0` through
  the single-row decode path with forced token IDs. `KL(BF16 || X)` is computed in float64 from centered FP16 logits
  (FP16 storage changes per-row KL by up to `7.8e-5` and the means by less than `1e-5`); top-1 agreement compares FP32
  argmax token IDs.
- **BF16 reference:** Hugging Face `transformers` (`5.26.0`, PyTorch `2.10` ROCm) with one-layer-at-a-time streaming
  (SDPA for short and 4K, 1,024-row query-block eager attention for 32K, FP32 `lm_head` matmul).
- **Tier sample size:** The 4K and 32K tiers have only 2 sequences each (1 prose and 1 code, about 17 blocks per tier),
  so their CIs are wide.
- **Eval text:** 18 sequences (`5,132` scored rows) across 5 categories: chat with thinking (3 short, 977 rows),
  Chinese (3 short, 650 rows), and tool calls (3 short, 934 rows) written for this test with a language model (not by
  the scored models), plus public-domain prose (2 short, 1 at 4K, 1 at 32K) and Python standard-library code (3 short,
  1 at 4K, 1 at 32K).
- **EXL3 4.08 drafter:** EXL3 `4.08 bpw` ran without the BF16 `mtp.fc_hidden` sidecar; at `--spec 0` the MTP head does
  not run. Against Crucible FP8 instead of BF16 across all 5,132 rows, EXL3 `4.08 bpw` gives mean KL
  `0.0613 [0.0519, 0.0714]` (`92.15%` top-1) and EXL3 `5.05 bpw` gives `0.0426 [0.0348, 0.0508]` (`93.30%` top-1).
- **Near-ties:** Most top-1 mismatches are close calls. On short + 4K (`4,596` rows), when the BF16 top-1 minus top-2
  log-prob gap is `0.5` or more, Crucible FP8 top-1 agreement is `98.23%` (`99.27%` at gap `1.0` or more).

Across the 40 MoE layers (short + 4K, 4,596 rows), the top-8 expert set differs in 38.1% of row-layers for HF FP8 vs
BF16 (mean overlap 7.50 of 8) and in 31.6% for the BF16 attention kernel-order floor (7.59 of 8). Both rates rise with
layer depth (reaching 57.3% at layer 31 for HF FP8 and 53.3% at layer 36 for the floor). The number of flipped layers
in a row does not predict the KL of that row (correlation -0.008 for HF FP8 and 0.003 for the floor), and router
weights were not recorded. The BF16 kernel-order noise floor is 0.0256 to 0.0390 KL; read every row of the table
against that floor.

## Head-to-head comparison (Radeon 8060S, `balanced` profile, `v0.42.13`)

Measured on December 6, 2026 on one AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GB shared LPDDR5X, Arch
ROCm `7.2.4`). Every run used the **`balanced` (~100 W) firmware power profile** (`sclk` `2,774` to `2,899 MHz`).
Every cell is the median of `3` interleaved ABAB repetitions on identical `code` prompts from `tools/bench_prompts.py`.
Prompts were `512` and `17,408` tokens with `256` output tokens, `ctx = 32768`, `FP16` KV cache, and cold prefill
(`cached_tokens = 0`).

- **Engines and revisions:** `Crucible v0.42.13` (`cdd0057f`, `CRUCIBLE_PLE_HOST=1`) and `Gufo v0.40.0` (`37f2000f`,
  `-DGUFO_EXTENSIONS=qwen4_35b_a3b`, ROCm `7.2.4`, `--sessions 1 --cache-ram-bytes off`). `llama.cpp` ran at commit
  `e339c7d3` on Vulkan (`-DGGML_VULKAN=ON`, Mesa RADV `1:26.2.5-1`, `-ngl 999 -fa on`) and ROCm (`-DGGML_HIP=ON
  -DGPU_TARGETS=gfx1151`, ROCm `7.2.4`, `-ngl 999 -fa on`).
- **Checkpoints:** Crucible ran `EXL3 4.08 bpw` (`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` + `mtp_fc_hidden_bf16.safetensors`,
  `28.98 GiB`) and `EXL3 5.05 bpw` (`ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`, `43.01 GiB`). Gufo and `llama.cpp` ran
  `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (`85a51187...`, `33.75 GiB`, built-in `blk.40` MTP head).
- **Acceptance definition (`17K` tier):** `accepted_draft_tokens / proposed_draft_tokens` (`%`), alongside
  `delivered_tokens / verify_forwards`.
- **Denominator note:** Crucible and `llama.cpp` divide decode speed by `N - 1` (`255`) tokens generated after prefill;
  Gufo divides `predicted_n` (`256`) by `predicted_ms` (about `0.4%` difference over 256 tokens).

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

All engines ran with the identical Qwen4 non-thinking model-card sampling settings (`seed = 42 + rep`):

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

Quality uses the 18-sequence (`5,132`-row) full-vocabulary BF16-gold evaluation above (`Qwen/Qwen4-35B-A3B`
`849378c8...`). Runtime memory was measured on the `code_32k` workload (`32,256` prompt + `256` decode tokens) at
`ctx = 32768`, `FP16` KV cache, and default speculation. `GPU delta` is peak AMD DRM `vram + gtt` above idle. Host
memory separates non-reclaimable `/proc/<pid>/smaps` `RssAnon` from kernel-reclaimable clean file pages:

| Pack and engine | On-disk (GiB) | GPU delta (GiB) | Host `RssAnon` (GiB) | Clean file RSS (GiB) | GPU + non-reclaimable host (`+PLE`) (GiB) | BF16-gold mean KL `[95% CI]` | Top-1 |
|---|---:|---:|---:|---:|---:|---|---:|
| Crucible `v0.42.13` `EXL3 5.05` | 43.01 | 30.20 | 0.18 | 0.08 (PLE) | **30.46** | **`0.0431 [0.0359, 0.0509]`** | 93.36% |
| Crucible `FP8` (`v0.42.5`, bit-equal) | 56.03 | 42.68 | 0.19 | ~0.08* (sharded PLE) | **42.87*** | `0.0446 [0.0363, 0.0535]` | 93.47% |
| Gufo `v0.40.0` `UD-Q4_K_XL` (ROCm) | 33.75 | 32.06 | 1.11 | 5.63 (GGUF) | **33.17** (`38.78` incl. GGUF RSS) | `0.0528 [0.0448, 0.0608]` | 92.54% |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (Vulkan) | 33.75 | 24.71 | 11.06 | 0.00 | **35.77** | `0.0528 [0.0448, 0.0608]` | 92.54% |
| `llama.cpp` `e339c7d3` `UD-Q4_K_XL` (ROCm) | 33.75 | 24.43 | 11.71 | 0.00 | **36.14** | `0.0528 [0.0448, 0.0608]` | 92.54% |
| Crucible `v0.42.13` `EXL3 4.08+BF16` | 28.98 | 25.45 | 0.18 | 0.08 (PLE) | **25.71** | `0.0707 [0.0592, 0.0823]` | 91.08% |

`*` `Crucible FP8` shards its `19.07 GiB` PLE table across weight files (`model-00001..00011-of-00033.safetensors`).
Thus `42.87 GiB` sums `GPU delta` (`42.68 GiB`) and `RssAnon` (`0.19 GiB`) only; demand-paged PLE RSS is ~`0.08 GiB`.

- **Paired quality ordering (`whole-seq` 18-cluster 95% CI, all `5,132` rows):** `EXL3 5.05` has lower KL than
  `UD-Q4_K_XL` (`+0.00970`, CI `[+0.00422, +0.01599]`), and `UD-Q4_K_XL` has lower KL than `EXL3 4.08` (`-0.01794`,
  CI `[-0.02508, -0.01121]`).
- **Host PLE residency:** With `CRUCIBLE_PLE_HOST=1`, Crucible demand-pages only touched `ngram_embedding` pages
  (`0.08 GiB` clean file RSS on `code_32k + 256`). The Linux kernel can drop those clean pages under memory pressure.
  Both `llama.cpp` Vulkan and `llama.cpp` ROCm hold the `10.73 GiB` PLE table in non-reclaimable anonymous host RAM
  (`11.06` and `11.71 GiB` `RssAnon`).
- **TensorFold `1.3.10` (`TFQ Pro 4.00 bpw`, `60.81 GiB` disk, BF16-gold KL `0.0568 [0.0482, 0.0655]`, `92.56%` top-1):**
  The `1.3.10` Linux release (`tensorfold-native`) ships CUDA only, and source `45aae07b` has no Qwen4 HIP path.
  Unmodified `vulkan_tf` refuses `TFQ Pro 4.00` (`error: VulkanTfq6UnsupportedFormat` on `6,576` rate-6 expert tensors).
  A separate balanced-profile ratio run (`n = 2` interleaved pairs) tested a `20`-token prompt / `256`-token decode and
  a `2,048`-token prefill against Crucible `v0.42.9` `EXL3 4.08`. Row label: "TensorFold `vulkan_tf`, user-space RADV,
  locally patched for TFQ rate 6 (not the release, not HIP); balanced profile, ratio only". Patched `vulkan_tf` decoded
  at `0.060x` of Crucible `v0.42.9` default spec (`4.6` / `5.0` vs `79.7` / `79.5 tok/s`) and `0.069x` of `--spec 0`
  (`69.7` / `69.3 tok/s`). On `2,048`-token prefill, patched `vulkan_tf` ran at `0.0021x` (`7.0` / `6.8` vs `3,337` /
  `3,346 tok/s`).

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

## Measured results (v0.41.5 to v0.42.0, greedy unless noted)

Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, `CRUCIBLE_PLE_HOST=1`). All decode speeds below are greedy
decoding (`temperature=0`, no presence penalty) except the explicitly marked sampled DFlash2 row:

### ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw (K8 head/dense/shared/PLE, K5 routed, v0.42.0)

| Metric | v0.42.0 |
|---|---:|
| 4K bulk prefill / 32K bulk prefill | **3,230 tok/s** / **3,755.6 tok/s** (8.73 s) |
| 4K MTP decode / 32K MTP decode | **120.71 tok/s** (93.5% accept) / **111.14 tok/s** (93.3% accept) |
| GSM8K MTP / coding MTP | **101.2 tok/s** / **92.7 to 94.6 tok/s** |
| Sampled GSM8K with DFlash2 (`T=1.0`, `top_p=0.95`, `top_k=20`) | **84.11 tok/s** vs 56.10 tok/s serial (+50%, 128/128 bit-exact) |
| Quality vs BF16 (5,132 rows) | See [Quality against BF16](#quality-against-bf16) (**0.0431** mean KL, **93.36%** top-1) |

With `RadixArk/Qwen4-35B-A3B-Dflash2` on GSM8K (`--stop-ids 248046`), EXL3 5.05bpw + DFlash2 finishes end-to-end
faster than MTP (1.536 s vs 1.621 s total, 40 vs 60 forwards, 2.70 drafts/fwd = 3.70 tokens/fwd) with 128/128
bit-exact greedy and sampled parity.

### Qwen/Qwen4-35B-A3B-FP8

| Metric | Day-0 v0.41.1 | v0.41.2 | v0.41.5 | Gain vs v0.41.1 |
|---|---:|---:|---:|---:|
| Serial decode (`--spec 0`) | 24.03 tok/s | 31.22 tok/s | **37.0 to 38.3 tok/s** | **+54% to +59%** |
| Coding/thinking MTP (`--spec 7`) | 35.31 tok/s | 49.06 tok/s | **68.78 tok/s** | **+95%** |
| High-accept 4K MTP (`--spec 7`) | 46.06 tok/s | 65.47 tok/s | **87.19 tok/s** | **+89%** |

With `--mtp-prefix 0`, high-accept 4K FP8 MTP reaches `99.34 tok/s`. On that 4K prompt, outputs matched greedy serial decoding.

### heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq (EXL3 4.08bpw, K4 PLE)

| Metric | v0.41.5 |
|---|---:|
| Serial decode (`--spec 0`) | **68.91 tok/s** |
| Coding MTP (`--spec 7`, BF16 `mtp.fc_hidden`) | **120.40 tok/s** (75.0% accept) |
| High-accept 4K MTP (`--mtp-prefix 256` / `0`) | **139.72 tok/s** / **149.02 tok/s** |
| 4K bulk prefill | **3,421 to 3,424 tok/s** |
| Quality vs BF16 (5,132 rows) | See [Quality against BF16](#quality-against-bf16) (**0.0707** mean KL, **91.08%** top-1) |

### Cold long-context server runs (EXL3 4.08bpw, `python3 -m server --ctx 135168 --streams 1 --prefill 4096`)

| Context length | Cold prefill time | Cold prefill speed | Decode speed (128 tok, MTP) |
|---:|---:|---:|---:|
| 32,692 tokens | 9.28 s | **3,523 tok/s** | **95.4 tok/s** |
| 65,492 tokens | 18.55 s | **3,530 tok/s** | **90.0 tok/s** |
| 130,929 tokens | 38.72 s | **3,382 tok/s** | **86.7 tok/s** |

End-to-end HTTP serving with `--vision` (EXL3 K6 vision tower, two 64K sessions, 89.7 GB free device memory) reached
140.5 tok/s non-streaming (TTFT 0.089 s) and 121.2 tok/s SSE streaming (TTFT 0.143 s).

All Qwen4 kernels compile with zero scratch and zero register spills (`SCRATCH=0`, `VSPILL=0`, `SSPILL=0`).

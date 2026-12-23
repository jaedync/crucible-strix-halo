# Long context

Long context is opt-in: the default configuration does not use it.
This page has the configurations, the measured rows, the costs and the limits. Flash-Next default-layout results are in
[Results history](HISTORY.md). The method of the other speed numbers is in [Results](RESULTS.md).

v0.37.0 can serve up to 524,288 tokens in one session with YaRN (factor 2). It is a start option of the same engine: a
context above 262,144 (`--ctx`) turns it on. A request that needs 262,144 positions or fewer runs with the plain rotary
positions, also in a long configuration. Setup offers three configurations by name:

| Name | Setup | Server flags | Sessions | Session state (engine formula) |
|---|---|---|---|---|
| default | `./crucible setup --model flash-next` | `--streams 4 --ctx 262144` | 4 of 262,144 | 28.28 GB |
| long | `./crucible setup --layout long` | `--streams 3 --ctx 524288 --short-streams 2 --short-ctx 262144` | 1 of 524,288 and 2 of 262,144 | 28.05 GB |
| two long | `./crucible setup --layout two-long` | `--streams 2 --ctx 524288` | 2 of 524,288 | 27.83 GB |

All three need about the same memory, so a long configuration fits where the default fits. The formula agrees with the
measured state of one session of 524,288 tokens (13.84 GB, Nov 10, 2026). `./crucible setup --layout default` goes back.

## Latest measured results

<!-- results:start long -->
| `long`, 4.05 pack | 250,000 tokens | 490,000 tokens (YaRN) |
|---|---:|---:|
| Cold prompt: first token | 142.6 s | 326.9 s |
| Cold prompt: prefill | 1,752.9 tok/s | 1,495.5 tok/s |
| Decode, code | 61.9 tok/s | 65.6 tok/s |

<sub>As of v0.40.0 (Nov 28, 2026): 1 run, balanced power profile.</sub>
<!-- results:end long -->

## Full v0.37.0 workload breakdown and command

Measured on the release engine of v0.37.0, 4.05 pack, with the public files, in the configuration `long`: one run, power
profile balanced, Nov 11, 2026. One server start held both prompts, and both went through HTTP. The command is below the table.

| Row | 250,000 tokens (plain positions) | 490,000 tokens (YaRN) |
|---|---:|---:|
| Cold prompt: first token (s) | 149.0 | 340.4 |
| Cold prompt: prefill (tok/s) | 1,677.6 | 1,436.2 |
| Decode, code, with drafts (tok/s) | 67.7 | 59.8 |
| Decode, tool call, with drafts (tok/s) | 97.0 | 100.2 |
| Decode, all five workloads, with drafts (tok/s) | not measured: 3 of the 5 replies stopped after 12 tokens | 52.6 over 2,366 tokens (code 59.8, tool 100.2, code sampled 46.1, think 50.5, prose 45.1) |

```sh
CRUCIBLE_PLE_HOST=1 CRUCIBLE_COMPACT_STATE=1 CRUCIBLE_PLE_FETCH=1 CRUCIBLE_DRAFT_HEAD=q2 CRUCIBLE_DRAFT_CHAIN=hc8,lead \
CRUCIBLE_PF_LAUNCH_ROWS=16384+128 build/crucible serve models/Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6 \
  --streams 3 --ctx 524288 --short-streams 2 --short-ctx 262144 --prefill 4096 --conversation-cache-mib 9700 \
  --host-reserve-mib 11264 --vision --clamp-max-tokens --default-thinking on --max-body-mib 16 --model-id crucible \
  --session-replay 1 --slot-resume 1 --slot-checkpoints 1 --draft-capture DIR --draft-stats
```

The words and the flags up to `--max-body-mib 16` are the ones that `./crucible setup --layout long` writes. The
measurement tool adds the rest (`--draft-capture` and `--draft-stats` write the draft counters).

What the long configurations cost:

| Item | Effect | Source |
|---|---|---|
| A short request in a long configuration | None: it runs with the plain positions, so it gets the tokens of the default configuration. | the server decides the mode of each request |
| YaRN forced on a short context (a test word, not a configuration) | KL against the BF16 reference +0.00586 (SE 0.00097), top-1 0.52 points lower | 7,168 positions, night of Nov 10 to 11, 2026 |
| A conversation that grows past 262,144 tokens | One full prefill of the conversation from its first token, in YaRN mode. Later turns use its YaRN states. | by design |
| Resume of a long conversation | Only from its session slot. The conversation cache in memory cannot hold a 524,288-token state, and a YaRN start has no disk tier (`--state-dir` is refused). | first version |
| Requests above 524,288 tokens | HTTP 400 `context_length` | |

More limits of this first version are in the [Changelog](../CHANGELOG.md) (v0.37.0, "Long context").
The setup steps are in the [Flash-Next guide](models/flash-next.md#4-optional-sidecars-and-modes).

## QSA KV cache quantization (`--kv-cache-dtype`)

On Qwen4 MoE and Flash-Next checkpoints, `--kv-cache-dtype` (mapped to `CRUCIBLE_QSA_KV_QUANT`) sets the QSA K/V cache format:

| Dtype | K / V format | Bytes per position | QSA KV RAM vs `fp16` | Recommended role |
|---|---|---:|---:|---|
| `fp16` (default) | FP16 K / FP16 V | `2,048` | baseline | Highest precision when memory allows |
| `q8` | `Q8_0-g32` K / `Q8_0-g32` V | `1,088` | `-46.9%` | Recommended compressed floor for coding and tool use |
| `q8-q4_1` | `Q8_0-g32` K / affine `Q4_1-g32` V | `864` | `-57.8%` (`-20.6%` vs `q8`) | Maximum concurrency and context capacity |

`CRUCIBLE_EXACT=1` forces `fp16`.

As of Dec 16, 2026 (Radeon 8060S `gfx1151`, ROCm 10.2), an audit checked all `q8-q4_1` kernels on `v0.44.32` (`9dfc8dc`). Live `Qwen4-35B-A3B-EXL3-5.05bpw` HTTP checks ran on the `v0.44.31` release binary (identical QSA KV kernels):

- Standalone GPU verification: `tests/qwen4/qsa_kv_quant_test.hip` passed on Qwen4 with `0` bit diffs against FP16 kernels on dequantized K/V (`Flash`, `UnionFlash`, `UnionStage4`, `UnionStage8`, decode, and fused tail).
- Adversarial GPU oracle: negative-only V groups, `+350/-280` outliers, `pos0` up to `8,200`, and 3-slot and 4-slot `PackedQsaArgs` passed decode checks. Measured `max_rel <= 6.99e-5` on Qwen4 and `<= 6.91e-5` on Flash-Next.
- Live `Qwen4-35B-A3B-EXL3-5.05bpw` teacher-forced top-20 KL versus `fp16`:

| Prompt regime | Metric vs `fp16` | `q8` | `q8-q4_1` |
|---|---|---:|---:|
| Dense (`<= 2,048` tokens, 24 coding positions) | Top-1 agreement | `24/24` (`100.0%`) | `24/24` (`100.0%`) |
| Dense (`<= 2,048` tokens, 24 coding positions) | Mean / median top-20 KL | `0.00523` / `0.000055` | `0.00599` / `0.000108` |
| Sparse (`3,631` tokens, 12 coding positions) | Top-1 agreement | `12/12` (`100.0%`) | `12/12` (`100.0%`) |
| Sparse (`3,631` tokens, 12 coding positions) | Mean / median top-20 KL | `0.00335` / `0.000398` | `0.00480` / `0.000806` |

- Live `Qwen4-35B-A3B-EXL3-5.05bpw` 51-case Python expression-parser test (`T=0`, `max_tokens=4096`, non-thinking):
  - `fp16`: `51/51` with default speculation and `51/51` with `spec=0`.
  - `q8-q4_1`: `49/51` with default speculation (identical output MD5 across `--streams 3` and `--streams 4`) and `45/51` with `spec=0`.
  - `q8`: `2/51` on this single greedy path due to one generated attribute-name typo (`_eval__BinOp`).
- Sparse `3,631`-token 64-token greedy completion: `fp16`, `q8`, and `q8-q4_1` produced the exact same output (`md5 b065e00d1af1`).

All `q8-q4_1` kernels match the `Q4_1-g32` format to specification. The 4-bit V cache has about `2x` the median KL of `q8`. On long greedy (`T=0`) code generation, small KV quantization noise can flip an early token and select a different implementation. Use `fp16` or `q8` as the precision floor for coding workloads. Select `q8-q4_1` when session count or context length is the priority.

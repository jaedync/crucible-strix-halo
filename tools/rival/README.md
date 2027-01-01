# NemoChonk Nano rival scoreboard

Parent: [tools/README.md](../README.md).

Use Python 3.11 or later. The scoreboard, benchmark, KLD tools, and direct replay use only the standard library.
Run commands from this directory with a fresh output directory per run.

## Compare paired receipts

```sh
python3 paired.py left.json right.json
```

| JSON input | Rule |
| --- | --- |
| Receipt | Use exactly the six named fields. The reader rejects duplicate keys and extra top-level fields, including `synthetic`. |
| Types | Use nonblank strings unless specified. Use 64 lowercase hexadecimal characters per SHA-256 digest. |
| Lists | Supply at least one row per list. Match row keys exactly once across files, in any order. |
| `label` | Different in each file. |
| `family` | Same in both files. |
| `reference_sha256` | Same digest of the prefix set, oracle, estimator and width. |
| `quality` | Key: `id`. Match `cluster` across files. Group dependent prefixes together. Give the KLD in `nats` (finite number ≥ 0) and `top1` (boolean agreement with the reference). |
| `tasks` | Key: `id` (input and grading protocol). Match `kind` across files. Give `passed` as a boolean. |
| `speed` | Key: `metric` and `block` (integer ≥ 0). Match `prompt_sha256` (all input texts in request order) and `tokens` (positive integer output budget). Give `rate` in tokens per second (finite number > 0). |

| Output | Interpretation |
| --- | --- |
| `delta` | Left minus right. Negative KLD differences and positive accuracy differences favor the left engine. |
| `paired_ratio` | Exponential of the median log ratio (left speed divided by right). Values above 1 favor the left engine. Minimum and maximum are observed ratios. |
| `ci95` | Null below eight independent clusters or tasks, for KLD intervals at most four rounding units wide at the larger mean, or if all tasks agree. See `ci95_reason`. |
| KLD | Row-weighted mean. For 8 to 63 clusters, use a cluster-adjusted t interval with one fewer degree of freedom than clusters. For 64 or more, use 5,000 whole-cluster bootstrap draws (seed 1729). |
| Task accuracy | Clopper-Pearson bounds on both one-sided win rates, with a Bonferroni correction for four tails. The exact two-sided McNemar test gives `mcnemar_p`. |
| `same_direction` | Whether both differences favor the same engine. Null if either interval includes zero or is unavailable, either difference is zero, or `mcnemar_p` exceeds 0.05. |

## Grade a candidate

```sh
python3 nemochonk_scoreboard.py run --out report
```

Supply one speed file and one quality file in the input directory:

| Input | Expected file and scope |
| --- | --- |
| Speed | `*_results.json`, `benchmark.json`, or `speed.json` at root or `crucible/` (lookup 7, text-only memory, natural-stop C1, end-to-end C4 and C8). |
| Quality | `post_analysis_summary.json` at root or beside the speed file (`--label` selects one Crucible row; full `prefill_kld_1024` and `decode_kld_all_1024` tables). |
| Example | `speed` and `summary` in [the public fixture](../../tests/rival_v2.json). |

Open `report/scoreboard.md` (links `bars.svg`, `radar.svg`, and `scoreboard.json`).
The JSON stores each rival, leader, target, and signed margins (positive favors the candidate; zero denominator gives null percentage).
The radar plots the lowest ratio per cell, inverts lower-is-better metrics, and caps display at 125%.

| Grade | Rule |
| --- | --- |
| **PASS** | Matches or exceeds the best rival and meets the target. |
| **WARN** | Matches or exceeds the rival but misses a target, or omits C4 identical sampled (provisional 178 tok/s target from C4 diverse sampled; absent in v2 archive). |
| **FAIL** | Trails a rival or omits a referenced metric. Worst metric sets the cell grade; worst cell sets the run grade. |

| Check or exit code | Limit or value |
| --- | --- |
| Exit codes | `0` (PASS or WARN), `1` (FAIL, or WARN with `--strict`), `2` (invalid input). |
| Speed and copy limits | 4K applies to throughput and TTFT; 16K to 128K loss `< 7%`; copy hit checks first source line; no-think requires zero reasoning tokens. |
| Quality limits | KLD mean `<= 0.0030` (prefill) and `<= 0.0042` (decode) nats; other metrics use best rival. |

## Reference data

[rivals.json](rivals.json) pins default arms on a Radeon 8060S on 2026-12-25 with SHA-256 digests checked before grading.

| Engine | Configuration | Coverage |
| --- | --- | --- |
| Gufo v0.45.0 | UD-Q4_K_XL, MTP Q8_0 | Speed, no-think addendum, no-BOS quality |
| FAF 3f0a8a1 | speedy_ht4, half-u, suffix on | Speed and no-BOS quality |
| llama.cpp b13710 ROCm | UD-Q4_K_XL, MTP Q8_0 | Speed and BOS quality |
| llama.cpp b13710 Vulkan | Same weights | Measured speed subset |

FAF used the upstream `3f0a8a1` binary (`7b5e114a`) for stage 1 speed cells.
At `T=512` (`kld_dataset` `pos_id=112`), `3f0a8a1` returned HTTP 500 (`linear_ht4_from_packed_rot declined gdp_in_proj`).
Later stages and KLD used the local four-site `strip_n` guard patch in [patches/faf_3f0a8a1_strip_n_guard.patch](patches/faf_3f0a8a1_strip_n_guard.patch) (`9385d9ca`, created `2026-12-25 09:16 UTC` from `kernels/linear_ht4.hip:839-843`).
Upstream author `@yukij3` opened the same fix earlier in [`Cheblan/faf#29`](https://github.com/Cheblan/faf/pull/29) (`2026-12-25 05:16 UTC`, commit `1b13104`, merged `14:59 UTC` as `0439c0dd`).
Use upstream `Cheblan/faf` at `0439c0dd` or later for new runs.
Leaders: FAF default copy (215.23 tok/s), Gufo no-think copy (224.16 tok/s), FAF 512 sampled (84.41 tok/s).
Tests use the public projection of Crucible v0.58.2; set `RIVAL_V2` to the full archive root to verify raw files.

### LM-head screening disclosure (`logprobs`)

Requesting OpenAI `logprobs` disables Crucible's default `CRUCIBLE_HEAD_SCREEN=auto` Q2 LM-head shortlist (`engine/exl3/head_screen.h`, `engine/switches.h`).
As a result, `kld.py` scores the full unscreened LM head for Crucible rather than the screened LM head that runs on default requests without `logprobs`.
FAF similarly disables `lm-head-2stage` when `req.logprobs` is true (`serve/engine.cpp:1411-1412,1829`).
Measure default screened LM-head parity with standalone head-screen parity tests rather than OpenAI `logprobs` endpoints.

## Run without a GPU

```sh
python3 benchmark.py mock --dry-run
python3 kld.py candidate mock --dry-run
python3 kld.py exact mock --dry-run
python3 kld.py verify mock
python3 agentx.py --trace example_weka.json --dry-run --out mock/replay.json
```

Mock runs emit synthetic receipts that the scoreboard rejects.
Export `corpus.txt` beside `corpus.py` from a full Git clone for portable runs:

```sh
python3 corpus.py > corpus.txt
```

## Measure speed

Start an isolated server per stage using one build, model ID, performance profile, full-k54 trunk, `--no-vision`, and `--lookup 7`.
Before starting the model server, save the idle GPU GTT byte counter to a file (for example `cat /sys/class/drm/card*/device/mem_info_gtt_used > idle_gtt.txt`).
Set `TRUNK_SHA` (when using a trunk), `URL` (without `/v1`), `MODEL`, and `GTT` to that file path (for example `GTT=idle_gtt.txt`).
`--gtt` reads a file path, not a literal byte count.

| Stage | Streams | Context | Conversation cache (MiB) | Additional setting |
| --- | ---: | ---: | ---: | --- |
| single | 1 | 140000 | 0 | Read idle GTT before load |
| copy-off | 1 | 8192 | 0 | `--default-thinking off` |
| c4 | 4 | 40960 | 2048 | Keep cache across both warm turns |
| c8 | 8 | 8192 | 2048 | Use eight slots |

```sh
python3 benchmark.py run --stage single --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --gtt "$GTT" --corpus corpus.txt
python3 benchmark.py run --stage copy-off --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --corpus corpus.txt
python3 benchmark.py run --stage c4 --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --corpus corpus.txt
python3 benchmark.py run --stage c8 --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --corpus corpus.txt
```

Cold prompts bypass cache (`prompt_tokens / ttft`). C1 divides tokens after token 1 by decode time across three prompts.
Concurrent arms divide total tokens by batch wall time. Warm turns prime 32K once and append each reply.
Short arms require full 256 or 512 tokens; natural-stop requires at least 3,000 of 4,096 tokens.
Restart the same server and repeat the command to resume at the first incomplete cell.

## Verify quality

Note: OpenAI `logprobs` requests bypass Crucible's default `CRUCIBLE_HEAD_SCREEN=auto` shortlist (`engine/exl3/head_screen.h`, `engine/switches.h`) and evaluate the full unscreened LM head.
`kld.py` therefore verifies trunk, quant, and forward-pass quality rather than `CRUCIBLE_HEAD_SCREEN=auto` shortlist behavior.

Set `TEKKEN` to the model's Tekken v15 JSON file (digest verified by the collector).
Start one stream, 4096 context, `--lookup 0 --no-vision --log-prefix-cache`, and a fresh 150 MiB conversation cache.
Run the candidate pass with the tested trunk, then run the exact pass with `CRUCIBLE_EXACT=1` and stock weights (checked via `/v1/identity`).

```sh
python3 kld.py candidate run --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py exact run --url "$EXACT_URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py verify run
python3 nemochonk_scoreboard.py run --out report --strict
```

[kld_ids.json](kld_ids.json) stores four nested sequences (256 prefixes per domain, lengths 64 to 1084 in steps of 4, alternating prose, code, math, and tool).
Each pair adds BOS 1 and runs two one-token steps.
Step A requires zero cached tokens; step B appends the candidate's first token and requires a full cache hit in both passes.
Verification uses the v2 top-20 plus tail estimator (floor `1e-12`, nearest-position percentiles, bottom 5% = 51 lowest exact top-1 probabilities).
It keeps the highest logprob for duplicate strings and uses the smaller of minimum candidate probability or tail mass for misses.
Pass `--reference` in a new directory to verify existing v2 candidate JSONL against separate exact files.

## Compare v3 runs

Use a fresh directory per candidate and width with `--corpus v3`. The v2 scoreboard rejects v3 runs.

```sh
python3 kld.py candidate run3 --corpus v3 --bos force --top-logprobs 20 --url "$URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py exact run3 --corpus v3 --top-logprobs 20 --url "$EXACT_URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py verify run3
```

| V3 feature | Rule |
| --- | --- |
| `--bos force` | Default for v3. Sends a three-token probe: count 4 means automatic BOS, count 3 inserts ID 1, other counts stop. Confirm tokenizer and BOS ID independently (v2 inserts ID 1 directly). |
| `--rival-build BUILD_ID` | Labels an OpenAI completion server on v3 candidate runs. Requires ID arrays, integer `logprobs`, zero cached tokens, unambiguous Tekken strings or IDs, and a separate Crucible exact pass. |
| Width (`--top-logprobs`) | Uses numeric token IDs for widths 1 to 200 (Crucible server validates 1 to 20; test K=200 offline with `--dry-run`). Compare matching dataset, width, and reference only. |
| [kld_v3_ids.json](kld_v3_ids.json) | Rotates four documents per domain across lengths 64 to 1084 in steps of 4 (64 nested prefixes per document; treat documents as clusters). |

Regenerate v3 vectors from a full clone:

```sh
uv run --no-project --with tiktoken==0.14.0 python kld_v3.py "$TEKKEN" | cmp - kld_v3_ids.json
```

## Replay Weka traces

Direct replay sends flat, ordered Weka requests to `/v1/completions` with synthetic IDs, nonstreaming replies, and `ignore_eos: true`.
For nested agents and official scenarios, install [AgentX](https://github.com/SemiAnalysisAI/agentx-harness) (`aiperf`, Python 3.11 to 3.13, verified CLI commit `f37d4aea`).

```sh
python3 agentx.py --url "$URL" --model "$MODEL" --trace example_weka.json --out replay.json
python3 agentx.py --runner finite --url "$URL" --model "$MODEL" --tokenizer "$TOKENIZER" --trace traces --concurrency 2
python3 agentx.py --runner agentx --url "$URL" --model "$MODEL" --tokenizer "$TOKENIZER" --concurrency 4
```

External modes pass `--extra-inputs ignore_eos:true` and default to `semianalysis_cc_traces_weka_062126`.
Replace `--url` with `--dry-run` to print the generated `aiperf` command.

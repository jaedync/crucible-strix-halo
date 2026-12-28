# Recursive synthesis for text chat

The experimental Rust controller combines evidence from several answers. It can produce an answer that none of the sampled branches produced.
The evaluation compares that answer with the actual branches from the same request.

## Activation

The server accepts the following pro suffix order on a served ID or alias (`-loop` and `-pro` are mutually exclusive; non-pro requests use `<id>[-prime][-loop[-tN]][-ablit]`):

```text
<id>[-prime][-ablit]-pro[-n4|-n8|-n16]
```

An exact served ID takes precedence over suffix parsing. Pro uses the prime recipe ([PRIME.md](PRIME.md)) even if you omit `-prime`.
Use one of these endpoints:

- `/v1/chat/completions`
- `/v1/responses`
- `/v1/messages`

Use text input and automatic prefix caching. Use one output choice. Keep thinking enabled. Reserve at least 64 completion tokens.
The server returns HTTP 400 for loop mode, extra choices, positive `top_logprobs`, text completions or invalid suffix order.
The first experiment excludes images, tool definitions and requests that ignore the end token.

The host calls `Handler::with_pro_ready` with the engine event, the calibrated high-confidence threshold and the exact-mode flag.
Supply the original engine event only. The HTTP body cannot set those values.
The controller looks up the architecture in the engine identity. It checks the sampling limits against that architecture.
Only `qwen4_moe` runs live `-pro` requests today: its engine emits `fork_route_jitter: true` and `confidence: 1`.
The controller also stages an experimental `nemochonk` entry, but the NemoChonk plugin emits neither field yet.
Live `-pro` requests on NemoChonk therefore return HTTP 400 until engine DeepConf readout and mixed-route fork support land.
Each entry needs a prime recipe and routing through 16 experts.

The seven checks are:

1. At least four choice slots.
2. The engine supports mixed-route forks. It reports `fork: true` and `fork_route_jitter: true`.
3. The engine supports append and the backend supports job continuation.
4. The tokenizer supplies a nonempty sequence of thought closure tokens.
5. The engine and the backend support constraints.
6. The engine reports `confidence: 1`.
7. Exact mode is off in the host and in the environment.

A standard start returns HTTP 400 for pro. The server omits experimental IDs from `/v1/models` on every start.
To run a local experiment, set `CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF` to a finite positive number before startup.
Use the same value for the host and its engine. Keep exact mode off. Use the Qwen4 MoE plugin with a unified paged pool.

```sh
CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF="$HIGH" crucible serve "$CHECKPOINT" --streams 16 --ctx 8192 --prefill 4096
```

Use an isolated set of tasks to select `HIGH`. Start with a threshold above the observed range to collect complete waves.
Inspect the distribution of `min_win_conf` by task type and completion length. Freeze the threshold before the paired run.
The threshold controls the scout exit. It is not a probability of correctness.
The Qwen4 worker allocates the GPU readout only for an opt-in paged start outside exact mode and native PD.
The server keeps the original ready event and the threshold. A client cannot supply either one.

### Prompt sharing and confidence

A Qwen4 pro job sends `think_moe_start` at the original prompt length and `crucible_confidence: 1` through batch-v1.
The engine uses native experts before that boundary. The thought uses the branch width until the close token.
An ordinary prime request keeps its existing prompt route. A replay keeps the original boundary and includes the routed interval in its cache key.
The engine cuts prefill launches at both route boundaries. An append must preserve the boundary of the held rows.

The fork shares all complete pages. Each child gets its own copy of a partial tail page and the recurrent state.
The first token uses the retained logits and score. Later rows cannot enter the shared native prompt cache under a private route.
The open event reports `forked: true` for an actual confidence fork. An ordinary prefix hit does not count.

Internal jobs disable speculation. The GPU reports one untempered top-20 confidence value per sampled target token.
The scheduler updates the lowest mean over 128 consecutive tokens. It uses the current mean until the first full window.
The window stays with the job across KV pauses. The scheduler recalculates the sum every 1,024 scores to limit rounding errors.
Missing scores disable the early exit.
The branch score is the lowest segment score after strategy insertion. The controller excludes the two opening tokens when it inserts a strategy.

Run the GPU regression with a freshly built standalone Qwen4 engine:

```sh
python3 tests/qwen4_pro_gpu.py "$ENGINE" "$CHECKPOINT"
```

## Execution

One HTTP request uses one client admission. The controller starts four scouts.
It assigns each scout one strategy for math, code, science or general questions.
Each row has a distinct seed. The routes use 10, 12, 14 and 16 experts.
The deep wave rotates the routes across the strategies.

Each wave submits one common prompt to `submit_choices`. The scheduler can share all prompt pages with `ForkSequence`.
A pause at the first token prevents a fork. The controller pauses at token two instead.
It appends 15 to 25 private strategy tokens to each open thought through `continue_job`.
If the thought already ended, the controller releases the pause without adding text to the answer.
The controller removes the strategy tokens before it sends the response.

Three or four complete scouts must agree at or above the calibrated confidence threshold.
Their cluster must have at least 60 percent of the total confidence weight.
For equivalent results, the controller prefers a single final statement to a repeated one. Confidence breaks ties.
The representative must also meet the threshold. The controller returns its original tokens and skips further inference.
Missing confidence prevents this early return.

The width limits parallel work. The controller uses the smaller of the requested width and the available slot count.

| Suffix | Effort without a width suffix | Additional branches after an uncertain scout result |
| --- | --- | ---: |
| `-n4` | minimal or low | 0 |
| `-n8` | medium, high or default | 8 |
| `-n16` | xhigh or max | 12 |

The deep wave receives a short summary of the scout disagreements.
Both the summary and the final prompt include text from the first difference between each answer and the leading answer.
The controller groups complete answers before it shortens them. It uses up to four distinct results and two decision excerpts per result.
A response with different boxed results does not count as a vote for the last box alone.
The controller ranks clusters by the number of complete answers, then by total confidence. It shows the count and the total number of complete answers.
For code, one critique pass proposes a failing input for each candidate. The server treats each proposal as a hypothesis.
The final pass receives the evidence before the original user text. This keeps the full request and its format instructions together.
The final pass checks the leading result independently. Its instructions specify one final result and only the requested formatting.
The controller reduces internal limits to fit the evidence in the context. It preserves the original request.
If fewer than 64 tokens remain, it returns the leading complete answer when one exists.
It uses the same fallback for an empty or truncated synthesis.

| Pass | Maximum completion tokens | Reserved answer tokens at that limit |
| --- | ---: | ---: |
| Scout | 8192 | 1228 |
| Deep | 16384 | 1536 |
| Code critique | 1024 | 512 |
| Synthesis | 2048 | 1024 |

The client limit also applies to each pass. An explicit thinking budget must exceed two tokens. The smaller cap applies. At 4096 tokens, a branch reserves 1024 answer tokens.
Each pass uses the thinking loop guard and the four-close limit. The controller disables the DRY penalty on internal jobs.

A scoped group cancels all jobs and continuations before the next phase. A disconnect also cancels the group.
The stream sends keepalive comments during inference. Only the final token sequence goes through the client adapter.
Usage counts the original prompt once and the completion tokens of all passes.

The recycling planner accepts a checkpoint every 512 tokens. After a confirmed prune, it selects the surviving branch with the highest confidence.
The plan names that branch's highest-entropy checkpoint and the new generation of the free slot.
Check both leases before a fork. Release the target lease if the fork fails.
The planner is separate from the online pruning policy. Enable pruning only after calibration within tasks of similar completion length.

## Evaluate the frozen panel

Use the v2 cache from [Prime evaluation](PRIME_EVAL.md). Supply the frozen file of 60 task IDs in its original order.
The driver verifies its SHA-256 digest and the v2 development panel. It interleaves math, science and code tasks.

Check the panel offline:

```sh
python3 tools/pro_eval.py --ids hard60_ids.json check
```

Use an isolated evaluation server with the host pro integration (`Handler::with_pro_ready` and `CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF`). Set `ENDPOINT` to its full Chat Completions URL.
Set `MODEL` to the base ID. Use `PRIME_API_KEY` for an authenticated server.
Run live evaluations against Qwen4 (`qwen4_moe`).
NemoChonk `-pro` is controller-staged only and returns HTTP 400 until engine DeepConf readout and mixed-route fork support land.

```sh
python3 tools/pro_eval.py --ids hard60_ids.json live --endpoint "$ENDPOINT" --model "$MODEL" --width 16 pairs.jsonl
python3 tools/pro_eval.py --ids hard60_ids.json score pairs.jsonl
```

For a smaller locked run, pass `--per-domain N` before the command on both collection and scoring.
This selects the first N complete rounds of math, science and code from the frozen order.
Use `live --max-tokens N` to set a common client limit from 64 to 16384 tokens. Each row records the task count and limit.

The live command alternates the order of the solo and pro requests. Each uses the same seed and a default limit of 16384 tokens.
The driver requests `crucible_metrics` for pro. This option includes all sampled final answers in `usage.crucible_metrics.pro_branches`.
Each live branch reports its route, fork status, prompt length, completion length and confidence.
An immediate end token can give a branch zero completion tokens. The evaluator keeps this branch in the sample count.
Use this option only for evaluation. Keep the receipts private. They contain generated answers, token counts and wall times.
The score command uses the existing Prime graders. Only the external Linux sandbox runs generated code.

`Oracle@N` counts a task once if any sampled branch passes. It excludes the critique and the synthesis.
The report includes the actual sample counts, rescues, lost solves, paired accuracy differences, exact McNemar tests and the wall-time ratio.
More rescues than lost solves means that pro beat the sampled oracle on that panel.
`tools/pro_eval.py` evaluates only the frozen 60-task `v2` development subset (`HARD60`) and rejects any other ID list.
Run a separate held-out evaluation outside this 60-task driver before promotion.

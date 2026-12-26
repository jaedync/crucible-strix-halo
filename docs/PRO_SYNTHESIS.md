# Recursive synthesis for text chat

The experimental Rust controller combines evidence from several answers. It can produce an answer that none of the sampled branches produced.
The evaluation compares that answer with the actual branches from the same request.

## Activation

The server accepts the following suffix order on a served ID or alias:

```text
<id>[-prime][-loop[-tN]][-ablit][-pro[-n4|-n8|-n16]]
```

An exact served ID takes precedence over suffix parsing. Pro uses the prime recipe even if you omit `-prime`.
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
The two experimental entries are `qwen4_moe` and `nemochonk`. Each needs a prime recipe and routing through 16 experts.

The seven checks are:

1. At least four choice slots.
2. The engine supports mixed-route forks. It reports `fork: true` and `fork_route_jitter: true`.
3. The engine supports append and the backend supports job continuation.
4. The tokenizer supplies a nonempty sequence of thought closure tokens.
5. The engine and the backend support constraints.
6. The engine reports `confidence: 1`.
7. Exact mode is off in the host and in the environment.

The native server keeps these recipes out of discovery. Its current backend interface omits the fork and confidence flags.
A standard start returns HTTP 400 for pro. The CPU tests supply the ready event through the host interface.
For GPU trials, connect the ready event and the calibrated threshold at handler construction.
Forward `crucible_confidence` from the submission options and publish the measured `min_win_conf` in each job's turn record.
Check the fork rate with mixed routing. Qwen4 checks `SamePromptRows`. NemoChonk checks `SameForkRows`.
Both engines currently reject forks with different expert routes. Report mixed-route support only when all shared rows have identical routing.
Keep the feature experimental until the GPU and held-out checks pass.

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
The controller returns the strongest complete answer in that cluster. This path skips further inference.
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
For code, one critique pass proposes a failing input for each candidate. The server treats each proposal as a hypothesis.
The final pass checks disputed decisions and combines valid steps into a new answer.
If this pass returns empty or truncated text, the controller uses the strongest complete cluster when one exists.

| Pass | Maximum completion tokens | Reserved answer tokens at that limit |
| --- | ---: | ---: |
| Scout | 8192 | 1228 |
| Deep | 16384 | 1536 |
| Code critique | 1024 | 512 |
| Synthesis | 1536 | 512 |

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

Use an isolated evaluation server with the Stage 0 integration. Set `ENDPOINT` to its full Chat Completions URL.
Set `MODEL` to the base ID. Use `PRIME_API_KEY` for an authenticated server.
Run Qwen4 first. Use a different output path for NemoChonk.

```sh
python3 tools/pro_eval.py --ids hard60_ids.json live --endpoint "$ENDPOINT" --model "$MODEL" --width 16 pairs.jsonl
python3 tools/pro_eval.py --ids hard60_ids.json score pairs.jsonl
```

The live command alternates the order of the solo and pro requests. Each uses the same seed and a 16384-token client limit.
The driver requests `crucible_metrics` for pro. This option includes all sampled final answers in `usage.crucible_metrics.pro_branches`.
Use it only for evaluation. Keep the receipts private. They contain generated answers, token counts and wall times.
The score command uses the existing Prime graders. Only the external Linux sandbox runs generated code.

`Oracle@N` counts a task once if any sampled branch passes. It excludes the critique and the synthesis.
The report includes the actual sample counts, rescues, lost solves, paired accuracy differences, exact McNemar tests and the wall-time ratio.
More rescues than lost solves means that pro beat the sampled oracle on that panel.
Use the 60 tasks for development. Use the separate 203-task confirmation panel for promotion.

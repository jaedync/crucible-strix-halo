# Thinking guards

Crucible has three mechanisms that act on the thinking block of a chat reply.
This page gives the exact rule of each one, the measured rates, the limits, and the switch that turns it off.

| Mechanism | What it does | Default | Off switch |
| --- | --- | --- | --- |
| [Answer room](#answer-room) | Closes the thinking block while tokens remain for the answer. | `auto` | `--thinking-answer-room 0` |
| [Repeat penalty](#repeat-penalty-stage-1) (stage 1) | Lowers the logit of a token that continues a text for the fourth time. | on | `--thinking-loop-guard off` |
| [Loop guard](#loop-guard-stage-2) (stage 2) | Closes the thinking block when its text is a loop. | on | `--thinking-loop-guard off` |

`CRUCIBLE_EXACT=1` turns off the repeat penalty and the loop guard. It also changes the default answer room to `0`.
An explicit `--thinking-answer-room` value keeps its effect under `CRUCIBLE_EXACT=1`.
`GET /v1/identity` reports `thinking_loop_guard` and `thinking_answer_room` in `effective_runtime_flags`.

The three mechanisms change what a model writes. For a comparison with another engine, start the server with `CRUCIBLE_EXACT=1`.

## Where each mechanism applies

| Family | Answer room | Repeat penalty | Loop guard |
| --- | --- | --- | --- |
| Qwen 4, Flash-Next, DeepSeek V4.1 | yes | yes | yes |
| Mistral 5 Nano (when thinking is on) | yes | yes, in the first thought of a reply | yes, in each thought |
| GLM-5.3 (always opens `<think>`) | yes | yes | yes |
| Hy4.1-flash | yes | no | yes |
| Inkling 2, Muse Glimmer | no | no | no |

- The three mechanisms apply to `/v1/chat/completions`, `/v1/responses` and `/v1/messages`.
- `/v1/completions` has none of them.
- A request with `top_logprobs` has no repeat penalty and no loop guard.
- The repeat penalty and the loop guard act only while the thinking block is open.
  Answer text and tool-call arguments have no penalty from this feature.
  A tool call that repeats itself has its own guard, `--tool-loop-guard` (see [Tool calls](SERVER.md#tool-calls)).
- When `ignore_eos` is `true`, the server skips implicit `--thinking-answer-room`, `--min-thinking-tokens`, and server-level `--max-thinking-tokens` caps.
  It still honors explicit per-request thinking budgets and keeps Stage 1 repeat penalties and Stage 2 loop guards active (capped at 4 closes per reply).
  Across all eight families (including GLM-5.3 and Muse-Glimmer), `ignore_eos: true` keeps mid-stream end-of-turn tokens from stopping the stream before `max_tokens`.

## Answer room

Let `M` be the final `max_tokens` of the request. All divisions round down.

```text
floor(M) = min(1024, max(2, M / 4))
room(M)  = max(floor(M), 15 * M / 100)
cap(M)   = max(1, M - room(M))                     no thinking budget
cap(M)   = max(1, min(budget, M - floor(M)))       with a thinking budget
```

The server closes the thinking block after `cap(M)` generated tokens. A thought that ends earlier is unchanged.

| `max_tokens` | Room | Thinking limit |
| ---: | ---: | ---: |
| 8 | 2 | 6 |
| 64 | 16 | 48 |
| 256 | 64 | 192 |
| 1,024 | 256 | 768 |
| 2,048 | 512 | 1,536 |
| 4,096 | 1,024 | 3,072 |
| 8,192 | 1,228 | 6,964 |
| 16,384 | 2,457 | 13,927 |
| 32,768 | 4,915 | 27,853 |

The tests hold these rules for each `max_tokens` from 1 to 32,768:

- From 8 tokens, thinking gets 75% or more of `max_tokens`.
- From 3 tokens, the end token and one answer token fit after the thought.
- One more token in `max_tokens` never lowers the thinking limit.

An explicit thinking budget (`max_thinking_tokens` and its aliases, `thinking.budget_tokens`, or `--max-thinking-tokens`) is an upper limit.
The server obeys it exactly up to `M - floor(M)`. Above that line, the server closes the block at the line.
For example, `max_tokens: 32000` with `budget_tokens: 31999` closes at 30,976, so 1,024 tokens remain for the answer.

A fixed `--thinking-answer-room N` replaces `room(M)` and `floor(M)` with `N`, also next to a budget.
A value of `1` counts as `2`, so the close token and at least one answer token fit.
For example, `max_tokens: 3` with `--thinking-answer-room 1` gets a thinking limit of `1`.
For any effective room `R`, a request with `max_tokens` of `R + 1` or less gets a thinking limit of 1 token.

### Short replies with thinking on by default

`--min-thinking-tokens N` (default 256) serves a request with thinking off when `M - room(M)` is below `N`.
With `auto`, that is a `max_tokens` of 340 or less. The rule applies only when all of these are true:

- The family can turn its thinking off. GLM-5.3 always opens `<think>`. Mistral 5 Nano closes thinking with an empty `[THINK][/THINK]` pair when thinking is off.
- The request has no thinking budget.
- The request did not ask for thinking itself. A true `enable_thinking`, an effort, or an active `thinking` object is a request for thinking.
  With a fixed `--thinking-answer-room N`, this condition does not apply.

A request that the rule changes has `reasoning_skipped_by: "min_thinking_tokens"` in its usage details.
It also gets the non-thinking sampling defaults of the model card for each field that the client did not set.

### The close

At the limit, the server writes this sentence and the end tag of the family, and the model continues with its answer:

> Considering the limited time by the user, I have to give the solution based on the thinking directly now.

- GLM-5.3 always writes only `</think>`, with no budget sentence.
- Flash-Next adds two newlines after `</think>`. Qwen 4, DeepSeek V4.1, Mistral 5 Nano (`[/THINK]`), and Hy4.1-flash (`</think:opensource>`) add no trailing newlines after their end tag.
- The sentence is a part of `reasoning_content`. The client can see it.
- When fewer than twice the close-text tokens remain, the server writes only the end tag so closing never consumes over half of the room.
- The close text counts in `completion_tokens`. The total stays at or below `max_tokens`.
- The usage details give `reasoning_closed_at` and `reasoning_closed_by` (`answer_room`, `max_thinking_tokens` or `loop_guard`).
  For a reply with more than one thought, the two fields describe the last close.
- `/v1/chat/completions` puts these fields in `completion_tokens_details`. `/v1/responses` and `/v1/messages` put them at the top level of `usage`.
- A family that can open a new thought after the close gets at most 4 closes in one reply.

## Repeat penalty (stage 1)

The penalty is a variant of DRY. The engine compares the end of the generated text with the last 1,024 generated tokens.
Prompt tokens never count as an earlier copy.

For a candidate token `t`, take each earlier position where `t` followed the same context. The length of the equal context is `L`.
Sort the lengths, longest first, and use the third one, `L3`. With fewer than three positions, the penalty is 0.

```text
penalty(t) = 0                                  L3 < 32
penalty(t) = min(12, 0.8 * 1.75 ^ (L3 - 32))    L3 >= 32
```

The penalty is also 0 when the last 32 tokens have fewer than 8 different tokens.
The result is subtracted from the logit of `t` before temperature and the filters. These facts follow from the rule:

- The first three copies of a text have no penalty, at any length. A model can write a draft, quote it, and quote it again.
- A repeated part of fewer than 32 tokens has no penalty, at any count. Table rows, JSON keys and test templates are typical examples.
- A number grid, a horizontal rule or one word many times has no penalty. A wrong cell count in a grid would break the answer.
- An exact loop with 8 or more different tokens and a period of `p` gets its first penalty after `3p + 32` tokens.
  The penalty reaches 7.5 or more after `3p + 36` tokens.
  For each period up to 256, this is before the loop guard acts.

At temperature zero, the guard keeps the usual greedy path when no token has a penalty.
Qwen 4 and Flash-Next can compute the full logits for a row when a match occurs.
GLM-5.3 and DeepSeek V4.1 check the proposed tokens before each verification pass.
If any possible prefix triggers a penalty, they compute the full logits for that pass, even if they later reject the draft.
Only accepted tokens count toward the penalty on the next row.

## Loop guard (stage 2)

The server reads each token of an open thought and keeps the last 512 tokens. It closes the thought on one of two conditions:

- **Exact cycle:** the last 512 tokens or more repeat with one period of 1 to 256 tokens, and the cycle has 4 or more copies.
  Periods above 128 need `4p` tokens. A cycle with fewer than 8 different tokens needs 2,048 tokens, so a 30 x 30 grid of zeros stays open.
- **Near-exact collapse:** 70% or more of the 16-token sequences in the 512-token window are duplicates, for 512 tokens in a row.
  A sequence with fewer than 8 different tokens does not count as a duplicate. This condition needs a thought of 1,023 tokens or more.

The server then closes the thought as [above](#the-close), and writes one `crucible_thinking_loop_guard` line to stderr with no model text.

## Measured rates

The source is a set of 353 recorded tasks for each of two routing settings of Mistral 5 Nano, with `max_tokens` 16,384.
The recordings have no guard active. The engine's own sampler code replayed the first thought of each turn.
A "strong" step is a step where the token that the model chose gets a penalty of 7 or more.

| Passing replies | Thinking tokens | Steps with a penalty, prior limits | Steps with a penalty, current | Strong steps, prior limits | Strong steps, current |
| --- | ---: | ---: | ---: | ---: | ---: |
| Setting used to select the limits | 769,503 | 2.898% | 0.008% | 1.361% | 0.005% |
| Second setting | 822,273 | 2.838% | 0.001% | 1.268% | 0.0002% |
| Instruction tasks, first setting | 154,113 | 7.882% | 0.040% | 4.911% | 0.025% |
| Instruction tasks, second setting | 166,502 | 6.926% | 0.006% | 4.152% | 0.001% |

- With the current limits, 3 of 355 passing thoughts of the first setting have one or more penalized steps.
  Under the prior tighter limits, 199 passing thoughts had penalized steps.
- The loop guard closes 0 of the 706 recorded replies, passing or not.
  The set has no reply that is a true loop. The unit tests and the C++ torture test, not this set, show that the two stages act on loops.

A second run repeated the 77 tasks that reached `max_tokens` in the first setting with the prior guard limits active.
Of these, 43 passed: 39 after an answer-room close, and 4 after a thought that ended by itself.
At `max_tokens` 16,384, the answer room is unchanged between the prior and current limits.

## Limits of these claims

- The rates come from one model family and one task set. The replay shows how often a guard acts on recorded text.
  It does not show the text that the model writes after a penalty.
- Text that is an exact repeat by request can meet both stages. For example, a thought that writes one 20-word sentence more than three times gets the penalty.
- DeepSeek V4.1 can call a tool from an open thought; its penalty and loop guard end at the start of that call.
  Mistral 5 Nano keeps an open `[TOOL_CALLS]` block inside `[THINK]` under thinking caps and the Stage 2 loop guard until `[/THINK]`.
  It also keeps `--tool-loop-guard` active on held calls.
  Qwen 4, Flash-Next, GLM-5.3, and Hy4.1-flash do not end thinking at a tool tag.
  A quoted or real call inside an open thought of those families stays under the active guards for that family.
- A loop with fewer than 8 different tokens runs for 2,048 tokens before the loop guard acts. The answer room closes it earlier if `max_tokens` is small.
- The answer room can end a thought that would find the answer later. A larger `max_tokens` gives the thought more room.

## See also

- [Documentation index](README.md)
- [Server reference](SERVER.md)

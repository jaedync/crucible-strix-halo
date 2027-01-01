# Sampling phases, penalties and constraints

Parent: [Formal verification models](../README.md).

A request has three states that move together: the sampling phase (thought, output or tool call), the penalty history, and the grammar constraint.
A speculative pass moves all three through draft tokens, and it must take back each token that the target does not verify.
The promise: a request emits the same tokens with drafts and without drafts, and a grammar never emits a token that it refuses.
A broken rule gives text that depends on the draft depth, a DRY penalty on tokens that nobody saw, or a tool call that the client cannot parse.

[The Quint specification](samplingPhaseConstraint.qnt) cites the source lines at the commit in [the check record](fv.json).
It covers `engine/runtime/sampling.h`, `sampling_penalty.h`, `constraint.h` and `constraint_forced.h`, and the callers that set the order of the calls.
One transition is one call of a header, or one verify row of `AcceptRows` and `MatchAcceptPhased`.

The specification has two parts that share no state:

- **The code:** the phase cursor with its partial delimiter match, the history with provisional tokens, and the constraint with its history kinds, its rollback and its thought calls.
- **The reference:** what a token sequence means, computed from its first token with no rollback. The properties compare the code with the reference in each state.

## Properties and mutants

| Property | Required behavior | Checks that break it |
| --- | --- | --- |
| `phaseFollowsOutput` | The committed cursor and the cursor of the pass equal the phase and the partial delimiter of the text. | `mutant-no-shorter-match`, `mutant-think-end-in-call` |
| `historyFollowsOutput` | A rejected draft leaves no count and no DRY context. A closed thought stays output, or all of it becomes prompt text. | `mutant-draft-stays`, `mutant-output-stays`, `mutant-close-boundary` |
| `constraintFollowsOutput` | The constraint is in the state of the emitted text, and each emitted token was legal. | `mutant-undo-arm`, `mutant-plan-keeps-tokens` |
| `rollbackRestores` | One or two accepted tokens and a rollback give the same state again, in each phase. | `mutant-undo-first-token`, `mutant-undo-reopen`, `mutant-undo-drop`, `mutant-undo-older-call`, `mutant-undo-first-call` |
| `countsFollowOutput` | The token counter counts the grammar tokens of the text only. | `mutant-undo-count` |
| `oneLegalSet` | `FillMask`, `Allows` and `Accept` refuse the same tokens. | `before-fix` (F1), `before-fix-call` (F2), `mutant-mask-hidden` |
| `maskIsExact` | The mask holds the legal tokens of the reference and no other token. | `mutant-mask-stop`, `mutant-mask-think-end`, `mutant-ended-call`, `mutant-late-reopen` |
| `draftsChangeNoToken` | Each row gives the token of a run without drafts. A dead end comes only from a state without a legal token. | `before-fix-text` (F1), `before-fix-call-end` (F2), `mutant-phase-of-pass`, `mutant-call-options`, `mutant-no-dead-end` |
| `planIsCausal` | Row `r` of a plan has the mask after the drafts before `r`. A stop or a refused token is never an input. | `mutant-plan-stop` |
| `passFitsLimit` | A pass emits at most the tokens that remain. | `mutant-plan-room` |
| `passHasOneRouter` | All drafts of a routed thought stay in the thought, also when the text before the pass holds the first part of a delimiter. | `mutant-route-split-delimiter`, `mutant-route-think-end` |
| `freeRefusesNothing` | `Free` is true only in a state that refuses no token. | `mutant-free-text`, `mutant-free-control` |
| `optionsFollowConstraint` | The thinking options apply only while the constraint is in a thought. In a configuration with call options, they apply exactly in an open call. | `mutant-call-in-thought` |

## TLC results

All 36 checks in [fv.json](fv.json) give the expected result.

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `code` | 105,098 | 20 | All 13 properties hold in all ten configurations |
| `before-fix` | first violation | | Violates `oneLegalSet` (finding F1) |
| `before-fix-text` | first violation | | Violates `draftsChangeNoToken` (finding F1) |
| `before-fix-call` | first violation | | Violates `oneLegalSet` (finding F2) |
| `before-fix-call-end` | first violation | | Violates `draftsChangeNoToken` (finding F2) |
| 28 `mutant-*` checks | first violation | | Each violates its property |
| `survivor-plan-stop` | all | | Passes: the second stop test of `PlanConstraint` also ends the plan |
| `survivor-limit-again` | all | | Passes: the first `LimitDrafts` already cuts each draft that ends the thought |
| `survivor-plan-masks` | all | | Passes: the second `LimitDrafts` cuts nothing here, so the cut of the masks has no effect |

## Finding F1: a thought call in a mandatory answer (fixed)

At commit `2c66375`, `Constraint::Accept` opened a thought call for the call start, and `FillMask` and `Allows` refused the same token.
The fault needs a vocabulary with a call control token and a request line with `"reasoning":1`, `"implicit":1` and `"require_answer":1` together.
The engine protocol accepts all three fields.
The Rust server sends at most one of `implicit` and `require_answer` for a request, so only a client of the engine protocol can have the fault.

1. Open a request in a thought with an implicit constraint and a mandatory answer.
2. The model wants the call start.
3. A row with a mask refuses the call start and takes the best legal token.
4. A row without a mask gives the call start to `Accept`, and `Accept` takes it.

**Harm:** The text depends on the path that draws the row. The thought call can also end the reply, so a mandatory answer ends in the thought with no answer.

**Fix:** `Accept` opens a thought call only for a token that `AllowsReasoning` permits, as `FillMask` and `Allows` do.
`ImplicitCallsWithRequiredAnswer` in [constraint_test.cpp](../../constraint_test.cpp) failed before the fix.
The code mutant `call-start` puts the fault back, and the replay finds it.

## Finding F2: a call start that the grammar refuses (fixed)

At commit `a960ec7`, the mask of a thought with an implicit constraint held the call start, also when the grammar had no calls.
`Accept` then gave the call start to a new grammar state, and that state refused it.
The fault needs a request line with `"reasoning":1`, `"implicit":1` and a grammar without calls, for example the kind `json_object`.
The Rust server sends `implicit` only with a grammar that has calls, so only a client of the engine protocol can have the fault.

1. Open a request in a thought with an implicit constraint and a JSON grammar.
2. The model wants the call start, and `Accept` refuses it.
3. The masked choice takes the call start again, because the mask holds it.
4. The request ends as a dead end, although almost all tokens are legal.

**Harm:** One token of the thought ends the request with an error.

**Fix:** A thought holds a call start as text when the call grammar refuses it.
`ImplicitGrammarWithoutCalls` in [constraint_test.cpp](../../constraint_test.cpp) failed before the fix.
The code mutant `call-text` puts the fault back, and the replay finds it.

## Bounds and assumptions

- **Bounds:** 8 tokens, 2 drafts in a pass, 4 to 6 emitted tokens in a request, one closed thought and ten configurations. The configurations are no grammar with one-token or several-token delimiters, an explicit grammar (at once, after a thought, or after an optional thought), implicit calls (with and without an optional thought), a mandatory answer, implicit calls with a mandatory answer, and an implicit constraint whose grammar has no calls.
- **Logits:** The model picks the wanted token of each row, and the other tokens have a fixed order. All values are exact quarters. So a penalty changes the winner in the same way in the model and in `float`.
- **Grammars:** Three small tables stand for the grammar library, behind the `GrammarState` interface. They have forced runs, a counted repeat, a state without a legal token and a stop. The mask of a counted repeat in the real library (`constraint_repeat.h`) has its own tests in [constraint_guard_test.cpp](../../constraint_guard_test.cpp).
- **Loop guard:** The server counts the loop, and the [response stream suite](../response-stream/README.md) covers it. This model starts at the end of the thought that the server appends. A request with penalties names its first output token (`penalty_prompt`), and a request with a constraint does the same (`constraint_from`). Then the closed thought stays output: a new history counts it, and a new constraint accepts it again. An append without these fields makes the old text prompt text. The model and the replay have both cases. They do not have the tool retry of the server, which sends `penalty_prompt` without `constraint_from`. The limit of the model does not count the appended end token, and the server counts it.
- **Reopened thought:** With implicit calls, a think start after the end of the thought opens a new thought in the constraint. `Phases::Step` has no transition for a think start, so the request keeps the output options there. `optionsFollowConstraint` permits this.
- **Refused call start:** The configuration for finding F2 has no call options. With call options, `Phases` enters the call phase at that call start, and the constraint stays in the thought. Only a client of the engine protocol can have this state.
- **Rejected drafts:** A rejected draft leaves its token in the listed tokens with a count of zero. Such a token keeps its logit, so the model has no state for it.
- **Sampling:** The sampled lanes use `top_k = 1`, so a keyed draw has one possible result. The [sampling tests](../../sampling_test.cpp) cover the distribution of a draw.
- **Several-token delimiters:** `BatchSession` refuses them, so the configuration has no grammar. `Phases::Next` carries no partial match, and the model uses `Step` in each row.
- **Outside the model:** several-token delimiters with a grammar (the DeepSeek plugin accepts them), `dry_range`, `dry_min_matches`, the repetition penalty of a logit of zero or less, negative penalties, the cutoff test of a shortlist, `ExcludeOtherStops`, memory errors and GPU results. [sampling_penalty_test.cpp](../../sampling_penalty_test.cpp), [thinking_dry_torture_test.cpp](../../thinking_dry_torture_test.cpp) and [sampling_penalty_shortlist_test.cpp](../../sampling_penalty_shortlist_test.cpp) cover the penalty options and the shortlist.

## Conformance replay

[traces.itf.jsonl.gz](traces.itf.jsonl.gz) holds 318 traces: 300 random walks and 18 named witnesses.
[replay.py](replay.py) builds [replay_driver.cpp](replay_driver.cpp) with the production headers, ASan and UBSan.
Each trace runs on six lanes, and each lane has its own phase cursor, history and constraint:

| Lane | Production path |
| --- | --- |
| `greedy` | `AcceptRows` or `MatchAcceptPhased` with all logits, temperature 0 |
| `device` | The same with the device IDs, forced rows, legal values and lazy row copies |
| `sampled` | The keyed draw on all logits |
| `head` | `MatchHeadRows` with head support packets |
| `compact` | `DrawLegal`, `DrawMaskedPacket` and shortlist packets |
| `serial` | `Dsv41Sampler`, one draw for each token and no drafts |

The configuration with several-token delimiters compares the limited drafts on all lanes, and only the `serial` lane draws its tokens.

After each step, the driver compares the drafts, the planned masks, the verified tokens, the cursor, the history and the constraint.
It also tests all 100 IDs of the vocabulary with `Allows` and `WalkDrafts`, compares the DRY penalties with a new history, takes the whole output back and accepts it again.
In a pass, each row callback compares the history that the row sees.
A second part walks the real windows, which are longer than a trace: 32 tokens of rollback, 128 history entries and 32 closed thought calls.

Result on Linux x86_64 at the commit in `fv.json`: `PASS 318 traces, 4077 states, 1325 verify rows on 6 lanes; long runs: 52942 tokens`, with 0 sanitizer findings.

## Code mutants

[code_mutants.py](code_mutants.py) makes one change in a private copy of a header and requires a `MISMATCH` from the replay.
All 56 mutants are caught.

| Header | Mutants |
| --- | --- |
| `sampling.h` | `shorter-match`, `partial-match`, `think-end-in-call`, `call-in-thought`, `call-end`, `call-options`, `output-options`, `split-delimiter`, `route-think-end`, `route-buckets` |
| `sampling_penalty.h` | `provisional-stays`, `provisional-uncounted`, `matched-stays`, `matched-uncounted`, `output-stays`, `close-boundary`, `count-stays`, `prompt-flag`, `sequence-stays`, `stale-dry-add`, `stale-dry-remove`, `dry-certificate`, `phase-of-pass` |
| `constraint.h` | `call-start`, `call-text`, `ended-call`, `ended-call-mask`, `ended-call-accept`, `undo-arm`, `undo-first-token`, `undo-enter`, `undo-reopen`, `undo-drop`, `undo-older-call`, `undo-first-call`, `undo-count`, `undo-window`, `undo-call-window`, `walk-keeps-tokens`, `mask-stop`, `mask-hidden`, `mask-control`, `late-reopen`, `free-text`, `free-control`, `no-dead-end`, `row-phase`, `row-history`, `row-after-reject` |
| `constraint_forced.h` | `plan-keeps-tokens`, `plan-room`, `plan-stop`, `plan-order`, `plan-guess` |
| `head_support.h` | `head-history`, `head-phase` |

## Reproduce

Set `FV` to the path of `fv.mjs`.
Run these commands from the repository root on Linux x86_64.

```sh
record=tests/formal/sampling-phase-constraint/fv.json
node "$FV" setup
node "$FV" check "$record"
node "$FV" drift "$record"
python3 tests/formal/sampling-phase-constraint/replay.py
python3 tests/formal/sampling-phase-constraint/code_mutants.py --jobs 4
```

To make the trace archive again, run `node "$FV" traces "$record"`.

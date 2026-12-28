# Session replay: what changes for you

Session replay is the default when the server has a conversation cache
(`--conversation-cache-mib N`). It makes later turns of a long session start faster.

## What it does

- In an agent session, each new prompt repeats the earlier prompt and the answer that the model wrote.
- Without replay, the legacy host cache keeps states only at grid multiples of the engine prefill row count (`--prefill`).
  The default is 4,096 rows on Qwen4 and Flash-Next and 2,048 rows on Muse-Glimmer (256 under `CRUCIBLE_EXACT=1`, clamped to `--ctx`).
  The server computes again everything after the last grid position, including the earlier answer.
  Paged KV families cache 64-token pages and turn checkpoints in the shared pool (see [Unified KV pool](UNIFIED_KV_POOL.md)).
- With replay, the server also keeps the state at the end of each answer.
  The next turn starts from that state and computes only the new tokens.

## Measured effect (3.05 pack, 30K-token session, 1,500 new tokens per turn)

| Turn type | Without replay | With replay |
|---|---|---|
| Later turn, time to first token | 2.0 to 3.9 s | 1.36 to 1.41 s |

On the 4.05 pack, later turns take 1.45 to 1.56 s with replay and 2.1 to 3.9 s without it.

## Quality

- The model output stays exact in quality. The answer rows of the earlier turn keep the numbers that
  the decode path computed. The fp64 reference shows the same error as for the normal prompt path
  (relative error 1.92e-4 with replay, 1.99e-4 without, 3.05 pack).
- The next-token distributions differ from the path without replay by about as much as a different chunk
  schedule makes them differ (3.05: median KL about 1.5e-4; 4.05: median KL about 3.8e-4).
  The most probable next token was the same in all 12 test prompts.

## What changes in the output

- A later turn with replay can give different tokens than the same prompt sent alone to a new server.
  The cause is the different arithmetic order of the earlier answer rows, not an error.
- The same session history gives the same tokens in every server mode: serial or batch,
  alone or with other sessions active at the same time.
- One exception: slot checkpoints (batch serve, `--slot-checkpoints 1`). A turn that resumes from a checkpoint can
  give other tokens than serial serve, and the checkpoint stays only while no other session takes the slot.
  This is the accepted contract A. A think-capped turn is one example.
- A resume from a position that is not a multiple of 2,048 rows is not bitwise equal to a cold prefill of the same
  tokens. Top-1 is equal in all measured cases, but a greedy output can change at a near tie.
  `CRUCIBLE_EXACT_RESUME=1` makes the resume of a longer prompt exact; it costs at
  most 20 rows of extra prefill for a resume and one small launch for each prompt.

## Limits

- Replay needs the saved state of the previous answer.
  With `--state-dir`, a saved tail survives a server restart and disk lookup restores it (see [Conversation cache](CONVERSATION_CACHE.md)).
  If no matching state remains in RAM or on disk, the turn uses the normal path.
  For example, cache eviction or a restart without `--state-dir` clears the state.
  The tokens of that turn can then differ from a run where the state stayed in cache.
- Replay applies only when the new prompt repeats the earlier answer token for token.
  A client that changes or removes the earlier answer uses the normal path.
- In batch serve, the state of the previous answer also stays on the session's slot until another request
  uses that slot. A later turn that repeats it resumes there, with no copy from the host cache. The tokens
  are the same as after a copy from the host cache (`--slot-resume 0` turns this off).
- A turn with thinking keeps its saved state only beside the older state, never in place of it, because
  many clients do not send the reasoning back.
- The model can write a token split that the tokenizer does not make (for example `:` and `<` for `:<`).
  The client sends the answer back as text, so the new prompt differs from the saved tail at that token.
  The turn then starts from the previous tail. The server log line `session_replay diverged` gives the
  position (numbers only). A turn whose think block the server closes uses the tokenizer's split for its reasoning.
- A turn that ends with tool calls: when `--extend-tool-tails 1` is active (with session replay and `cache_control` `auto`),
  the server prefills the reply as the next request renders it. It runs this prefill after the response while the client
  runs its tools.
  `--extend-tool-tails` defaults to `0` (off) for every bundled family in its default mode.
  It defaults to `1` only on Qwen4 or Flash-Next in unpaged static-slot mode (`--short-streams` above 0 or
  `CRUCIBLE_LOOP_ADAPTER`) with session replay active.
  The job generates 2 tokens, because the engine keeps no tail for a job of 1 token. When the model writes the
  template's next-message start, the next request that sends the reply back unchanged resumes 1 row after the end
  of the reply. Else it resumes from the job's slot point 64 rows before the reply end, or from a host point on the
  engine prefill-row grid. It waits for that prefill when it is still running (at most 120 s). A stream gets no byte during
  the wait: its headers go out when the server accepts it after the wait, so a refusal keeps its HTTP status (503,
  400). The server sees a client that leaves during the wait. The prompt stays the template's render of the
  request. With the switch on, integral numbers up to 2**53 in the returned tool-call arguments have no fraction
  (`1`, not `1.0`), so a JavaScript client sends back the same values.
- Limit of the tool-call extension: the prompt tokens do not change,
  but the point where the next turn resumes now depends on load and timing. A full queue refuses the extension, the
  wait can end after 120 s, and another session can take the extension's slot. A resume at a point off the core
  grid (2,048 rows) is not always bitwise equal to a cold prefill ([ARCHITECTURE.md](ARCHITECTURE.md), contract A). So with
  other sessions active, the same session history can give other tokens after a tool-call turn. Use
  `--extend-tool-tails 0` for that reproduction.

## How to turn it off

- Start the server with `--session-replay 0`.
- Use this setting when you must reproduce a request exactly as if it were sent alone,
  for example in tests or comparisons.

## See also

- [Documentation index](README.md)
- [Conversation cache](CONVERSATION_CACHE.md)
- [Unified KV pool](UNIFIED_KV_POOL.md)
- [Server reference](SERVER.md)

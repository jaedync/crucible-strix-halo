# Experimental remote prefill for Qwen4 MoE and Flash-Next

Use two Linux hosts with equal engine binaries, checkpoints and numerical settings. The decoder runs the HTTP server. The producer has its own copy of the model and runs only the prompt. The engine uses two dedicated private IPv4 TCP paths for the snapshot. Only the decoder samples or publishes tokens.

With no PD options, normal serving remains local. This experiment requires the subprocess backend. Use the same revision on both sides. Check the engine reports batch-v1. Keep each host independently reachable while testing.

## Build and configure

Build the Rust programs with `make crucible pd-prefill` and the standalone engine with `make qwen4-engine` or `make engine`. The experimental server option is `--pd-config FILE`. Omit it for local serving.

Use one JSON object per host. Supply a separate private file containing exactly 32 cryptographically random bytes on both hosts over a trusted channel. Give it mode `0600` or `0400`. Startup fails if group or others have any access. Put only its path in the JSON. Use a new key for each isolated deployment. For `identity`, independently compute the same SHA-256 digest on both hosts from the checkpoint manifest, engine binary, tokenizer and numerical settings. Replace the example digest before use.

Loopback example. Replace the addresses with those of the two isolated links for a two-host deployment.

```json
{
  "role": "send",
  "control": "127.0.0.1:35419",
  "bind": "127.0.0.1,127.0.0.2",
  "peer": "127.0.0.3,127.0.0.4",
  "port": 35420,
  "key-file": "/run/secrets/prefill.key",
  "identity": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "max-rows": 23552,
  "mtp": true
}
```

For the decoder, set `role` to `recv`, exchange the `bind` and `peer` strings and keep the producer control address. Use the same data port and its successor on both hosts. The optional decoder `threshold` defaults to 4096 new rows. The optional `max-rows` defaults to 23552 on both sides. Leave room for an output token. Set the optional `mtp` boolean explicitly on both hosts for speculative handoff. It defaults to false. Unknown keys and invalid values cause startup errors.

Set PACK and ENGINE to absolute paths. Run these commands on their respective hosts:

```sh
# Both hosts
export CRUCIBLE_COMPACT_STATE=1 CRUCIBLE_PLE_HOST=1

# Producer
build/pd-prefill "$ENGINE" serve "$PACK" --pd-config producer.json \
  --ctx 24576 --streams 2 --fit off --prefill 4096 --session-replay 0 \
  --slot-resume 0 --slot-checkpoints 0 --conversation-cache-mib 8192

# Decoder
build/crucible serve "$PACK" --engine "$ENGINE" --pd-config decoder.json \
  --offline --no-update-check --no-auto-mtp --no-auto-fit --no-state-dir \
  --ctx 40960 --streams 8 --fit off --session-replay 1 --prefill 4096 \
  --conversation-cache-mib 16384 --output-sampling-preset none
```

### Disk-backed producer

For a smaller producer use `--conversation-cache-mib 4096`. Replace `--session-replay 0` with `--session-replay 1 --state-dir "$STATE_DIR" --state-disk-gib 10`. Use an absolute private directory on local SSD. Keep slot resume and slot checkpoints disabled. This opens the disk tier for prompt prefixes only. The producer never restores generated tails. It waits up to one second for a staged read before recomputing. The decoder can use its normal session cache independently.

For the initial greedy text test send `spec: 0` explicitly. The Qwen API defaults to `spec: 7`. The `--no-auto-mtp` option controls automatic patch fetching. The `xhigh` reasoning level enables thinking and leaves sampling and speculation as separate controls. Qwen4's vendor thinking profile uses temperature 1.0. Request temperature 0 explicitly for a greedy test.

To test native speculative handoff, set `"mtp": true` on both hosts, include this setting in the shared identity and use matching `--mtp-window` values. Qwen4 defaults to full history (0), Flash-Next to 4,096 rows. Use the stock 64k draft head, text input, `spec` 1–7 and at least two output tokens. The producer transfers settled draft state and final carry before the decoder emits the first token. Leave one row free in the producer context beyond the longest prompt. Without the opt-in, speculative turns stay local. Grammar, images, nonstandard routing and unsupported layouts remain local.

### Experimental single-policy sampling

Set `"sampled": true` in the **decoder file only**. It defaults to false. The producer rejects this option when true. Do not include this decoder-only setting in the shared identity. The decoder opt-in permits ordinary text sampling and presence, frequency and repetition penalties. Normal sampled chat uses spec 7 and requires `"mtp": true` on both hosts. Use `--output-sampling-preset none`. The `vendor-non-thinking` preset gives sampled thinking chats a separate output law when the client leaves sampling controls at their defaults. These chats stay local. Speculation still needs its separate MTP opt-in. Requests with separate output or tool sampling laws, a changed thinking route or continuation state stay local.

On `/v1/chat/completions` and `/v1/messages`, ordinary non-strict tools with automatic tool choice can use remote prefill. On `/v1/responses`, omitting `strict` implies strict mode when the tool schema fits the grammar. Set `"strict": false` explicitly for non-strict tools on that endpoint. Strict-schema tools, required or named tool calls that need a grammar, JSON object or JSON schema response modes, and image inputs stay local. Explicit `tool_sampling` or `output_sampling` also keeps a request local. The private `pd_full_logits` marker belongs to the engine protocol. HTTP clients cannot set it.

The decoder sends a greedy prompt request without a draw seed or penalties. The producer copies the entire final vocabulary row before draft pairing and sends it after pairing. It never draws a token. The decoder rebuilds penalty history from the original prompt and samples using the request seed and absolute token position. For comparisons use the same explicit seed, sampling settings, precision, draft policy and batch shape. A sampled test at one width cannot establish cross-width exactness.

When a request stays local, the decoder logs a short `pd_route local reason=...` diagnostic at most once per reason per minute. Reasons include `sampled_disabled`, `mtp_disabled`, `output_sampling`, `tool_sampling` and `below_threshold`. A `below_threshold` decision based on estimated reuse is provisional. A stale cache hint can still trigger remote prefill at admission. With speculative decoding, `short_draft` means the output budget leaves fewer than two tokens. No request data is logged by this diagnostic.

The threshold compares the request against recent same-tenant prompt and output token sequences. It estimates cache reuse. Eviction can make this estimate stale.

## Ownership and safety

The decoder submitter asks the producer for a ticket before enqueueing. The producer takes a host snapshot before sampling, then sends immutable spans outside the device transaction. The receiver verifies metadata, state layout, history, tenant and integrity before making a ticket visible. An import consumes the ticket once. Unclaimed state expires. The cache budget includes pinned staging. Only unchanged 4,096-row KV blocks can reuse bytes of the most recent compatible base. The fixed recurrent state, incomplete block and final prompt outputs still travel. If preparation fails, the original local job remains intact. If a ticket expires in the queue after ten minutes, the decoder checks its normal local cache, including any SSD tier, and prefills missing rows locally. A disconnected client does not trigger fallback. Identity or prompt mismatches never authorize a restore. Restart a failed producer after investigating engine failure.

The producer admits one prompt at a time. The decoder waits up to 100 seconds in FIFO order. Each admitted request has a fresh two-second handshake and five-second upload limit. After cancellation the next handshake can also use up to 12 seconds for the producer to finish its current chunk. Prefill has a separate budget of 20 seconds plus one second per 1,000 rows, rounded up. A 262,144-row request gets 283 seconds. The producer engine watchdog allows 30 seconds beyond the configured maximum prompt budget to complete cleanup.

The producer authenticates each progress update and the final result. The decoder falls back after 12 seconds without an advancing cursor or final result. A failed link or stalled producer sends queued and new work to local prefill for two seconds. Cancellation, queue pressure and signed per-request refusals do not start this cooldown. A host with no spare decoder capacity can still have high latency during fallback.

At the maximum prompt size the limits can add up to 402 seconds before local fallback (100 + 12 + 2 + 5 + 283). The HTTP client receives no headers, bytes or keepalives during this submit wait. Configure client and proxy timeouts accordingly. Local prefill after a failure adds more time.

The last chunk, export, transfer and close share the 12-second progress limit. Budget at least 5 Gb/s of measured aggregate throughput for a 3.1 GB full snapshot if the rest of the step takes under 7 seconds. The strict lower bound for the transfer alone is 2.07 Gb/s. Two 1 GbE links cannot meet it even without overhead. Larger snapshots need proportionally faster links. Reduce `max-rows` on slower links. This keeps detection of a hung producer bounded.

### Admission when decoder slots are busy

Before the producer starts a prompt, its submitter asks the decoder engine to reserve space. The worker processes a bounded number of control messages between decode steps. Only the submitter waits. It retains its place in the producer FIFO and retries after 50 ms if the snapshot cannot fit. A large prompt at the front of the FIFO can delay smaller eligible prompts. After a second full response, the worker checks whether a free slot can hold the prompt and its requested output. If no older granted ticket could use that slot, the submitter leaves the FIFO and uses normal local admission without starting a link cooldown. This includes grants for stale-prefix retries. The check does not reserve a slot. Normal admission checks availability again. If every suitable slot is busy, the submitter keeps waiting. This wait shares the 100-second admission deadline. If the deadline passes, local prefill remains available. The producer still processes one prompt at a time.

The receiver uses its existing allowance for two maximum-size snapshots. Smaller prompts can share it. Admission charges whole pinned chunks, history, target logits and metadata. The initial estimate uses an upper bound on draft rows. The verified layout replaces it during transfer. The receiver counts a previous delta base, in-flight imports and outstanding readers once per allocation. It releases an unused base if the next transfer needs the room. No additional cache, files or configuration are required.

The receiver holds an accepted ticket until open, cancellation or a ten-minute limit after publication. An unused reservation also has a ten-minute safety limit. The decoder sends cancellation on the same private command pipe if the client disconnects or preparation fails. A cancellation during receipt prevents publication. Readers already using an allocation retain it until they finish.

For saturation tests, compare `pd_credit` peak bytes with the logged budget. Look for `pd_capacity_wait` with its poll count, elapsed time and outcome (including timeout), and `pd_duplicate` when a prepared prompt opens with missing rows. Control messages never include prompt content, key material or logits.

The protocol authenticates peers and verifies integrity but carries plaintext. Use trusted isolated networks only. It is neither a public endpoint nor a stable cross-version format. Protect keys, prompts, packet captures and diagnostics. Terminate both processes at teardown. Inspect pd_route, pd_send and pd_received messages to confirm the actual path.

## Validation

Run the CPU suites in CONTRIBUTING.md, including the native and wire tests. Exercise bad identities, cancellation, resource bounds and disconnected peers. Validate real GPU continuations against the same pack and precision with local prefill. Check all logits as well as token IDs. Measure first-token latency, time between tokens, slot concurrency, host memory and end-to-end completion at equal output length before choosing a threshold.

## Eviction and admission

A predicted cache hit is provisional. If the actual open leaves at least the threshold uncached, the scheduler closes the slot before any local prefill and retries the producer once. Other requests can use that slot while preparation runs. A cancelled request does not reopen. If remote preparation fails, local admission remains available. At most 16 retry workers can run. At saturation the request stays local.

Size host cache after subtracting snapshot staging and slot checkpoints. An SSD tier can preserve evicted conversation tails when many long sessions compete for RAM. Keep the host reserve and disk free-space guard intact.

## Tuning

The default `threshold` remains 4096. Start there for low follow-up latency. Try 2048 for more isolation, or 1024 when keeping active streams moving matters more than the new turn's first token. The decoder estimates uncached rows. The producer must also process generated tokens it never saw and can miss earlier cache entries.

Measured on d6a5726 (the staging reservation change). On one pair of 128 GB gfx1151 hosts, four greedy counting streams ran alongside seven warm edits (384 to 4,608 new rows after 256 generated tokens). Qwen4 5.07 bpw, Q8 KV, speculative depth 7, 12 decoder slots and default interleaving. Each cell shows the median of three rotating rounds (min to max). Rate retained compares output during each first-token wait to the preceding 1.5 seconds. Producer time sums follow-ups only.

| Threshold | Median rate retained | Median time to first token | Producer time |
|---:|---:|---:|---:|
| 4096 | 30.3% (28.8 to 31.8) | 0.76 s (0.75 to 0.77) | 2.98 s (2.98 to 2.98) |
| 2048 | 51.1% (50.4 to 51.3) | 0.75 s (0.73 to 0.77) | 6.99 s (6.99 to 6.99) |
| 1024 | 99.6% (97.6 to 99.9) | 1.65 s (1.58 to 1.65) | 10.43 s (10.36 to 10.45) |

At 2048 instead of 4096, the 2,304 and 3,584-row turns moved to the producer. Their median first-token waits rose from 0.92 and 1.17 s to 2.52 and 1.58 s. Measure your own edit mix before lowering the threshold.

Other observations from [the tuning experiments](https://github.com/jaedync/crucible-strix-halo/issues/130):

- A four-layer decoder interval protected running streams but increased the incoming turn's wait for its first token.
- A 2,048-row grid slowed cold producer prefills.
- A 24,576-row producer launch saved only 0.14 s on an 18,432-row cold prompt.
- Overlapping sends could hide at most 2% of producer time in a separate agent trace.
- Simulated shortest-first scheduling increased aggregate waiting time on that trace.

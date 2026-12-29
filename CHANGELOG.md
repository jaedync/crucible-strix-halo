# Changelog

Releases are numbered `v0.<train>.<fix>`. This file lists the newest release first.
The same text is in the notes of each release on GitHub.

## v0.63.0 (2026-12-29)

### Performance and GPU kernels

- Automatic `PackedPassRowCap` scaling covers `C=2..3` on Flash-Next (`16` rows) and Qwen 4 (`8` rows at `C=2`, `24` rows at `C=3`) (#572, thanks @AGrunewald).
- Hy4.1-flash batches uniform-depth DFly2-LC drafting across active slots in `Hy4DflyBatchPass` (#592).
  The engine also clears pending `PassWait` state on short decode steps (#592).
- GLM-5.3-Flash batches KDA short convolution across slots in `Glm5NextKdaShortConvStepBatchKernel` (#595).
  Per-slot MTP state moves into `engine/ffi/glm5next_mtp_state.h`.
  Split-K scratch offsets check bounds, and vision encoding runs under `PassWait` (#595).
- NemoChonk adds a direct FP8 DSA index scorer and widens Q5 short-tail GDP dispatch (#596).
- Flash-Next enables `auto` BF16 GDN state, narrow `VerifyWmma` (`R=9..16`), and split output projections (#603).
  Qwen 4 and Flash-Next add 32-row `HeadScreen` with shared Q2 weights, while 48-head Flash-Next keeps unsplit BF16 GDN verification (#603).
- Flash-Next prefill skips empty row tiles in 192-row MoE down items (`CRUCIBLE_MOE_DOWN_LIVE`, #543, thanks @Strix-Notes).
- Unified paged-KV prefill on Qwen 4 and Flash-Next saves the final page checkpoint inside the last launch (`CRUCIBLE_PAGED_CUT`, #544, thanks @Strix-Notes).
- Process-wide ablation keeps the FP16 residual stream during bulk prefill with `CRUCIBLE_ABLATE_FP16=1` (#545, thanks @Strix-Notes).
- Host PLE prefill hints cover the next two merged launches (#575, thanks @Strix-Notes).
  `CRUCIBLE_PLE_FETCH=1,inflight=N` limits the host n-gram table reads in flight (#576, thanks @Strix-Notes).
- Explicit `CRUCIBLE_SPEC_SPAN` values from `9` to `16` apply to solo neural MTP and DFlash2 (#570, thanks @AGrunewald).
- The prefix store reserves up to one quarter of its budget for the checkpoint at the end of `shared_prefix_tokens` (#584, thanks @Strix-Notes).
- KV pool shrink relocates usable cold pages instead of evicting them (#523).
  Inkling-2 keeps idle conversations in the snapshot cache, and C++ and Rust memory plans match (#523).

### Coding-agent API and structured output parity

- Non-strict MCP limits rise to `MAX_TOOLS = 256`, `65,536` schema nodes, `MAX_SCHEMA_WORK = 262,144`, and `512 KiB` schema bytes (#610).
  Function names accept up to 128 bytes with dots (`[A-Za-z0-9_.-]`).
- Strict grammar compilation enforces a `1 MiB` cumulative `MAX_SPEC_BYTES` budget and cumulative regex limits (#559, #588, #610).
  The compiler prunes unreachable `$defs`, hashes cached specs with SHA-256, and stops unpolled failures from blocking new compiles (#562, #588).
- Strict tool schemas support raw-string `minLength`, `maxLength`, `pattern`, built-in `format`, root `anyOf` object unions, and canonical `allOf` and disjoint `oneOf` lowering (#610).
- `/v1/chat/completions` and `/v1/responses` accept mid-conversation `system` and `developer` messages, and `/v1/messages` accepts mid-conversation `system` messages (#610).
  `/v1/responses` adds `text.verbosity`, `defer_loading`, and `allowed_tools` tool choice.
  `/v1/messages` accepts `system: null`, `allowed_callers` with `"direct"`, and up to `64` `stop_sequences` (#610).
- `/v1/messages` accepts `context_management` (up to `16` edits), `defer_loading`, and `tool_reference` tool results (#571).
- `--system-prompt-file` loads a default chat system prompt from a local UTF-8 file (#515, thanks @DravenRayne).
- Chat tool parsers, Anthropic cache-breakpoint scans, and Responses history assembly run in linear time (#601, #602).
  Muse-Glimmer parses ATEM XML iteratively, rejects duplicate parameters, and pads images above 200:1 onto a neutral canvas (#520, #601).
  NemoChonk keeps thinking caps and loop guards active on tool calls inside `[THINK]`, and `-pro` reserves opening slot classes for cue length (#601).
- `ignore_eos: true` skips implicit thinking caps and adds stream-parser parity for GLM-5.3, Inkling-2, DeepSeek-V4.1, and Muse-Glimmer (#593, #602, #604, #607).
  This completes `ignore_eos` parity across all eight model families.
- CLI `--help` and switch descriptions match current defaults, including the existing paged KV default of `0` for `--extend-tool-tails` (#540).
- Unsupported `logprobs` and `top_logprobs` return HTTP 400 on families without logprob support, and `/v1/identity` reports `crucible_kv_cache_dtype` (#554).

### Formal verification and reliability

- Five new Quint formal suites raise the total to 14: `plugin-shutdown-pass` (#553), `http-reply-ownership` (#556, #561), `stage-swap` (#600), `ple-host-uma-ring` (#608), and `pro-waves` (#611).
- Formal manifests, line citations, and code-slop and maintainability ratchets match the `v0.63.0` codebase (#524, #541, #568, #613).
- UMA ring host gathers halt on producer errors and wait timeouts with system-scope compare-exchange traps (#599).
- Native `crucible update` and cache swaps follow the crash-safe stage-swap protocol (#587, #606).
  Directory swaps in `stage_swap.rs` use `renameat2` (`RENAME_EXCHANGE`) (#587, #606).
  `crucible update` journals new plugins, refreshes locked versions, and verifies rollback (#606).
- `kv_spill_io.h`, `sha256.h`, `kv_spill_policy.h`, `slot_checkpoint_io.h`, and `StateDisk` fix LRU use-after-free, SHA-256 races, OOM reservation leaks, and destructor allocations (#565, #597).
- Subprocess shutdown bounds stdin writes and drains closers (#563, #590).
  Worker exits signal completion on unwind, session teardown follows reverse dependency order, and failed paged-KV upgrades retry while resident (#564, #590).
- Remote prefill-decode (PD) transfers cap stalled sends at `12 s`, drain idle rail connections, and require private or loopback rail addresses (#566).
- `tools/gpu-run` waits with event-driven `flock` and defaults to a private `$XDG_STATE_HOME/crucible/gpu.lock` lock file (#594).
- Offline KLD reference tools add `crucible-reference`, Qwen 4 and NemoChonk PyTorch producers, and replay drivers (#518, #526, #548, #550).
  The Qwen 4 KLD reference enforces exact prefix slicing and tiled decoder projections (#580, #605).
- CI workflows speed up Rust ASan, Cargo, and ccache pipelines (#598).

### Security, runtime hardening, and documentation

- Shared `engine/runtime/pixel_staging.h` confines vision pixel reads to staging roots with no-symlink `openat` traversal and `O_NONBLOCK` across all six vision loaders (#609).
- Sidecars, nested `external_engram/` directories, and adapters enforce single-descriptor `O_NOFOLLOW` and `O_NONBLOCK` regular-file checks (#573, #582, #583, #589).
  API keys, state-disk and KLD checkpoints, and write targets enforce the same `O_NOFOLLOW` and `O_NONBLOCK` checks (#557, #558, #574, #586).
  Model shards, `config.json`, and chat templates use single-descriptor `O_NONBLOCK` (`S_ISREG`) reads without `O_NOFOLLOW` so Hugging Face symlinks stay readable (#577, #579, #582, #583, #589, #607).
  All eight model families verify tensor geometry, shard descriptors, and header bounds during loading (#579, #582, #583, #589, #607, #609).
- Safetensors index (`MAX_INDEX_BYTES = 64 MiB`) and header (`MAX_SAFETENSORS_HEADER_BYTES = 100 MiB`) limits align across C++, Rust, and Python tools (#607).
- HTTP parsing rejects any `Transfer-Encoding` header, bare CR, and malformed headers (#561).
  Request bodies enforce `500,000`-node and `48 MiB` JSON limits, a concurrent upload byte budget, and split control-string escaping (#560, #567).
  Vision decoding caps RGB output at `256 MiB` and JPEG scans at `128` (#555).
  It also caps PNG metadata at `16 MiB` and resample blocks at `4 MiB` (#520, #577).
- Containers keep the loopback `Host` allowlist active without `--api-key-file` (#585).
  Container images digest-pin base layers and verify the AMD ROCm signing key over HTTPS (#585).
  Container run guides in `docs/DOCKER.md` and checks in `doctor_traps.py` replace `--ipc=host` with `--shm-size=4g` (#585, #591).
- Plugin loading canonicalizes paths, promotes `RTLD_NODELETE` after a valid ABI handshake, calls `dlclose` on failure, and guards Rust FFI callbacks (#581).
- The CLI and README display the Crucible Blueprint plate banner (`CRUCIBLE_NO_BANNER=1` disables CLI output, #569).
- We pinned the SHA-256 digest of `SHA256SUMS` for `v0.62.0` in `install.sh` (#517).
  The installer adds OSTree guidance (#554) and hardens download and release pin tools (#578).
- All repository guides pass `check_docs_guide.py --strict` (#519, #521, #522, #525, #527 to #539, #542, #547, #549, #551, #613).

## v0.62.0 (2026-12-27)

### Muse-Glimmer still images

Muse-Glimmer-1.5-30B now accepts still images (#501, #504, for #426). Text mode stays the default.
Use `--vision` with at least one batch stream, for example `--vision --streams 1`.

- Send OpenAI `image_url` parts to `/v1/chat/completions` or Anthropic base64 `image` blocks to `/v1/messages`.
- The server applies EXIF orientation, rejects animated images and resizes still images on a 28-pixel grid.
  The limits are 4,096 image tokens per image and 16,384 per prompt.
- The prefix cache matches the tenant, image positions and image content hashes. DFlash2 speculative decoding works with images.

The encoder now uses tiled WMMA and FP32 attention, aligned EXL3 panels, tiled patch projections and a fused vision MLP (#513).
We measured these times in default mode with two batch streams. TTFT means time to first token.

| Image side | Previous GPU encode | GPU encode | HTTP TTFT |
|---|---:|---:|---:|
| 1,536 px | 78.68 s | 2.07 s | 6.80 s |
| 1,792 px | 170.8 s | 3.06 s | 9.48 s |

In exact mode at 1,792 px, the longest interval between engine events was 27.3 s.
All 185 kernels had zero register spills and used zero scratch bytes. All 171 text kernels matched the previous build.

### Faster image encoding on DeepSeek-V4.1 and GLM-5.3

Both encoders now use tiled kernels for attention and dense projections on `gfx1151` (#507, #508).
The table gives standalone encode times. For the 8,649-patch image, we measured GPU kernel time.

| Model | Image side | Default mode | Exact mode |
|---|---:|---:|---:|
| DeepSeek-V4.1 | 448 px | 86 ms | 309 ms |
| DeepSeek-V4.1 | 1,302 px (8,649 patches) | 1.03 s | 3.21 s |
| GLM-5.3-Flash | 1,536 px | 1.35 s | 4.41 s |
| GLM-5.3-Flash | 1,792 px | 2.07 s | 7.28 s |

- In default mode, DeepSeek-V4.1 previously took 4,506 ms at 448 px and 312.2 s for 8,649 patches.
- GLM-5.3 uses 1.24 GiB less workspace. The memory planner in `glm5next_fit.rs` now reserves the smaller amount (#511).
  We added a barrier to prevent early writes to shared memory in the image LayerNorm kernel (#508).
- GLM-5.3 yields between image prefill chunks. After an off-grid cache restore, the next pass ends at a grid boundary to keep later pass widths uniform (#512).
- The new disk cache tags `glm5next-spill-v2` and `deepseekv41-kv-v3` prevent reuse of older image rows after a restart (#512).

### Inkling-2-Mini prefill

The scheduler runs one prefill pass per turn so it can process short requests and cancellations between passes (#505).

- During a cold 16K prefill, a short cached request had a TTFT of 969 ms in default mode.
  In exact mode, TTFT fell from 35.3 s to 402 ms.
- The engine finished prefill cancellation in 0.56 s in exact mode and 1.06 s in default mode.
- We fused the expert input gather into the fast prefill kernel. Median throughput in default mode rose 0.91% at 16K and fell 1.50% at 4K.
  All 160 exact token IDs matched the baseline.
- Each slot retries the prefix restore before its first prefill pass (#512). It can then reuse a snapshot that another slot just saved.
  The `restored` field in `batch_end` reports the number of rows copied.

### Hy4.1-flash prefill and decode

The kernels reuse attention tiles and process pairs of EXL3 projections together (#503).
Throughput rose **3.38%** (geometric mean) across eight prefill and decode workloads in paired A/B/B/A tests on a Radeon 8060S.
All 207 kernels had zero register spills.

| Streams | Decode method | Throughput |
|---:|---|---:|
| 1 | Plain | 19.25 tok/s |
| 1 | Speculative, EXL3 | 47.60 tok/s |
| 1 | Speculative, BF16 | 55.13 tok/s |
| 4 | Speculative | 67.21 tok/s total across four streams |

### Tool calls, thinking budgets and queue time

- `ToolLoopGuard` now checks buffered tool arguments on `/v1/messages` when `eager_input_streaming` is `false` (#499).
- If an implicit tool grammar blocks all next tokens, the batch worker reopens the request once without that grammar (#506).
  The server keeps the output tokens and the remaining budget.
  It still returns HTTP 503 if a client-specified grammar blocks all tokens or if the retry reaches a second dead end.
- NemoChonk accepts `max_thinking_tokens` per request and `--max-thinking-tokens` as the server default (#509, thanks @crawlingweapon).
  The request takes precedence. The budget can end a thought early. `reasoning_effort` still selects the effort.
- Non-streaming HTTP 200 replies now report valid queue times in whole milliseconds through `X-Crucible-Queue-Wait-Ms` (#510, for #379).
  For multiple choices, the header gives the longest valid wait.

### Image decoding and grammar compilation

- The BMP decoder caps RLE4 and RLE8 output at `dest_length` for delta, run, end-of-line and literal writes (#514).
  Previously, a 62-byte BMP could cause a 3.28 GB allocation and stop the server. Valid BMPs still produce identical pixels.
- The PNG decoder counts decompressed `iCCP`, `zTXt` and `iTXt` metadata against `MAX_TEXT_MEMORY`, including partial output on errors (#514).
- The compiler caches a refusal only if the grammar is invalid (#514). After a temporary helper failure, the next request can retry.

### Qualification, tests and installation

- `tools/family_qualification.py` tests all eight model families (#502). Quick and performance checks cover default mode on every family and include Muse-Glimmer vision tests (#511).
- The prefill and quality checks reserve tags atomically. Only one run can claim a tag (#497, thanks @audit8mind).
- The GLM-5.3 prefix replay test now checks reuse and eviction with the paged KV cache (#498).
  The DSpark test now checks the draft count at both confidence limits in exact mode (#507).
- One formal model checks how pressure stall information (PSI) triggers KV pool contraction and how spill cooldowns work (#500).
  Other models check request admission and tool loop retries (#506).
- We pinned the SHA-256 digest of `SHA256SUMS` for `v0.61.0` in `install.sh` (#496).

## v0.61.0 (2026-12-27)

### Tool call loops

The server now stops exact token loops in tool call arguments that it holds before transmission (#490, closes #481).
The guard applies to `/v1/chat/completions`, `/v1/messages` and `/v1/responses`.
It uses at most 6 KiB per detector and leaves the logits unchanged.

- `--tool-loop-guard on|off` defaults to `on`. The server disables the guard with `CRUCIBLE_EXACT=1` or `ignore_eos`.
- The guard checks for a cycle of 1 to 256 tokens. It requires at least 16 consecutive copies and at least 2,048 tokens in total.
- For cycles with fewer than 8 distinct tokens, the minimum increases to 8,192 tokens. Use `--tool-loop-guard off` for arguments that need this much repetition.
- The server immediately cancels the job to free the engine slot. It logs `crucible_tool_loop_guard` and returns the call as text with `tool_call_invalid: "tool_call_loop"`.
- With `--tool-call-retry`, the server can retry once without the repeated tokens. If the retry fails, the client gets the original fallback.

### Host checkpoints

NemoChonk, GLM-5.3, DeepSeek-V4.1 and Hy4.1-flash now use one budget for page-aligned checkpoints and off-grid tails (#491, addresses #375).
Either type can use the full budget instead of half.

- We moved `HostCheckpointStore` to `engine/runtime/host_checkpoint_store.h`. It evicts the checkpoint that costs the least to lose, as in Qwen4 (#471, #474).
- The cost depends on unique token savings, distance from the end of the text, age and size in bytes. The store measures age in saves since the last use.
- The store reads the current prefix tree links from `KvPagePool` each time it ranks checkpoints. If the last full page of a tail is on disk, the store uses the link from the last save.
- NemoChonk removes obsolete tails before it makes room for a new page-aligned checkpoint. DeepSeek-V4.1 counts the extra bytes of a growing tail before eviction.

### KV cache under memory pressure

`KvSegmentController` and `QsaUnifiedKvController` now distinguish a host memory deficit from a pressure stall information (PSI) signal (#492, fixes #489).

- `HostBelowReserve` checks whether `MemAvailable` is below `reserve_bytes`. If so, the controllers immediately release segments until available memory recovers.
- At or above the reserve, `PsiContractionEligible` checks whether PSI warrants a release. The controllers release at most one tail segment per 10 seconds for PSI. They use `retiring_from_pressure_` to start this interval when the release finishes, even if a disk write delays it. Idle contraction can continue during this interval.
- The controllers check both `full avg10` and `some avg10` in `/proc/pressure/memory`. They ignore isolated `some avg10` spikes from sibling cgroups when the host and GPU have ample free memory.
- In LXC containers, the controllers also check GPU memory counters (`ps.gpu`) and whether the readings are stale (`ps.gpu_stale`).

### GLM-5.3-Flash prefill

We calibrated the cost table for adaptive multi-token prediction (MTP) and accelerated the mHC, MLA, KDA, indexer and MoE router kernels (#486).
In paired A/B/B/A tests on a Radeon 8060S with ROCm 10.2, cold prefill throughput rose by **2.56% at 4K** and **2.12% at 16K**.

- All 282 plugin kernels had zero register spills and used zero scratch bytes.
- Raw prefill logits matched `v0.60.0` byte for byte in default and exact modes. With `CRUCIBLE_EXACT=1`, all 628 greedy token IDs matched.

### Muse token counts

The scheduler counts `<|start|>` tokens in the active frame until it matches the full `<|start|>assistant` marker (#493, follow-up to #462).
This also applies when the marker spans multiple tokens.
Turn counts now agree with `MuseGlimmerStreamParser` for literal, repeated, split and truncated markers.

### Formal verification

The verification records now match the code for all nine active suites (#488, #494).

- TLC gave the expected results for `sched-fork-pd` (100/100), the new `sched-fairness` suite (7/7) and `pd-usb4-lease` (31/31).
- The `hy41-paged-kv` model now covers the shared checkpoint budget and eviction by cost. All 60 TLC checks gave the expected results. The tests detected all 63 code mutants.
- We replayed 225 traces with ASan and UBSan. `check_traces.py` confirmed all 17 invariants in all 11,005 states.
- We updated the `qsa-kv-slab` and `state-spill` records to match `4ea1f8d`.

### Installation

We pinned the SHA-256 digest of `SHA256SUMS` for `v0.60.0` in `install.sh` (#487).

## v0.60.0 (2026-12-26)

### List and cancel requests

You can now stop a generation request from another connection (#480, #478).

- `GET /v1/requests` lists active requests with their IDs, states and token counts. It omits prompt and reply text.
- `POST /v1/requests/{id}/cancel` stops all choices of a request in the queue, during prefill or during decode.
- If the server has not sent reply headers, the original caller gets HTTP 499. For an open stream, the server sends an SSE error event instead.
- The server writes one `crucible_cancel` log entry with `"reason": "api"`.

The server reserves request IDs before scheduling.
Both routes check `Host` and require a Bearer token when you set an API key.
The server rejects cross-origin cancellation with HTTP 403.

### NemoChonk tool calls

NemoChonk now checks tool call syntax by default when a chat request declares tools (#482).
This includes `tool_choice: "auto"` with non-strict tools.
The lazy `xgrammar` constraint applies only to calls (`"implicit": 1`, `Constraint::OnlyCalls`).
The model can still write thoughts and prose freely.

- Non-strict tools share one `{"type": "object"}` node. A loose schema does not cause HTTP 400. Tools with `strict: true` keep full JSON Schema checks.
- The server skips the implicit constraint if the grammar is unavailable or compilation takes more than one second. It also skips it with `logprobs` or `ignore_eos`.
- The helper precomputes shared JSON object masks and sends them as bit sets. Compilation for 64 tools took 21 to 24 ms instead of 43 ms. Cache hits took 5 to 7 µs.

We ran paired tests on a Radeon 8060S with sampling and `--lookup 7`.
The throughput ratio (grammar on versus off) was 0.9999 for prose and tool calls, and 0.9988 for short agent prompts.
All 32 pairs produced identical output.
In a separate test with difficult quotation marks, all 61 complete calls contained valid JSON (zero `invalid_json` errors).

### Hy4.1-flash prefill and decode

Hy4.1-flash throughput rose by **6.39%** across eight workloads (geometric mean, #483).
The smallest gain was 2.20%.
We ran paired A/B/B/A tests against `v0.59.1` on a Radeon 8060S with ROCm 10.2, 4.0 bpw EXL3 and K4 Engram.
The four-stream rows show total throughput.

| Workload | v0.59.1 (tok/s) | With #483 (tok/s) | Gain |
|---|---:|---:|---:|
| One stream, plain decode | 16.57 | 18.24 | 10.07% |
| One stream, speculative decode, EXL3 | 44.84 | 46.30 | 3.27% |
| One stream, speculative decode, official BF16 | 51.94 | 53.68 | 3.35% |
| Four streams, plain decode | 50.61 | 51.77 | 2.29% |
| Four streams, speculative decode | 65.40 | 66.84 | 2.20% |
| Cold prefill, 4K | 707.57 | 785.02 | 10.95% |
| Cold prefill, 16K | 674.62 | 741.47 | 9.91% |
| Cold prefill, 32K | 647.54 | 709.72 | 9.60% |

The KV cache still used 15 GiB. All 200 plugin kernels had zero register spills and used zero scratch bytes.

- Four waves share packed activations in LDS during prefill. The plugin applies direct output transforms to eligible K8 projections.
- Above 1,536 rows, the plugin packs sliding-window attention values after row 512 into the existing absorbed workspace. It pads the last fragment with zeros and masks nonfinite values in groups of eight channels.
- Eight waves share dense and routed inputs during decode.

### Request IDs and prompt scheduling

- Request IDs in `crucible_engine_error` entries now match those in `GET /v1/requests` and `crucible_turn` (#484). This covers refused appends, failed decode rounds, batched prefills and dropped implicit grammars.
- When a turn has no reserved ID, the scheduler keeps its first `request_id` across reopens. It distinguishes a second open from a resume after a pause.
- `Batch::prompt_waited` records whether a prompt waited through a decode round. The scheduler then gives that prompt a turn, even when slow clients take turns reading.

### Paged KV cache

- The coordinator recomputes the prefix plan after each spill wait (#477). All waits for one admission share a one-second limit.
- After a partial eviction, the coordinator truncates the plan and opens private pages if the prefix match is zero. It also reopens private pages if `restore_checkpoint` returns false.
- The coordinator checks `MaxTotalPages()` before it pauses peers in reverse order. A request that exceeds the limit cannot pause other requests.
- If a device upload fails, `BindSlotPages` and `SetSegment` keep the previous host tables intact.

We added a Quint model for Hy4.1-flash in `tests/formal/hy41-paged-kv`.
All 27 TLC checks gave the expected results.
The C++ conformance tests covered 5,527 steps in 165 traces. The suite detected all 21 code mutants.
We updated all six KV verification records and added a check for operations that lock the same identity (#479).

### Installation

The installer pinned the SHA-256 digest of `SHA256SUMS` for `v0.59.1` (#476).

## v0.59.1 (2026-12-26)

### Hy4.1-flash prefill and batched decode

Hy4.1-flash throughput rose by **15.71%** across eight workloads (geometric mean, `#473`).
We ran paired A/B/B/A tests against `v0.59.0` on a Radeon 8060S (`gfx1151`).
The four-stream results show total throughput.

| Workload | v0.59.0 (tok/s) | With #473 (tok/s) | Gain |
|---|---:|---:|---:|
| Four streams, speculative decode | 52.55 | 65.20 | 24.09% |
| Four streams, plain decode | 46.78 | 50.34 | 7.61% |
| One stream, official BF16 DFly2-LC | 47.00 | 52.08 | 10.81% |
| One stream, EXL3 DFly2-LC | 42.06 | 45.39 | 7.92% |
| One stream, plain decode | 14.91 | 16.50 | 10.66% |
| Cold prefill, 4K | 572.89 | 705.57 | 23.2% |
| Cold prefill, 16K | 551.14 | 672.87 | 22.1% |
| Cold prefill, 32K | 534.52 | 646.77 | 21.0% |

In a separate four-stream HTTP test, the speedup from speculative decoding rose from 1.0802x to 1.1732x.
All greedy token IDs matched. The KV cache still used 15 GiB.
All 195 plugin kernels used zero scratch space and had zero register spills.

- The plugin pairs columns in wide expert projections and fuses the output transforms for routed experts.
- Active verification groups share projection reads. Partial groups of 9 to 15 rows keep the same split count. Dense GEMV reads fell from 23.33 GB to 14.73 GB.
- Hy4.1-flash prefill uses its own kernel geometry, independent of Flash-Next.

### Checkpoints for idle conversations

- Qwen 4 and Flash-Next now rank recurrent KV checkpoints by the cost of recomputation. This helps each idle conversation keep its latest checkpoint within the memory limit. Thanks to @Strix-Notes (`#471`).
- When the engine saves or reloads an intermediate checkpoint, it links the immediate descendants in memory to that checkpoint. This keeps the eviction costs accurate (`#474`).
- We extended the Quint model and TLC checks in `tests/formal/qsa-kv-slab`. All 60 checks gave the expected results. The C++ implementation matched the model at all 7,110 steps in 185 traces. The tests detected all 56 code mutants.

### Muse-Glimmer and NemoChonk

- **Muse-Glimmer:** Linear DFlash2 verification now batches streams that use `top_k` or `top_p` filters. In fast mode, batch size can change sampled tokens even with a fixed seed. Exact mode keeps verification serial. GPU parity tests passed in both modes. All 171 plugin kernels had zero register spills. Thanks to @zyf0717 (`#397`).
- **NemoChonk:** Set `CRUCIBLE_PREFILL_ADAPT=512` to reduce prefill chunks and run active decoders more often past 100,000 prefix tokens. With a 120,000-token prompt, the 95th percentile of the gap between decode tokens fell from 120 ms to 97 ms. The default schedule stays the same when you leave the setting unset. Thanks to @RemMth (`#384`).

### Installation, documentation and CI

- The installer pinned the digest of `SHA256SUMS` for `v0.59.0` (`#469`).
- The guides now list eight model families and identify the Tencent HY License for Hy4.1-flash (`#470`).
- Python-only `affected` CI runs now skip the server flag test when `build/crucible` is absent. Changes to the CLI test file trigger the Rust build (`#472`).

## v0.59.0 (2026-12-26)

### Highlights

- Crucible now includes **Hy4.1-flash** as its eighth model plugin. It supports vision, speculative decoding and a 1M-token context (`#449`, `#455`, `#460`, `#467`).
- **NemoChonk Nano 95B** used less than 55 GiB of idle GPU memory. Time to first token fell from 603.5 to 408.1 ms on a warm 32K prompt (`#457`, `#465`).
- New prompts can start between slow decode rounds. The scheduler now starts the timer at the end of each round. Thanks to @zyf0717 (`#394`).

### Hy4.1-flash

- The EXL3 plugin supports a 27-layer vision encoder and DFly2-LC speculative decoding. Setup accepts `hy4flash` and `hy4flash-xylo` (`#449`, `#455`, `#460`).
- The plugin reads the official BF16 or K4 Engram table from NVMe. The table uses 0 B of wired GPU memory. Median cold reads took 301.6 µs for BF16 and 304.6 µs for K4 with 16 workers (`#460`).
- Tier 0 BF16 remains the default for paged KV. The KV cache used 15 GiB for one 1M-token stream or four 256K-token streams. Peak GTT usage was 95.7 GiB (`#460`, `#467`).
- The plugin reuses projection tiles and limits long greedy drafts in batches. All 188 kernels in `libcrucible_hy4flash.so` used zero scratch space and had zero register spills (`#467`).

The Radeon 8060S tests used ROCm 10.2 and real weights (`#467`). All 1,030 paired greedy token IDs matched.

| Workload | Throughput (tok/s) |
|---|---:|
| One stream, plain autoregressive decode | 14.92 |
| One stream, EXL3 DFly2-LC | 42.15 |
| One stream, official BF16 DFly2-LC | 46.99 |
| Four streams, speculative decode, total | 52.60 |
| Cold prefill, 4K / 16K / 32K | 575.8 / 551.0 / 534.6 |

### NemoChonk Nano 95B

- Native prefill now handles unaligned panels and saves checkpoints during a pass. The `full-k54` kernels accelerate batch verification and decode across multiple streams (`#440`, `#456`).
- The warm 32K test spent 6.0 ms outside prefill before the first token (`#457`).
- The WMMA kernels avoid memory bank conflicts. The `down_gate` kernel reached 47.21 TFLOP/s. Cold prefill reached 3,388.7 tok/s at 16K and 3,048.2 tok/s at 128K (`#465`).
- The Radeon 8060S test used `full-k54` with `--streams 1 --ctx 147456 --no-vision`. Idle GTT usage was 54,918.5 MiB (`#465`).
- Tool retries preserve leading spaces. The Responses API keeps calls, text and thoughts in order across split UTF-8 characters. The server converts `null` tool parameters to `{}` to match v15. Replay ignores ambiguous marks and split replies. The loop guard resets when a thought starts again (`#464`).

### Sampling and serving

- Greedy `--thinking-loop-guard` uses a screened GPU argmax when the repetition penalty does not apply. This applies to Qwen 4, GLM-5.3, DeepSeek V4.1, Flash-Next and NemoChonk (`#456`, `#463`).
- With the guard on versus off, the throughput difference changed from -8.03% to +0.23% on Qwen 4. It changed from -1.46% to -0.25% on GLM-5.3 and from -3.50% to +0.02% on DeepSeek V4.1 (`#463`).
- Phase sampling follows the tool parser for all eight families. NemoChonk and DeepSeek V4.1 end thinking when the parser accepts a tool call. The server sends the new settings only to plugins that report `thinking_tool_markers: 1` (`#466`).
- The native APIs accept `ignore_eos`. All plugins share `PassWait` for long prompts. Request limits and unified memory estimates now match engine allocations (`#439`, `#442`, `#444`).
- The server skips library finalizers if a plugin pass is active at exit. This prevents a shutdown crash across all families (`#461`, `#431`).

### Model changes

- **Muse-Glimmer:** The engine pairs `FrontTile` operations. GQA-4 attention shares KV reads across four query heads (`#446`). In the default mode, the server reserves the FP16 tile at startup. This removed a 254 MiB allocation at first wide prefill (`#461`).
- **Muse-Glimmer:** `crucible_turn` now counts tokens by frame recipient, including partial and interleaved frames. Thanks to @audit8mind for the fix (`#462`, `#458`).
- **Qwen 4:** Stage 1 improves row selection, routing and prompt batching. The memory estimate uses the actual draft weights (`#438`). We verified the paged KV model with Quint and TLC and replayed 141 traces against C++. The pool recovers pages after failed transfers and prevents invalid writes to disk (`#450`).
- **Inkling 2:** Autoregressive attention uses a 70-VGPR DPP kernel for GQA-3. Draft verification uses split-K WMMA flash attention (`#454`).
- **DeepSeek V4.1:** Paged KV preserves checkpoints across prompt splits and pauses. The engine validates pages on reload and protects pending DSpark state (`#452`).
- **GLM-5.3:** The engine checks shared draft indices and reuses the EXL3 half-precision matrix kernel (`#453`).

### Experimental Qwen 4 synthesis

- The optional `-pro` mode combines mixed forks with DeepConf scores from the GPU. The server rejects requests if the required capabilities or calibration are missing (`#443`, `#445`, `#451`).
- Selection and synthesis preserve the requested output format. The server adjusts the synthesis budget to the available context (`#459`).

### Development and evaluation

- We split the C++ runtime and serving headers and the Rust scheduler backend into smaller modules (`#437`).
- The NemoChonk scoreboard covers 12 tests and includes AgentX replay. The v3 KLD corpus aligns beginning-of-sequence tokens and checks top-K widths (`#441`, `#448`).
- Local builds can reuse compiler output. Each worktree has a separate Cargo output directory (`#447`).

## v0.58.2 (2026-12-25)

### Highlights

- Unified the default NemoChonk Nano setup into one configuration: 16,384-row prompt passes, lossless native prefill weights, and the `full-k54` EXL3 trunk (`#428`).

### Changes

- **Unified NemoChonk defaults (`#428`):**
  - Enabled `NEMOCHONK_PREFILL_16K=ON` by default in `CMakeLists.txt`, so shipped and default builds process up to `16,384` prompt rows per pass (`3,471 tok/s` at 16K on Radeon 8060S).
  - Enabled lossless `native_prefill` (`NativePrefill::kAll`, native `MXFP8` and bit-exact `BF16` Huffman prefill weights, `+4,480 MiB`) by default in non-exact mode (`CRUCIBLE_EXACT=0`).
  - Added explicit `native_prefill=off` opt-out (`CRUCIBLE_NEMO_TRUNK=native_prefill=off` or `<dir>,native_prefill=off`) and kept `CRUCIBLE_EXACT=1` fail-closed.
  - Aligned Rust UMA preflight (`WORKSPACE = 4,352 MiB`, `VISION_WORKSPACE = 704,692,224` bytes) with C++ `kWorkspaceBudget` and `kVisionWorkspaceBytes`, guarded by a header cross-check test.
  - Changed `./crucible setup --model nemochonk` to default `--nemo-trunk` to `full-k54` (`1.88 GB` EXL3 `K5`/`K4` trunk sidecar), with `--nemo-trunk stock` as the opt-out.
  - Preserved `stock` trunk on legacy `v0.52.0` to `v0.54.0` `.crucible/config.json` files that lack a `nemo_trunk` key so existing installs keep starting cleanly.
- **Native GDP scan fix (`#432`):**
  - Routed `Network::RunNativeGdpScan` through `SelectNativeGdpScan` so 8-token separate-buffer FP32 follow-up prefills (`m == 8`) stay on `LaunchGdpPrefill`, and kept compact BF16 inputs fail-closed on compact scan kernels.
  - Added exhaustive `SelectNativeGdpScan` dispatch regression tests to `tests/nemochonk/test_prompt_pass.cc` and wired `prompt_pass` into CI (`NEMO_PLAIN_CPU_TESTS`).

## v0.58.1 (2026-12-25)

### Highlights

- Fixed a `v0.58.0` decode throughput regression on `Qwen 4 35B` (`+8.4%` at `C=16`) and `Qwen 3.8 Flash Next` (`+8.6%` at `C=8`, `#424`).

### Fixes

- **Unified KV mid-decode recurrent checkpoint stride (`#424`):**
  - Changed `BatchSession` mid-decode recurrent checkpoint capture on `Qwen 4` and `Flash Next` from every `64` tokens to every `512` tokens (`8` pages).
  - Synchronous `83 MiB` (`Qwen 4`) and `145 MiB` (`Flash Next`) GDN copies stalled GPU decode by `15` to `42 ms` every `64` tokens.
  - Those frequent saves also churned `8x` more cache RAM during long replies.
  - Prompt-end prefill checkpoints and turn-end 64-token tail page saves (`FinishTailPageBeforeRelease`) stay active.
  - Measured on Radeon 8060S (`gfx1151`, ROCm 10.2, `performance` profile, `auto` cache): `Qwen 4` `C=16` greedy rose from `474.66` to `513.55–515.25 tok/s` (`+8.4%`, above `v0.53.0` `509.47`).
  - `Qwen 4` `C=16` sampled rose from `438.64` to `467.47–467.52 tok/s` (`+6.6%`).
  - `Qwen 4` `C=1` greedy rose from `122.87` to `125.28–125.98 tok/s` (`+2.5%`), and `C=1` sampled rose from `115.09` to `122.41–122.81 tok/s` (`+6.5%`).
  - `Flash Next` `C=8` greedy rose from `165.26` to `178.66–180.41 tok/s` (`+8.6%`, above `v0.53.0` `173.23`), and `C=1` greedy rose from `78.37` to `80.97–81.29 tok/s` (`+3.5%`).
  - On a 5-turn `18.6K`-token `Qwen 4` follow-up chat (`256`-token replies), prefix cache hit rates held at `93.2%–93.8%` with `0.419–0.487 s` TTFT and `114.1–122.6 tok/s` decode.

## v0.58.0 (2026-12-25)

### Highlights

- Cut 320K-token chat turn preparation from `1 s` to `25 ms` (measured on Flash-Next) and extended encoded piece caching across six model families (`#374`). The server raises tokenizer malloc arenas to `8` and expands the piece cache.
- Completed multi-turn prefix caching across all seven bundled families (`#404`, `#406`, `#410`, `#413`, `#414`). Added bit-exact Inkling-2-Mini caching, GLM-5.3 speculative turn-end checkpoints, Muse-Glimmer post-decode capture, and per-tokenizer `ReplyMemory`.
- Accelerated GLM-5.3-Flash (`+23.6%` at `R8` MTP-3) and DeepSeek-V4.1-Flash (`+6.3%` to `+11.9%` across `R1`, `R4`, and `R8`) with fused decode and row-grouped MoE kernels (`#396`).
- Accelerated Mistral 5 Nano native prefill to `3,471 tok/s` at 16K with the opt-in `-DNEMOCHONK_PREFILL_16K=ON` source build and opt-in `native_prefill` overlay (`#381`, `#385`, `#388`, `#395`, `#403`, `#405`, `#409`). Upgraded routed expert down-projections to `Q8_G64` (`#387`), cutting `full-k54` KL divergence by `19.27%` (`-20.36%` on bottom-5% fork tokens).
- Resolved `40+` formally verified, fuzz-discovered, API-contract, scheduler, and multi-family engine defects (`#383`, `#389`, `#390`, `#393`, `#399`, `#400`, `#406`, `#411`, `#412`, `#415`, `#416`, `#417`). Added deterministic `ast-grep` slop rules (`#408`) and Linux 7.3 `gfx1151` hang detection in `./crucible doctor` (`#413`).

### Performance

- **Server prompt preparation (`#374`, contributed by Strix-Notes):**
  - Raised the default glibc malloc arena limit from `2` to `8` to prevent malloc lock contention across Rayon tokenizer workers. `MALLOC_ARENA_MAX` and `GLIBC_TUNABLES` still take precedence.
  - Cold encoding of a 318K-token chat drops from `448 ms` to `110 ms`. Sixteen concurrent 205K-token chats drop from `5.1 s` to `1.0 s`.
  - Extended the encoded piece cache to six families (`Qwen 4` and `DeepSeek V4.1`, plus `Flash Next`, `GLM 5.3`, `Muse-Glimmer`, and `Inkling-2-Mini` in text mode). Cache limits rise to `16,384` pieces and `64 MiB`.
- **GLM-5.3-Flash and DeepSeek-V4.1-Flash Stage 2 decode (`#396`):**
  - Added row-grouped MoE experts (`5` to `32` rows), dual-tile `K=6` wide trunk projections (`17` to `32` rows), and unified F16 decode tiles for GLM-5.3-Flash (`libcrucible_glm5next.so`).
  - Paired A/B/B/A on Radeon 8060S (`91 GB` EXL3 pack, identical greedy tokens): `R8` MTP-3 rose `71.23 -> 88.01 tok/s` (`+23.6%`). `R4` MTP-3 rose `70.53 -> 71.94` (`+2.0%`), and `R1`/`R4`/`R8` AR rose `+0.6%`/`+0.9%`/`+0.9%`.
  - Added 6-row EXL3 expert verify tiling, fused `K=5`/`K=6` decode, 10-step hyper-connection prefetch, and LDS-shared F16 dense prefill for DeepSeek-V4.1-Flash (`libcrucible_deepseekv41.so`).
  - Paired A/B/B/A on Radeon 8060S (`1214` `1.60 bpw` pack, identical greedy tokens): `R1` AR rose `21.29 -> 22.63 tok/s` (`+6.3%`). `R1` DSpark-5 rose `37.42 -> 41.24` (`+10.2%`).
  - At higher concurrency, `R4` AR rose `51.50 -> 57.65` (`+11.9%`), and `R4` DSpark-5 rose `76.11 -> 83.61` (`+9.9%`). `R8` AR rose `70.39 -> 78.04` (`+10.9%`), and `R8` DSpark-5 rose `86.18 -> 96.23 tok/s` (`+11.7%`).
- **Mistral 5 Nano native prefill, DSA/GDP kernels, and roofline probe (`#381`, `#385`, `#388`, `#395`, `#403`, `#405`, `#409`):**
  - Added opt-in native BF16 Huffman and MXFP8 `TileProduct` prefill overlays via `CRUCIBLE_NEMO_TRUNK` `,native_prefill[=all|mx8|bf16|fp32_gdp]` (`#381`). Rust UMA preflight accounts for overlay memory, and `StateTenant` isolates cache keys.
  - Fused BF16 wide updates, E/Dense/DSA prefill panels, native GDP scan, DSA attend panels, 3-bank `TileProduct`, stored-order BF16 `W2` experts, and prefill `MixNorm` (`#385`, `#388`, `#395`).
  - Added register-based DSA top-k selection with causal index scoring, lookahead gather prefetch, and opt-in `-DNEMOCHONK_PREFILL_16K=ON` (`#403`). Added a balanced 4-wave GDP ring scan (`6.99 -> 5.48 ms` per 8,192-row panel, bitwise equal, `#405`).
  - Added sparse expert `W2`, E4M3 activations, `UnreadFinalRows` skipping, event-based host sleep (`pass_wait.h`), and `tools/perf/roofline_probe.py` (`#409`).
  - Three strict-quiet paired A/B/B/A rounds on Radeon 8060S (`16,384`-row pass) cut native 16K prefill `-8.1%` to `-8.3%` over `#405`. Latency dropped `5,147 -> 4,721 ms` (`3,471 tok/s`) with `3,277/3,277` identical KL rows and `0` spills.
- **Qwen 4 checkpoint fold (`#413`):**
  - Replaced scalar `fmaf` in host pending-GDN row folding with AVX2/FMA3 vectorization and reused checkpoint buffers. Live 64K multi-turn Qwen 4 decode rose from `130` to `232 tok/s` (`288` to `358 tok/s` on full-accept replies).

### Multi-Turn Prefix Cache & Quality

- **Inkling-2-Mini bit-exact multi-turn prefix cache (`#414`):**
  - Saved slot KV, short-convolution, and MTP/DFlash2 draft states at prefill end and turn end with tenant-keyed LRU eviction and zero overhead at limit `0`.
  - Enabled automatic UMA-sized conversation caching by default in `crucible-server`. Verified `0.0000000` live continuation diff across AR, MTP, linear DFlash2, tree DFlash2, and batched DFlash2 on `Inkling-2-Mini`.
- **Mistral 5 Nano `Q8_G64` routed expert down-projections (`#387`):**
  - Upgraded the 28 target `layers.*.routed_expert_down_proj` matrices from `Q5_G32` to `Q8_G64` panel layout. MTP draft down-projections stay at `Q4`.
  - On Radeon 8060S (`3,277` held-out tokens): overall `full-k54` KL divergence dropped `19.27%`. Bottom-10% fork KL dropped `18.76%`, and bottom-5% fork KL dropped `20.36%`.
  - Resident memory rose by `+22,708,224` bytes (`52,712,878,784` packed bytes). All changed kernels added `0` spills, and spill keys bumped to `nemochonk-kv-v3`.
- **Cross-family multi-turn cache fixes (`#404`, `#406`, `#410`, `#413`, `786f678`, `fbc04ad`):**
  - Preserved GLM-5.3-Flash speculative turn-end KDA and MTP checkpoints (`#410`) and stopped sharing prefix rows past a routed-thought close (`#406`).
  - Captured post-decode turn-end KV entries in Muse-Glimmer-1.5-30B (`#404`). Added per-tokenizer `ReplyMemory` in `crucible-server` so Muse-Glimmer and NemoChonk follow-up turns miss at most `1` prior token instead of `190` to `200` (`#413`).
  - Fixed Qwen 4 paged KV follow-up TTFT (`85%` to `96%` cache hit across 20 turns to `64K` tokens, `786f678`, `#413`). Aligned multi-family cache defaults and tokenizer checks (`fbc04ad`).
  - Fixed Anthropic `cache_control` breakpoints on parallel tool calls, sentinel tool probes, and trailing whitespace boundaries (`#393`, `#416`).

### Reliability, API Contracts & Formal Verification

- **Thinking-guard hardening and documentation (`#412`):**
  - Added `docs/THINKING_GUARDS.md` documenting all Stage 1 DRY and Stage 2 loop-guard invariants and limits.
  - Hardened thinking-phase transition guards, skipped short default thoughts safely, added bounds checks to `ComputeDryMatches`, and added phase-resume property tests.
- **Scheduler, HTTP server, and API contract fixes (`#415`, `#416`):**
  - Unified per-pass scheduler event budgets (`Batch::pass_event_budget()`), preserved `paused_since` across `PausedJob`, and cleared timed-out slow consumers in the same `work_once` pass (`#415`).
  - Fixed named `tool_choice` resolution for Codex `namespace` tools (`#415`), bounded listener connection threads, re-armed keep-alive deadlines, and deferred `100 Continue` until post-auth admission (`#415`).
  - Aligned OpenAI Chat, OpenAI Responses, and Anthropic Messages API contracts (`#416`). Serialized `ApiError.code`, mapped HTTP `429` with `Retry-After`, and echoed `request.model` on `/v1/completions`.
  - Accepted `content: null` and `tool_calls: []`, preserved `stop_sequences` on `tool_choice: "auto"` and JSON constraints, and failed GTT probes closed when `mem_info_gtt_used` is unreadable (`#416`).
  - **API validation note (`#416`):** `POST /v1/messages/count_tokens` now applies the same validation rules as `/v1/messages`. Unsupported fields such as `container` and `context_management` now return HTTP `400`.
- **Multi-family engine and PD protocol fixes (`#417`):**
  - Dispatched wide `K7`/`K8` async head GEMV and enabled Flash-Next `K3..8` draft quantization. Initialized Muse-Glimmer sampling penalties with the model vocabulary size.
  - Enforced PD MTP warmup bounds against slot MTP capacity and isolated speculative checkpoint carry on slot overwrite. Unpacked unknown-format GDN states to FP32 and deducted DeepSeek-V4.1 cache budgets from host headroom.
  - **PD upgrade note (`#417`):** Native prefill-decode metadata bumped from `PD_META3` to `PD_META4` to bind `numerics_exact` and `gdn_state_bf16` in the wire header. Upgrade both PD sender and receiver peers together.
- **Formal Verification #1, #2, #3, fuzzing, and deterministic slop rules (`#383`, `#389`, `#390`, `#393`, `#399`, `#400`, `#406`, `#408`):**
  - Resolved all `7` FV1 state-spill defects (`59` TLC checks, `386` ASan/UBSan traces, `32` mutants, `#390`).
  - Resolved `6` FV2 scheduler defects (`64` TLC checks, `227` traces, `20` mutants, `#383`, `#399`, `#400`). Closed FV3 USB4 lane-lease F1 (cancel fencing) and receiver-side F2 (lost frame 7 fencing) with `31` TLC checks, `138` traces, and `20` mutants (`#389`, `#406`).
  - Added seeded C++ and Rust `/v1/messages` fuzz suites (`CRUCIBLE_FUZZ_SEEDS=N`) and fixed `7` discovered bugs (`#393`).
  - Added `19` tested `ast-grep` slop rules and a per-file ratchet (`tools/ci/slop_ratchet.py`, pinned `ast-grep-cli==0.51.1` with SHA-256 hash verification in CI, `#408`).
- **Release packaging, identity, and architecture consolidation (`#376`, `#377`, `#386`, `#398`, `#399`, `#400`, `#407`, `#411`):**
  - Enforced `.build-info` provenance across `crucible` and all seven plugins, plus ROCm `10.2` metadata and Debian 12 ELF ceilings in `tools/release_engine.py` (`#411`). Embedded 40-hex `CRUCIBLE_GIT_SHA` and verified `GET /v1/identity` (`#399`, `#400`).
  - Fixed IPv6 ULA host matching, CI test discovery, and hygiene ancestry scanning (`#411`). Consolidated CLI options, `doctor`, DSML, UMA fit, formats, request validation, and the shared `batch-v1` FFI codec (`#376`, `#377`, `#386`, `#398`, `#407`).

### Community Contributions

- **Strix-Notes (`#372`, `#373`, `#374`):**
  - Kept tool calls that repeat a parameter with identical text, logging `duplicate_parameter` in `crucible_tool_pass` (`#372`). Conflicting values and strict-mode repeats stay rejected.
  - Prevented slow SSD reads from triggering an engine kill (`#373`).
  - Cut 320K-token chat turn preparation from `1 s` to `25 ms` with `8` malloc arenas and expanded piece caching (`#374`).
- **Yifei Zheng (`#391`):**
  - Reported per-chunk prefill progress from Muse-Glimmer-1.5-30B to the scheduler so long prompts do not trip the 300-second watchdog. Shared prefill request validation across host and HIP backends.

### Platform Notes

- **Linux 7.3 `gfx1151` GPU freeze advisory (`ROCm/amdgpu#251`, `#413`):**
  - Linux `7.3` through `7.3.10` and `7.4.0` release candidates enable a second graphics pipe (`pipe1`, commit `fec62b5e1425`) on `gfx1151`. This pipe can freeze the GPU with `ring gfx_0.1.0 timeout` ([ROCm/amdgpu#251](https://github.com/ROCm/amdgpu/issues/251)).
  - Linux `7.3.11+`, Linux `7.4+`, and Linux `7.2` disable `pipe1`. `./crucible doctor` now checks kernel version and reports `PASS gfx-pipe1` or an actionable warning (`#413`).

## v0.57.0 (2026-12-24)

### Mistral 5 Nano lossless DFlash2 (`#364`), Qwen 4 and Flash Next fast paths (`#370`), two-stage thinking-only loop rescue (`#363`), mid-prefill cache checkpoints (`#362`), `GET /v1/identity` (`#359`), recurrent `n > 1` slot forking (`#353`), multi-family reliability fixes (`#351`, `#358`, `#360`, `#365`), and architecture consolidation (`#350`, `#357`, `#366`, `#367`, `#368`, `#369`)

- Added configurable lossless DFlash2 speculative drafting (`--dflash DIR` and opt-in `--dflash-tree`) for Mistral 5 Nano (`libcrucible_nemochonk.so`, `#364`):
  - Supports all four NemoChonk DFlash2 checkpoint layouts (`readout` and `block_readout`, causal and bidirectional block attention, `conv_kernel_size` 2 and 4, BF16 and EXL3 `mul1` `K in {2,3,4,5,6,8}`) with zero tap allocations and unchanged register counts across all `649` stock kernels when `--dflash` is omitted.
  - Combines coalesced tile-major weight packing, cooperative FlashAttention (`BlockAttnBatchKernel`), zero-copy fused `ScreenHead+TopK` (`band64` default), adaptive verify width `M_t`, batched multi-slot drafting (`C=2..8`), persistent HIP Graph replay, hybrid `--lookup`, and isolated KV ring rewind/fork/snapshot caching.
  - On Radeon 8060S (`full-k54`, `performance` profile, 3-round paired A/B/B/A): built-in MTP-3 stays the default and leads coding (`92.5` vs `81.7 tok/s`), tool calls (`101.9` vs `89.5 tok/s`), and multi-stream `C=4` (`159.1` vs `122.1 agg tok/s`); opt-in `tlwu` `band64` linear adaptive reaches `124.0 tok/s` (`+20.8%` vs MTP-3 `102.6 tok/s`) on `k=10` greedy reasoning and `105.7 tok/s` (`+15.6%` vs `91.4 tok/s`) on `-prime` (`k=14`) greedy reasoning.
- Added lossless `-prime` and `--ablate` fast paths for Qwen 4 and Qwen 3.8 Flash Next (`#370`):
  - Added `R=1` `DynK=true` `MoeSgStageKernel` specialization, Qwen 4 FP8 dynamic-`top_k` routing and shared-down combine, deterministic `(ablate, route_k, route_alpha)` `PrefillBatch` bucketing with paged-cut batch spans, safe bulk append merging (`replay == 0`) with tenant-guarded `DFlashExtend`, FP16 `pf_H_` on non-ablated `MtpWarm` passes under both request-mode and process-wide `--ablate`, and widened `-prime` prefill chunk reservations (`12,288` rows on Qwen 4, `8,192` on Flash Next).
  - On Radeon 8060S (`performance` profile, paired A/B/B/A, `0` spills on new and changed kernels and `0` new scratch across `1,686` Qwen 4 and `1,391` Flash Next kernels, `81/81` MoE combine ISA FMA checks clean, `59.6M` exact step logits bit-identical): Qwen 4 EXL3 `4x512` ablated `PrefillBatch` rose `+17.94%` (`2,691.3 -> 3,174.0 tok/s`), `-prime12` `PrefillBatch` rose `+25.66%` (`2,430.3 -> 3,053.8 tok/s`), Qwen 4 EXL3 `-prime12` decode rose `+3.25%` (`69.30 -> 71.55 tok/s`), Qwen 4 FP8 `-prime12` decode rose `+0.70%` (`35.14 -> 35.39 tok/s`), and Flash Next EXL3 `-prime12` decode rose `+1.44%` (`38.77 -> 39.33 tok/s`).
- Added two-stage thinking-only loop rescue and graceful thinking-cap defaults (`#363`):
  - Added `--thinking-loop-guard on|off` (default `on`, disabled under `CRUCIBLE_EXACT=1`, reported in `GET /v1/identity`) with zero GPU kernel changes.
  - Stage 1 adds thinking-only DRY logit suppression (`thinking_dry`) in the shared host sampler and phase protocol (`multiplier = 0.8`, `base = 1.75`, `allowed_length = 8`, `range = 1024`, `penalty_cap = 12.0`) for Flash Next, Qwen 4, Mistral 5 Nano, GLM-5.3, and DeepSeek V4.1, keeping `0.000000` KL on non-repeating steps and turning off when thinking closes.
  - Stage 2 adds a bounded-memory `crucible-server` safety net active only while thinking is open. It triggers on exact cycles of 80 or more tokens or 70 percent or higher 16-gram duplication over 512 thinking tokens, writes `crucible_thinking_loop_guard`, and closes thinking (`reasoning_closed_by: "loop_guard"`) so the model writes its answer.
  - Changed the default of `--thinking-answer-room` from `0` to `auto` (`max(1024, 15% of max_tokens)`). Under `CRUCIBLE_EXACT=1`, an omitted `--thinking-answer-room` resolves to `0`. Explicit `--thinking-answer-room 0` disables answer reservation.
- Added mid-prefill cache checkpoints and Anthropic `cache_control` breakpoints (`#362`, for `#347` and `#349`):
  - Mapped Anthropic `cache_control: {"type": "ephemeral"}` blocks on `POST /v1/messages` (`system`, `tools`, and `messages`) and added opt-in periodic prefill checkpoints (`--prefill-checkpoint-interval N`, default `0`, multiple of `64` up to `1048576`, reported in `GET /v1/identity`) across Mistral 5 Nano, Qwen 4, Flash Next, GLM-5.3-Flash, and DeepSeek-V4.1-Flash.
  - Added shared host planner `engine/runtime/prefill_checkpoints.h`, exact prompt-prefix token verification in `native_tokenizer.rs`, resident LRU promotion via `TouchCheckpointLru`, consolidated orphan off-grid pruning in `kv_spill_policy.h`, and `CRUCIBLE_EXACT=1` / `cache_control: "bypass"` suppression.
- Added `GET /v1/identity` (`object: "crucible.identity"`, `schema_version: 1`) and fixed six scheduler and server bugs (`#359`):
  - Reports version, git commit, host and KFD `gfx` architecture, loaded engine identity, startup load time, sanitized scalar runtime flags, and two-tier checkpoint digests (`weights.manifest_sha256` plus opt-in single-flight `weights.sha256` at mode `0600`) with Host validation, API key auth, and zero path or secret leakage.
  - Fixed NemoChonk `shared_prefix_tokens` admission, unified `thinking_answer_room=1 -> 2` and `shortest_close`, preserved `PdRetry::Staging` across transient open errors, cleared `kv_pool_blocked` and incremented `completion_epoch` with per-candidate `paused_blocks_slot`, preserved user `stop` strings alongside NemoChonk `tool_choice: "none"`, and bounded `enqueue_append` and `serve_held` fallback.
- Added single-prefill recurrent slot forking for `n > 1` requests (`#353`):
  - Serves `n > 1` on OpenAI chat and completion routes by forking free slots from the leader after one shared prompt prefill across the shared batch session and Mistral 5 Nano, preserving arrival order, head-screen parity, prefix cuts, shared image files, and cancel propagation.
- Fixed multi-family engine and runtime bugs (`#351`, `#358`, `#360`, `#365`):
  - Enforced explicit IEEE-754 `fmaf()` in MoE decode combine kernels (`#360`, fixes `#356`, `200/200` bit-identical token parity on Radeon 8060S for `cache=0` vs `cache=4`, `0/28` Qwen 4 and `0/35` Flash Next `MoeSgStageKernel` instantiations with unfused adds, `0` spills).
  - Resolved seven multi-family KV, Engram, prefill, and FP16 NaN bugs (`#358`), enforced `--state-disk-gib` across all sibling identities in the paged KV spill store (`#351`), and stored `image_spans` on `Glm5NextGpuRequest` for GPU prefill checkpoints (`#365`).
- Consolidated CLI, server, FFI, onboarding, and CI architecture (`#346`, `#348`, `#350`, `#352`, `#354`, `#355`, `#357`, `#361`, `#366`, `#367`, `#368`, `#369`):
  - Rewrote `docs/QUICKSTART.md` and polished `./crucible setup`, unified CLI and server family policy across all seven families, decomposed `cli/run`, `cli/zero_config`, and `sched/batch` with typed `SchedFamilyPolicy`, shared the paged KV controller and coordinator across FFI backends, moved model-neutral limits and weight views out of `model/flashnext`, and added `tools/maintainability_ratchet.py`.
  - Unified the 7-plugin release Ninja graph, enabled cross-worktree `sccache` and `zstd` `ccache`, added fail-closed domain-aware PR CI planning, and balanced the eight C++ CI shards.

## v0.56.0 (2026-12-23)

### Meta Muse-Glimmer-1.5-30B bundled plugin and lossless speedups (`#333`, `#341`), live in-place slot append (`#342`), NemoChonk route dump and router bias (`#337`), detector-gated ablation (`#340`), Pixtral BF16 WMMA vision (`#339`), and cold KV page age limits (`#334`, `#338`)

- Added Meta `Muse-Glimmer-1.5-30B` as the seventh bundled plugin (`libcrucible_muse_glimmer.so`, `#333`, closes `#266`) and optimized its `gfx1151` kernels with zero quality loss (`#341`):
  - Supports `EXL3` and `EXL3-SC` checkpoints, linear and opt-in 31-node `--dflash-tree` DFlash2 speculative decoding, ATEM XML tool-call streaming, and full 7-plugin release packaging, Docker, and native self-update verification.
  - Added FrontTile EXL3 weight repacking and 8-wave coalesced decode, Split-K and wide WMMA, Expand-to-FP16 + 64x64 TileProduct prefill (`48.2 TFLOP/s`, `89.6%` of FP16 WMMA peak; `214 GB/s`, `97%` of DRAM bandwidth), fused SwiGLU+PackPanel, GQA-4 Flash-Attention prefill, bounded LRU HIP Graph caches, and geometry-exact UMA `prefill_rows` accounting.
  - On Radeon 8060S (`performance` profile, 3-run paired A/B/B/A on `4.0bpw` EXL3-SC + `6.0bpw` assistant): `C=1` AR rose `9.55 -> 15.05 tok/s` (`1.58x`), `C=1` linear DFlash2 `22.93 -> 41.84` (`1.83x`), `C=1` 31-node tree at `T=1.0` `26.79 -> 45.41` (`1.70x`), `C=4` AR `22.62 -> 57.35` (`2.54x`), `C=4` linear DFlash2 `58.46 -> 93.89` (`1.61x`), cold `2K` prefill `399.21 -> 696.85` (`1.75x`), and `16K` prefill `324.25 -> 586.12 tok/s` (`1.81x`). Verified `CRUCIBLE_EXACT=1` `0` ULP across 7 records, default fast-mode `100%` top-1 match (`KL <= 7.98e-5`), and `159/159` zero-spill kernels.
- Added live in-place slot append when `--thinking-answer-room` closes a capped thought (`#342`):
  - Continues the answer directly on the held engine slot across `crucible-server`, Mistral 5 Nano, Qwen 4, and Flash Next (Tier 2 backends keep `continue_job`), with LIFO preemption hold handling and `CRUCIBLE_ROUTER_BIAS` boundary isolation.
  - On Radeon 8060S at `16K` prompt, latency from the last thought token to the first answer token dropped from `2,786` to `140 ms` (`19.9x`) on a 6,000-token Mistral 5 Nano thought (`506 to 647` to `138 to 141 ms` at 333 tokens), `484 to 516` to `88 to 89 ms` on Qwen 4 (`4.8 s -> 125 ms`, `38.8x` on `-prime`), and `406 to 423` to `141 to 143 ms` on Flash Next (`8.7 s -> 193 ms`, `45.5x` on `-prime`), with byte-identical device kernels.
  - **Numerics note:** In default mode, the answer after a capped thought continues from decode-written KV rows (matching reply-cache reuse) rather than a cold prefill, so greedy tokens can differ slightly from cold prefill. Under `CRUCIBLE_EXACT=1`, Mistral 5 Nano append matches cold prefill bit-for-bit, while Qwen 4 and Flash Next disable live append and keep `continue_job`.
- Added Mistral 5 Nano route dumping, per-phase router bias sidecars, and offline fitting (`#337`):
  - Added `CRUCIBLE_ROUTE_DUMP` (`CRTD v1` binary traces with committed-only speculative buffering), `CRUCIBLE_ROUTER_BIAS` (`57 KB` `crucible.router_bias.1` thinking-phase sidecars with load-time pre-addition, unmodified stock fast kernels, SHA-256 tenant/spill/state-disk isolation, and `646/646` zero-spill kernels), and pure-stdlib `tools/route_bias_fit.py` with super-expert exclusion and firing-rate-matched random controls.
- Added per-token detector-gated runtime ablation (`crucible.ablate.4`) and Inkling-2-Mini post-ShortConv sites (`#340`):
  - Added fail-closed `crucible.ablate.4` detector-gated projection (`if dot(d, y) > t`), 48-visit Inkling-2-Mini post-ShortConv sites (`212/212` zero-spill kernels), pure-stdlib `tools/inkling2_gated_sidecar.py`, and the 50-prompt Mistral 5 Nano MTP receipt (`OpenUncensored@ebe02149` matches stock: `+1.13 pp` paired mean accept, `94.12` vs `94.42 tok/s`).
  - On Inkling-2-Mini (`4,608` neutral positions), detector gating cut exact FP64 harmless KL by `-94.88%` (thinking off) and `-85.61%` (thinking on) against identical-direction ungated ablation while preserving DFlash2 throughput (`81.48` vs `79.92 tok/s`). Kept opt-in via `--ablate`.
- Accelerated Mistral 5 Nano Pixtral vision attention with default-on BF16 WMMA on `gfx1151` (`#339`, closes `#335`):
  - Cut `1288x728` vision encode from `7,410.1 ms` (`136.8 W`) to `2,581.1 ms` (`81.6 W`, `2.87x` faster) and `1540x1540` from `39,388.2 ms` to `7,376.6 ms` (`5.34x` faster) on Radeon 8060S, with `649/649` zero-spill kernels, `+20 KiB` peak GTT, and byte-identical `CRUCIBLE_EXACT=1` output.
- Added cold KV page age limits and pool maintenance guards (`#334`, `#338`, for `#297`):
  - Added `--kv-cold-max-idle-seconds N` (default `0`) across all four paged KV engines so idle contraction can evict cached prefixes unused for `N` seconds and release unused segments in one step when no request is active; both `crucible serve` and engine parsers refuse `N > 0` together with `--kv-idle-shrink-seconds 0`.
  - Enabled idle pool maintenance in `GET /v1/crucible/kv-pool` on Qwen 4 and Flash Next, and marked sessions failed on maintenance exceptions across Qwen 4, Flash Next, GLM, and Mistral 5 Nano.

## v0.55.0 (2026-12-23)

### Restored `-prime` and `--ablate-mode request` fast paths (`#330`), multi-model sidecar setup and short catalog aliases (`#328`), NemoChonk safe landing and opt-in `--tool-call-retry` (`#331`), and hard `v2` evaluation panel (`#329`)

- Removed silent `-prime` and `--ablate-mode request` fallbacks and restored fast paths across Qwen 4, Flash Next, and Mistral 5 Nano (`#330`). Paired A/B/B/A runs on Radeon 8060S (`performance` profile vs `v0.54.0`) passed `27/27` `CRUCIBLE_EXACT=1` bit-equal checks and compiled `3,688` kernels with 0 spills:
  - Kept FP16 `pf_H_` and `PrefillBatch` active for stock requests under `--ablate-mode request`, dispatched `R=1` K4/K6 narrow decode to `MoeQ4Kernel<1,4,8,1>`, and enabled `MoeSgStageKernel` for ablated MLP writes. Stock requests on `--ablate` servers gained `+41.0%` (Qwen 4) and `+43.7%` (Flash Next 4.05) on C=8 512-token bursts, and `+5.0%` (Flash Next 4.05) to `+7.9%` (Qwen 4) on 4K/16K prefill.
  - Raised `-prime` (`k=12`) prefill chunk limits inside the existing shared arena (`0.0 MiB` peak arena growth on stock controls) and added dynamic `top_k` EXL3 prefill MoE kernels. `-prime` 4K/16K prefill gained `+89.0%`/`+83.8%` on Qwen 4 `4.08bpw-hq`, `+99.5%`/`+110.4%` on Flash Next `4.05bpw`, and `+76.4%`/`+87.2%` on Flash Next `3.05bpw`.
  - Restored register-packed fused decode (`FusedRoutePlan`, `w.out`+W1 with `full-k54` sidecar overlap, `WideDecode` `mid` MX-prep, `shared.w1`+W2, `LaunchMixNorm`) on Mistral 5 Nano `-prime`. `m=1` decode gained `+2.1%` to `+3.2%` on `stock` (`99.2%` to `99.6%` of the byte floor), C=1 MTP-3 gained `+1.8%` (`stock`) to `+3.0%` (`full-k54`), and C=4/C=8 wall time gained `+1.1%` to `+2.2%` with 0 parity differences across 42 default cases.
- Extended multi-model onboarding, sidecar setup, startup banners, and short model aliases (`#328`):
  - `./crucible setup --abliterated yes` now supports `nemochonk`, `qwen4`, and `qwen4-5.05` with pinned SHA-256 downloads throttled to `<= 60 MB/s` (`nemochonk` needs no Python environment; off by default).
  - `./crucible setup --nemo-trunk full-k54` downloads the `1.88 GB` `full-k54` trunk, and `crucible serve --trunk DIR` replaces `CRUCIBLE_NEMO_TRUNK` on the command line.
  - HTTP requests accept the loaded family's short catalog alias with any active mode suffix (`nemochonk`, `qwen4-prime`, `flash-next-ablit`; wrong-family aliases return HTTP `404`), and startup prints `Models: ...` beside the address.
- Added NemoChonk safe-landing close sentence, opt-in `--tool-call-retry`, and think-cap stop-token fix (`#331`):
  - Added `--tool-call-retry` (off by default) to retry an initial malformed tool call once under a compiled tool grammar while preserving already-streamed reasoning across Chat Completions, Responses, and Messages for Qwen, Hy4, DeepSeek V4.1, and Mistral 5 Nano.
  - Enabled `--thinking-answer-room` (default `0`) on Mistral 5 Nano with the budget close sentence and `[/THINK]` (or `[/THINK]` alone in tight room), and fixed a continuation bug when a stop token landed exactly on the think cap.
- Added the 700-task hard `v2` evaluation panel to `tools/prime_eval.py` (`353` dev / `347` held-out; 54% code, multi-turn BFCL tools, and IFBench/IFEval instructions plus GPQA Diamond 198 and nine MathArena sets, `#329`). Added `--seeds`, `--concurrency 1..16`, `score --jobs 1..16`, task-clustered bootstrap, exact Wilcoxon tests, and deterministic sandboxed graders.

## v0.54.0 (2026-12-22)

### Lossless short-prompt and copy-span speedups across Mistral 5 Nano (`#323`), Qwen 4 / Flash Next (`#324`), and GLM 5.3 (`#324`), shared DFlash2 tree verification (`#319`), `gfx1150` prefill spill fix (`#318`), and refreshed docs and model tutorials (`#321`, `#322`, `#325`)

- Accelerated Mistral 5 Nano short prompt passes and warm multi-turn KV appends with bit-identical logits (`#323`):
  - Added sparse prompt `W2` skipping exact zero pairs for 1 to 8 routes, a pipelined 8-strip short `W1` kernel for 1 to 16 routes, 64-row short dense panels, and single-launch `full-k54` GDP projections.
  - On Radeon 8060S (`performance` profile, paired A/B/B/A): stock cold prefill rose `+58.9%` at 16 tokens, `+40.3%` at 64, `+11.0%` at 256, and `+5.5%` at 512 (`32K + M` warm appends: `+57.3%`, `+32.8%`, `+9.0%`, `+4.7%`).
  - `full-k54` cold prefill rose `+42.6%` at 16 tokens, `+32.2%` at 64, `+13.8%` at 256, and `+9.0%` at 512 (`32K + M` warm appends: `+36.6%`, `+22.6%`, `+12.3%`, `+8.1%`). `16K`/`32K` prefill stayed within `-0.2%` to `+0.6%`, decode stayed within `+0.01%` to `+0.20%`, peak GTT stayed equal, and `630/630` kernels compiled with 0 spills.
- Added adaptive 16-row solo copy spans for Qwen 4 and Flash Next and pipelined short prefill kernels for GLM 5.3 (`#324`):
  - Solo prompt-lookup copy depth widens adaptively (`7 -> 11 -> 15`, up to 16 verify rows) on consecutive full matches and resets immediately to 7 on any miss, keeping neural MTP/DFlash2 depths and multi-stream packed passes unchanged.
  - On Radeon 8060S (identical token IDs): Qwen 4 `4.08 HQ` file edit rose `+19.5%` (`287.8 -> 343.9 tok/s`), refactor `+19.7%` (`304.7 -> 364.6`), copy `+25.3%` (`301.0 -> 377.3`), and `T=0.7` edit/copy `+19.4%`/`+21.6%`, while code/prose/JSON and 4-session mixes stayed within `-0.1%` to `+0.8%`. Flash Next `3.05` edit/copy rose `+22.9%`/`+27.9%` (`241.3 tok/s` copy).
  - Added pipelined short-group and `K=6` prefill kernels for GLM 5.3 (`240/240` full-logit rows bit-identical across default and exact modes, `266/266` zero-spill kernels), raising cold 128/256-token prefill `+42.3%`/`+51.2%` (`248.4` / `412.4 tok/s`) and warm 256-token append `+48.2%` (`964 -> 651 ms`). Single-stream launches (`streams == 1`) now default to `--prefill 4096` when memory permits (`+8.8%`/`+9.2%` at 4K/16K, `+1.62 GiB` peak GTT).
- Added the shared hardware-aware `DFlash2` and tree-verification subsystem (`engine/runtime/dflash_tree.h`, `dflash_accept.h`, `engine/model/inkling2/gpu_tree.h`, opt-in `--dflash-tree` CLI flag, `#319`). Linear verification stays default on MoE families, `2,453/2,453` kernels compile with 0 spills, and Qwen 4 `.hip_fatbin` stays byte-identical.
- Fixed `gfx1150` (Radeon 890M) MoE prefill VGPR spills (`26 -> 0` spills, `3.11x` to `3.80x` faster prefill on `gfx1150`, zero `gfx1151` codegen diff, `#318`, closes `#316`).
- Refreshed unified `v0.53.0` five-family benchmark receipts and SVG charts (`#321`), added `docs/PRIME.md` and README Prime/abliterated guidance (`#322`), added six per-model quickstart tutorials under `docs/models/` linked from `README.md` (`#325`), added non-blocking `tools/readme/bench_freshness.py` (`#317`), and hardened dead-kernel and pidfile tests (`#320`).

## v0.53.0 (2026-12-22)

### Lossless decode and prefill speedups across DeepSeek V4.1 (`#312`), Mistral 5 Nano (`#309`, `#303`, `#302`), and Inkling 2 Mini (`#310`), Prometheus `/metrics` (`#301`), on-demand KV pool release (`#304`), and external Engram manifests (`#313`)

- Accelerated DeepSeek V4.1 `1214` multi-stream decode and short appends (`#312`):
  - Added wide decode kernels for 7 to 63 rows (EXL3 K=4/5/6, wide F16 Engram projections, and O(n) grouped routed experts up to 6-row buckets). Set the default DSpark confidence threshold to `0.5` and aligned Rust `memory_fit.rs` (`MOE_GROUP_SLOTS = 384`) with C++.
  - On Radeon 8060S (`performance` profile, paired A/B/B/A, 3 runs per arm): DSpark greedy rose `+13.9%` at `C=1` (`32.10 -> 36.55 tok/s`), `+58.1%` at `C=2` (`26.90 -> 42.53`), `+56.6%` at `C=4` (`34.46 -> 53.95`), and `+57.8%` at `C=8` (`36.21 -> 57.14`).
  - DSpark sampled (`T=1.0, top_p=0.95`) rose `+5.1%` at `C=1` and `+42.8%` to `+69.9%` at `C=2..8` (up to `55.02 tok/s`). AR rose `+7.5%` to `+31.5%` at `C=2..8` (`53.28` greedy and `50.79` sampled at `C=8`).
  - Cut short-append latency by `-27.7%` at 8 rows (`125.7 -> 90.9 ms`), `-33.0%` at 16 rows (`194.5 -> 130.3 ms`), `-26.8%` at 32 rows (`285.4 -> 208.9 ms`), and `-13.4%` at 48 rows (`354.8 -> 307.2 ms`). Cold `16K` prefill stayed equal (`13,361 -> 13,359 ms`). Verified `16/16` exact-mode cases bitwise equal, `384/384` `C=1` AR rows bitwise equal, and `281/281` zero-spill kernels.
- Accelerated Mistral 5 Nano decode and opt-in wide prefill (`#309`, `#303`, `#302`):
  - Reordered routed expert `W2` in place at load and skipped exact `0.0f` ReLU-squared activations (`#309`). This keeps `CRUCIBLE_EXACT=1` identical, gives equal peak GTT, `589/589` zero-spill kernels, `17`-digit equal KLD, and identical digests in every cell.
  - On `full-k54` (5+5 paired runs): greedy decode rose `+12.7%` at `C=1` (`83.9 -> 94.5 tok/s`), `+21.5%` at `C=4` (`156.0 -> 189.5`), and `+26.8%` at `C=8` (`171.2 -> 217.1`), with sampled decode up `+12.8%`, `+20.8%`, and `+26.3%`.
  - On `stock` (4+4 runs): greedy decode rose `+14.1%` at `C=1` (`90.5 -> 103.3`), `+22.8%` at `C=4` (`157.8 -> 193.9`), and `+27.1%` at `C=8` (`169.2 -> 215.0`). Cold `16K`/`32K` prefill shifted `-1.0%`/`-1.1%` on `full-k54` and `-0.8%`/`-0.9%` on `stock`.
  - Degraded `C=6..8` MTP depth cleanly inside the 32-row packed cap via `BatchProposeDepth` (`#303`, `+2.6%` to `+5.3%` at `C=6..8` 512 tokens, `+4.0%` at `C=8` 4K).
  - Added opt-in `-DNEMOCHONK_WIDE_PREFILL=ON` (`8,192`-row prefill workspace, default `OFF`, `#302`). Verified on Radeon 8060S with `589/589` zero-spill kernels, bitwise `KL = 0` parity at `16K` on `full-k54` and `stock`, `+5.03%` at `16K` (`2,490.13 -> 2,615.50 tok/s`), and `+4.84%` at `32K` (`2,441.95 -> 2,560.06 tok/s`) for `+960.0 MiB` peak GTT.
- Accelerated Inkling 2 Mini attention and halved target KV memory bit-exact (`#310`):
  - Stored BF16-rounded target K and V as 16-bit BF16 and used constant `+0.0` residual operands in split attention. Every WMMA instruction stays in order (`54/54` WMMA ops preserved, split LDS `56,064 -> 29,856 B`, `195/195` zero-spill kernels).
  - Verified `741,815,064` live full-model logits (`0` mismatches, `0` ULP) across depths `4,096` to `65,530` in default and `CRUCIBLE_EXACT=1` modes.
  - On Radeon 8060S paired A/B/B/A (identical tokens): AR `C=1` rose `+5.9%` (`4K`), `+12.8%` (`32K`), and `+20.3%` (`64K`, `19.72 -> 23.72 tok/s`). AR `C=4` rose `+26.6%` (`4K`, `86.78 tok/s`) and `+65.6%` (`32K`, `25.11 -> 41.44 tok/s`).
  - `--dflash` `C=1` rose `+3.2%` (`4K`), `+29.5%` (`16K`), `+53.7%` (`32K`, `31.38 -> 48.28 tok/s`; `+55.8%` reversed), and `+9.2%` (`64K`). Cold prefill rose `+1.5%` (`16K`) and `+1.7%` (`32K`).
  - Reduced peak GTT for 4 streams at `66,560` context with DFlash2 from `36.891` to `27.486 GB` (`-8.76 GiB` saved). A 96 GB host now defaults to `4 x 256K` (was `3`) and admits `1 x 1M`.
- Added live decode progress logging and a Prometheus `GET /metrics` endpoint (`#301`).
- Added `POST /v1/crucible/kv-pool/release` for on-demand release of idle KV pool segments across Qwen 4, Qwen 3.8 Flash-Next, GLM 5.3, DeepSeek V4.1, and Mistral 5 Nano (`#304`, part of `#297`), with 30-second timeout cancellation, an 8-waiter cap, and active-page relocation.
- Added `external_engram.json` manifest validation and `256 GiB` `external_engram/` pull limits for DeepSeek V4.1 packs (`#313`, refs `#287`), and made the `doctor` NVMe read-rate test clock-deterministic (`#311`).

## v0.52.0 (2026-12-22)

### Multi-model `install.sh`, `./crucible setup`, and `crucible api-key` (`#305`), `-prime` routing and multi-turn reply reuse (`#289`, `#295`), `triggered_suffix` verdict grammar (`#290`), all-family tool-call hardening (`#293`, `#296`, `#306`), Mistral 5 Nano prefill speedups (`#286`, `#291`, `#292`), DeepSeek V4.1 exact prefill and decode (`#300`), and PD/memory fixes (`#238`, `#288`, `#294`)

- Redesigned `install.sh` and `./crucible setup` for multi-model Strix Halo hosts and added standalone `crucible api-key` (`#305`):
  - Default `install.sh` installs the runtime and binary, checks host readiness, and lists models that fit without downloading a model. Model downloads run only with `--model`, `--setup`, or `--pack`.
  - Lowered the minimum host memory floor to `56 GiB` (64 GB Strix Halo hosts), added RAM-class guidance for 64 GB, 96 GB, and 128 GB machines, put `nemochonk` first on 96/128 GB and `qwen4` first on 64 GB, switched downloads to native `crucible pull` (`.venv` only for `--ngram16` or `--abliterated`), and scoped Flash-Next flags, environment variables, and YaRN checks strictly to Flash-Next.
  - Added `crucible api-key` (Rust and `./crucible` parity) to create, verify, or rotate `$XDG_CONFIG_HOME/crucible/api-key` (or `--path PATH`) with `0600` file permissions, `0700` default directory permissions, `O_NOFOLLOW` + `openat` traversal, and zero secret echo.
- Renamed the advertised `-canon` model suffix to `-prime`, enabled `nemochonk-prime`, and added multi-turn routed reply reuse (`#289`, `#295`):
  - Advertises `-prime` on `qwen4` (`k=12`, `alpha_norm=true`, locked phase sampling), `flashnext` (`k=12`, `alpha_norm=true`), and `nemochonk` (`k=14`, `alpha_norm=false`, native `k=10` prefill), while silently routing legacy `-canon*` aliases.
  - Reuses routed `-prime` reply KV across turns with `pause_id` resume disambiguation, history-ranked disk reads, and generated `[THINK]` restart lookup. At `35,000` prompt and `1,000` reply tokens, mean TTFT dropped from `716.0 ms` (native `k=10` reread on another route) to `106.5 ms` (`6.7x` faster) in paired binary runs (`48/48` KLD top-1 exact matches; max turn mean KL `0.0006311`).
- Added the `triggered_suffix` verdict grammar constraint (`#290`, issue `#283`):
  - Constrains a short verdict suffix only after a trigger sequence appears, verified across `28,010,832` real-token checks with zero false locks.
- Hardened tool-call parsing, stop-string boundaries, and Open WebUI/client wire compatibility across all seven model families (`#293`, `#296`, `#306`):
  - Returns malformed native Mistral 5 Nano and Inkling 2 tool calls as HTTP `200` `tool_call_fallback` with streaming and non-streaming parity across Chat, Responses, and Messages (`#293`).
  - Recovers common unconstrained tag drift across `Checkpoint`, `Qwen 4`, `GLM 5.3`, `Hy4`, `DeepSeek V4.1`, `NemoChonk`, and `Inkling 2` while keeping fenced examples, line-start prose examples, and non-turn-ending spelled DSML blocks as plain text with zero partial call deltas (`#296`, `#306`).
  - Replaced quadratic scans in marked and spelled DSML, Hy4, and Checkpoint/Qwen 4 parsers with linear-time `SpelledScan` and `MAX_CALLS` example caps, stopped native JSON stop-string filtering from deleting valid Mistral/Inkling calls across call boundaries, and normalized explicit `null` optional client fields across Chat, Responses, and Messages. Verified live across real checkpoints (`0` failures) and `2,030` Rust tests (`PROPTEST_CASES=1024`).
- Accelerated Mistral 5 Nano prefill on Radeon 8060S (`#286`, `#291`, `#292`):
  - Added FP16 WMMA DSA index scoring and FP8 gather attention with zero register spills (`#286`: `128K` prefill `+25.2%`, `256K` prefill `+37.8%`).
  - Improved stock prefill with `PackedW1` row-peak shuffle reduction and stacked QKV prompt product plus a `--prefill` KLD suite (`#291`: `+1.31%` at `16K`, `+1.28%` at `32K`, `+1.21%` at `128K`, `578/578` zero-spill kernels).
  - Added exact dense WMMA panels for `full-k54` prefill (`#292`: vs `#286`, `16K` `+22.82%` to `2,522.6 tok/s`, `35K` `+22.21%` to `2,405.6 tok/s`, `35K + 2,125` TTFT `-12.86%` to `1,094.3 ms`; vs `#291`, `128K` `+20.6%` to `2,242 tok/s`; `28/28` `full-k54` cache digests and `18/18` KLD exact match; `589/589` zero-spill kernels).
- Accelerated DeepSeek V4.1 `1214` exact prefill and decode (`#300`):
  - Reuses weights and sparse keys in `CRUCIBLE_EXACT=1` mode (`256`-token exact prefill `23.81 -> 64.17 tok/s`, `2.70x`; exact DSpark decode `22.88 -> 26.53 tok/s`, `+16.02%`; `16K` exact TTFT `858.53 -> 370.04 s`; `99,287,040` full-model FP32 logits bit-exact; `254/254` zero-spill kernels; default mode machine code unchanged).
- Fixed memory accounting and Prefill/Decode (`PD`) transfer reliability (`#238`, `#288`, `#294`):
  - Credited the `GPUReclaim` page pool during startup memory fits, bounded by unaccounted memory (`#238`, closes `#232`).
  - Added paged KV `BaseLookup` caching and `#180` PD follow-up cleanups (`#288`, closes `#185`).
  - Fixed a `Receiver::Loop` base refcount race by releasing loop-local snapshot refs before the wire ACK (`#294`, verified across `5/5` ASan/UBSan runs).

## v0.51.6 (2026-12-21)

### Default-on Mistral 5 Nano direct reply reuse (`#282`), Qwen 4 `C=5..8` DFlash2 scaling and paged shared-prefix reuse (`#281`), and local Mistral 5 Nano `full-k54` EXL3 trunk tools (`#280`)

- Enabled direct committed decode state reuse (`CRUCIBLE_NEMO_REUSE_REPLY=1`) by default on Mistral 5 Nano packed GPU builds (`#282`, closes `#268`):
  - Eliminates Turn 1 `FinishTail` rebase stalls and the 512-token multi-slot reply truncation cap. On `--streams 8` live Radeon 8060S smoke, default mode reused `767/768` reply tokens (`2,124` cached on a `1,357`-token Turn 1 prompt); `CRUCIBLE_NEMO_REUSE_REPLY=0` rolls back cleanly to `512` (`1,869` cached); invalid values fail closed before weight load (`CRUCIBLE_E_CONFIG`, exit status 2).
  - Skips allocating per-slot 32 MiB prompt rebase banks (`256 MiB` saved at `--streams 8`, `512 MiB` at `--streams 16`), canonicalizes decoded pages live, and enables periodic 512-token `.gdp` spill checkpoints under `--state-dir` with isolated `|reply=decode` spill identity.
  - Verified on a 12-turn, `36,545`-token Radeon 8060S evaluation (`18,432` sampled `T=0.7` MTP-3 tokens, `80` probed positions at Turns 1, 3, 6, 9, and 12): mean top-20+tail KL vs `CRUCIBLE_EXACT=1` measured `0.044034` (`JS 0.007121`, `69/80 = 86.25%` Top-1) against `0.042658` (`JS 0.007147`, `66/80 = 82.50%` Top-1) for cold prefill, with flat `COLD || REUSE` divergence (`0.0268 -> 0.0240`) and zero compounding drift.
  - `CRUCIBLE_EXACT=1` ignores `CRUCIBLE_NEMO_REUSE_REPLY` and reuses exact decode state directly. Removed the superseded compile-time `NEMOCHONK_REUSE_REPLY` CMake option. Verified `574/574` zero-spill kernels on ROCm 10.2 `gfx1151`.
- Scaled Qwen 4 automatic packed verify spans at `C=5..8` and enabled 64-token paged shared-prefix reuse (`#281`, closes `#256`):
  - Scaled automatic `PackedPassRowCap` on `QWEN4_MODEL_TARGET` to `min(32, decoders * 4)` (`16/20/24/28/32` for `C=4..8`, `32` for `C=9..16`) with `BatchSession::PackedCap`, `WarmPlans`, and Rust scheduler `pass_row_cap_for_arch` telemetry.
  - Enabled 64-token paged shared-prefix admission (`256`-token floor) for paged-KV Qwen 4 and Flash-Next even when `--conversation-cache-mib 0`, added `PagedPrefillCut` (`>= 1024` pre-tail, `>= 256` shared, `> 8`-row bulk tail guard with 1-page step-back, image-span straddle guard, disabled under `CRUCIBLE_EXACT=1`), and excluded active prefix producers from `prefill_batch`.
  - Verified on paired `A/B/B/A` Radeon 8060S runs (`v0.51.5` vs `#281`, `1,658` Qwen 4 and `1,384` Flash-Next zero-spill kernels): Short Code `C=6` rose `+24.6%` (`248.5 -> 309.6 tok/s` mean, `346.6 tok/s` final), Short Code `C=8` rose `+23.6%`, Short Prose `T=1.0` `C=8` stayed flat (`-0.2%`), Cold 30K Shared-Prefix `C=8` wave wall dropped `-47.0%` (`37.95 s -> 20.13 s`, `1.89x`) with sum decode `+67.3%` (`163.3 -> 273.1 tok/s`), and Warm 30K follow-up cached `29,888/29,931` (`99.86%`) in `0.093 s` (`4.2x` faster TTFT). `CRUCIBLE_EXACT=1` stayed bitwise identical on `C=8`, `260`-token `C=1 == C=2`, and 30K `auto == bypass`.
- Added opt-in local `full-k54` EXL3 trunk encoder tools and prebuilt sidecar download docs for Mistral 5 Nano (`#280`, closes `#261`):
  - Adds opt-in CMake targets `nemochonk_trunk_capture`, `nemochonk_trunk_encode`, and `nemochonk_trunk_pack` plus `tools/nemochonk_trunk_windows.py` and download instructions for the prebuilt `1.88 GB` `full-k54` sidecar (`CRUCIBLE_NEMO_TRUNK`).

## v0.51.5 (2026-12-21)

### Mistral 5 Nano layer-interleaved prefill (`#276`), long-context DSA speedup (`#274`), multi-slot solo Tree MTP (`#273`), masked unaligned WMMA prefill (`#272`), native-prefill routing (`#265`, `#271`), scheduler fairness (`#269`), FrontPrefill 32-bit guard (`#275`), and runtime `CRUCIBLE_NEMO_REUSE_REPLY` (`#277`)

- Interleaved decode passes at layer boundaries inside 2048-row Mistral 5 Nano prefill (`#276`, closes `#264`):
  - Verified on AMD Radeon 8060S (`gfx1151`, ROCm 10.2) with `563` zero-spill kernels and `100%` bitwise token parity. Interrupted `4,805`-token prefill with active decoders showed `0.00000000` max top-5 logprob delta.
  - On 2-rep paired `A/B/B/A`, `Wave8` (8 simultaneous cold 2K prompts) cut median TTFT from `7.354` to `6.217 s` (`-15.46%`) and last TTFT from `13.195` to `11.169 s` (`-15.35%`). Max decode gap dropped from `340.9` to `215.6 ms` (`-36.76%`), p99 gap dropped from `335.9` to `203.0 ms` (`-39.57%`), and aggregate decode rose from `32.97` to `38.12 tok/s` (`+15.61%`).
  - On `Mixed8K` (2 active decoders plus an 8K cold prefill), 8K TTFT dropped from `6.620` to `5.288 s` (`-20.12%`). Decoder max gap dropped from `334.0` to `153.6 ms` (`-54.02%`), p95 gap dropped from `322.0` to `135.7 ms` (`-57.85%`), and decoder rate rose from `18.68` to `22.82 tok/s` (`+22.18%`).
  - Solo 2K TTFT moved from `0.992` to `0.972 s` (`-1.98%`). Solo decode stayed flat at `73.93` vs `74.15 tok/s` (`-0.30%`).
- Streamed windowed DSA selection and parallelized decode radix selection on Mistral 5 Nano (`#274`, closes `#262`):
  - Verified on Radeon 8060S (`gfx1151`, ROCm 10.2) with `kernel_dsa`, `nemochonk_dsa_gpu` through `1M` capacity, zero register spills, and `100%` bitwise token parity (`MTP-5 == AR`) across `32K` to `495K`.
  - `+4,096` continuation prefill (3-rep median) dropped at `32K` (`2.1573` to `2.1347 s`, `-1.05%`) and `131K` (`2.9404` to `2.8283 s`, `-3.81%`). At `262K` it dropped from `4.2289` to `3.6470 s` (`-13.76%`), and at `495K` from `7.0905` to `5.1283 s` (`-27.67%`).
  - Single-user AR decode rose at `32K` (`51.13` to `52.49 tok/s`, `+2.67%`) and `131K` (`44.54` to `50.86 tok/s`, `+14.18%`). At `262K`, AR rose from `38.55` to `48.61 tok/s` (`+26.08%`) and MTP-5 rose from `55.26` to `70.45 tok/s` (`+27.49%`). At `495K`, AR rose from `30.72` to `46.03 tok/s` (`+49.87%`) and MTP-5 rose from `41.22` to `61.22 tok/s` (`+48.50%`).
- Enabled single-slot decode and two-branch Tree MTP (up to depth 5) when one decoder is active on a multi-slot Mistral 5 Nano server (`#273`, closes `#270`):
  - Tracked per-slot draft priors across solo decoding, peer prefills, and `1 -> 2 -> 1` transitions with zero register spills and `100%` bitwise token parity.
  - On paired `A/B/B/A` (`--streams 8`, 1 active user, 2,048 cold prompt), `spec=3, T=0` rose from `73.95` to `83.27 tok/s` (`+12.60%`) and `spec=5, T=0` rose from `73.94` to `83.87 tok/s` (`+13.42%`). Sampled decode rose at `spec=3, T=1` (`69.70` to `73.94 tok/s`, `+6.09%`) and `spec=5, T=1` (`69.62` to `74.01 tok/s`, `+6.30%`).
- Kept unaligned Mistral 5 Nano cold prefill lengths on masked WMMA panels (`#272`, closes `#263`):
  - Padded only the transposed activation scratch, masked final stores, and split prompt passes only at state boundaries. Verified `534/534` zero-spill kernels and `304/304` randomized cold and checkpoint-resume runs at `100%` bitwise token parity.
  - On paired `A/B/B/A` cold prefill, latency dropped `-20.29%` at `511` tokens (`1,313 -> 1,647 tok/s`) and `-19.07%` at `1,984` (`1,997 -> 2,467 tok/s`). Latency also dropped `-19.51%` at `2,047` (`2,023 -> 2,514 tok/s`) and `-2.73%` at `16,329` (`2,463 -> 2,532 tok/s`). Aligned widths stayed flat (`-0.06%` to `+0.16%`).
- Kept fresh Mistral 5 Nano prompt prefill at native width (`10`) across thinking routes and shared prefix staging, slot keys, and short-prompt batching (`#265`, `#271`):
  - Negotiated `think_moe_start` on continuations and LIFO resumes while keeping replayed reasoning and decode suffixes isolated.
- Prevented progressing long prompts from flipping overdue and starving shorter cached follow-ups (`#269`, closes `#267`):
  - Evaluated starvation with `total_wait >= budget(initial_remaining) || since_progress >= budget(remaining)` and restricted non-prefill aging credit to the active prefill owner.
- Guarded 32-bit weight and activation raw-buffer extents in `lin_fused::Launch` `FrontPrefill` (`#275`):
  - Added divide-first extent checks and negative regression tests (`175/175` zero-spill kernels, live `exl3_fronttile_k5_gpu_test` pass).
- Added opt-in runtime `CRUCIBLE_NEMO_REUSE_REPLY` (`0|1`, default `off`, `kNumerics`) switch for Mistral 5 Nano multi-turn decode state reuse (`#277`, refs `#268`):
  - Preserves `-DNEMOCHONK_REUSE_REPLY=ON` forced builds, keeps a separate spill identity, and keeps exact mode on its unmodified path under `CRUCIBLE_EXACT=1`. Raised `SWITCH_CEILING` from `68` to `69`.

## v0.51.4 (2026-12-20)

### Mistral 5 Nano FrontTile EXL3 trunk (`#258`) and Wave32 Huffman exact trunk (`#254`), five-family kernel speedups (`#243`-`#246`, `#248`-`#251`), KV churn retention (`#253`), opt-in defaults (`#247`), and runtime hardening (`#229`, `#230`, `#234`-`#237`, `#239`-`#242`, `#252`, `#257`)

- Added opt-in calibrated EXL3 `full-k54` trunk support (`CRUCIBLE_NEMO_TRUNK`) and fused `FrontTile` decode and prefill kernels for Mistral 5 Nano (`#258`):
  - Added coalesced `LoadB128`, wave-private LDS, two-stage weight prefetch, single-launch `GDP input` (`K5455`), fused dense `W1` MXFP8 activation (`StoreActivated`), two horizontal `R=1` projection pairs (`GDP input + logits/shortcut` and `shared.w2 + routed.up`), side-stream overlap, 4-fragment `FrontPrefill` (`-41.4%` to `-58.6%` isolated trunk prefill time at `R=96..512`), and fail-closed provenance checks with 4-thread parallel SHA-256 verification and spill-identity isolation (`534/534` zero-spill kernels, `-318 MB` resident weights).
  - On Radeon 8060S (`gfx1151`, ROCm 10.2), paired `A/B/B/A` `full-k54` decode reached `53.149` vs `52.432 tok/s` stock (`+1.37%`, `5/5` paired wins) at `spec=0`, `84.744` vs `81.699 tok/s` (`+3.73%`, `5/5` paired wins, `109/163` vs `107/169` drafts) at `spec=3`, and `285.550` vs `274.588 tok/s` (`+3.99%`) at `R=8`, with bit-exact rollback and multi-slot batch parity.
  - On pinned disjoint `12,288`-token dual-oracle evaluation (`wt2_4k` WikiText-2 test plus `ood_8k` HumanEval/MBPP, MATH-500, and GSM8K, zero 32-token overlap with fixtures or calibration), `full-k54` reduced combined KLD from `0.017536` to `0.012758 nats` (`-27.25%`) against exact MXFP8 and from `0.018785` to `0.014065 nats` (`-25.13%`) against raw BF16, including `-25.16%` past the `2,048`-token DSA boundary (`0.014533` vs `0.019419 nats`).
- Compressed the remaining exact BF16 Mistral 5 Nano trunk projections with Wave32 Huffman coding (`#254`):
  - Saved `208.23 MB` (`-30.04%`, `693.07` to `484.84 MB`; `204.18 MB` target bytes) of exact resident trunk weights at `0` ULP across `25.17M` logits with identical SHA-256 and faster end-to-end exact rollback wall time (`30.185 s` vs `30.414 s`).
- Landed zero-spill kernel speedups across all five MoE families (`#243`-`#246`, `#248`-`#251`) and tightened GLM-5.3 rollback bounds (`#257`):
  - **Qwen 4 and Flash-Next (`#249`, `#250`, `#251`):** Merged `>196K` QSA block selections (`-31.9%` to `-32.3%` at `205K-254K`) and fixed the Flash-Next `HalfQ` spill, added quad-packed `DFlashPacked<4>` and `DFlashCommitPacked` for `C=8` Qwen 4 alongside contiguous one-segment FP16 KV views for Qwen 4 paged prefill, and shared QSA page lookups across K/V blocks.
  - **GLM-5.3 (`#248`, `#257`):** Kept sparse prefill batched through `256K` keys (`2.07x-2.18x` faster at `65K-262K`) and restricted all six kpool rollback paths and Rust fit sizing to mutable blocks (`[floor(P/K) .. floor(min(P+D, max_ctx-1)/K)]`) so rollback never rewrites finalized shared KV pages.
  - **DeepSeek-V4.1 (`#246`):** Reused paged key addresses and skipped masked tiles (`+10.60%` at `65K`).
  - **Mistral 5 Nano (`#243`, `#244`, `#245`):** Grouped variable-width routed experts while keeping `FuseDecode` active through `16` rows, shared KV rows and packed index windows across long batches (`+3.76%` at `128K`), and skipped unused lookup indexing.
- Retained shared prefixes and restored spilled sessions reliably under multi-slot KV churn (`#253`, closes `#165`):
  - Scoped shared-frontier protection on session saves and `MakeRoom` reads while letting unrelated shared prefixes spill cleanly under pressure, staged oversized disk restores within host reserve, and preserved slot ownership across delayed releases.
- Made startup update checks, NVMe thermal gating, cache idle expiry, and thinking answer room opt-in while keeping the `300 GiB/day` SSD write cap active by default (`#247`), and added the dual-oracle long-KLD and `C=8` pre-release GPU gate (`#252`).
- Hardened server, scheduler, vision, CLI, chat framing, and C++ disk/PD/sampling paths with `150+` new property-test suites and targeted fixes (`#228`-`#231`, `#234`-`#237`, `#239`-`#242`):
  - Treated unrequested Mistral 5 Nano tool tokens as content and forbade them under `tool_choice: none` (`#235`, closes `#233`), restored tenant-isolated RAM and SSD prefix caching for `think_moe_top_k` (`#234`), hardened UMA cgroup/DRM limits and `--dflash` phase symmetry (`#236`), and hardened API streaming, surrogate JSON, scheduler pause/resume, vision grids, RPC framing, and C++ disk spill admission.

## v0.51.3 (2026-12-20)

### Paged QSA prefill parity (`#222`), backing-device NVMe thermal scoping (`#225`), DeepSeek-V4.1 cache speedups (`#217`), and hardening & tooling (`#215`, `#218`, `#219`, `#220`, `#224`)

- Restored SGPR score selection and staged union attention on paged QSA prefill for Qwen 4 and Qwen 3.8 Flash-Next (`#222`, closes `#216`):
  - Eliminated the default paged-KV fallback into `QsaUnionFlashKernel` and per-element score loads by templating `QsaUnionStageKernel` and `QsaUnionStage8Kernel` over paged tables and restoring `QsaPrefillSgprScoreKernel` for paged QSA slots (`4,469,760/4,469,760` FP32 logit words exact, `0.000000 nats` KLD, zero register spills across `1,379` Flash-Next and `1,653` Qwen 4 kernels).
  - Paired Radeon 8060S cold prefill rose from `2,009` to `2,278 tok/s` (`+13.36%`, `100.54%` of flat) at 30K and `1,687` to `2,121 tok/s` (`+25.77%`, `101.50%` of flat) at 120K on Flash-Next, and from `3,750` to `4,459 tok/s` (`+18.90%`, `101.30%` of flat) at 30K and `2,960` to `3,918 tok/s` (`+32.37%`, `99.14%` of flat) at 120K on Qwen 4 35B.
- Scoped the KV-spill NVMe thermal gate to the storage device backing `--state-dir` (`#225`, closes `#221`):
  - Resolved `kv_pages_v1` at startup across ext4, XFS, single- and multi-device Btrfs, dm/LUKS/LVM, mdraid, NVMe multipath, overlayfs `upperdir`, and OpenZFS (`posix_spawn` with bounded timeout) across all four paged KV controllers (`qwen4`/`flashnext`, `nemochonk`, `glm5next`, `deepseekv41`).
  - Read only the backing NVMe controller(s), skipped thermal polling on confirmed non-NVMe storage (`tmpfs`, NFS, SATA/virtio), preserved host-wide scanning when container topology is hidden, preserved single-sensor (`Composite`-only) NVMe support, and latched `Sensor 2` controllers so missing or mutated labels remain fail-closed (`+inf`).
- Reduced DeepSeek-V4.1 startup, expert-cache miss, and checkpoint overhead (`#217`):
  - Collapsed the double startup source-shard fingerprint hash to a single pass at native admission, parallelized staged miss SHA-256 verification (`1,021.6` to `510.1 ms`), and replaced full-prefix off-grid checkpoint token storage and linear prefix comparison with `O(1)` canonical page keys and trailing suffixes (`10,153` to `35 ns` at 131K tokens, `528` to `3.8 KiB`).
- Hardened Mistral 5 Nano, GLM-5.3, and Qwen 4 runtime checks (`#215`):
  - Guarded resumed `[/INST]` and `[/TOOL_RESULTS]` delimiters inside thinking, fixed `tests/nemochonk/parity.cc` (`1,361,184` values max error `1.19e-7`), added GLM-5.3 `--kv-min-segments` auto-fit step-down and unconditional `--serial` paged-KV checks, and bounded Qwen 4 PLE implicit cache against `explicit_uma_reserve_mib`.
- Added Apache-2.0 evaluation, performance-canary, and MTP distillation tooling (`#218`, `#219`, `#220`, `#224`):
  - Added `tools/prime_eval.py` (`200` audited dev/held-out tasks across AIME 2025/2026, LiveCodeBench v6, GPQA Physics, and BFCL v3), `tools/release_perf_canary.py` (5-family 30K/120K/256K cold prefill, `C=1`/`C=4` decode, and zero-spill gate), and `tools/colab/` Mistral 5 Nano MTP trace capture and draft-overlay distillation for H100 (SM90), Blackwell (SM100/SM103/SM120), Ada (SM89), and A100 80 GB (SM80).

## v0.51.2 (2026-12-20)

### Cold KV prefix retention across idle pauses (`#209`), shared QSA KV pool UMA admission (`#212`), and Mistral 5 Nano routed thinking MTP & phase sampling (`#211`)

- Fixed idle KV-pool contraction evicting resident cold cached prefixes under normal host headroom (`#209`, closes `#207`):
  - Counted `active_unique_pages + cold_cached_pages` in `WithinIdleShrinkCap()` and `TouchHighUsageIfNeeded()` across all four paged KV controllers (`nemochonk`, `qwen4`/`flashnext`, `glm5next`, `deepseekv41`), and retired idle tail segments only when `TailSegmentColdPages() == 0` and relocating active pages requires zero cold evictions in lower segments while keeping immediate host-pressure contraction active.
  - Exposed `--kv-idle-shrink-seconds <SECONDS>` (default `45`, `0` disables idle contraction while preserving host-pressure contraction) and `--kv-min-segments <N>` (`0..=256`, `0` = auto) on `crucible serve`, plus `stats.idle_shrink_evicted_pages`, `stats.pressure_shrink_evicted_pages`, and 30-second rate-limited stderr shrink-eviction logs.
- Fixed startup UMA admission for paged-pool Qwen4 (MoE and Dense) and Qwen3.8-Flash-Next layouts (`#212`, closes `#210`):
  - Budgeted one shared paged QSA KV pool (`max(ceil(ctx / 16384), kv_min_segments)` segments) plus per-slot fixed state instead of multiplying full static `serve_slot_bytes(ctx)` by `streams`, dropping co-located Qwen4-35B (`--ctx 524288 --streams 3 --vision`, `CRUCIBLE_PLE_HOST=1`) from `73.9 GiB` to `53.3 GiB` while retaining static per-slot accounting for `--serial`, fixed short slots, and `CRUCIBLE_LOOP_ADAPTER`.
  - Applied the PLE cache margin before checking the final layout and itemized weights, KV budget, state/scratch, cache, and reserve in UMA refusal messages across Qwen4, Flash-Next, and NemoChonk.
- Enabled routed thinking MTP/lookup speculation and phase sampling (`output_sampling` and `tool_sampling`) on Mistral 5 Nano (`#211`):
  - Verified 1-slot MTP trees, multi-slot MTP batches, and lookup windows under non-native `think_moe_top_k` (`k != 10`), stopping speculative acceptance at route or active-sampling phase boundaries for bit-exact parity (`4,148/4,148` live speculative IDs matched; paired Radeon 8060S `k=12` thinking throughput rose from `50.54` to `77.25 tok/s` `+52.8%` at `T=0` MTP-3, `50.58` to `78.70 tok/s` `+55.6%` at `T=0` MTP-5, `50.50` to `71.88 tok/s` `+42.3%` at `T=1` MTP-3, and `50.47` to `70.54 tok/s` `+39.8%` at `T=1` MTP-5).
  - Advertised `output_sampling`, `tool_sampling`, and `tool_match_len` on Mistral 5 Nano with per-phase GPU `SetRace` screening, direct-answer/tool handling without `[THINK]`, and LIFO pause/resume tool-delimiter restoration.

## v0.51.1 (2026-12-20)

### Paged KV restart persistence & shutdown flush (`#205`), O(P) linear-time spilled prefix reload (`#203`), contended NemoChonk prefill decode bursts (`#204`), and NemoChonk `think_moe_top_k` (`#198`)

- Fixed paged KV restart persistence, clean-shutdown flushing, and spill-drop telemetry (`#205`, closes `#199`, `#200`, `#201`):
  - Persisted page-aligned 64-token GDP/KDA (`.gdp`) checkpoints before partial prompt tails (Mistral 5 Nano and GLM-5.3) and every 512 decode tokens on Mistral 5 Nano, isolated auxiliary spill queues (`256 MiB` / `512 MiB` separate budget with retry), and skipped disk reads (`PlanSpilledPrefix`, `0` pages read, `6.3 ms`, `restore_miss reason=no_checkpoint`) when no checkpoint file exists on disk.
  - Added bounded clean-shutdown cold-page flushing (`<= 1,024` pages in batches of `16`, `2 s` batch-add cap) and aligned `kv_pages_v1` directory validation across C++ and Python `state_root` checks.
  - Added `dropped_thermal`, `dropped_write_cap`, `dropped_queue_full`, and `dropped_rate_limited` counters to `spill` in `GET /v1/crucible/kv-pool` across all four paged KV controllers, with a 30-second rate-limited stderr drop summary.
- Made spilled prefix reload incremental in linear O(P) time (`#203` by `@zyf0717`):
  - Added `ReloadColdPageAfter` to extend the active radix tree node directly instead of rescanning from root per page (`2.59 s` to `5.27 ms` at 128K tokens, `10.40 s` to `10.63 ms` at 256K tokens).
- Fixed contended prefill decode stalls on Mistral 5 Nano (`#204`, closes `#202`):
  - Bounded single short-decoder bursts (`<= 32` steps or `<= 750 ms` for `1..=512` remaining tokens) during contended prefill and added `chunk_rows` to `crucible_prefill` progress events (paired 8060S runs: short decode `40.34 s` to `6.36 s`, `-84.2%`; short p95 ITL `400.08` to `26.60 ms`; long 79.7K TTFT `52.91` to `45.43 s`, `-14.1%`).
- Added per-request `think_moe_top_k` and `think_moe_alpha_norm` support to Mistral 5 Nano (`#198`), bringing dynamic thinking-phase MoE top-k routing to all six model families (`0.0000` nats stock KLD, bit-exact stock path).

## v0.51.0 (2026-12-19)

### DeepSeek-V4.1 unified dynamic GPU KV pool (`#189`), Mistral 5 Nano `--draft-overlay` (`#177`), opt-in `--log-prefix-cache` (`#195`), native PD unified KV (`#180`), and KV pool hardening (`#193`)

- Completed unified dynamic shared GPU KV pooling across all five model families with DeepSeek-V4.1 Phase 3D (`#189`, `#192`):
  - Replaced upfront DeepSeek-V4.1 per-slot KV slabs with chunked dynamic GPU segments (`2` startup segments = `445.00 MiB`, `4,096` pages/segment, `8` default streams on `128 GB` UMA), content-addressed prefix sharing, LIFO pause and resume, SSD spill, and `GET /v1/crucible/kv-pool` telemetry (`234` zero-spill kernels; live `97.3%` multi-turn prefix hit; `+0.51%` A/B/B/A delta with `4/4` byte-identical outputs).
  - Added periodic `512`-token decode checkpointing in `deepseekv41_ffi.hip` (`#192`) so long decode turns persist SSD reload points cleanly.
  - Tightened the DeepSeek-V4.1 routed-expert runtime cache (`#188` by `@DravenRayne`) with `hipHostMalloc` UMA arena storage, parallel miss loading, and synchronous verify-before-use, and fixed `gfx1151` `s_load_b32` batched kernel-arg alignment (`#187`).
- Added optional BF16 MTP draft overlay loading for Mistral 5 Nano (`#177` by `@abliter8-ai`):
  - Added `--draft-overlay <path>` and `--draft-overlay-sha256 <hex>` to replace the 17 BF16 draft-layer tensors (and optional FP32 `router_biases`) at startup with fail-closed validation and SHA-256 spill-identity isolation.
- Added opt-in Mistral 5 Nano reply state reuse (`#190` by `@zyf0717`) and cache-retry test fix (`#191` by `@zyf0717`):
  - Added CMake option `-DNEMOCHONK_REUSE_REPLY=ON` (`OFF` by default) to keep committed decode state past `512` tokens in packed mode (`-82%` 32K follow-up TTFT) with an isolated spill identity.
- Enabled unified dynamic paged KV pooling for native remote prefill (`#180` by `@JCFrags`) via `QsaUnifiedKvController`.
- Hardened KV pool checkpoint budgets, zero-cold backoff, and stall observability (`#193`, `#195`):
  - Enforced shared `cache_budget_bytes_` accounting across grid and off-grid checkpoints with `FindPagedMatch`-guided mixed-MTP reload protection, enforced `NeedsLowWaterExpand` backoff when `cold == 0` across all four KV controllers, and added `in_flight` op details to `watchdog: largest busy engine gap` lines (`#193`).
  - Added opt-in `--log-prefix-cache` / `CRUCIBLE_LOG_PREFIX_CACHE=1` single-line `crucible_prefix_cache` telemetry on completion (`#195`).
- Fixed `./crucible` wrapper forwarding (`#194`, closes `#175`) so `serve`, `pull`, `list`, and `fetch-mtp` inherit the private ROCm `LD_LIBRARY_PATH` when system ROCm `10.2+` is absent, and updated README source build timings from `v0.50.0` measurements (`#186`).

## v0.50.0 (2026-12-19)

### Unified dynamic GPU KV pools for Qwen4, Flash-Next, and GLM-5.3, decode-path NVMe/GPU sampler fix (`#168`), DeepSeek expert streaming (`#113`), Codex Responses `namespace` tools (`#181`), and unified five-family sweep

- Added unified dynamic shared GPU KV pools and `GET /v1/crucible/kv-pool` telemetry for Qwen4, Qwen3.8-Flash-Next, and GLM-5.3-Flash (`#166`, `#167`):
  - Replaced upfront per-slot KV slabs with dynamic chunked GPU segments, content-addressed 64-token prefix sharing, LIFO pause and resume, and rate-limited SSD spill.
  - Added SIGTERM spill flushing, eager write-through for proven shared prefixes, and a protected disk LRU (`#169`).
- Hardened the unified KV pool hot path and closed `#168` (`#173`, `#176`, `#182`):
  - Moved NVMe thermal and `amdgpu` DRM GPU headroom probes onto dedicated fail-closed background sampler threads (`5 s` NVMe / `2 s` GPU max age). Increased live `--state-dir` NemoChonk decode on Radeon 8060S from `110-117 tok/s` to `119.0-119.2 tok/s` (`gpu_busy` `94.6-97.5%` to `98.8-99.0%`, `18/18` runs).
  - Expanded segments before evicting cached pages (including SSD reloads and LXC GPU headroom accounting), superseded linear-turn checkpoints, promoted branch points, preserved in-flight spill pages, and aligned idle-shrink thresholds across NemoChonk (`#176` by `@zyf0717`), Qwen4, and GLM-5.3.
  - Fixed NemoChonk `cache_prefix_tokens` reporting and enabled `shared_prefix_tokens` (`#173`).
  - Silenced 1 Hz `kv-pool` access logs and added NemoChonk and GLM CPU suites to CI.
- Sped up long-prompt NemoChonk prefill beyond 32K tokens (`#171` by `@giBiLatoR`):
  - Windowed prompt index scoring cut `64.5K` wall time by `14.3%` (`+16.7%` prompt rate) and `130K` wall time by `26.9%` (`+36.9%` prompt rate) with bit-exact outputs and `0` register spills.
- Added opt-in runtime routed-expert streaming cache for DeepSeek-V4.1-Flash (`#113` by `@DravenRayne`):
  - Manifest v3 content fingerprints, per-record SHA-256 verification before H2D upload, atomic cache writes, and full-layer working-set admission.
- Added OpenAI Responses API Codex `type: "namespace"` tool support and closed `#178` (`#181`):
  - Accepts Codex `namespace` tool blocks, emits bare `name` and separate `namespace` on streaming and non-streaming `function_call` items, and omits default `{"type":"web_search","external_web_access":false}` with `X-Crucible-Adapted: responses:cached_web_search_omitted`. Verified against `codex-cli 0.179.0`.
- Reused the decoder prefix cache as a PD delta base and hardened reservation lifetimes (`#174` by `@JCFrags`, `#179`):
  - Added read-only `FindLongestPrefix` lookup with lazy Merkle hash memoization, kept leased PD snapshots in the cache budget, and bound transfers to reservation generation tokens.
- Refreshed the README and published a unified five-family `v0.50.0` sweep (`NemoChonk Nano`, `Qwen 4 35B`, `Qwen 3.8 Flash Next`, `GLM 5.3 Flash`, `DeepSeek V4.1 Flash`):
  - Replaced synthetic repeating-line prefill prompts with non-repeating Crucible source code (`16K` and `32K`, `3`-run medians, `cached=0`).
  - Locked all three README sweep charts to the canonical 1 to 5 table order and moved legacy `v0.40.0` Flash-Next history charts to `docs/HISTORY.md`.

## v0.49.0 (2026-12-18)

### Mistral 5 Nano unified dynamic shared KV pool (`0.79 GiB` startup, `GET /v1/crucible/kv-pool`, LIFO pause/resume) and single-stream `spec=3` tree-MTP fix

- Added the unified dynamic shared KV pool for Mistral 5 Nano (Phases 2B and 2C, `#159`, `#161`, `engine/runtime/{kv_page_pool.h,kv_spill_budget.h,kv_spill_io.h}`, `engine/model/nemochonk/{batch_attention.h,decode_rows.h,dsa.h,forward.h,gpu_forward.h,model.h,weights.h,kernels/{batch_decode.h,dsa.h}}`, `engine/ffi/{backend.h,nemochonk_backend.h,nemochonk_serve.cc}`, `rust/crucible-server/src/{handler.rs,traits.rs,cli/{native.rs,nemochonk.rs,run.rs,zero_config.rs},sched/{backend.rs,batch.rs,batch_backend.rs,payload.rs}}`, `docs/UNIFIED_KV_POOL.md`):
  - Replaced upfront per-slot KV arenas with chunked dynamic GPU segments (`1,024` 64-token pages = `402.25 MiB` per segment, power-of-2 bitshift addressing, `0` register spills across `446` kernels in `libcrucible_nemochonk.so`).
  - Reduced startup KV memory from the `62.4 GiB` Phase 2B upfront slab to `0.79 GiB` (`2` initial segments). Expanded on demand with `hipMalloc` within `--memory-reserve-gib`. Contracted tail segments under `/proc/meminfo` pressure, optional `/proc/pressure/memory` (PSI `some avg10`), or `45 s` idle hysteresis by relocating active pages with `CopyKvPageRowsKernel` and calling `hipStreamSynchronize(0)` before `hipFree` (`1 -> 4 -> 1` segments, `16/16` tokens bitwise exact; A/B/B/A 8-stream decode delta vs Phase 2B monolithic slab `-0.01%` at `T=0` and `+0.01%` at `T=1`).
  - Enabled content-addressed 64-token prefix sharing across concurrent streams with tenant and multimodal image isolation (`0.0000` nats KLD across `12,582,912` FP32 logits; `C=1..16` bitwise exact vs `C=1`).
  - Wired thermal-safe async SSD spill (`--state-dir`) with SHA-256 identity-scoped `CRKVP002` and `CRGDP002` files, a persistent daily write-ledger, and a fail-closed NVMe `Sensor 2` `73.0 C` guard.
  - Added live mid-generation LIFO pause and resume with SSE keepalives (`8/8` tokens bitwise exact, zero lost or duplicated tokens) and clean single-session `finish_reason: "length"` completion at the hard pool ceiling.
  - Enabled a UMA-aware multi-stream auto-default on Mistral 5 Nano (`8` streams on 128 GB UMA hosts, `4` on 96 GB hosts, stepping down `2 -> 1` on tighter hosts; explicit `--streams N` overrides strictly).
  - Added the read-only live telemetry endpoint `GET /v1/crucible/kv-pool` (`schema_version: 1`, `local_host()` and `authorize()` enforced, sanitized numeric metrics with per-segment `pages_shared`, returning `{"object": "crucible.kv_pool", "schema_version": 1, "supported": false}` on non-pooled families).
- Fixed the single-stream `spec=3` tree-MTP decode row cap (`#160`, `rust/crucible-server/src/sched/{batch.rs,batch_tests.rs}`):
  - Aligned `batch.rs::count_rounds` with `TreeRows(3..=5)` (`6` rows at `spec=3`) so single-stream (`--streams 1`) Mistral 5 Nano `T=1` turns with 2-branch tree MTP run without an invalid decode row count protocol error.

## v0.48.1 (2026-12-18)

### Mistral 5 Nano lossless 2-branch tree MTP (`99.2 / 91.1 tok/s` `C=1`), 32K LLSQ draft head (`-25 MB` VRAM), and `R<=4` expert deduplication

- Added lossless 2-branch tree speculative decoding, a shared 32,768-row LLSQ draft head, and `R<=4` expert route deduplication for Mistral 5 Nano (`#155`, `engine/ffi/nemochonk_backend.h`, `engine/model/nemochonk/{batch_forward.h,decode_forward.h,forward.h,fused_decode.h,gpu_forward.h,tree.h,weights.h,kernels/{g64.h,gdp.h,tree_layout.h}}`, `tests/nemochonk/{test_ops.hip,test_session.cc,test_tree.hip}`):
  - Generalized 8-node rooted tree verification (`TreeFork`, `GdpBankMap`, `MaskSiblings`, `VerifyTree`, `NemoSession::Accept`) with dynamic 2-branch `PlanTree2` and batched `m=2` sibling drafting (`propose_pair`). Preserved `0.0000` nats KLD (`50,000`-draw `TwoBranchSample` `TVD = 0.00027650`, bit-exact `spec=0` parity on all `262,144` FP32 logits).
  - Replaced the 16K absmax `draft_` buffer with a 32,768-row slice of the existing LLSQ-fitted `Screen()->codes` Q4 matrix and Q4 `DraftScreenBands`. Reduced GPU memory by `25 MB` and cut tail-band draft traffic from about `20 MB` to about `11 MB` per draft.
  - Enabled `GroupRoutes<true>` and `ExpertGroups` deduplication for `R = 2..4` (covering degenerate `span > 4` tails) and enforced unique history slots in `GdpBankMap::Commit`.
  - Compiled `443` kernels in `libcrucible_nemochonk.so` with `0` register spills and preserved `SWITCH_CEILING = 68` (`0` new `CRUCIBLE_*` switches).
  - Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `NemoChonk-Nano-95B-A7B-Preview`, default `4.41 bpw` packed, `n=256` direct engine benchmark):
    - `C=1` `orig_prose` `T=1` `spec=3` (`lkp=0`, 3-seed mean): **`91.12 tok/s`** post-hardening (peak `96.14 tok/s`; paired `v0.48.0` to pre-hardening `89.55` to **`91.15 tok/s`**, `+1.60 tok/s`, peak `96.50 tok/s`, `2.37` to `2.42` tokens/pass).
    - `C=1` `orig_prose` `T=0` `spec=5`: **`99.22 tok/s`** post-rebase (`lkp=0`; paired `96.26` to **`99.49 tok/s`**) and **`102.47 tok/s`** (`2.87` tokens/pass) with `--lookup 7`.
    - `C=1` `prose / math / code` `T=0` `spec=3` (`lkp=0`): prose `77.13` to **`82.30 tok/s`** (`+5.17`), math `94.01` to **`97.35 tok/s`** (`+3.34`), code `84.94` to **`88.40 tok/s`** (`+3.46`; **`90.12 tok/s`** with `--lookup 7`).
    - Multi-stream and prefill (direct engine benchmark): `C=8` `T=1` **`173.15 tok/s`**, `C=8` `T=0` **`221.63 tok/s`**, and `26.7K` prefill **`2,454 tok/s`**.

## v0.48.0 (2026-12-18)

### Mistral 5 Nano runtime abliteration (`--ablate`), lossless decode roofline speedup (`+7.0%`), vision by default, remote prefill, DeepSeek Engram layout, unified KV pool core, and faster CI

- Added opt-in runtime abliteration for Mistral 5 Nano and a unified `--ablate` CLI (`#153`, `engine/model/nemochonk/{ablation.h,forward.h,batch_forward.h,decode_forward.h,fused_decode.h,kernels/gdp.h}`, `engine/ffi/nemochonk_*`, `rust/crucible-server/src/cli/{options.rs,run.rs}`, `docs/ABLITERATED.md`):
  - Loads the rank-3 orthonormal sidecar (`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`, `1.03 MB`, pinned SHA-256 `29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b`) on blocks `8..35` (`50` sublayers, `72` dense residual writers).
  - Isolates stock and `-ablit` requests in one server process (`CRUCIBLE_ABLATE_MODE=request`, default for `--ablate`): `447/447` bit-exact stock rows (`0.000000` nats KL), `0` cross-tenant prefix cache hits (`103/103` same-tenant hits), `+0.048 ms/pass` (`0.0479 ms`) kernel overhead, and `0` register spills across `441` kernels.
  - Added `--ablate <PATH>` and `--ablate-mode request|all` across Flash-Next, Qwen4 MoE, GLM-5.3-Flash, Inkling-2-Mini, and Mistral 5 Nano, while keeping `CRUCIBLE_ABLATE` and `CRUCIBLE_ABLATE_MODE` compatible.
  - Added a top-of-page quick-reference table and one-line launch commands to `docs/ABLITERATED.md`.
- Added strictly lossless decode roofline optimizations for Mistral 5 Nano (`#150`, `engine/model/nemochonk/{forward.h,batch_forward.h,decode_forward.h,decode_rows.h,fused_decode.h,gpu_forward.h,weights.h,kernels/{g32.h,g64.h,gdp.h,head_screen.h}}`):
  - Preserved `0.0000` nats KLD delta, bit-exact tokens, and `0` register spills across zero-copy `GdpBankMap`, 128-thread `OutputPair`/`LowDecode` with `WideGdp`, specialized `R=5` and `R=6` fused decode and head screen kernels, vectorized row-major `DraftTailKernel`, and dynamic single-slot MQA splits.
  - Measured on Radeon 8060S (`gfx1151`, ROCm `10.2`): `C=1` prose `T=1` `spec=3` increased from `83.54` to **`89.35 tok/s`** (`+7.0%`), `C=1` prose `T=0` `spec=5` reached **`95.25 tok/s`**, `C=1` math `T=1` `spec=3/5` reached **`106.49 / 111.78 tok/s`**, `C=4` prose `T=1` `spec=3` reached **`170.85 tok/s`**, and `PREFILL n=2048` reached **`2,653.6 tok/s`**.
- Enabled vision by default and simplified server defaults (`#149`):
  - Turned on vision automatically across all multimodal families (Qwen4, Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, and Mistral 5 Nano) with `--no-vision` opt-out and graceful text-only fallback on tight UMA budgets.
  - Set a `16 MiB` text-only `--max-body-mib` floor (`256 MiB` with vision), unified `--memory-reserve-gib`, and aligned auto-vision UMA checks across direct and auto-fit server startup paths.
- Added experimental remote prompt prefill over two TCP links and optional `USB4STREAM` payloads (`#144` and `#145` by `@JCFrags`, `engine/serve/pd_*.h`, `rust/crucible-server/src/sched/pd.rs`, `docs/PREFILL_DECODE.md`):
  - Routes eligible prompts to a remote producer with authenticated state transfer, decoder staging reservations, single-policy sampled decode support, private key file permission checks, local recovery on fenced groups, and optional `USB4STREAM` payload transport.
- Accepted nested `external_engram/<shard>` paths alongside root-level Engram shard files for DeepSeek-V4.1 (`#152` by `@DravenRayne`, `engine/model/deepseekv41/engram_reader.h`, `tests/deepseekv41/test_deepseekv41_math_engram.cc`).
- Added the Phase 2A unified dynamic paged KV pool core (`#151`, `engine/runtime/{kv_page_pool.h,kv_spill_budget.h}`, `tests/kv_page_pool_test.cpp`, `docs/UNIFIED_KV_POOL.md`):
  - Implements a `64`-token refcounted page pool, a rate-limited SSD spill budget, a strict FIFO admission controller, and a `60,000`-step randomized state-machine fuzzer.
- Sped up GitHub Actions CI and added local pre-push verification (`#148`, `.github/workflows/cpu.yml`, `tools/pre_push_check.sh`):
  - Split Rust build, clippy, and test jobs in parallel, enabled `ccache` for Rust test/clippy C++ builds, switched C++ and Cargo caches to main-only saves, expanded CPU suites to `8` C++ shards and `6` pytest shards, and added `tools/pre_push_check.sh`.

## v0.47.0 (2026-12-18)

### Mistral 5 Nano (NemoChonk) native vision (`--vision`), structured output (`xgrammar`), `logprobs`, packed admission, `512`-row prefill alignment, and Qwen4 `CRUCIBLE_EXACT=1` bulk-prefill fix

- Added native Pixtral-30L vision support (`--vision`) for Mistral 5 Nano (`engine/model/nemochonk/{vision.h,vision_cache.h,vision_gpu.h,schema.h,weights.h,forward.h}`, `engine/ffi/{backend.h,nemochonk_backend.h,nemochonk_cache.h,nemochonk_serve.cc}`, `rust/crucible-chat/src/nemochonk/`, `rust/crucible-server/src/{vision/mod.rs,cli/}`):
  - Loads the `3,339,231,232`-byte BF16 vision tower (`30` ViT layers, `2,048` hidden, `16` heads, `6,144` SwiGLU, `2D` interleaved RoPE `theta=10000`, `2x2` channel-major `patch_merger`, and `2`-layer GELU-tanh adapter) plus a `528 MiB` GPU workspace (`0` spills in `nemochonk_vision_gpu`).
  - Expands Tekken v15 image spans (`[IMG]` `10`, `[IMG_BREAK]` `12`, `[IMG_END]` `13`) across OpenAI Chat, OpenAI Responses, and Anthropic Messages APIs, and injects `[N_img, 3072]` embeddings before wide-residual copies and MTP teacher forcing.
  - Tracks `(offset, end, height, width, sha256_digest)` per image in host prefix snapshots and live slot resume so follow-up turns reuse cached visual KV without re-encoding the image while distinct same-size images miss cleanly.
- Added native `xgrammar` structured output, `/v1/completions` `top_logprobs`, packed UMA admission, and `512`-row prefill alignment for Mistral 5 Nano (closes `#143`, `engine/runtime/{constraint.h,constraint_vocab.h,constraint_xgr.cc}`, `engine/ffi/{nemochonk_backend.h,nemochonk_serve.cc}`, `engine/model/nemochonk/{weights.h,forward.h}`, `rust/crucible-server/src/{structured/nemochonk.rs,cli/nemochonk.rs,anthropic.rs,api/sampling.rs}`, `rust/crucible-chat/src/tools/output.rs`):
  - Enforces `json_schema`, `json_object`, and Tekken v15 token-ID `[TOOL_CALLS]`/`[ARGS]` strict tool grammars with optional `[THINK]`/`[/THINK]` 3-state gating (masking Tekken control tokens during reasoning), MTP verification, and multi-slot `constraint_dead_end` isolation.
  - Wired `top_logprobs` on `/v1/completions` through `Model::Logits(0)` (called from `NemoSession::Emit`) with locale-independent finite JSON formatting.
  - Updated default-mode UMA admission to charge packed weights (`52,690,170,560` bytes, `49.07 GiB`) plus `1,280 MiB` fixed workspace (and `+3,339,231,232` bytes + `528 MiB` with `--vision`), admitting `8 x 212,992` on `128 GB` systems with a `45 GiB` reserve while keeping `CRUCIBLE_EXACT=1` exact admission (`59,944,695,040` bytes).
  - Split unaligned default-mode prefill chunks (`m > 512`, `m % 512 != 0`) into `(m / 512) * 512` aligned rows plus `m % 512` tail rows while slicing and shifting any visual embedding overrides across the split boundary (`+21.6%` on `2,900`-token cold prompts).
  - Fixed `copy_prompt_controls` for Anthropic `/v1/messages/count_tokens` when `think: false` pairs with `output_config.effort` or `thinking`, and mapped `WorkBudget` `ToolError::Value` in `checked_json_calls` to `parameter_json` (HTTP `502`).
- Fixed Qwen4 FP8 `CRUCIBLE_EXACT=1` bulk-prefill BF16 dispatch (`engine/layers/{bf16_dispatch.h,qwen4_kernels.h}`, `engine/runtime/prefill_engine.inc`, `tests/{stride_mall_v0452_test.cpp,verify16_dispatch_test.cpp}`, closes `#124`):
  - Passed `bulk_prefill=true` from all bulk prefill `LaunchBf16LinearView` sites so `9..32`-row bulk prefill selects WMMA instead of FP32 GEMV, keeping solo prefill, `PrefillBatch`, and prefix-cache tail resumes bit-exact (`32/32` Qwen4 batch serve pass).
- Added content-digest image keys to scheduler slot affinity (`rust/crucible-server/src/sched/{batch.rs,batch_tests.rs}`), sorting image spans by offset, hashing full Tekken v15 `[10, 12, 13]` spans and standard pad runs in `[0, 256)`, and gating tail image keys on full `256`-token heads so multi-turn multimodal requests hit hot slots while distinct same-size images isolate cleanly across GLM-5.3, Mistral 5 Nano, and other multimodal families.

## v0.46.8 (2026-12-18)

### Multi-slot Mistral 5 Nano uncontended prefill (`+54.6%`), non-strict tool-call passthrough, Open WebUI `think` compatibility, and README copy sweep

- Restored full `4,096`-row prefill chunks on multi-slot Mistral 5 Nano (NemoChonk) deployments whenever other slots are idle (`engine/ffi/{backend.h,nemochonk_backend.h,nemochonk_serve.cc}`, `tests/nemochonk/{test_session.cc,test_serve.cc}`, fixes `#138`), while keeping `512`-row interleaved chunks whenever any slot is actively decoding (decided before `VerifyStep` so `NemoSession` and `NemoServe` stay in lockstep):
  - Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `3`-run medians vs `v0.46.7`, `386` NemoChonk zero-spill kernels): `--streams 8` uncontended cold `21,252`-token prefill jumped from **`1,566.2` to `2,422.0 tok/s`** (**`+54.6%`**, `13.57 s` to `8.78 s`); `--streams 4` contended `3D + 1P` (`20,127`-token cold prefill overlapping 3 decoding clients) kept max inter-token gap at **`0.377 s`** (`p95 0.367 s` vs `0.380 s` / `0.368 s` on `v0.46.7`).
- Forwarded valid JSON tool calls with `schema_mismatch` on non-strict tool definitions for Mistral 5 Nano and Inkling-2 instead of aborting agent loops with HTTP `502` (`rust/crucible-chat/src/tools/output.rs`, `rust/crucible-server/tests/e1_response.rs`, `rust/crucible-chat/tests/nemochonk.rs`, via `#139`), keeping `strict: true`, unknown functions, policy violations, and non-object or non-finite JSON arguments fail-closed (`502`).
- Added top-level `think` compatibility (`rust/crucible-server/src/api.rs`, `rust/crucible-server/src/api/sampling.rs`, `rust/crucible-server/tests/e1_lenient.rs`, `docs/OPENAI_CLIENTS.md`, building on `#140`): standalone `think` accepts booleans or `"low"`, `"medium"`, `"high"`, while Open WebUI `0.14.2`'s leaked `think: false` alongside explicit `reasoning_effort` (or `reasoning.effort`) without `enable_thinking` preserves thinking instead of disabling it silently.
- Split `rust/test_sanitized.sh` into a parallel `rust-asan` CI job (`.github/workflows/cpu.yml`) so `CPU tests/rust` completes well under the 15-minute job budget.
- Added the `Copy (T=0)` column (`310.8` Qwen4, `164.8` Flash-Next, `122.6` Inkling-2, `75.9` GLM-5.3 91 GB, `57.6` DeepSeek-V4.1, `155.9` Mistral 5 Nano `tok/s`, measured on `v0.46.7`) and updated the display label to **Mistral 5 Nano (NemoChonk)** (`README.md`, `tools/readme/readme_budget.py`, `docs/BENCHMARKS.md`).

## v0.46.7 (2026-12-18)

### NemoChonk-Nano `175.5 / 172.0 tok/s` `C = 8`, `89.6 / 84.0 tok/s` `C = 1`, `2,627 tok/s` `16K` prefill, and fused 16-row batch grids

- Extended fused NemoChonk decode and grouped expert grids from `4` through `16` target rows (`engine/model/nemochonk/{decode_forward.h,fused_decode.h,fused_mixture.h,forward.h,kernels/g64.h}`), reusing route orders and packed BF16 activations across wide batches to cut `C = 8` launches from `780 / 787` to `346 / 350` (`-56% / -55%`) and `C = 4` launches from `747 / 753` to `384 / 391` (`-49% / -48%`, `386` zero-spill kernels in Bookworm ROCm `10.2`).
- Added adaptive `MTP-4` and `MTP-5` draft verification with up to two terminal siblings (`engine/model/nemochonk/{tree.h,kernels/tree_layout.h,forward.h}`, `rust/crucible-server/src/sched/batch.rs`), defaulting single-slot greedy (`T=0`) HTTP requests to depth `5`, keeping depth `3` for sampled (`T>0`) requests, and honoring explicit `spec` overrides and multi-slot limits.
- Optimized packed `W1` and `W2` prefill panels (`engine/model/nemochonk/kernels/{panel.h,tiled.h}`) by preloading two `W1` scale words per row, specializing short prompt panels, and overlapping packed `W2` weight/scale/input reads with WMMA instructions (`48/48` microbenchmark pair wins each).
- Fixed verified sibling counting separately from emitted tokens (`rust/crucible-server/src/sched/batch.rs`) and separated the Nano tree layout header from host draft policy (`engine/model/nemochonk/kernels/tree_layout.h`), with regression tests covering all wide tree budgets and temperature-aware defaults.
- Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `n = 5` alternating pairs vs `v0.46.6`, `57.27 / 57.91 / 58.95 GiB` peak UMA at `C = 1 / 4 / 8`, `66.85 C` max NVMe):
  - Cold prefill (`5/5` wins): `2K` **`2,641.8 tok/s`** (`+3.2%`), `16K` **`2,627.5 tok/s`** (`+2.0%`); mixed-text `2K / 16K` **`2,518.1 / 2,526.3 tok/s`**.
  - `1` stream (`T=0 / T=1`): `MTP-5 / MTP-3` **`89.59 / 83.96 tok/s`** (`+2.9%` `5/5` greedy, `+0.4%` `3/5` sampled; independent `8`-pair `192`-request check measured **`89.93 / 84.21 tok/s`**, `8/8` greedy / `4/8` sampled), AR `53.65 / 53.79 tok/s` (`-0.5% / -0.7%`; `54.06 / 53.92`, `-0.5% / -0.4%` in the `8`-pair check).
  - `1` stream copy/edit (`--lookup 7`, `T=0`): **`186.26 tok/s`** after reasoning (`+2.0%`, `5/5` wins, `110/110` accepted), **`146.66 tok/s`** including reasoning (`+1.3%`, `5/5` wins), **`139.32 tok/s`** live rename (`+0.4%`, `3/5` wins).
  - Multi-stream (`T=0 / T=1`, `5/5` wins): `C = 4` `MTP-3` **`140.78 / 133.65 tok/s`** (`+2.4% / +2.5%`), `C = 8` automatic **`175.55 / 171.98 tok/s`** (`+3.4% / +3.3%`).
- Verified live quality and parity (unchanged `v0.46.6` weight map after `33` load-time lower-bit maps missed KL/Top-1 limits): `162`-row original `KL(exact || runtime)` **`0.01101` nats** (`157/162` Top-1), `288`-row held-out OOD `KL` **`0.01315` nats** (`276/288` Top-1), `11,232` default and `3,744` exact full FP32 logit rows matched `C = 1` AR across `C = 1, 4, 8`, depths `0, 3, 4, 5`, and `T = 0, 0.7, 1.0`; `19,968` lookup rows, `327` tree logit rows, `120` state snapshots, `18` cache hashes per mode (`36` total), `48/48` CTests (native, Bookworm, ASan/UBSan), `1,455` Rust sanitizer tests, and `2,349` Python tests passed.

## v0.46.6 (2026-12-18)

### NemoChonk-Nano `87.2 / 84.1 tok/s` `C = 1`, `2,581 tok/s` `16K` prefill, `170.3 tok/s` auto `C = 8`, and lossless `2`-bit `UE8M0` scale packing (`-1.92 GiB`)

- Packed NemoChonk routed expert `UE8M0` scales into lossless `2`-bit codes with row bases and escape handling (`engine/model/nemochonk/kernels/expert_scales.h`, `bench/nemochonk_kernels/scale_census.cc`), reproducing all `2,919,235,584` scale bytes bit-for-bit across all `29,696` matrices while reducing GPU memory by `2,063,597,568` bytes (`1.92 GiB`).
- Fused `C = 1` NemoChonk decode grids (`engine/model/nemochonk/{decode_forward.h,decode_rows.h,fused_decode.h}`), combining independent projection grids, GDP, shortcut routing, draft residuals, index packing, DSA merge preparation, and final wide/dense residual updates to cut traced AR launches from `664` to `277` (`-58%`) and full `MTP-3` launches from `802` to `337` (`-58%`, `362` zero-spill kernels in Bookworm ROCm `10.2`), alongside shared `128`-row prompt panels and direct BF16 GDP prompt scans.
- Added exact `Q4` residual-bound target `lm_head` screening (`engine/model/nemochonk/kernels/head_screen.h`) over all `262,144` vocab IDs, keeping exact `Q8`/`Q6` scores for all certified survivors (mean `31.8` greedy / `586` sampled candidates across `48` rows) while cutting target head time.
- Added dynamic 4-row sampled speculative tree `MTP-3` verification (`engine/model/nemochonk/tree.h`, `tests/nemochonk/test_tree.hip`) with coupled target noise, path-coverage leaf ranking, fused branch masking and GDP parent restores, and bit-exact sibling hidden-row recovery (`100,000` coupled draws verified at `0.0004665` TV distance).
- Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `n = 5` alternating pairs vs `v0.46.5`, `5/5` wins on every target workload, `57.26` / `57.91` / `58.94 GiB` peak UMA at `C = 1 / 4 / 8`, `68.85 C` max NVMe):
  - Cold prefill: `2K` **`2,571.7 tok/s`** (`+4.1%`), `16K` **`2,581.0 tok/s`** (`+2.4%`); mixed-text `2K / 16K` **`2,424.1 / 2,473.2 tok/s`**.
  - `1` stream (`T=0 / T=1`): AR **`54.49 / 54.27 tok/s`** (`+10.2% / +9.3%`), `MTP-3` **`87.21 / 84.14 tok/s`** (`+8.1% / +15.8%`).
  - `1` stream copy/edit (`--lookup 7`, `T=0`, identical `128`-token outputs to AR): **`183.99 tok/s`** after reasoning (`+4.7%`, `110/110` accepted), **`144.45 tok/s`** including reasoning (`+6.1%`), and **`138.53 tok/s`** on live identifier rename (`+5.2%`).
  - Multi-stream (`T=0 / T=1`): `C = 4` `MTP-3` **`137.97 / 130.97 tok/s`** (`+4.2% / +3.3%`), `C = 8` automatic **`170.32 / 166.27 tok/s`** (`+3.3% / +2.3%`).
- Verified live quality and parity: `162`-row original `KL(exact || runtime)` **`0.01101` nats** (`157/162` Top-1), `288`-row held-out OOD `KL` **`0.01315` nats** (`276/288` Top-1), `7,488` AR/MTP and `19,968` lookup full FP32 logit rows matched serial AR across `C = 1, 4, 8` and `T = 0, 0.7, 1.0`, `66` forced-branch logit rows and `33` state snapshots matched bit-for-bit, and all `18` exact-cache hashes plus `48/48` CTests (native, Bookworm, ASan/UBSan), `1,453` ASan/UBSan Rust tests, and `2,349` Python tests passed.

## v0.46.5 (2026-12-18)

### NemoChonk-Nano `2,516 tok/s` `16K` prefill, `81.1 tok/s` `C = 1`, `165.0 tok/s` auto `C = 8`, and lossless `--lookup 7` (`176.8 tok/s` copy)

- Added exact suffix-match prompt lookup (`--lookup 0..7`, default `0`, `engine/model/nemochonk/{forward.h,batch_forward.h}`, `engine/ffi/nemochonk_backend.h`, `rust/crucible-server/src/{cli/options.rs,sched/batch.rs}`) covering the full prompt, restored prefixes, and committed output with per-slot rollback and target-exact verification.
- Fused NemoChonk prompt and decode kernels (`engine/model/nemochonk/{fused_mixture.h,kernels/{decode,dsa,g32,g64,gdp,panel,tiled}.h}`): 1-launch GDP scan per layer per chunk (`768 -> 32` launches), `4,096`-row prompt chunks, LDS unpacking for Q4 GDP weights through `2,048` rows, two-row GDP key reuse, normalized prompt residual panels, direct dense `W1 -> W2` panel writes, 4-column low-bit output sharing, tiled exact DSA scoring, split `Q8` (first `65,536` IDs) / `Q6` tail target `lm_head`, and automatic AR crossover at `>= 6` active streams (`283` zero-spill kernels in Bookworm ROCm `10.2`).
- Fixed interrupted batch-pass cleanup with an RAII `PassScope` guard (`engine/model/nemochonk/batch_forward.h`) and added odd-width rejection on paired `Q4/Q5/Q6` projections (`engine/model/nemochonk/kernels/g64.h`), with GPU regression tests.
- Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `n = 5` alternating pairs vs `v0.46.4`, `5/5` wins on all 12 workloads, `58.78` / `59.43` / `60.46 GiB` peak UMA at `C = 1 / 4 / 8`, `68.85 C` max NVMe):
  - Cold prefill: `2K` **`2,494.2 tok/s`** (`+27.4%`), `16K` **`2,516.2 tok/s`** (`+41.6%`); varied mixed-text `2K / 16K` **`2,351.7 / 2,411.0 tok/s`** (`+25.9% / +43.7%`).
  - `1` stream (`T=0 / T=1`): AR **`49.5 / 49.1 tok/s`** (`+9.2% / +8.3%`), `MTP-3` **`81.1 / 72.4 tok/s`** (`+15.7% / +10.3%`).
  - `1` stream copy/edit (`--lookup 7`, `T=0`, identical `128`-token outputs to AR): **`176.8 tok/s`** after reasoning (`+72.7%` vs `MTP-3`, `110/110` accepted), **`137.8 tok/s`** including reasoning (`+48.7%`), and **`131.6 tok/s`** on a live identifier rename (`+29.6%`).
  - Multi-stream (`T=0 / T=1`): `C = 4` `MTP-3` **`132.2 / 127.4 tok/s`** (`+9.4%`), `C = 8` automatic **`165.0 / 163.2 tok/s`** (`+13.2% / +14.1%`).
- Verified live quality and parity: `162`-row original `KL(exact || runtime)` improved to **`0.01101` nats** (`157/162` Top-1), new unseen `288`-row held-out OOD `KL` (`72` each code, prose, JSON, math) measured **`0.01315` nats** (`276/288` Top-1), `7,488` AR/MTP and `19,968` lookup full FP32 logit rows matched serial AR across `C = 1, 4, 8` and `T = 0, 0.7, 1.0`, and all `18` historical exact-cache hashes plus `48/48` CTests (native, Bookworm, ASan/UBSan), `1,455` Rust tests, and `2,325` Python tests passed.

## v0.46.4 (2026-12-17)

### NemoChonk-Nano true 1..8-slot batched concurrency (`148.9 tok/s` at `C = 8`, `120.7 tok/s` at `C = 4`) and aligned CLI catalog defaults

- Added true 1 to 8 slot batched AR and `MTP-3` decode and verification for NemoChonk-Nano (`engine/model/nemochonk/{batch_attention.h,batch_forward.h,batch_pass.h,kernels/batch_decode.h}`, `engine/ffi/{nemochonk_backend.h,nemochonk_serve.cc,nemochonk_cache.h}`, `rust/crucible-server/src/{cli/nemochonk.rs,sched/batch.rs}`), packing up to 32 active target rows across shared trunk, head, and grouped `W1/W2` expert routes while keeping per-slot GDP history, DSA KV, sampling state, prefix branching, in-slot resume, and bounded `--prefill-interleave 1` overlap (`257` zero-spill kernels in Bookworm ROCm `10.2`).
- Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, alternating prose and code prompts, `128` output tokens per client, 3-run medians, UMA peaks `58.21` to `59.33 GiB` across `1 × 1M` through `8 × 131K` and `61.58 GiB` under `C = 8` cache pressure):
  - `C = 2`: `74.1 / 73.7 tok/s` AR (`T=0 / T=1`), `88.1 / 84.6 tok/s` `MTP-3`.
  - `C = 4` (`4 × 262K`, `58.70 GiB`): `108.3 / 107.8 tok/s` AR, **`120.7 / 116.2 tok/s`** `MTP-3`.
  - `C = 8` (`8 × 131K`, `59.33 GiB`): **`148.9 / 147.7 tok/s`** AR (`{"spec": 0}`), `146.0 / 142.8 tok/s` `MTP-3`.
  - Single-stream parity (`n = 6` ABBA pairs vs `v0.46.3`): worst change `-0.18%`, prose `MTP-3` `70.21 / 65.75 tok/s`, math `MTP-3` `67.02 / 81.34 tok/s`, cold `2K / 16K` prefill `1,952 / 1,776 tok/s`.
  - Shared-prefix reuse and latency: 4 concurrent HTTP clients reused `16,386` tokens in `0.698 s` warm TTFT (`0.174 s` max gap); a cold `16,408`-token HTTP prefill overlapping 3 decoding clients kept the max inter-token gap at `0.475 s`.
- Verified live correctness and isolation: `4,608` full FP32 logit rows matched independent 1-slot AR bit-for-bit across `C = 4` and `C = 8` (`T=0` and `T=0.7`, AR and `MTP-3`), `8/8` multi-slot rollback cases passed `[3, 0, 2, 1]` in one step, live cancellation and replacement preserved surviving streams bit-for-bit, and `162`-row `KL(exact || runtime)` stayed at `0.01116` nats (`157/162` Top-1).
- Aligned curated CLI catalog defaults (`rust/crucible-server/src/cli/catalog.rs`, `tools/crucible_cli/packs.py`, `docs/QUICKSTART.md`) with the `README.md` measured packs: `qwen4` defaults to `4.08 HQ` (`qwen4-4.5` for `4.5 bpw`), `glm5` defaults to `2.60 bpw` (`glm5-91g` for `91 GB`), and `nemochonk` is now a `default_pick` (`4.41 (MXFP4+Q4/5/6)`, `96 to 128 GB`, `MTP-3`).

## v0.46.3 (2026-12-17)

### NemoChonk-Nano mixed-precision trunk, adaptive contextual `MTP-3`, and WMMA prefill (`70.2` prose / `81.5` math `tok/s` `MTP-3`, `1,969` / `1,785 tok/s` prefill)

- Added load-time least-squares per-`32` signed-BF16-scale packing (`engine/model/nemochonk/kernels/g32.h`, `weights.h`) for NemoChonk default mode (`CRUCIBLE_EXACT=0`): `Q4` GDP inputs, `Q5` dense/shared FFNs and latent down projections, and `Q6` GDP outputs and DSA `Q/K/V/O`, while keeping all `93B` routed experts in native lossless `MXFP4`, the router, index projections, and full `262,144`-vocab target `lm_head` in `Q8_G64`, and `CRUCIBLE_EXACT=1` untouched.
- Upgraded the `MTP-3` draft path with a `16,384`-ID `Q4` prefix plus contextual `Q8` candidates (one per remaining `32`-ID band selected from the last committed target row) and confidence early-stop (`Draft head` `5.31 -> 0.67 ms` full pass, `0.42 ms` mean), verified losslessly against the full `262,144`-vocab target `lm_head` (`engine/model/nemochonk/forward.h`, `gpu_forward.h`, `engine/ffi/nemochonk_backend.h`).
- Added BF16 WMMA prefill tiles, shared router/latent input panels, grouped `W1/W2` routes, and sparse prompt KV reuse at positions `128` to `32,767` (`engine/model/nemochonk/kernels/{dsa,g32,g64,gdp,panel,tiled}.h`, `216` zero-spill kernels in Bookworm ROCm `10.2`).
- Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `1,048,576` context, `59.88 GiB` peak GPU+RSS during ABBA, `60.79 GiB` across all checks, `n=5` alternating ABBA pairs vs `v0.46.2` baseline `0e651bb`, `50/50` improved):
  - Cold prefill: `2K` **`1,968.7`** vs `1,680.3 tok/s` (**`+17.2%`**), `16K` **`1,784.6`** vs `1,504.1 tok/s` (**`+18.7%`**).
  - Prose/code (`128` tokens): AR **`45.16`** (`T=0`, `+31.0%`) / **`45.26 tok/s`** (`T=1`, `+31.2%`); `MTP-3` **`70.15`** (`T=0`, `+38.1%`) / **`65.72 tok/s`** (`T=1`, `+20.0%`).
  - Math (`48` tokens): AR **`44.81`** (`T=0`, `+30.4%`) / **`45.17 tok/s`** (`T=1`, `+30.7%`); `MTP-3` **`66.82`** (`T=0`, `+32.6%`) / **`81.48 tok/s`** (`T=1`, `+67.2%`).
- Verified live quality and parity: `162`-row `KL(exact || runtime)` **`0.01116` nats** (`157/162` = `96.9%` Top-1; `0.00837` math, `0.01190` prose/code), `12/12` bit-exact rollback checks (`T=0` and `T=0.7`, depths `1..3`, both modes), bit-exact `nemochonk_cache_gpu` at `83`, `125`, and `26,718` tokens in both modes plus `7` additional default boundary prefixes up to `32,764` tokens.

## v0.46.2 (2026-12-17)

### NemoChonk-Nano prefill kernel speedups (`+39.4%` at 2K, `+37.1%` at 16K) and `effort_word` fix

- Packed NemoChonk prompt activation panels and dense streams, grouped expert rows for `W2`, switched attention sums to Wave32 DPP, parallelized the exact FP32-ordered GDP scan, and reused activations across two verification columns per wave (`engine/model/nemochonk/forward.h`, `engine/model/nemochonk/gpu_forward.h`, `engine/model/nemochonk/kernels/{decode,dsa,g64,gdp,panel,tiled}.h`, `143` zero-spill kernels in the merged Bookworm ROCm `10.2` plugin).
  - Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `1,048,576` context, `59.88 GiB` peak GPU+RSS during benchmark):
    - Five alternating pairs (`n=5`, branch `3671960` vs `v0.46.0` baseline `8f7c136`): cold `2K` prefill **`1,691.0`** vs `1,213.0 tok/s` (**`+39.4%`**), cold `16K` prefill **`1,504.0`** vs `1,097.4 tok/s` (**`+37.1%`**), Math `MTP-3` **`50.62`** vs `49.93 tok/s` (**`+1.38%`**), Prose/code `MTP-3` **`50.78`** vs `50.02 tok/s` (**`+1.52%`**), Math AR **`34.39`** vs `34.41 tok/s`, Prose/code AR **`34.49`** vs `34.40 tok/s`.
    - Standalone staged medians (`n=3` prefill, `n=4` decode): cold `2K` prefill **`1,691.9 tok/s`**, cold `16K` prefill **`1,508.6 tok/s`**, Math `MTP-3` **`50.48 tok/s`**, Prose/code `MTP-3` **`50.70 tok/s`**, Math AR **`34.52 tok/s`**, Prose/code AR **`34.50 tok/s`**.
  - Verified live quality and parity: `162`-row `KL(exact || Q8)` **`0.00575` nats** (`154/162` = `95.1%` Top-1), `12/12` rollback checks bit-exact at `T = 0` and `T = 0.7` on `3671960`, and `6/6` Q8 rollbacks plus live `nemochonk_cache_gpu` bit-exact at `83` and `26,718` tokens on the merged `v0.46.1` + `3671960` build.
- Normalized `request.effort_word` alongside `request.reasoning_effort` in `rust/crucible-server/src/api.rs` so `NativeTokenizer::nemochonk_segments` passes the mapped Tekken v15 level (`low`, `high`, or `max`) to `nemochonk::prompt` for all OpenAI effort aliases (`off`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) and shares prefix cache keys across aliases.

## v0.46.1 (2026-12-17)

### NemoChonk-Nano native prefix caching, in-slot resume, and coupled sampled `MTP-3`

- Added native in-slot incremental resume and a host snapshot prefix cache (`engine/ffi/nemochonk_cache.h`, `engine/ffi/nemochonk_backend.h`, `engine/model/nemochonk/forward.h`, default `--conversation-cache-mib 2048` accounted in UMA admission) saving the `30.19 MiB` GDP state and `6,436 B/tok` DSA KV at both system/tools `cache_prefix_tokens` and full prompt completion (with in-slot resume retaining committed output tokens).
  - Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `CRUCIBLE_EXACT=0`, `26,687`-token OpenAI HTTP check): cold TTFT **`25.798 s`**, append TTFT **`0.152 s`** (`26,728` prompt, `26,718` cached), and branch from system+tools TTFT **`0.156 s`** (`26,688` prompt, `26,679` cached).
  - Measured live on `nemochonk_cache_gpu` (`26,718`-token prompt, `2,097,152` FP32 logits per comparison): retry TTFT **`0.014 s`** (`CRUCIBLE_EXACT=0`, cold `26.571 s`) and **`0.016 s`** (`CRUCIBLE_EXACT=1`, cold `295.346 s`), with all logits matching cold prefill bit-for-bit across append, branch, and retry in both modes.
- Enabled native `MTP-3` (`spec = 3`) by default on NemoChonk (`rust/crucible-server/src/cli/defaults.rs`; pass `--mtp-window 0` or `"spec": 0` to disable) and coupled draft and target keyed sampling noise so vendor-sampled requests (`T = 1.0`, `top_p = 1.0`, `min_p = 0.005`) get lossless target-exact speculative decode (`100,000` CPU draws match serial sampling, `TVD = 0.00217`).
  - Measured live (`n=5` alternating AR / `MTP-3` pairs, `117` zero-spill kernels, `59.83 GiB` peak RAM at `1M` ctx): Prose/code sampled **`51.44 tok/s`** (`47.4%` accepted; `48.03 tok/s` with cache recomputation) vs **`34.21 tok/s`** AR; Prose/code greedy **`49.99 tok/s`** (`47.1%`) vs **`34.30 tok/s`** AR; Math sampled **`53.22 tok/s`** (`50.9%`) vs **`34.35 tok/s`** AR.

### OpenAI `reasoning_effort` normalization on NemoChonk and DeepSeek-V4.1 fractional `mtp_bits`

- Mapped standard OpenAI `reasoning_effort` levels (`off`, `none`, `minimal`, `low` -> `low`; `medium`, `high` -> `high`; `xhigh`, `max` -> `max`) onto Mistral Tekken v15 native effort levels (`rust/crucible-server/src/api.rs`) while keeping `high` and `max` distinct.
- Parsed `quantization_config.mtp_bits` as `double` in `[0, 16]` and allowed `vision_bits` up to `16` in `engine/model/deepseekv41/config.h` and `rust/crucible-server/src/cli/formats.rs` so adaptive `1214` packs (`mtp_bits = 1.5`, native BF16 `vision_bits = 16`) load cleanly.

## v0.46.0 (2026-12-17)

### NemoChonk-Nano-95B-A7B-Preview bundled plugin (`libcrucible_nemochonk.so`)

- Added full native Strix Halo (`gfx1151`, ROCm `10.2`) text and `MTP-3` speculative inference support for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95B` total / `6.7B` active, `1,048,576` context, Tekken v15 `262,144` vocab, `32` 3-Householder GDP mixers, `8` FP8 Lightning-indexed sparse MQA layers, `28` `512`-expert `top-10` `MXFP4` MoE layers, and `3`-depth `MTP` head) in `engine/model/nemochonk/`, `engine/ffi/nemochonk_*`, `rust/crucible-chat/src/nemochonk.rs`, and `rust/crucible-server/src/cli/nemochonk.rs` (`docs/NEMOCHONK_DESIGN.md`).
- Added clean-room load-time `Q8_G64` symmetric per-`64` `int8` packing with `BF16` scales (`engine/model/nemochonk/kernels/g64.h`) for trunk linear layers and `output.weight` in default mode (`CRUCIBLE_EXACT=0`), keeping all `93B` routed experts in native lossless `MXFP4`, fusing `[wq; wk; wv; wo_gate]` (`18,432 x 3072`) per GDP layer, adding a `Q4_G64` draft head for `Propose` only (verified against full `Q8_G64` `output.weight`), and widening native GPU prefill with `ExpertPanel` and `DensePanel`.
- Preserved Mistral's official `MXFP8` (`104` scaled trunk layers) + `0-ULP` Wave32 BF16 Huffman-in-LDS (`lm_head` and `128` GDP projections: `wq`, `wk`, `wv`, `wo_gate`) exact reference path under `CRUCIBLE_EXACT=1`.
- Measured live on Radeon 8060S (`gfx1151`, ROCm `10.2`, `1,048,576` context, `59.87 GiB` peak RAM, `115` kernels with `0` scratch and `0` spills, `61.85 C` peak NVMe during benchmark and `62.85 C` across final checks):
  - Default `Q8_G64` medians (`n=4` decode, `n=3` prefill): Math AR **`34.37 tok/s`**, Math `MTP-3` **`49.97 tok/s`** (`46.6%` accepted), Prose/code AR **`34.32 tok/s`**, Prose/code `MTP-3` **`49.89 tok/s`** (`47.1%` accepted), `2K` prefill **`1,212.6 tok/s`**, `16K` prefill **`1,096.7 tok/s`**.
  - Live KL divergence across `162` rows (`262,144` logits/row) vs `CRUCIBLE_EXACT=1`: **`0.00575` nats** (`154/162` = `95.1%` Top-1).
  - Exact lossless `CRUCIBLE_EXACT=1` medians (`n=3`, measured on the `78`-kernel lossless build): AR **`25.95` / `25.99 tok/s`**, `MTP-3` **`29.13` / `31.28 tok/s`**.

### Qwen3.8-Flash-Next verified `-canon` recipe (`S0R1`)

- Enabled the verified `-canon` recipe for `qwen4_exp` (`Qwen3.8-Flash-Next`) in `rust/crucible-server/src/canon.rs`: keeps stock `T = 1.0`, `top_p = 0.95`, `top_k = 20` while enabling `think_moe_top_k = 12` with `think_moe_alpha_norm = true` (measured over `N = 400` 2x2 factorial, `1,600` scored receipts: halves tool errors from `4.0%` to `2.0%` while holding overall accuracy within `-0.25 pp` of stock and `0.00 pp` on Suite B).

### DeepSeek-V4.1-Flash mixed-`K` FP8, `SAGE-REXL3` / `external_engram.json`, sub-2-bpw EXL3 decode, and prefill speedups

- Added `F8_E4M3` + `32x32 F8_E8M0` dense projection loading, per-expert mixed-`K` EXL3 support, and `external_engram.json` sidecar support (`feat/dsv41-rexl3-mixedk-fp8`), unlocking `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw` and `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` checkpoints.
- Rewrote sub-2-bpw EXL3 Wave32 decode kernels (`engine/exl3/kernels/sub2_mul1.h` and `engine/model/deepseekv41/expert_stripe.h`, `4.26` VALU/wt at `K = 1.0` and `2.0`), measuring staged cold ABBA kernel medians (run 1 / run 2) of **`173.54 / 172.41`**, **`213.20 / 208.46`**, and **`220.61 / 216.97 GB/s`** across `K = 1.0`, `1.5`, and `2.0` (`89.9%` of DRAM peak at `K = 2.0`), with `243/243` zero-spill kernels in the merged `libcrucible_deepseekv41.so` plugin.
- Added DeepSeek-V4.1 prefill kernel and stride-planner optimizations (`perf/dsv41-prefill-v0452`) with `iu4` subnormal fallback hardening.

### Qwen4 / Flash-Next Wave32 BF16 Huffman-in-LDS and GLM-5.3 / Inkling 2 `gfx1151` silicon optimizations

- Added `0-ULP` Wave32 BF16 Huffman-in-LDS compression and vectorized `R = 2..4` GEMV (`engine/gfx1151/huffman_bf16_codec.h`, `engine/gfx1151/huffman_bf16_gemv.cuh`, gated to live `gfx1151` winners): `1.17x` to `1.18x` (`248.0 GB/s`) vs generic GEMV (`1.04x` to `1.05x` vs `Bf16HeadGemvKernel` across `R = 1..4`) on Qwen4 `lm_head`, `1.26x` on Flash-Next `gdn_out`, and `304.7 MB` RAM saved on `Qwen4-FP8` at `0-ULP` parity.
- Applied `gfx1151` stride and kernel optimizations across `GLM-5.3-Flash` and `Inkling-2-Mini` (`perf/glm5-inkling2-silicon-v0452`, `439` zero-spill plugin kernels across `259` GLM and `180` Inkling kernels, pitched KV write guards).

## v0.45.1 (2026-12-17)

### DeepSeek-V4.1 DSML `tool_sampling` BPE delimiter fix

- Fixed DeepSeek-V4.1 multi-token DSML `tool_start_ids` and `tool_end_ids` in `NativeTokenizer` (`rust/crucible-server/src/cli/native_tokenizer.rs`) by stripping the trailing `>` from the delimiter prefix (`<｜DSML｜ calls` and `</｜DSML｜ calls`).
- Live DeepSeek-V4.1-Flash BPE merges `">\n"` into single token `1018` (`>Ċ`), which previously prevented `Dsv41Sampler` and server turn counters from entering `Phase::ToolCall` when a newline followed `<｜DSML｜ calls>`.
- Both bare `>` (`32`) and merged `>\n` (`1018`) now enter and exit `tool_sampling` cleanly while `<｜DSML｜ invoke>` and `<｜DSML｜ parameter>` stay unaffected.

### DeepSeek-V4.1 cross-slot batched decode and DSpark verification

- Added cross-slot batched autoregressive decode and batched DSpark verification for `C = 2..8` concurrent streams on `DeepSeek-V4.1-Flash` (`engine/model/deepseekv41/` and `engine/ffi/deepseekv41_ffi.hip`).
- Shared dense, EXL3, MoE, Engram, `lm_head`, and DSpark MTP weight reads across active slots while preserving the untouched solo `C = 1` fast path and HIP Graph replay.
- Reused existing prefill workspace buffers across disjoint lifetimes for `0 B` of extra UMA allocation (`engine/model/deepseekv41/arena_plan.h` unchanged) and added mixed-route `think_moe_top_k` and `alpha_norm` batch support.
- Added host and GPU cross-slot batched parity suites (`tests/deepseekv41/test_deepseekv41_batched.cc` and `tests/deepseekv41/test_deepseekv41_batched_gpu.hip`).

### GLM-5.3-Flash image-aware prefix caching

- Added SHA-256 content-digest image-aware prefix and conversation caching plus partial-image encoding for `GLM-5.3-Flash` (`engine/model/glm5next/vision_cache.h`, `engine/serve/glm5next_reserved_frontiers.h`, `engine/ffi/glm5next_backend.h`, and `engine/ffi/glm5next_ffi.hip`).
- Replaced multimodal bypass resets with atomic `OpenWithImages`, mid-image boundary clamping, full 256-bit prefix digest verification, and per-chunk encoding of uncached images only.
- Fixed CLI `--vision` tower validation (`tower_fault`) to accept native BF16 vision tensors in `GLM-5.3-Flash` checkpoints without requiring a Qwen `vision_k6.safetensors` sidecar.
- Added host and GPU multimodal cache parity suites (`tests/glm5next/test_glm5next_vision_cache.cc` and `tests/glm5next/test_glm5next_vision_cache_gpu.hip`).

### Documentation and CLI help clarity (Issue `#17`)

- Clarified `--mtp-window 0` help text (`rust/crucible-server/src/cli/options.rs`) and `docs/SERVER.md`: on Qwen4 and Flash-Next, `--mtp-window 0` sets an unbounded full-prompt MTP window (send `"spec": 0` in the request JSON to disable MTP during serving), whereas on GLM-5.3 and DeepSeek-V4.1, `--mtp-window 0` disables MTP at startup.
- Documented `CRUCIBLE_EXACT=1` in CLI help and `docs/SERVER.md` for byte-exact greedy runs.

## v0.45.0 (2026-12-16)

### DeepSeek-V4.1-Flash multimodal vision and image-aware caching

- Added the 32-layer vision tower and 3x3 spatial aligner for `DeepSeek-V4.1-Flash` (`crucible serve --vision`, internal plugin `--vision 1`, `has_vision: true`, zero memory overhead when vision is off).
- Supported both dense BF16 vision weights (`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`) and split EXL3 `K=6` vision weights (`turboderp` `1.68 bpw`).
- Applied per-token MoE router `bias_vl` selection and Engram `DEAD = -1` masking across image spans, including chunks that cross image boundaries.
- Added image-aware content-digest prefix and conversation caching so follow-up turns resume past earlier images without re-encoding them.
- Enabled full OpenAI Chat, OpenAI Responses, and Anthropic Messages multimodal inputs plus unified memory accounting for the DeepSeek vision tower (`docs/DEEPSEEK_V41_VISION.md`).

### DeepSeek-V4.1 dynamic thinking MoE routing, DSML phase sampling, logprobs, and structured output

- Added thinking-only dynamic MoE routing (`think_moe_top_k` `1..=32`) and Equation 4 `think_moe_alpha_norm` on `sqrtsoftplus` and `noaux_tc` routers. This includes lossless DSpark rollback and `PhaseTenant` cache isolation.
- Added allocation-free multi-token KMP DSML phase boundary matching for `tool_sampling` (`tool_sampling_multi: 1`).
- Added `top_logprobs` (up to `20` entries at `max_tokens: 1, temperature: 0`) and `xgrammar` structured output (`json_object`, `json_schema`, and DSML structural tags) on `libcrucible_deepseekv41.so`.
- Fixed a zero-length `memcpy` UBSan issue in `engine/runtime/constraint_xgr.cc` and cleared vision slot buffers on constraint dead-end exits.

### Zero-gap CLI onboarding, native self-update, and NVMe thermal spill guard

- Added a curated 12-model catalog (`crucible models`, `crucible list`, and synced `packs.py`) for direct short-alias startup (`crucible serve qwen4`).
- Added live progress reporting, a `16 GiB` `statvfs` free-space reserve guard, and `--limit-rate` bandwidth caps to `crucible pull`.
- Added native `12h` GitHub release update checks with interactive TTY prompts and zero-Python SHA-256 verified self-update (`crucible update`, `--check`, and automatic rollback).
- Added guided multi-family `crucible setup`, conservative automatic `--state-dir` spillover selection, and a `73 C` NVMe sysfs thermal pause for `state_disk.h` background spills.
- Updated `README.md`, `docs/QUICKSTART.md`, and `docs/UPDATES.md` with the quickstart spotlight and native update flow.

### Wide-mixed K prefill groups

- Grouped wide-mixed fused prefill items by width class (`K6`, `K3..5`, `K7`, `K8`) so packs such as `Vemloir/Qwen3.8-Flash-Next-sc-exl3-4.05bpw` run fused prefill at full speed (PR `#103`, closes `#102`).
- Added startup detection for non-fuseable `K7`/`K8` groups in `engine/model/flashnext/prefill_wide.h` so `ChoosePrefillRows` selects the safe small-row path at load time.

## v0.44.33 (2026-12-16)

### Flash-Next MoE stream-grid decode speedup

- Extended single-launch `MoeSgStageKernel` to `R = 5` on `Qwen3.8-Flash-Next` while `Qwen4-35B-A3B` keeps `R = 4`.
- Switched Flash-Next stream-grid MoE (`MoeSgStageKernel` and unfused `MoeSgKernel`) from `D = 5` to `D = 2`.
- Added 1-pass `F16RouterSplit5Kernel<5>` and `F16RouterSplit5Kernel<6>`, and calibrated `DraftCosts::Default()`.
- Applied all seven `v0.44.32` review follow-ups (`LookupIndex::MemoryBytes()`, defensive `LaunchF16RouterSplit5` guards, sysfs string sanitization, `doctor` NVMe `OverflowError` handling, and doc updates).
- Measured paired four-prompt ABBA throughput on `Qwen3.8-Flash-Next` (`4.05 bpw`) against `v0.44.32` on Radeon 8060S (`gfx1151`, ROCm 10.2):
  - `ar_greedy`: `+1.01%` (`43.23` to `43.66 tok/s`).
  - `mtp7_greedy`: `+2.57%` (`82.93` to `85.06 tok/s`).
  - `mtp7_vendor`: `+2.29%` (`82.39` to `84.28 tok/s`).
  - `mtp7_t10_k20`: `+2.01%` (`80.25` to `81.87 tok/s`).
  - `mtp7_t10_k0`: `+2.18%` (`77.94` to `79.63 tok/s`).
  - `tool_list`: `+1.86%` (`80.67` to `82.17 tok/s`).
  - `C=8 mtp7_vendor`: `+1.31%` (`158.83` to `160.91 tok/s`).

### DeepSeek-V4.1 prefix and conversation caching

- Implemented `Dsv41PrefixSnapshot`, `ResolveDsv41PrefillPlan`, and `BatchConversationCache` integration for `DeepSeek-V4.1-Flash` (GitHub Issue `#89`).
- Added in-slot prefix reuse, end-of-turn DSpark KV synchronization, strict 64-hex `tenant` parsing, and cache telemetry on `opened` and `done` events.
- Enabled automatic default conversation cache fitting on 96 GB and 128 GB hosts (`2048` to `1024` to `0 MiB`).
- Measured live `DeepSeek-V4.1-Flash-1214` (`1.60 bpw`, `1M` context, `~8.8K`-token prompts) against `9.796 s` cold TTFT (`8,752` prompt tokens):
  - In-slot continuation: `0.332 s` (`29.5x` faster).
  - Shared-prefix branch from host RAM: `0.688 s` (`14.2x` faster).
  - Full host-RAM restore: `0.311 s` (`31.5x` faster, `1.7 ms` restore).
  - Thinking-stripped follow-up via `cache_prefix_tokens`: `0.241 s` (`41.1x` faster than `9.899 s` cold thinking-on TTFT; `40.6x` faster than `9.796 s`).
  - Autoregressive continuation from a DSpark snapshot: `0.258 s` (`37.9x` faster).
- Verified 100% identical outputs under `CRUCIBLE_EXACT=1` across all six cold, in-slot, and host-RAM modes for AR and DSpark.

### Temp-env startup guard and `q8-q4_1` KV precision guidance

- Added fail-fast validation for `TMPDIR`, `TEMP`, and `TMP` in `crucible serve` and `crucible-server serve` (GitHub Issue `#17`). Missing, non-directory, or inaccessible paths exit with code `2`, preserving non-UTF-8 values through `vars_os()`.
- Added stderr warnings in `crucible setup` and a `temp-env` check in `./crucible doctor` that blocks `start` (`EX_CONFIG`).
- Documented the verified `Qwen4-35B-A3B` `q8-q4_1` KV precision audit and CLI guidance in `docs/LONG_CONTEXT.md` and `--kv-cache-dtype` help text.

### Prebuilt GHCR runtime container

- Added lightweight runtime-only `Dockerfile.ghcr` (`ubuntu:24.04` with `amdrocm-runtime10.2`, `482.2 MiB` compressed / `1.55 GiB` uncompressed) and `.github/workflows/ghcr.yml` publishing `ghcr.io/jaedync/crucible-strix-halo:<tag>` and `:latest` on release (GitHub Issue `#100`, PR `#104`).
- Documented rootless Podman and Docker examples with GPU device group guidance in `docs/DOCKER.md`.

## v0.44.32 (2026-12-16)

### Draft timing counters

- Exposed `draft_n`, `draft_n_accepted`, and `draft_rounds` in the response `timings` object across streaming and non-streaming completions (PR `#98`).
- Emits these counters only when speculative verification runs (`draft_n > 0` and `draft_rounds > 0`).

### Flash-Next solo decode kernel and draft-path optimizations

- Added `F16RouterSplit5Kernel<1,2,3,4,8>` for Flash-Next routing (`1.18x` to `1.60x` faster router GEMV on `gfx1151`, max abs diff `1e-6`, `0-ULP` batch invariance).
- Added a dead-row skip in `HcQ8WmmaDotsKernel` that preserves 0-ULP batch invariance across `R=1..32`.
- Added a top-64 proposer fast path for unrestricted sampling (`top_k == 0`) while keeping exact full-vocabulary target verification. Across a four-prompt `Qwen3.8-Flash-Next` (`4.05 bpw`) ABBA check against `v0.44.31`, `mtp7_t10_k0` rose `+4.90%` in default mode (`69.03` to `72.41 tok/s`) and `+3.71%` in `CRUCIBLE_EXACT=1` mode (`63.11` to `65.45 tok/s`, `16/16` bit-identical digests across all four presets), while `mtp7_greedy`, `mtp7_vendor`, and `mtp7_t10_k20` stayed within `-0.20%` to `+0.66%`.
- Added list-spliced prompt lookup with `ByteLevel` vocabulary classification and calibrated `DraftCosts::Default()` for the `4.05 bpw` checkpoint.
- Added regression tests for fence-glued `<tool_call>` tags across whole and streamed parsers.

### Operational hardening and diagnostics

- Fixed protected hot-large eviction order in `slot_lru` so active hot-large slots evict by oldest activity (`PROPTEST_CASES=10000`).
- Required `model.safetensors.index.json` for numbered shards and required complete DeepSeek Engram tables during Hugging Face snapshot validation.
- Added read-only NVMe SMART health checks (`nvme-health`) and optional `--nvme-read-check` sequential throughput checks (`nvme-read-rate`) to `./crucible doctor`.
- Guarded `engram_reader.h` wide-row cache indexing (verified under ASan and UBSan).
- Added typed `SuffixError` handling in `modifiers.rs` and made DeepSeek Engram projection sizing config-driven.
- Refreshed `docs/DEEPSEEK_V41_DESIGN.md`, `docs/THIRD_PARTY.md`, and the `docs/LONG_CONTEXT.md` anchor.

### Release numbering policy

- Documented the `v0.<train>.<fix>` semantic numbering policy in [Updates](docs/UPDATES.md#release-numbering).

## v0.44.31 (2026-12-15)

### Native DeepSeek-V4.1-Flash-1214 support

Crucible now serves the MIT `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` checkpoint (`4c50e518`) natively on `gfx1151`.

- Added `K=1` (`1.0 bpw`) EXL3 kernels and asymmetric `(K_gu, K_dn)` MoE support (`(1, 2)`, `(1.5, 2)`, `(1.5, 2.5)`).
- Added streaming for split `engram-00001-of-00002.safetensors` and `engram-00002-of-00002.safetensors` shards and on-load FP8 `32x32` `wkv` expansion. Hub downloads now allow Engram shards up to 256 GiB.
- Compiled all 194 `libcrucible_deepseekv41.so` kernels with ROCm 10.2 and zero register spills.
- Measured five-pair medians on a 128 GB Radeon 8060S (`gfx1151`, see [Benchmarks](docs/BENCHMARKS.md#deepseek-v41-flash-v04431)):
  - Greedy decode: 20.68 tok/s AR and 31.42 tok/s DSpark 5 (+51.63% median paired change).
  - Sampled decode: 19.47 tok/s AR and 25.71 tok/s DSpark 5 (+32.09% median paired change).
  - Cold AR prefill: 849, 923, 930 and 894 tok/s at 2K, 8K, 16K and 64K.
- Verified live 262,144-token passkey retrieval (`61546638` across 262,191 KV positions) and live 1,048,576-token (`1M`) slot allocation (897.09 MiB, 8.88 GiB free HIP memory).
- Verified coding and parallel DSML HTTP requests with a 4,096-token output limit and zero parser errors.
- In exact mode (`CRUCIBLE_EXACT=1`), AR and DSpark 5 matched all 4,136,960 logits at 0 ULP and all 7 rollback lengths across two prompts (14 comparisons). In default fast-math mode, greedy AR and DSpark 5 can diverge on long sequences (all 10 greedy 80-token pairs diverged). Set `CRUCIBLE_EXACT=1` when greedy tokens must match across speculation widths.

### DeepSeek-V4.1 native FP4/FP8 KV cache, host Engram cache and parallel DSML

- Replaced BF16 KV storage with native `FP4-KV g16 E4M3`, `FP4-Idx g32 UE8M0` and `FP8-Win` rows. One `1M` slot uses 897.09 MiB instead of 3.13 GiB (3,209.80 MiB).
- On 1017 at 8K and 24K, the packed cache achieved 0.0 mean and max KL with 512/512 byte-identical continuation rows against BF16 KV.
- Added a bounded 254 MiB four-way host Engram row cache. It cut Engram file `pread` syscalls and bytes by 67.60% on 1017 and reached an 81.37% hit rate on 1214.
- Skipped non-logit routed rows in layer 39 during default prefill (0 ULP across 8,273,920 logits against full routing).
- Expanded batch queue admission from 1,000,000 to 1,048,576 tokens when configured context exceeds one decimal million.
- Aligned parallel DSML parsing with `deepseek-recipe 0.2.0` (`75` complete cases and `38,050` byte-split streams matched).

### Standalone composable slugs, capabilities, live load and verified Qwen4 `-canon`

- `crucible serve` now advertises `<id>[-canon][-loop][-ablit]` and keeps `-abliterated` and `-looped` as input aliases.
- `/v1/models` reports per-model `capabilities` (`phase_sampling`, `think_moe_top_k`, `ablate`, `loop`, `canon`, `vision` and `active_modifiers`).
- `/health` reports live `active` and `queued` request counts without blocking on the worker lock.
- Added the first verified `-canon` recipe for `Qwen4-35B-A3B` (`qwen4_moe`) from the `N = 400` (`1,600` scored receipts) 2x2 factorial evaluation. Against stock `S0R0`, `S1R1` increased solves per million generated tokens by 19.9% (+79.3, 95% CI `[+29.2, +136.8]`), cut mean generated tokens by 14.3% (-229.6, 95% CI `[-376.8, -89.3]`), and cut mean thinking tokens by 15.4% (-218.4, 95% CI `[-365.3, -79.5]`). The +1.75 pp pass-rate lift (64.00% to 65.75%, 95% CI `[-1.75 pp, +5.25 pp]`, McNemar `p = 0.39`, Holm `p = 1`) is directional. Tool fallback fell from 0.50% to 0.00% (combined malformed or fallback stayed 6.50%). In v0.44.31, only `qwen4_moe` carries a verified canon recipe.

### Review corrections from v0.44.30

- `Dsv41DeviceState::Release()` now clears `pending_decoder_begin`.
- Updated the DeepSeek benchmark links in `README.md` and `docs/RESULTS.md`.
- Clarified GLM-5.3 `<think>` behavior in `docs/SERVER.md` and separated the DeepSeek `1M` native context limit from verified length (262K passkey retrieval verified, `1M` slot allocation verified).

## v0.44.30 (2026-12-15)

### DeepSeek-V4.1-Flash prefill

The 1017 EXL3 checkpoint (1.68 bpw) processed prompts more than 2.2 times as fast at 8K, 16K and 64K.
With `CRUCIBLE_EXACT=0` (default), layers 0 through 19 process every row. Layer 20 writes global KV and index keys for every row.
Layers 20 through 39 compute decoder outputs for the last 140 rows of long prompts. **This approximation can change generated tokens.**
Set `CRUCIBLE_EXACT=1` to run all 40 layers on every row.

The Flash32 kernel processes 64 attention heads in tiles of 32. Prefill packs intermediate values and splits large expert groups.
All 171 DeepSeek kernels compiled with ROCm 10.2 had zero spills.

[Six paired trials](docs/BENCHMARKS.md#deepseek-v41-flash-v04430) compared the v0.44.29 and v0.44.30 code in ABBA order on a Radeon 8060S.
The table gives median prefill rates in tok/s. We disabled profiling for the 2K row. Five of six requests exceeded 1,000 tok/s there.

| Prompt | v0.44.29 | v0.44.30 |
|---|---:|---:|
| 2K | 506.2 | 1,003.0 |
| 8K | 490.3 | 1,097.5 |
| 16K | 481.4 | 1,108.2 |
| 64K | 452.6 | 1,057.8 |

The faster path had zero stalls, a maximum progress gap of 2.49 s and peak prefill GTT use of 113.38 GiB.
One-stream decode changed by less than 0.6% in each paired median. All 5,760 token IDs matched at the same draft width.
Median greedy / sampled rates were 21.91 / 20.85 tok/s for AR.
DSpark 3 reached 27.60 / 27.46 tok/s and DSpark 5 reached 28.54 / 26.32 tok/s.
We rounded the sampled AR median of 20.845445 tok/s directly to 20.85 for two decimal places and 20.8 for one.

On real text, the 8K and 24K prompts each had a 256-token continuation. Mean KL divergence from full prefill was 0.001878 and 0.000966, respectively.
The top prediction matched at 255/256 and 249/256 positions. Restored prefixes reproduced all 66,191,360 cold continuation logits.
In a separate exact-mode comparison, all 8,273,920 logits matched the control at 0 ULP.

### Serving

- The scheduler excludes routed prompts and non-stock addons from cold prefill batches. This avoids a wait of up to 8 ms and preserves decode interleaving.
- The server skips background tool-tail extensions for requests with `think_moe_top_k`. The engine cannot save those tails.
- When a phase boundary cuts a draft chain, the decoder also removes the unused margin buckets.
- The [server guide](docs/SERVER.md) explains which expert count applies to prompts with reasoning on or off.

## v0.44.29 (2026-12-15)

### Sampling and expert routing

- All five plugins support three phases: Thinking, Output and ToolCall. Use `output_sampling` after thinking ends and `tool_sampling` inside a tool call. Only committed tokens change the phase.
- On Qwen4, Flash-Next, GLM-5.3 and Inkling-2, set `think_moe_top_k` from 1 to 32 to change the expert count during thinking. Set `think_moe_alpha_norm=true` to keep the native denominator in Eq. 4 of arXiv:2612.13386. Output and tool calls use the native expert count.
- DeepSeek-V4.1 uses six experts. The server returns HTTP 400 for a routing override or for tool sampling with multi-token DSML delimiters.

### Qwen4 MTP-7 throughput

Wide batches bypass the GDN split. When capacity permits, each speculative stream gets one draft before lookup matches get extra rows. The scheduler groups short cold prompts for prefill.

Six paired runs compared v0.44.28 with the batch changes. The table shows median decode rates in tok/s (greedy / sampled).

| Checkpoint | Streams | Before | After |
|---|---:|---:|---:|
| 4.08 bpw HQ | 16 | 412.1 / 404.4 | 525.7 / 476.6 |
| 4.08 bpw HQ | 12 | 372.8 / 357.9 | 434.7 / 418.0 |
| ProCreations 4.5 bpw | 16 | 374.4 / 382.4 | 435.4 / 409.6 |

### Corrections

- Batched prefill now completes each short prompt through its first token or terminal event. This includes splits at expert limits, replay boundaries and prefix copies.
- Scheduler tests synchronize paired submissions before dispatch. Both scheduler modules passed 50 consecutive sanitizer runs.
- DeepSeek invalidates Engram slots before a resize and updates the generation before it wakes workers. Sparse attention now uses `size_t` for offset products.
- GLM ranks nonfinite head blocks last. EXL3 bypasses head screening for nonfinite scales.
- The Inkling guide explains the `CRUCIBLE_` prefix for screening switches.

## v0.44.28 (2026-12-14)

### DeepSeek-V4.1-Flash

- On the 1017 EXL3 1.68 bpw checkpoint, cold prefill reached 475.2 tok/s at 16K and 450.6 tok/s at 64K.
- One stream decoded at 21.9 / 20.8 tok/s with autoregressive (AR) decoding and 28.5 / 26.3 with DSpark 5 (greedy / sampled). See [measurements and rounding](docs/BENCHMARKS.md#deepseek-v41-flash-v04428).
- The signed-byte WMMA indexer preserved the logits bit for bit. It reduced index time per 256 rows from 254.07 to 14.30 ms at 16K (17.77x). The attention core took 2.04 ms at 16K and 2.05 ms at 64K per decode step.
- Prefill returns control after each chunk. HIP graphs cover one to six rows and use the live key count on replay.
- The plugin fuses six Engram rows and uses a phase-matched 4/2 MoE split. It restores Engram history on rollback.
- At session start, the server builds `engram_token_map` from the tokenizer. Engram uses this map to hash token n-grams for every request.

### Output projection and shared GPU code

- All five plugins support `CRUCIBLE_HEAD_SCREEN`. A 2-bit projection selects blocks. The plugin scores those blocks again with the original EXL3 weights. Exact mode (`CRUCIBLE_EXACT=1`) and unsupported sampling settings use the full head. Set `CRUCIBLE_HEAD_SCREEN=0` to disable screening.
- In paired runs, Qwen4 (ProCreations 4.5 bpw, `K=8`) gained 12.5% with sampled AR and 15.5% with 16 greedy MTP-7 streams. Flash-Next gained 5.5% with greedy AR. Single-stream AR gained about 4.5% on Inkling-2-Mini Sage and 2.0% on GLM-5.3-Flash. DeepSeek screens eligible K=6 heads for greedy and bounded top-k requests.
- The plugins share load, dot product, channel stagger and wave transform code in `engine/gfx1151/`. In isolation, the refactor preserved `.text` and `.rodata` byte for byte in all 81 GPU images.

### Corrections

- Flash-Next now uses the decode reduction order for exact loop verification at `T=2` with 16 or more packed rows.
- The Rust memory planner includes runtime `--moe-top-k` overrides in the UMA budget.
- The installer uses the default `python3` for updates when it meets the Python 3.12 minimum.
- GLM-5.3 checks `NumericsExact()` before it uses WMMA for dense index projections.
- `GdnVerifySplit` enforces `kSpecSpanMax` for each span independently of the replay row count.

## v0.44.27 (2026-12-14)

Release v0.44.27 adds `DeepSeek-V4.1-Flash` (`libcrucible_deepseekv41.so`) as the fifth bundled Crucible model plugin. The release updates the installer, updater, and bundle verification bridge for five-plugin upgrades and rollbacks. The core engine (`engine/engine.hip`) and the four existing model plugins (`qwen4`, `flashnext`, `glm5next`, `inkling2`) stay unchanged from v0.44.26.

### DeepSeek-V4.1-Flash 5th bundled plugin (`engine/model/deepseekv41/`, `engine/ffi/deepseekv41_*`, `rust/crucible-chat/`, `rust/crucible-server/`, `tests/deepseekv41/`)

- Added the standalone `libcrucible_deepseekv41.so` plugin for the 40-layer `DeepseekV41ForCausalLM` architecture with EXL3 (`K=1.5..8`) and dense tensor support.
- Added a bounded streaming shard loader (`<= 64 MiB` host staging, `1` open shard file descriptor) and overlapped NVMe Engram `pread` streaming with `POSIX_FADV_RANDOM`.
- Sized the `1.68bpw` checkpoint layout for 128 GiB UMA systems: `110.655 GiB` GPU text weights (`114.350 GiB` with DSpark) plus `188.833 GiB` NVMe-streamed Engram tables (`ngram_embedding.safetensors`), excluded from GPU VRAM accounting in `uma_fit.rs`.
- Added on-the-fly FP64 rotary position embeddings (`512 B`), shifted 4-stream Hyper-Connections, shared-KV latent attention with grouped `wo_a` output projection, and the two-level sparse indexer.
- Added the `deepseek-recipe` prompt encoder and spaced DSML chat and tool-call parser in `rust/crucible-chat/src/deepseekv41/`.
- Added the DSpark 3-layer speculative drafter (`mtp.0..2`) with 0-ULP state rollback.
- Added `ClampGridDimY` (`<= 65535`) grid-stride bounds on high-`top_k` DeepSeek-V4.1 MoE prefill kernels (`M-R3-3`) with 64-bit block-count indexing.
- Verified on `gfx1151` (ROCm 10.2) across synthetic and PyTorch-reference weights: `76/76` zero-spill kernels (`0` scratch, `0` VGPR spills, `0` SGPR spills), sole `crucible_plugin_v1` symbol export, `CRUCIBLE_EXACT=1` synthetic GPU parity, `AR vs DSpark verify_step exact_match=1`, Engram `pread`, and in-process `dlopen` server execution.
- Real-weight `1.68bpw` checkpoint testing requires approximately `300 GiB` of disk (`110.7 GiB` GPU shards plus `188.8 GiB` NVMe Engram). Verification as of v0.44.27 covers all 76 kernels, Engram `pread`, DSpark verification and rollback, high-`gridDim.y` MoE prefill bounds, and server `dlopen` end to end on `gfx1151` against synthetic and PyTorch-reference weights.

### Five-plugin installer, updater, and bundle upgrade bridge (`tools/release_engine.py`, `tools/crucible_cli/`, `install.sh`, `tools/build_release_plugins.sh`, `Dockerfile`, `Makefile`, `CMakeLists.txt`)

- Added `deepseekv41` (`libcrucible_deepseekv41.so`) to `FAMILIES`, the unified Linux release archive, `tools/build_release_plugins.sh`, `Makefile`, `CMakeLists.txt`, `Dockerfile`, and Rust CLI plugin discovery.
- Added opt-in prior-bundle SHA-256 verification (`allow_prior_bundle=True` in `tools/crucible_cli/release.py` and 4-arg `status` fallback in `install.sh`) so piped `install.sh` upgrades 4-plugin `v0.44.21..v0.44.26` installs to 5-plugin releases cleanly with automatic rollback.
- Added TDD regression tests for 4-to-5 plugin upgrade and rollback, 5-to-6 forward compatibility, real 4-plugin bridged upgrades, and tampered-binary rejection.

## v0.44.26 (2026-12-14)

Release v0.44.26 delivers silicon-calibrated kernel breakthroughs across GLM-5.3-Flash and Qwen4-35B-A3B alongside comprehensive installer and updater hardening. GLM-5.3-Flash lifts `16K` prefill by `+19.50%` (`561.28 -> 670.75 tok/s`) and `coding_edit` throughput by `+36.8%` (`32.27 -> 44.13 tok/s`; pure decode `+48.7%` to `64.1 tok/s`) on `tekosML 91GB`, and lifts `coding_edit` by `+28.9%` (`32.80 -> 42.28 tok/s`) on `sc_2.60bpw` while cutting per-slot KDA rollback memory by `65.1 MiB/slot`. Qwen4-35B-A3B adds WMMA DFlash2 drafting, split GDN verify (`R >= 2`), and fused hi+lo WMMA HC (`R >= 7`), lifting `DF2-S13` on `4.08bpw-hq` by `+5.37%` (`166.35 -> 175.28 tok/s`) and `DF2` on `ProCreations 4.5bpw` by `+4.16%` (`155.80 -> 162.29 tok/s`), and cutting `ProCreations 4.5bpw` MTP-7 per-pass time by `-3.15%`. Updater hardening fixes the Python 3.13/3.14 piped `/dev/tty` prompt crash reported in issue #91 and delegates release archive staging to the verified target tag's `bundle.py` for forward-compatible plugin upgrades.

### GLM-5.3-Flash MTP-7, StackedDraft k<=15, split-K WMMA MLA, native F16 indexer, and LDS decode kernels (`engine/model/glm5next/`, `engine/ffi/glm5next_ffi.hip`, `tests/glm5next/`)

- Added adaptive MTP-1..7 drafting with confidence early-stop, `StackedDraft` up to `k <= 15` with `C=4` slack donation, replay-based KDA rollback (`-65.1 MiB/slot`), Shared-KV Split-K 64-head BF16 WMMA sparse MLA, device-position sparse DSA, and `T = 1..16` HIP graphs.
- Added native F16 `indexer.wq_b` execution (`-151 MB` RAM and `-600 ms` per 2K chunk on `tekosML 91GB`), dead indexer skip, LDS cooperative decode kernels, and `K=2.5` dedup alignment.
- Measured vs `v0.44.25` on `gfx1151` (ROCm 10.2): on `tekosML 91GB`, `16K` (`18,705` tok) prefill rose `561.28 -> 670.75 tok/s` (`+19.50%`, `33.33 -> 27.89 s`), `coding_edit` rose `32.27 -> 44.13 tok/s` (`+36.8%`; pure decode `43.1 -> 64.1 tok/s`, `+48.7%`), `conc_c4` rose `31.90 -> 35.05 tok/s` (`+9.9%`), `thinking_greedy` rose `34.55 -> 37.08 tok/s` (`+7.3%`), `thinking_sampled` rose `31.69 -> 32.92 tok/s` (`+3.9%`), `ar_c1` rose `17.73 -> 18.38 tok/s` (`+3.7%`), and `long_3k_spec` rose `8.97 -> 10.01 tok/s` (`+11.6%`). On `sc_2.60bpw`, `coding_edit` rose `32.80 -> 42.28 tok/s` (`+28.9%`), `thinking_greedy` rose `35.15 -> 37.58 tok/s` (`+6.9%`), `coding_gen` rose `26.41 -> 27.58 tok/s` (`+4.4%`), and `long_3k_spec` rose `9.82 -> 10.42 tok/s` (`+6.1%`); all 9 workloads improved or matched `v0.44.25`.
- Verified `CRUCIBLE_EXACT=1` `0`-byte diff across `base AR`, `cand AR`, and `cand spec=7` on `tekosML 91GB` (48 tokens), both GPU parity and E2E suites (`test_glm5next_gpu_parity.hip` and `test_glm5next_e2e_synthetic.hip` in default and `CRUCIBLE_EXACT=1` modes), and both host unit suites (`test_glm5next_config_arena.cc` and `test_glm5next_sampled_drafts.cc`).

### Qwen4-35B-A3B silicon-calibrated WMMA DFlash2, split GDN verify, and hi+lo WMMA HC (`engine/layers/`, `engine/runtime/`, `engine/engine.hip`, `tests/`)

- Added single-pass WMMA `DFlashQ4Wmma`, `DFlashSlidingAttnGqa`, and DFlash2-only `DraftQ2Wmma` (`n = 3..16`) with 2-wide `DraftQ2TileVecKernel<1|2>` (`n = 1..2`), keeping `DraftQGemvKernel` for MTP (`n = 1`) and Flash-Next.
- Added 128-block column+key-split `GdnVerifySplitKernel` gated to `R >= 2` (leaving `R = 1` Solo AR on 32-block `GdnVerifyKernel` to preserve concurrent Lookahead MALL prefetching) and fused 2-launch `HcQ8WmmaHiLo` gated to `R >= 7` (keeping `R = 1..6` on scalar `LaunchHcQ8Rows`).
- Measured paired ABBA vs `v0.44.25` on `gfx1151` (ROCm 10.2): on `4.08bpw-hq`, `DF2-S13` rose `166.35 -> 175.28 tok/s` (`+5.37%`), `DF2` rose `170.24 -> 176.62 tok/s` (`+3.75%`), `MTP7` rose `129.80 -> 131.14 tok/s` (`+1.03%`), and `AR` rose `74.60 -> 74.97 tok/s` (`+0.50%`). On `ProCreations 4.5bpw`, `DF2-S13` rose `152.03 -> 158.38 tok/s` (`+4.18%`), `DF2` rose `155.80 -> 162.29 tok/s` (`+4.16%`), `AR` held `64.39 -> 64.24 tok/s`, and a 10-prompt paired `MTP7` suite (`1,600` tokens) reduced per-pass latency by `-3.15%` (`24.11 -> 23.35 ms/pass`, pooled `122.91 -> 123.46 tok/s`). Verified `CRUCIBLE_EXACT=1` `0`-byte diff across `AR` and `MTP7`.

### Forward-compatible updater delegation, piped TTY fix, and source-build alignment (`tools/crucible_cli/`, `install.sh`, `tools/`, `docs/`, `tests/`)

- Fixed the Python 3.13/3.14 piped `/dev/tty` prompt crash (`io.UnsupportedOperation: File or stream is not seekable`) in `tools/crucible_cli/host.py:_tty_prompt()` by replacing `os.fdopen(fd, "r+")` with separate `"r"` and `"w"` descriptors via `os.dup()`, and forwarded `<"$(tty_file)"` in `install.sh` `cmd_update()` and `upgrade_legacy()` (issue #91).
- Delegated release archive naming, verification, and installation in `tools/crucible_cli/update.py` to the verified `stage/tools/crucible_cli/bundle.py` after commit and ancestry checks, with symlink, realpath, and member path-traversal refusals, `.crucible/serve.sh` layout refresh, and one-time `install.sh` bridge hints on staging failure.
- Hardened `install.sh` `needs_legacy_upgrade()` and static AST-only `bundle_tool compat` to handle pretty-printed format-1, missing, or corrupt `release.json` records and future schema changes, aligned `tools/crucible_cli/steps.py`, `tools/release_make.sh`, `tools/update.sh`, and `tools/update_selftest/selftest.py` with unified `build/crucible` and format-2 bundles, and removed stale update-check and timer docs claims.
- Added TDD regression suites covering 4-to-5 plugin upgrades and rollback, non-seekable PTY prompts without descriptor leaks, symlink/traversal refusals, and legacy `install.sh` bridging.

## v0.44.25 (2026-12-14)

Release v0.44.25 delivers four verified upgrades across the Qwen4-35B-A3B and Qwen3.8-Flash-Next engine and server stack. Multi-K stream-grid MoE kernels raise Qwen4-35B-A3B throughput up to `+4.05%` on `4.08bpw-hq` Solo AR (`75.08 tok/s`) and `+10.01%` on `ProCreations 4.5bpw` `C=16` MTP-7 (`416.18 tok/s`). Per-slot fixed GDN and PLE slab coalescing saves `64.00 MiB/slot` (`998.00 MiB` at `C=16`) on Qwen4 and `42.00 MiB/slot` (`672.00 MiB` at `C=16`) on Flash-Next. New EXL3 width and sharded PLE loaders unlock `Mia-AiLab Qwen4 v2-24GB/16GB` and `Vemloir Flash-Next` checkpoints. Six concurrency fixes harden slot LRU retention, HTTP outcome ordering, and PLE memory budgeting.

### Multi-K stream-grid MoE and Qwen4 R=1..16 tuning (`engine/layers/`, `engine/engine.hip`, `CMakeLists.txt`, `tests/`)

- Expanded persistent stream-grid `MoeSgKernel` (`R = 2..32`) and single-launch `MoeSgStageKernel` (`R = 1..4`, exact silicon crossover `kMoeSgStageMaxR = 4`) from `(4, 6)` to seven EXL3 width pairs: `(4, 6)`, `(4, 8)`, `(5, 8)`, `(6, 8)`, `(3, 7)`, `(35, 7)`, and `(4, 7)`.
- Added `SgWtChunk<K>`, `MoeSgUnitK8` (in-register 4-tile `b64` loads with `v_permlane16` window recovery and zero weight LDS), `MoeSgUnitK4` 2-half `P[2][4]` register split and `MoeSgUnitStaged<K>` single-tile `P[4]` decode (keeping VGPRs at or below 168 with 0 spills), Qwen4 `D = 2` routed depth, coalesced per-wave LDS K6 staging at `R = 1..2`, grid caps (`40` at `R = 1`, `50` at `R = 2..8`, `60` at `R = 9..32`), and split `decode_moe_sg_k8_tu.hip` and `decode_moe_sg_k7_tu.hip` translation units.
- Added explicit `kr == kr_dn` guards across `MoeSgSupportedWidths`, `MoeSgModeSupportsWidths`, `MoeSgStageEligible`, `MoeSgStageOn`, `MoeSgOn`, `MoeFusedLaunch`, and `LaunchMoeQ4OrSg` so split-routed layers always route to `MoeFusedKernelWide`.
- Measured paired ABBA vs `v0.44.24` on `gfx1151` (ROCm 10.2, `performance` profile): `Qwen4-35B-A3B` `4.08bpw-hq` Solo AR `72.15 -> 75.08 tok/s` (`+4.05%`), Solo MTP-7 `111.90 -> 114.20 tok/s` (`+2.06%`), Solo DFlash2 `128.26 -> 130.33 tok/s` (`+1.61%`), and `C=16` MTP-7 `496.45 -> 496.30 tok/s` (`-0.03%`). `ProCreations 4.5bpw` measured Solo AR `63.18 -> 64.45 tok/s` (`+2.01%`), Solo MTP-7 `108.26 -> 112.49 tok/s` (`+3.91%`), Solo DFlash2 `107.42 -> 111.28 tok/s` (`+3.59%`), and `C=16` MTP-7 `378.31 -> 416.18 tok/s` (`+10.01%`). `Flash-Next 4.05bpw` measured Solo AR `+0.13%`, Solo MTP-7 `-0.15%`, and `C=8` MTP-7 `164.38 -> 167.74 tok/s` (`+2.04%`). Verified `0-ULP` bitwise parity across `R = 1..8` and 11/11 live `CRUCIBLE_EXACT=1` checks.

### Contiguous GDN and PLE fixed-state slab coalescing (`engine/model/flashnext/fixed_state.h`, `engine/runtime/sequence_state.h`, `tests/`)

- Coalesced all owned per-slot GDN recurrent buffers (`gstate`, `ghist`, `gpend`) and `ple_ring` into one 256-byte-aligned device slab (`ScopedFixedSlab`) with overflow-checked offset planning, leak-free constructor rollback, `noexcept` borrowed-layer detach, and single-call `hipMemset` reset.
- Measured live `hipMemGetInfo` savings on `gfx1151` (ROCm 10.2): `64.00 MiB/slot` (`998.00 MiB` across 16 concurrent slots) on `Qwen4-35B-A3B` (`88,080,384 B` vs `155,189,248 B` legacy per slot, `+1.12%` vs `+78.17%` allocator overhead) and `42.00 MiB/slot` (`672.00 MiB` across 16 concurrent slots) on `Qwen3.8-Flash-Next` (`153,092,096 B` vs `197,132,288 B` legacy per slot).
- Preserved all snapshot wire formats, admission byte counts, and `CRUCIBLE_EXACT=1` outputs bit-for-bit (`0-ULP` across all `248,320` logits and all GDN and PLE state tensors).

### EXL3 v2 and split-routed format unlock, sharded PLE sidecars, and v0.44.24 hardening (`engine/exl3/`, `engine/layers/`, `engine/model/flashnext/`, `engine/runtime/`, `engine/cli/`, `rust/`)

- Unlocked `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB` and `v2-16GB` (`MoeWidths{4, 5}`, `{25, 5}`, `{4, 4}`, and `K=5` in `kPrefillMoeK6Low`) plus `Vemloir/Qwen3.8-Flash-Next-sc-exl3` split-routed widths (`MoeWidths::Split(3, 5, 8)` and `Split(35, 5, 8)` with `KRDN` in `MoeFusedKernelWide`, `kPrefillMoeK8Half = 85`, and balanced 7+7 wide TU groups).
- Added sharded `ngram_embedding-*.safetensors` PLE sidecar discovery and multi-file host mapping across `AttachCheckpointSidecars`, `Loader::HostPle`, and Rust CLI memory helpers (`uma_fit.rs`, `zero_config.rs`, `run.rs`, `hf_hub.rs`).
- Hardened `ablation_core.h` `data_offsets` overflow checks, guarded `MakeBatchAblationPass` bitmask shifts for `R >= 64`, pinned exact `LookupIndex` byte sizes (`2,621,440 B` dual-table, `1,441,792 B` single-table) with compile-time checks, and refused `--moe-top-k` and `--moe-alpha-norm` on dense checkpoints across all three CLIs (exit code 2).

### Concurrent scheduler, slot-LRU, and PLE cache-budget fixes (`rust/crucible-server/`, `engine/serve/batch_session.h`, `tests/`)

- Fixed six reproduced concurrency failures verified across `15,360` randomized schedules under ASan/UBSan/LSan and `30/30` candidate and `30/30` batched release-control live `CRUCIBLE_EXACT=1` GPU comparisons (`3,840` identical output token IDs across `60` checks): update slot history only after engine lease acceptance, budget the final configured short/full slot layout and wide-verify pending GDN rows (`CRUCIBLE_SPEC_SPAN=9..13`, 16 rows) in the PLE cache margin with saturating arithmetic, retain early HTTP tool outcomes until engine completion, keep cancelled slots cold after delayed HTTP outcomes, and prevent short shared-header helpers from displacing large resident tails while preserving small-tail affinity.

## v0.44.24 (2026-12-14)

Release v0.44.24 integrates four major upgrades across all four model families: Qwen4-35B-A3B DFlash2 Beat-Loom drafting (`+39.1%` greedy and `+36.3%` sampled non-thinking, `+32.7%` greedy and `+30.7%` sampled thinking) with a bounded host suffix lookup drafter (`+25.1%` exact coding-edit throughput to `300.77 tok/s`), Dec 7 (`1207`) MTP sidecar verification, and `</think><tool_call>` zero-newline parsing; GLM-5.3-Flash integer `K=2/3/4` MoE grouped WMMA prefill (`17.50x` faster `K=2` prefill at `T=2048`) and channel-staggered streaming decode (`1.72x` `K=2` AR, `1.51x` `K=3`/`K=4` AR) plus `F16 indexer.wq_b` fallback; Rank-2 runtime per-request abliteration across all four families, six Strix Halo host-trap checks in `crucible doctor`, and size-aware/heat-aware slot LRU with `--prompt-cache-ram-margin-gib`; and opt-in runtime MoE `top_k` override with Eq. 4 per-token `alpha_norm` (`--moe-top-k`, `--moe-alpha-norm`).

### Qwen4-35B-A3B DFlash2 upgrades, bounded host suffix lookup, Dec 7 MTP, and tool-call parsing (`engine/runtime/`, `engine/engine.hip`, `rust/crucible-chat/`, `rust/crucible-server/`, `tests/`)

- Added the exact `%next_mixed` feature tap (`DFlashCaptureMixedKernel` across decode, prefill, batched prefill, and `PersistentGdnSide` at layers `{20, 24, 28, 32, 36}`), hybrid `Q4_64` 5-layer propose-only DFlash2 body (`128.1 MB`, keeping context/KV in `Q8_64` and codebooks in BF16 for `410.2 MB` total), `98K + control` shortlist draft LM-head (`768` blocks = `98,304` tokens, keeping lossless `248,320`-token target verification), calibrated 16-slot Logistic Dinkelbach verify-width selector (`DFlashLogisticDinkelbachCount`, routing omitted HTTP `draft_q=0.30` to `0.15`), burst-gated `B=8..16` workspace (`kDFlashMaxProposals = 15`), and GPU shortlist verification on sampled DFlash2 passes.
- Measured paired ABBA vs `v0.44.23` on `Qwen4-35B-A3B` `4.08bpw HQ` (`gfx1151`, ROCm 10.2): pooled `greedy_nothink` `116.71 -> 162.37 tok/s` (`+39.1%`), `sampled_nothink` `112.04 -> 152.69 tok/s` (`+36.3%`), `greedy_think` `119.56 -> 158.62 tok/s` (`+32.7%`, `math_comb` `195.72 tok/s`, `code_refactor` `247.95 tok/s`), and `sampled_think` `111.50 -> 145.77 tok/s` (`+30.7%`).
- Replaced the unbounded `std::unordered_map` in `LookupIndex` (`engine/runtime/draft_policy.h`) with a bounded circular ring (`32,768`-token default window, flat memory under `2 MB` at `1M` context, exact `Truncate()` rollback, adaptive `StackedDraft` ahead of MTP and DFlash2). Under `CRUCIBLE_EXACT=1`, coding-edit throughput (`edit_cpp_ring`) increased `240.41 -> 300.77 tok/s` (`+25.1%`, `AL=11.357`, bit-exact vs `--spec 0`); paired ABBA coding-edit lookup lifted MTP-7 (`1207`) `208.63 -> 245.29 tok/s` (`+17.6%`) and DFlash2 `244.96 -> 257.96 tok/s` (`+5.3%`, up to `268.96 tok/s`).
- Verified official Dec 7 (`1207`) Qwen4 MTP sidecar pin (`96ea0a85`, matching `e45bb95` and `aeea6b31`): paired ABBA on `4.08bpw HQ` measured `+11.85%` greedy (`118.05 -> 132.04 tok/s`, math `+22.90%`) and `+15.51%` vendor-sampled (`111.80 -> 129.14 tok/s`, math `+27.00%`).
- Fixed `</think><tool_call>` with zero intervening newlines across `Qwen4ToolParser`, `parse_assistant_response_ids`, HTTP/SSE streaming, and C++ xgrammar `StructuralTag` constraints while keeping newline-framed code parameters safe against inline closing tags, and added regression tests for safe Qwen4 coding sampler defaults (`presence_penalty=0.0`, no implicit `T=0` lock).

### GLM-5.3-Flash integer K=2/3/4 MoE unlock and F16 indexer.wq_b fallback (`engine/model/glm5next/`, `tests/glm5next/`)

- Specialized `Glm5NextTileDecodeSched<K>` for `K=2, 3, 4` without `w2` loads or `a1` `alignbit`, enabled `K=2` in `Glm5NextExl3PrefillGemmKernel` and `wmma_ok_k`, and added token-grouped WMMA prefill kernels (`Glm5NextMoeGroupedWmmaInt4W64Kernel<K>`, `Glm5NextMoeGroupedWmmaInt8W128Kernel<K>`) plus zero-barrier channel-staggered decode kernels (`Glm5NextMoeIntArFastKernel<K>`, `Glm5NextMoeIntDedupFastKernel<K>`) with per-projection width masks and bit-exact `AR == Dedup` outputs (`CRUCIBLE_EXACT=1` decode stays on the exact GEMV path).
- Cold MALL-flushed `gfx1151` microbenchmarks (`H=4096, I=2048, K_route=8, E=288`, ROCm 10.2): `T=2048` `K=2` MoE prefill sped up `17.50x` (`499.72 -> 28.55 ms/layer`, `97.6 -> 1,708 tok/s` MoE-only), `K=3`/`K=4` `1.35x`/`1.42x` (`T=4096` `1.42x`/`1.77x`/`2.02x`); AR decode (`T=1`) sped up `1.72x` (`K=2`, `207.0 GB/s`), `1.51x` (`K=3`, `217.8 GB/s`), and `1.51x` (`K=4`, `223.0 GB/s`); MTP-3 dedup (`T=4`) sped up `1.34x`/`1.31x`/`1.32x` (`218.4 / 221.6 / 228.4 GB/s`).
- Added dense `F16` / `BF16` `indexer.wq_b.weight` fallback inside EXL3 packs (`engine/model/glm5next/pack_reader.h`) with strict mixed-layout rejection and end-to-end synthetic GPU prefill/decode parity tests.

### Rank-2 runtime abliteration, Strix Halo doctor checks, and size+heat slot LRU (`engine/layers/`, `engine/model/`, `tools/crucible_cli/`, `rust/crucible-server/`)

- Extracted shared Rank-1/Rank-2 sidecar parsing into `engine/layers/ablation_core.h` (`crucible.ablate.1`, `.2`, and `.3`), added zero-expert-touch in-place residual kernels (`AblateInplaceRank1Kernel`, `AblateInplaceRank2Kernel`), extended Rank-2 kernels for Qwen3.8-Flash-Next and Qwen4-35B-A3B (`AblateWriteRank2Kernel`, `AblateWriteAttnInRank2Kernel`, `AblateWriteMoeRank2Kernel`), and wired `CRUCIBLE_ABLATE` and `CRUCIBLE_ABLATE_MODE=request` across all four families with `0-ULP` stock invariance.
- Added six read-only Strix Halo host-trap checks in `crucible doctor` (`zfs-arc`, `ple-zfs`, `tmpfs-tmp`, `uma-gtt`, `dev-shm`, `acpi-profile`) with concrete remediation commands.
- Added size-aware and heat-aware slot eviction LRU (`rust/crucible-server/src/sched/slot_lru.rs`, preserving heat across `tool_calls` turns, resetting on `stop`/`cancelled`, scoping session keys, and passing explicit victim slots to the C++ batch engine) plus `--prompt-cache-ram-margin-gib` (`14 GiB` default in `crucible serve`).

### Opt-in runtime MoE top_k override and Eq. 4 per-token alpha_norm (`engine/layers/`, `engine/model/`, `engine/ffi/`, `rust/`)

- Added `--moe-top-k N` (`CRUCIBLE_MOE_TOP_K`, `1..=32` capped by checkpoint expert and group limits) and `--moe-alpha-norm` (`CRUCIBLE_MOE_ALPHA_NORM`, preserving the trained top-`k` denominator `Z_k(x)` per `arXiv:2612.13386` Eq. 4) across Qwen4-35B-A3B, Qwen3.8-Flash-Next, GLM-5.3-Flash, and Inkling-2-Mini with `SwitchKind::kProfile` cache isolation and `0-ULP` invariance when `top_k == native`.
- Controlled 8-prompt Qwen4-35B-A3B (`4.08bpw HQ`, thinking) benchmark: `k=16, alpha_norm=1` reduced mean thinking tokens `-8.7%` greedy (`1062.1 -> 969.9`, `7/8` pass) and `-7.5%` vendor-sampled (`1025.8 -> 948.4`; `-12.2%` on uncapped prompts vs `+9.8%` with standard renorm `k=16, alpha_norm=0`); `k=6, alpha_norm=1` cut greedy wall time `-7.2%` (`129.4 tok/s`, `7/8` pass).

## v0.44.23 (2026-12-13)

Release v0.44.23 delivers coordinated gfx1151 kernel optimizations across all four model families (GLM-5.3-Flash `+24.9%` `C=1` AR and `+19.3%` `C=1` MTP-3 sampled, Inkling-2-Mini `+23.9%` `B=8 --dflash` greedy and `+5.8%` sampled, Qwen4-35B-A3B `+11.3%` `C=16` greedy mean / `506 tok/s` peak and `+3.5%` sampled with `-6.6%`/`-5.9%` `nostall_ms_pass`, and Qwen3.8-Flash-Next `+4.4%` `16K` prefill, `+5.9%` `C=1` MTP-7, and `+6.4%` `C=8` greedy), standardizes runtime detection, CLI tooling, installer guidance, and setup documentation on ROCm 10.2+ (retiring ROCm 7.2.4 with direct guidance to `./crucible setup --private-runtime yes`), and prints complete failing test output in `rust/test_sanitized.sh`.

### GLM-5.3-Flash channel-staggered EXL3 GEMV and zero-barrier MoE K=25 (`engine/model/glm5next/`, `tests/glm5next/`)

- Added persistent staggered `b128` dense `K=6` GEMV (`Glm5NextExl3StagB128K6Kernel`, `Glm5NextSharedGateUpStagB128K6Kernel`), cooperative/staggered `K=6` decode WMMA down to `O >= 512` (`Glm5NextExl3CoopDecodeWmmaK6Kernel`, `Glm5NextExl3StagDecodeWmmaK6Kernel`), and persistent zero-barrier `K=25` MoE AR/dedup GEMV kernels (`Glm5NextMoeK25ArFastKernel`, `Glm5NextMoeK25DedupFastKernel`) for default decode (`!NumericsExact`), lifting cold `lm_head` bandwidth to `238.0 GB/s` (`96.9%` of the `245.5 GB/s` measured peak).
- Pipelined GLM verify WMMA input prefetch, specialized 5- and 7-fragment expert tails, padded expanded MLA score rows, and rotated transpose strips across LDS banks.
- Measured vs `v0.44.22` on `GLM-5.3-Flash` `sc_2.60bpw` (`gfx1151`, ROCm 10.2, `performance` profile): `C=1` AR sampled `15.91 -> 19.87 tok/s` (`+24.93%`), `C=1` MTP-3 sampled `20.48 -> 24.42 tok/s` (`+19.27%`), `C=4` MTP-3 sampled `35.45 -> 40.24 tok/s` (`+13.51%`). Preserves `CRUCIBLE_EXACT=1` bit-exactness.

### Inkling-2-Mini batched multi-stream DFlash2, specialized K=4 MoE, and GPU sampling (`engine/model/inkling2/`, `engine/ffi/inkling2_ffi.hip`, `tests/inkling2/`)

- Added batched multi-stream DFlash2 (`B=2..8` in non-exact mode) across `ProposeDFlashBatchGpu`, `CommitDFlashContextBatchGpu`, multi-row `DFlashWmmaKernel<1/2/4>`, vectorized `DFlashBlockAttnBatchKernel`, register-cached `DFlashTopKChunkKernel`, batched causal target verify (`ForwardVerifySlotBatchOnDevice`, `InklingAttnVerifySlotsWmmaKernel`), `InklingExl3Wmma64ProjKernel`, and `BatchedDFlashStep`.
- Added specialized EXL3 `K=4` MoE kernels with fused softcapped SwiGLU (`InklingRoutedExl3K4Row1Kernel`, `InklingRoutedExl3K4GroupedKernel` with `ChunkTiles=72` raising occupancy to 3 WGs/CU) with fail-closed launcher precondition guards, inline verify conv staging, and exact GPU argmax/keyed-noise sampling (`SampleLogitsOnGpu`).
- Measured 2-round ABBA vs `v0.44.22` on `Inkling-2-Mini` `SAGE 4.09 bpw` + `--dflash`: `B=8 --dflash` greedy `153.78 -> 190.59 tok/s` decode (`+23.94%`, `+20.20%` e2e), `B=8 --dflash` sampled `147.48 -> 156.09 tok/s` (`+5.84%`), `B=1 --dflash` `+1.80%` greedy / `+2.75%` sampled, `B=1` AR `+1.25%` / `+1.72%`.

### Qwen4-35B-A3B wide-verify WMMA, pipelined HC, dense Dyn32, and BF16 GDN streaming (`engine/exl3/prefill_linear.h`, `engine/layers/hc_wmma2.h`, `engine/layers/dense_rows.h`, `engine/runtime/batch_spec_forward.h`, `engine/engine.hip`)

- Added 4-tile front-order `VerifyWmmaK6FrontKernel<2>`, Split-K row-major `VerifyWmmaOutSplitK6Kernel`, single-pass `DenseRowsDyn32Kernel` (`R=17..32`), upgraded `HcQ8Wmma32` kernels (`kHcW32Ks=8`, `16 KiB` LDS, 2-stage pipelined `LoadNT`), and enabled `gdn_sc=6` streaming loads/stores for BF16 GDN at `grid.y >= 8`.
- Measured 2-round ABBA vs `v0.44.22` on `Qwen4-35B-A3B` `4.08 HQ`: `C=16` MTP-7 greedy `436.95 -> 486.40 tok/s` mean (`+11.3%`, peak `506.23 tok/s`, `-6.6%` `nostall_ms_pass`), `C=16` MTP-7 sampled `447.33 -> 463.10 tok/s` (`+3.5%`, `-5.9%` `nostall_ms_pass`).

### Qwen3.8-Flash-Next prefill QSA/GDN/MoE and concurrent decode (`engine/layers/`, `engine/exl3/`, `engine/runtime/`, `engine/engine.hip`)

- Raised Flash-Next `kDefaultPrefillJoinRows` to `3584` for single-launch `16K` prefill, compacted `GdnPrefillWyWmmaKernel` LDS to `25,856 B`, enabled 8-row `QsaUnionBuild8Kernel` + `QsaUnionStage8Kernel` (`59,536 B` LDS, `0` spills), and upgraded `PrefillMoeCombineKernel` with wave-coalesced preload and 4-deep `LoadNT`.
- Enabled BF16 GDN state default in numerics B (`gdn_sc=6` at `grid.y >= 4`, `CRUCIBLE_EXACT=1` keeps bit-exact FP32), `CRUCIBLE_DRAFT_HEAD=q2` (`n=1..8`), `Front6Kernel<1..4>`, `LinRingRowsDyn32Kernel`, `R=32` packed `C=8` MoE stream-grid with expert-ordered compaction, and coalesced 512 B `LoadNT` in `HcQ8WmmaDots`/`Mix`.
- Measured paired `A1/B1` vs `v0.44.22` on `Qwen3.8-Flash-Next` `4.05 bpw`: `16K` cold prefill `2,306.1 -> 2,408.3 tok/s` (`+4.43%`), `C=1` AR `+3.01%`, `C=1` MTP-7 greedy `71.09 -> 75.25 tok/s` (`+5.85%`), `C=8` MTP-7 greedy `163.14 -> 173.62 tok/s` (`+6.42%`), and `C=8` MTP-7 sampled `161.83 -> 168.36 tok/s` (`+4.04%`).

### ROCm 10.2+ standardization and sanitized test diagnostics (`tools/crucible_cli/`, `rust/`, `install.sh`, `docs/`)

- Retired ROCm `7.2.4` from tested runtime lists across Python CLI (`rocm.py`, `doctor.py`, `runtime.py`, `cli.py`, `steps.py`, `update.py`), Rust CLI (`rocm_setup.rs`), `install.sh`, and setup documentation (`BUILD.md`, `QUICKSTART.md`, `WHY_CRUCIBLE.md`), guiding machines on older system ROCm (such as `7.x`) to `./crucible setup --private-runtime yes` or ROCm `10.2+`.
- Updated `rust/test_sanitized.sh` to print complete failing test logs whenever any ASan/UBSan/LSan test binary fails.

## v0.44.22 (2026-12-13)

Release v0.44.22 fixes two causes of long-context GLM-5.3-Flash watchdog kills and adds silence diagnostics for Issue #83: applying the `gfx1151` runtime memory defaults (`HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_USE_SVM=0`, `GPU_PINNED_MIN_XFER_SIZE=65536`) across server startup and both `libcrucible_glm5next.so` and `libcrucible_inkling2.so`, pre-allocating concurrent GLM-5.3-Flash MTP rollback buffers at session init, and reporting lock-safe in-flight command and active slot metadata in watchdog silence logs.

### Runtime memory policy defaults and eager GLM-5.3-Flash rollback allocation (`engine/ffi/glm5next_ffi.hip`, `engine/ffi/inkling2_ffi.hip`, `rust/crucible-server/src/sched/backend.rs`)

- Added `RUNTIME_MEMORY_DEFAULTS_ENV` (`HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_USE_SVM=0`, `GPU_PINNED_MIN_XFER_SIZE=65536`) in `engine_environment` on the single-threaded server startup path (preserving any explicit user overrides) and called `crucible::SetRuntimeMemoryDefaults()` in `LoadEngineBackend` and `StartServeBackend` for both `glm5next_ffi.hip` and `inkling2_ffi.hip`, preventing KFD userptr/SVM migration stalls on large pageable transfers under tight unified memory.
- Pre-allocated concurrent MTP rollback buffers (`slots - 1`) in `Glm5NextGpuSession` construction (`MakeConcRollbacks`) rather than lazily on the first concurrent `VerifyStep`, matching `glm5next_fit.rs` startup memory budgeting.

### Lock-safe watchdog silence diagnostics (`rust/crucible-server/src/sched/`, `rust/crucible-server/src/cli/`)

- Published an `InFlightSnapshot` (`op`, elapsed seconds, and bounded active slot metadata: engine `id`, `*` in-command marker, validated `cid`, `phase`, `prompt`, `prefilled`, `gen`, and `ctx` counts) into `Shared::watch` via an RAII `InFlightGuard` in `Batch::run_command`.
- Wired `silence_detail()` through `ServeBackend`, `NativeWatch`, and `WatchTarget` so `Watchdog::tick` logs the stalled engine command and active streams without locking `Mutex<Batch>`.
- Verified with `721/721` `crucible-server` Rust unit tests (including blocked-command `silence_detail` and override-preservation tests), `cargo clippy --all-targets -- -D warnings`, `191/191` GLM-5.3-Flash and `123/123` Inkling-2 zero-spill ROCm 10.2 kernels, and `hygiene_scan.py`.

## v0.44.21 (2026-12-13)

Release v0.44.21 accelerates Inkling-2-Mini `SAGE 4.09 bpw` cold prefill by `+34.4%` to `+38.0%` (`4K: 816.2 -> 1,126.0 tok/s`, `16K: 747.2 -> 1,029.9 tok/s`, `32K: 674.8 -> 906.7 tok/s`, with all four decode workloads flat to `+0.45%`, `123/123` zero-spill kernels on ROCm 10.2 and ROCm 7.2, and `10/10` `CRUCIBLE_EXACT=1` parity), consolidates GitHub release assets from 16 files down to 2 verified files (`crucible-v0.44.21-linux-x86_64-gfx1151.tar.gz` plus `SHA256SUMS`, deterministic USTAR/gzip with schema 2 `manifest.json`), and hardens Q4_1/Q8 KV NaN propagation and snapshot `kv_layout` bounds.

### Inkling-2-Mini `+34%` to `+38%` cold prefill (`engine/model/inkling2/`, `engine/ffi/inkling2_ffi.hip`, `tests/inkling2/`)

- Replaced inline per-block WHT-128 input transforms in wide (`>= 64` rows) EXL3 prefill projections and routed MoE with once-per-matrix and once-per-expert-group FP16 pre-transform kernels (`InklingExl3WhtInProjKernel`, `InklingExl3WhtInRoutedKernel`) reusing dead workspace buffers (`ws.expert_gu` / `ws.expert_act`, zero extra VRAM) paired with 128-row `RM=8` Wave32 WMMA kernels (`119` VGPRs, `32 KiB` LDS, `0` spills) and fail-closed launcher guards.
- Raised default non-exact Inkling-2-Mini prefill chunk size from `512` to `2048` rows (`kMaxGroupedSlots` `4096 -> 16384`) and removed dynamic LDS in both `InklingMoeGroupWmmaKernel` and `InklingMoeGroupKernel` (reusing `inverse` with `0` dynamic LDS bytes so BlockFP and `CRUCIBLE_EXACT=1 --prefill 2048` stay well within 64 KiB LDS), cutting routed expert weight DRAM reads `4x`.
- Enabled zero-materialization GQA-shared `InklingAttnFlashKernel` on SWA and within-rel chunks for `n_tokens >= 64` and overlapped `K` and `V^T` LDS in `kFlashRounded` (`37,968 -> 29,856 B`) for 2 workgroups/CU occupancy, while keeping `< 64`-row prompts and DFlash `P = 7` unembed on the 32-row path.
- Live 2-round interleaved ABBA vs shipped `v0.44.20` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (ROCm 10.2, `performance` profile):
  - Cold prefill `4K`: `816.2 -> 1,126.0 tok/s` (`+37.95%`).
  - Cold prefill `16K`: `747.2 -> 1,029.9 tok/s` (`+37.84%`).
  - Cold prefill `32K`: `674.8 -> 906.7 tok/s` (`+34.38%`).
  - Decode workloads (`B=1` AR, `B=1` `--dflash`, `B=8` greedy, `B=8` sampled): flat to slightly faster (`+0.12%` to `+0.45%`).
- Verified with `123/123` zero-spill Inkling-2 kernels on both ROCm 10.2 and ROCm 7.2, `5/5` GPU tests (including new parity coverage for `slots = 16384`, `Wmma128` `K = 2..8` projection/routed tails, and end-to-end `n_tokens = 65` EXL3 prefill), `10/10` `CRUCIBLE_EXACT=1` SHA-256 parity, `6/6` ASan+UBSan CPU tests, and `6/6` dead-kernel checks.

### Single verified release archive (`install.sh`, `tools/crucible_cli/`, `tools/release_engine.py`, `tools/version_gate.py`, `docs/UPDATES.md`)

- Replaced the 16-file release layout (standalone duplicate binaries and ROCm 7.2 compatibility copies) with two deterministic files: `crucible-<TAG>-linux-x86_64-gfx1151.tar.gz` (containing `crucible`, the four `libcrucible_*.so` plugins, and schema 2 `manifest.json`) and a single-entry `SHA256SUMS`.
- Verified outer archive digest, USTAR structure (flat whitelisted regular files only; rejects traversal, symlinks, hardlinks, PAX/GNU headers, and trailing garbage), and every inner file digest in private `0700` staging before atomic placement.
- Preserved legacy install detection, atomic upgrade from `v0.44.20` and earlier via the verified tag updater, and full tree rollback if startup or smoke fails.

### Q4_1/Q8 KV NaN propagation and snapshot `kv_layout` bounds (`engine/layers/`, `engine/runtime/state_format.h`)

- Propagated any partial-wave `NaN` into `scale_h` (and `min_h` for `Q4_1`) via `__any(isnan(val))` in `QsaStoreQ4_1Head` and `QsaStoreQ8Head`, added explicit `<cmath>` include in `qsa_capture.h`, and rejected `uint64_t -> int` overflow on `kv_layout` in `SetSnapshotKvFields` and `ReadKvFields` with GPU and CPU regression tests.

## v0.44.20 (2026-12-13)

Release v0.44.20 adds opt-in hybrid `Q8` keys + `Q4_1` values QSA KV cache (`--kv-cache-dtype q8-q4_1`) for Qwen4-35B-A3B and Qwen3.8-Flash-Next (saving `9.65 GiB` vs `q8` at `C=16 256K` with `64/64` top-1 KL agreement, `12/12` `32K`/`128K` benign needle recall, `+2.34%` vs `q8` / `+6.71%` vs `fp16` on `C=16 6K` decode, `-4.6%` `128K` prefill wall time, and `0` spills across both ROCm 10.2 and ROCm 7.2), exposes live per-slot `max_model_len` and `context_length` in `GET /v1/models`, and adds `--model qwen4` support to `tools/ngram16/fetch.py` for demand-paged BF16 PLE tables.

### Opt-in hybrid `Q8` K / `Q4_1` V QSA KV cache (`--kv-cache-dtype q8-q4_1`) (`engine/layers/`, `engine/runtime/`, `rust/crucible-server/src/cli/`)

- Added asymmetric KV layout descriptor `QsaKvLayoutDesc` (`KvqLayoutDesc`, `kQsaKvLayoutQ8Q4_1 = 5`: `272 B/head` Q8_0-g32 K + `160 B/head` affine Q4_1-g32 V = `864 B/pos`, `-57.8%` vs FP16, `-20.6%` vs Q8) across `cache_storage.h`, `sequence_state.h`, `conversation_snapshot.h`, `state_disk.h` (`StateKvCode = "1.5"` with fail-closed `KvqLayoutSupported` restore checks while keeping `kStateVersion = 2`), `qsa_capture.h`, `prefill_engine.inc`, `engine.hip`, `switches.h`, and `numerics.h`.
- Replaced `kv_q8: bool` with `KvCacheLayout` (`Fp16`, `Q8`, `Q8Q4_1`) across `options.rs`, `run.rs`, and `uma_fit.rs`; rejects `q8-q4_1` on unsupported families, forces `fp16` under `CRUCIBLE_EXACT=1`, and budgets `864 B/pos` accurately.
- Added zero-spill Wave32 Q4_1 V writer (`QsaStoreQ4_1Head` in `ops.h`), packed-half offset-accumulator hybrid decode (`QsaGqaSplitBodyQ8Q4_1` in `qsa_long.h`, beating direct `fmaf` by `-5.0%` at `R=1`, `-12.5%` at `R=4`, and `-9.2%` at `R=16`), and hybrid prefill readers (`QsaPrefillFlashKernel`, `QsaUnionFlashKernel`, `QsaUnionStageKernel`, `QsaUnionStage8Kernel`).
- Live Strix Halo measurements on `Qwen4-35B-A3B` `4.08 HQ` (`performance` profile, ROCm 10.2):
  - Peak UMA (`C=16`, VRAM + GTT): `128K` `72.16 -> 51.50 -> 46.69 GiB` (`fp16` / `q8` / `q8-q4_1`, `-4.81 GiB` vs `q8`, `-25.47 GiB` vs `fp16`); `256K` `OOM -> 76.53 -> 66.88 GiB` (`-9.65 GiB` vs `q8`, `~29 GiB` headroom).
  - Quality: `64/64` (`100.0%`) top-1 agreement on both `short_256` (`mean KL 0.001354` vs `4.08 HQ fp16`, `0.002312` vs `FP8 fp16`) and `long_4k` (`mean KL 0.000443` vs `4.08 HQ fp16`, `0.000259` vs `FP8 fp16`), and `12/12` (`100%`) `32K` + `128K` benign needle recall.
  - 2-round ABBA speed: `C=1` greedy `spec=0` `71.44 tok/s` (`+0.39%` vs `q8`, `-0.18%` vs `fp16`); `C=16` sampled `spec=7` `6K` `66.81 tok/s` (`+2.34%` vs `q8`, `+6.71%` vs `fp16`); `128K` prefill `31.3 s` (`-1.3%` vs `q8`, `-4.6%` vs `fp16`).
- Verified with `1,182/1,182` Qwen4 and `955/955` Flash-Next zero-spill ROCm 10.2 kernels, `122/122` `qsa_kv_quant_test` and `79/79` TU zero-spill ROCm 7.2 kernels, `9/9` `CRUCIBLE_EXACT=1` parity, `168/168` C++ CPU tests, ASan+UBSan on all 5 modified KV/snapshot tests, Rust `clippy`/`cargo test`/`test_sanitized.sh`, and `hygiene_scan.py`.

### Live per-slot context limits in `GET /v1/models` (`rust/crucible-server/`)

- Added integer `max_model_len` and `context_length` fields to each model entry in `GET /v1/models` (`rust/crucible-server/src/handler.rs`, `service.rs`, `docs/SERVER.md`), reporting the active fitted per-slot context limit for standard and ablated IDs and the lower loop cap for looped aliases (omitting both fields when unset or non-positive).

### Qwen4-35B-A3B BF16 n-gram table fetcher (`tools/ngram16/`, `docs/NGRAM16.md`)

- Added `--model qwen4` to `tools/ngram16/fetch.py` and `tools/ngram16/convert.py` (`flashnext` stays the default) with pinned LFS digests in `tools/ngram16/sources-qwen4.sha256` (`11` source files, `128` BF16 shards of width `128`, `40,960,922,816`-byte output) for use with `CRUCIBLE_PLE_HOST=1 CRUCIBLE_PLE_BF16=...`.

## v0.44.19 (2026-12-13)

Release v0.44.19 adds automatic batched multi-stream execution for concurrent Inkling 2 Mini `--dflash` bursts (`B >= 3`), lifting `B=8` `--dflash` decode by `+82.3%` greedy (`158.70 tok/s`, `1.82x`) and `+92.0%` sampled (`150.98 tok/s`, `1.92x`) while holding solo `B=1` `--dflash` at `103.7 tok/s` (`142.3 tok/s` math) before and after bursts (`119/119` zero-spill kernels on both ROCm 10.2 and ROCm 7.2), and lands four targeted correctness fixes across vision resizing and Inkling DFlash parsing and softmax scaling.

### Inkling 2 Mini multi-stream `--dflash` bursts with deferred tap sync (`engine/model/inkling2/`, `engine/ffi/inkling2_ffi.hip`)

- Routed `B >= 3` concurrent `--dflash` bursts into multi-slot batched AR while staging per-slot FP32 target taps via single-launch `DFlashScatterTapsSlotsKernel` (`9` VGPRs, `0` spills, 16-byte alignment guarded) into a pre-allocated 256-row deferred ring.
- Surviving slots returning to `B <= 2` flush buffered taps lazily in one batched `CommitDFlashContextTu` call (using `DFlashBf16LinearKernel` under `CRUCIBLE_EXACT=1` for bit-exact K/V ring parity) and immediately resume full solo DFlash speed; slots that complete during the burst skip DFlash projection compute completely, and `B == 2` stays on serial DFlash when `spec > 0`.
- Validated `DFlashTapBuffer` (`rows`, `capacity >= B`, and `ValidateDFlashAgainstTarget`) in `ValidateSlotBatch` before graph cache lookup/replay and in `EnqueueSlotBatch`, marked `SpecStep` mutated before `FlushPendingDraft`, drained `stream_` unconditionally in `Close(id)`, and added fail-closed GPU parity tests for invalid DFlash geometry and cached graph capacity shrink.
- Folded minor `v0.44.18` review cleanups: `batch.count` (`1..5`) and `blocks > 0` guards in `LaunchExl3ProjectionsSplit1` / `LaunchExl3ProjectionsSplit8`, and output/partial buffer poisoning in `TestSplitProjectionKernels`.
- Live 2-round interleaved ABBA vs shipped `v0.44.18` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (`--dflash --streams 8`, ROCm 10.2, `performance` profile):
  - `B=8` `--dflash` greedy: `87.06 -> 158.70 tok/s` decode (`+82.3%`, `1.82x`), `78.22 -> 137.26 tok/s` e2e (`+75.5%`).
  - `B=8` `--dflash` sampled (`T=1.0`): `78.63 -> 150.98 tok/s` decode (`+92.0%`, `1.92x`), `71.31 -> 131.41 tok/s` e2e (`+84.3%`).
  - `B=4` `--dflash` greedy: `86.71 -> 109.84 tok/s` decode (`+26.7%`, `1.27x`), `78.06 -> 99.14 tok/s` e2e (`+27.0%`).
  - `B=2` `--dflash` greedy: `91.25 -> 91.21 tok/s` decode (`1.00x`, threshold `B >= 3`).
  - `B=1` solo `--dflash` BEFORE / AFTER burst: `103.56 -> 103.70` / `103.61 -> 103.74 tok/s` (`+0.13%`, `1.00x`; math `142.3 tok/s`).
- Verified with `119/119` zero-spill Inkling 2 kernels on both ROCm 10.2 and ROCm 7.2, `7/7` `CRUCIBLE_EXACT=1` SHA-256 parity across `B=1 -> B=4 -> B=1` transitions, `4/4` Inkling 2 GPU tests, and `7/7` ASan+UBSan CPU tests.

### Vision resize cap and Inkling DFlash parser and softmax fixes

- Fixed `smart_resize` in `rust/crucible-server/src/vision/mod.rs` to enforce `max_pixels` after `min_pixels` upscaling and `UNIT` clamping on low pixel caps without distorting aspect ratios, and rejected `max_pixels < UNIT * UNIT`.
- Centered logits before dividing by temperature in `DFlashSoftmax` (`engine/model/inkling2/dflash_cpu_forward.h`) and the explicit-uniform branch of `DFlashWalkKernel` (`engine/model/inkling2/gpu_dflash_kernels.h`) to prevent `NaN` probabilities at tiny positive temperatures.
- Rejected duplicate tensor metadata fields (`dtype`, `shape`, `data_offsets`) in `engine/model/inkling2/dflash_pack.h` and duplicate `rope_parameters` keys in `engine/model/inkling2/dflash_geometry.h`.

## v0.44.18 (2026-12-13)

Release v0.44.18 delivers the Inkling 2 Mini Wave 2 decode roofline pass (`159.71 tok/s` `B=8` default OpenAI sampled, `155.97 tok/s` `B=8` greedy, `103.58 tok/s` `B=1` `--dflash` with `142.16 tok/s` math, and `49.84 tok/s` `B=1` AR, `118/118` zero-spill kernels on both ROCm 10.2 and ROCm 7.2), folds all `v0.44.17` review follow-ups and GPU parity tests, and updates `test_glm5next_gpu_parity.hip` to `Glm5NextExl3DecodeWmmaKernel<6>`.

### Inkling 2 Mini Wave 2 split-K `B=8` projections, fused MoE post-conv, DFlash prefetch, and single-launch 2D rollback (`engine/model/inkling2/`)

- Added `InklingProjectionSplit8Kernel` and `InklingProjectionSplit8ReduceKernel` (`S=2` `qkvrg`, `S=4` `wo`, gated off under `CRUCIBLE_EXACT=1`) to cut `B=8` dynamic LDS (`48 -> 12 KiB` `wo`, `36 -> 18 KiB` `qkvrg`) and lift occupancy from 1 to 2 workgroups per CU on both `B=8` AR and `B=1` `--dflash`.
- Fused MoE weighted sum with post-MLP ShortConv and residual on both multi-slot (`InklingMoeWeightedSumPostConvSlotsKernel`, eliminating 48 launches/step) and solo `B=1` AR (`InklingMoeWeightedSumPostConv1Kernel`, `11` VGPRs, eliminating 48 launches/token and the `ws.o_lin` DRAM round-trip, bit-exact).
- Parallelized `InklingMsgGateApplyFastBf16Kernel` across 4 waves (`kBatch=4`), applied decode-only non-temporal weight loads across `MsgGateDown`, `MsgGateApply`, and `RouterScores`, added 2-stage prefetch plus `LoadNT` and `float4` loads in `DFlashWmma16Kernel` (`LoadNT` in `DFlashBf16LinearKernel`), cached AttnRes query in registers (`hidden <= 3072`) with `float4` stores in `DevAttnResMixFused`, and replaced `hipMemcpy2DAsync` in `Inkling2DeviceRollbackBuffer::CopySnapshot` with single-launch ODR-safe `InklingCopyStrided2DKernel<0>` (`10` VGPRs, 16-byte alignment guarded).
- Folded `v0.44.17` review follow-ups: 32-thread `__launch_bounds__(32)` `InklingProjectionSplit1ReduceKernel`, slot-count and null-partial/alignment guards, and new GPU unit tests for `Split1`/`Split8` and `InklingAttnGatedSlotsKernel<true>` (`head_dim=128`).
- Live 2-round interleaved ABBA vs shipped `v0.44.17` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (ROCm 10.2, `performance` profile):
  - `B=1` `--dflash` (`spec=7`, math + code): `101.41 -> 103.58 tok/s` (`+2.14%`; math `137.91 -> 142.16 tok/s`, `+3.08%`).
  - `B=8` default OpenAI sampled (`T=1.0`, no `"spec"`): `156.57 -> 159.71 tok/s` (`+2.01%`).
  - `B=8` default OpenAI greedy (no `"spec"`): `153.42 -> 155.97 tok/s` (`+1.67%`).
  - `B=1` AR greedy (`spec=0`): `49.27 -> 49.84 tok/s` (`+1.16%`).
  - Cold prefill: `4K` `815.01 -> 814.90` (`-0.01%`), `16K` `750.21 -> 751.29` (`+0.14%`), `32K` `675.68 -> 676.84` (`+0.17%`).
- Verified with `118/118` zero-spill Inkling 2 kernels on both ROCm 10.2 and ROCm 7.2, `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity against `v0.44.17`, `4/4` Inkling 2 GPU tests, and `8` ASan+UBSan CPU tests.

### GLM-5.3-Flash GPU parity test fix (`tests/glm5next/test_glm5next_gpu_parity.hip`)

- Updated the stale `Glm5NextExl3DecodeWmmaK6Kernel` symbol in `tests/glm5next/test_glm5next_gpu_parity.hip` to `(Glm5NextExl3DecodeWmmaKernel<6>)` so the GLM-5.3-Flash GPU parity binary compiles and passes cleanly (`191/191` zero-spill kernels).

## v0.44.17 (2026-12-13)

Release v0.44.17 lifts Inkling 2 Mini `SAGE 4.09 bpw` multi-slot OpenAI decode by `+19.2%` to `+19.3%` over `v0.44.16` (`153.43 tok/s` greedy and `156.32 tok/s` `T=1.0` at `B=8`) and pushes solo `--dflash` past `100 tok/s` (`101.45 tok/s`, `+2.85%`) with `107/107` zero-spill kernels across both ROCm 10.2 and ROCm 7.2 and `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity.

### Inkling 2 Mini fused multi-slot decode, `LoadNT` EXL3 streaming, and split-K `wo` (`engine/model/inkling2/`)

- Fused all five per-slot serial decode loops in `EnqueueSlotBatch` (`1,920 -> 240` launches per step, bit-exact under `CRUCIBLE_EXACT=1`): `InklingKvConvClipSlotsKernel`, `InklingQRelClipSlotsKernel`, `InklingAttnGatedSlotsKernel<Mini>`, `InklingPostAttnConvResidualSlotsKernel`, and `InklingPostMlpConvResidualSlotsKernel`.
- Enabled bitwise-identical non-temporal EXL3 tile loads (`CACHE=4` `LoadNT`) in `RoutedDot` and `InklingExl3GemvKernel` to preserve KV, blocks, and `suh`/`svh` in the 32 MiB MALL, and collapsed `DevAttnResMixFused` wave-sum reductions to a single barrier (bit-exact FP32 order).
- Added split-K=4 `wo` (`InklingProjectionSplit1Kernel` and `InklingProjectionSplit1ReduceKernel`, `55` VGPRs, gated to `!NumericsExact()`) to lift `B=1` narrow `wo` from `18` to `72` blocks on 40 CUs.
- Live 2-round interleaved ABBA vs shipped `v0.44.16` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (ROCm 10.2, `performance` profile):
  - `B=8` default OpenAI greedy (no `"spec"`): `128.68 -> 153.43 tok/s` (`+19.23%`, PPT `101.6 -> 111.1 W`).
  - `B=8` default OpenAI sampled (`T=1.0`, no `"spec"`): `130.99 -> 156.32 tok/s` (`+19.34%`, PPT `101.6 -> 114.2 W`).
  - `B=1` `--dflash` (`spec=7`, math + code): `98.64 -> 101.45 tok/s` (`+2.85%`, PPT `97.7 -> 98.8 W`).
  - `B=1` AR greedy (`spec=0`): `48.53 -> 49.23 tok/s` (`+1.45%`, PPT `78.9 -> 79.7 W`).
  - Cold prefill stays flat: `4K` `814.97 -> 811.88` (`-0.38%`), `16K` `748.53 -> 747.72` (`-0.11%`), `32K` `674.36 -> 674.66` (`+0.05%`).
- Verified with `107/107` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity against `v0.44.16`, `4/4` Inkling 2 GPU tests, and `7/7` ASan+UBSan Inkling 2 CPU tests.

## v0.44.16 (2026-12-13)

Release v0.44.16 delivers automatic `3.36x` multi-stream Inkling 2 Mini serving for standard OpenAI clients (`130.12 tok/s` greedy and `118.63 tok/s` `T=1.0` at `B=8` with no `"spec": 0` flag needed, `99/99` zero-spill kernels) and enables BF16 GDN recurrent state storage by default on Qwen4-35B-A3B (`+8.31%` at `C=16` to `449.36 tok/s`, peak `450.01 tok/s`, `128/128` top-1 agreement, `6/6` `32K`/`128K` needles, `1,159/1,159` zero-spill kernels).

### Inkling 2 Mini automatic multi-stream batched AR for standard OpenAI clients (`inkling2_ffi.hip`)

- Routed concurrent non-DFlash `VerifyStep` and `Step` requests (`B = 2..8`) into `RunInkling2SlotBatchTu`, synchronizing `stream_` once and resetting auto-attached `DSpark` `mtp_state` cleanly before batched AR entry.
- Standard OpenAI clients hitting `--streams 8` now reach full batched AR automatically without sending `"spec": 0` or `--packed-op step`, while solo `B = 1` keeps full `DSpark` speculation and explicit `--dflash` remains on serial DFlash.
- Live 2-round interleaved ABBA vs `v0.44.14` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (ROCm 10.2, `performance` profile, `--streams 8`, standard OpenAI JSON):
  - `B=8` OpenAI greedy: `38.69 -> 130.12 tok/s` (`+236.30%`, `3.36x`).
  - `B=8` OpenAI sampled (`T=1.0`): `35.66 -> 118.63 tok/s` (`+232.62%`, `3.33x`).
  - `B=1` solo DSpark greedy (`34.38 -> 34.33 tok/s`), `B=1` solo DSpark sampled (`30.62 -> 30.63 tok/s`), and `B=1` solo `--dflash` greedy (`57.06 -> 57.08 tok/s`) stay flat.
- Verified with `99/99` zero-spill ROCm 10.2 kernels, `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity including `B=1 -> B=4 -> mid-flight B=1->B=4->B=1 -> fresh B=1` transitions, `7/7` ASan+UBSan Inkling 2 CPU tests, and `4/4` Inkling 2 GPU tests.

### Qwen4-35B-A3B BF16 GDN recurrent state storage default-on (`gdn_state_bf16.h`, `numerics.h`, `switches.h`)

- Enabled `CRUCIBLE_GDN_STATE_BF16` by default (`"auto"`) on Qwen4 in numerics B, halving GDN recurrent state traffic (`67.1 -> 33.6 MB/layer` at `C=16`) while keeping FP32 register math. `CRUCIBLE_EXACT=1` forces FP32 unconditionally, Flash-Next stays FP32 by default (opt-in via `=1`), `CRUCIBLE_GDN_STATE_BF16=0` restores FP32 explicitly, and `state_epoch` isolates existing on-disk conversation caches cleanly.
- Quality audit on `Qwen4-35B-A3B-exl3-4.08bpw-hq` (FP32 reference vs BF16 GDN state):
  - 64-position teacher-forced KL(`P_fp32 || P_bf16`): `short_256` `kl_mean = 0.000201`, `kl_median = 0.0000154`, `kl_p95 = 0.00117`, `64/64` (`100.0%`) top-1 agreement; `long_4k` `kl_mean = 0.000115`, `kl_median = 0.0000144`, `kl_p95 = 0.00020`, `64/64` (`100.0%`) top-1 agreement.
  - Needle retrieval (`0.15`, `0.50`, `0.85` depths): `32K` (`31,191` tok) `3/3` (`100%`), `128K` (`124,612` tok) `3/3` (`100%`).
- 2-round interleaved ABBA vs FP32 GDN state on `Qwen4-35B-A3B-exl3-4.08bpw-hq` (ROCm 10.2, `performance` profile):
  - `C=16` sampled MTP-7: `414.89 -> 449.36 tok/s` (`+8.31%`, peak `450.01 tok/s`; no-stall `60.52 -> 57.85 ms/pass`, `-4.42%`).
  - `C=12` sampled MTP-7: no-stall `56.34 -> 54.66 ms/pass` (`-2.98%`; default-unset live verify `379.39 tok/s`, `54.07 ms/pass`).
  - `C=1` sampled MTP-7: `107.23 -> 110.47 tok/s` (`+3.02%`, `-1.7 W`; default-unset live verify `110.69 tok/s`).
  - `16K` cold prefill: `4,433.2 -> 4,490.0 tok/s` (`+1.28%`; default-unset live verify `4,537.59 tok/s`).
- Verified with `1,159/1,159` zero-spill ROCm 10.2 kernels, `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity, ASan+UBSan `gdn_bf16_state_test`, and switch/state-epoch test suite.

## v0.44.15 (2026-12-13)

Release v0.44.15 lifts Qwen3.8-Flash-Next `4.05 bpw` decode and multi-stream serving across `C=1`, `C=4`, and `C=8` (`libcrucible_flashnext.so`, `938/938` zero-spill ROCm 10.2 kernels, `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity): `C=8` concurrent sampled MTP-7 reaches `153.74 tok/s` (`+29.06%` vs `v0.44.13`, acceptance `1.00 -> 1.79`), `C=4` sampled MTP-7 reaches `128.62 tok/s` (`+8.86%`, no-stall `73.10 -> 68.66 ms/pass`, `-6.08%`), and `C=1` sampled MTP-7 reaches `73.39 tok/s` (`+3.08%`, no-stall `39.36 -> 37.91 ms/pass`, `-3.69%`), while keeping `16K` cold prefill at `2,368.76 tok/s`.

### Flash-Next single-pass `LoadNT` INT8 WMMA hyper-connection decode (`hc_wmma2.h`)

- Added unified single-pass `LoadNT` INT8 WMMA hyper-connection decode kernels (`HcQ8WmmaDotsKernel<1,2>`, `HcQ8WmmaMidKernel`, `HcQ8WmmaMixKernel<1,2>`, `42..62` VGPRs, `0` spills) for `R = 1..32`, replacing the `48`-block straggler wave and cached weight loads of `HcW2Kernel` across all `97` HC sites per pass.
- Guarded all three Flash-Next `HcQ8Launch` sites on `!NumericsExact() && hcw_.hi_only` so `CRUCIBLE_EXACT=1` and `CRUCIBLE_HC_MIX_HI=0` fall back cleanly to the two-half `HcW2Launch` path, with an explicit `R` in `1..32` bounds guard in `HcQ8Launch`.
- Measured 2-round interleaved ABBA vs `v0.44.13` (`Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6`, ROCm 10.2, `performance` profile): `C=1` sampled MTP-7 `71.19 -> 73.25 tok/s` (`+2.89%`, no-stall `-3.44%`), `C=4` sampled MTP-7 `118.16 -> 123.09 tok/s` (`+4.17%`, no-stall `-4.07%`), and `C=8` sampled AR `119.12 -> 123.28 tok/s` (`+3.49%`, no-stall `-3.50%`).

### Flash-Next wide-verify WMMA (`R=9..32`), default `GdnVerifyKernel`, and `C=8` 16-row MTP

- Added `PrefillGemmOutKernel<1, 2>` (`62` VGPRs, `0` spills) and enabled fused WMMA projections (`G.a_in_wmma`, `P->head_wmma`) for Flash-Next verify passes at `R = 9..32` (`RM=1` for `R=9..16`, `RM=2` for `R=17..32`, gated off under `CRUCIBLE_EXACT=1`), while gating `K=7/8` wide groups (`4.18bpw_h6_ng8`) in `CanUseVerifyWmma` to `R > 16` so `LaunchPrefillGemmOutWide` never receives `RM=1`.
- Hardened `LaunchPrefillGemmOut` on `K=3..5` to abort explicitly on `rm == 1` with an epilogue (matching `K=6`).
- Enabled bitwise-equal `GdnVerifyKernel` by default on Flash-Next (`CRUCIBLE_GDN_VERIFY` defaults to `1` unless `CRUCIBLE_SPEC_SPAN > 8`, saving `1.15 ms/pass` at `C=4`), and enabled `PackedPassRowCap(16, 4, 8) = 16` for `C=8` 16-row batched MTP on Flash-Next.
- Cumulative 2-round interleaved ABBA vs `v0.44.13` (`Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6`, ROCm 10.2, `performance` profile, `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity):
  - `C=1` sampled MTP-7: `71.19 -> 73.39 tok/s` (`+3.08%`, no-stall `39.36 -> 37.91 ms/pass`, `-3.69%`).
  - `C=4` sampled MTP-7: `118.16 -> 128.62 tok/s` (`+8.86%`, no-stall `73.10 -> 68.66 ms/pass`, `-6.08%`).
  - `C=8` sampled MTP-7: `119.12 -> 153.74 tok/s` (`+29.06%`, `accept 1.00 -> 1.79`).
  - `16K` cold prefill: `2,363.99 -> 2,368.76 tok/s` (`+0.20%`, flat).

## v0.44.14 (2026-12-13)

Release v0.44.14 accelerates multi-stream and long-context serving for Inkling 2 Mini (`libcrucible_inkling2.so`, `99/99` zero-spill kernels across ROCm 7.2 and 10.2): `B=8` concurrent batched AR reaches `120.60 tok/s` greedy (`2.57x` vs `v0.44.13`) and `114.59 tok/s` `T=1.0` (`2.47x`) with `8/8` exact SHA-256 parity against serial `B=1`, while tiled long full-attention and `64K` split-KV speed up `32K` prefill by `+10.9%` (`684.85 tok/s`), `78K` prefill by `+22.2%` (`534.86 tok/s`), and `78K` decode by `2.50x` (`24.89 tok/s` AR, `24.83 tok/s` DSpark) and enable clean end-to-end `128K` retrieval (`453.89 tok/s` prefill, `13.48 tok/s` AR decode).

### Inkling 2 Mini `B=1..8` batched AR decode (`gpu_slot_batch.h`)

- Added multi-slot `B=1..8` batched AR decode (`ForwardSlotBatchGpu`, `Inkling2ForwardGraphs::ForwardSlots`, `RunInkling2SlotBatchTu`) sharing embedding, AttnRes prep, EXL3/dense projections, router, grouped MoE, and unembed across independent active AR slots while preserving per-slot positions, short-conv rings, and KV caches.
- Bound HIP graph replay keys to ordered slot allocations, capacities, and split-KV counts (`forward_graph_cache.h`), clearing captured slot-batch graphs before slot teardown in `Inkling2GpuSession::Close`, and added RAII stream sync guards (`SlotStreamSyncGuard`) plus pre-enqueue weight validation.
- Live `crucible-server` A/B vs `v0.44.13` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (ROCm 10.2, `performance` profile, `--streams 8 --packed-op step`, `spec=0`, `8 x 256` completion tokens):
  - Greedy (`T=0`): `46.98 -> 120.60 tok/s` (`2.57x`, `+156.7%`, wall time `43.59 -> 16.98 s`, `8/8` exact SHA-256 text parity vs `B=1`).
  - Sampled (`T=1.0`): `46.36 -> 114.59 tok/s` (`2.47x`, `+147.2%`, wall time `44.18 -> 17.87 s`, `8/8` exact SHA-256 text parity vs `B=1`).

### Inkling 2 Mini tiled long full-attention and `64K` split-KV (`gpu_attention_flash.h`)

- Added zero-materialization Wave32 WMMA tiled full-attention (`InklingAttnFlashKernel`, staging `q_hi` in LDS when `!kScoreLo` for `0` VGPR spills on ROCm 7.2 and 10.2) past `rel_extent`, plus `64K` split-KV attention (`LaunchSplitFlash`, `InklingAttnSplitKvCombineKernel`, `AttentionSplits`, `SplitVerifyRows`) with identical reduction order between serial AR and speculative verification.
- Live `crucible-server` A/B vs `v0.44.13` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (ROCm 10.2, `performance` profile, cold prefill `cache=0`):
  - `4K` (`3,823` tok): `803.96 -> 818.39 tok/s` (`+1.79%`).
  - `16K` (`15,289` tok): `707.90 -> 752.55 tok/s` (`+6.31%`).
  - `32K` (`30,556` tok): `617.45 -> 684.85 tok/s` (`+10.92%`).
  - `78K` (`78,056` tok, above `64K` split-KV threshold, exact needle retrieved on all runs): prefill `437.75 -> 534.86 tok/s` (`+22.18%`), AR decode `9.96 -> 24.89 tok/s` (`2.50x`), DSpark decode `10.11 -> 24.83 tok/s` (`2.46x`).
  - `128K` (`118,061` tok, `--ctx 131072`): `v0.44.14` completed end-to-end in `260.1 s` (`453.89 tok/s` prefill, `13.48 tok/s` AR decode, exact needle retrieved), where `v0.44.13` exceeded the `300 s` worker timeout.
- Preserves solo `B=1` AR (`52.79` greedy / `69.50` sampled) and `--dflash` (`94.51` greedy / `126.66` sampled, exact SHA-256 text parity); verified with `99/99` zero-spill kernels on ROCm 7.2 and 10.2, `4/4` Inkling 2 GPU tests (`test_inkling2_gpu_parity`, `test_inkling2_exl3_gpu`, `test_inkling2_dflash_gpu`, `test_inkling2_flash_attn`), and `7/7` ASan+UBSan Inkling 2 CPU tests.

## v0.44.13 (2026-12-13)

Release v0.44.13 adds native zero-Python DFlash 2 speculative decoding (`--dflash`) and bounded HIP graph replay (`1..8` token AR/verify shapes) for Inkling 2 Mini (`+61.2%` greedy math to `76.75 tok/s`, `+46.8%` `T=1.0` math to `69.01 tok/s`, `+20.4%` greedy code to `57.66 tok/s`, with lossless SHA-256 text parity against AR), and cuts GLM-5.3-Flash `C=4` MTP-3 pass latency by `6.88%` full-16-row (`8.94%` no-stall) via expanded `K=4..6` decode WMMA (`>= 32` output groups) and non-temporal multi-stream KDA state streaming (`0` spills across all four ROCm 10.2 plugins).

### Inkling 2 Mini native DFlash 2 (`--dflash`), HIP graphs, and review hardening (`libcrucible_inkling2.so`, `96/96` zero-spill)

- Added opt-in native zero-Python DFlash 2 drafter support (`--dflash <dir>`, supporting `incoai/Inkling-2-Mini-DFlash2` `block_size=8`, `selector_top_k=16`) in `libcrucible_inkling2.so` and `crucible-server`, with shared keyed target noise (`engine/layers/keyed_noise.h`), bounded LRU HIP graph capture/replay (`forward_graph_cache.h`, `gpu_forward_graph.h`) for `1..8` token target forwards, and UMA memory fit accounting (`zero_config.rs`).
- Fixed both `v0.44.12` review items (`GateRowStride` 16-byte row alignment for `float4` message gate loads in `arena_plan.h` and `__syncthreads()` staging barrier in `gpu_message_gate.h`) while preserving `v0.44.12` Wave32 WMMA prefill and vectorized BF16 router throughput.
- Hardened DFlash NaN candidate ID sanitization before `DFlashLatticeKernel`, 64-bit shape/header overflow and `1 MiB` `config.json` limits, value-keyed graph tap layouts, RAII stream sync guards, and early `CRUCIBLE_E_CONFIG` draft validation before target upload.
- Live `crucible-server` verification on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (`performance` profile, `256` tokens, `4/4` exact SHA-256 text digest matches between AR `spec=0` and `--dflash` `spec=7`):
  - Math reasoning prompt: `47.62` to `76.75 tok/s` greedy (`+61.2%`), `47.00` to `69.01 tok/s` `T=1.0` (`+46.8%`).
  - Code prompt: `47.89` to `57.66 tok/s` greedy (`+20.4%`), `47.25` to `48.43 tok/s` `T=1.0` (`+2.5%`).
  - Preserves cold prefill (`771.72 tok/s` at `5,614` tokens, `cache_n=0`) and `47.0 to 47.9 tok/s` AR decode; verified with `96/96` zero-spill ROCm 10.2 kernels, `test_inkling2_dflash_gpu` (including NaN-logits regression), `test_inkling2_gpu_parity`, `15/15` ASan+UBSan C++ tests, and `crucible-server` Rust tests.

### GLM-5.3-Flash `C=4` decode WMMA (`K=4..6`) and multi-stream KDA state streaming (`libcrucible_glm5next.so`, `191/191` zero-spill)

- Templated `Glm5NextExl3DecodeWmmaKernel<K>` for `K = 4, 5, 6` (`engine/model/glm5next/gpu_exl3_kernels.h`), lowered non-exact WMMA dispatch from `n_out_groups >= 64` to `>= 32` (`kda.o_proj`, `mla.o_proj`, `shared.down`), and templated `Glm5NextKdaDecodeSplitHalfBf16Body<StreamState>` (`gpu_kda_kernels.h`, `gpu_model.h`) to use non-temporal `raw_buffer_{load,store}_b128(..., 4)` when `B >= 2` while keeping cached loads and stores at `B == 1`.
- 2-round interleaved same-prompt ABBA vs `v0.44.11` on `GLM-5.3-Flash-exl3-sc_2.60bpw` (`performance` profile, `7/7` `CRUCIBLE_EXACT=1` raw token-ID SHA-256 parity):
  - `C=4` MTP-3 vendor-sampled (`T=1.0, top_p=0.95`): full-16-row steady-state `185.24 -> 172.49 ms/pass` (`-6.88%`, `+7.39%` pass rate), all-4-streams no-stall `179.83 -> 163.75 ms/pass` (`-8.94%`, `+9.82%` pass rate), aggregate `41.17 -> 41.69 tok/s` (`+1.24%`).
  - `C=1` AR (`15.86 -> 15.84 tok/s`, `-0.09%`), `C=1` MTP-3 greedy (`25.47 -> 25.50 tok/s`, `+0.10%`), and `16K` prefill (`730.71 -> 729.25 tok/s`, `-0.20%`) stay flat.

## v0.44.12 (2026-12-12)

Release v0.44.12 delivers a `2.42x` prefill speedup (`+142.3%` to `801.01 tok/s` at `4K`, `-5.9 W`) and `+5.1% to +20.7%` decode speedup on Inkling 2 Mini via Wave32 WMMA prefill and vectorized BF16 message/router gates, and pushes Qwen4-35B-A3B concurrent sampled decode to `425.56 tok/s` at `C=16` (`-3.19%` `ms/pass`, `-2.78%` at `C=12`) via MALL-preserving streaming GDN state stores and a single-pass 32-row EXL3 ring kernel (`0` spills across all four ROCm 10.2 plugins).

### Inkling 2 Mini Wave32 WMMA prefill and vectorized BF16 decode (`libcrucible_inkling2.so`, `83/83` zero-spill)

- Added Wave32 WMMA prefill (`engine/model/inkling2/gpu_prefill_wmma.h`), fused `DevAttnResMixFused` in `InklingAttnPrepKernel`, coalesced BF16 loads plus 4-wave split-K/split-rank fast BF16 kernels (`InklingMsgGateDownFastBf16Kernel`, `InklingMsgGateApplyFastBf16Kernel`, `InklingRouterScoresFastBf16Kernel`, gated by `!NumericsExact()`), and 8-row EXL3 chunking (`kExl3Row8MaxK = 6`).
- 3-round interleaved same-prompt ABAB vs `v0.44.11` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw` (`performance` profile):
  - `4K` prefill (`3,765` tokens): `330.58` to `801.01 tok/s` (`+142.31%` mean, `2.42x` faster; `11.39 -> 4.70 s`, `144.8 -> 138.9 W`).
  - `AR` (`spec=0`, `2x256` tokens): `40.03` to `48.31 tok/s` (`+20.70%`, `79.1 W`).
  - `spec=3` (`2x256` tokens): `39.67` to `44.32 tok/s` (`+11.70%`, `98.5 W`).
  - `spec=7` (`2x256` tokens): `30.75` to `32.30 tok/s` (`+5.05%`, `113.3 W`).
- Verified with `83/83` zero-spill ROCm 10.2 kernels, `6/6` `CRUCIBLE_EXACT=1` raw token-ID SHA-256 parity, and `5/5` Inkling 2 C++ unit tests.

### Qwen4-35B-A3B MALL-preserving streaming GDN state and single-pass 32-row EXL3 ring (`libcrucible_qwen4.so`, `1,159/1,159` zero-spill)

- Enabled streaming GDN state loads and stores (`state_cache = 6`, `GdnVerifyKernel<4, true>`) on `QWEN4_MODEL_TARGET` packed passes at `>= 8` spans (`engine/runtime/batch_spec_forward.h`, when `CRUCIBLE_STATE_CACHE` is unset) so `33.55 MiB` state stores do not evict EXL3 weights and HC tables from the `32 MiB` MALL cache, and added single-pass `LinRingRowsDyn32Kernel<true>` (`engine/exl3/ring_rows.h`, `decode_gemv_ring_tu.hip`, bitwise identical) for `R=17..32` `G.a_out` projections.
- 4-round interleaved same-prompt ABAB vs `v0.44.11` on `Qwen4-35B-A3B-exl3-4.08bpw-hq` (vendor non-thinking sampled preset `T=0.7, top_p=0.80, top_k=20, P=1.5`, `performance` profile):
  - `C=16` MTP-7 sampled: no-stall `62.41 -> 60.42 ms/pass` (`-3.19%`, `+3.29%` pass rate), aggregate `389.37 -> 425.56 tok/s` (`+9.30%` mean, `+11.47%` median; `110.4 W`; `+12.68%` cumulative vs `v0.44.10`).
  - `C=12` MTP-7 sampled: no-stall `57.81 -> 56.21 ms/pass` (`-2.78%`, `+2.85%` pass rate; aggregate `351.73 -> 354.49 tok/s`, `107.1 W`).
  - `C=1` sampled (`107.58 -> 107.60 tok/s`, `+0.02%`) and `16K` prefill (`4,511.38 -> 4,503.30 tok/s`, `-0.18%`) stay flat, with `9/9` `CRUCIBLE_EXACT=1` raw token-ID SHA-256 parity.

## v0.44.11 (2026-12-12)

Release v0.44.11 pushes Qwen4-35B-A3B past `400 tok/s` on concurrent vendor-sampled decode (`C=16` MTP-7 `+7.65%` to `406.57 tok/s` and `C=12` MTP-7 `+5.25%` to `352.60 tok/s` via single-pass `R=17..32` INT8 WMMA hyper-connections), speeds up Qwen3.8-Flash-Next `16K` prefill by `+6.46%` (`2,321.75 tok/s`) and `C=4` sampled decode by `+2.02%` via an FP16 bulk prefill residual stream, and hardens GLM-5.3-Flash WMMA dispatch, rollback restore, and streaming loader error paths (`2,338/2,338` zero-spill ROCm 10.2 kernels across all four plugins).

### Qwen4-35B-A3B single-pass `R=17..32` INT8 WMMA hyper-connections (`libcrucible_qwen4.so`, `1,158/1,158` zero-spill)

- Added three zero-spill, zero-spin-wait INT8 WMMA HC kernels (`HcQ8Wmma32DotsKernel`, `HcQ8Wmma32MidKernel`, `HcQ8Wmma32MixKernel` in `engine/layers/hc_wmma.h` and `engine/layers/hc_wmma2.h`, guarded under `#ifdef QWEN4_MODEL_TARGET` and `!NumericsExact()`) so `R=17..32` verify passes read `q8.fn + q8.up` once per HC site instead of twice, cutting HC time `1.62x` at `C=12` and `1.79x` at `C=16`.
- 4-round interleaved same-prompt ABAB vs `v0.44.10` on `Qwen4-35B-A3B-exl3-4.08bpw-hq` (vendor non-thinking sampled preset `T=0.7, top_p=0.80, top_k=20, P=1.5`, `performance` profile):
  - `C=16` MTP-7 sampled: `377.67` to `406.57 tok/s` (`+7.65%` mean, `+7.64%` median; `66.57 -> 62.96 ms/pass`, `-5.43%`; `108.7 W`).
  - `C=12` MTP-7 sampled: `335.00` to `352.60 tok/s` (`+5.25%` mean, `+6.11%` median; `61.52 -> 57.05 ms/pass`, `-7.26%`; `107.1 W`).
  - `C=1` MTP-7 sampled (`107.58 -> 107.69 tok/s`, `+0.10%`) and `16K` prefill (`4,488.68 -> 4,507.48 tok/s`, `+0.42%`) remain flat, with `9/9` `CRUCIBLE_EXACT=1` raw token-ID SHA-256 parity.

### Qwen3.8-Flash-Next FP16 bulk prefill residual stream (`libcrucible_flashnext.so`, `929/929` zero-spill)

- Enabled `UseFp16PrefillH` on Flash-Next (`CRUCIBLE_EXACT=1` still forces FP32 bulk prefill): 2-round interleaved same-prompt ABAB vs `v0.44.10` on `Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6` (`performance` profile) increases `16K` prefill (`14,722` tokens) from `2,180.96` to `2,321.75 tok/s` (`+6.46%`, `136.6 W`, `64/64` exact greedy match) and `C=4` MTP-7 sampled from `113.70` to `115.99 tok/s` (`+2.02%`, `-0.6 W`), with `C=1` greedy flat (`69.59 -> 69.57 tok/s`, `-1.8 W`) and `6/6` `CRUCIBLE_EXACT=1` raw token-ID SHA-256 parity.

### GLM-5.3-Flash decode WMMA, restore, and stream loader hardening (`libcrucible_glm5next.so`, `188/188` zero-spill)

- Removed the unused `Glm5NextExl3InDirectKernel` launch before `Glm5NextExl3DecodeWmmaK6Kernel` (`gpu_exl3_kernels.h`) with an `xh_packed_elems` bounds guard, returned `bool used_q2` from `RunMtpStepCoreGpu` (`gpu_model.h`), guarded `ExecuteGlm5NextStreamPlan` thread creation against `std::terminate` (`stream_loader.h`), added a byte-tail copy on `last_hidden` (`gpu_mla_dsa_kernels.h`) and 16-byte alignment check in `push_op`, added per-chunk `POSIX_FADV_DONTNEED` eviction on dtype-converting stream ops, rejected `kI16` in float-op factories, made `HipPinnedStages` and `HipDeviceStreamSink` exception-safe on partial OOM (`gpu_weights.h`), and validated rollback layout scalars in `can_batch_snap` (`7/7` `CRUCIBLE_EXACT=1` parity, ASan+UBSan `test_glm5next_stream_loader` pass).

## v0.44.10 (2026-12-12)

Release v0.44.10 fixes GLM-5.3-Flash cold-start memory thrashing on 128 GB UMA hosts (Issue `#69`: cuts peak host `VmRSS` by `20.8x` from `20.0 GiB` to `982 MiB`, `VmSwap` from `609 MiB` to `0 MiB`, and cold start to `24.6 to 55.1 s`), accelerates GLM-5.3-Flash prefill (`+9.2%` at `16K`, `+8.8%` at `32K`) and MTP-3 decode (`+8.1%` sampled at `C=4`, `+3.8%` greedy at `C=1`), and overlaps sampled solo Qwen4 MTP catch-up while removing a redundant draft sync (`188/188` GLM and `1,155/1,155` Qwen4 zero-spill ROCm 10.2 kernels).

### GLM-5.3-Flash fast streaming cold start (Fixes `#69`)

- Replaced multi-shard host-buffered loading with sequential single-shard streaming (`engine/model/glm5next/stream_loader.h`), bounded host staging, and immediate `POSIX_FADV_DONTNEED` page-cache eviction (`1` open shard fd during upload instead of `15`; `2,126` eviction calls across `108.92 GB`).
- Live cold-start A/B on `GLM-5.3-Flash-exl3-sc_2.60bpw` (`108.92 GB`, evicted via `POSIX_FADV_DONTNEED`, `--streams 4 --ctx 131072 --conversation-cache-mib 1024 --host-reserve-mib 1024`):
  - Peak host `VmRSS`: `20,336 to 20,526 MiB` -> `982 to 984 MiB` (`20.8x` lower, leaving `17.4 GiB` available RAM).
  - Peak `VmSwap`: `488 to 609 MiB` -> `0 MiB`.
  - Cold start to ready: `93.5 s` mean (`118.3 s / 68.7 s`) -> `39.8 s` mean (`24.6 s / 55.1 s`, up to `5.16 GB/s`), with `7/7` `CRUCIBLE_EXACT=1` raw token-ID SHA-256 parity.

### GLM-5.3-Flash prefill and decode speedups (`libcrucible_glm5next.so`, `188/188` zero-spill)

- Tiled GLM prefill projections (`gpu_prefill_projection.h`, `gpu_prefill_pack.h`) and shared KDA state across value lanes (`gpu_kda_wy.h`): 4-lease interleaved ABAB vs `v0.44.9` increases `16K` prefill from `609.4` to `665.7 tok/s` (`+9.24%`, `26.53 s -> 24.28 s`) and `32K` prefill from `606.5` to `659.7 tok/s` (`+8.78%`, `53.73 s -> 49.39 s`) with `100%` `CRUCIBLE_EXACT=1` raw token-ID parity (`1K`, `16K`, `32K`, `C=4`).
- Accelerated GLM-5.3-Flash MTP-3 decode with a GPU-quantized 2-bit coarse draft head plus exact `K=6` top-8 block rescore (bank-conflict-free transposed LDS, off under `CRUCIBLE_EXACT=1`), `RM=1` 16-row Wave32 WMMA for `K=6` projections, deduplicated half-GEMV MoE, and fused rollback/compression kernels (`~1,300` fewer per-step `hipMemcpyAsync` calls in `C=4`): 4-round interleaved same-prompt ABAB vs prefill-only increases `C=4 MTP-3` (vendor-sampled `T=1.0, top_p=0.95`) from `37.43` to `40.45 tok/s` (`+8.07%`, `-0.7 W`) and `C=1 MTP-3` (greedy) from `24.54` to `25.46 tok/s` (`+3.75%`, `-1.7 W`), with `7/7` `CRUCIBLE_EXACT=1` parity.

### Qwen4 sampled solo overlap and draft timing telemetry (`libcrucible_qwen4.so`, `1,155/1,155` zero-spill)

- Enabled overlapped MTP KV catch-up in `Solo` for sampled Qwen4 requests, removed one redundant `choice_` D2H sync per draft step (`Engine::Mtp(..., sync_choice = false)`), and wrapped both draft launch and draw in `Timed()` so `crucible_turn.draft_ms` measures real GPU draft latency (`C=1` sampled `19.47 ms/round` vs `19.54 ms` greedy; `5/5` `CRUCIBLE_EXACT=1` raw token-ID parity).

## v0.44.9 (2026-12-12)

Release v0.44.9 ships the prebuilt Inkling 2 Mini ROCm 10.2 plugin (`libcrucible_inkling2.so`, `63/63` zero-spill kernels, up to `92.9 tok/s` `spec=7` on SAGE `4.09 bpw` and `84.1 tok/s` on Turbo `sc_5.10 bpw`), adds a mathematically certified penalty-aware GPU top-k shortlist across Qwen4 and Flash-Next (`+9.0%` Qwen4 `C=12` sampled decode and `+10.9%` Flash-Next `C=4` sampled decode vs `v0.44.8`, `100%` raw token-ID SHA-256 parity), and fixes GLM-5.3-Flash exact-fit thinking-close overflow and DSA pool ranking.

### Inkling 2 Mini prebuilt plugin and Phase 2 kernels (`libcrucible_inkling2.so`)

- Packaged `libcrucible_inkling2.so` as a first-class release plugin across `install.sh`, `crucible update`, `Dockerfile`, `tools/build_release_plugins.sh`, and `tools/version_gate.py` (`63/63` zero-spill ROCm 10.2 kernels).
- Added hybrid EXL3 + native block-FP (`NVFP4`/`MXFP8`) checkpoint loading and indexed DSpark target shard loading, single-call deferred `SpecStep` prefix commits, and 2-row wide EXL3 draft projections.
- Delivered four bit-exact (`kl = 0` across `2,224,512` router IDs and `256` logit rows) Phase 2 kernel optimizations: 40-CU parallel message gates and expert routing with native BF16/FP16 storage, device-grouped MoE routed experts, 5-way fused EXL3 projections with parallel row tiles and native BF16/FP16 dense attention and MTP, and pipelined 4-key GQA with `float4` V loads and contiguous SWA spans.
- Final 4-pack live GPU shootout (`512`-token prompt, `5` interleaved pairs, `performance` profile):
  - **SAGE EXL3 (`4.09 bpw`, `KL = 0.01192 nats`, `96.09%` top-1):** `418.0 tok/s` prefill, `37.8` (`spec=0`), `69.8` (`spec=3`), `92.9 tok/s` (`spec=7`, `129.2 W`).
  - **Turbo EXL3 (`sc_5.10 bpw`, `KL = 0.00707 nats`, `95.70%` top-1):** `413.0 tok/s` prefill, `32.3` (`spec=0`), `63.5` (`spec=3`), `84.1 tok/s` (`spec=7`, `127.9 W`).
  - **Hybrid (`Native experts + SAGE K6`, `KL = 0.00627 nats`, `97.27%` top-1):** `156.1 tok/s` prefill, `30.1` (`spec=0`), `44.7` (`spec=3`), `53.7 tok/s` (`spec=7`, `131.5 W`).
  - **Native (`NVFP4/MXFP8` reference):** `145.2 tok/s` prefill, `22.9` (`spec=0`), `37.1` (`spec=3`), `44.8 tok/s` (`spec=7`, `128.0 W`).

### Penalty-aware GPU shortlist, Qwen4 wide routing, Flash-Next grouped drafts, and GLM fixes

- Upgraded `GpuShortlist` to 256 strided shards with per-row `(k, margin)` specs, FTZ-safe cutoffs, and lossless host certification for non-increasing presence, frequency, and repetition penalties across solo, multi-stream, MTP verify, draft head, and phased thinking-to-output paths (`6.96x` at `R=1`, `17.27x` at `R=8`, `21.51x` at `R=16` on `V=248,320, P=1.5`; `100%` raw token-ID SHA-256 parity).
- Added expert-ordered MoE route compaction and batched 2D router grids for wide Qwen4 verification (`1,155/1,155` zero-spill ROCm 10.2 kernels): interleaved ABAB on Qwen4 `4.08 HQ` (`P=1.5`, `384` tokens, `performance` profile) reaches `111.82 tok/s` at `C=1 MTP-7` (`+4.1%` vs `v0.44.8`), `336.78 tok/s` at `C=12 MTP-7` (`+9.0%` cumulative vs `v0.44.8`, `111.5 W`, `-8.9 W` vs shortlist), and `368.98 tok/s` at `C=16 MTP-7` (`+4.3%` vs shortlist, `111.9 W`, `-9.3 W` vs shortlist), with `16/16` concurrent stream `CRUCIBLE_EXACT=1` parity.
- Added spill-free grouped keyed-sampled MTP draft proposals (`C >= 4`) and KV-only MTP prompt warm-up for Flash-Next (`915/915` zero-spill ROCm 10.2 kernels): interleaved ABAB on Flash-Next `4.05 bpw` (`P=1.5`, `384` tokens) reaches `68.27 tok/s` at `C=1 MTP-7` (`+3.0%` vs `v0.44.8`), `66.52 tok/s` at `C=1` greedy MTP-7 (`+0.30%`), and `119.86 tok/s` at `C=4 MTP-7` (`+10.9%` cumulative vs `v0.44.8`, `121.7 W`, `-1.6 W` vs shortlist), with `4/4` concurrent stream `CRUCIBLE_EXACT=1` parity.
- Fixed GLM-5.3-Flash open thinking-block answer reservation so appending `</think>` at `ctx - 1` or `ctx - 2` (`clamp_max_tokens = false`) falls back cleanly instead of overflowing exact-fit context, and fixed GLM DSA pool ranking to rank complete pools before appending the partial tail.

## v0.44.8 (2026-12-12)

Release v0.44.8 eliminates every remaining VGPR register spill across all ROCm 10.2 GPU plugins (`2,277/2,277` zero-spill kernels across all four model families), adds model-family sampling defaults, accelerates multi-stream sampled Qwen4 decode (`+22.1%` at `C=12`) and GLM-5.3-Flash prefill (`+12.1%` at `32K`) and 4-stream decode (`+20.9%` greedy / `+16.0%` sampled), adds opt-in Q8 QSA KV cache, fixes GLM 28-pixel HTTP `--vision`, and slims the ROCm 10.2 Docker runtime image from `23.3 GB` to `1.61 GB`.

### Zero-spill ROCm 10.2 kernels and multi-stream speedups

- Eliminated all remaining VGPR register spills on AMD Clang 24 / ROCm 10.2 (`SCRATCH=0, VSPILL=0, SSPILL=0` across `1,155` Qwen4, `915` Flash-Next, `167` GLM-5.3-Flash, and `40` source-built Inkling 2 Mini kernels) by bounding prefill register lifetimes, fitting four prefill MoE pair groups per WGP, and enforcing a modular duplicate-symbol and zero-spill register gate (`tools/kernel_regs.py`, `tools/check_modular_hsaco.py`).
- Accelerated Qwen4 multi-stream decode and sampled drafting: batched draft proposals across streams, shared `K6` activations in 13-to-16 row verification, streamed `K6` output projections at 8 splits, merged 8 attention heads in the final split group, pruned keyed sampling races to certified GPU top-k shortlists, and replayed packed DFlash2 draft prefixes.
- Accelerated GLM-5.3-Flash prefill and multi-stream MTP-3 decode: pipelined long expert tiles, staged `K=2.5` verify activations, bounded grouped launches by tile cost, reused sparse latent keys with verified DSA pool order, coupled sampled drafts to target noise in the useful entropy band, and retained bounded slot history cuts for fast prompt-logit replay.
- Added opt-in `Q8_0-g32` QSA KV cache (`--kv-cache-dtype q8` / `CRUCIBLE_QSA_KV_QUANT`) with register-unpacked pairs and exact layout preservation across joined prefill and restores.
- Added GPU-resident Inkling 2 Mini EXL3/BF16 expert, draft-tap, and tiled projection kernels with bound GPU rollback journals (source-build family in `v0.44.8`).

### Sampling defaults, API parity, vision, and Docker image

- Applied checkpoint and model-family sampling defaults across OpenAI Chat, OpenAI Responses, and Anthropic Messages when requests omit sampling fields, while explicit `temperature: 0` stays strictly greedy.
- Fixed GLM-5.3-Flash HTTP `--vision` to use the 28-pixel patch grid, right/bottom zero-padded canvases, `1792x1792` default pixel cap, and template-ordered parallel tool-image binding across both native and RPC startup paths.
- Improved server concurrency, streaming, and cache safety: atomic single-lock `StateDisk::Presence()`, `Holds()`, and `BestAndPending()` eliminating split-lock TOCTOU races; bounded `client_metadata` on Chat and Responses; SSE keepalives during buffered tool parsing; normalized response-grammar cache keys across `title` and `description` edits; native GLM slot sizing without the Flash-Next YaRN cap; warm-turn chat piece reuse for Qwen4 and GLM; and exact partial-response truncation status.
- Slimmed the ROCm 10.2 Docker runtime stage from `23.3 GB` to `1.61 GB` using `ubuntu:24.04` + `amdrocm-runtime` with verified plugin loading (PR `#66`, contributed by `@ginkel`).

### Measured results and gates (As of v0.44.8, ROCm 10.2, `platform_profile=performance`, 102-arm sweep)

Measured on AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GB UMA, ROCm 10.2, `performance` profile; full 102-arm table with PPT watts and GPU clocks in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

- **Qwen4-35B-A3B (`4.08 HQ`):**
  - Cold `140 W` boost prefill: `16K` `4,615.5 tok/s` (`3.424 s`, `140.1 W`, `2,717 MHz`), `32K` `4,498.5 tok/s` (`7.044 s`, `150.3 W`), `122K` `4,119.1 tok/s` (`29.585 s`, `140.0 W`); 4-minute soak (`52 x 16K`) held `139.9 W` (`2,676 to 2,690 MHz`) continuously. Warm `64K + 2K` tail: `3,026.8 tok/s` (`0.673 s`, vs `2,949.2` in `v0.44.7`).
  - Decode (`384` tokens, MTP-7, Greedy / Vendor-Sampled `T=0.7, top_p=0.80, top_k=20, pen=1.5` for thinking off): `C=1` `138.09 / 121.35 tok/s` (`116.5 / 112.1 W`), `C=1` thinking on (`T=1.0, top_p=0.95, top_k=20, pen=0`) `128.29 / 115.98 tok/s`, `C=4` `245.67 / 241.39`, `C=8` `285.78 / 275.07`, `C=12` `386.74 / 370.49 tok/s` (sampled `+22.1%` vs `303.48` in `v0.44.7`, `121.7 W`), `C=16` `399.25 / 383.12 tok/s` (`118.1 W`).
- **Qwen4-35B-A3B (`5.05 bpw`):** Cold `140 W` boost prefill `4,578.8` (`16K`) / `4,443.6 tok/s` (`32K`); decode `C=1` `101.18 / 98.51 tok/s` (`103.3 W`), `C=12` `331.56 / 313.54 tok/s` (`111.3 W`).
- **GLM-5.3-Flash (`sc_2.60bpw`):** Cold prefill `16K` `616.24 tok/s` (`+10.5%` vs `557.52`, `135.5 W`), `32K` `611.97 tok/s` (`+12.1%` vs `545.83`, `138.9 W`); decode MTP-3 (Greedy / Sampled `T=1.0, top_p=0.95`): `C=1` `28.74 / 27.28 tok/s` (`104.7 W`), `C=4` `57.02 / 49.64 tok/s` (`+20.9%` greedy vs `47.15`, `+16.0%` sampled vs `42.79`, exact AR-vs-MTP parity).
- **Qwen3.8-Flash-Next (`4.05 bpw`):** Cold `140 W` boost prefill `2,085.4` (`16K`) / `2,062.1` (`32K`) / `1,983.4 tok/s` (`122K`, `139.9 W`); decode MTP-7 (Greedy / Sampled): `C=1` `90.20 / 82.81 tok/s` (`121.5 W`), `C=4` `142.71 / 132.08 tok/s` (`131.9 W`).
- **Verification gates:** `2,277/2,277` zero-spill ROCm 10.2 kernels (`SCRATCH=0, VSPILL=0, SSPILL=0`), full Rust workspace Clippy + test suite, sanitized `-O2` ASan+UBSan C++ tests (including 40-seed `state_machine_fuzz_test` / 2,736 turns, 0 fails), Python test suite, hygiene/private/secret scans, and ELF portability gate (`glibc <= 2.36`, `GLIBCXX <= 3.4.30`, zero RPATH).

## v0.44.7 (2026-12-11)

Release v0.44.7 migrates default release builds to ROCm 10.2.0 (AMD Clang 24) while keeping backward compatibility with ROCm 7.2.x hosts.
It also accelerates GLM-5.3-Flash prefill and 4-stream MTP decode, adds reserved GLM prefix checkpoints under host pressure, and adds unified `MoeSgStageKernel<1..4>` for Qwen4.

### ROCm 10.2.0 migration and compatibility bridge

- Migrated release plugins, installer, updater, and Dockerfile builds to ROCm 10.2.0 (`AMD Clang 24`).
- Added `--compat-series 7.2` release bridge tooling so ROCm 7.2.x hosts continue to install and run cleanly.
- Retuned LLVM 24 codegen across engine kernels and reduced plugin VGPR spills on `gfx1151`.

### GLM-5.3-Flash (`libcrucible_glm5next.so`)

- Added GLM-5.3-Flash text prefix checkpoint reuse across requests (PR `#62`, contributed by `@LeoStehlik`).
- Added optional reserved pinned frontier buffers (`--slot-checkpoints 1`) to keep single-stream GLM text checkpoints reusable under host memory pressure (PR `#64`, contributed by `@LeoStehlik`).
- Added MALL-strip `K=6` prefill, 256-row split MoE prefill, Split-V KDA WY prefill, and `BQ=2` FlashMLA prefill.
- Preserved the `v0.44.6` `K=6` `half_amortized` threshold under `CRUCIBLE_EXACT=1` and removed a duplicate small-tail FP16 guard in `LaunchGlm5NextLinearEx`.
- Fused FP16 grouped MoE combine with the FP16 mHC residual update, cutting `21 GiB` of DRAM traffic at `16K` and `42 GiB` at `32K`.

### Qwen4-35B-A3B and Qwen3.8-Flash-Next

- Added unified `MoeSgStageKernel<1..4>` (`CRUCIBLE_MOE_B128=13`) with zero VGPR spills on Flash-Next and uniform shared-expert `K` validation in `weight_validation.h` and `MoeSgStageOn`.

### Measured results and gates (As of v0.44.7, ROCm 10.2.0 native runtime on `gfx1151`)

Measured on `GLM-5.3-Flash-exl3-sc_2.60bpw` (`libcrucible_glm5next.so`, vs `v0.44.6`):

- Prefill: `pf_2048` `550.13` to `559.70 tok/s` (`+1.74%`), `pf_16384` (`--prefill 4096`) `556.62` to `564.97 tok/s` (`+1.50%`), `pf_32768` `531.78` to `534.33 tok/s` (`+0.48%`).
- Decode: `c4_mtp3` `38.95` to `41.67 tok/s` (`+6.98%`), `C=1 AR >2K` `14.49` to `14.74 tok/s` (`+1.73%`), `C=1 AR <=2K` `15.45 tok/s` (vs `15.49 tok/s`).
- Exact parity (`CRUCIBLE_EXACT=1` vs `v0.44.6`): `100%` exact across `c1_ar_le2k`, `c1_ar_gt2k`, `c1_mtp3_code`, `c4_mtp3`, and prefix cache `tok0`.

Measured on `Qwen4-35B-A3B` `4.08 bpw` (`CRUCIBLE_PLE_HOST=1`, `--prefill 4096 --n 128`, vs `v0.44.6`):

- `prose_3669` AR (`--spec 0`): prefill `3,767.7` to `3,836.2 tok/s` (`+1.82%`), decode `69.42` to `69.57 tok/s` (`+0.22%`).
- `code_5079` MTP: prefill `3,719.3` to `3,835.0 tok/s` (`+3.11%`), decode `121.87` to `122.53 tok/s` (`+0.54%`).
- `code_43441` MTP: prefill `3,780.9` to `3,850.2 tok/s` (`+1.83%`); under `CRUCIBLE_EXACT=1`, `23.02 ms/fwd` (`106.11` vs `106.09 tok/s`, `128/128` exact, prefill `+1.39%`).
- Exact parity (`CRUCIBLE_EXACT=1`, `code_5079`): `0.000000` logit diff (`bytes_equal=True`, `32/32` greedy tokens).

Measured on `Qwen3.8-Flash-Next` `4.05 bpw` (`--ctx 8192 --prefill 4096 --n 128`, vs `v0.44.6`):

- `prose_3669` AR (`--spec 0`): prefill `1,767.0` to `1,794.8 tok/s` (`+1.57%`), decode `36.75` to `37.42 tok/s` (`+1.82%`, `128/128` exact).
- `code_5079` MTP: prefill `1,576.2` to `1,610.7 tok/s` (`+2.19%`, `128/128` exact).
- Exact parity (`CRUCIBLE_EXACT=1`, `code_5079`): `0.000000` logit diff (`bytes_equal=True`, `32/32` greedy tokens).

Register and GPU unit gates (`gfx1151`, As of `v0.44.7`):

- `libcrucible_glm5next.so` compiles `159/159` kernels with `SCRATCH=0, VSPILL=0, SSPILL=0` on both ROCm 10.2.0 and ROCm 7.2.4.
- `libcrucible_qwen4.so` (`1,129` kernels) and `libcrucible_flashnext.so` (`893` kernels) cut VGPR-spilling kernels from `15` on ROCm 7.2.4 to `11` on ROCm 10.2.0.
- All `24/24` standalone GPU test runs pass (`qwen4_moe_sg_stage_gpu_test`, `test_glm5next_moe_post`, `test_glm5next_gpu_parity`, `test_glm5next_e2e_synthetic`) across ROCm 10.2.0 native runtime, ROCm 7.2.4 compat runtime, and ROCm 7.2.4 builds in both default and `CRUCIBLE_EXACT=1` modes.

## v0.44.6 (2026-12-11)

Release v0.44.6 speeds up Qwen4-35B-A3B decode and long-context MTP acceptance, and accelerates GLM-5.3-Flash prefill and decode on `gfx1151`.

### Qwen4-35B-A3B long-context MTP and decode

- Set Qwen4 default `--mtp-prefix 0` with KV-only bulk `MtpWarm` and merged 16,384-row launches.
- Lowered Qwen4 `kMtpBulkMinPairs` to `128` while keeping Flash-Next defaults unchanged at `4096` and `1024`.
- Added Qwen4 HC Q8 lookahead, dead-row skip, regime-aware `PublishWeights`, `GdnVerify` cleanup, and generalized `PersistentHcQ8<1..8>`.

### GLM-5.3-Flash prefill and decode (`libcrucible_glm5next.so`)

- Added 4-wave `NB=2` MoE grouped WMMA (`Glm5NextMoeGroupedWmmaHalf4W128Kernel`) and `K=6` prefill output kernels.
- Added clamped IEEE-754 RNE FP16 prefill streams, fused 1-pass `Glm5NextKdaFgaBProjWmmaF16Kernel`, `LowP` KDA WY prefill, and `BQ=8` batched DSA scoring.
- Added 1 KiB E4M3FN FP8 LDS LUT MLA flash attention with a 2x Q-reuse `F16Fast` prefill variant (disabled under `CRUCIBLE_EXACT=1`).
- Added 3-WG/CU `Glm5NextMoeDedupHalfGemvKernel<4>`, zero-barrier EXL3 `StreamGemv<8/12/16>`, shared-weight MLA decode up to `B <= 16`, and split-head BF16 KDA decode.
- Added device-chained MTP drafting with GPU softmax probabilities, batched multi-slot MTP warm, lazy GPU `CopyLogits`, and calibrated adaptive MTP depth.
- Cleared GPU logit views in `glm5next_ffi.hip` catch handlers and guarded `d_argmax_prob` and `d_trunk_hidden` multi-slot buffers.

### Measured results and gates (As of v0.44.6)

Stacked on `Qwen4-35B-A3B` `4.08 bpw` (`gfx1151`, `--prefill 4096 --n 128`, interleaved ABBA vs `v0.44.5`, warm start):

- `code_130323` (`--ctx 262144`, 2 pairs): decode `76.72` to `115.91 tok/s` (`+51.08%`, `2/2` wins, MTP accept `43.3%` to `79.2%`).
- `code_43441` (`--ctx 65536`, 4 pairs): decode `102.86` to `114.97 tok/s` (`+11.77%`, `4/4` wins, MTP accept `65.1%` to `79.6%`); full-prefix prefill `3,903.0 tok/s`.
- `code_5079` (`--ctx 8192`, 4 pairs): decode `118.07` to `123.83 tok/s` (`+4.88%`, `4/4` wins); prefill `3,874.8 tok/s`.
- `prose_3669` AR (`--spec 0`, `--ctx 8192`, 4 pairs): decode `67.45` to `70.11 tok/s` (`+3.94%`, `4/4` wins); prefill `3,960.7 tok/s`.
- Qwen4 parity (`v0.44.5` vs `v0.44.6`): `0.000000` logit diff (`bytes_equal=True`) on `CRUCIBLE_EXACT=1` `code_5079` (`32/32`) and default `prose_3669`, `code_5079`, and `code_43441` (`128/128`).
- Qwen4 `serve --streams 4`: solo and `C4` runs match `v0.44.5` token for token.

Measured on `GLM-5.3-Flash-exl3-sc_2.60bpw` (`gfx1151`, `libcrucible_glm5next.so`, vs `v0.44.5`):

- Prefill ABBA (`--prefill 2048`): `2K` `552.0 tok/s` (`+9.7%`), `8K` `538.1 tok/s` (`+11.5%`), `16K` `528.7 tok/s` (`+11.6%`), `32K` `519.6 tok/s` (`+11.9%`).
- Prefill ABBA (opt-in `--prefill 4096`): `8K` `552.1 tok/s` (`+7.7%`), `16K` `552.8 tok/s` (`+8.0%`).
- Decode ABBA (`0.000000` bit-exact): up to `+19.5%` on `c4_mtp3`, `+17.6%` on `c1_mtp3_think`, and `+13.0%` on `c1_mtp3_prose`.
- Stacked live sanity (`--prefill 2048`, 4 streams): `pf_2048` `504.9` to `560.3 tok/s` (`+11.0%`), `c4_mtp3` `38.19` to `42.98 tok/s` (`+12.5%`).
- Parity and quality: `CRUCIBLE_EXACT=1` stays `0.000000` bit-exact; default prefill `KL <= 1.49e-6`.

Register and GPU unit gates (`gfx1151`, As of `v0.44.6`):

- `tools/kernel_regs.py compare --strict` passes on `libcrucible_qwen4.so` (`1,125` kernels, `0` new scratch, `0` new spills) and `libcrucible_glm5next.so` (`147/147` kernels, `0` scratch, `0` spills).
- GPU unit tests pass: `qwen4_mtp_warm_kv_only_gpu_test`, `persistent_hc_q8_gpu_test` (`64` cases), `gdn_verify_qwen4_gpu_test` (`128` cases), `test_glm5next_gpu_parity`, and `test_glm5next_e2e_synthetic` (both default and `CRUCIBLE_EXACT=1`).

## v0.44.5 (2026-12-11)

Release v0.44.5 speeds up Qwen4-35B-A3B prefill and single-stream decode with zero precision loss.
All three engine changes are bitwise equal to v0.44.4 across greedy and exact modes.

### Qwen4-35B-A3B MoE prefill

- Enabled `kPcFatDown`, 2-tier `PcProduce` (`CH={3,6}`), bank-free `kTileAPlaneSkew16`, and coalesced `uint4` `xd` stores (`engine/layers/prefill_moe_tile.h`).
- Vectorized `PrefillMoeCombineKernel` for faster MoE output accumulation (`engine/layers/prefill_moe.h`).

### Qwen4-35B-A3B MTP decode and long-context QSA

- Added KV-only MTP catch-up attention (`MtpAttentionKvOnly`, `MtpAttentionLastRow`) to skip unused Q, `o_proj`, and MoE work on rows `0..R-2`.
- Upgraded `AsyncHead` to `LinRingRowsKernel<R>` and enabled overlap by default for Qwen4 greedy solo CLI and `batched_serve.h::Solo`.
- Added GPU-chained `MtpChainGpu` and Qwen4-calibrated `DraftCosts::Qwen4()` with `--draft-value 1` enabled by default on Qwen4.
- Enabled single-pass `QsaTopRegKernel` above 32K context for Qwen4 decode and verify (`1.31x` to `1.60x` faster `QsaTop` on `43.4K` to `256K`).
- Flash-Next defaults and code paths stay unchanged.

### Measured results and gates (As of v0.44.5)

Measured stacked on `Qwen4-35B-A3B` `4.08 bpw` (`gfx1151`, `--prefill 4096 --n 128`, interleaved ABBA vs `v0.44.4`, warm start):

- `code_43441` (`--ctx 65536`, 6 pairs): prefill `4,024.9` to `4,048.3 tok/s` (`+0.58%`, `6/6` wins); decode `101.47` to `102.95 tok/s` (`+1.46%`, `6/6` wins).
- `code_5079` (`--ctx 8192`, 6 pairs): prefill `3,837.4` to `3,880.3 tok/s` (`+1.12%`, `5/6` wins); decode `113.11` to `118.16 tok/s` (`+4.47%`, `6/6` wins).
- `prose_3669` (`--ctx 8192`, 4 pairs): prefill `3,725.5` to `3,816.5 tok/s` (`+2.44%`, `4/4` wins); decode `116.05` to `117.99 tok/s` (`+1.67%`, `4/4` wins).
- Parity (`v0.44.4` vs `v0.44.5`): `0.000000` logit diff (`bytes_equal=True`) on `CRUCIBLE_EXACT=1` `code_5079` (`32/32`) and default `prose_3669`, `code_5079`, and `code_43441` (`128/128`).
- Batched serve (`--streams 4`): solo, `C4`, and post-overlap `top_logprobs` / sampled (`H2`) runs match `v0.44.4` token for token.
- Register gate (`gfx1151`): `tools/kernel_regs.py compare --strict` passes (`1,120` kernels, `0` new scratch, `0` spills).
- GPU unit tests (`gfx1151`): `qsa_mtp_kv_only_test` (`70/70` Q4+FN), `qsa_top_reg_test` (`240/240` Q4+FN), `prefill_glue_test`, and `qwen4_batch_rows_test` pass.

## v0.44.4 (2026-12-10)

Release v0.44.4 pushes Qwen4-35B-A3B prefill past `4,000 tok/s` on `gfx1151` by stacking overlapped LDS `PrefillHcMixHiKernel` staging, in-LDS streaming FP16 GDN `q/k` preparation, and an 8-wave 8-row QSA union flash kernel, and adds an EXL3 quantizer tool for Qwen4 `1207` MTP sidecars.

### Qwen4-35B-A3B prefill (above `4,000 tok/s`)

- Overlapped `H16` loads and coalesced stores in `PrefillHcMixHiKernel` (`engine/layers/prefill_hc_hi.h`) with per-wave 2-stream `16 KiB` LDS staging and `raw_buffer_load_b128` (`verify:hc_mix` `-80.28 ms` / `-11.95%` on `code_43441`).
- Streamed the GDN `q/k` depthwise convolution epilogue in LDS and stored `pf_gdn_.q/k` in FP16 (`verify:lin_gemm` `-53.33 ms`, `verify:gdn_core` `-68.42 ms` / `-8.69%` on `code_43441`).
- Added the 8-wave 8-row QSA union flash prefill kernel (`QsaUnionStage8Kernel`, `QsaUnionBuild8Kernel`) with bank-free packed `ds_store_b32` and DPP `StageStoreV` (`verify:qsa_flash` `-46.97 ms` / `-3.61%` on `code_43441`).
- Measured stacked on `Qwen4-35B-A3B` `4.08 bpw` (`--prefill 4096 --n 128`, `gfx1151`, 6 interleaved ABBA pairs vs `v0.44.3`, warm start, `CRUCIBLE_PROFILE` off):
  - `code_43441` (`--ctx 65536`): `3,935.3` to `4,021.1 tok/s` mean (`+85.8 tok/s`, `+2.18%`, `-235.7 ms`, `6/6` pairs won; warm `CRUCIBLE_PROFILE=1` total `10,985.72` to `10,738.36 ms`, `-247.36 ms`).
  - `code_5079` (`--ctx 8192`): `3,753.2` to `3,858.6 tok/s` mean (`+105.4 tok/s`, `+2.81%`, `-37.2 ms`, `6/6` pairs won).
- Parity and register gates (`gfx1151`, As of `v0.44.4`):
  - `CRUCIBLE_EXACT=1` (`code_5079`, `--n 32 --spec 0`): `bytes_equal=True`, `max_abs_diff=0.000000`, `32/32` bit-exact.
  - Default mode KL vs `v0.44.3`: `prose_3669` `KL=3.83e-3`, `code_5079` `KL=3.69e-5`, `code_43441` `KL=2.13e-7` (all `top1_match=True`, `32/32` greedy token match).
  - `tools/kernel_regs.py compare --strict`: `1,116` kernels (`12` changed), `0` new scratch, `0` more scratch, `0` spills (`PASS`).
  - GPU unit suites: `gdn_wy_wmma_qwen4_gpu_test` (`35/35`), `qsa_union_flash_test` (Qwen4 and Flash-Next), `hc_mix_hi_gpu_test`, and `qwen4_batch_rows_test` all pass.

### Qwen4 `1207` EXL3 MTP sidecar quantizer

- Added `tools/quantize_qwen4_mtp_exl3.py` (with unit tests in `tests/test_quantize_qwen4_mtp_exl3.py`) to quantize Qwen4 `1207` MTP sidecars to EXL3 while keeping `mtp.fc_embedding` and `mtp.fc_hidden` in BF16 (`-48%` sidecar size, `+5.35` / `+4.78 tok/s` single-stream, `+17.4%` C12 `decode_agg`).

## v0.44.3 (2026-12-10)

Release v0.44.3 accelerates Qwen4-35B-A3B prefill with a 24 MiB MALL-resident MoE ring buffer and clamped NaN-preserving FP16 bulk residual storage (`pf_H_`), and generalizes `README.md` and the documentation tooling for multi-model Crucible with positive provenance.

### Qwen4-35B-A3B prefill

- Added a 16-unit (`24 MiB <= 32 MiB` MALL) deadlock-free ring buffer for `xg`/`xu` in `PrefillMoePcFatPairKernel` with deterministic expert-major `PrefillDownItemsOrdered` (`code_43441` `3,619.4` to `3,700.0 tok/s`, `+80.6 tok/s`, `3/3` ABBA pairs, `128/128` bit-exact, `0` scratch/spills).
- Stored the Qwen4 bulk prefill residual stream (`pf_H_`) in clamped IEEE-754 RNE FP16 (`[-65504, 65504]`, NaN-preserving via `engine/gfx1151/fp16_clamp.h`), reducing `verify:moe_combine` by `31.7%`, `verify:hc_dots` by `21.5%`, and `verify:hc_mix` by `10.7%`.
- Measured on `Qwen4-35B-A3B` `4.08 bpw` (`--prefill 4096`, `gfx1151`, 6 drift-balanced ABBA pairs each):
  - `code_43441`: `3,889.7 tok/s` mean (`+196.7 tok/s` / `+5.33%` over the MoE ring baseline; `+264 tok/s` over `v0.44.2`; `6/6` pairs won).
  - `code_5079`: `3,747.8 tok/s` mean (`+172.2 tok/s` / `+4.82%`; `6/6` pairs won).
- Parity and register gates (`gfx1151`): `CRUCIBLE_EXACT=1` `0.000000` bit-exact (`32/32`), `PrefillBlockBatch` `24/24` exact, `KL < 0.02` across `code_5079`, `code_43441`, and `prose_3669`, and `0` new scratch or spills (`tools/kernel_regs.py compare --strict`).

### Multi-model README and documentation

- Generalized `README.md` for all supported Crucible model families and switched README tooling (`tools/readme/readme_results.py`) to positive provenance (`As of vX.Y.Z`), with unit coverage in `tests/test_readme_results.py`.
- Updated `docs/QWEN4.md`, `docs/GLM5.md`, `docs/LONG_CONTEXT.md` (generated `long` block), `docs/README.md`, and `docs/SERVER.md`, and recorded verified per-family model weight licenses in `docs/THIRD_PARTY.md`.

## v0.44.2 (2026-12-10)

Release v0.44.2 accelerates GLM-5.3-Flash (`libcrucible_glm5next.so`, Phases 7 and 8) prefill and 4-stream concurrent MTP3 decode, speeds up Qwen4 prefill with HC/MtpWarm optimizations and a fused Chunk-64 FP16 WMMA WY/UT GDN kernel, and eliminates a draft-capture `flock` race across concurrent child spawns.

### GLM-5.3-Flash prefill and concurrent MTP (`libcrucible_glm5next.so`, Phases 7 and 8)

- Added 8-wave `128x128` half-integer MoE grouped WMMA (`-134 MiB` workspace RAM), BF16 WMMA DSA block scorer with bitonic top-K, `64x128` MLA absorb/unabsorb with FP16 `o_lat`, zero-bank-conflict KDA WY WMMA with fused `GateNorm` and L2-resident `lg_local`, 4-token tiled fused KDA short-conv + L2 norm + beta, `HalfGemmOutKernel<1>` for `K=6` prefill, double-buffered `Glm5NextExl3StreamGemvKernel<8>` / `<16>`, streaming `b64` `Glm5NextMoeDedupHalfGemvKernel`, and `CaptureMtpOnly` / `RestoreMtpOnly` rollback (`0` scratch/spills across all `124` kernels, `0` edits to `engine/engine.hip`).
- Measured on `GLM-5.3-Flash-exl3-sc_2.60bpw` (`101.437 GiB`, `4 x 256K` slots, `--vision`):
  - Cold prefill (`2K` / `8K` / `16K`): `500.4` / `479.9` / `470.2 tok/s` at `--prefill 2048` (`9.96 GiB` available) and `504.0` / `515.1` / `507.9 tok/s` at opt-in `--prefill 4096` (up from `436.6` / `370.8` / `342.6 tok/s` in `v0.44.0`).
  - 4-stream concurrent MTP3 (`CONC_M3_4`): `41.68 tok/s` at `--prefill 2048` and `42.32 tok/s` at `--prefill 4096` (`+31.3%` / `+33.3%` over `v0.44.0` `31.75 tok/s`, `0` token mismatches).

### Qwen4 prefill (HC/MtpWarm and Chunk-64 FP16 WMMA WY/UT GDN)

- Raised Qwen4 `kHcWsCompute=6` (8 waves/block), added MTP HC fragment copies, switched `MtpWarm` `fh` to one contiguous GEMM, and added `Bf16PrefillGemm128Kernel` M-supertiling (`-41.3%` `mtp_bulk:lin_in`, `+43.6 tok/s` on `code_5079`, `128/128` bit-exact).
- Added the fused 64-block FP16 WMMA WY/UT GDN prefill kernel (`GdnPrefillWyWmmaKernel<false>`, `0` scratch/spills, agent-scope release/acquire ring sync, `CRUCIBLE_EXACT=1` `0.000000` bit-exact): cuts `verify:gdn_core` by `12.8%` on `code_5079` (`110.5 -> 96.3 ms`) and `14.5%` on `code_43441` (`914.6 -> 782.2 ms`), adding another `+45.0` to `+64.4 tok/s` on `code_5079` (`3,552.6 tok/s`) and `+42.9 tok/s` on `code_43441` (`3,625.3 tok/s`) on `Qwen4-35B-A3B` `4.08bpw`.

### Reliability fix

- Explicitly unlock draft-capture `flock(LOCK_UN)` before closing the lock file descriptor so concurrent child spawns cannot retain the lock across the `fork()`/`execve()` window.

## v0.44.1 (2026-12-10)

Release v0.44.1 unlocks Qwen4 batched MTP and high-concurrency prefill (`Lever 1A + 1B + 2`), defaults `GET /v1/models` to the detected model name across all 6 model families (Issue #43), adds fail-closed startup `--lora` support for `lm_head`-only PEFT LoRA adapters (Issue #50), and ships glibc arena heap reclamation, clean managed soak preemption shutdown, and async-signal-safe directory permission recovery in `state_disk_test`.

### Qwen4 batched MTP and concurrency (`Lever 1A + 1B + 2`)

- Raised the default MTP warm-up prefix window (`--mtp-prefix` / `--mtp-window`) to `4096` rows (`+7.0%` on `code_512`, `+4.3%` on `code_175533`).
- Wired FFI `PrefillBatch` up to `16,384` launch rows and skipped unbatched MTP flush during `C >= 8` pure-AR passes (C12 `ttft_max`: `-72.3%` cold, `4.82 s` to `1.33 s`; `-72.9%` warm, `4.68 s` to `1.27 s`).
- Widened `MtpSpans` to `16` slots and enabled `R=17..32` WMMA verification (`0` new scratch, `100%` bit-exact for `R <= 16` and `CRUCIBLE_EXACT=1`). Measured on `Qwen4-35B-A3B` `4.08bpw`: C12 Code `365.45 tok/s` `decode_agg` / `376.09 tok/s` `steady` (`+30.8%` / `+35.0%`), and C12 Prose `312.61 tok/s` `decode_agg` / `318.90 tok/s` `steady` (`+13.7%` / `+16.3%`).

### Server model ID, `lm_head` LoRA, and stability fixes

- **Default served model ID (Issue #43, reported by @ajaxdude):** `GET /v1/models` defaults to the detected model name across all 6 model families while keeping `"model": "crucible"` (and `-abliterated` / `-looped`) as backwards-compatible request aliases. `--model-id` continues to override the served ID.
- **Startup `lm_head` PEFT LoRA adapter support (Issue #50, reported by @GergelyZsolt):** added fail-closed `--lora <dir>` startup loading for `lm_head`-only PEFT LoRA adapters. Verified on `gfx1151` against `LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA` (`r=37`, `BF16` `lm_head`, `<= 9.4e-7` parity, `0` scratch/spills).
- **Stability and operations fixes:** reclaimed transient grammar and request heap across glibc arenas (`malloc_trim`), ensured managed soak servers exit cleanly within the preemption grace window with `PR_SET_PDEATHSIG`, and restored restricted directory permissions via async-signal-safe cleanup on abort in `state_disk_test`.

## v0.44.0 (2026-12-10)

Release v0.44.0 adds full multimodal GLM-5.3-Flash (`Glm5NextForConditionalGeneration`) support via the standalone per-family plugin `libcrucible_glm5next.so` (text, `glm5_next_vision`, 4-stream mHC, 3:1 KDA + NoPE MLA/DSA hybrid attention, routed MoE with half-integer EXL3 `K=2.5`/`K=3.5` experts, MTP3 speculative decoding, concurrent batched MTP, `hipGraph` decode capture, and `4 x 256K` UMA auto-fit), wires `libcrucible_glm5next.so` into all release packaging, updater, installer, and Docker pipelines, and adds GLM-5.3-Flash chat template, reasoning effort, and XML tool-call parsing in `crucible-chat` and `crucible-server`.

### GLM-5.3-Flash (`libcrucible_glm5next.so`)

- Added the standalone Pillar-3 plugin `libcrucible_glm5next.so` (`engine/model/glm5next/`, `engine/ffi/glm5next_ffi.hip`, `engine/ffi/glm5next_backend.h`, CMake target `crucible_plugin_glm5next`, sole exported symbol `crucible_plugin_v1`, zero edits to `engine/engine.hip`).
- Implemented exact EXL3 `mul1` pack loading across all 151,554 checkpoint tensors (including half-integer `K=2.5` and `K=3.5` routed experts), 4-stream mHC with Sinkhorn-Knopp stabilization, 34-layer KDA linear attention with chunkwise WY WMMA prefill and zero-replay speculative snapshots, 11-layer NoPE MLA with per-token FP8 E4M3FN latent KV cache and `kpool=4` compressed DSA radix top-K selection, 288-expert top-8 sigmoid `noaux_tc` MoE with deduplicated decode and token-grouped WMMA prefill, 1-layer MTP speculative decoding (`spec=1..3`), concurrent batched MTP, `hipGraph` decode capture, and 24-block `glm5_next_vision` multimodal image encoding (`image_token_id = 154854`).
- Added GLM-5.3-Flash pack detection, UMA memory-fit planning (`4 x 256K` and `2 x 524K` auto-fit, plus explicit `--streams 1 --ctx 1048576` on 128 GB UMA), `crucible-chat` verbatim template rendering, reasoning effort control, and `<tool_call>` streaming parser (`rust/crucible-chat/src/glm5next.rs`, `rust/crucible-server/src/cli/formats.rs`, `rust/crucible-server/src/cli/uma_fit.rs`, `rust/crucible-server/src/cli/plugin_link.rs`).
- Measured on live `gfx1151` (`turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw`, `101.437 GiB`, balanced power profile, greedy `T=0`, `4 x 256K` slots, `71.81 s` load, `10.57 GiB` RAM free):
  - Single-stream decode (`80` tokens, bit-exact `MTP == AR`): code `15.07 tok/s` AR, `22.70 tok/s` MTP1 (`95.0%` acc), `28.29 tok/s` MTP3 (`78.6%` acc); prose `15.30 tok/s` AR, `22.75 tok/s` MTP1 (`90.2%` acc), `22.82 tok/s` MTP3 (`58.1%` acc).
  - Concurrent 4-stream decode (all `0` mismatches vs single-stream AR): `42.01 tok/s` AR, `43.95 tok/s` MTP1 (`92.6%` acc), `31.75 tok/s` MTP3 (`67.3%` acc).
  - Cold prefill: `344.6 tok/s` (`512`), `436.6 tok/s` (`2K`), `370.8 tok/s` (`8K`), `342.6 tok/s` (`16K`).
  - Multimodal vision (`224x224` red square): `PASS` (`1.523 s`).
- GPU register and isolation gates (`gfx1151`): `112/112` `libcrucible_glm5next.so` kernels report `SCRATCH=0, VSPILL=0, SSPILL=0`; `tests/glm5next/test_glm5next_gpu_parity` (`50/50`) and `tests/glm5next/test_glm5next_e2e_synthetic` pass live on `gfx1151`.

### Release packaging and documentation

- Wired `libcrucible_glm5next.so` into `tools/build_release_plugins.sh`, `tools/release_engine.py` (`--glm5next-plugin`), `tools/version_gate.py` (`glm5next_plugin_sha256`), `tools/crucible_cli/release.py`, `tools/crucible_cli/update.py`, `install.sh`, and `Dockerfile` (with unit tests in `tests/test_unified_release_assets.py` and `tests/test_docker_qwen4.py`).
- Added the GLM-5.3-Flash user guide in [docs/GLM5.md](docs/GLM5.md).

## v0.43.2 (2026-12-09)

Release v0.43.2 fixes Qwen4 Dec 7 (`1207`) MTP auto-fetch overrides (Issue #48), adds mixed-format official Dec 7 (`1207`) `mtp4.safetensors` sidecar loading on Qwen4 EXL3 checkpoints, accelerates Qwen4 EXL3 prefill (`K = 7/8` dense and MoE PC kernels, single-launch 5K prefill, 8-wave `QsaUnionStageKernel`), quantizes DFlash2 to block-64 Q8 with calibrated adaptive verify depth (`--draft-q 0.15`), widens batch concurrency to 16 streams with `12 x 256K` UMA auto-fit (`CRUCIBLE_COMPACT_STATE=1` default, runtime EXL3 `CRUCIBLE_QSA_POOL_BF16=auto`, opt-in `CRUCIBLE_PERSISTENT_DECODE=1`, and Qwen4 `MoeSg` C12 tuning), and ports native Rust `DraftCapture` and `DraftStats` into `crucible-server`.

### Qwen4 `1207` MTP sidecar and Issue #48 fix

- Fixed Issue #48 in `rust/crucible-server/src/cli/mtp_fetch.rs`, `tools/fetch_qwen4_mtp_bf16.py`, and `engine/model/flashnext/weight_validation.h`: probes checkpoint MTP revision (`pre-1207` vs `1207`) before fetching `mtp_fc_hidden_bf16.safetensors` so `1207` packs are never overwritten with pre-1207 weights, and prunes stale `mtp.*` index entries when attaching `mtp4.safetensors`.
- Added mixed-format official Dec 7 (`1207`) BF16/FP8 `mtp4.safetensors` sidecar support on Qwen4 EXL3 checkpoints (`engine/model/flashnext/weight_validation.h`, `engine/model/flashnext/model.h`, `engine/engine.hip`, `rust/crucible-server/src/cli/uma_fit.rs`). Measured on live `gfx1151` (`balanced`, `CRUCIBLE_PLE_HOST=1 CRUCIBLE_PERSISTENT_DECODE=1`, real repository prompts, `--prefill 4096 --n 128`, `128/128` bit-exact greedy and sampled):
  - `EXL3 4.08bpw + 1207`: `prose_3669` `105.00 tok/s` (`1.56x` AR), `code_5079` `129.60 tok/s` (`1.93x` AR, `+17.3%` over pre-1207 `110.52 tok/s`, matching native `FP8 + 1207` `2.02` drafts accepted per forward), `prose_31269` `110.18 tok/s` (`1.67x` AR), `code_43441` `109.27 tok/s` (`1.65x` AR), `prose_126126` `94.80 tok/s` (`1.46x` AR), `code_175533` `90.97 tok/s` MTP-3 (`1.42x` AR); sampled (`T=0.7, seed=42`) `code_5079` `54.37 -> 78.58 tok/s`.
  - `EXL3 5.05bpw + 1207`: `prose_3669` `99.72 tok/s` (`1.80x` AR), `code_5079` `112.25 tok/s` (`2.03x` AR; sampled `46.55 -> 75.08 tok/s`), `code_43441` `83.33 tok/s` (`1.51x` AR).

### Qwen4 prefill, DFlash2 `Q8_64`, and `12 x 256K` concurrency

- Accelerated Qwen4 EXL3 prefill (`engine/exl3/prefill_half.h`, `engine/exl3/prefill_linear.h`, `engine/model/flashnext/prefill_launch.h`, `engine/layers/kernels/qsa_union_lds.h`, `engine/layers/kernels/prefill_qsa_union.h`): lowered `kPrefillMoeTileRows` to `3072` for Qwen4, added `K = 7/8` `GemmDecodeCopyKernel` and `PrefillMoePcFatPairKernel`, merged the final partial prefill chunk past `DraftWarmupStart` on Qwen4, and balanced `QsaUnionStageKernel` across all 8 waves (`4` compute + `4` K/V loader waves, `253 -> 251 VGPR`, `0` scratch/spills). Measured prefill on `EXL3 4.08bpw + 1207`: `3,573.5` to `3,621.7 tok/s` across `3.7K` to `43K` tokens, `3,465.3 tok/s` at `126K`, and `3,374.6 tok/s` at `175K` (`EXL3 5.05bpw + 1207`: `3,466.7` to `3,571.0 tok/s` across `3.7K` to `43K`).
- Quantized the 5-layer DFlash2 drafter body to block-64 Q8 (`-259.5 MB` GPU weights, conflict-free decode GEMV and WMMA prefill kernels), removed redundant draft copy and FP64 RoPE overhead, and enabled calibrated default adaptive verify depth (`--draft-q 0.15` for `--dflash`; `--draft-q 0` disables trimming) (`engine/runtime/qwen4_dflash2.h`, `engine/runtime/dflash_lookup_greedy.h`, `engine/cli/gen_cli.h`). Measured on `EXL3 4.08bpw` (`128/128` bit-exact greedy and sampled): `code_512` `119.71 tok/s`, `code_4096` `109.22 tok/s`, `code_5079` `110.28 tok/s` (`1.64x` AR), `prose_3669` `96.89 tok/s`, `code_32768` `94.83 tok/s`.
- Widened batch concurrency to 16 streams (`kMaxStreams = 16`, `--streams 1..16`, `CRUCIBLE_COMPACT_STATE=1` default, runtime `CRUCIBLE_QSA_POOL_BF16=auto` selecting BF16 `ik_pool` on EXL3 and FP32 on FP8, opt-in `CRUCIBLE_PERSISTENT_DECODE=1` 32-WG Qwen4 `R = 1` int8 HC fusion, and Qwen4 `MoeSg` compact 2/4-row bodies with `CBD = 2` down units). Default-flag `crucible serve` on a 128 GB host with `EXL3 4.08bpw + 1207` auto-fits `12 x 262,144` sessions (`92.52 GiB` GTT, `28.28 GiB` `MemAvailable`, zero `mtp_fc_hidden_bf16` fetch). Measured `C12` (`256` output tokens, `cached = 0`, `48/48` streams bit-exact vs `C1`): `211.60 tok/s` steady (`168.74` `decode_agg`) on `~384`-tok prompts and `221.83 tok/s` steady (`171.56` `decode_agg`) on `~475`-tok code prompts.
- Ported native `DraftCapture` and `DraftStats` (`--draft-capture`, `--draft-stats`) into `rust/crucible-server` with symlink-safe git-tree checks and post-close lock guards.
- Fixed the Rust 1.91 minimum supported version across the workspace and container build (`Dockerfile` `rust:1.91-slim-bookworm`, workspace `rust-version = "1.91"`, `tests/test_docker_qwen4.py`, `docs/QUICKSTART.md`, and `docs/UPDATES.md`; thanks to @ginkel (Thilo-Alexander Ginkel), PR #44).
- GPU register and parity gates (`gfx1151`): `tools/kernel_regs.py compare --strict` reports `0` new scratch and `0` increased scratch across `1,085` Qwen4 kernels and `877` Flash-Next kernels; `qwen4_dflash2_test`, `qwen4_batch_rows_test` (`16/16`), `gdn_verify_qwen4_gpu_test` (`128/128`), and `qsa_union_flash_test` (`7/7`) pass; `72/72` generation runs (`128/128`) and `48/48` concurrent streams pass bit-exact parity (`0` mismatches across `21,504` output tokens).

## v0.43.1 (2026-12-08)

Release v0.43.1 eliminates per-token mask copy overhead in constrained sampling (Issue #23), adds the pooled loop pass-bank allocator and Rust server looped support, completes Inkling 2 Mini Phase 3A/3B plugin ABI, batch-v1 streaming, and DSpark MTP gfx1151 GPU kernels, adds Qwen4-27B dense Phase 3 host loader and UMA CLI support, and fixes swarm soak Segment 1 replay, timeout, and cache eviction issues.

### Constrained sampling and engine updates

- Eliminated per-token 256K vocabulary mask copies in `MaskedKeyedDraw` and `ChooseKeyed` (`engine/runtime/constraint.h`, `engine/runtime/sampling.h`; Issue #23, PR #41), with capped `top_k` fast path and linear fallback for `top_k >= vocab`. Verified in live gfx1151 ABBA against `v0.43.0` on Flash-Next 4.05: `struct_fallback_ms` dropped by `89.2%` (`324.80 ms` to `35.10 ms`) on `4k_json_constrained` (`+2.79%` decode, `63.72` to `65.50 tok/s`) and by `96.5%` (`295.75 ms` to `10.23 ms`) on `4k_strict_tool` (`+2.71%` decode, `58.40` to `59.98 tok/s`).
- Added the pooled loop pass-bank allocator (`engine/runtime/loop_pass_pool.h`) and Rust server looped request support across OpenAI Chat Completions, Responses, and Anthropic Messages APIs (`rust/crucible-server/src/looped.rs`; PR #33).
- Added Qwen4-27B dense Phase 3 host loader plan, UMA memory fit, and CLI wiring (`engine/model/flashnext/qwen4_dense.h`, `rust/crucible-server/src/cli/`; PR #40).

### Inkling 2 Mini and swarm soak updates

- Added Inkling 2 Mini Phase 3A/3B plugin ABI (`libcrucible_inkling2.so` source-build target exporting only `crucible_plugin_v1`; not yet included in prebuilt release assets), 1M UMA CLI fit, live `batch-v1` token streaming with `crucible::sampling`, and DSpark MTP CPU oracle and `gfx1151` GPU kernels (`engine/model/inkling2/gpu_mtp_kernels.h`, `engine/ffi/inkling2_ffi.hip`, `tests/inkling2/test_inkling2_mtp_gpu.hip`; PR #42, PR #45). Verified on live `gfx1151` (`MTP GPU parity: bulk_logit=4.768e-07`, `libcrucible_inkling2.so` link gate and Rust streaming test pass).
- Fixed swarm soak driver findings from v0.43.0 Segment 1 (`tools/swarm_soak.py`, `tools/swarm_soak_lib.py`, `tests/test_swarm_soak.py`; PR #46): preserved `reasoning_content` replay for Qwen4 thinking turns, aligned `decode_disconnect` socket timeout with queued TTFT, and scaled `--conversation-cache-mib` safely against `MemTotal`.

## v0.43.0 (2026-12-07)

Release v0.43.0 ships the unified zero-Python Rust `crucible` server binary (`build/crucible`) with runtime per-family engine plugins (`libcrucible_qwen4.so` and `libcrucible_flashnext.so`), retires the Python `server/` package, adds Qwen4-27B dense gfx1151 kernels and Inkling 2 Mini Phase 1/2/chat support, fixes swarm soak thinking answer room and streamed `tool_calls` replay, and pins the Qwen4 MTP BF16 sidecar fetch to pre-1207 Hugging Face commit `4d35041fcd017a5608bd83bb65388757919d029c` with fail-closed SHA-256 verification.

### Unified zero-Python binary and retired Python server

- Replaced the Python `server/` package with the unified zero-Python Rust binary (`rust/crucible-server`, `rust/crucible-chat`, `rust/crucible-ffi`; PR #30, PR #32). One portable Debian 12 (`glibc <= 2.36`) binary with statically linked image codecs (`CRUCIBLE_STATIC_CODECS=1`, 4 `NEEDED` libraries, zero `libpython`, zero `libssl`, zero `RPATH`) serves OpenAI Chat Completions, Responses, and Anthropic Messages APIs.
- Added the `crucible_plugin_v1` C ABI (`engine/ffi/crucible_plugin_v1.h`, `engine/ffi/plugin_v1.cc`) and CMake `crucible_plugin` targets for `libcrucible_qwen4.so` and `libcrucible_flashnext.so`. `build/crucible serve` selects the plugin automatically from `config.json` and runs the engine in-process with `dlopen(..., RTLD_NOW | RTLD_LOCAL)`.
- Added native zero-config subcommands: `crucible serve <org>/<repo>[@rev]`, `crucible pull`, `crucible fetch-mtp`, and `crucible setup [--check]` with automatic `CRUCIBLE_PLE_HOST=1` for standalone `ngram_embedding.safetensors` checkpoints, 96 GB / 128 GB UMA auto-fit, and pinned ROCm 10.1 runtime bootstrap.
- Pinned Qwen4 `mtp_fc_hidden_bf16.safetensors` fetches in both `rust/crucible-server/src/cli/mtp_fetch.rs` and `tools/fetch_qwen4_mtp_bf16.py` to `Qwen/Qwen4-35B-A3B-FP8` commit `4d35041fcd017a5608bd83bb65388757919d029c` with fail-closed SHA-256 verification (`ce2ea0928ac4089db91bbc728e58772739df139f128764e005b1efadf05f15ef`).
- Added verified unified binary (`crucible-v0.43.0-linux-x86_64.gz` -> `build/crucible`) and per-family `.so` plugin (`libcrucible_{flashnext,qwen4}-v0.43.0-gfx1151-rocm7.2-linux-x86_64.so.gz` -> `build/lib/`) release packaging across `tools/release_engine.py`, `install.sh`, `tools/crucible_cli/update.py`, `tools/version_gate.py`, `tools/build_release_plugins.sh`, and the zero-Python multi-stage `Dockerfile`.

### Model, kernel, and soak updates

- Added Qwen4-27B dense config validation, CPU math ops, and gfx1151 kernels (QSA, GDN gate, SwiGLU; PR #27, PR #34).
- Added Inkling 2 Mini Phase 1 host CPU oracle, pack reader, and `QuantEmbedding` (PR #29), Phase 2 gfx1151 kernels, 3-arena allocator, and GPU parity suite (PR #31), and Inkling 2 Mini chat template and streaming parser in `rust/crucible-chat` (PR #36).
- Fixed multi-agent swarm soak (`tools/swarm_soak.py`, PR #35) to align `max_tokens` with thinking answer room and replay streamed `tool_calls`.

### Upgrading from v0.42.13 (or earlier)

Because older `./crucible update` (`v0.42.13` and earlier) downloads only `build/engine/crucible` and `build/engine/crucible-qwen4`, complete a one-time cutover inside your install folder (see `docs/UPDATES.md`):

- Release binary install: `git fetch --tags && git checkout v0.43.0 && ./install.sh engine && ./crucible service install`
- Source build install (requires Rust 1.88+): `git fetch --tags && git checkout v0.43.0 && make -j8 engine crucible && ./crucible service install`

## v0.42.13 (2026-12-06)

Release v0.42.13 fixes LLVM tail-merge double rounding in Qwen4 `GdnVerifyKernel`, adds native phase-dependent
thinking and output sampling (issue #17), adds opt-in BF16 QSA indexer pool storage (`CRUCIBLE_QSA_POOL_BF16`),
adds an opt-in UMA coherent CPU/GPU ring for host PLE gather (`CRUCIBLE_UMA_OVERLAP`), and adds the multi-agent
swarm soak driver.

### Engine and server changes

- Fixed LLVM tail-merge double rounding of `d[3]` in Qwen4 `GdnVerifyKernel` (`engine/layers/gdn_verify.h`),
  restoring bitwise parity between `CRUCIBLE_SPEC_SPAN=8` and `CRUCIBLE_SPEC_SPAN=13` on Qwen4 EXL3 checkpoints
  (`tests/gdn_verify_qwen4_gpu_test.hip`: 128 cases, 0 bit diffs; `tests/test_gdn_verify_qwen4_isa.py`; live Qwen4
  `4.08bpw` `--spec 7` bitwise match). Hardened `tools/bf16/score_kl.py` to reject duplicate `q_id` rows.
- Added native phase-dependent thinking and output sampling (`engine/runtime/sampling.h`,
  `engine/runtime/sampling_penalty.h`, `engine/runtime/constraint.h`, `engine/serve/serve_protocol.h`,
  `engine/serve/batch_session.h`, `engine/serve/batched_serve.h`, `server/api.py`, `server/http.py`,
  `server/__main__.py`, `tests/phase_sampling_test.cpp`, `server/tests/test_phase_sampling.py`). Requests in
  `batch-v1` can send `output_sampling`, `think_end_id`, and `in_thinking`, and the server adds
  `--output-sampling-preset` (`none` default, or `vendor-non-thinking`).
- Added opt-in BF16 QSA indexer pool storage (`CRUCIBLE_QSA_POOL_BF16=0` default, `engine/layers/cache_storage.h`,
  `tests/qsa_pool_bf16_test.cpp`, `tests/qsa_pool_bf16_kernel_test.hip`) that halves pool bytes and read bandwidth
  at long context while keeping FP32 scores.
- Added opt-in UMA zero-copy coherent CPU/GPU ring for host PLE gather (`CRUCIBLE_UMA_OVERLAP=0` default,
  `engine/gfx1151/uma_ring.h`, `tests/uma_ring_test.cpp`, `bench/uma_ring_verify.hip`), verified bitwise equal on
  Qwen4 `5.05bpw`, Qwen4 `4.08bpw`, and Flash-Next `4.05bpw`.
- Added the multi-agent swarm soak driver and fault injector (`tools/swarm_soak.py`, `tools/swarm_soak_lib.py`,
  `tests/test_swarm_soak.py`).
- GPU ISA against v0.42.12: `crucible` (`850 -> 851`, `0` existing functions changed, `+1` `UmaWaitKernel`) and
  `crucible-qwen4` (`1022 -> 1023`, `12` `GdnVerifyKernel` instantiations changed, `+1` `UmaWaitKernel`, `0`
  descriptor changes), with zero `RPATH`/`RUNPATH` and zero private build paths.

## v0.42.12 (2026-12-06)

Release v0.42.12 fixes a slot lease mismatch in `server/batch_backend.py` when `--short-streams` is enabled.
Engine device code is unchanged against v0.42.11 (`SAME ISA`).

### Short-streams slot lease fix

- Fixed kept-slot admission in `server/batch_backend.py` (`_slot_for` and `_admit_successor`) to match the
  smallest-fitting-free-slot rule of `BatchSession::FreeSlot` across both free slots and closed kept slots.
- Previously, a kept slot was already closed in the engine. When a continuation or regular turn opened on a larger
  slot class while a smaller closed kept slot fit the request, the engine leased the smaller slot and caused a
  fatal `ProtocolError` lease mismatch.
- `_slot_for` now waits when a smaller kept slot fits the request, and `_admit_successor` admits smaller kept
  classes first and swaps kept slot classes when `FreeSlot` selects another kept class, keeping the tracked slot
  multiset equal to `expected_contexts`.
- Added unit and randomized oracle tests in `server/tests/test_batch_backend.py` (`ShortStreamsKeptLeaseTest`).
- GPU ISA against v0.42.11: both `crucible` (`850 -> 850`, `0` changed) and `crucible-qwen4` (`1022 -> 1022`, `0`
  changed) are `SAME ISA` with zero `RPATH`/`RUNPATH` and zero private build paths.

## v0.42.11 (2026-12-06)

Release v0.42.11 raises the shared non-strict tool schema node and work budgets so large MCP and agent tool sets
(92 to 128 tools under the 128 KiB byte cap) are accepted cleanly, keeps the `v0.42.10` `4,096`-node cap on schemas
compiled into xgrammar (`response_format` `json_schema` and `strict: true` tools), makes schema-limit HTTP 400 errors
name the exceeded limit, and fixes the fake-engine shebang in `tests/test_qwen4_batch_gate.py`. Engine device code is
unchanged against v0.42.10 (`SAME ISA`).

### Server schema limits and CI test fix

- Raised `MAX_SCHEMA_NODES` from `4,096` to `16,384` and `MAX_SCHEMA_WORK` from `16,384` to `65,536` in
  `server/schema_limits.py` (preserving the 4:1 work-to-node ratio; `server/README.md` updated) so `MAX_SCHEMA_BYTES`
  (`128 KiB`) is the binding cap for normal non-strict multi-tool requests (`92` to `128` tools).
- Added `MAX_GRAMMAR_SCHEMA_NODES = 4,096` (shared per request) and `MAX_GRAMMAR_SCHEMA_WORK = 16,384` (per grammar
  schema) in `server/schema_limits.py` and enforced them in `server/structured.py` and `server/hy4_structured.py`
  across every schema sent to the xgrammar compiler (`response_format` `json_schema` and active `strict: true` tools;
  `/v1/responses` tools with omitted `strict` fall back to `strict: false` in `server/responses_strict.py` once the
  `4,096`-node grammar budget fills), keeping worst-case grammar compilation unchanged from `v0.42.10`.
  `MAX_SCHEMA_BYTES` (`128 KiB`), `MAX_SCHEMA_DEPTH` (`64`), `MAX_SCHEMA_REFERENCES` (`512`),
  `MAX_REFERENCE_CHAIN` (`32`), all 15 limits in `server/grammar_limits.py`, and the isolated grammar helper process
  are unchanged.
- Added `SchemaLimitError` in `server/schema_limits.py` and surfaced it in `server/tool_requests.py`,
  `server/structured.py`, and `server/tool_schema.py` so HTTP 400 responses name the exceeded limit constant and value
  without echoing client schema text.
- Measured CPU timings on x86-64 Linux (`server/tests/test_structured_guard.py`, `build/tests/constraint_text_check`
  with xgrammar 0.2.9):
  - Non-strict tool inspection (`MAX_SCHEMA_NODES = 16,384`, no grammar compile):
    - 92 MCP tools (`42.0 KiB`, `4,324` nodes): `15.9 ms` Python validation.
    - 128 MCP tools x 10 properties (`90.5 KiB`, `9,088` nodes): `13.0 ms` Python validation.
    - Adversarial node-dense schemas filling `16,384` nodes inside `128 KiB` (`3,274` tiny keys or max nesting depth
      plus `3,200` keys): `44.7` to `52.8 ms` Python inspection (`<= 53 ms`).
  - Grammar-compiled path (`MAX_GRAMMAR_SCHEMA_NODES = 4,096`, unchanged from `v0.42.10`):
    - Adversarial `4,094`-node (`817` required keys) and max-depth `4,071`-node (`790` required keys) schemas: `13.2`
      to `15.2 ms` Python validation, cleanly refused by the isolated grammar helper (`constraint_limit`) in `1.73` to
      `1.80 s`.
- Fixed `tests/test_qwen4_batch_gate.py` to write `#!{sys.executable}` instead of `#!/usr/bin/env python3` for fake
  engine and server test helpers so subprocesses run with the test venv interpreter (fixing the v0.42.10 CI failure).
- GPU ISA against v0.42.10: both `crucible` (`850 -> 850`, `0` changed) and `crucible-qwen4` (`1022 -> 1022`, `0`
  changed) are `SAME ISA` with zero `RPATH`/`RUNPATH` and zero private build paths.

## v0.42.10 (2026-12-05)

Release v0.42.10 adds EXL3 trellis-quantized `embed_tokens` decoding for Turboderp Qwen4-35B-A3B checkpoints (`3.17 bpw`
and `2.17 bpw`), fixes BF16 `mtp.fc_hidden` sidecar dispatch in `MtpSpans`, speeds up Qwen4 concurrent decode and
FP8+BF16 bulk prefill without changing output bits against v0.42.9, strips host build paths from release binaries with
`-ffile-prefix-map`, and adds the fail-closed Qwen4 batch exactness gate (`tools/qwen4_batch_gate.py`).

### Turboderp Qwen4 EXL3 checkpoints and draft-path fixes

- Added load-time decode for EXL3 trellis-quantized `embed_tokens` (`engine/exl3/embed_trellis.h`,
  `engine/model/flashnext/model.h`, `engine/model/flashnext/weight_validation.h`, `tests/embed_trellis_test.cpp`) when
  `embed_tokens.weight` is absent and `embed_tokens.trellis` is present, with 64-bit `EmbedTrellisK` overflow guards
  and a real-checkpoint 2-row golden fixture test.
- Added K3, K4, and K7 EXL3 draft-head support (`engine/runtime/draft_quant.h`) and prompt lookup drafting with
  `--dflash` in both greedy and sampled generation (`engine/runtime/dflash_lookup_greedy.h`,
  `engine/runtime/sampling_generation.h`, `engine/cli/gen_cli.h`, `tests/dflash_lookup_prop_test.cpp`,
  `tests/sampling_generation_test.cpp`).
- Fixed `MtpSpans` (`engine/runtime/batch_spec_forward.h`) to dispatch the BF16 `mtp.fc_hidden` sidecar on EXL3
  checkpoints.

### Qwen4 concurrent decode and FP8+BF16 prefill speedups

- Added wide EXL3 ring row kernels (`engine/exl3/ring_rows.h`, `engine/exl3/decode_gemv_ring_tu.hip`), kept square
  BF16 linears on float-x 4-row Split-4 chunks for `R = 1..16` and DFlash2 fixed-`R = 8` `q_proj` and `o_proj` on
  `Bf16SquareSplit4R8Kernel`, and added `64x128` WMMA BF16 prefill (`Bf16PrefillGemm128Kernel`) plus 256-thread FP8 MoE
  prefill kernels (`Fp8MoePrefillPlanKernel`, `Fp8MoePrefillGateUpKernel`, `Fp8MoePrefillDownKernel`) in
  `engine/layers/qwen4_kernels.h` and `engine/runtime/prefill_engine.inc`.
- Measured on the v0.42.10 Qwen4 GPU gate suite (balanced profile, ratio only, 5 interleaved ABAB pairs,
  `v0.42.10 / v0.42.9`):
  - FP8+BF16 prefill speedup (final prompt logit vector bit-exact, `max_abs = 0.000e+00`, `KL = 0.000e+00` vs
    v0.42.9 at `L = 512 / 2048 / 8192`): median `1.242x` (`1.236` to `1.279`), `1.449x` (`1.443` to `1.453`), and
    `1.455x` (`1.448` to `1.458`).
  - Concurrent decode (`--spec 7`, `B = 1 / 2 / 4`): FP8+BF16 `0.998x / 1.034x / 1.179x`; EXL3 `5.05 bpw`
    `1.034x / 1.025x / 1.063x`; EXL3 `4.08 bpw` `1.002x / 1.011x / 1.005x`.
- Exactness and quality verified on the GPU:
  - `tests/qwen4_batch_rows_test.hip` (`R = 1..16`, including square `O = I = 2048`): 16 of 16 checks pass (`0` fail).
  - Full-vocab BF16 gold KL (`18` sequences, `5,132` rows): EXL3 `4.08 bpw` (`KL 0.07071`, `91.08%` top-1), EXL3
    `5.05 bpw` (`KL 0.04307`, `93.36%` top-1), and `FP8+BF16` (`KL 0.04459`, `93.47%` top-1) are unchanged against
    v0.42.9 (`dKL = +0.000000`, `dTop1 = +0.000 pp`). Turboderp EXL3 `3.17 bpw` measured `KL 0.11429` (`88.37%` top-1)
    and `2.17 bpw` measured `KL 0.27485` (`83.67%` top-1).
  - `packed16` vs `--spec 0` (`11,103` positions): `11,103/11,103` bit-exact (`mean_kl = 0.000e+00`,
    `max_abs = 0.000e+00`) on `FP8+BF16` (and FP8 span 13), Turboderp `3.17 bpw`, and Turboderp `2.17 bpw`.
  - Batched server token gate (`32` prompts): `32/32` equal across `c1/c4/c8` (`--spec 0` and default) on `4.08`,
    `5.05`, and `FP8`, and `32/32` across `c1/c4` on Turboderp `3.17` and `2.17`.
  - Short-prompt and leftover-tail gate (`5, 6, 8, 12, 16` tokens, 2 prompts each, plus `4101` and `4108` tokens; 12
    prompts total, default prefill and `--prefill 0`): `12/12` IDs and `12/12` step logits equal vs v0.42.9 on `FP8`,
    `4.08`, and `5.05`, and vs the Turboderp baseline on `3.17` and `2.17`.
  - DFlash2 traces: bitwise identical at every step on `4.08` (`118` steps vs v0.42.9), and on `3.17` and `2.17` (vs
    the pre-release Turboderp baseline), with `--dflash --lookup 7` greedy identity verified on all 3 packs.

### Build hygiene and Qwen4 batch gate

- Added `-ffile-prefix-map` to `CMakeLists.txt` and `Makefile` to strip host build paths from compiled binaries, and
  added `CRUCIBLE_EMBED_RPATH` (`ON` by default, `OFF` for release links) to omit embedded `RUNPATH` entries
  (`tests/test_release_prefix_map.py`).
- Added fail-closed Qwen4 batch exactness gate runner `tools/qwen4_batch_gate.py` (`Q4BATCH PASS`,
  `tests/test_qwen4_batch_gate.py`).
- GPU ISA against v0.42.9: Flash-Next `crucible` is `SAME ISA` (`850 -> 850`, `0` changed); `crucible-qwen4` compiles
  with `0` new scratch and `0` increased scratch.

## v0.42.9 (2026-12-05)

Release v0.42.9 fixes Qwen4-35B-A3B batch decode exactness on native FP8 and batched speculative verification at more
than 8 packed rows on all Qwen4 packs. On EXL3 packs, single-request output is unchanged at the default verify span
(8 of 8 test prompts in every mode, and 10 of 10 short prompts of 5 to 16 tokens); with `CRUCIBLE_SPEC_SPAN=13`,
EXL3 `4.08 bpw` matched span 8 on 1 of 32 requests (not bit-exact in v0.42.8 either; the remaining cause is under
investigation; at span 13, 4 sessions still equal 1 session). On FP8, single-request `--spec 0` output with the default prefill is unchanged on the test
prompts (8 of 8 bit-identical step logits and IDs against v0.42.8; 32 of 32 server requests). On FP8, every pass of
2 to 16 rows now gives the one-row result, so output changes against v0.42.8 where such passes occur: default
speculation (5 of 8 test prompts kept the same IDs; it now equals the `--spec 0` output), `--prefill 0` and
`gen --chunk` (3 of 8 kept the same IDs, 0 of 8 step logits), short prompts of 5 to 16 tokens under default prefill
(3 of 10 kept the same IDs; a long prompt with 5 to 8 tokens past a multiple of 4096 gets new logits, while a
remainder of 12 tokens was unchanged), and session tail restore.

### Qwen4-35B-A3B batch and speculative row invariance

- Made `Fp8MoeDecodeDownKernel` (`engine/layers/qwen4_kernels.h`) use the same `WaveSumScaled` contraction order on both
  the one-row and shared-expert paths (`Fp8Dot16Lut` + `WaveSumScaled`), keeping `Fp8MoeDecodeDownKernel<1>` identical
  to v0.42.7 and v0.42.8 so one-row decode keeps its v0.42.8 bits.
- Updated `Bf16OprojSplit2Chunked8Kernel` (`R = 5..8` GDN and QSA output projections in `engine/layers/qwen4_kernels.h`)
  to keep one accumulator per K quarter and merge `(q0 + q1) + (q2 + q3)`, matching `Bf16OprojSplit4Kernel` (`R = 1..4`).
- Added `LaunchHcQ8Rows` (`engine/layers/qwen4_kernels.h`, `engine/engine.hip`) to run 8-row int8 VALU hyper-connection
  reads for all `R <= kPackedRows` (`16`), fixing packed speculative verification passes over 8 rows on FP8 and EXL3 packs.
- Added the GPU kernel row-invariance test `tests/qwen4_batch_rows_test.hip` (`R = 1..16`): 14 of 14 checks pass on the
  GPU with the v0.42.9 release binary (the v0.42.8 kernels fail 6).
- Measured on the v0.42.9 `crucible-qwen4` release binary:
  - Batched server (greedy, 32 prompts): 32 of 32 requests matched at 4 and 8 sessions against 1 session (`--spec 0` and
    default speculation), and default speculation matched `--spec 0` at 1 session (32 of 32), on FP8, EXL3 `4.08 bpw`,
    and EXL3 `5.05 bpw`.
  - Batch CLI (`gen --batch-list`, `B = 1..8`): 39 of 39 streams exact across all 41 layer dumps against
    `gen --chunk 8 --prefill 0` on FP8, EXL3 `5.05 bpw`, and EXL3 `4.08 bpw`.
  - Additional measured checks: abliterated mode (`5.05 bpw` with the Heretic sidecar, `B = 1..8`: 39 of 39 streams
    exact); sampled requests with a fixed seed and default speculation (FP8 and `4.08 bpw`, 32 prompts, `temperature 0.8`,
    `top_p 0.95`: 4 sessions matched 1 session, 32 of 32); long-context batching (`5.05 bpw`, 4 streams with 16K
    prompts against single runs: all 4 token-ID sequences equal).
  - Known limit (`CRUCIBLE_SPEC_SPAN=13`): FP8 span 13 matched span 8 on 32 of 32 requests; EXL3 `4.08 bpw` span 13
    matched span 8 on 1 of 32 (4 sessions still matched 1 session; not bit-exact in v0.42.8 either, and the remaining
    cause is under investigation).
  - Speed (balanced profile, median ratio of 4 interleaved pairs, `v0.42.9 / v0.42.8`): batch decode `B = 1 / 4 / 8`:
    `1.000 / 1.000 / 0.996`; server at 1 session: FP8 `0.995`, `4.08` `0.998`; server at 4 sessions with default
    speculation: FP8 `0.972`, `4.08` `1.017`. The FP8 ratios compare different generated text at 1 and 4 sessions,
    because FP8 default-speculation output changed in this release (0 of 8 speed prompts equal). The `4.08 bpw`
    4-session ratio also compares different text, because v0.42.8 output at 4 sessions differed from single runs
    (7 of 8 prompts).
- GPU ISA against v0.42.8: Flash-Next `crucible` is `SAME ISA`; `crucible-qwen4` changes only
  `Fp8MoeDecodeDownKernel<2,4,8>` and `Bf16OprojSplit2Chunked8Kernel<false,true>` (0 new scratch).
- Updated `README.md`, `docs/QWEN4.md`, `docs/ARCHITECTURE.md`, and `server/README.md` with the v0.42.9 release-binary
  measurements and known limits.

## v0.42.8 (2026-12-05)

Release v0.42.8 adds opt-in abliterated mode for Qwen4-35B-A3B (`FP8`, `EXL3 4.08 bpw`, and `EXL3 5.05 bpw`) with
the `tools/qwen4_heretic_sidecar.py` converter, enables EXL3 K7 and K8 vision towers (fixing `--vision` on
`ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`), and updates the ABAB default golden file for the pooled AB/BA
standard error.

### Qwen4-35B-A3B opt-in abliterated mode

- Added extended runtime ablation (`crucible.ablate.2`, 27 output edits across layers 20 to 30: routed MoE, shared
  MoE, and attention output projections) in both the modular release build (`engine/layers/ablation_ext_tu.hip`) and
  the single-TU build (`engine/layers/ablation_ext_device.h`, `engine/layers/ablation.h`, `engine/engine.hip`,
  `engine/runtime/prefill_engine.inc`). Off by default. With ablation off, the GPU instructions are unchanged: the 5 new
  kernels run only when ablation is on, the 5 renamed default `Fp8MoeSharedDownCombineKernel` instances keep identical
  instructions (their argument block grew by 8 bytes), and the Flash-Next `crucible` binary is `SAME ISA`.
- Added `tools/qwen4_heretic_sidecar.py` (`fetch-base` and `convert` for `fp8`, `408`, and `505` packs with SHA-256
  pins) and unit/C++ tests (`tests/qwen4_ablation_test.cpp`, `tests/qwen4_ablation_modular_test.cpp`,
  `tests/test_ablation_modular_parity.py`, `tests/test_qwen4_heretic_sidecar.py`).
- Documented Qwen4 abliterated setup, refusal counts, BF16 gold KL check, and release-build verification in
  `docs/ABLITERATED.md`.

### Vision, documentation, and test fixes

- Relaxed `ValidateVision` (`engine/model/flashnext/weight_validation.h`) from EXL3 `K3..6` to `K3..8` so checkpoints
  with EXL3 K7/K8 vision towers (such as `ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`) route to the existing
  `PrefillGemmOutWideKernel` without changing `K3..6` paths (`tests/vision_tower_test.cpp`).
- Scoped speculative and batch bit-exactness claims in `README.md`, `docs/ARCHITECTURE.md`, `docs/QWEN4.md`, and
  related docs to Flash-Next today, documented the Qwen4 single-stream EXL3 measurement (32 of 32 requests at the
  default verify span) alongside the FP8, batched speculation, and `CRUCIBLE_SPEC_SPAN > 8` limits (fix in progress),
  and noted that batch comparisons must match the prefill mode.
- Updated the internal ABAB benchmark golden snapshot for the pooled AB/BA standard error (`df = n - 2`).

## v0.42.7 (2026-12-04)

Release v0.42.7 publishes the Qwen4-35B-A3B quality table measured against the BF16 gold reference (`Qwen/Qwen4-35B-A3B`)
in `docs/QWEN4.md` and adds a cross-reference in `docs/QUALITY.md`.

### Qwen4-35B-A3B quality against BF16

- Added `Quality against BF16` in `docs/QWEN4.md`: teacher-forced full-vocabulary `KL(BF16 || X)` and top-1 agreement
  across 18 sequences (5,132 scored rows across short, 4K, and 32K tiers) with 95% cluster-bootstrap confidence
  intervals, the BF16 attention kernel-order noise floor (`0.0256` short, `0.0382` 4K, `0.0390` 32K), and MoE routing
  flip analysis.
- Replaced the two earlier FP8-reference quality entries in `docs/QWEN4.md` (which used FP8 rather than BF16 as the
  reference: one prompt and 64 greedy tokens at `KL = 0.087` for `4.08 bpw`, and generated GSM8K text at
  `mean KL 0.00573` plus HumanEval at `median KL 0.00017` for `5.05 bpw`) with pointers to the BF16 table:
  - `EXL3 4.08 bpw`: mean KL `0.0707 [0.0592, 0.0823]`, top-1 `91.08% [89.90, 92.31]` vs BF16 (`0.0613 [0.0519, 0.0714]`,
    `92.15%` top-1 vs Crucible FP8).
  - `EXL3 5.05 bpw`: mean KL `0.0431 [0.0359, 0.0509]`, top-1 `93.36% [92.46, 94.29]` vs BF16.
  - `Crucible FP8`: mean KL `0.0446 [0.0363, 0.0535]`, top-1 `93.47% [92.56, 94.41]` vs BF16.
- Added a short Qwen4 cross-reference paragraph in `docs/QUALITY.md` noting that the Flash-Next table uses a 21-bucket
  lower bound on 896 positions, so the two tables are not comparable number for number.

## v0.42.6 (2026-12-04)

Release v0.42.6 publishes the reproducible 4K-to-1M long-context benchmark charts and tables for Qwen4-35B-A3B
(EXL3 `5.05 bpw` and official `FP8`) and Qwen3.8-Flash-Next (EXL3 `4.05 bpw` to 512K YaRN), adds the deterministic
prompt generator `tools/bench_prompts.py`, and clarifies the `--min-thinking-tokens` Qwen4 sampling behavior in
`server/README.md`.

### Reproducible 4K-to-1M benchmarks and docs

- Added `tools/bench_prompts.py` and `tests/test_bench_prompts.py` to generate deterministic, license-clean `prose`,
  `code`, and mid-context `copy` benchmark prompts from 4K to 1M tokens.
- Published log2 multi-series charts and full tables in `README.md`, `docs/QWEN4.md`, and `docs/BENCHMARKS.md`
  (Radeon 8060S, 128 GB, ROCm 7.2.4, performance power profile, greedy `temperature 0`, `--spec 7 --lookup 7`),
  separating whole-prompt average prefill (median of 3 workloads, 1 run each) from incremental depth-segment prefill
  `(N1 - N0) / (T1 - T0)` derived from the runs at 2 tiers, and labeling decode speeds at each context depth with the
  drafter named. The EXL3 `4.08 bpw` long-context sweep with the BF16 `mtp.fc_hidden` sidecar follows in a later
  release.
- Documented in `server/README.md` that a Qwen4 request whose thinking is skipped by `--min-thinking-tokens` takes
  the non-thinking model-card sampling defaults for unset fields.

## v0.42.5 (2026-12-04)

Release v0.42.5 enables Qwen4-35B-A3B model-card sampling and thinking mode (effort `high`) by default on Qwen4
checkpoints, adds `--presence-penalty`, adds multi-code-object comparison to `tools/isa_diff.py`, and strengthens
the DFlash2 CPU regression tests.

### Qwen4 sampling defaults and tooling

- Enabled Qwen4-35B-A3B model-card sampling defaults and thinking mode (template effort `high`) on Qwen4 checkpoints
  when request fields are omitted: thinking uses `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`,
  `presence_penalty=0.0`; non-thinking uses `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`,
  `presence_penalty=1.5`. Request fields override serve flags, serve flags override model-card defaults, scoring
  requests stay greedy with no penalty, and Qwen3.8-Flash-Next keeps greedy decoding and thinking off by default.
  A thinking request with `max_tokens` below `1280` runs without thinking (`--min-thinking-tokens`) and applies the
  non-thinking sampling defaults to unset fields. For pure greedy output on Qwen4, send `temperature: 0` and
  `presence_penalty: 0` in non-thinking mode (or start the server with `--temperature 0 --presence-penalty 0`);
  sending `temperature: 0` alone keeps `presence_penalty: 1.5` in non-thinking mode, which is deterministic but not
  pure greedy.
- Added `--presence-penalty` to `python3 -m server` (`-2` through `2`, default `0`; `server/tests/test_qwen4_vendor_sampling.py`).
- Added mutation-killing CPU tests for the DFlash2 negative-candidate skip and empty-draft commit guard
  (`tests/qwen4_dflash2_test.cpp`).
- Updated `tools/isa_diff.py` (`same` and default modes) to compare every `gfx1151` code object of modular
  multi-object engine binaries (`tools/tests/test_isa_diff.py`).
- Updated `docs/QWEN4.md` with the Qwen4 sampling defaults and greedy vs sampled speed note.

## v0.42.4 (2026-12-04)

Release v0.42.4 updates the changelog ordering tests (`tests/test_changelog_v0380.py` through
`tests/test_changelog_v0400.py`) to accept `v0.42+` release headings and removes an obsolete comment from
`tests/test_state_folder_check.py`.

## v0.42.3 (2026-12-04)

Release v0.42.3 aligns raw `python3 -m server` startup defaults with `./crucible start` (`--ctx 262144`,
`--conversation-cache-mib 9700 --host-reserve-mib 11264` on the batched server, `--clamp-max-tokens` on by default,
and `--default-max-tokens max`), fixes the DFlash2 walk kernel to stop on an all-NaN drafter row instead of proposing
token `-1`, includes `build/engine/crucible-qwen4.d` in `Makefile`, regenerates `tools/devsplit_facts.tsv` on ROCm
7.2.4, and updates `docs/QWEN4.md`.

### Raw server defaults, DFlash2 guard, and build hygiene

- Raised the default `--ctx` for `python3 -m server` from `32768` to `262144` (native RoPE without YaRN for both
  Qwen4-35B-A3B and Qwen3.8-Flash-Next). The batched server keeps automatic memory-fit fallback on smaller-memory
  hosts; `--serial` and `--dflash` have no memory fit and do not lower `--ctx` automatically (pass `--ctx` explicitly
  when needed).
- Enabled the batched conversation cache by default (`--conversation-cache-mib 9700 --host-reserve-mib 11264`;
  `--serial` and `--dflash` keep `0`), enabled `--clamp-max-tokens` by default (`--no-clamp-max-tokens` turns it off),
  and changed `--default-max-tokens` default from `128` to `max` (requests without `max_tokens` receive all remaining
  context room; an explicit number still caps it), preventing HTTP 400 context rejections on clients that send large
  `max_tokens`.
- Fixed `DFlashSelectorWalkKernel` and its CPU reference (`engine/runtime/qwen4_dflash2.h`, `engine/cli/gen_cli.h`)
  to stop on an all-NaN drafter row and cut proposals at the first negative ID instead of proposing `-1` and triggering
  `std::exit(2)` in `serve`.
- Added `build/engine/crucible-qwen4.d` to `Makefile` `-include` so header-only edits always rebuild
  `build/engine/crucible-qwen4` (`tests/test_engine_depfiles.py`).
- Regenerated `tools/devsplit_facts.tsv` on ROCm 7.2.4 (332 facts across 307 functions) so `make engine` passes
  `SPLIT_CHECK=1`.
- Backfilled changelog entries for v0.41.7 through v0.42.2 and updated `docs/QWEN4.md` for the new defaults.

## v0.42.2 (2026-12-04)

Release v0.42.2 fixes the CI `ccache` directory path (`CCACHE_DIR: ${{ runner.temp }}/ccache`) so C++ CPU test shards
achieve 100% cache hits across GitHub Actions runs (`4m47s` warm full suite, `16.6` runner-minutes), sorts C++ shards
longest-first, and replaces FIFO waiting with `wait -n` in `.ci/run_cpp_shard.sh`.

## v0.42.1 (2026-12-04)

Release v0.42.1 registers the two new `--dflash` serve refusal messages in `server/engine_messages.py`, restoring a
green `server/tests/test_serve_regressions.py` suite on GitHub Actions.

## v0.42.0 (2026-12-04)

Release v0.42.0 adds full EXL3 8-bit (`K8`) and `MoeWidths{6,8}` support for `ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`
and adds optional DFlash2 parallel block-diffusion speculative decoding (`RadixArk/Qwen4-35B-A3B-Dflash2`) in serial
`gen` and `serve` modes with 128/128 bit-exact greedy and sampled parity.

## v0.41.9 (2026-12-04)

Release v0.41.9 speeds up GitHub Actions CPU CI from `24m09s` p50 (`31m51s` p95) to under 7 minutes cold (and `4m47s`
warm in v0.42.2) via time-packed C++ and pytest shards, `Makefile` object-file splitting for `ccache`, cached Python
virtual environments, job timeouts, workflow concurrency cancellation, and PR affected-test selection with fail-closed
full-run triggers.

## v0.41.8 (2026-12-04)

Release v0.41.8 auto-prepends `.crucible/rocm-runtime/lib` in `server/backend.py` when a private ROCm runtime is
installed, adds `tools/fetch_qwen4_mtp_bf16.py` to fetch only the 8.4 MB BF16 `mtp.fc_hidden.weight` tensor over HTTP
Range requests, and updates `docs/QWEN4.md`.

## v0.41.7 (2026-12-04)

Release v0.41.7 adds automatic SHA-256 verified installation and update of prebuilt `crucible-qwen4` binaries in
`install.sh`, `tools/crucible_cli/update.py`, and `tools/release_engine.py --qwen4-binary`, and wires `--dflash DIR`
passthrough into `server/__main__.py`.

## v0.41.6 (2026-12-04)

Release v0.41.6 fixes the `devsplit` argument-facts drift that broke `make engine` and Docker builds,
fixes the single-TU `make qwen4-engine` GPU page fault on Qwen4 EXL3 prefill, and builds `crucible-qwen4` in the
Docker image.

### Fixes and Docker support

- Fixed the single-TU `make qwen4-engine` GPU page fault on the first Qwen4 EXL3 prefill: `PrefillMoeFxPlanKernel`
  (`PrefillBlockScan512`), `PrefillMoePlanKernel`, and `MoeRowsUniqueKernel` now launch with `512` threads instead of
  `kExperts` (`256` on Qwen4) in non-modular builds (`engine/runtime/prefill_engine.inc`, `engine/engine.hip`),
  matching the modular launchers, with a regression test in `tests/test_qwen4_single_tu_launches.py`.
- Tightened mixed BF16 `mtp.fc_hidden` and `mtp.fc_embedding` override detection in `engine/model/flashnext/model.h`
  and `engine/model/flashnext/weight_validation.h` to require `dtype == "BF16"`.
- Regenerated `tools/devsplit_facts.tsv` on ROCm 7.2.4 (`_ZN8crucible7prefill16QsaUnionTileMaskEi`,
  `PrefillDownItems`, `PrefillGateUpItems`) and verified `make engine` passes `devsplit --check` cleanly (thanks to
  Thilo-Alexander Ginkel for reporting an earlier change).
- Updated `Dockerfile` and `docs/DOCKER.md` to build both the Flash-Next engine (`make engine`) and the modular Qwen4
  engine (CMake/Ninja `crucible_qwen4`), with `tests/test_docker_qwen4.py` (thanks to Thilo-Alexander Ginkel).

## v0.41.5 (2026-12-04)

Release v0.41.5 raises Qwen4-35B-A3B EXL3 4.08bpw MTP throughput to 120.40 tok/s on coding and 139.72 to 149.02 tok/s
on 4K prompts (with zero-LDS DPP Hadamard MoE kernels, default adaptive EXL3 q2 draft head, wave-pruned MoE routing,
and mixed BF16 `mtp.fc_hidden` support) and fixes the `bench/static_layout` offline CPU test from v0.41.4.

### Qwen4-35B-A3B EXL3 MTP & MoE optimizations

- Added mixed BF16 `mtp.fc_hidden` and `mtp.fc_embedding` support in Qwen4 EXL3 checkpoints, plus automatic loading of
  an optional `mtp_fc_hidden_bf16.safetensors` sidecar patch (keeping near-identity `mtp.fc_hidden` exact instead of
  40.3% RMSE at EXL3 K5).
- Replaced LDS Hadamard transforms with zero-LDS `Wht128Dpp` in EXL3 MoE input, mid, and combine kernels
  (`engine/layers/moe_rows.h`).
- Enabled the adaptive EXL3 `q2` draft head (`AppendBlocks`) by default on Qwen4 and added a bit-exact 2-stage
  wave-pruned `MoeRouteKernel` (14 VGPRs, 0 scratch).
- Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, `CRUCIBLE_PLE_HOST=1`, 128/128 bit-exact greedy parity vs serial,
  zero register spills):
  - `heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` + 8.4 MB BF16 `mtp.fc_hidden`: `120.40 tok/s` on 128-token C++20 coding
    (75.0% accept, 1.31 drafts/fwd, up from `74.52 tok/s`), `139.72 tok/s` on 4K MTP (`--mtp-prefix 256`, 87.8% accept),
    and `149.02 tok/s` with `--mtp-prefix 0` (95.7% accept, `3,421 tok/s` 4K prefill).
  - `Qwen/Qwen4-35B-A3B-FP8` coding MTP: `68.78 tok/s` (74.0% accept, zero regression).

### Build and CI fixes

- Scoped `StaticLayout::F32` `F32` dtype acceptance to GDN parameters (`A_log`, `dt_bias`, `norm.weight`) and required
  `BF16` dtype for `mtp.fc_hidden` / `mtp.fc_embedding` weight overrides in `engine/exl3/static_layout.h`, fixing
  `bench/static_layout` in offline CPU CI.
- Parameterized `tests/ple_row_codec_test.cpp` by `crucible::kPleRowDim` (passes for both Flash-Next and Qwen4) and
  repinned `engine/layers/moe_rows.h` SHA-256 in `tests/test_moe_shared_first.py`.

## v0.41.4 (2026-12-04)

Release v0.41.4 pushes Qwen4-35B-A3B-FP8 decode throughput close to the Radeon 8060S memory roofline (38.3 tok/s
serial, 60.88 tok/s coding MTP, 87.19 tok/s 4K MTP) and adds live-verified Qwen4 EXL3 4.08bpw support (68.91 tok/s
serial, 3,424 tok/s 4K prefill).

### Qwen4-35B-A3B-FP8 roofline optimizations

- Added a GPU-quantized low-bit BF16 draft head (`engine/runtime/qwen4_draft_quant.h`, `q2` default on Qwen4 BF16,
  exact BF16 rescoring of top-8 blocks, adaptive append) and fused 4-stream MTP `fc_hidden` into one weight pass.
- Optimized Qwen4 FP8 MoE decode, BF16 dense decode, HC INT8 VALU, and GDN verify kernels (`GdnVerifyMinRows` enabled
  by default for Qwen4, `HcW2Launch` tile grouping tuned for Qwen4's 17 HC column tiles).
- All Qwen4 kernels compile with zero scratch and zero register spills (`SCRATCH=0`, `VSPILL=0`, `SSPILL=0`).
- Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, `CRUCIBLE_PLE_HOST=1`) with bit-exact greedy parity:
  - Serial decode (`--spec 0`): `37.0` to `38.3 tok/s` (+59% over Day-0 v0.41.1).
  - Coding/thinking MTP (`--spec 7`): `60.88 tok/s` (+72% over Day-0 v0.41.1).
  - High-accept 4K MTP (`--spec 7`): `87.19 tok/s` (+89% over Day-0 v0.41.1, 91.7% accept; `99.34 tok/s` with
    `--mtp-prefix 0`).

### Qwen4-35B-A3B EXL3 4.08bpw support

- Added 4-bit EXL3 PLE row decoding (`K4` in `ple_row_codec.h`, `load_plan.h`, `weight_validation.h`, and
  `engine.hip`), optional `head_bias` handling, F32 `A_log`/`dt_bias` support in `StaticLayout::F32`, and Qwen4
  `MoeSgModeShape(12)` `depth=4` so `kHidden/64` (32) and `kMoeInter/64` (8) divide `depth` cleanly.
- Verified live on `heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` (Radeon 8060S, 128 GB): `68.91 tok/s` serial decode,
  `3,424 tok/s` 4K prefill, 64/64 greedy tokens identical to FP8 (`KL = 0.087`).

## v0.41.3 (2026-12-04)

Release v0.41.3 fixes all seven offline CPU CI checks reported on v0.41.2 so the public test suite passes cleanly
without changing Flash-Next or Qwen4 GPU behavior.

### Build and CI fixes

- Removed duplicated `suh_o` and `suh_out` scale lookups across `#ifdef QWEN4_MODEL_TARGET` branches in
  `engine/layers/kernels/prefill_qsa_union.h`, `engine/layers/ops.h`, `engine/layers/persistent_ops.h`, and
  `engine/layers/qsa_long.h` to satisfy `tests/test_format_seam.py`.
- Folded Qwen4 plan setup and bulk MTP prefill into the existing loops in `engine/engine.hip` and
  `engine/runtime/prefill_engine.inc` to satisfy `tests/test_layer_loops.py`.
- Repinned `tests/test_moe_shared_first.py` for the `constexpr` geometry constants in `engine/layers/moe_rows.h`
  (identical Flash-Next constants and MoE ISA).
- Updated historical changelog ordering tests (`test_changelog_v0380.py` through `test_changelog_v0400.py`) to accept
  third-digit `v0.41.x` patch releases above `v0.41.0`.

## v0.41.2 (2026-12-04)

Release v0.41.2 delivers major Qwen4-35B-A3B-FP8 decode throughput optimizations (+30% serial, +39% to +42% MTP on
Radeon 8060S) and fixes two offline CPU CI checks from v0.41.1.

### Qwen4-35B-A3B-FP8 throughput optimizations

- Added a zero-copy native BF16 subset draft head (`Bf16DraftGemvKernel`) wired into Crucible's dynamic 64K draft
  vocabulary (`66,560` tokens), cutting `mtp:draft_head` 4.4x (`10.76 ms` to `2.46 ms/fwd`).
- Upgraded `Bf16GemvKernel` with LDS-staged `x` and a branch-free 4-deep `LoadNT` software prefetch ring (`SCRATCH=0`),
  fused GDN (`qkv + z`), QSA (`q + k + v + idx`), and shared-expert (`gate + up + SwiGLU`) projections into single
  launches (`gdn_proj` 230 GB/s, `qsa_proj` 235 GB/s, 94% to 96% of the 245 GB/s DRAM ceiling), and added
  `Bf16OprojSplit2Kernel` (2 waves per row, deterministic union-LDS merge) for `gdn_oproj` and `qsa_oproj`.
- Optimized `Fp8MoeDecodeGateUpKernel` and `Fp8MoeDecodeDownKernel` with a 1 KB LDS E4M3FN lookup table, LDS-staged
  activations, 2-deep weight prefetch, and 2 output rows per wave in Down.
- All Qwen4 kernels compile with `SCRATCH=0`, `VSPILL=0`, and `SSPILL=0` on ROCm 7.2.4.
- Measured live on Radeon 8060S (128 GB, `CRUCIBLE_PLE_HOST=1`) vs v0.41.1:
  - Serial decode (`--spec 0`): `24.03` to `31.22 tok/s` (+29.9%, `31.85 ms/fwd`).
  - Coding/thinking MTP (`--spec 7`): `35.31` to `49.06 tok/s` (+38.9%, `44.92 ms/fwd`).
  - High-accept 4K MTP (`--spec 7`): `46.06` to `65.47 tok/s` (+42.1%, `1,364 tok/s` 4K prefill).

### Build and CI fixes

- Added missing `#include "../model/flashnext/geometry.h"` in `engine/runtime/batch_admission.h` for `kNativeCtx` in
  standalone CPU builds (`tests/batch_admission_test.cpp`).
- Registered `engine/layers/qwen4_math.h` and `engine/layers/qwen4_kernels.h` in `tools/layout_map.tsv`.

## v0.41.1 (2026-12-04)

Release v0.41.1 adds Day-0 support for Qwen/Qwen4-35B-A3B-FP8 on AMD Strix Halo (gfx1151), built on top of all
v0.41.0 engine, server, and installer changes.

### Qwen4-35B-A3B-FP8 engine

- Added the `crucible-qwen4` engine target (`make qwen4-engine` or `cmake -DQWEN4_MODEL_TARGET=ON`), compiled for
  Qwen4-35B-A3B geometry (40 layers, hidden 2048, 256 routed experts top-8, 32 GDN heads, 16 QSA heads, 1M native
  context, layer-2 PLE, and MTP).
- Implemented native gfx1151 kernels for BF16 dense decode GEMV, BF16 WMMA prefill GEMM, FP8 E4M3FN 128x128
  block-scaled routed MoE (decode and BF16-WMMA prefill), and FP8/BF16 PLE n-gram gather (GPU-resident and host-mapped
  `CRUCIBLE_PLE_HOST=1`). All 33 Qwen4 kernels compile with zero scratch and zero register spills on ROCm 7.2.4.
- Verified live on Radeon 8060S (128 GB): 39.17 GB GPU payload plus 20.48 GB host-mapped FP8 PLE loads in 2.0 s warm
  (6.3 s cold), with bit-exact parity between serial decode (`--spec 0`) and MTP speculation (`--spec 7`), and 31/32
  bit-exact token parity between 4K WMMA prefill and decode GEMV.
- Day-0 unoptimized rates on Radeon 8060S: 24.6 to 27.6 tok/s serial decode, 35.3 to 46.1 tok/s MTP (`--spec 7`), and
  1,368 tok/s 4K bulk prefill. Kernel throughput optimizations follow in v0.41.2.

### Qwen4 tokenizer, chat encoding, and server

- Added `server/qwen4_format.py` implementing Qwen4 control-token-aware chat encoding, reasoning effort controls
  (`off`, `low`, `medium`, `high`, `xhigh`), and Qwen4 XML tool-call parsing (including streaming).
- `python3 -m server` auto-detects Qwen4 checkpoints from `config.json`, selects `build/engine/crucible-qwen4`, sets the
  default model ID to `qwen4-35b-a3b`, and enables 1M native context.

## v0.41.0 (2026-12-04)

Release v0.41.0 folds the state folder refusal for YaRN contexts, streamlines Linux onboarding across
major distributions, adds engine speedups for long conversations and sparse attention, fixes constrained sampling,
and refreshes all README benchmark numbers.

### Setup and install

- Setup and `./crucible doctor` refuse `--state-dir` with a context above 262,144 tokens a session (YaRN), and tell
  you why. install.sh gives the same refusal before it downloads anything. Before, setup ignored the
  folder with no message. Thanks to @ilikenwf for the report.
- When a YaRN context turns off a saved or default state folder, setup, `./crucible status`, `./crucible doctor` and
  the stop messages give the reason. Setup now saves `--no-state-dir` as your choice, also with a YaRN context: the
  cache stays in memory until you give `--state-dir DIR`.
- install.sh wraps its body in one `{ ... }` group so a cut download runs nothing at any length. It also reads
  `--state-disk-gib 08` as 8, warns on 20-digit `--state-disk-gib`, and stops with the allowed range for 20-digit
  `--streams` and `--state-write-gib-day` without a raw `integer expected` line. After `--no-state-dir`, setup offers
  `none` as its default.
- `./crucible setup` and `./crucible doctor` detect Arch, Ubuntu, Debian, Fedora, and Bazzite hosts, steer users to
  the pinned private ROCm runtime by default, and print distro-specific fixes up front for `render`/`video` groups,
  `vm.max_map_count`, memory settings (`kho=off`, `rpm-ostree kargs`), Python 3.12 (`uv`), and missing binaries.
- Added `docs/WHY_CRUCIBLE.md`, a plain-English guide to what Crucible is built for and when another engine fits
  better, linked from the README.

### Engine and build

- A follow-up turn of a long conversation resumes from a saved point nearer to its end. In one test at 130K tokens,
  the first token of a follow-up came after 1.6 s in place of 3.3 s, and of a second, different follow-up to the
  same prompt after 1.6 s in place of 70 s. This applies with the default settings of `./crucible start`. The output
  bytes do not change.
- When 4 sessions send prompts with the same long start, a session copies the saved start of another session in
  place of a new prefill. In one test (4 prompts with the same 32K start and different 2K ends), the last first token
  came after 21.8 s in place of 71.0 s. This applies with the default settings of `./crucible start`. The output
  bytes do not change.
- Sparse attention above 262,144 tokens now uses a tiled GPU path, and batched decode residual projection uses a
  single-read GPU path. The output bytes do not change.
- Constrained sampling now applies logit masks before `top_p` and `min_p` truncation and handles `NaN` and `+Inf`
  logits safely without corrupting the draw.
- Added opt-in BF16 recurrent state storage (`CRUCIBLE_GDN_STATE_BF16=1`), runtime addon hooks for looped passes
  (`T=2..8`) and per-request ablation, and a 36-unit CMake/Ninja build alongside the default Make build.

### README

- Correction to the v0.40.0 notes: only the 2 charts by context length have a warm-up run before their 32K point. The
  chart by release still takes its 32K point from a cold run. The notes also said that the cold v0.39.0 point was low.
  One check gave 65.2 tok/s on a cold first run and 68.3 tok/s computed for a warm run (4.05 pack, decode at 32K),
  but the v0.40.0 runs do not show this effect clearly.
- The speed table, the charts by context length, the chart by release, and the long-context table in the README give
  the measured numbers of this release.

## v0.40.0 (2026-11-28)

Release v0.40.0 makes bulk prefill faster: its MoE kernels decode the weights in a new instruction order. The output
bytes do not change. The README gives the new numbers, and the 32K point of its charts now comes after a warm-up run.

### Engine and build

- The MoE kernels of bulk prefill decode the weights of each tile in a new instruction order, so the GPU waits less
  between the steps of the decode. Bulk prefill is faster. The output bytes do not change. Decode speed does not change.

### README

- The speed table and the charts in the README give the measured numbers of this release.
- The 32K point of each chart now comes after one warm-up run that does not count. The 32K point of v0.39.0 was the
  cold first run of its session, so it was low.

## v0.39.0 (2026-11-26)

Release v0.39.0 changes one default of bulk prefill: the HC mix uses only the fp16 high half of t. Several kernels no
longer spill registers. Free CMA memory no longer counts as free host memory, and the disk limit of the
states covers the whole state folder. It also fixes the stop of an engine with a state folder that runs without the
server, and the temp file that a failed write of the state list left.

### Engine and build

- The HC mix of bulk prefill and of the WMMA HC read uses only the fp16 high half of t by default. The tokens can
  differ; KL to BF16 moves by +0.00018. `CRUCIBLE_HC_MIX_HI=0` (the rollback) or `CRUCIBLE_EXACT=1` gives both halves.
- The dense GEMV kernel, two MoE stage kernels and five draft GEMV kernels no longer spill registers with ROCm 7.2.4
  and ROCm 10.1. The HC dot and QSA score kernels no longer spill with ROCm 10.1. Their output bytes do not change.
- The speed table and the charts in the README give the measured numbers of this release.

### Host memory

- Free CMA memory no longer counts as free host memory. GPU memory and the conversation cache cannot use
  it. The engine now subtracts `CmaFree` from `MemAvailable` in every memory check, so on such a host the start fits a
  smaller layout and keeps real free memory for a long prompt. On a host without CMA memory, nothing changes.
- `./crucible doctor`, `./crucible setup` and `./crucible start` warn (`memory-cma`) when more than 1 GiB of free memory
  is CMA memory. On Ubuntu 26.04 (kernel 7.0), Kexec HandOver keeps 7 to 13 GiB as CMA memory. The fix is `kho=off`
  on the kernel command line. The engine log shows `CmaFree` beside its memory lines when it is not 0.

### OpenAI API

- Each choice now has `stop_reason`, as in other engines: the client `stop` string that ended the reply, else `null`
  (an end-of-turn token or `max_tokens`). A stream gives it on the chunk with `finish_reason`. `token_ids` still keep
  the IDs of the stop string. Before, a client that rebuilt the text from them cut only the last ID: a CRUXEval run
  counted 320 of 500 good replies as deleted text.

### Stop and the state folder

- An engine with a state folder that runs without the server, with its input still open, now stops 8 s after Ctrl-C or
  SIGTERM: it saves its states and exits 0. Before, it waited 90 s, then exited with code 143 and saved nothing.
- A failed write of the state list file (for example on a full disk) no longer leaves a `lost.ledger.tmp` file. The
  file, its rename and the sync go through the folder that the engine checked, not through its path again.
- `--state-disk-gib` now limits all the states in the state folder. Over the limit, the engine first removes the folders
  of older builds or settings that no running engine uses, oldest first, then its own oldest states. `./crucible doctor`
  shows the bytes of the older folders. Before, only the states of the running engine counted, and old folders could
  fill the disk.

## v0.38.1 (2026-11-23)

Release v0.38.1 turns on twin prompts and exact resume in the release settings: when several sessions send one new
prompt, the last session gets its first token much sooner. The conversation cache keeps a shared system prompt longer,
and a new option sets the start-time memory reserve. It also fixes tool calls that the model writes in its reasoning,
the cache of think-capped turns, HTTP 503 replies after cancelled requests, image requests in a container with a small
`/dev/shm`, the stop with a state folder and the state folder checks.

### Sessions and the conversation cache

- The release settings now set `CRUCIBLE_EXACT_RESUME=1` and `CRUCIBLE_TWIN=1`: `./crucible start`, the user service,
  `serve.sh` and the run line of docs/DOCKER.md. When several sessions send the same new prompt, one session prefills
  it and the others copy its state. Each session gets the tokens of the prompt alone.
- 4 sessions on one new 32K prompt: the last first token went from 79.5 s to 17.4 s; at 100K from 228.9 s to 54.9 s
  (v0.38.0 engine, 4.05 pack, with and without the two settings, 4 pairs). `CRUCIBLE_TWIN=0` turns the copy off.
- With exact resume, a chat turn with a think cap (`thinking_budget`, or the room that the server keeps for the
  answer) keeps a cache point at or below the end of the client's history. The same prompt again and the next turn
  resume from it. Before, they prefilled the whole conversation again.
- A request with `"cache_control": "bypass"` takes an empty slot first. It no longer takes the slot that holds the
  state of the session.
- A request that the client cancels while it waits for a slot now gives back its place in the request queue at once.
  Before, while the first waiting turn read its state from the disk (up to 180 s), new requests got HTTP 503.
- When most sessions share one system prompt, the conversation cache now keeps that prompt longer than its other
  states. Under load, a short session that loses its own state resumes from the prompt and no longer needs a full
  prefill. Sessions with other system prompts keep their states too.

### Tool calls

- The model sometimes writes complete tool calls in its reasoning and then ends its turn there, or right after
  `</think>` with an answer of only white space. The reply now makes those calls: finish `tool_calls`, and the call
  text stays in `reasoning_content`. A call that the model only quotes before `</think>` stays reasoning text.
- `usage.completion_tokens_details.tool_call_from_reasoning` gives the number of those calls. The rule uses the
  request's tool policy, and `--end-of-turn-guard off` turns it off (server/README.md).
- An end-of-turn token directly after a token that the end-of-turn guard kept now ends the reply. Before, the model
  got up to 16 kept tokens and engine jobs before the same end.
- Only the end-of-thinking token ends the reasoning. A `</think>` that the model writes as plain text, for example in
  a quote, stays in `reasoning_content`. The think cap still closes the reasoning at its limit.
- Text that names `<tool_call>` before a real call no longer loses that call, in the answer and in the reasoning, also
  with strict tools and on `/v1/responses`.

### Images

- An image request whose pixels do not fit in `/dev/shm` (a container gets 64 MB by default) uses the temp folder.
  Before, it failed with an HTTP 500. The server prints one line when this occurs. When both folders are full, the
  request gets an HTTP 503. The engine reads the same bytes, so the tokens do not change.

### Engine

- With the 16-bit n-gram table (`--ngram16 yes`), the prefill no longer waits for the host between the pieces of a
  launch. That stage now holds a whole launch: 160 MiB of pinned host memory (was 20 MiB).
- The prefill stores the HC dots of a block in one run, and the host thread sleeps while it waits for a prefill
  launch, so it no longer keeps a CPU core busy. The speed table in the README gives the measured numbers.
- `--admission-reserve-mib N` (1,024 to 1,048,576) sets the start-time reserve (default 9,216 MiB, no change). A machine
  that runs only the engine can start a larger layout, but a low value leaves less memory for the OS and the GPU. Cache
  saves keep their own `--host-reserve-mib` (8,192 MiB by default): lower it too to fill a larger conversation cache.
  The engine prints the reserve at each batched start (thanks @enncoded).
- The README row "Same 32K prompt again: first token" has a new method: a 0.25 s wait after the cold prompt, then the
  median of 6 re-sends 1 s apart (tools/repro/README.md). It reads about 0.009 s, not 0.017 s. The method changed, not
  the engine.

### Stop and the state folder

- With a state folder, Ctrl-C in the server's terminal no longer ends the engine before it saves the conversation
  states. The engine treats SIGINT like SIGTERM: it saves, then exits. It saves for 60 s at most (was 75 s), so a long
  command that runs at the stop no longer pushes the save past the server's 85 s limit.
- The state list file is synced to the disk before its rename, and its folder after the rename.
- The engine and setup make the state folder one name at a time and never follow a link. Before, in a shared folder
  such as `/tmp`, another user could put a link in the path after the check, and the mode change then went to another
  of your folders. Now a link at any depth stops the start with the name of the link.
- A folder of another user never gets a mode change from the engine or setup.

## v0.38.0 (2026-11-19)

Release v0.38.0 adds the OpenAI Responses API, the Anthropic Messages API and structured output with a grammar. The
engine has new kernels: the HC weights are int8 by default, and the two kernels that made a ROCm 10.1 build slow no
longer spill registers. Setup gets new options, and start, stop and the memory checks are safer.

### New APIs

- `POST /v1/responses` takes an OpenAI Responses body on the chat path: the same prompt as the equal chat request. A
  function tool without `strict` is the one exception for the grammar (see "Structured output"). The server keeps no
  state: send the whole conversation in `input`. See docs/OPENAI_CLIENTS.md.
- `POST /v1/messages` takes an Anthropic Messages body on the chat path, with `thinking`, `text` and `tool_use` blocks,
  the Anthropic stream events and the Anthropic error shape. Generation no longer needs a Chat Completions client.
- A malformed field on `/v1/responses` or `/v1/messages` is an HTTP 400 in the error shape of that API. The error names
  the place and the supported values. It never repeats the value that the client sent.
- Chat and completion replies have a `timings` object with the OpenAI-compatible field names (in a stream, the last chunk).
  Benchmark tools read the prompt and decode speeds from it.

### Structured output

- Chat Completions accepts `response_format` `text`, `json_object` and `json_schema`. A grammar holds the answer to
  the schema while the model writes it. A tool with `strict: true` gets a grammar for its arguments.
- With `tool_choice` `required` or a named function, the grammar makes the model write a call.
- Responses `text.format` and Anthropic `output_config.format` map to `response_format`: the same grammar, schema
  checks and limits. An error names the field of that API, for example `text.format`.
- An Anthropic tool with `strict: true` gets the strict call grammar on `/v1/messages` and
  `/v1/messages/count_tokens`. The prompt never holds the `strict` flag.
- On `/v1/responses`, a function tool without `strict` (or with `null`) gets the strict call grammar when the strict
  checks accept its schema, as in the OpenAI Responses API. Else it gets no grammar, and the reply's `tools` show
  `strict: false`. Chat Completions do not change. The prompt never holds a `strict` flag that the server set.
- One keyword allow-list covers schemas and strict tools. A keyword that the grammar cannot enforce is an HTTP 400
  `constraint_keyword` with the keyword and its JSON pointer. A schema that no value can match is
  `constraint_impossible`.
- The server refuses a schema or a pattern above the grammar limits (size, depth, repeat bounds up to 128,
  alternatives, formats) with an HTTP 400 that names the limit.
- The grammar compiles in a helper process with a 5 s deadline and memory limits. A crash or a timeout fails only that
  request. A busy compiler gives HTTP 503 (`constraint_busy`).
- A grammar with no legal next token ends only that request with HTTP 503 (a stream gets an error event). The other
  sessions go on, and the session state stays good.
- An engine without structured output returns HTTP 400 for a JSON format. A strict tool then runs with no grammar.
- The grammars of structured output for the string formats `date`, `time`, `date-time`, `ipv4`, `ipv6`, `hostname`,
  `relative-json-pointer` and `uri-template` take only valid values. Before, the model could write `2027-02-30`,
  the second `60` or `010.0.4.17`, and the reply failed its own schema. Replies to schemas with these formats can
  have other tokens.
- In structured output, a `pattern` grammar takes only the ASCII strings that the pattern matches. Outside ASCII,
  `\D`, `\W` and `\S` take characters that Python's `re` refuses (docs/OPENAI_CLIENTS.md).
- Before, the engine took more for some patterns: `^[A-Z]{2}(-[0-9]+)?$` took `AB1`, `(ab+|c){1,}` took `ccb`, and
  `a{1,2}|a` took `aaa`. The cause is three faults in the regex automaton of xgrammar 0.2.9. The server now gives the
  engine an equal form of each pattern. Only replies that the old grammar let go wrong can change.
- A `pattern` part that the engine cannot read as written now returns HTTP 400 `constraint_keyword`: a lookahead or
  lookbehind, an atomic group, a group flag other than a leading `(?i)`, a quantifier after a quantifier (for example
  `a++`), a `{` that is not a repetition, and an anchor `^` or `$` that is not at an end of the pattern.
- Before, the engine ignored a lookahead or an inner anchor, so the grammar took strings that the pattern refuses. An
  anchor `^` or `$` inside a group is served when no group around it has a quantifier, and only anchors of its kind
  come before `^` or after `$`, for example `(^\d{5}$)|(^\d{5}-\d{4}$)`.
- The grammars of `enum`, `const`, `anyOf` and string lengths still go through the state merge of xgrammar 0.2.9 that
  made some patterns looser. A test of 6,300 random schemas and 2,919,383 values found no value that the schema refuses.

### Tool calls and request fields

- The tool call parser also reads the Anthropic form `<invoke name="...">` with `<parameter name="...">` tags
  (thanks @dineshr93). It gets the same checks as a `<tool_call>`. Prose that names the tag stays content.
- `<invoke>` text inside a `<tool_call>` argument stays argument text. A strict argument can hold `</tool_call>`
  and `</parameter>`: the server reads a strict call by its structure.
- Lenient request fields are on by default: the server accepts requests with the extra fields of other servers. It
  ignores an allow-list of fields that cannot change the tokens, for example `user` and `cache_prompt`.
- In the lenient mode, a sampling field of another server is accepted only at its neutral value. Every other unknown
  field, for example `guided_regex` or `allowed_token_ids`, is an HTTP 400 that names it.
- `--lenient-fields off` (a server flag) or `CRUCIBLE_LENIENT_FIELDS=0` gives the strict mode: every unknown field is an
  HTTP 400, as in v0.37.3. The launcher has no option for the mode. Without the user service, use
  `CRUCIBLE_LENIENT_FIELDS=0 ./crucible start`.
- The user service does not get your shell environment: add `Environment=CRUCIBLE_LENIENT_FIELDS=0` under `[Service]`
  with `systemctl --user edit crucible-server.service`, then run `./crucible service restart`.
- `presence_penalty` and `frequency_penalty` (from `-2` to `2`) and `repetition_penalty` (from `0.01` to `2`) now
  change the tokens. v0.37.3 refused a value that was not neutral with HTTP 400. A value outside the range is an HTTP
  400 that names the field. `repetition_penalty` counts the prompt and the reply, with no window (server/README.md).
- In the lenient mode, `repeat_last_n` must be null when a penalty is not neutral, because the penalties have no
  window. Another value is an HTTP 400 that names the field.
- With session replay, after a turn with tool calls, the server prefills the reply while the client runs its tools.
  The next request that sends the reply back then resumes at or near the end of the reply (`--extend-tool-tails`,
  default 1 with session replay).
- A request that comes while that prefill runs waits for it, at most 120 s, and a stream gets no byte during the wait.
  A proxy with a shorter idle timeout can close the connection. `--extend-tool-tails 0` turns off the prefill and the
  wait.

### Engine and build

- The decode path reads the HC weights (`fn`, `up`) as int8 with fp16 group scales by default. A decode token reads
  about 11% fewer bytes. The tokens can differ from v0.37.3. `CRUCIBLE_HC_WMMA=1` or `CRUCIBLE_EXACT=1` selects fp16.
- The fat gate/up kernel and the GDN scan gate kernel no longer spill registers with the ROCm 10.1 compiler
  (thanks @TheBeaninator). Their output bytes do not change.
- `make`, `./crucible setup` and `./crucible update` no longer stop for a ROCm 10 compiler. `ALLOW_ROCM10=1` and
  `--allow-rocm10` are still accepted and have no effect. With that compiler, `make` builds with plain `hipcc`.
- The prefill kernels use DPP moves for more Hadamard transforms, and the MoE tile kernels decode their weights in
  fewer steps. The speed table in the README gives the measured numbers of this release.
- When host memory is low, the conversation cache keeps the resume point that a new snapshot replaces until the new
  one is saved. A refused save no longer loses the saved prefix of the session (thanks @mikenavi).
- With the disk tier (`--state-dir`), a turn waits for the read of its saved state up to the time of a cold prefill of
  those tokens, and the read can make room in host memory. Fewer long turns compute again from the start.
- A build from a commit that is not a release names its commit and the release that it is based on.
- The engine `build-info` also records the settings of the structured-output library in the engine: `CXX`, the path
  and version of that compiler, `XGR_DEFINES` and `XGR_INCLUDES`. `make release-engine` refuses other values than the
  defaults. A build with another compiler, compiler version or library setting compiles the library again.

### Setup and install

- `./crucible setup --ngram16 yes` builds the 16-bit n-gram table after a disk check (docs/NGRAM16.md). Start and the
  service then use it.
- `./crucible setup --abliterated yes` also serves the abliterated mode (docs/ABLITERATED.md). Setup checks the sha256
  of the sidecar and keeps its LICENSE. The stock model stays the default of every request.
- `--state-write-gib-day N` sets the SSD wear guard: the GiB that the conversation cache may write in one day (default
  300; 0: read only). `./crucible status` shows the writes of today against that limit.
- Setup and doctor measure the disk of the state folder one time (a 2 GiB write and read) and warn about a slow disk.
  `--no-disk-check` skips the measure.
- Setup stops before the pack download when a machine check fails. `--download-anyway` downloads the pack anyway,
  for example before the restart for the kernel parameters.
- The installer checks the machine (read only) in its dry run and in its first step. It checks the setup options
  before any download.
- The installer run from a clone uses that clone. A clone that is not at the tag builds the engine from its source.
- The setup build line names the compile jobs, the measured build time and the memory rule.
- The installer checks the sha256 of SHA256SUMS against the pin in install.sh. A wrong pin stops the install. An empty
  pin gives a warning.
- `./crucible setup --pack 4.18` installs the 4.18 pack (`4.18bpw_h6_ng8`, a 122 GB download, a 125 GB disk check). It
  has the quality of the 4.05 pack and needs a 128 GB machine. The pack question of setup offers it.
- Setup fits its defaults to the machine memory. A 96 GB machine (88 GiB to 120 GiB) gets the 3.05 pack, 2 sessions of
  262,144 tokens, a 4,096 MiB conversation cache and GPU memory kernel parameters for its size. Doctor and the
  installer fail a machine below 88 GiB, with the reason.
- The public tree no longer has six tools in `tools/`: `ab_order.py`, `hc8_speed.py`, `ids_compare.py`,
  `lease_holder_check.py`, `ple_abab.py` and `tail_cost.py`, and `abab.sh` and `abab_report.py` in `training/mtp_tune/`.
  They did not work: they needed a library that is not in the public tree.

### Start, stop and memory

- The `crucible_turn` log line has `prefix_*` fields: keyed hashes of the reasoning line, the tools block and each tool
  definition, and the token ends of the tools and system blocks. They show why two new sessions share only a short
  prefix. The line never holds the text, and the cache of recent heads keeps only hashes and
  counts.
- The memory checks stop a start again, as before v0.37.3: a machine below 88 GiB, the 4.05 or 4.18 pack below 120 GiB,
  and GPU memory that another program holds. A new check warns when the available host memory is below the host
  reserve. Each memory message names the memory holders of your user and suggests a smaller pack, smaller caches or
  fewer sessions.
- When the requested layout does not fit the free memory at start, the engine starts a smaller one: a smaller
  conversation cache, then fewer sessions, then a shorter `--ctx`. The server prints one line with the cause and the
  memory holders. A YaRN `--ctx` stays above 262,144. `--fit off` keeps the refusal (exit 4).
- `GET /health` gives the real session count and `--ctx`: `{"status":"ok","sessions":N,"context":C}`.
- When the engine stops, the server log line names the engine exit code, or the signal of a killed engine (SIGKILL: see
  the kernel log for an out-of-memory kill). `./crucible status` and `./crucible start` show that cause from
  `.crucible/server.log`.
- After the first SIGTERM or SIGINT, the server ignores more stop signals until its engine has saved and exited.
  `./crucible stop` waits for the engine process too, so a start right after a stop finds the memory free.
- The stop messages tell you when an enabled user service starts again: at boot with linger, else at the next login.
  The new command `./crucible service disable` stops the service and keeps it off. The unit file stays.
- docs/DOCKER.md names the container (`--name crucible`) and gives the stop rules: `docker stop -t 130 crucible`, and
  `docker ps` for a container that still runs. The image sets `CRUCIBLE_PLE_HOST=1`, as the documented run line does.
- `./crucible stop` names the server on the configured port and its PID. A server of another install does not fail a
  stop, an update or an uninstall.
- The server no longer stops with a pipe error when the engine exits first.
- The JSON output of the launcher keeps its indented layout.
- The state folder (`--state-dir`) can be outside the home folder, for example on a second disk. The engine, setup,
  doctor and uninstall use one rule: a folder that only you or root can change
  ([conversation cache](docs/CONVERSATION_CACHE.md)).
- The engine now also refuses some rare state folders inside the home folder: a parent folder that other users can
  write (with no sticky bit), a parent folder of another user or of a group other than your main group, a link as the
  last name, a state folder with the sticky bit, and an identity folder that is a link or belongs to another user.

### Known limits

- A source build with the ROCm 10.1 compiler is about 1.5% slower at a 32K prefill than a build with the 7.2.4
  compiler (two measurements). In v0.37.1 to v0.37.3 it was about 42% slower.
- With the disk tier (`--state-dir`) on a slow disk, a state write can wait longer than the 8 s bound of a slot handover.
  The server then drops that state, and the next turn of that session computes again from the longest saved prefix.

## v0.37.3 (2026-11-17)

Release v0.37.3 makes setup, start, stop and update safer, and a private LAN address can now start without a key. The
engine kernels are the kernels of v0.37.2. The engine has two small changes: a memory admission refusal now exits with
code 4, and a server option given to the engine gets a clear error.

### Network access and the API key

- Setup asks if other machines will use the server, and which address to listen on. On a private LAN address, the
  question "Use an API key?" defaults to no.
- A key is required for a public address, except in the Docker image. Private addresses need no key: loopback, RFC1918,
  link-local and IPv6 ULA (`fc00::/7`). The wildcard addresses `0.0.0.0` and `::` need a key outside the Docker image.
  IPv4-mapped IPv6, reserved and documentation addresses need a key, also in the Docker image.
- A start on a private LAN address without a key prints one warning. Every device that can reach the server can then
  use its sessions.
- Without a key, the strict Host check stays on, also for a server that you start with `python -m server`. It accepts
  the loopback names and the bind address. Add the name of a reverse proxy with `--allowed-host`.
- The Docker image on `0.0.0.0` or `::` still has no default Host list, as in v0.37.2.
- `./crucible setup --api-key` turns the key on. `./crucible setup --no-api-key` turns it off on a private address and
  keeps the key file.
- `./crucible stop` sends no API key when it checks for a running server. It checks only an address of this machine.

### Start, stop and memory

- When the engine stops, the server closes its port and exits with code 3, with or without systemd.
- When the batch engine refuses a start because of memory admission, it exits with code 4. The user service does not
  start again after that refusal.
- The memory checks of the launcher warn about low host memory or busy GPU memory. They no longer stop a start. The
  warnings name the visible memory holders and suggest a smaller pack, smaller caches or fewer sessions. The checks
  change no setting and stop no other program. The engine still does its own memory admission check.
- The stop commands name the visible servers that the launcher did not start. They do not stop those servers.
- The stop messages tell you when an enabled user service can start again at boot or login.
- The launcher refuses commands that change the install when you run them as root. `./crucible update --check` changes
  nothing.
- The command hints of the launcher and the installer give the full launcher path, also for a path with spaces.
- The engine tells you when an option (`--host`, `--port`, `--api-key-file`) belongs to `python -m server`.
- The server warns when `CRUCIBLE_PLE_HOST` does not keep the n-gram table in host memory.
- [OpenAI clients](docs/OPENAI_CLIENTS.md) gives the request body limit: it follows `--ctx`, and the launcher sets
  16 MiB.

### Install and update

- The installer accepts `--tag vX.Y.Z` and its alias `--version vX.Y.Z`. The flag overrides `CRUCIBLE_TAG`. It does not
  pin later updates: an update without `--tag` still selects the newest release.
- An update with `--tag` of an install that is too old to choose a release stops with a message and changes nothing.
  Update once without `--tag`, then use `--tag`.
- The installer prints correct commands for an install path that contains `&` with bash 5.2.

### Setup and build

- The state folder check of setup, doctor and uninstall resolves links as the engine does. A folder under a link that
  points out of the home folder is refused.
- The build stamp of the state folder finds the LLVM tools from `ROCM_PATH` and `HIPCC` before `/opt/rocm`.
- The ROCm 10 stop of setup and update names `--allow-rocm10` once.
- docs/ARCHITECTURE.md and docs/RESULTS.md name session replay as the exception to the rule that only the request sets
  its output.

### Known limits

- The known limits of v0.37.2 stay. An engine built from source with the ROCm 10.1 compiler is slower at a 32K prefill
  than one built with the 7.2.4 compiler. For a source build, use the 7.2.4 compiler.
- With the disk tier (`--state-dir`) on a slow disk, a state write can wait longer than the 8 s bound of a slot handover.
  The server then drops that state, and the next turn of that session computes again from the longest saved prefix.

## v0.37.2 (2026-11-15)

Release v0.37.2 has the engine of v0.37.0, built with ROCm 7.2.4. The engine source is the source of v0.37.0. It fixes
the installer and the image input. v0.37.1 was not released: its changes to setup and update are in this release, and
its engine (a ROCm 10.1 build) is not.

### Images

- A PNG or WebP with transparency is put on a white background before the resize. Before, the server
  dropped the alpha channel, so the transparent pixels kept their stored color, usually black. Images without
  transparency give the same pixels and the same `image_digest` as before. Thanks to @dblaber for the report and the
  exact repro.

### Build and ROCm

- `make`, `./crucible setup` and `./crucible update` stop when `hipcc` is a ROCm 10 compiler (AMD clang 24 or later),
  because its engine is slower (a 32K prefill: 42% less). Use ROCm 7.2.4, or add `ALLOW_ROCM10=1` (make) or
  `--allow-rocm10` (setup, update). With that compiler, `make` uses plain `hipcc` (no split build).
- An update from v0.37.0 runs the updater of v0.37.0, which does not know `--allow-rocm10`. To update a source build
  with a ROCm 10 compiler, use `ALLOW_ROCM10=1 ./crucible update`.
- `./crucible doctor` again tells you to build the engine from source with the ROCm 7.2.4 compiler.
- The release engine runs on ROCm 7.2.4 and on ROCm 10.1. Its file name is
  `crucible-engine-v0.37.2-gfx1151-rocm7.2-linux-x86_64.gz`. `./crucible update` reads the ROCm series of the release
  files: it takes the `rocm7.2` name first and also accepts the `rocm10.1` name. It also reads a SHA256SUMS line in
  binary mode (`HASH *NAME`).

### Setup and documentation

- Setup, doctor and uninstall use one check of the state folder. Doctor now accepts a state folder that holds engine
  files.
- The setup step `[build]` now reads "get the engine (the release engine, or a build with make)". It no longer says "make"
  when setup downloads the release engine.
- The build time of about 16 minutes in the installer and the guide is for the ROCm 7.2.4 compiler.
- docs/ARCHITECTURE.md and docs/RESULTS.md no longer say that the output does not depend on the cache state and that a
  restored state is bitwise equal (see [session replay](docs/SESSION_REPLAY.md)).

### Known limits

- An engine built from source with the ROCm 10.1 compiler is slower at a 32K prefill than one built with the 7.2.4
  compiler. This stays so until the register spill fixes ship. For a source build, use the 7.2.4 compiler.
- With the disk tier (`--state-dir`) on a slow disk, a state write can wait longer than the 8 s bound of a slot handover.
  The server then drops that state. The next turn of that session restores the longest saved prefix and computes the
  rest again, so it is slower. Its tokens are those of the normal path and can differ from a run on a fast disk
  (see [session replay](docs/SESSION_REPLAY.md)).

## v0.37.0 (2026-11-11)

Release v0.37.0 is the engine of train 37. It follows v0.34.0.
It adds an opt-in long context of up to 524,288 tokens (YaRN), and the installer now finds the ROCm runtime and can
install a private copy of it. The default configuration (4 sessions of 262,144 tokens) does not use YaRN.

### Long context (opt-in)

- `--ctx` above 262,144 turns on YaRN (factor 2, up to 524,288 positions). It is a start option of the same engine.
  At or below 262,144 the server sets nothing, and the engine starts as before.
- A request that needs 262,144 positions or fewer runs with the plain rotary positions, also in a long configuration.
  A longer request runs with YaRN. A request above 524,288 tokens gets HTTP 400 `context_length`.
- The named configurations (each needs about the same GPU memory for the session state as the default, about 28 GB):

  | Name | Server flags | Sessions |
  |---|---|---|
  | default | `--streams 4 --ctx 262144` | 4 of 262,144 |
  | long | `--streams 3 --ctx 524288 --short-streams 2 --short-ctx 262144` | 1 of 524,288 and 2 of 262,144 |
  | two long | `--streams 2 --ctx 524288` | 2 of 524,288 |

  `./crucible setup --layout long` (or `two-long`) writes the flags. `--layout default` goes back.
- `--yarn-reply-reserve N` (default 32,768) is the reply room that the server counts when it decides the mode of a
  request: plain when the prompt plus `min(max_tokens, N)` fits in 262,144 positions, else YaRN.
- A conversation that grows past 262,144 tokens prefills once from its first token, in YaRN mode. Later turns use
  its YaRN states.
- Limits of this first version: a YaRN start refuses `--state-dir` (no disk tier), and the host conversation cache does
  not hold a 524,288-token state. A long conversation resumes only from its session slot.
- The engine line limit and the default request body follow `--ctx` (4 MiB at 262,144, 8 MiB at 524,288; `--vision`
  keeps 256 MiB). A prompt that fills the context reaches the engine. You do not need to raise `--max-body-mib`.

### Setup and service

- `./crucible setup` does not lose a restart. When a setup run stops before the restart (a stopped download, for example),
  the next run restarts the server with the new settings.
- `./crucible doctor` and `./crucible setup` accept a service that is still loading the model at boot. They no longer
  report "GPU memory is held by another program".
- After `./crucible service install`, `./crucible setup` no longer offers the service again, and it names the service logs.
- `./crucible setup` restarts a server that `./crucible start` made when a setting changed.
- The "Host header is not allowed" message names the command for both cases.

### ROCm

- Current ROCm. Crucible recommends the current ROCm (10.1 tested) and supports ROCm 7.2.4. Setup passes both with no message and
  asks for no older version. The guide's first step says "install the current ROCm (10.1 tested)".
- The release engine was built with ROCm 7.2.4. It was checked on the ROCm 10.1 runtime and on ROCm 7.2.4 with the same
  greedy tokens. The speed numbers of this release come from ROCm 7.2.4.
- Private runtime. When a machine has no HIP runtime, `./crucible setup` offers a private copy of the ROCm 10.1 runtime (90 MB from
  AMD's package index, with a sha256 check of each file). The default answer is yes. Script use: `--private-runtime yes|no`.
  It needs no root and changes no system package. `./crucible uninstall` removes it. A system ROCm is always used first.
- Kernel parameters. When the GPU memory check fails, setup finds the boot method (GRUB, systemd-boot or a unified kernel
  image) and prints the exact change. It applies the change with `sudo` only after you type `yes`, makes a backup first, and never
  restarts the machine. `--yes` never applies it.

### Other changes

- Per-request abliteration: with `CRUCIBLE_ABLATE_MODE=request` one engine serves stock and ablated requests (request
  field `ablate`). `--model-name NAME` adds a second public model name; its `-abliterated` form selects the ablated mode.
- The server accepts `reasoning` as another name of `reasoning_content`, and treats an empty or null value as absent.
- The SSD conversation cache keeps its states over an engine update when the new engine has the same state epoch.

### Speed

- The default configuration has no new speed column: the README speed tables show v0.34.0. The GPU code of the default
  path is the same as in the gated build of this release; we did not measure its speed against v0.34.0 for this release.
- The README section "Long context" has rows measured on the release engine of v0.37.0 (4.05 pack, public files,
  configuration `long`), with the power profile, the number of runs and the date.

### Known limits

- With more active agent sessions than slots (for example 6 or 8 sessions on 4 slots), a session can lose its saved
  state; its next turn then computes the whole prompt again, which takes seconds to minutes at 100,000 tokens or more.
  The output does not change. A fix is in test.

## v0.34.0 (2026-11-09)

Release v0.34.0 is the engine of train 34. It follows v0.33.1.
It has a security hardening of the server, the installer and the update, and it makes the measured speed configuration the
default of the service. The security changes are listed first. The speed paragraph names the numbers.

### Security

- API key. A key is required for an address that is not loopback, except in the Docker image. Give the key as a file with
  `--api-key-file PATH`. Without it, a start on such an address exits with code 2 before the model loads. Every route but
  `GET /health` then needs the key.
- Docker. The image allows `--host 0.0.0.0` (and `::`) with no key, so the `docker run` line of v0.33 keeps working.
  The start prints one `WARNING` line that says a published port on all addresses is an open server. Publish the port
  only to `127.0.0.1` (`-p 127.0.0.1:8790:8790`), or use a key. A key stays optional in the container: mount a key file
  and pass `--api-key-file` to reach the port from other machines. See [docs/DOCKER.md](docs/DOCKER.md).
  The switch also needs the file `/.dockerenv` or `/run/.containerenv`, so it does nothing on a host.
  Do not use `--network host` with no key: the container then opens the network of the host.
- Docker and the Host list. The image has no Host list by default, so with no key a web page can reach a published port
  through DNS rebinding. The service outside Docker (`./crucible setup` and `./crucible start`) has a Host list by default.
  To turn the list on in the image, set `-e CRUCIBLE_ALLOWED_HOSTS=localhost,127.0.0.1,[::1]`, or use a key
  (`--api-key-file`). The Dockerfile sets no default.
- Uninstall removes less. `install.sh uninstall --remove-models` and `./crucible uninstall --remove-models` remove the
  pack folders that setup makes. They no longer remove the whole models folder. They remove the state folder only when
  setup made it (setup writes a record in `.crucible/state-dir.json`). A folder that holds other files, such as
  `~/.cache`, is refused as a state folder at setup. A pack that you keep stays, also when the models folder is the
  install folder itself or is reached through a link. The command stops with exit 1 when the server does not stop. The
  uninstall of an old install (made before `./crucible uninstall` existed) now takes the lock of the update and stops
  when an update was cut off.
  `--remove-models` also looks inside the state folder: it removes the folder only when it holds nothing but what the
  engine writes there (`write-ledger` and the identity folders). Otherwise it keeps the folder and says why.
- Update keeps your files. The update stops with exit 1 and a list when a file of yours (tracked by git or not) is in a
  folder that the update replaces, for example `docs/` or `tools/`. Before, the update deleted such a file. Files at
  the top level are carried over as before. Tool caches such as `__pycache__` are not counted.
- Update changes the Python packages after your yes. pip no longer changes `.venv` before the question. The update
  records the exact old versions first (`pip freeze --all`, so pip, setuptools and wheel too). A rollback puts them back
  and removes the packages that the new requirements added.
- `install.sh` stops when it runs as root (exit 2). It downloads over https only: a redirect to `http://` is refused.
  It stops (exit 4) when the files that `git clone` fetched are not the commit of the release tag, for example when a
  branch has the name of the tag. It asks for sudo once for all missing packages, not once for the tools and once for the
  libraries. With `--source-build` it still downloads the release list and the manifest (not the engine) and refuses a
  tag whose commit is not the commit in the manifest.
- `install.sh` finds a `python3` that cannot make a venv (stock Ubuntu has no `python3-venv`). On Debian and Ubuntu it
  adds `python3-venv` to the one package question. Before, setup stopped at the venv step.
- The timer template `crucible-update.service` runs `./crucible update --yes`. It ran `make update` before.
- Connection limits. A request head must arrive within 10 seconds. A server with a key holds at most 16 connections
  for each address that have not sent the key (after a grace time of 2 seconds), and closes the oldest connection of
  the busiest address when all 256 slots are full. When every address holds one connection, only a connection older than
  the grace time can be closed, and a new connection is refused with HTTP 503 if none is. An IPv6 `/64` counts as one
  address. A server with no key has the head limit only.
- Host list for the service. `./crucible setup` and `./crucible start` start the server with
  `--allowed-host localhost,127.0.0.1,[::1]` and the bind address. This stops DNS rebinding. Add the name of a reverse
  proxy with `./crucible setup --allowed-host NAME`. The remote access guide in the repository (`docs/REMOTE_ACCESS.md`) has the steps.
  When the service runs and a setting changed (the list, the key or the address), `setup` restarts the service, so the
  running server uses the new setting. `setup --api-key` on a configured host now starts the server in the same run.
  A server that you start with `python -m server` is not changed.
- Request-ID header. The server refuses `Authorization`, `Proxy-Authorization`, `x-api-key`, `Cookie` and `Set-Cookie`
  as the name of the client request-ID header.
- The `crucible` command checks a whole value with `fullmatch` (for example a tag). A trailing newline is
  not accepted any more.

### Speed

- Measured speed. The [README](README.md) speed tables have a v0.34.0 column. It is the ladder run of Nov 7, 2026 on a
  build of this release (it differs from the release engine in the version text only), with the public files, the
  balanced power profile and the six words below. The GPU clock was 2,303 MHz on the 4.05 pack and 2,292 MHz on the 3.05
  pack. Against v0.33.0, decode with 4 sessions reads +3.9% on the 4.05 pack and +9.0% on the 3.05 pack, decode at 32K
  reads +3.8% (4.05 prose) and +3.8% (3.05 code), and the cold prefill rates are within 1.1% on both packs
  (4.05 at 32K: -1.1%; the two runs of that row differ by 1.1% themselves). Serial decode with no speculation is
  within 0.5%. The charts and the by-length text of the README still show v0.33.0, because no chart run was made for
  this release.
- The service has the measured configuration. `./crucible start` and the `docker run` line of docs/DOCKER.md set the words of
  the README speed table: `CRUCIBLE_PLE_HOST=1`, `CRUCIBLE_COMPACT_STATE=1`, `CRUCIBLE_PLE_FETCH=1`, `CRUCIBLE_DRAFT_HEAD=q2`,
  `CRUCIBLE_DRAFT_CHAIN=hc8,lead` and `CRUCIBLE_PF_LAUNCH_ROWS=16384+128`, with 4 streams of 262,144 tokens,
  `--conversation-cache-mib 9700` and `--host-reserve-mib 11264`. The 4.05 pack no longer pins 8,192 launch rows. The draft
  words change drafts only (the verify pass checks every draft). In the engine they stay off unless set.
  A word that you set in the environment of `./crucible start` stays as you set it; the six words are defaults.
- `python -m server` keeps `--conversation-cache-mib` at 0 (off). It now prints one NOTICE line at start that names the
  flag and the value of the service, because a server with no cache prefills a whole conversation again on every turn.

### Build

- The engine `build-info` records the compile settings (`GPU_ARCH`, `HIPFLAGS`, `CPPFLAGS`, `LDFLAGS`, `LDLIBS`,
  `ROCM_PATH`), the hipcc variables `HIPCC_COMPILE_FLAGS_APPEND`, `HIPCC_LINK_FLAGS_APPEND`, `HIP_CLANG_PATH` and
  `HIP_DEVICE_LIB_PATH`, and the version of
  `hipcc`. `make release-engine` refuses an engine that was built with other settings than the defaults, and an
  engine whose compiler version is unknown.
- The fault test (`tools/service_faulttest.py`) step N9 runs its server under `timeout`, in the session of the driver,
  so the server ends at its life limit even when the driver is killed.

### Known issues

- While the service starts (systemd state `activating`, for example during the model load after a boot), `./crucible doctor`
  and `./crucible setup` report the check "GPU memory is free" (`gpu-free`) as failed, because the starting server already
  holds GPU memory. Wait until `./crucible service status` shows `active (running)`, then run the command again.
- When `./crucible setup` changes a setting while the service runs, and setup stops before its end (for example during a
  download), a second run of `./crucible setup` does not restart the service. The server then keeps the old setting. Restart it
  with `./crucible service restart`.

## v0.33.1 (2026-11-05)

Release v0.33.1 is a patch release of v0.33.0. It has two fixes and one server option that is on by default.
The fixes are the end-of-turn guard and the top-N log-probabilities of a scoring request that the cache
answers in full. Thanks @m-max for both reports and for the pull request.

### Fixes

- End-of-turn guard (thanks @m-max). A model can write an end-of-turn token (`<|im_end|>` or
  `<|endoftext|>`) inside its reasoning or inside a tool call, for example when it quotes a chat template. The reply
  then ended at once, with finish reason `stop`, no content and no tool call. The server now keeps that token as plain
  text and the model goes on. The limit is 16 times for each reply in the reasoning and 4 times for each reply in a
  tool call. After the limit the token ends the reply as before, and an end-of-turn token in the answer itself always
  ends the reply. The guard acts on chat requests only, not on `/v1/completions`, and not when the kept text would pass
  the thinking cap or leave no room for the reply. Each kept token starts a new engine job, so on a busy server a kept
  token can add a short delay (not measured). The option is `--end-of-turn-guard on|off` (default on); `off` gives the old behavior. The count of kept tokens is in
  `usage.completion_tokens_details.end_of_turn_kept`, and each kept token writes one `crucible_end_of_turn_kept` line
  to stderr with no model text. Two fixes to the pull request are in this release. A tool call whose argument holds a
  call tag, such as a path or a quoted template, no longer looks open after it closes. A `stop` string of the client
  that the kept text matches now ends the reply.
- Scoring log-probabilities on a cache hit (thanks @m-max). A `/v1/completions` request with `logprobs` or
  `top_logprobs` (`max_tokens` 1, temperature 0) whose whole prompt the cache answered returned the top-N list of a
  later decode step, not of the end of the prompt. The token was right, the list and the value of the chosen token
  were wrong. The engine now reads the saved row of the prompt end. Every release since v0.26.0 has this fault.
  A request that the cache does not answer in full, a chat request and a sampled request were not affected.
  On an older release, send `cache_control` `bypass` with the scoring request. This release fixes the top-N list only.
  The token difference after a session replay stays a documented limit (`docs/SESSION_REPLAY.md`).
- The `Dockerfile` default release tag and the build lines in `docs/DOCKER.md` are v0.33.1.

### Speed

- This release has no new speed numbers. The numbers in the [README](README.md) tables and charts are the v0.33.0
  numbers. The one engine change reads a saved row on the path of a temperature 0 request that asks for
  log-probabilities, and no other request runs it. The guard runs in the server and acts only on an end-of-turn token.
  This release changes no prefill or decode arithmetic. We did not run a new speed measurement for it.

### Checks

- A token gate of a test build with the scoring fix, against the engine of daily use, gave byte-identical greedy tokens on
  both packs (4.05 and 3.05). The same test build gave the same top-N list for a cache hit and for a `bypass` request
  on two synthetic prompts. The engine source of that test build is the same as in this release, except the version
  string. The numbers are results of that test binary, not of the build of this release.
- `make test-cpu` passes on the export tree and `make test-fast` on the private tree. The export scan with gitleaks
  reports no finding.

## v0.33.0 (2026-11-04)

Release v0.33.0 is the engine of train 33. It follows v0.32.0.
It has one speed option, one speed change for a second chat, and three fixes. The option is a read hint for the n-gram
(PLE) table when the table is in host memory. The change for a second chat is the late copy of the shared header point.
The fixes are the start-time memory message, a reply with no tokens in the vision check, and the fixed-state size on the
start line. The two draft switches and the smaller arena of v0.32.0 are in this release too.

### Speed

- `CRUCIBLE_PLE_FETCH=1` (opt-in, default 0; needs `CRUCIBLE_PLE_HOST=1`) adds a read hint to the host gather of the n-gram
  table. The bytes are the same. In the runs by context length (Nov 3, 2026, same tool and prompts, public files) the rate
  against v0.32.0 changes by +1.5% to +2.6% for prefill and by +1.7% to +2.9% for decode on the 3.05 pack, at every length
  from 32K to 250K. On the 4.05 pack prefill changes by -1.8% to +1.9% and decode by -3.2% to +0.4%; prefill reads 1.2%
  higher at 32K and 1.8% lower at 192K, and decode reads equal at 32K and 3.2% lower at 250K. The two runs are on the same
  day but not in one session, so we do not claim a gain or a loss on that pack.
- The late copy of the shared header point lets a second cold chat use the header point of its first block, also when
  the server runs several slots. It acts only with `CRUCIBLE_EXACT_RESUME=1`. A night run of Nov 1 to 2, 2026 measured a
  test build of Nov 1, 2026 with this change against the train 32 engine, both with `CRUCIBLE_EXACT_RESUME=1`. All of
  its checks passed: the token gates on both packs, the exact-extend load, short and long groups on both packs, and 4
  pairs of the burst and sequential times to first token, pooled at 0.927 of the old build (7.3% lower). These are
  numbers of that test build, not of the build of this release. The runs by context length did not set
  `CRUCIBLE_EXACT_RESUME`, so the tables and the charts do not include this change.
- The v0.33.0 column of the [README](README.md) tables and the charts is the release ladder and the runs by context
  length, measured Nov 3, 2026 on the build of this release, balanced power profile (GPU clock 2,289 to 2,295 MHz for
  the ladder), with the public files and no tuned draft head file.
  The v0.32.0 column of the same tables is the ladder run of Nov 3, 2026. It has no 4-session value on the 4.05 pack
  (one session of each run stopped early) and one run on the 3.05 pack. The runs use `CRUCIBLE_DRAFT_HEAD=q2`,
  `CRUCIBLE_DRAFT_CHAIN=hc8,lead` and `CRUCIBLE_PF_LAUNCH_ROWS=16384+128`, as v0.32.0 did.
- The engine of this release adds the mem-error text, the fixed-state field and the HF vision loader after the chart
  binary was built. These changes act at start or at load and change no prefill or decode arithmetic.

### Exactness and checks

- The output tokens of a request do not change with the PLE read hint: it reads the same table bytes. The late copy of
  the header point keeps the exact state (296 rows restored in both packs of the night run) and the token gates and
  exact-extend groups passed on both packs.
- The engine of this release is the build that our own server ran in daily use on Nov 4, 2026, plus the start-time
  and load changes named under Speed. We publish after that day.
- `make test-cpu` passes on the export tree and `make test-fast` on the private tree. The export scan with gitleaks reports no finding.

### Fixes

- The start-time memory refusal names the free host and device memory, the size of the state that does not fit, and a
  setting that the same check accepts. The example is a 1-stream 256K request in Docker (8.5 GiB free, 9 GiB reserve):
  the message now says that all of the state is already allocated, and that a lower `--streams` or `--ctx` cannot help.
  The accept or refuse decision does not change.
- The vision token check fails only a reply with no tokens. A reply that ends with a natural stop after a few tokens no
  longer fails the check.
- The compact-state start line prints the fixed part of one slot's state as `fixed_state_bytes=<n>`, after
  `logical_state_bytes`. The field carries sizes only, never request content. A dashboard can draw the KV band and the
  recurrent band separately.
- A `Dockerfile` builds the engine for gfx1151 from a pinned release tag and installs the HTTP server; the image
  holds no model. `docs/DOCKER.md` lists the tested versions and the run line.
- `tests/draft_tally_test.cpp` compiles with g++ 13 and glibc 2.39 (Ubuntu 24.04). The compiler read the comma in the
  compared type as a second macro argument. A second pair of parentheses keeps the argument whole, and the test checks the
  same thing. This is a test-only fix, with no change to the engine. The public CPU tests job failed on this line
  (thanks @m-max).
- The cache rule in `docs/ARCHITECTURE.md` names its exception: a turn that resumes from the
  answer of an earlier turn (session replay) keeps the rows that the decode path wrote for that answer, so a later
  restore of that session is not bitwise equal to a cold prefill. A hit on a snapshot or a block entry
  still gives the same bits as a miss. Docs only (thanks @m-max).

### Measurements

The speed numbers above are on one machine (Strix Halo, 128 GB) with the balanced power profile and the same tool as
v0.32.0. The tables for both packs, with the run counts and the GPU clock, are in `docs/RESULTS.md`.

## v0.32.0 (2026-11-03)

Release v0.32.0 is the engine of train 32. It follows v0.31.0.
It has three speed changes and one loader fix. The speed changes are a low-bit draft head for the MTP drafts, a draft chain that overlaps the first draft pass with the server work, and a smaller prefill stage arena that lets a prefill launch of 16,384 rows fit on the 4.05 pack. The loader fix is for a checkpoint with a plain HF vision tower (see Fixes).
The two draft changes are opt-in switches (default off). The arena change is on by default.

### Speed

- Decode is faster. `CRUCIBLE_DRAFT_HEAD=q2` makes the MTP draft head read a 2-bit copy of its rows for coarse logits. The 8 best blocks of 128 tokens are
  then recomputed from the EXL3 tiles. The draft changes only; the verify pass checks every draft, so the output does not change.
  `CRUCIBLE_DRAFT_CHAIN=hc8,lead` changes the draft calls: `hc8` reads the hyper-connection weights of the MTP layer as int8, and `lead` starts the first
  MTP pass of the next round while the server handles the tokens of the step. `CRUCIBLE_DRAFT_HEAD` and `CRUCIBLE_DRAFT_CHAIN` are unset by default.
- The prefill stage arena is smaller. Row buffers of the attention and MoE views share bytes where their lifetimes do not overlap. At the launch of
  16,384 rows (`CRUCIBLE_PF_LAUNCH_ROWS`, the default, `16384+128`) the arena is 2,174 MiB instead of 4,656 MiB (2,482 MiB less). The arithmetic does not change.
  The launch of 16,384 rows now fits on the 4.05 pack with the long-context layout.
- Gate numbers (4.05 pack, ABAB, 4 pairs, order 2 AB and 2 BA, order-corrected; the v0.32.0 engine with `CRUCIBLE_DRAFT_HEAD=q2`, `CRUCIBLE_DRAFT_CHAIN=hc8,lead`
  and `CRUCIBLE_PF_LAUNCH_ROWS=16384+128` against the v0.31.0 engine with its own launch rows of 8192+128; both engines with the same tuned draft head file, which is not part of the release; the cold prefill gain includes the launch-row change):
  cold 32K prefill +4.21% (se 0.14%, faster in 4 of 4 pairs), decode of 4 sessions at 32K +4.45%, decode of 1 stream with code text +2.07%, serial decode +0.55% (se 0.07%, a small change),
  energy per arm -3.2%. D1 (mixed text, 6 pairs): +4.09%, equal token IDs in 30 of 30 requests of every pair.
- Measured Nov 3, 2026 on the build of this release, balanced power profile, in the runs by context length (32K to 250K), same tool and prompts as v0.31.0, public files, no tuned draft
  head file: cold prefill against v0.31.0 changes by +1.0% to +3.4% on the 4.05 pack (v0.31.0 measured Nov 1, v0.32.0 on Nov 3) and by -1.9% to -1.0% on the 3.05 pack (v0.31.0 measured Nov 2, v0.32.0 on Nov 3);
  decode changes by +2.8% to +4.7% on the 4.05 pack and by +0.9% to +2.6% on the 3.05 pack. The v0.32.0 runs set `CRUCIBLE_DRAFT_HEAD=q2`, `CRUCIBLE_DRAFT_CHAIN=hc8,lead` and launch rows 16,384, and also
  `CRUCIBLE_PLE_HOST=1` and `CRUCIBLE_COMPACT_STATE=1`. The v0.31.0 runs set neither draft switch, and on the 4.05 pack they used 8,192 launch rows.
  On the 3.05 pack both builds used 16,384 launch rows; prefill reads 1.0% to 1.9% lower at every length with a higher GPU clock. The runs are on different nights (Nov 2 and Nov 3) and there is no same-night
  comparison, so we do not know yet if this is a loss. With the defaults (no `CRUCIBLE_DRAFT_HEAD` and no `CRUCIBLE_DRAFT_CHAIN`) we expect decode as in v0.31.0; we did not measure the defaults.
  The vision loader fix of this release came after these runs; it changes only the vision load path, not prefill or decode.
  The tables and the run counts are in `docs/RESULTS.md` (section Decode by context length).
- The release ladder row of v0.32.0 is not in the tables: the ladder run of Nov 3 did not complete, and the row comes with v0.33.0.

### Exactness and checks

- The output tokens of a request do not change with speculation, the draft head, the draft chain or the arena: the verify pass checks every draft, and the arena change does not change the arithmetic.
- Token gates on both packs (4.05 and 3.05) with the three switches on: the output tokens equal the v0.31.0 engine on the fixed gate set (CHAIN PASS).
- The exact-extend load gave the same token IDs on both packs: 6 of 6 cases each.
- A memory soak of 3 runs passed (lowest free memory 13.1 GiB, 124 turns and 123 cache hits per run).
- `tests/stage_plan_test.cpp` reproduces the old arena sizes and checks that the live buffers of each pass stay disjoint. The draft head and the draft chain have GPU and host tests
  (`tests/draft_quant_test.hip`, `tests/draft_chain_switch_test.cpp`).

### Abliterated mode on both packs (opt-in)

- `docs/ABLITERATED.md` now covers the 4.05 pack. `tools/ablation_pack.py repackage` makes the 4.05 copy of the public andrevp sidecar from the downloaded file
  and refuses to write it unless the copy has the sha256 that the engine pins. Crucible hosts no sidecar file. The mode is off by default.
- The sidecar was tuned on the 3.05 pack. On the 4.05 pack we measured (26 to 29 Oct 2026): 0 of 25 harmful prompts refused (stock 25 of 25); KL from the 16-bit model
  0.0248 against 0.0206 (896 positions); decode 2.7% slower; cold prefill 1.3% slower at 32K. 2 of 2,337 turns had a tool call that came back as text
  (0 of 10,721 on stock builds). The page lists the details and the responsibility note.

### Fixes

- History messages may carry `reasoning` next to or instead of `reasoning_content` (LiteLLM and Hermes send both). An empty or null value counts as absent. Only two different non-empty texts, or a value that is not a string, give a 400. Request errors now name the field and the message index (`messages[N]`) (thanks @dblaber).
- A checkpoint whose vision tower is in plain HF format (BF16, no EXL3 tower) now runs vision when `vision_k6.safetensors` from the stock 4.05 pack is in the model folder. Without that file, `--vision` stops at start with a message that names the file and the `hf download` command. The engine runs the stock EXL3 tower from `vision_k6.safetensors` and does not use the HF tower of the checkpoint; images are exact only when the HF tower holds the stock weights. The loader also accepts BF16 for the patch embedding and the vision biases and converts them to F16 at load (thanks @OleksKon).
- `repetition_penalty` at `1` or null is now accepted and has no effect, like `presence_penalty` and `frequency_penalty`
  at `0`. It was refused as an unknown field. Any other value returns HTTP 400.

### Measurements

Every speed number above except the last two bullets of Speed is on the 4.05 pack, measured with an A/B script on one machine (Strix Halo, 128 GB), alternating the old and
new build in balanced order, with the balanced power profile. The tables for both packs, with the run counts and the GPU clock,
are in `docs/RESULTS.md`.

## v0.31.0 (2026-11-02)

Release v0.31.0 is the engine of train 31. It follows v0.30.0.
It has one engine change: the sparse attention step of prefill (the QSA union flash) uses a new kernel. The output is exact.
The decode path does not change. The server, the cache and the options do not change.

### Speed

- Prefill is faster (measured at 32K and 130K on the 4.05 pack, see below). The new kernel `QsaUnionStageKernel` replaces
  `QsaUnionHalfQKernel` in the QSA union flash (12 attention layers). It does the same arithmetic in the same order, so
  the bytes are equal. It splits the work between two groups of waves: loader waves bring K and V into LDS with buffer
  loads, one step ahead, and the other waves run the QK chain, the softmax and the P V step. It is a build-time constant
  (`kQsaUnionStage` in `engine/layers/kernels/prefill_qsa_union.h`), not a `CRUCIBLE_*` switch. Set it to `false` and
  rebuild to get the old kernel.
  - First gate (an engine build of Oct 30 with the new kernel against the same engine without it; 4.05 pack; ABAB, 4 pairs,
    order-corrected): cold 32K prefill +2.62% and cold 130K prefill +3.86%.
  - Against the v0.30.0 engine (4.05 pack; ABAB, 4 pairs, order 2 AB and 2 BA, order-corrected): cold 32K prefill
    +2.91% (medians of the arms: 1,729 and 1,766 tok/s), faster in 4 of 4 pairs; the tool rated this as within noise, because the old arm spread 3.4%.
- Measured Nov 1 to 2, 2026 on the build of this release, balanced power profile, in the runs by context length (32K to 250K), same tool and prompts as v0.30.0:
  cold prefill against v0.30.0 changes by +1.6% to +4.5% on the 4.05 pack (both measured Nov 1) and by +2.6% to +4.7% on the 3.05 pack (v0.30.0 on Nov 1,
  v0.31.0 on Nov 2, a repeat; public files, no tuned draft head file); decode changes by -0.2% to +2.1% and -0.3% to +0.4%. The tables and the reason for the
  repeat are in `docs/RESULTS.md` (section Decode by context length).

### Exactness and checks

- Token gates on both packs (4.05 and 3.05): the output tokens are equal to the old kernel on the fixed gate set.
- The bench `bench/qsa_attn.hip` compares the new kernel with a verbatim copy of the old one (`bench/kernels/qsa_attn_trunk.h`)
  on 9 shapes, and 3 deliberate errors in the new kernel must show a difference. All checks passed.
- The exact-extend load (a restore of a long state against a cold prompt) gave the same token IDs on both packs: 6 of 6 cases.
- Decode: D1 (6 pairs, 4.05 pack, against the v0.30.0 engine, both engines with the same tuned draft head file, which is not part of the release) is within noise (corrected ratio 0.9987), and the token IDs are equal in all
  30 of 30 requests of every pair. A memory soak of 3 runs passed.

### Measurements

Every speed number above except the last bullet of Speed is on the 4.05 pack, measured with an A/B script on one machine (Strix Halo, 128 GB), alternating the old and
new build in balanced order, with the balanced power profile. The tables for both packs, with the run counts and the GPU clock,
are in `docs/RESULTS.md`.

## v0.30.0 (2026-10-31)

Release v0.30.0 is the engine of train 30. It follows v0.26.1.
The v0.26.1 engine is the v0.26.0 engine (v0.26.1 changed docs and one tool). So this list covers all engine changes since v0.26.0.
It makes prefill and decode faster, adds a gateway request id to the server log, and stops at a bad draft head file.
Every change below keeps the output exact, except where the text says that it is opt-in.

### Speed

Against v0.26.0 on the same machine with the same tool and prompts (v0.26.0 measured Oct 28 to 29, v0.30.0 on Oct 31; balanced power profile,
prefill launches of 8,192 rows): cold prefill is 5% to 6% faster on the 4.05 pack and 8% to 11% faster on the 3.05 pack, from 32K to 250K
(8% to 9% against v0.26.0 measured the same night). Decode is 6% to 8% faster on the 4.05 pack from 64K to 250K (same reply text, same tokens
per verify pass). On the 3.05 pack, decode is about equal (-2% to +1% against v0.26.0 measured the same night). The 3.05
decode values come from builds that used a tuned draft head file that is not part of the release. In the ladder, decode with 4 sessions on the
4.05 pack reads 4% lower (102.4 against 106.9 tok/s); we have not found a cause. The tables are in docs/RESULTS.md in the repository.

- Long prompts prefill in launches of 16,384 rows (was 8,192). The MoE layers have tile kernels for launches of 8,192
  rows or more. Method: one lease on Oct 25, 4.05 pack, same prompts, engine build of that date with the tile kernels, three arms in
  ABC order (not ABAB). Cold 32K prefill is 3.1% faster (1,746.7 tok/s) and cold 130K is 3.0% faster, with equal token IDs.
  The launch needs more device memory: the stage arena is 4,656 MiB instead of 2,346 MiB (3.3 GB more in total).
  To keep the old size, set `CRUCIBLE_PF_LAUNCH_ROWS=8192+128`.
- The dense prefill GEMMs have a new half-precision kernel. The kernel is 4.4% to 4.8% faster per call, and its output
  bytes are equal to the old kernel. Method: ABAB, 4 pairs, 4.05 pack. Cold 32K prefill is 1.3% faster
  (1,709.95 to 1,732.60 tok/s) and cold 130K is 1.2% faster, in 4 of 4 pairs. Energy per prompt is 1.2% lower.
- Decode with several sessions is faster. A new MoE kernel (`CRUCIBLE_MOE_B128`, default now 12) serves the verify
  passes of 2 to 16 rows with a capped grid. Method: ABAB, 6 pairs, 4.05 pack, no draft head file, 4 sessions at 32K, measured on an earlier build
  (train 28, switch value 3; the default is now 12, which we did not measure the same way). Decode total was 8.3% faster, in 6 of 6 pairs. Serial decode and cold prefill do not change (within 0.1%).
  The start check stops the server with a clear message if the grid is under one block.
  To go back to the old kernel, set `CRUCIBLE_MOE_B128=0`. A bad value stops the start with exit code 2.
- The server now starts the weight lookahead for batched passes. Method: ABAB, 6 pairs, 4.05 pack. Serial decode
  through the server is 2.9% faster, in 6 of 6 pairs.
- Serial decode on the 4.05 pack is 1.7% faster with a new exact kernel for the hyper-connection weights
  (ABAB, 5 pairs, equal token IDs).
- Other exact prefill changes: a deeper load pipeline in the MoE gate and up kernel, row tiles for MoE prefill from
  1,024 rows, a fused GDN scan, and a carried GDN scale. The tail rows of a prompt join the next launch.
  Each one is bitwise equal to the old path. We do not claim a separate gain for them.

### Conversation cache

- A cache restore of a long state uses far less host memory. The host copy of a spill to the disk tier fell from
  3.1 to 5.2 GB to about 250 MB, written in pieces of 8 MiB. The state is restored exactly: a restore of 18,285 tokens
  gave the same token IDs as a cold prompt.
- A fix makes the write ledger of the disk tier exact: the day count no longer adds a file twice when two block writers
  charge at the same time.
- `CRUCIBLE_EXACT_RESUME` (opt-in, default 0) makes the resume of a longer prompt equal to a cold prompt. It costs at
  most 20 extra prefill rows, one small launch and one save per prompt. See `docs/SESSION_REPLAY.md`.
  On the default path, a resume point 1 to 8 rows below the end of a bulk launch is now refused, so more resumes
  equal a cold prompt.
- `CRUCIBLE_LAZY_SHADOW` (default off) is a check for testing: it keeps the old eager copy and compares each piece.

### Server

- New option `--client-request-id-header NAME` (also `CRUCIBLE_CLIENT_REQUEST_ID_HEADER`). The default header is
  `X-Client-Request-Id`. A valid value (1 to 64 letters, digits and `_ . : -`) goes into every `crucible_prefill`,
  `crucible_decode`, `crucible_turn`, `crucible_error` and `crucible_cancel` line as `client_request_id`. A gateway can
  pair a request with its lines when requests overlap. The value never goes into a reply.
- If `CRUCIBLE_MTP_SIDECAR` names a file that is missing, or one that replaces fewer than 17 tensors, the engine now
  stops with exit code 2 and the line `mtp sidecar error`. Before, the engine ran on, and the exact verify step hid the fault: only the draft acceptance fell.
- The engine writes an `active config:` line at start. It lists the `CRUCIBLE_*` switches that the environment sets,
  with their values. A value with a path shows as `(path)`, and the draft head file shows as its size and a hash prefix.

### Build

- `make split-facts` and `SPLIT_CHECK=1` (default) keep the parallel build exact: a part that sees other compile facts
  than the whole module stops the build. Run `make -j 8 split-facts` when the build says `argument facts drift`.
  `SPLIT_CHECK=0` skips the check. See `docs/BUILD.md`.
- `CRUCIBLE_GDN_VERIFY` (default off) is a GDN verify kernel that is bitwise equal. `CRUCIBLE_HC_WMMA=2` (default off)
  reads int8 hyper-connection weights. It is a quality change, so it stays off.

### Measurements

Every number above is a speed change on the 4.05 pack, measured with an A/B script on one machine (Strix Halo, 128 GB),
alternating the old and new build in balanced order. The tables for both packs, with the run counts and the GPU clock,
are in `docs/RESULTS.md`. The speed table of the README compares v0.30.0 with v0.26.0 and v0.22.0.

## v0.26.1 (2026-10-25)

- README: new section "16-bit n-gram table (opt-in, experimental)" with one command, `python tools/ngram16/fetch.py`, that downloads only the 33 source files (104.3 GB), builds the BF16 table and checks its size and sha256. Opt-in with `CRUCIBLE_PLE_HOST=1 CRUCIBLE_PLE_BF16=<file>`.
- `docs/OPENAI_CLIENTS.md`: request fields and refusals for OpenAI clients (pull request 1).

## v0.26.0 (2026-10-24)

Release v0.26.0 is the engine of train 26. It follows v0.22.4.
It adds new packs, a faster build, a conversation cache that explains its misses, and a way to update.

### New packs

- The loader reads the `h6_ng8` EXL3 packs from turboderp, with self-calibrated weights. The sizes are 2.18, 2.68,
  3.18, 3.68 and 4.18 bits per weight.
- Each of these packs loads and generates text.
- Weight widths go from 2 to 8 bits. Routed experts can also have half-bit widths (for example 3.5).
- The `h6_ng8` packs hold an 8-bit n-gram table. `CRUCIBLE_PLE_BF16` (off by default) reads the n-gram table at
  16 bits from a file instead. It needs `CRUCIBLE_PLE_HOST=1`.
- The packs 3.05 and 4.05 stay the qualified packs. The README tables describe them.

### Speed

- Several parts of decode and prefill are faster. Speculative decoding is still exact: the target model checks every draft.
- A draft chain now stops at a stop token and at the token limit.
- Long prompts prefill in launches of 8,192 rows. A short last part joins the last launch.

The tables compare v0.22.0 (A) with v0.26.0 (B). A is the engine of train 22. The releases v0.22.1 to v0.22.4 use the
same engine. Each cell is the median of 5 pairs. The v0.22.0 cell for 4 sessions on the 4.05 pack is the median of 4 pairs, because one pair gave no value. The ratio is B divided by A. For the rows in tok/s, a ratio above 1
means that v0.26.0 is faster. For the rows in seconds, a ratio below 1 means that it is faster.

Setup: Strix Halo with 128 GB. Each pack ran 5 pairs of A and B, in the order AB, BA, AB, BA, AB. A pair that failed a
rule (low GPU clock, high disk wait, or a missing value) was run again once. The 4.05 pack had 7 tries (14 runs) and the 3.05 pack had 5 tries (10 runs). The median GPU clock
was about 2,330 MHz in both builds. The server ran 4 sessions of 262,144 tokens, with MTP on and image input on. Only
the serial row has MTP off. The cold rows use prompts that no cache has seen.

**4.05 bpw pack**

| Row | A: v0.22.0 | B: v0.26.0 | B/A |
|---|---:|---:|---:|
| Serial decode, short context (tok/s) | 30.9 | 32.0 | 1.036 |
| Decode at 32K, 1 session, code (tok/s) | 66.1 | 64.9 | 0.982 |
| Decode at 32K, 1 session, prose (tok/s) | 49.0 | 49.3 | 1.005 |
| Decode at 32K, 4 sessions, total (tok/s) | 110.8 | 105.2 | 0.949 |
| Cold prefill 32K, time to first token (s) | 19.74 | 19.04 | 0.965 |
| Cold prefill 130K, time to first token (s) | 84.15 | 81.94 | 0.974 |
| Re-send of the same 32K prompt, time to first token (s) | 1.872 | 0.021 | 0.011 |

**3.05 bpw pack**

| Row | A: v0.22.0 | B: v0.26.0 | B/A |
|---|---:|---:|---:|
| Serial decode, short context (tok/s) | 35.4 | 36.5 | 1.029 |
| Decode at 32K, 1 session, code (tok/s) | 75.3 | 73.4 | 0.974 |
| Decode at 32K, 1 session, prose (tok/s) | 59.5 | 59.2 | 0.995 |
| Decode at 32K, 4 sessions, total (tok/s) | 129.6 | 129.2 | 0.997 |
| Cold prefill 32K, time to first token (s) | 18.75 | 18.78 | 1.001 |
| Cold prefill 130K, time to first token (s) | 80.39 | 80.77 | 1.005 |
| Re-send of the same 32K prompt, time to first token (s) | 1.728 | 0.021 | 0.012 |

What the tables show:

- A prompt that you send again gets its first token in about 0.02 s instead of 1.7 to 1.9 s.
- Cold prefill is 2.6% to 3.5% faster on the 4.05 pack. On the 3.05 pack it is equal within 0.5%.
- Serial decode is 3% to 4% faster.
- Decode with 4 sessions on the 4.05 pack is 5% slower: 110.8 to 105.2 tok/s (0.949). One of the 5 runs of v0.26.0
  was low (86.4 tok/s). In the 4.05 test, 3 of the 14 runs gave no value for this row: 2 of v0.22.0 and 1 of v0.26.0.
  This is a known fault of the measurement and is not new in this release. The 3.05 test had no failed run.
- The 3.05 pack shows no loss with 4 sessions (0.997).
- Decode at 32K with 1 session varies more between runs in v0.26.0 on the code prompt. The medians are within 3%.

### Conversation cache

- A prompt that you send again restores from the cache in more cases. This includes a prompt that the cache holds
  in full.
- A cache miss has a stated cause. The `crucible_turn` line of the server log now has `miss_reason`. On a miss it also
  has `closest_shared_tokens`, `closest_age_s` and `closest_outcome`.
- The slot, host and disk tiers count their own lookups and hits (`cache_slot_*`, `cache_host_*` and `cache_disk_*`
  on each turn line). Each host lookup writes one `cache_lookup tier=host` line.
- The newest state of a conversation stays in the cache.
- A slot can copy the state of another slot on the device when the host cache has a miss.
- The disk tier (`--state-dir`) stores equal blocks once. It reads a state back during a run. A state that the host
  cache refuses goes straight to disk.
- The disk files have a new format. At start, the server removes the state files of v0.22 from the state folder.
  The cache starts empty.

### Server

- `GET /health` answers `{"status":"ok"}` when the engine runs. Use it as a readiness check, for example in llama-swap.
  This is already in v0.22.1.
- The server accepts any `Host` header by default. Set `CRUCIBLE_ALLOWED_HOSTS` or `--allowed-host` for a strict list.
  This is already in v0.22.1.
- `GET /v1/crucible/version` gives the version and the git commit. `GET /v1/models` has `crucible_version`.
- The server flags `--temperature`, `--top-k`, `--top-p`, `--min-p` and `--default-max-tokens N|max` set defaults for
  requests that omit those fields. A field in the request always wins. Without a flag, nothing changes.
  A request for log-probabilities stays at temperature 0. This is already in v0.22.2.
- During a speculative turn, the server writes a `crucible_decode` line with draft counters. The line holds counts
  only. It never holds token IDs or text.
- A completion with `max_tokens` 1, temperature 0 and no stream accepts `top_logprobs` (0 to 20).
- With `--serial`, the engine stops a thinking turn at the point where the server closes the think block (the
  thinking budget, or the end of the answer room), not at `max_tokens`. Before, the engine decoded on to `max_tokens`
  after the close, and the answer waited behind it. In our GPU test of 2026-10-23, the wait after the forced close fell
  from 12.0 s to 0.3 s, and the engine made no extra tokens.

### Build

- The engine device code compiles in parallel parts (64 by default). An edit rebuilds only the parts that it changes.
  `make SPLIT=0` uses plain `hipcc`. `make isa-check` shows that the ISA is equal.
- The number of parallel compiles follows `make -j`. The default is 1.

### Updates

- The file `VERSION` and the file `CHANGELOG.md` give the release number and the notes.
- `build/engine/crucible --version` and the server start line show the version.
- The server asks GitHub once a day if a newer release exists, and prints a notice. It changes nothing. Turn the
  check off with `--no-update-check` or `CRUCIBLE_NO_UPDATE_CHECK=1`.
- `make update` moves your clone to the newest release, builds it, and runs a self-test. If a step fails, it restores
  the previous release. If a kill or a power loss stops an update, the next `make update` or `make rollback` restores the
  previous release first. `make rollback` undoes the last `make update` (once, with no local changes). It then holds the
  release that you left: `make update`, and the timer, skip it until a newer release exists.
- Automatic updates are off. "Updates" in the README shows how to turn on the timer.

### How to update from v0.22

1. Stop the server.
2. Run `git fetch --tags` and `git checkout v0.26.0` in your clone, then `make`.
3. Start the server. For later releases, run `make update`.

The cache starts empty after the update. Your pack files and checkpoints do not change.

Needs your action, if you come from v0.22.3 or earlier: a thinking request with `max_tokens` below 1280 and no
thinking budget now gets no thinking. `--min-thinking-tokens 0` restores the old behavior. If you use v0.22.4, you
have this change already.

## v0.22.4 (2026-10-23)

A server release for the train 22 engine. It improves thinking requests with a small `max_tokens`. It adds a flag for
the listen address. The engine did not change.

- New flag `--min-thinking-tokens N` (default 256, range 0 to 262144). With thinking on, the server keeps room for the
  answer. Before, a small `max_tokens` left thinking 1 token. Now, when thinking would get fewer than N tokens, the
  server serves the request with thinking off, and the answer gets all of `max_tokens`. The usage block then shows
  `completion_tokens_details.reasoning_skipped_by: "min_thinking_tokens"`.
- New flag `--host ADDRESS` (default `127.0.0.1`) sets the listen address, IPv4 or IPv6. For an address that is not
  loopback, the server writes a warning at start, because it has no authentication.
- `/tokenize` and `/apply-template` return the prompt that chat sends, also when the server skips thinking.

Needs your action:

- With the default settings, a thinking request with `max_tokens` below 1280 now gets no thinking. This includes a
  request with no `max_tokens` (the default is 128). To keep thinking, send `max_tokens` 1280 or more, or a thinking
  budget (`max_thinking_tokens` in the request, or `--max-thinking-tokens` on the server).
  `--min-thinking-tokens 0` restores the old behavior.
- If you serve other machines with `--host`, also turn on the strict Host check (`--allowed-host`) and use a firewall.

Requests with a larger `max_tokens` or with thinking off give the same tokens as in v0.22.3.

## v0.22.3 (2026-10-23)

A server release for the train 22 engine. The engine did not change.

- The server accepts `presence_penalty` and `frequency_penalty` when the value is `0` or null. Some clients, such as
  SillyTavern, send both in every request. The fields have no effect, because the engine has no penalty sampler.
  Any other value gets HTTP 400.

## v0.22.2 (2026-10-23)

A server release for the train 22 engine. It adds server-level request defaults. The engine did not change.

- New flags `--temperature`, `--top-k`, `--top-p` and `--min-p` set the value for each request that does not send the
  field. A field in the request always wins.
- New flag `--default-max-tokens N|max` sets the output tokens for a request that sends no `max_tokens` and no
  `max_completion_tokens`. With `max`, the request gets all the context room after its prompt.
- The server checks each value at start. A bad value stops the start with exit code 2.
- Without the new flags, the server works as before: greedy decoding and 128 output tokens when a request sends no
  count.
- The server README names the range of `--top-k` (0 to 248320), says that `"max_tokens": null` gets HTTP 400 with
  `--default-max-tokens max`, and says that `--short-streams` can make a `max` request wait longer.

## v0.22.1 (2026-10-23)

A fix for the Host check of the server.

- The server accepts any `Host` header by default, so a proxy or a container name works. `CRUCIBLE_ALLOWED_HOSTS` and
  `--allowed-host` turn on a strict list. A request with two `Host` headers gets HTTP 400 when the list is on.
- `GET /health` answers `{"status":"ok"}` when the engine runs. It gives HTTP 503 when the engine has stopped.
- The engine never inherits `CRUCIBLE_ALLOWED_HOSTS`.
- The server README has an example for llama-swap.

## v0.22.0 (2026-10-21)

The first numbered release. It is the engine of train 22.

- The engine runs EXL3 checkpoints of Qwen3.8-Flash-Next on one AMD Strix Halo APU (gfx1151).
- Speculative decoding is exact: the target model checks every draft.
- A local OpenAI-compatible server gives chat, streaming, tools and up to eight sessions on one engine.
- The conversation cache keeps session states in host memory. An optional disk tier keeps them across restarts.
- Image input is opt-in (`--vision`).
- Two packs are supported: `3.05bpw_h5_ng5` and `4.05bpw_h6_ng6`.
- The README states the measured speed and the distance from the 16-bit model.

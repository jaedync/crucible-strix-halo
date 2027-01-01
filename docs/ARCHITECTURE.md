# Architecture

This page gives an overview of the Crucible source tree.
Each module has a charter: [engine/README.md](../engine/README.md) (plus `engine/*/README.md` and `engine/*/kernels/README.md`), [rust/README.md](../rust/README.md), [docs/SERVER.md](SERVER.md), and [tools/README.md](../tools/README.md). When a charter and this page disagree, the charter is authoritative.
The [forward specification](FLASHNEXT_FORWARD.md) gives the equations and shapes.
The [EXL3 specification](EXL3_FORMAT.md) gives storage and rounding rules.

Comments in `engine/` use *train* for one numbered integration in development history (for example, `train 23`).
See [docs/BENCHMARKS.md](BENCHMARKS.md) for the current sweep and [docs/RESULTS.md](RESULTS.md) for archived sweeps.

## Overview

Crucible is an inference engine for AMD Strix Halo (gfx1151).
It runs eight bundled model families: Qwen3.8-Flash-Next (EXL3 weight packs, exact speculative and batched decode),
Qwen4-35B-A3B (EXL3 and FP8 checkpoints; see [Qwen4 batch exactness](QWEN4.md#batch-exactness)),
GLM-5.3-Flash ([GLM-5.3-Flash](GLM5.md)), Inkling 2 Mini ([Inkling 2 Mini](models/inkling2.md)),
DeepSeek-V4.1-Flash ([DeepSeek-V4.1-Flash design](DEEPSEEK_V41_DESIGN.md)),
NemoChonk-Nano-95B-A7B ([NemoChonk Nano design](NEMOCHONK_DESIGN.md)),
Muse-Glimmer-1.5-30B ([Muse-Glimmer-1.5-30B](models/muse-glimmer.md)), and
Hy4.1-flash ([Hy4.1 Flash design](HY4_FLASH_DESIGN.md)).
It has two parts:

- The engine plugins: C++20 and HIP shared libraries (`libcrucible_flashnext.so`, `libcrucible_qwen4.so`, `libcrucible_glm5next.so`, `libcrucible_inkling2.so`, `libcrucible_deepseekv41.so`, `libcrucible_nemochonk.so`, `libcrucible_muse_glimmer.so`, and `libcrucible_hy4flash.so`) loaded in-process through `crucible_plugin_v1`.
- The unified binary: a zero-Python Rust binary (`rust/crucible-server`, `crucible serve`) speaking the OpenAI Chat Completions, Responses, and Anthropic Messages APIs on `127.0.0.1`.

The request path, from HTTP to the kernels and back:

1. A client sends a chat request to `build/crucible serve` (`rust/crucible-server`) on `127.0.0.1`.
   A reverse proxy in front of the server is optional.
   API key authentication (`--api-key-file`, created with `./crucible api-key`) is optional on loopback and private binds.
   Public and wildcard binds require a key via `Authorization: Bearer` or `x-api-key`.
   In a container (`/.dockerenv` or `/run/.containerenv`), setting `CRUCIBLE_CONTAINER_OPEN_BIND=1` allows `--host 0.0.0.0` or `::` without a key (`rust/crucible-server/src/cli/api_key.rs`).
   When active, authentication applies to all routes except `GET /health`.
2. `rust/crucible-server/src/` (`api.rs`, `messages_api.rs`, `responses_api.rs`) checks the request. `rust/crucible-chat` renders the chat template,
   tokenizes the prompt, and prepares tool requests. `rust/crucible-server/src/vision/` encodes image inputs.
3. The Rust scheduler (`rust/crucible-server/src/sched/`) queues the request on the batched backend (the default,
   `--streams N`) or serial backend (`--serial`).
4. The backend writes JSON lines into the in-process engine plugin (`libcrucible_<family>.so`
   via `crucible_plugin_v1`) or an explicit `--engine` subprocess (`crucible serve CKPT`).
5. In-process plugins enter `crucible_serve_start` (`engine/ffi/engine_ffi.hip` for `flashnext` and `qwen4`, or per-family backends under `engine/ffi/`). Subprocess runs enter `main` (`engine/cli/gen_cli.h`), which starts `BatchedServe` or `Serve` (`engine/serve/`).
6. The serve loop calls the runtime: prefill, decode, MTP drafts, verification, and sampling.
7. The runtime calls layer operators and EXL3 or family linear ops. They launch the HIP kernels.
8. Verified token IDs return as JSON lines. Only verification commits a token. A draft never does.
9. The server decodes the IDs, parses tool calls, and sends the answer to the client (with SSE when streaming).

The server never runs a tool call. It only parses and validates it.
For `flashnext` and `qwen4`, `engine/engine.hip` compiles class `Engine` together with its `runtime/`, `serve/`, and `cli/` headers.
The other six families compile separate C++ and HIP translation units under `engine/model/` and `engine/ffi/`, with no `engine.hip` include (see [engine/README.md](../engine/README.md)).
`make` builds `build/engine/crucible`, `make qwen4-engine` builds `build/engine/crucible-qwen4`, and `make build/lib/libcrucible_<family>.so` builds a per-family plugin.
CMake and Ninja build each target in its own folder.
Standalone Qwen4 binaries use `-DQWEN4_MODEL_TARGET=ON`, while opt-in `crucible_plugin_qwen4` and `crucible_kld_qwen4` targets exist only under `-DQWEN4_MODEL_TARGET=OFF` (see [docs/QWEN4.md](QWEN4.md) and [Build and test](BUILD.md)).

## Layer diagram

An include goes down only. A module can include its own rank or a lower rank.

```text
rank  module                   holds
----  -----------------------  ------------------------------------------
  8   bench/kernels            bench-only kernel headers (engine never includes)
  7   engine/engine.hip + ffi  shared flashnext/qwen4 TU; C ABI and plugin_v1 backends
  6   cli                      gen, gen --jobs, batch mode, pfbench, main
  5   serve                    JSON-line serve (serial and batched), caches
  4   runtime                  Engine parts, decode, drafts, sampling, caches
  3   model/<family>           family geometry, weights, kernels, and state layout
                               (flashnext, deepseekv41, glm5next, hy4flash,
                                inkling2, muse_glimmer, nemochonk + kernels)
  2   layers + layers/kernels  GDN, QSA, HC, MoE route, PLE operators
  1   exl3 + exl3/kernels      EXL3 format: linear op, plans, decode kernels
      runtime/device           standalone HIP confidence reduction and row ABI
  0   gfx1151                  device helpers, WMMA, sync, pinned memory

leaves (13 headers in tools/layout.py; any module may include them; standard library only):
  engine/model/flashnext/geometry.h     engine/model/inkling2/geometry.h
  engine/model/muse_glimmer/geometry.h  engine/model/hy4flash/geometry.h
  engine/model/glm5next/geometry.h      engine/model/deepseekv41/geometry.h
  engine/switches.h                     engine/runtime/sha256.h
  engine/runtime/fatal.h                engine/runtime/meminfo.h
  engine/runtime/dflash_tree.h          engine/runtime/dflash_accept.h
  engine/runtime/pass_wait.h

kernels (layers/kernels, exl3/kernels, model/nemochonk/kernels): include only
kernel headers, gfx1151, and the leaves. Never host engine code.
```

The Rust server and Python tooling are outside the engine ranks:

```text
client -> rust/crucible-server (api, crucible-chat, vision, sched)
       -> crucible_plugin_v1 / JSON lines -> engine plugin or binary (serve) -> the ranked modules above
tools/ (gates, layout rules, measurement tools)
```

## Code ownership

`tools/layout_map.tsv` gives each engine and kernel file one module and one path.
`tools/layout.py` holds the ranks and the include rules.
`tests/test_layering.py` checks the ownership, the include direction and this table.
Each module has one row in the table.

| Directory | Module | Rank | Charter | Responsibility |
|---|---|---:|---|---|
| `engine/gfx1151/` | gfx1151 | 0 | [engine/gfx1151/README.md](../engine/gfx1151/README.md) | Device helpers, WMMA, sync, pinned memory |
| `engine/exl3/` | exl3 | 1 | [engine/exl3/README.md](../engine/exl3/README.md) | EXL3 linear op, plans, load support |
| `engine/exl3/kernels/` | exl3/kernels | 1 | [engine/exl3/kernels/README.md](../engine/exl3/kernels/README.md) | EXL3 GEMV and GEMM device code |
| `engine/runtime/` | runtime/device | 1 | [engine/runtime/README.md](../engine/runtime/README.md) | Shared HIP confidence reduction and row format |
| `engine/layers/` | layers | 2 | [engine/layers/README.md](../engine/layers/README.md) | GDN, QSA, HC, MoE route, PLE operators |
| `engine/layers/kernels/` | layers/kernels | 2 | [engine/layers/kernels/README.md](../engine/layers/kernels/README.md) | Prefill GDN, QSA, HC, MoE, vision device code |
| `engine/model/flashnext/` | model/flashnext | 3 | [engine/model/flashnext/README.md](../engine/model/flashnext/README.md) | Config, weights, tensor names, state layout |
| `engine/model/hy4flash/` | model/hy4flash | 3 | [engine/model/hy4flash/README.md](../engine/model/hy4flash/README.md) | [Hy4.1 Flash](HY4_FLASH_DESIGN.md) pack inspection, streamed Engram, CPU oracle and HIP parity kernels |
| `engine/model/inkling2/` | model/inkling2 | 3 | [engine/model/inkling2/README.md](../engine/model/inkling2/README.md) | Inkling 2 Mini geometry, pack validation, CPU oracle, state layout |
| `engine/model/kimi_k3/` | model/kimi_k3 | 3 | [engine/model/kimi_k3/README.md](../engine/model/kimi_k3/README.md) | Kimi K3 and K3.1 geometry, tensor inventory, byte planner and CPU reference; host only, with no plugin |
| `engine/model/muse_glimmer/` | model/muse_glimmer | 3 | [engine/model/muse_glimmer/README.md](../engine/model/muse_glimmer/README.md) | Meta Muse-Glimmer-1.5-30B geometry, EXL3/dense CPU oracle, Wave32 HIP kernels, and DFlash 2 drafter |
| `engine/model/glm5next/` | model/glm5next | 3 | [engine/model/glm5next/README.md](../engine/model/glm5next/README.md) | GLM-5.3-Flash geometry, config validation, 128 GB UMA planner, CPU text and vision reference |
| `engine/model/deepseekv41/` | model/deepseekv41 | 3 | [engine/model/deepseekv41/README.md](../engine/model/deepseekv41/README.md) | DeepSeek-V4.1-Flash geometry, config validation, 128 GiB UMA planner, SSD Engram reader, CPU reference, and Wave32 HIP kernels |
| `engine/model/nemochonk/` | model/nemochonk | 3 | [engine/model/nemochonk/README.md](../engine/model/nemochonk/README.md) | Nano Preview checkpoint, text model, MTP, CPU reference and HIP kernels |
| `engine/model/nemochonk/kernels/` | model/nemochonk/kernels | 3 | [engine/model/nemochonk/kernels/README.md](../engine/model/nemochonk/kernels/README.md) | Wave32 gfx1151 MXFP4, MXFP8, Huffman-in-LDS, WMMA prefill, GDP, and DSA kernels |
| `engine/runtime/` | runtime | 4 | [engine/runtime/README.md](../engine/runtime/README.md) | `Engine` parts, decode, sampling, drafts, caches |
| `engine/serve/` | serve | 5 | [engine/serve/README.md](../engine/serve/README.md) | Serve protocols and batched sessions |
| `engine/cli/` | cli | 6 | [engine/cli/README.md](../engine/cli/README.md) | `gen` and bench modes |
| `engine/` | engine | 7 | [engine/README.md](../engine/README.md) | `engine.hip`, shared translation unit for `flashnext` and `qwen4` |
| `engine/ffi/` | ffi | 7 | [engine/ffi/README.md](../engine/ffi/README.md) | Engine C ABI, `crucible_plugin_v1` per-family backends, and CPU fake |
| `bench/kernels/` | bench | 8 | [bench/README.md](../bench/README.md) | Bench-only kernel headers; engine code never includes them |

The include check has a baseline of known violations (`BASELINE` in `tests/test_layering.py`).
The baseline can only become smaller. A new violation fails the test.
A fixed violation fails the test until you remove its entry.

`engine.hip` compiles `flashnext` and `qwen4` through shared header includes, so an included header can reference a name of a higher module without an `#include`.
The symbol check (`tools/layout_symbols.py`, `SYMBOL_BASELINE` in `tests/test_layering.py`) reads the
top-level names that each file defines and uses. It fails when a module uses a name that only a higher module
defines. To fix a new hit, move the definition down.

## Modules

### gfx1151 (rank 0)

Wave32 device helpers, host memory helpers, and shared gfx1151 primitives: block sums, WMMA, barriers, LDS handoff, UMA rings, pinned memory, and family-neutral format primitives (`exl3_k4_ring_gemm.cuh`, `huffman_bf16_gemv.cuh`).
This module has no model-family knowledge and includes no model headers. Every helper keeps its arithmetic order for bitwise output. `gfx1151` has `s_barrier` only.

### exl3 and exl3/kernels (rank 1)

The EXL3 format. `exl3.h` holds the linear operation `Lin`: the input transform, the multi-matrix matvec
and the output transform. The kernel headers hold the trellis extraction, the codebook decode, the ordered
GEMV and the WMMA prefill GEMM bodies.

- The codebook decode is exact and stays inside the GEMV and GEMM inner loops.
- The input scale comes before the 128-element Hadamard transform. The output scale comes after the
  output transform.
- Each output element keeps one contraction order for all row counts.

### layers and layers/kernels (rank 2)

The operators of the forward pass that are not EXL3 linear operations: norms, Gated DeltaNet (GDN),
the sparse attention (QSA), the hyper-connections (HC), the MoE route and the per-layer embedding (PLE).

- Row r of a multi-row call gives the bits of the one-row call for row r.
- The fp32 GDN state is part of the exactness contract.
- The forward loops are in `engine.hip` and `runtime/`, not here.

### model/flashnext (rank 3)

The `flashnext` and `qwen4` model definitions: named geometry (`geometry.h`), weights and tensor names (`model.h`), state layout, and prefill row schedules.
Geometry values are named constants with no dynamic shapes on hot paths, and loaders validate tensor metadata before use.
Each standalone family (`deepseekv41`, `glm5next`, `hy4flash`, `inkling2`, `muse_glimmer`, and `nemochonk`) keeps its own rank-3 module under `engine/model/` (see the ownership table above).

### runtime (rank 4)

The parts of class `Engine` and their rules: decode, verification, sampling, drafts, prefill scheduling,
batch contracts and state caches.

- On Flash-Next, the output of a request depends only on the request. Batches, the load and the speculation depth do
  not change it. Session replay is the exception: see [session replay](SESSION_REPLAY.md). On `crucible-qwen4`, see the
  batch exactness note under [Exactness rules](#exactness-rules).

### serve (rank 5)

The JSON-line protocol between the Rust server (`crucible serve`) and the engine (`crucible_plugin_v1` in-process or `--engine` subprocess).
`BatchedServe` (`batched_serve.h`) is the default. `Serve` (`serve.h`) is the serial stack.
All request checks run before a state reset or device work. Stdout carries protocol messages only.

### cli (rank 6)

The command line modes: `gen`, `gen --jobs`, the greedy multi-stream mode and `pfbench`.
The CLI parses and checks every option before the model allocates device memory.
A CLI mode adds no forward path. It calls the runtime.

### engine and ffi (rank 7)

`engine/engine.hip` defines class `Engine` for `flashnext` and `qwen4` and includes the shared lower modules.
The six standalone families build separate translation units inside `engine/model/` and `engine/ffi/` without including `engine.hip`.
`engine/ffi/` holds the C ABI (`crucible_c_api.h`), the single-symbol plugin entry (`crucible_plugin_v1`), per-family plugin bridges, and the CPU fake backend.

### bench (rank 8)

Bench-only kernel variants in `bench/kernels/`. Engine code never includes them.

### crucible-server (Rust)

The zero-Python local HTTP API (`rust/crucible-server`), chat templates and tokenization (`rust/crucible-chat`), and engine FFI/plugin loader (`rust/crucible-ffi`).
The server binds to `127.0.0.1` by default (`--host` selects another address and prints a warning). It passes only the allowed switches to the engine
(`ENGINE_KEEP_SWITCHES` in `rust/crucible-server/src/sched/backend.rs`). See the [server guide](SERVER.md).

## Serving

Both stacks use the same HTTP frontend, the same template and the same JSON-line protocol.

| Stack | Select | Rust server | Engine | State |
|---|---|---|---|---|
| Batched (default) | no flag, or `--streams N` (1 to 16) | `rust/crucible-server/src/sched/` | `BatchedServe` | Up to N sessions in one engine |
| Serial | `--serial` | `rust/crucible-server/src/sched/backend.rs` | `Serve` | One request at a time |

In the batched stack:

- One worker selects the prompt chunks and the packed decode steps.
- The scheduler gives the first token first priority: the shortest remaining prefill goes first, with aging.
- Packed verification checks the drafts of several sessions in one pass (up to 32 rows; `CRUCIBLE_PACKED_ROWS` accepts 8 to 32).
  Automatic `PackedPassRowCap` scaling sets `16` rows at `C=2..3` on Flash-Next, and `8` rows (`C=2`) or `24` rows (`C=3`) on Qwen4.
  From `4` active decoders, automatic scaling reaches up to `32` rows.
- At one stream, the output is equal to the serial output.

## Caches

- The conversation cache (`engine/serve/batch_conversation_cache.h`, `--conversation-cache-mib N`) keeps prompt
  snapshots in host memory. A later turn that repeats an earlier prompt starts from the snapshot.
- The disk tier (`engine/serve/batch_state_disk.h`, `--state-dir`) keeps the states that the memory cache removes.
- Session replay and slot resume use the decode-time state of a finished turn.
  See [session replay](SESSION_REPLAY.md).

A cache hit on a snapshot or a block entry gives the same bits as a miss. Session replay is the accepted
exception, which the [session replay](SESSION_REPLAY.md) guide describes. A turn that resumes from the answer of an
earlier turn keeps the rows that the decode path wrote for that answer, so the state of that turn is not a cold state.
A later restore of that state, from a slot checkpoint or a session tail, is not bitwise equal to a cold prefill of the
same tokens. A request that repeats a whole prompt at a saved end point runs no prompt row: it gives the bits of the run
that saved the checkpoint, not the bits of a cold prefill. `CRUCIBLE_EXACT` and `CRUCIBLE_EXACT_RESUME` do not change
this. A request with `cache_control: "bypass"` always runs a cold prefill.

An append to a held slot (`batch-v1`, see [the server guide](SERVER.md#held-requests-and-append)) also continues from the
rows that the decode path wrote. It gives the bits that a slot resume at the same token gives.
After a thought with an expert route (`think_moe_top_k`), the held rows keep that route and the answer runs with the native one.
Flash-Next and Qwen4 then keep the later pages of the slot private, because the KV pool files them under the thought's tenant.
With `CRUCIBLE_EXACT=1`, Flash-Next and Qwen4 do not report `append`, so the server starts a new job there and keeps the
bits of a cold prefill. Mistral 5 Nano reports it in both modes, because its exact decode rows have the bits of its prefill.

A fork (`batch-v1`, see [the server guide](SERVER.md#forks)) copies a slot at the end of its prompt, before its first decode step.
The copy shares the full KV pages by reference (`KvPagePool::ForkSequence`) and gets its own partial page (`MakeTailPrivate`), so neither slot
writes a page that the other one reads. The engine copies the recurrent state and the last prompt logits between the slots on the device.
All rows come from the prefill of the source, so a copy gives the bits of a cold request with the same seed. The scheduler
(`rust/crucible-server/src/sched/fork.rs`) keeps the other choices beside the queue until the first one has its first token. They hold no slot
and no pages there, so requests with several choices cannot block each other.

## Speculative decoding

The draft source is the MTP head of the checkpoint. An n-gram lookup can add drafts.

- The target model verifies every draft. A rejected suffix never becomes committed state.
- On Flash-Next, greedy IDs do not change with the speculation depth.
- On Flash-Next, a sampled request uses its own random stream (a keyed sampling law). A seeded request gives the same IDs
  at each speculation depth and in a packed batch pass.

On Flash-Next, the acceptance rate changes the speed and does not change the output. On Qwen4-35B-A3B (`v0.42.9`
release binary), greedy batched serving matched 32 of 32 requests at 1, 4, and 8 sessions (`--spec 0` and default
speculation) on FP8, `4.08 bpw`, and `5.05 bpw`, and seeded sampled requests with default speculation matched at 4 vs 1
sessions on FP8 and `4.08 bpw` (32 of 32). Verify spans of 9 to 16 rows give the bits of an 8-row span on EXL3
`4.08 bpw` (see [Qwen4 batch exactness](QWEN4.md#batch-exactness)).

## Exactness rules

The default build keeps these rules:

- The prompt chunk schedule is a fixed function of the request. The load and other sessions never change it.
- On Flash-Next, packed decode rows give the same bits as one row (B=1..8 batching gate).
  Prefill rows (WMMA) and decode rows (VALU) of different requests never share a pass.
  Compare a batch stream only with a single run that uses the same prefill mode (`gen --chunk 8` or `--prefill 0`),
  because bulk GEMM prefill bits differ by design.
  On `crucible-qwen4` (verified on `v0.42.9` and `v0.42.10` release binaries): greedy batched server checks matched `32/32` requests at 1, 4, and 8 sessions (`--spec 0` and default speculation) on `FP8`, `4.08 bpw`, and `5.05 bpw`, and `32/32` at 1 and 4 sessions on Turboderp `3.17 bpw` and `2.17 bpw`.
  Layer dumps from `gen --batch-list` (`B = 1..8`) matched single-stream `gen --chunk 8 --prefill 0` bit for bit (39 of 39 streams) on `FP8`, `5.05 bpw`, `4.08 bpw`, and abliterated `5.05 bpw`.
  Seeded sampled speculation (4 vs 1 sessions, 32 of 32 on `FP8` and `4.08 bpw`) and `16K` long-context batching (4 streams on `5.05 bpw`) also matched.
  Run `tools/qwen4_batch_gate.py` (`Q4BATCH PASS`) for the fail-closed Qwen4 batch exactness gate. See [Qwen4 batch exactness](QWEN4.md#batch-exactness).
- A cache hit on a snapshot or a block entry gives the same bits as a miss. The block cache never uses generated
  decode rows as prompt rows. Session replay is the exception that the cache section names.

Numerics mode: some changes give a speed gain but are not bitwise equal to the reference path.
They are on by default. Set `CRUCIBLE_EXACT=1` to turn off all of them. The output is then bitwise equal
to the named baseline. A change of mode needs no rebuild. The engine reads the numerics switches only
through `engine/layers/numerics.h`.
A lossy change needs the approval of a maintainer. It must also pass the KL, top-1 and long-context checks
of the gate tool.

## Gates

`tools/gates.py` is the gate tool. Run `python3 tools/gates.py --help` for the options.

- Gate 1 compares all 49 residual files and the first output ID with a named baseline binary.
  It applies the same checks to cached baselines and repeat captures.
  When bitwise equality cannot apply, it compares with an fp64 oracle (`ref/oracle.py`) and the
  tables in `docs/oracle/`.
- Gate 2 compares the residual files and first output IDs for one-row and eight-row prompt chunks.
- Gate 3 compares the complete greedy serial (`--spec 0`) and speculative (`--spec 2`) outputs.
  Both runs must match the prompt residuals and first output ID for the same prefill path.

The CPU tests check parsers, state rules, sampling, templates, tool calls, codecs and the measurement
tools. They do not replace the GPU gates.

## Switches

`engine/switches.h` is the registry of the `CRUCIBLE_*` switches. It is the only reader of the environment.

- A name that is not in the registry stops the build.
- Each row gives the name, the kind, the default, the module and a note.
- `tests/test_switch_registry.py` and `tests/test_switch_lists.py` compare the registry with the engine
  reads and with the lists in `tools/gates.py`, `tools/batch_gate_report.py` and `rust/crucible-server/src/sched/backend.rs`.
- `SWITCH_CEILING` in `tests/test_switch_ratchet.py` is the number of switch names. It can only go down.
  A new switch needs the removal of an old one.

| Kind | Meaning |
|---|---|
| `kNumerics` | selects a path that is not bitwise; off when `CRUCIBLE_EXACT=1` |
| `kExactSpeed` | a bitwise speed option |
| `kLayout` | a bitwise memory or storage layout |
| `kDiagnostic` | prints, counts, captures or dumps; the output does not change |
| `kBuild` | a compile-time macro; the environment does not set it |
| `kProfile` | changes the model on purpose (an opt-in profile input) |

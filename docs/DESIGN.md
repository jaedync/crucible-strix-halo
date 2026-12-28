# Design Principles

Crucible is a local inference engine and server for AMD Strix Halo (`gfx1151`).
Every contributor and review checks changes against seven engineering rules.

## 1. Engine-Wide Policy Across All Eight Families

All eight bundled families share one user-facing policy (`flashnext`, `qwen4`, `nemochonk`, `glm5next`, `deepseekv41`, `inkling2`, `muse_glimmer`, and `hy4flash`).
Do not add per-family CLI flags, setup prompts, HTTP routes, or server defaults unless model architecture or hardware requires one.
When one family lacks a capability (such as vision input, live slot append, or `n > 1` slot forking), report it in the engine `ready` line.
Shared server code then handles fallback or explicit refusal in one place.

## 2. Zero Silent Fallback and Fail-Closed Boundaries

Every flag, sidecar, checkpoint, and request option does what the caller asks or fails with a clear error.

- Invalid CLI flags, missing files, damaged manifests, or unsupported modes exit with code `2` before loading weights (bad `--api-key-file` inputs exit `78`).
- Malformed safetensors headers, wrong tensor shapes, or mismatched SHA-256 digests fail load immediately.
- Unsupported HTTP request fields or out-of-range parameters return HTTP `400` with a clear message (except documented lenient fields in [OPENAI_CLIENTS.md](OPENAI_CLIENTS.md)).
- Never degrade quietly to a weaker mode, a different model behavior, or an unverified binary.

## 3. Lossless Quality and Exactness Contract

Speed changes must preserve model accuracy.

- Exact mode (`CRUCIBLE_EXACT=1`) matches serial autoregressive decode bit-for-bit across batching, chunking, speculation, and prompt-snapshot or block prefix-cache hits. Decode-time session replay is excluded (see [ARCHITECTURE.md#caches](ARCHITECTURE.md#caches) and [WHY_CRUCIBLE.md](WHY_CRUCIBLE.md)).
- Default fast paths measure bounded KL divergence against the reference and zero register spills (`tools/kernel_regs.py check-spills` and `compare --strict`).
- Speculative decoding (MTP, lookup, DFlash2) commits tokens only through target verification and keyed sampling.
- Stock weights and stock decode speed stay unchanged when optional addons (`-prime`, `--ablate`, `--dflash`, `--lora`, `CRUCIBLE_LOOP_ADAPTER`) are off.

## 4. Isolated Execution-Mode Prefix Caches

Prefix caches and disk spill pages never bleed across incompatible runtime or execution modes.
This isolates execution modes inside one server, not separate untrusted users (see [SECURITY.md#threat-model](../SECURITY.md#threat-model)).

- Startup `StateDiskIdentity` hashes the checkpoint SHA-256, state-changing engine switches, and state epoch (`engine/runtime/state_disk_types.h`, included by `engine/runtime/state_disk.h`).
- `engine/runtime/tenant.h` defines the 32-byte `StateTenant` key, `kLocalTenant`, and `ParseTenantHex`. Per-request tenant derivation hashes active addons (`--ablate`, loop passes, LoRA, steer) via `DeriveAddonTenant` (`engine/runtime/addon_pipeline.cc`), RoPE mode via `RopeTenant` (`engine/runtime/rope_policy.h`), and phase-routed expert settings (`-prime` / `think_moe_top_k`) via `PhaseTenant` (`engine/serve/phase_protocol.h`). Process-wide router bias (`CRUCIBLE_ROUTER_BIAS`) hashes into `StateDiskIdentity`.
- Mixed batches run stock and modified requests side by side without sharing incompatible cached states.
- `cache_control: "bypass"` and `"refresh"` never leak or borrow cached state. Only `"auto"` requests fork from a shared donor slot.

## 5. Single-Owner Unified Memory and Disk Caps

A 128 GB Strix Halo host shares memory across weights, KV pool, activations, and the OS.

- Zero-config auto-fit (`rust/crucible-server/src/cli/uma_fit.rs` with per-family formulas in `rust/crucible-server/src/cli/memory_fit.rs`) models weights, KV pool, prefill workspace, draft buffers, and host reserve before startup.
- Disk tiers (`--state-dir`) enforce `--state-disk-gib` per engine via `engine/runtime/state_siblings.h`. Each live engine holds `flock(LOCK_EX)` on its own identity folder and `.lock` file. The cap counts the engine's own files plus unheld sibling folders (pruning oldest unheld siblings first) and skips folders held by another live engine.
- Uninstalling or cleaning Crucible never deletes user-owned files outside Crucible's managed folders or external Hugging Face caches.

## 6. Clean Module Boundaries and Stable Plugin ABI

Engine families compile as isolated shared libraries (`libcrucible_<family>.so`) that export only `crucible_plugin_v1`.

- Shared runtime code lives in `engine/runtime/` and `engine/layers/`.
- Family code lives in `engine/model/<family>/` (`qwen4` shares `engine/model/flashnext/` under `QWEN4_MODEL_TARGET=ON`).
- `engine/ffi/` holds the shared C ABI (`crucible_c_api.cc`) and per-family plugin bridges.
- New runtime switches require justification and pass the switch ratchet (`tests/test_switch_ratchet.py`).
- Production file sizes, function lengths, Rust family checks outside `rust/crucible-server/src/cli/family.rs`, and `engine/ffi/` token clones pass the maintainability ratchet (`tests/test_maintainability_ratchet.py`). Run `python3 tools/maintainability_ratchet.py --report` to view current ceilings. Run `python3 tools/maintainability_ratchet.py --print-baselines` to print the current ceiling dictionaries, then copy tightened values into `tools/maintainability_ratchet.py`.
- Release binaries stay portable across supported Linux distributions (`tools/m3c_link_gate.sh` enforces maximum GLIBC, GLIBCXX, and CXXABI symbols).

## 7. Real-Silicon Verification Before Shipping

Compiling and passing unit tests are necessary, but they do not prove GPU or server correctness.

- Start every bug fix with a failing test or probe that reproduces the defect before the fix.
- Ship kernel changes only after paired A/B/B/A measurement on Radeon 8060S with `0` new spills and verified parity.
- Pass the adversarial break-it checks in [VERIFY.md](VERIFY.md) before review.

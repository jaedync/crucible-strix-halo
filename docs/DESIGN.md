# Design Principles

Crucible is a local inference engine and server for AMD Strix Halo (`gfx1151`).
Every contributor and review checks changes against seven product and engineering rules.

## 1. Engine-Wide Policy Across All Seven Families

User-facing policy is shared across all seven bundled families (`flashnext`, `qwen4`, `nemochonk`, `glm5next`, `deepseekv41`, `inkling2`, and `muse_glimmer`).
Do not add per-family CLI flags, setup prompts, HTTP routes, or server defaults unless a real model architecture or hardware constraint requires one.
When one family lacks a capability (such as vision input, live slot append, or slot forking), state the capability in the engine `ready` line and degrade or refuse explicitly in shared server code.

## 2. Zero Silent Fallback and Fail-Closed Boundaries

A flag, sidecar, checkpoint, or request option must do what the caller asked or fail with a clear error.

- Invalid CLI flags, missing files, damaged manifests, or unsupported modes exit with code `2` before loading weights.
- Malformed safetensors headers, wrong tensor shapes, or mismatched SHA-256 digests fail load immediately.
- Unsupported HTTP request fields or out-of-range parameters return HTTP `400` with an actionable message (except documented lenient OpenAI client fields in [OPENAI_CLIENTS.md](OPENAI_CLIENTS.md)).
- Never degrade quietly to a weaker mode, a different model behavior, or an unverified binary.

## 3. Lossless Quality and Exactness Contract

Speed changes must preserve model accuracy.

- Every engine maintains a deterministic exact mode (`CRUCIBLE_EXACT=1`) that matches serial autoregressive decode bit-for-bit across batching, chunking, speculation, and prefix-cache restore (see [ARCHITECTURE.md](ARCHITECTURE.md) and [WHY_CRUCIBLE.md](WHY_CRUCIBLE.md)).
- Default fast paths must measure bounded KL divergence against the reference and zero register spills (`tools/kernel_regs.py check-spills` and `compare --strict`).
- Speculative decoding (MTP, lookup, DFlash2) commits tokens only through target verification and keyed sampling.
- Stock weights and stock decode speed stay unchanged when optional addons (`-prime`, `--ablate`, `--dflash`, `--loop-adapter`) are off.

## 4. Isolated Prefix-Cache Tenants

Prefix cache entries and disk spill pages never bleed across incompatible execution modes.

- Every request computes a deterministic SHA-256 `StateTenant` from model identity, quantization/runtime switches, active addons (`--ablate`, `-prime`, router bias, loop passes), and cache format version.
- Mixed batches run stock and modified requests side by side without sharing incompatible cached states.
- `cache_control: "bypass"` and `"refresh"` never leak or borrow foreign cached state, and only `"auto"` requests fork from a shared donor slot.

## 5. Single-Owner Unified Memory and Disk Caps

A 128 GB Strix Halo host shares memory across weights, KV pool, activations, and the OS.

- Zero-config auto-fit (`memory_fit.rs`) models weights, KV pool, prefill workspace, draft buffers, and host reserve before startup.
- Disk tiers (`--state-dir`) enforce `--state-disk-gib` across all sibling identities under the root using one shared lock and eviction rule (`engine/runtime/state_siblings.h`).
- Uninstalling or cleaning Crucible never deletes user-owned files outside Crucible's managed directories or external Hugging Face caches.

## 6. Clean Module Boundaries and Stable Plugin ABI

Engine families compile as isolated shared libraries (`libcrucible_<family>.so`) that export only `crucible_plugin_v1`.

- Shared runtime code lives in `engine/runtime/` and `engine/layers/`; family code stays inside `engine/model/<family>/` and `engine/ffi/`.
- New runtime switches require justification and pass the switch ratchet (`tests/test_switch_ratchet.py`).
- Release binaries stay portable across supported Linux distributions (`m3c_link_gate.sh` checks maximum GLIBC and GLIBCXX symbols).

## 7. Real-Silicon Verification Before Shipping

Compiling and passing unit tests are necessary but never sufficient for GPU or server features.

- Every bug fix starts with a failing test or probe that reproduces the defect before the fix.
- Kernel changes ship only after paired A/B/B/A measurement on Radeon 8060S with `0` new spills and verified parity.
- Every subsystem change passes the adversarial break-it checks in [VERIFY.md](VERIFY.md) before review.

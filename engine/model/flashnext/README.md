# engine/model/flashnext: charter

Rank 3 (model) module for `Qwen3.8-Flash-Next` (`qwen4_exp`), also shared by the `qwen4` build target.
Parent: [engine/README.md](../../README.md).
User guides: [docs/models/flash-next.md](../../../docs/models/flash-next.md) and [docs/FLASHNEXT_FORWARD.md](../../../docs/FLASHNEXT_FORWARD.md).

## Interface

- Named geometry and compile-time model config (`geometry.h`, a leaf: any module may include it; it includes nothing).
- Weights, tensor names, and load orchestration (`model.h`), pure load decisions (`load_plan.h`), metadata checks (`weight_validation.h`), and metadata-only weight sizing (`static_layout.h`).
- Host-gathered PLE rows (`ple_host.h`, `ple_stage.h`), opt-in MTP draft sidecars (`mtp_sidecar.h`), MTP draft-chain switch parsing (`draft_chain_switch.h`), and startup switch logging (`active_config.h`).
- Vision encoder (`vision.h`, `bf16_half.h`) and image request validation with mRoPE positions (`multimodal.h`).
- State layout (`fixed_state.h`), prefill row schedules (`prefill_launch.h`, `prefill_wide.h`), and Qwen4-27B dense validation (`qwen4_dense.h`, documented in [engine/model/qwen4/README.md](../qwen4/README.md)).

## Invariants

- Geometry uses named compile-time constants enforced by `tests/test_model_geometry.py`. The hot path has no runtime model descriptor and no dynamic shapes.
- [docs/FLASHNEXT_FORWARD.md](../../../docs/FLASHNEXT_FORWARD.md) defines the forward equations and tensor shapes.
- The loader validates checkpoint metadata before it allocates device memory or reads a tensor.
- Vision patch embeddings and linear biases may be BF16; the loader converts them to F16 once (`bf16_half.h`).
- `vision_k6.safetensors` owns its tensor names (`AddFile(file, wins)`): an index shard that repeats them, such as an HF vision tower, is ignored. An HF tower without that file stops `--vision` before the model loads (`VisionTowerFault`).

## Allowed includes

- `engine/gfx1151/`, `engine/exl3/`, `engine/layers/` (with their kernels), and the leaves listed in `tools/layout.py`.
- `multimodal.h` and `active_config.h` include the leaf `runtime/sha256.h`.

## Switches

See [engine/switches.h](../../switches.h) for the switch registry; that header is the truth for every switch name, kind, default, and owning module.
The lists below omit the `CRUCIBLE_` prefix.

These `model`-module switches apply to Flash Next and the shared `engine.hip` path:

- Exact-speed: `MTP_SIDECAR`, `PLE_FETCH`.
- Layout: `PLE_HOST`.
- Diagnostic: `ABLATE_ANY_CHECKPOINT`, `PLE_TRACE`.
- Profile: `ABLATE`, `ABLATE_MODE`, `LOOP_ADAPTER`, `PLE_BF16`.

Other `model`-module switches in [engine/switches.h](../../switches.h) belong to [engine/model/nemochonk/README.md](../nemochonk/README.md):

- Numerics: `NEMO_REUSE_REPLY`.
- Profile: `NEMO_TRUNK`, `ROUTER_BIAS`.

For Flash Next, `./crucible setup` sets `PLE_HOST=1` and `PLE_FETCH=1` in `tools/crucible_cli/measured.py`, and sets `PLE_BF16` when `--ngram16 yes` is enabled. It sets `MTP_SIDECAR` only when a user installs a custom draft head (`tools/crucible_cli/launch.py`).
In [engine/switches.h](../../switches.h), `MTP_SIDECAR`, `PLE_FETCH`, and `PLE_HOST` have `decide_by` set to train 20, and `PLE_BF16` has `decide_by` set to train 24.

`PLE_FETCH=1,inflight=256` (or `2,inflight=256`) keeps at most 256 n-gram table reads in flight and pauses the background hints while a gather runs. It is for a drive that gets slower with a deep queue; measure the number on the drive (`bench/ple_cold_probe.cpp`), because a low one costs speed. The default has no limit.

## Lever ledger (closed)

| Lever | Result | Evidence |
|---|---|---|
| Opt-in MTP draft sidecar (`MTP_SIDECAR`) | Landed (drafts only; verify pass stays exact) | `mtp_sidecar.h`, [training/README.md](../../../training/README.md), [CHANGELOG.md](../../../CHANGELOG.md) |

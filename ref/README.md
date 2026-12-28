# ref: charter

CPU reference implementations: EXL3 codec, FP64 layer oracle, BF16 forward pass, prefill, and vision references.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Interface

- `exl3_ref.py`: reference EXL3 decode.
- `oracle.py`: FP64 layer reference for checks where bitwise Gate 1 cannot apply.
- `bf16/`: CPU layer-major FP32 reference forward (`bf16/run.py`) for the BF16 Qwen3.8-Flash-Next checkpoint.
- `prefill_ref.py`, `loop_adapter_ref.py`, `vision_ref.py`, and their tests.

## Invariants

- References follow [docs/FLASHNEXT_FORWARD.md](../docs/FLASHNEXT_FORWARD.md) and [docs/EXL3_FORMAT.md](../docs/EXL3_FORMAT.md), not engine code.
- CPU only. PyTorch is optional (`make test-reference`).

## Allowed dependencies

- Python standard library, NumPy, and optional reference packages (`ref/bf16/requirements.txt` for BF16 runs).

## Switches

- None.

## Lever ledger

- Not applicable.

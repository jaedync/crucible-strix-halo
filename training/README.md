# training: charter

Training code for the draft (MTP) head.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Interface

- `mtp_tune/`: fine-tune, calibration, export, and A/B scripts for the existing MTP block.

## Invariants

- Training modifies draft proposals only. Target verification preserves exact output.
- GPU runs execute under `gpu-run` leases.

## Allowed dependencies

- Python packages required by `mtp_tune/` and compiled engine binaries for A/B checks.

## Switches

- None of its own. A/B runs use engine switches from `engine/switches.h`.

## Lever ledger

- Training-time-test fine-tune of the MTP block: open, sequenced after the decode megakernel (see [docs/ROADMAP.md](../docs/ROADMAP.md) item 1).

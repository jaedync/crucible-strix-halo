# bench: charter

Microbenchmarks, kernel probes, and the reproducible benchmark suite.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Interface

- `bench/*.hip` and `bench/*.cpp`: standalone probes. `make benchmarks` builds the standard probes, excluding the three pinned HC probes (`isa_hc_regs.hip`, `isa_hc_pitch.hip`, `isa_hc_bounds.hip`) and `bench/split2048.hip` (generated via `tools/split2048_probe.py`).
- `engine/exl3/safetensors.h`: shared checkpoint reader used by probes and engine code.
- `bench/kernels/`: bench-only kernel headers (module `bench`, rank 8 in `tools/layout.py`). Engine code never includes them.

## Subfolders

| Folder | Guide or role |
| --- | --- |
| `explore/` | Exploratory prompt generators (`nx_prompts.py`, `source_prompts.py`) |
| `kernels/` | Rank 8 bench-only EXL3 and microbenchmark kernel headers |
| [`nemochonk_kernels/`](nemochonk_kernels/README.md) | Standalone `gfx1151` Wave32 checks for NemoChonk DSA, GDP, and Huffman kernels |
| `retune/` | Kernel retuning probes (`rk.hip`) |
| [`suite/`](suite/README.md) | Reproducible resident benchmark suite (`run.py`, `resident.hip`, `prompts.json`) |
| [`suite/conversations/`](suite/conversations/README.md) | Scripted multi-turn agent cache-performance fixtures |
| `vision_graded/` | Vision test image set and case generator (`make_set.py`) |

## Invariants

- Validate a kernel change with a microbenchmark probe first; use the full engine for final confirmation.
- Reuse engine headers directly instead of copying them.
- Use synthetic content only.

## Allowed includes and switches

- Probes may include any engine or kernel header. Engine code never includes `bench/` (`tests/test_layering.py`).
- A probe may read its own environment variables; engine switches go through `engine/switches.h`.
- Closed optimization levers belong in the module charter of the engine subsystem they measure.

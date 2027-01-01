# tests: charter

CPU, GPU, Python, formal verification, and ratchet tests for Crucible.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Interface

- `tests/*_test.cpp` and model-subfolder host tests: CPU C++ tests. Run `make cpu-tests` to build them, and `make test-cpu` or `make test-fast` to run them.
- `tests/*.hip`: GPU tests. Run `make gpu-tests` to build them.
- `tests/test_*.py`: Python tests. Run `python3 -m pytest -q -p no:cacheprovider tests` directly, or run `make test-cpu` or `make test-fast`.
- `tests/data/`: fixtures, contracts, and ratchet baselines.

## Subfolders

| Folder | Guide or role |
| --- | --- |
| `data/` | Fixtures, contracts, and draft token corpora ([draft data](data/draft/README.md)) |
| `deepseekv41/` | DeepSeek V4.1 CPU, cache policy, and GPU parity tests |
| `fixtures/` | Shared chat template fixtures |
| `flashnext/` | Qwen 3.8 Flash Next loop and speculation tests |
| [`formal/`](formal/README.md) | 23 Quint formal verification suites (including `anthropic-messages-stream`, `conv-cache-disk-stage`, and `spec-decoder-mtp`), TLC records, and conformance replays |
| `glm5next/` | GLM 5.3 DSA, unified KV, and GPU session tests |
| `hy4flash/` | Hy4.1-flash schema, weights, CPU oracle, and GPU parity tests |
| [`inkling2/`](inkling2/README.md) | Inkling-2-Mini synthetic checkpoints, arena plans, prefix cache, and GPU checks |
| `kimi_k3/` | Kimi K3 descriptor, byte planner, and CPU reference parity tests |
| `muse_glimmer/` | Muse-Glimmer CPU, vision reference, plugin ABI, and GPU parity tests |
| `nemochonk/` | NemoChonk loader, DSA, GDP, Huffman, DFlash2, and GPU kernel tests |
| `qualification/` | KLD bundle replay and qualification host drivers |
| `qwen4/` | Qwen 4 QSA KV quantization GPU tests |
| `runtime/` | Runtime pass-wait and DeepConf GPU tests |
| `service/` | Systemd user service fault and admission tests (`make test-service`) |
| `support/` | Shared C++ temporary-directory test helpers |

## Invariants

- Write a failing test first, then write the fix.
- Shrink-only ratchet tests enforce explicit baselines and fail on new violations or stale entries.
- Current ratchets: `test_layering.py`, `test_no_copies.py`, `test_near_copies.py`, `test_switch_ratchet.py`, `test_dead_kernels.py`, `test_layer_loops.py`, `test_format_seam.py`, `test_bench_isolation.py`, `test_model_geometry.py`, `test_slop_ratchet.py`, and `test_maintainability_ratchet.py`.
- A test requires no GPU unless its name or directory states it.
- Use synthetic content only.

## Allowed includes and switches

- Tests can include any engine, kernel, or bench header.
- Each test sets the switches it checks and does not rely on the caller's environment.

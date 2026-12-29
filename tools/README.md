# tools: charter

Gate runners, build records, layout checks, CLI tools, qualification harnesses, and measurement scripts.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Interface

- `gates.py`: gate runner (`python3 tools/gates.py --help`). Do not edit it while a gate runs.
- `layout.py` and `layout_map.tsv`: engine module rank map and include rules.
- `work_paths.py` and `work_paths.sh`: shared work directory layout (`WORK_DIR`, default `~/crucible-work`).
- `gpu-run`: event-driven exclusive `flock` stand-in for a GPU job queue, locking `$XDG_STATE_HOME/crucible/gpu.lock` (fallback `~/.local/state/crucible/gpu.lock`, override `GPU_RUN_LOCK`) and verifying the lock inode. Copy it to `$WORK_DIR/bin/gpu-run` or replace it with a queue binary that uses the same CLI.
- `tok.py`: tokenize prompts with a checkpoint tokenizer.
- `h2h_decode.py`: HTTP comparison harness across servers.

## Subfolders

| Folder | Guide or role |
| --- | --- |
| `bf16/` | BF16 KL divergence scorer and tests |
| `ci/` | Public hygiene scanner, link checker, import checker, and slop ratchet |
| `cmake/` | Family-specific CMake fragments (`hy4flash`) |
| [`colab/`](colab/README.md) | NemoChonk MTP overlay trace capture and distillation notebooks and CLI |
| `crucible_cli/` | Python launcher package behind `./crucible` (`setup`, `models`, `update`, `service`) |
| `kld_reference/` | Frozen KLD reference corpus builder, diffs, and fixtures |
| `ngram16/` | Opt-in 16-bit n-gram table builder and codec tests |
| `packs/` | Pack TSV and load-plan fixture helpers |
| `perf/` | Hardware roofline probe helpers |
| `qualification/` | Eight-family qualification checks and KLD capture drivers |
| `readme/` | README word-budget ratchet, chart generator, and result verification scripts |
| [`reference/`](reference/README.md) | Local causal verification and sandboxed patch grader (`crucible-reference`) |
| [`repro/`](repro/README.md) | Public commands to reproduce README benchmark and quality tables |
| [`rival/`](rival/README.md) | NemoChonk Nano rival scoreboard, benchmarks, and Weka trace replay |
| `spec_train/` | Offline TorchSpec v2 trace deduplication, `TSV2` segment store, and Qwen4 DFlash2 QAT replay trainer |
| `tests/` | Unit tests for CLI, prime eval, ISA diff, and Colab tooling |
| [`update_selftest/`](update_selftest/README.md) | Self-test harness for `make update` (`tools/update.sh`) |
| `yarn/` | YaRN RoPE reference parameters and header generator |

## Invariants

- Extend shared tools instead of duplicating scripts across directories.
- Source-hashing tools scan recursively so directory moves require no edits.
- Use synthetic content only. Keep prompt text and transcripts out of tool outputs.

## Allowed imports and switches

- Tools use the Python standard library and `requirements-cpu.txt` (or their subfolder package list). Tools can read any repository file.
- Tool options are CLI flags. Engine environment switches use the registry names in `engine/switches.h`.

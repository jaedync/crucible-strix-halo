# update_selftest: charter

Self-test harness for `make update` (`tools/update.sh`).
Parent: [tools/README.md](../README.md).

## Interface

- `selftest.py cpu VERSION`: checks `VERSION`, `engine/cli/version.h`, and `build/engine/crucible --version` (plus `build/crucible --version` when present).
  For a release bundle without `build/engine/crucible`, it validates the format-2 release record via `crucible_cli.release` and checks `build/crucible --version`. Runs on CPU only.
- `selftest.py gpu CKPT`: runs under `make update CKPT=<model folder>`.
  It compares greedy token IDs against `<pack>.json`, where `<pack>` is the folder name after `Qwen3.8-Flash-Next-exl3-`.
  Missing pack files exit with code 3 (skipped, not failed). Stop any running server before this test because it loads the full model.
- `selftest.py record CKPT`: writes `<pack>.json` from `build/engine/crucible`.
  Run it on a qualified machine for each supported pack before a release, then commit the file.

## Expected file

```json
{"pack": "3.05bpw_h5_ng5", "prompt_ids": [9707, 11, 1879, 0], "n": 16, "expected": [ ... ]}
```

## Invariants

- Ship an expected file only for a pack verified on that release build. A wrong file rolls back later updates.
- Use greedy decoding with default options so any output change fails the check.

## Files in this release

- `3.05bpw_h5_ng5.json` and `4.05bpw_h6_ng6.json`: recorded with the v0.26.0 GPU build.
  A second load of each pack produced the same 16 token IDs. The files store token IDs only.
- Packs without a JSON file skip the GPU check with exit code 3.

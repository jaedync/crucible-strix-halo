# Subsystem Verification Checklists

Run the relevant checklist below before requesting review or opening a PR.
Passing unit tests is the floor; every change must also survive adversarial checks that actively try to break it.
Record exact commands and observed outputs in your report.

## 1. CLI, Setup, Update, and Uninstall (`tools/crucible_cli/`, `install.sh`, `rust/crucible-server/src/cli/`)

Build the real `crucible` binary and run the real entry points against a temporary directory.

- **Re-run preservation:** Run setup twice with existing saved settings (LAN bind, IPv6 loopback `::1`, API key enabled, `--state-dir`). Confirm pressing Enter preserves every saved choice.
- **Symlink and dangling paths:** Pass a live symlink, trailing-slash symlink, and dangling symlink to `--state-dir`, `--out`, `--cache-dir`, and `--api-key-file`. Confirm fail-closed refusal without touching link targets.
- **Flag off and empty values:** Test `--model none`, `--families ""`, `--conversation-cache-mib 0` with paged KV, and `--prefill 0` with small `--ctx` (for example `--ctx 1024`). Confirm zero `"None"` strings in output and clean startup validation.
- **Uninstall safety:** Place an unrelated file inside the install folder, beside `states/kv_pages_v1/`, and in an external `HF_HUB_CACHE`. Run `uninstall --yes` and `uninstall --yes --remove-models` and confirm foreign files and external caches stay intact.
- **Terminal formatting:** Verify interactive prompts wrap cleanly to 80 columns and fail cleanly on non-TTY stdin when required answers are missing.

## 2. HTTP / SSE Server and Scheduler (`rust/crucible-server/`)

Exercise both streaming and non-streaming paths on `/v1/chat/completions`, `/v1/completions`, and `/v1/messages`.

- **Mid-stream disconnect and cancel:** Abort a client connection during prefill, during thinking, and during tool-call emission. Confirm slots free within one second and no orphaned request blocks later traffic.
- **Think cap, pause, and retry edges:** Hit `thinking_budget` with a natural stop token right on the boundary, with a stop string inside a partial tool call, with `--tool-call-retry` on and off, and under slot preemption. Confirm no duplicate output and no decode past the cap.
- **Queue fairness and `n > 1` forks:** Trigger `kv_pool_busy` and `constraint_pending` refusals behind an older request. Confirm strict arrival order (no starvation) and verify only `cache_control: "auto"` requests fork.
- **Hostile inputs:** Send oversized JSON bodies, invalid UTF-8, forbidden `--request-id-header` credential headers (`Authorization`, `Cookie`, `x-api-key`), wrong `Host` headers, and missing or invalid API keys on non-loopback binds.
- **Sanitizers and property tests:** Run `cargo test`, `cargo clippy --all-targets -- -D warnings`, and scheduler/protocol property tests.

## 3. Engine, Kernels, KV Pool, and Sidecars (`engine/`, `tests/`)

- **Exact parity (`CRUCIBLE_EXACT=1`):** Compare greedy and sampled (`T = 1.0`, fixed seed) outputs across serial AR, batched `C >= 4`, speculation (`--spec`, `--dflash`, `--dflash-tree`), and prefix-cache hit vs cold prefill.
- **Stock invariance:** Confirm that turning a new flag or addon off produces 0-ULP identical results and preserves stock fast-path dispatch.
- **Hostile sidecars and checkpoints:** Feed truncated files, non-regular files (FIFO or directory), files over the size cap, NaN/Inf weights, wrong shapes, and mismatched SHA-256 digests. Confirm clean rejection with exit code `2` or `false` and zero crashes under ASan + UBSan.
- **Concurrency and disk caps:** Run ASan + UBSan + TSan on `state_siblings`, `kv_page_pool`, and session tests. Verify `--state-disk-gib` holds when two processes write different identities concurrently and when a lock file is missing or owned by another user.
- **GPU register and ABI gates:** Run `python3 tools/kernel_regs.py check-spills` (`0` spills, `0` scratch), `compare --strict` against `main`, symbol export check (`crucible_plugin_v1` only), and paired A/B/B/A timings under `--profile performance`.

## 4. Release Packaging, CI, and Docker (`tools/build_release_plugins.sh`, `.ci/`, `Dockerfile*`)

- **Clean container link gate:** Run `m3c_link_gate.sh` across `crucible` and all seven plugins (`GLIBC <= 2.36`, `GLIBCXX <= 3.4.30`, `CXXABI <= 1.3.13`).
- **Docker bind-mount check:** Test mounting a self-contained `--local-dir` checkpoint (never a lone Hugging Face `snapshots/<commit>` folder with broken relative `../../blobs/` symlinks) into `/models/pack` read-only and verify `/health` and `/v1/chat/completions`.
- **Worktree invariance and CI selection:** Confirm C/C++ compiles emit zero worktree path strings and CI domain triggers fail closed when files are deleted, renamed, or unclassified.
- **Repository gates:** Run `python3 tools/ci/hygiene_scan.py --check-ancestry`, `python3 tools/layout.py --check`, `python3 tools/check_links.py`, and `gitleaks dir --no-banner --redact .`.

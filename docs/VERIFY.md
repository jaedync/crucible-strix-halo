# Subsystem Verification Checklists

Run the matching checklist before requesting review or opening a PR.
Unit tests are the floor. Every change must also pass adversarial checks that try to break it.
Record exact commands and observed outputs in your report.

## 1. CLI, Setup, Update, and Uninstall (`tools/crucible_cli/`, `install.sh`, `rust/crucible-server/src/cli/`)

Build the Rust `crucible` binary (`build/crucible`).
Test both `build/crucible` and `./crucible` (`tools/crucible_cli/`) or `install.sh` against a temporary folder (see [Quick start](QUICKSTART.md) and [Updates](UPDATES.md)).

- **Re-run preservation:** Run `./crucible setup` twice with saved settings (LAN bind, `::1`, API key, `--state-dir`). Press Enter and confirm every choice stays intact.
- **Symlink and dangling paths:** Pass live, trailing-slash, and dangling symlinks to `--state-dir`, `--draft-capture`, `--api-key-file`, and `crucible api-key --path`. Pass a dangling symlink to `HF_HUB_CACHE` for `crucible pull`. Confirm refusal without touching targets.
- **Flag off and zero values:** Test `--model none`, `--conversation-cache-mib 0` with paged KV, and `--prefill 0` with `--ctx 1024`. Confirm zero `"None"` output and clean startup validation.
- **Uninstall safety:** Place foreign files in the install folder, beside `<state-dir>/kv_pages_v1/`, and in an external `HF_HUB_CACHE`. Run `uninstall --yes` and `uninstall --yes --remove-models`. Confirm foreign files and external caches stay intact.
- **Terminal formatting:** Check interactive prompts wrap within 80 columns. Confirm non-TTY stdin fails cleanly when required answers are missing.

## 2. HTTP / SSE Server and Scheduler (`rust/crucible-server/`)

Test streaming and non-streaming requests on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses` (see [Server](SERVER.md), [OpenAI clients](OPENAI_CLIENTS.md), [Remote access](REMOTE_ACCESS.md), and [Thinking guards](THINKING_GUARDS.md)).

- **Mid-stream disconnect and cancel:** Abort clients during prefill, thinking, and tool calls. Confirm slots free within one second and later traffic flows.
- **Think cap, pause, and retry edges:** Hit `thinking_budget` with a boundary stop token, a stop string inside a partial tool call, and preemption. Test `--tool-call-retry` on and off. Confirm no duplicate output and no decode past the cap.
- **Queue fairness and `n > 1` forks:** Trigger `kv_pool_busy` and `constraint_pending` behind an older request. Confirm arrival order holds and only `cache_control: "auto"` requests fork.
- **Hostile inputs:** Send oversized bodies, invalid UTF-8, wrong `Host` headers, and bad API keys on LAN binds. Test forbidden `--client-request-id-header` names (`Authorization`, `Cookie`, `x-api-key`).
- **Tests and lint:** Run `cargo test --manifest-path rust/Cargo.toml`, `cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings`, and scheduler property tests.

## 3. Engine, Kernels, KV Pool, and Sidecars (`engine/`, `tests/`)

See [Build and test](BUILD.md), [Family qualification](QUALIFICATION.md), [Unified KV pool](UNIFIED_KV_POOL.md), and [Conversation cache](CONVERSATION_CACHE.md) for build targets and GPU gates.

- **Exact parity (`CRUCIBLE_EXACT=1`):** Compare greedy and sampled (`T = 1.0`, fixed seed) outputs across serial AR and batched `C >= 4`. Verify speculation (`gen --spec`, `serve --dflash`, `serve --dflash-tree`) and prompt-snapshot or block prefix-cache hits against cold prefill.
- **Stock invariance:** Turn the new flag or addon off. Confirm 0-ULP identical output and stock fast-path dispatch.
- **Hostile sidecars and checkpoints:** Feed truncated files, FIFOs, directories, oversized files, NaN/Inf weights, wrong shapes, and bad SHA-256 digests. Confirm clean rejection and zero crashes under ASan + UBSan.
- **Concurrency and disk caps:** Run ASan + UBSan + TSan on `state_siblings`, `kv_page_pool`, and session tests. Verify `--state-disk-gib` holds under concurrent sibling writes and missing or foreign `.lock` files.
- **GPU register and ABI gates:** Run `python3 tools/kernel_regs.py check-spills <plugin.so ...>` (`0` spills, `0` scratch) and `compare <base> <new> --strict`. Verify only `crucible_plugin_v1` exports. Measure paired A/B/B/A timings under the host performance power profile (`tools/repro/readme_rows.py rows --profile performance ...`).

## 4. Release Packaging, CI, and Docker (`tools/build_release_plugins.sh`, `.ci/`, `Dockerfile*`)

See [Docker](DOCKER.md) and [Design principles](DESIGN.md) for container and architecture contracts.

- **Clean container link gate:** Run `tools/m3c_link_gate.sh` across `crucible` and all eight plugins (`GLIBC <= 2.36`, `GLIBCXX <= 3.4.30`, `CXXABI <= 1.3.13`).
- **Docker bind-mount check:** Mount a self-contained `--local-dir` checkpoint into `/models/pack` read-only. Never mount a lone Hugging Face `snapshots/<commit>` folder with broken `../../blobs/` links. Verify `/health` and `/v1/chat/completions`.
- **Worktree invariance and CI selection:** Confirm compiles emit zero worktree paths. Confirm CI triggers fail closed on deleted, renamed, or unclassified paths.
- **Repository gates:** Run all six hygiene, layout, link, guide, and secret scans before opening a PR:

```sh
python3 -I tools/ci/hygiene_scan.py --check-ancestry
pytest tests/test_layering.py tests/test_crucible_layout.py
python3 -I tools/ci/check_links.py
python3 -I tools/ci/check_docs_guide.py
gitleaks detect --no-git --config .gitleaks.toml --source . --redact
gitleaks detect --config .gitleaks.toml --source . --redact
```

## Related guides

- [Documentation index](README.md): full repository documentation map.
- [Build and test](BUILD.md) and [Family qualification](QUALIFICATION.md): offline suites and GPU qualification batteries.
- [Quick start](QUICKSTART.md), [Docker](DOCKER.md), [Updates](UPDATES.md), and [Remote access](REMOTE_ACCESS.md): installation, container, update, and network checklists.

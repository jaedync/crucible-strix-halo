# Updates

Each release has a number `v0.<train>.<fix>`. The release notes are in [CHANGELOG.md](../CHANGELOG.md) and on the
Releases page of this repository on GitHub. The file `VERSION` has the number of your
checkout. The server shows it at start, in `GET /v1/crucible/version`, and in `GET /v1/models`
(`crucible_version`). `build/crucible --version` shows the server version.

## Release numbering

Crucible releases use `v0.<train>.<fix>`.

- `<train>` increments (`v0.(N+1).0`) for a new model family or bundled plugin, a new public API capability, or a platform or ROCm floor change.
- `<fix>` increments (`v0.N.(M+1)`) for bug fixes, hardening, single-family kernel speedups, small additive API fields, and documentation refreshes.

## Upgrade to the release bundle

For `install.sh` (`~/crucible`) checkouts on `v0.44.26` and later, update with `./crucible update`:

```sh
cd ~/crucible
./crucible update
```

`./crucible update` keeps the git checkout (`VERSION`, `./crucible`, `tools/crucible_cli/`, and systemd templates) synchronized with `build/crucible`, `build/lib/*`, and `build/engine/release.json`.
It loads the bundle verifier from the verified target tag and checks each file's size and SHA-256 hash before stopping the service.
If the new service fails to start or answer a test request, it restores the previous installation automatically.

Each bundle release has two files:

- `crucible-<TAG>-linux-x86_64-gfx1151.tar.gz` contains the Rust server, the eight per-family plugins, and `manifest.json`.
- `SHA256SUMS` contains the SHA-256 hash of the archive.

For installations through `v0.44.20`, run the current installer once.
The installer also bridges older bundle installations when a newer release changes the bundle file list.
Run this command from the parent folder of the installation, and replace `$HOME/crucible` if necessary.

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash -s -- update --dir "$HOME/crucible"
```

Interactive piped runs prompt on `/dev/tty`. Add `--yes` to skip the confirmation prompt in scripts or non-interactive terminals.
The installer verifies `SHA256SUMS`, the archive, and the tag commit before it runs the updater from that tag.

To build from source during an update, run `./crucible update --source-build`.
That command builds `build/crucible` and the selected family's plugin (`build/lib/libcrucible_<family>.so`), or `build/crucible` alone when no model is configured.
To build all eight per-family `.so` plugins locally from source, use CMake and Ninja (`CMakeLists.txt`) or `tools/build_release_plugins.sh` (see [Build and test](BUILD.md)).

## Native self-update

For standalone binary-only release bundles without a `.git` checkout, the unified Rust binary updates directly without Python:

```sh
build/crucible update            # prompt and install the latest verified release
build/crucible update --check    # check GitHub Releases without changing files
build/crucible update --yes      # install without a confirmation prompt
build/crucible update --tag v0.63.0
```

Do not run `build/crucible update` inside an `install.sh` (`~/crucible`) checkout.
Because `~/crucible` contains `build/engine/release.json`, `build/crucible update` updates only the binaries and `release.json` while leaving `VERSION`, `./crucible`, and `tools/crucible_cli/` on the old release.
Use `./crucible update` in `~/crucible` instead.

`build/crucible update` fetches `SHA256SUMS` and `crucible-<TAG>-linux-x86_64-gfx1151.tar.gz` over HTTPS from GitHub Releases.
It verifies the archive SHA-256 hash and validates the flat USTAR `manifest.json` (schema v2), capping archives at `64` members.
Before modifying installed files, it takes an exclusive update lock and re-reads the installed binary version.
A queued updater then exits cleanly if a peer finished the update.
It runs staged `--version` and `setup --check` self-tests with a 30-second timeout per command.
On an upgrade, it writes `release.json` first, journals newly added plugins in `.crucible-update-created.json`, swaps plugins, and swaps `build/crucible` last.
On a same-tag repair, it updates `release.json` only after all plugins match.
It skips targets whose SHA-256 already matches and validates recovered `.prev` backups against the original bundle manifest.
Directory swaps for private ROCm runtimes and Hugging Face snapshots use Linux `renameat2` (`RENAME_EXCHANGE`) and reuse complete snapshots when exchange is unavailable.
If swap or post-swap verification fails, rollback restores `build/crucible` first and stops if binary restore fails.
It then removes created plugins, restores backed-up plugins, and restores `release.json` last only if all plugin steps succeed.
In a source checkout without `build/engine/release.json`, `build/crucible update` directs you to `./crucible update` or `make update`.

## Release notifications

**Startup check (off by default).** Pass `--update-check` or set `CRUCIBLE_UPDATE_CHECK=1` with the Rust binary commands `build/crucible serve`, `build/crucible setup`, `build/crucible models`, or `build/crucible list`.
Python `./crucible setup`, `./crucible models`, and `build/crucible pull` do not run update checks or accept `--update-check` / `--no-update-check`.
The check queries GitHub Releases at most once every 12 hours with a 3-second timeout. `--json` skips the check.
The check caches the latest tag and timestamp in `~/.cache/crucible/update-check.json` (mode `0600`).
In an interactive terminal, an available update prints the release URL and asks `Update now? [y/N]`.
If you answer `y`, Crucible runs the verified self-update and starts the new binary directly.
In non-interactive terminals, `--systemd`, or background runs, Crucible prints one notice line and continues without blocking.

These settings override the opt-in:

- `--no-update-check` (on `build/crucible serve`, `setup`, `models`, and `list`) or `--offline` (`build/crucible serve` and `build/crucible setup`)
- `CRUCIBLE_NO_UPDATE_CHECK=1`
- `CI=1` (or `CI=true`)
- `CRUCIBLE_CONTAINER_OPEN_BIND=1`

**Manual check.** Check GitHub for a newer release without changing files:

```sh
build/crucible update --check
./crucible update --check
```

**Watch on GitHub.** Select Watch, then Custom, then Releases on the repository page to receive release emails.

## Source builds

**Update by hand.** Run this in your source checkout:

```sh
make update
```

The command gets the newest release tag, builds only `build/engine/crucible` and `build/crucible`, and runs a short self-test.
It does not rebuild per-family `build/lib/libcrucible_<family>.so` plugins.
For plugin source builds, run `./crucible update --source-build` or rebuild the plugin target with `make build/lib/libcrucible_<family>.so` after `make update`.
`make update` stops and changes nothing when you have local changes, or when your checkout is not on the release line. If the build or the self-test fails, the
command restores the previous release by itself. It keeps the previous engine binary as `build/engine/crucible.prev` and the previous server binary as `build/crucible.prev`.

A kill or a power loss can stop an update half way. The next `make update` or `make rollback` finds the file
`build/update-running` and restores the previous release and its binary first, and it says so. It does not build again:
a build can be stopped again by the same cause, and a restore cannot. The linker writes a temporary file and renames it,
so the binary is never half written: a stopped build leaves the old binary or none. Until that next run, the checkout
can be on the new release and the binary on the old one. After a stopped update, run `make update` before you start
the server.

`make update` does not restart your server. Stop the server and start it again to run the new release.

`make update` leaves your clone on the release tag (a detached HEAD). A later `git pull` then fails. To get back on
a branch, run `git checkout main && git pull`. To follow the releases again, run `make update`.

To undo the last update, run:

```sh
make rollback
```

`make rollback` undoes one update, once, and needs a clean tree. It then holds the release that you left. `make update`
skips that release until a newer one exists. To install the held release anyway, delete the file
`build/update-hold` and run `make update`.

The self-test checks the CPU part only. To add a short GPU test (a few greedy tokens against the stored token IDs),
stop the server and run `make update CKPT="$CKPT"`. This release stores token IDs for the 3.05 and 4.05 packs. A pack
with no stored token IDs is skipped, and the command says so.

## Automatic updates

Automatic updates are off by default. Nothing in this repository turns them on. To turn them on, run these three
commands in your clone. They install a systemd user timer that runs `./crucible update --yes --unattended` once a day at about 04:00:

```sh
mkdir -p ~/.config/systemd/user
for f in crucible-update.service crucible-update.timer; do sed "s|@CHECKOUT@|$PWD|" deploy/user-systemd/$f > ~/.config/systemd/user/$f; done
systemctl --user enable --now crucible-update.timer
```

A user timer runs only while you are logged in. To let it run when you are logged out, run
`loginctl enable-linger "$USER"` once.

For source-build installations, the build runs next to your loaded model. A build with one job peaked at 1.4 GB of memory in a test. The service
file limits the job to 4 GB (`MemoryMax`) and tells the kernel to stop the job first if memory runs out
(`OOMScoreAdjust`).

If a source build hits the limit, the kernel stops the build, `./crucible update` leaves the live release intact (`OOMPolicy=continue` lets it clean up), and the timer tries again the next night.

To turn automatic updates off:

```sh
systemctl --user disable --now crucible-update.timer
```

After a good update, `./crucible update --yes --unattended` restarts `crucible-server.service` if that unit runs, and rolls back automatically if the health check or test request fails. A restart stops the requests that are in progress. Run `./crucible service install` to write the unit from the current template in `deploy/user-systemd/`. When `kiln-crucible.service` exists, the unattended timer changes nothing; run `./crucible update` by hand to update a Kiln-managed engine.

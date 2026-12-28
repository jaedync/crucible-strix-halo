# Quick start

This guide gets Crucible running on AMD Strix Halo (`gfx1151`) in two paths:

- **[Path A](#path-a-install-and-serve-in-one-command):** Install the prebuilt release and serve a model in your terminal.
- **[Path B](#path-b-interactive-setup-and-saved-settings):** Run `./crucible setup` to save settings, configure optional sidecars, and install a systemd user service.

## Choose a model

| Machine memory | Recommended aliases | Additional aliases |
|---|---|---|
| 64 GB (56 GiB+) | `qwen4`, `inkling2`, `muse-glimmer` | `qwen4-4.5`, `qwen4-5.05`, `inkling2-5.10` |
| 96 GB (88 GiB+) | `nemochonk`, `qwen4`, `inkling2`, `muse-glimmer` | 64 GB list and `flash-next-96g` |
| 128 GB (120 GiB+) | `nemochonk`, `qwen4`, `glm5`, `deepseek`, `flash-next`, `inkling2`, `muse-glimmer`, `hy4flash` | `qwen4-4.5`, `qwen4-5.05`, `inkling2-5.10`, `flash-next-96g`, `flash-next-4.18`, `glm5-91g`, `deepseek-1017`, `hy4flash-xylo` |

Set the UMA frame buffer in BIOS/UEFI to `512 MB` so Linux exposes the full memory class.
Run `./crucible models` to check disk sizes and fit on your machine (add `--json` for licenses).

Per-model setup and client guides:

- **[NemoChonk Nano (Mistral 5 Nano)](models/nemochonk.md):** `nemochonk` (~64 GB, 96 to 128 GB RAM).
- **[Qwen 4 35B-A3B](models/qwen4.md):** `qwen4` (~31 GB), `qwen4-4.5`, `qwen4-5.05` (64 to 128 GB RAM).
- **[Muse-Glimmer-1.5-30B](models/muse-glimmer.md):** `muse-glimmer` (~18 GB, 64 to 128 GB RAM).
- **[Inkling-2-Mini](models/inkling2.md):** `inkling2` (~16 GB), `inkling2-5.10` (64 to 128 GB RAM).
- **[GLM 5.3 Flash](models/glm5.md):** `glm5` (~109 GB), `glm5-91g` (~98 GB, 128 GB RAM).
- **[DeepSeek V4.1 Flash](models/deepseek.md):** `deepseek` (~328 GB), `deepseek-1017` (~333 GB, 128 GB RAM + 189 GiB NVMe).
- **[Hy4.1-flash](models/hy4flash.md):** `hy4flash` (~116 GB), `hy4flash-xylo` (~115 GB, 128 GB RAM + 31 GiB NVMe).
- **[Qwen 3.8 Flash Next](models/flash-next.md):** `flash-next`, `flash-next-96g`, `flash-next-4.18` (`turboderp/Qwen3.8-Flash-Next-exl3` revisions `4.05bpw_h6_ng6`, `3.05bpw_h5_ng5`, and `4.18bpw_h6_ng8`, also accepted via `--pack 4.05`, `3.05`, and `4.18`).

## Path A: install and serve in one command

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

The installer checks SHA-256 digests against `SHA256SUMS` and `manifest.json`, and installs the server and all eight plugins in `~/crucible`.
It runs `./crucible doctor` and downloads no model weights.
Choose a model and serve it:

```sh
cd ~/crucible
./crucible models
./crucible serve nemochonk   # 64 GB machine: ./crucible serve qwen4
```

The first `serve` downloads the checkpoint into the Hugging Face cache (`HF_HUB_CACHE` or `~/.cache/huggingface/hub`) and listens on `http://127.0.0.1:8790`.
All `./crucible` commands share that cache, so each model downloads once:

```sh
./crucible pull qwen4        # download with progress, resume, and 16 GiB SSD reserve (optional: --limit-rate 60M)
./crucible list              # list cached models
./crucible update            # update to the latest release with automatic rollback
```

To install and run setup in one line, pass flags after `bash -s --`:

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash -s -- --model qwen4
```

Use `--dir FOLDER` for a custom empty install folder, or `--dry-run` to preview checks without changes.
Pass `--source-build` with `--model ALIAS` or `--setup` to build `build/crucible` and `build/lib/libcrucible_<family>.so` from source.
Without `--model` or `--setup`, `--source-build` still downloads and SHA-256 verifies `SHA256SUMS` and the release archive.
It then clones the source tree and skips binary installation and compilation; see [Build and test](BUILD.md).

## Path B: interactive setup and saved settings

`./crucible serve` runs in the foreground and saves no configuration.
Use `./crucible setup` to pick a model, configure sidecars, save settings in `.crucible/`, test the server, and optionally install the systemd service:

```sh
./crucible setup
```

Abbreviated interactive session on a 64 GB machine (`...` omits the sidecar summary block):

```text
Crucible setup (press Enter for defaults).
Uses sudo only if you confirm a kernel-parameter change; never restarts.
Models for this 64 GB machine:
Recommended:
  1) qwen4            31 GB  Qwen4-35B-A3B 4.08 HQ
     RAM 64 to 128 GB, Apache-2.0
  2) inkling2         16 GB  Inkling-2-Mini 4.09 SAGE
     RAM 64 to 128 GB, Apache-2.0
  3) muse-glimmer     18 GB  Muse-Glimmer-1.5-30B 4.0 SC
     RAM 64 to 128 GB, Apache-2.0
Other variants:
  4) qwen4-4.5        39 GB  4.5 bpw   64 to 128 GB, Apache-2.0
  5) qwen4-5.05       46 GB  5.05 bpw  64 to 128 GB, Apache-2.0
  6) inkling2-5.10    20 GB  5.10 bpw  64 to 128 GB, Apache-2.0
 none: save settings only (no download)
Model: type a number, an alias or none [qwen4]:
...
Turn on the abliterated mode (stock stays the default)? (y/N) [n]:
Folder for the model files (31 GB) [~/.cache/huggingface/hub]:
Folder for the conversation cache on the disk (type none to keep it in memory) [~/.cache/crucible/states]:
Server port [8790]:
Will other machines use this server? [no]:
```

Non-interactive examples:

```sh
./crucible setup --yes --model qwen4 --service yes
./crucible setup --yes --model nemochonk --abliterated yes
./crucible setup --yes --model none --private-runtime yes
```

Common setup options:

- `--model ALIAS`: choose a model, or `none` to save settings without downloading weights.
- `--service yes|no`: install or skip the systemd user service (`--yes` alone does not install it).
- `--abliterated yes|no`: opt-in [abliterated mode](ABLITERATED.md) for `nemochonk`, `qwen4`, `qwen4-5.05`, `flash-next`, or `flash-next-96g`.
- `--nemo-trunk full-k54|stock`: choose the trunk for `nemochonk`. `full-k54` (`1.88 GB`, higher precision) is the default; pass `--nemo-trunk stock` to opt out ([details](models/nemochonk.md#4-trunk-native-prefill-and-optional-sidecars)).
- `--state-dir DIR`, `--no-state-dir`: disk KV cache (defaults to `~/.cache/crucible/states` on a local SSD for paged-KV models: `nemochonk`, `qwen4`, `flash-next`, `glm5`, `deepseek`, `hy4flash`).
- `--port N`, `--models-dir DIR`, `--download-anyway`, `--dry-run` (all eight families download to the Hugging Face cache; existing legacy `models/` Flash-Next packs stay usable).
- Python environment: `./crucible` requires Python 3.12+ and uses only the standard library (`build/crucible` runs without Python). Setup creates `.venv` only for `--ngram16` or for `--abliterated` on Qwen4 and Flash-Next (any supported `--abliterated` model except `nemochonk`).

### LAN access and API keys

Loopback (`127.0.0.1`) needs no API key; for LAN or remote access, create a mode `0600` key file with `./crucible api-key` and see [Remote access](REMOTE_ACCESS.md):

```sh
./crucible api-key                                                   # creates ~/.config/crucible/api-key
./crucible serve qwen4 --host 0.0.0.0 --api-key-file ~/.config/crucible/api-key
./crucible setup --api-key --bind 0.0.0.0                            # saves key path for setup and service
```

Crucible serves plain HTTP with no TLS. Place it behind a TLS reverse proxy on untrusted networks.

## Host prerequisites

Crucible requires Linux x86_64 (`GLIBC >= 2.36`) and Python 3.12+ for `./crucible` (`build/crucible` runs without Python).
Run `./crucible doctor` to check the host. Only fix the items that it flags.

### ROCm 10.2 or private runtime

Prebuilt releases need ROCm 10.2+ on the host, or Crucible's isolated private runtime from `stable.repo.amd.com`.
The private runtime downloads `134 MiB` (`140.6 MB`), unpacks to `434 MB` (`478 MiB` free required), checks SHA-256, needs no root, and changes no system package:

```sh
./crucible setup --yes --model none --private-runtime yes
```

To use system ROCm instead (required for source builds), install ROCm 10.2+ (`hip-runtime-amd`, `rocm-llvm`, `rocminfo` on Arch Linux, or AMD's repository at https://rocm.docs.amd.com).

**Check:** `/opt/rocm/bin/rocminfo | grep -m1 -o gfx1151` prints `gfx1151` (for system ROCm), or `./crucible doctor` reports `PASS rocm-version`.

### GPU device groups

Your user needs access to `/dev/kfd` and `/dev/dri/renderD*`. If `groups` omits `render` or `video`:

```sh
sudo usermod -aG render,video "$USER"
```

On immutable OSTree hosts (Fedora Atomic, Bazzite, Silverblue), ensure both groups exist in `/etc/group` before you run `usermod`:

```sh
grep -E '^(render|video):' /usr/lib/group | sudo tee -a /etc/group
sudo usermod -aG render,video "$USER"
```

Log out and log in again, then confirm both groups appear.

**Check:** `groups` includes `render` and `video`.

### GPU memory kernel parameters

Linux limits unified GPU memory by default.
On a 128 GB host, add these kernel parameters. On 96 GB or 64 GB, `./crucible doctor` prints the values for your RAM:

```text
amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

- **Automatic with backup:** When `./crucible setup` finds a low GTT limit, it locates your boot file (systemd-boot, GRUB, or UKI) and prints the diff. It backs up the file, applies the edit with `sudo` only after you type `yes`, and never restarts.
- **Immutable OSTree (Fedora Atomic, Bazzite):** `./crucible setup` prints the `sudo rpm-ostree kargs --append-if-missing=...` command for your RAM class. Run that command yourself, then restart. Setup does not edit boot files directly on immutable systems and never restarts.
- **Manual:** Add the parameters to `/boot/loader/entries/*.conf` (systemd-boot). For GRUB, add them to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then run `sudo grub-mkconfig -o /boot/grub/grub.cfg`. For a UKI, add them to `/etc/kernel/cmdline`, then run `sudo mkinitcpio -P`. Keep existing parameters and restart.

**Check (after restart):** `cat /sys/class/drm/card*/device/mem_info_gtt_total` reports about `133000000000` on a 128 GB host. Run `./crucible doctor` and confirm `PASS gtt`.

### Linux 7.3 GPU freezes

**Symptom:** The desktop or the GPU freezes, and `sudo dmesg` shows `ring gfx_0.1.0 timeout`.

**Cause:** Linux 7.3 to 7.3.10 and the 7.4 release candidates use a second graphics pipe (`pipe1`) on `gfx1151`.
This pipe can stop the GPU, mostly when a desktop or a game runs ([ROCm/amdgpu#251](https://github.com/ROCm/amdgpu/issues/251)).

**Fix:** Install Linux 7.3.11 or later, or Linux 7.4 or later. These versions disable `pipe1`.
If your distribution does not have one of these versions, use Linux 7.2.
Then restart the host.

**Check:** `uname -r` shows the new version, and `./crucible doctor` reports `PASS gfx-pipe1`.

## Verify with one request

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

Point OpenAI-compatible clients at base URL `http://127.0.0.1:8790/v1`.
Use the advertised model ID from `/v1/models` or an alias (`crucible`, `nemochonk`, `qwen4-prime`, `flash-next-ablit`).
For a live multi-model gateway and dashboard, see [Kiln](https://github.com/jaedync/crucible-kiln).

## Run as a service

Run `./crucible setup --service yes` inside `~/crucible` to save settings and install `crucible-server.service`.
Use `./crucible service install` to install the unit from an existing setup configuration; it runs `./crucible doctor --for start` before launch.

```sh
./crucible service status       # state, health, linger, and failure reason
./crucible service logs -f      # follow journal output
./crucible service start        # start the installed service
./crucible service restart      # restart after config changes
./crucible service stop
./crucible service disable      # stop and keep off at boot (keeps the unit file)
./crucible service uninstall    # stop and remove the unit file
```

`service install` turns on user linger so the service starts at boot. If the host refuses automatic linger, run `loginctl enable-linger "$USER"` (or with `sudo`).

## Uninstall

```sh
./crucible uninstall --yes
```

Uninstall removes the systemd unit, private ROCm runtime, and install folder.
Checkpoints in the default or external Hugging Face cache (`~/.cache/huggingface/hub` outside the install folder) stay on disk.
Add `--remove-models` to also delete legacy `models/` packs and setup-managed conversation caches.

## For an LLM agent

- Run `./crucible doctor` first and act only on checks that fail.
- Ask the user which model alias to install before downloading weights, then pass `--model ALIAS`.
- Request user permission before running `sudo` (system ROCm packages or `usermod`).
- Never edit kernel parameters, confirm setup's kernel prompt, or restart the host. Show the parameters and wait for the user to reboot.
- When starting `./crucible serve` in the background, log output to a file and verify `GET http://127.0.0.1:8790/health` returns HTTP 200 with `"status":"ok"`.

## More guides

- [Build and test](BUILD.md): compile the C++/HIP plugins and Rust binary from source.
- [Qwen 3.8 Flash Next](models/flash-next.md): EXL3 packs, YaRN `--layout` modes ([LONG_CONTEXT.md](LONG_CONTEXT.md)), and `--ngram16` ([NGRAM16.md](NGRAM16.md)).
- [Prime mode](PRIME.md) · [Abliterated mode](ABLITERATED.md) · [Conversation cache](CONVERSATION_CACHE.md).
- [OpenAI clients](OPENAI_CLIENTS.md) · [Remote access](REMOTE_ACCESS.md) · [Updates](UPDATES.md) · [Docker](DOCKER.md) · [Licenses](THIRD_PARTY.md).

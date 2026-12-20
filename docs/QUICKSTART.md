# Quick start: from a new machine to a running server

This guide sets up Crucible the way we run it every day:

- the **4.05 bpw pack** (the higher-quality pack),
- the n-gram table read from the SSD (`CRUCIBLE_PLE_HOST=1`),
- the conversation cache on the SSD (`--state-dir`), so a later turn or a restarted server continues without a full prefill,
- 4 sessions of 262,144 tokens, image input, and an OpenAI-compatible server on `127.0.0.1:8790`.

The 3.05 bpw pack (faster, lower quality), the 4.18 bpw pack (the quality of 4.05, slower) and the 16-bit
n-gram table are options at the end.

| | |
|---|---|
| Machine | Ryzen AI Max+ 395 with Radeon 8060S (gfx1151) and 128 GB of memory. A 96 GB machine (88 GiB to 120 GiB) runs the 3.05 pack with 2 sessions of 262,144 tokens. Other machines are not supported. |
| Download | About 107 GB (the 4.05 pack). The 3.05 pack is about 85 GB, the 4.18 pack about 122 GB. |
| Disk | About 110 GB for the pack (90 GB for 3.05, 125 GB for 4.18), plus up to 200 GiB (215 GB) for the conversation cache. Use an SSD. |
| Time | One command: the pack download, plus about 1 to 2 minutes (it downloads the server and six plugins). Steps 3 to 6 by hand: the download, plus a source build with ROCm 10.2+. |

## One command

Use ROCm 10.2+ for both the release engine and source builds. If the machine has no ROCm or runs an older system ROCm (such as 7.x), use the isolated private ROCm 10.2 runtime that setup offers below (`./crucible setup --private-runtime yes`):

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

The script downloads the release, checks its sha256 and starts `./crucible setup`. Setup asks a few questions.
Press Enter to take a default. It downloads the model (about 107 GB) and starts the server. The default install
folder is the folder `crucible` in your home folder, and the default port is 8790.

The installer checks the SHA-256 hash of the archive against `SHA256SUMS`.
It checks the size and hash of each file against `manifest.json`.
It installs the server at `build/crucible` and the plugins in `build/lib/`.
The prebuilt files need no compiler. For an existing installation, see [Updates](UPDATES.md).

Use `--source-build` to build from source. The installer still downloads the archive to check the tag commit.

What the one command checks for steps 1 and 2:

- The installer checks the tools (`git`, `curl`, `python3`, `sha256sum`) and the libraries of the engine.
  It does not install ROCm. It does not change the kernel command line (only setup can, after you type yes: see step 2).
- Setup then prints `[check] done: N of N checks without a failure`. The checks cover the Linux system, the ROCm version (10.2+ passes with no message; older or unknown versions print a warning and offer `./crucible setup --private-runtime yes`), `rocminfo` with `gfx1151`, access to `/dev/kfd` and a
  render node (the result of the `groups` check of step 1), 120 GiB or more of memory, and the GPU memory limit
  (`mem_info_gtt_total` is 130 GB or more, the check of step 2). They also cover free GPU memory, disk space, the state
  folder and the port.
- A check that fails prints what to fix. Setup then does not start the server. It still downloads the pack first,
  so do steps 1 and 2 before the one command.
- The checks do not look at the `pacman` package, the group names, the kernel parameter text or `amd_iommu`. They test
  the result. If every check passes, you do not need to run the check commands of steps 1 and 2 again.
- The checks cannot do the work of steps 1 and 2 by themselves: install ROCm (or let setup download the private runtime),
  and put the two parameters on the kernel command line (then restart). Setup can offer both. See the two sections below.

Setup also sends one test request ("Say hello.") when the server is ready. This is the same as step 7. It shows in the
server log as one request before yours. With the service, setup stops this first server and lets the service start the
server again, so the model loads twice. The log of each step is in `.crucible/`. The file `.crucible/setup-state.json`
holds the time of each step. The installer log has no times.

The pack goes to the folder `models/` in the install folder (change it with `--models-dir`), in the folder
`Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6`. Setup downloads it with the `hf download` command of step 5. If that folder
holds the whole pack already (every file of the index), setup does not download it again.

Setup asks one more question: "Install Crucible as a service?" The default is yes.
A service starts at boot and restarts after a fault.

To answer all questions in advance, add flags after `bash -s --`:

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash -s -- --yes --service yes --port 8790
```

- `--yes` takes the defaults and asks nothing.
- `--yes` alone does not install the service. Setup prints a hint line instead.
- `--service yes` or `--service no` answers the service question.
- `--port N` sets the server port. Use it when port 8790 is busy.
- `--dir FOLDER` sets the install folder. The folder must be new or empty. The installer refuses a folder that holds other files.
- `--models-dir FOLDER` names the folder of the model pack. If the pack is there, setup does not download it.
- `--no-state-dir` keeps the conversation cache in memory only. Nothing is saved at a stop. The stop messages then say
  that the cache is in memory only and is lost.

Setup uses `sudo` in one case only: the kernel parameters of step 2, after you type `yes`. It shows the exact commands first, makes a
backup of the file, and never restarts the machine. Any other answer changes nothing. `--yes` never applies this change. The installer asks
once before it runs `sudo` for a missing package, and it shows the exact command first. Setup never installs a system package.

### No ROCm on the machine

The best way is to install the current ROCm from your system (step 1). If the machine has no HIP runtime at all, setup offers
the other way. It asks once (the default is yes):

```text
No HIP runtime (ROCm) was found on this machine. Setup can download a private copy of the ROCm 10.2 runtime for Crucible:
134 MB from stable.repo.amd.com, into <install folder>/.crucible/rocm-runtime. It needs no root and changes no system package.
```

- The files come from AMD's own package index. Setup checks the sha256 of each file against a list that is in this release, and
  it uses a file only when it matches. Setup copies the license files of AMD into `rocm-runtime/licenses/`.
- It needs no root and changes no system package. The server then starts with `LD_LIBRARY_PATH` set to that folder. A ROCm that you
  install later on the system is used instead.
- `./crucible uninstall` removes it with the install folder (the plan names it).
- Script use: `./crucible setup --yes --private-runtime yes`. With `--yes` and no `--private-runtime`, setup downloads nothing and prints
  the two ways. `--private-runtime no` skips the question.
- It is for the release engine (the one command). A source build (`make`) needs the compiler of a system ROCm.

After the install, the server is ready. Go to step 7 to send a test request (use your port). The steps below are the
same install in single steps, for a person or an agent that does not use the script.

## Fast path: discover, pull, and serve

Use the unified `build/crucible` binary from `~/crucible` (or your source checkout) to browse models, pull weights, check local caches, and start serving. With the private ROCm runtime in `.crucible/rocm-runtime`, run `./crucible` for `models`, `pull`, `list`, and `serve`. The wrapper prepends `.crucible/rocm-runtime/lib` to `LD_LIBRARY_PATH` before it runs `build/crucible`. If `install.sh` started a Flash-Next server on port `8790`, stop it or pass `--port` before serving another model:

```sh
build/crucible models            # curated models, disk sizes, and host RAM fit (--json for scripts)
build/crucible pull qwen4        # download with live progress, ETA, and 16 GiB SSD reserve guard
build/crucible list              # cached checkpoints, sizes, and detected modifiers (--dir DIR, --json)
build/crucible serve qwen4       # serve by short alias, local path, or owner/repo[@rev]
build/crucible setup             # guided host check (GTT, NVMe temp, ROCm, TMPDIR) and model picker
```

- **Curated aliases:** `qwen4`, `qwen4-4.5`, `qwen4-5.05`, `flash-next`, `flash-next-96g`, `flash-next-4.18`, `nemochonk`, `inkling2`, `inkling2-5.10`, `glm5`, `glm5-91g`, `deepseek`, and `deepseek-1017`. `./crucible models` prints the same catalog from a source checkout.
- **Download controls:** `build/crucible pull` shows a single-line TTY progress bar (about 4 Hz) with file size, MB/s, ETA, and total percent. Piped or non-TTY output prints clean newline summaries with zero control codes. Pass `--limit-rate <MB/s>` to cap bandwidth. Before any download starts, Crucible checks remaining bytes plus a 16 GiB SSD safety reserve (`--force-space` overrides the reserve).
- **Guided setup:** `build/crucible setup` checks GPU GTT capacity, NVMe temperature, ROCm runtime, and `TMPDIR`. It filters the model picker to host RAM, prints safe defaults, and offers immediate launch. Pass `--check`, `--dry-run`, `--offline`, or `--model <alias>` for non-interactive runs.
- **Automatic SSD spillover and thermal protection:** On batched Qwen4 MoE and Flash-Next runs, Crucible enables `~/.cache/crucible/states` automatically when no opt-out or YaRN switch is set. It uses only a local non-tmpfs, non-ZFS volume with at least 48 GiB free. It caps the cache at `min(64 GiB, 25% of free space)` and keeps the 300 GiB/day wear guard active. Pass `--no-state-dir` to keep KV states in memory only. If the backing NVMe controller reaches 73 C, the engine pauses new background KV spills. Reads of cached states continue until the drive cools below 73 C.

## For an LLM agent that follows this guide

- Do the steps in order. Each step ends with a **Check**. Run it and compare the result.
- If a check fails, you may use only the fallback that the step names. If the fallback also fails, stop. Report the
  step, the command and its full output to the user. Do not try other changes.
- Step 1 needs `sudo`. Get permission before you use it. Use `sudo` nowhere else.
- Do not run any command of step 2, and do not answer `yes` to the kernel question of setup for the user. It changes the kernel
  command line, and an error there can stop the machine from starting. Show the user the parameters and the instructions,
  then wait for a confirmation that the machine has restarted. Never restart the machine yourself.
- The "One command" section does the work of steps 3 to 6 in one run. Steps 1 and 2 still come first: do them by
  hand, because the command does not install a system ROCm, and the kernel change needs the typed yes of the user. The setup checks of the
  command test the result of steps 1 and 2 (see "What the one command checks"). If you use the command, you can skip
  steps 3 to 6 and go to step 7. Setup sends its own test request.
- Step 6 runs the server until you stop it. Start it in the background as the step shows, and read its log.

## Step 1: ROCm, the HIP compiler and GPU access

Install ROCm 10.2+ for a source build or to use system ROCm directly. On systems with older ROCm (such as 7.x) or no system ROCm, use `./crucible setup --private-runtime yes` for an isolated ROCm 10.2 runtime.
The engine needs the HIP runtime. A source build (step 4) also needs the HIP compiler. It uses no ROCm libraries (no rocBLAS, no
hipBLAS). The tested system is Arch Linux with kernel 7.2.

On Arch Linux:

```sh
sudo pacman -Syu --needed base-devel git python hip-runtime-amd rocm-llvm rocminfo
```

`-Syu` also updates the rest of the system (Arch does not support a partial update). If the kernel was updated,
restart before step 2. These packages give the ROCm version of the Arch repository. For the newest ROCm, follow AMD's
instructions (https://rocm.docs.amd.com).

On another distribution, install the current ROCm with AMD's instructions for your distribution
(https://rocm.docs.amd.com). You need `rocminfo`, and `hipcc` for a source build.

Your user must be able to open the GPU. Run `groups`. If `render` or `video` is not in the list:

```sh
sudo usermod -aG render,video "$USER"
```

Then log out and log in again (or restart).

**Check:**

```sh
pacman -Q hip-runtime-amd                      # Arch: check installed HIP runtime version (ROCm 10.2+ or use --private-runtime yes)
/opt/rocm/bin/hipcc --version | head -1
/opt/rocm/bin/rocminfo | grep -m1 -o gfx1151   # expect: gfx1151
groups                                         # expect: render and video in the list
```

## Step 2: let the GPU use the memory

The GPU of Strix Halo uses the system memory. By default, Linux lets it use only part of it. The 4.05 pack with
4 long sessions needs most of the 128 GB. On a 96 GB machine, setup prints the values for its memory size.

First run the check at the end of this step. If it already shows the values, skip this step.

**Let setup do it.** When the GPU memory check of `./crucible setup` fails, setup finds your boot method (GRUB, systemd-boot or a
unified kernel image), prints the exact change (the old line, the new line and the commands), and asks. It applies the change with
`sudo` only after you type `yes`. Any other answer changes nothing, and `--yes` never applies it. Setup makes a backup of the file
(`FILE.crucible-bak-DATE`) first, restores it if a command fails, and never restarts the machine. You restart it, then run
`./crucible setup` again. If setup does not find exactly one boot file that matches this machine, it prints the change and stops.
The sections below are the same change by hand.

The test machine has these kernel parameters:

```text
amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

The test machine also has `amd_iommu=off`, and the GPU memory (UMA frame buffer) in the firmware setup is set to
512 MB. All reference runs used those two settings.

Add the two parameters to the kernel command line. Keep every parameter that is already there (see `cat /proc/cmdline`),
and do not add a parameter twice. Where the line is depends on how your system starts:

- systemd-boot with entry files: the `options` line of your entry in `/boot/loader/entries/`.
- GRUB: `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then `sudo grub-mkconfig -o /boot/grub/grub.cfg`.
- A unified kernel image (UKI): usually `/etc/kernel/cmdline`, then build the image again with your tool
  (for example `sudo mkinitcpio -P`).
- Another boot loader: see its documentation.

Keep a working boot entry until the new one starts. An error in the command line can stop the machine from starting.
Then restart.

**Check** (after the restart):

```sh
tr ' ' '\n' < /proc/cmdline | grep -E 'gttsize|pages_limit'
cat /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null   # expect one line: about 133000000000
```

The GPU can then use about 124 GiB of the 128 GiB. Do not run a desktop session or other large programs while the
server runs.

## Step 3: the code and the Python environment

Python 3.12 or newer is needed:

```sh
python3 -c 'import sys; print(sys.version_info >= (3, 12))'   # expect: True
```

```sh
git clone https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip install -U huggingface_hub
```

Run every later step in this folder, with the environment active. In a new terminal, run `cd crucible-strix-halo`
and `. .venv/bin/activate` again.

**Check:**

```sh
hf version
```

## Step 4: build the engine and unified binary

Building from source requires Rust (`cargo` 1.91 or newer) and the C++20/ROCm toolchain.

```sh
make && make crucible
```

The build uses one compile job by default. More jobs (`make -j2`) need more memory; see [BUILD](BUILD.md).

With a ROCm 10.2 compiler, `make` builds with plain `hipcc` (or CMake/Ninja builds the modular per-family plugins). `ALLOW_ROCM10=1` is still accepted and has no effect.

Fallback: if `make` stops with `argument facts drift` (another ROCm build), run `make SPLIT=0 && make crucible`. It builds with plain
`hipcc`, which takes longer. Please report the drift as an issue.

**Check:**

```sh
test -x build/engine/crucible && build/crucible --version   # expect: crucible 0.46.0 or newer
```

## Step 5: download the 4.05 pack

Read the [model license note](THIRD_PARTY.md#model-weights) first. The weights use the Qwen Community License 1.0.

Check the free disk space and memory first:

```sh
df -h .        # need 110 GB free here (the pack), plus 215 GB where the cache goes if you use step 6 as written
free -g        # expect: total 120 or more
```

```sh
PACK=4.05bpw_h6_ng6
CKPT="$PWD/models/Qwen3.8-Flash-Next-exl3-$PACK"
hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision "$PACK" --local-dir "$CKPT"
```

The download is about 107 GB. Fallback: if it stops, run the same command again. It continues.
Keep every file of the pack: the tokenizer files, all weight shards, `ngram_embedding.safetensors` and the MTP files.
Do not change, move or download the pack again while the server runs: the engine reads the n-gram table from the file.

`PACK` and `CKPT` exist only in this terminal. In a new terminal, run the first two lines again.

**Check:**

```sh
ls "$CKPT"/ngram_embedding.safetensors "$CKPT"/config.json "$CKPT"/tokenizer.json
du -sh --apparent-size "$CKPT"    # expect: 100G
```

## Step 6: start the server

```sh
mkdir -p ~/.cache/crucible/states
CRUCIBLE_PLE_HOST=1 CRUCIBLE_COMPACT_STATE=1 CRUCIBLE_PLE_FETCH=1 \
CRUCIBLE_DRAFT_HEAD=q2 CRUCIBLE_DRAFT_CHAIN=hc8,lead CRUCIBLE_PF_LAUNCH_ROWS=16384+128 \
nohup build/crucible serve "$CKPT" --engine build/engine/crucible \
  --streams 4 --ctx 262144 --prefill 4096 \
  --conversation-cache-mib 9700 --host-reserve-mib 11264 \
  --state-dir ~/.cache/crucible/states --state-disk-gib 200 \
  --vision --clamp-max-tokens --default-thinking on --max-body-mib 16 \
  > server.log 2>&1 &
```

The server is ready when `server.log` shows `Crucible is ready at http://127.0.0.1:8790`. The first start loads the
weights and can take a few minutes. To stop the server, run `kill %1` in the same terminal. From another terminal, find its process ID with
`pgrep -af 'crucible serve'` and stop it with `kill`.

What each part does:

| Part | Effect |
|---|---|
| `CRUCIBLE_PLE_HOST=1` | The n-gram table (39 GB) stays on the SSD. The engine reads the rows that it needs; the page cache keeps the frequent ones. |
| `CRUCIBLE_COMPACT_STATE=1` `CRUCIBLE_PLE_FETCH=1` | Compact sequence storage, and read hints for the n-gram table. |
| `CRUCIBLE_DRAFT_HEAD=q2` `CRUCIBLE_DRAFT_CHAIN=hc8,lead` | Faster drafts. They change the drafts only; the verify pass checks every draft. |
| `CRUCIBLE_PF_LAUNCH_ROWS=16384+128` | Prefill launches of 16,384 rows. This is the engine default; it is named here to match the speed table. |
| `--streams 4 --ctx 262144` | 4 sessions at the same time, each up to 262,144 tokens. |
| `--conversation-cache-mib 9700` | Memory for the states of earlier turns, so a later turn pays only for its new tokens. With `--conversation-cache-mib 0`, every turn prefills the whole conversation again. |
| `--state-dir ... --state-disk-gib 200` | States that leave the memory cache go to the SSD (at most 200 GiB), also at a stop. The folder can be on any disk and holds only the states (rules: docs/CONVERSATION_CACHE.md, "Where the state folder can be"). A guard limits the writes to 300 GiB per day. |
| `--vision` | Accepts images in requests. |
| `--clamp-max-tokens` | Lowers `max_tokens` to the room that is left instead of refusing the request. |
| `--default-thinking on` | The model thinks when a request does not say. This is the model's own default. |

If the server stops with an out-of-memory message, lower `--streams` or `--ctx`. The server needs no key on
`127.0.0.1`, and it has no TLS. Keep the default address, or read "Other machines and the API key" below
([security](../SECURITY.md)). At start, `build/crucible serve` checks GitHub Releases once every 12 hours (3-second timeout).
Interactive terminals offer an immediate verified update; non-interactive and `--systemd` runs print one notice line.
Pass `--no-update-check`, `--offline`, or `CRUCIBLE_NO_UPDATE_CHECK=1` to disable startup checks (see [Updates](UPDATES.md)).

**Check:**

```sh
grep -m1 'Crucible is ready at' server.log
curl -sS http://127.0.0.1:8790/health    # expect: {"status": "ok"}
```

## Run as a service

The service is a systemd user unit. It runs the server as your user. It starts at boot and restarts after a fault.
Use it instead of the manual start of step 6. If a server from step 6 runs, stop it first: two servers cannot use one port.
Run the commands in the folder of the install (the folder `crucible` in your home folder after the one command, or the folder of step 3).

Install it:

```sh
./crucible service install
```

The one command (with `--service yes`) does this for you. It also turns on linger (see "Start at boot").

`./crucible service install` needs the configuration that `./crucible setup` writes. If you did the steps by hand and never ran `./crucible setup`, the command prints "No configuration yet. Run ./crucible setup first." Run `./crucible setup`, then run the install again.

The command writes `~/.config/systemd/user/crucible-server.service`, enables it and starts it. It waits until the
model is loaded. The first load takes a few minutes. Do not copy the unit file by hand.

Before each start, the unit runs `./crucible doctor --for start`. If the GPU memory is in use or the port is busy,
the check waits up to 2 minutes. If a setting is wrong (for example the model folder is missing), the start stops with
a clear reason.

Commands:

```sh
./crucible service status       # state, restarts, health, and why it is down
./crucible service status --json
./crucible service logs -f      # the journal of the unit
./crucible service restart
./crucible service stop
./crucible service uninstall    # stops and removes the unit
```

After 4 failed starts in 15 minutes, systemd stops the restarts. `service status` then names the failed check. Fix the
cause, then run `./crucible service start`.

When the service is installed, `./crucible start` and `./crucible stop` use the service.

### Start at boot

A user service runs only while you are logged in, unless "linger" is on. `./crucible service install` (and the one
command with `--service yes`) turns linger on if it is off. If linger is on already, it does nothing. Check it with
`./crucible service status` (the line "Linger (start at boot)").

If the system refuses it, the tool prints a line for you. You can also run this once yourself:

```sh
loginctl enable-linger "$USER"
```

If that is refused too, run `sudo loginctl enable-linger "$USER"`. The service command never runs `sudo`.
`./crucible service uninstall` leaves linger on. To turn it off: `loginctl disable-linger`.

### Remove Crucible

To remove the service and the install folder, run this in the install folder:

```sh
./crucible uninstall --yes
```

The model packs stay on the disk. This holds for every pack folder in the models folder (4.05 and 3.05), also
when the models folder is inside the install folder. Add `--remove-models` to delete them too (about 107 GB for the
4.05 pack).

### Other machines and the API key

On `127.0.0.1` the server needs no key. To reach it from other machines, see [Remote access](REMOTE_ACCESS.md).
A server on another address needs an API key file. Setup makes it.

## Step 7: send a test request

With the one command, setup has sent one test request already (the reply "Hello!" is in its output). Send yours as
well to see the full reply.

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}],"max_tokens":2048}'
```

**Check:** the reply is JSON, and `choices[0].message.content` holds a short answer. With thinking on, the reply
also holds the model's reasoning. A `max_tokens` below 1,280 turns thinking off for that request.

To use Crucible from a client, set the base URL to `http://127.0.0.1:8790/v1`, the model to `crucible`, and any
API key. More in [OpenAI clients](OPENAI_CLIENTS.md).

To watch the engine live (requests, rates, memory, engine switch), see
[Kiln](https://github.com/jaedync/crucible-kiln), a dashboard and OpenAI-compatible gateway for Crucible.

The default prefill launch rows (`CRUCIBLE_PF_LAUNCH_ROWS=16384+128`) fit 4 sessions of 262K with `--vision` on the 4.05 pack (stage arena 2,174 MiB); `8192+128` uses 1,439 MiB and gives a slower cold prefill.

## Option: a long context (YaRN)

Setup offers three configurations by name. Each needs about the same GPU memory as the default.

| Name | Command | Sessions |
|---|---|---|
| default | `./crucible setup` | 4 of 262,144 tokens |
| long | `./crucible setup --layout long` | 1 of 524,288 tokens and 2 of 262,144 tokens |
| two long | `./crucible setup --layout two-long` | 2 of 524,288 tokens |

Above 262,144 tokens the engine uses YaRN. A request of 262,144 positions or fewer runs as in the default configuration.
A long configuration keeps the conversation cache in memory only: setup sets no state folder, because the server refuses
`--state-dir` with YaRN in this version. Do not give `--streams` or `--ctx` with `--layout long` or `--layout two-long`.
To go back, run `./crucible setup --layout default`. When the service runs, setup restarts it with the new settings.
You do not need to change `--max-body-mib`: the request size limit follows the context.

By hand, start the server of step 6 with the flags of the configuration instead of `--streams 4 --ctx 262144`, and
without `--state-dir` and `--state-disk-gib`:

- long: `--streams 3 --ctx 524288 --short-streams 2 --short-ctx 262144`
- two long: `--streams 2 --ctx 524288`

## Option: the 3.05 bpw pack

The 3.05 pack is about 85 GB and decodes faster, at a lower quality ([Quality](QUALITY.md)). Use
`PACK=3.05bpw_h5_ng5` in step 5 (the `du` check then shows about 80G). Step 6 is the same for this pack.

## Option: the 4.18 bpw pack

The 4.18 pack has the quality of the 4.05 pack and reads 14% more bytes per token, so it decodes more slowly.
It is about 122 GB and needs a 128 GB machine and 125 GB of free disk. Use `PACK=4.18bpw_h6_ng8` in step 5
(the `du` check then shows about 114G). Step 6 is the same for this pack.

## Option: the 16-bit n-gram table (experimental)

The 4.05 pack stores its n-gram table at 6 bits. A 16-bit copy from the original weights gave a 5.7% lower
KL divergence in our test. Decode speed changed between -1.3% (4 sessions) and +2.2% (code with speculation).

- It costs a 104.3 GB download and 102.4 GB of disk (207 GB during the build). Put `--out` on a large SSD, not in
  the repo folder.
- Stop the server first: the build needs 15.6 GB of free memory and takes about 26 minutes.
- The file does not fit in memory with the model, so the engine reads it from the SSD all the time.
- The steps are in [NGRAM16](NGRAM16.md). Then add
  `CRUCIBLE_PLE_BF16=/path/to/ngram16/ngram_embedding_bf16.safetensors` to the start command of step 6.
- A start with this setting does not reuse the cached conversation states of a start without it.

## When a step fails

| Problem | What to do |
|---|---|
| `hipcc: not found` or no `gfx1151` in `rocminfo` | Step 1 is not complete. Check that `/opt/rocm/bin` exists, and that `groups` shows `render` and `video` (log in again after `usermod`). |
| `make` stops with `argument facts drift` | Run `make SPLIT=0 && make crucible`. |
| The server stops at start with an out-of-memory message | Do the check of step 2. Close other programs that use memory. Try `--streams 2` or `--ctx 131072`. |
| The download stops | Run the same `hf download` command again. |
| `Address already in use` | Another server uses port 8790. Stop it, or add `--port 8791`. |
| `--state-dir` refuses the folder | See the rules in docs/CONVERSATION_CACHE.md ("Where the state folder can be"). The folder can be on any disk. Your home folder itself, a system folder and a folder that other users can write are refused. |
| `"$CKPT"` is empty | You are in a new terminal. Run the `PACK=` and `CKPT=` lines of step 5 again. |

Verified on Arch Linux with kernel 7.2 and ROCm 10.2. The commands of steps 3 to 7 match the configuration on the test machine. Please report a step that fails on your system as an issue.

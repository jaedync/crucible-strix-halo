# Quick start: from a new machine to a running server

This guide has two parts:

- **[One command](#one-command)** installs Crucible. You then choose a model that fits the memory of your machine.
- **Steps 1 to 7** do the same work by hand for one model, Qwen3.8-Flash-Next at 4.05 bpw. They use the settings that we run every day.

## Choose a model

| Memory of the machine | First choices | More models |
|---|---|---|
| 64 GB (56 GiB or more) | `qwen4` | `inkling2`, `qwen4-4.5`, `qwen4-5.05`, `inkling2-5.10` |
| 96 GB (88 GiB or more) | `nemochonk`, `qwen4` | the 64 GB list and `flash-next-96g` |
| 128 GB (120 GiB or more) | `nemochonk`, `qwen4` | every model: also `glm5`, `glm5-91g`, `deepseek`, `deepseek-1017`, `flash-next`, `flash-next-4.18` |

`./crucible models` prints the disk size and the repository of each model, and shows which models fit your machine.
The class comes from the memory that Linux reports. Keep the UMA frame buffer in the firmware setup at 512 MB:
a larger value takes that memory away from the class.
The published speeds come from a 128 GB machine. The 64 GB class comes from the size of the model files and the memory plan of the server.

| | |
|---|---|
| Machine | Ryzen AI Max+ 395 with Radeon 8060S (gfx1151) and 64, 96 or 128 GB of memory. |
| Download | The install is the server and its plugins only. A model is 16 to 125 GB. DeepSeek is about 330 GB. |
| Disk | The size of the model, plus the conversation cache if you turn it on (up to 200 GiB). Use an SSD. |
| ROCm | 10.2 or newer from your system, or the private runtime that setup downloads (134 MB). |

## One command

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

The script puts the release in `~/crucible`. It checks the machine, runs `./crucible doctor` (read only) and lists the models
that fit. It downloads no model file. Then choose a model:

```sh
cd ~/crucible
./crucible models             # the models, their disk sizes and their fit on this machine
./crucible serve nemochonk    # download the model one time, then serve it on 127.0.0.1:8790
```

On a 64 GB machine, use `./crucible serve qwen4`.

If the machine has no ROCm 10.2 or newer, run `./crucible setup --private-runtime yes` first
(see [No ROCm on the machine](#no-rocm-on-the-machine)).

### Setup: save the settings and install a service

`./crucible serve` runs in your terminal and saves nothing. `./crucible setup` does more. It asks for the model, the port and the
network access, checks the machine, downloads the model, saves the settings in `.crucible/`, starts the server and sends one test request.
It can also install the service that starts at boot.

```sh
./crucible setup                                       # asks each question; press Enter to take a default
./crucible setup --yes --model qwen4 --service yes     # asks nothing
./crucible setup --yes --model none                    # saves the settings and downloads no model
```

- `--model ALIAS` names the model. With `--yes` and no saved model, setup takes the first choice of the table above.
- `--pack 3.05`, `--pack 4.05` and `--pack 4.18` still work. They name `flash-next-96g`, `flash-next` and `flash-next-4.18`.
- `--service yes` or `--service no` answers the service question. `--yes` alone does not install the service.
- `--port N` sets the server port. Use it when port 8790 is busy.
- `--models-dir FOLDER` names the folder for the model files. The default is the Hugging Face cache
  (`HF_HUB_CACHE`, or `~/.cache/huggingface/hub`). `./crucible pull`, `serve` and `setup` share that cache, so a model is downloaded one time.
  A Flash-Next pack that is complete in `models/` of the install folder is used from there.
- `--state-dir DIR` keeps conversations on an SSD. `--no-state-dir` keeps them in memory.
- `--abliterated yes` adds the [abliterated mode](ABLITERATED.md) to `nemochonk`, `qwen4`, `qwen4-5.05`, `flash-next` or
  `flash-next-96g`. It is off by default.
- `--nemo-trunk full-k54` downloads the [`full-k54` trunk](models/nemochonk.md#4-optional-sidecars) of `nemochonk` (1.88 GB).
- `--layout` and `--ngram16` are options of the Flash-Next models only.
- `--ngram16`, and `--abliterated` on a Qwen model, make a Python environment (`.venv`). Every other setup needs only the
  Python of your system.

At the end, setup prints the base URL and the model IDs of the server (`Models: ...`). A client can also use the short alias
of the model, for example `nemochonk`, `qwen4-prime` or `flash-next-ablit`.

If a check of the hardware fails, setup stops before the download and prints the fix. Add `--download-anyway` to download first.
The log of each step is in `.crucible/`, and `.crucible/setup-state.json` holds the time of each step.
With the service, setup stops its test server and lets the service start the server again, so the model loads twice.

### Install and set up in one line

Add options after `bash -s --`:

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash -s -- --model qwen4
```

- `--model ALIAS` installs Crucible, downloads that model and sets it up. `--model none` downloads no model.
- `--setup` starts `./crucible setup` after the install, and setup asks for the model.
- `--pack 3.05`, `--pack 4.05` or `--pack 4.18` does the same for a Flash-Next model.
- `--dir FOLDER` sets the install folder. The folder must be new or empty. The installer refuses a folder that holds other files.
- `--dry-run` shows the plan and the machine checks, and changes nothing.
- Every other option goes to `./crucible setup`, so it needs `--setup`, `--model` or `--pack`.

### What the installer checks

- It checks the SHA-256 hash of the archive against `SHA256SUMS`, and the size and hash of each file against `manifest.json`.
  It installs the server at `build/crucible` and the plugins in `build/lib/`. The prebuilt files need no compiler.
  Use `--source-build` to build from source. For an existing installation, see [Updates](UPDATES.md).
- It checks the tools (`git`, `curl`, `python3`, `sha256sum`) and the libraries of the engine. It asks once before it runs `sudo` for a
  missing package, and it shows the exact command first.
- `./crucible doctor` checks the Linux system, the ROCm version, access to `/dev/kfd` and a render node, the system memory, the GPU memory
  limit (step 2), the free GPU memory, the disk space and the port. A check that fails prints what to fix.
- Two repairs need you: ROCm (step 1, or the private runtime) and the two kernel parameters (step 2, then a restart).

Setup uses `sudo` in one case only: the kernel parameters of step 2, after you type `yes`. It shows the exact commands first, makes a
backup of the file, and never restarts the machine. Any other answer changes nothing. `--yes` never applies this change.
Setup never installs a system package.

### No ROCm on the machine

Install the current ROCm from your system (step 1), or let `./crucible setup` download a private copy. If the machine has no
supported HIP runtime, setup asks once (the default is yes):

```text
No HIP runtime (ROCm) was found on this machine. Setup can download a private copy of the ROCm 10.2 runtime for Crucible:
134 MB from stable.repo.amd.com, into <install folder>/.crucible/rocm-runtime. It needs no root and changes no system package.
```

- The files come from AMD's own package index. Setup checks the sha256 of each file against a list that is in this release, and
  it uses a file only when it matches. Setup copies the license files of AMD into `rocm-runtime/licenses/`.
- It needs no root and changes no system package. The server then starts with `LD_LIBRARY_PATH` set to that folder. A ROCm that you
  install later on the system is used instead.
- `./crucible uninstall` removes it with the install folder (the plan names it).
- To get the runtime only, run `./crucible setup --yes --model none --private-runtime yes`. `./crucible serve` then uses it. With `--yes` and no `--private-runtime`, setup downloads nothing and prints
  the two ways. `--private-runtime no` skips the question.
- It is for the release engine (the one command). A source build (`make`) needs the compiler of a system ROCm.

When a server runs, go to step 7 to send a test request (use your port).

## Models: list, pull and serve

```sh
./crucible models            # the models, disk sizes, and their fit on this machine (--json for scripts)
./crucible pull qwen4        # download with progress, ETA, and a 16 GiB SSD reserve
./crucible list              # the models on the disk (--dir DIR, --json)
./crucible serve qwen4       # serve by alias, local path, or owner/repo[@rev]
```

`./crucible` runs the binary `build/crucible` for `pull`, `list` and `serve`. It adds the private ROCm runtime
(`.crucible/rocm-runtime`) to `LD_LIBRARY_PATH` when that runtime is installed. With a system ROCm, you can also call
`build/crucible` directly. Its `build/crucible setup` command checks the host and starts a model without saved settings.

- **Aliases:** `qwen4`, `qwen4-4.5`, `qwen4-5.05`, `flash-next`, `flash-next-96g`, `flash-next-4.18`, `nemochonk`, `inkling2`, `inkling2-5.10`, `glm5`, `glm5-91g`, `deepseek`, and `deepseek-1017`.
- **Downloads:** `pull` continues a stopped download. `--limit-rate 60M` limits the speed. Before a download starts, Crucible checks
  the free disk space plus a 16 GiB reserve (`--force-space` skips the reserve).
- **One port:** stop a server that uses port `8790`, or give `--port`, before you serve a second model.
- **Conversations on the disk:** `serve` keeps them in memory unless you give `--state-dir DIR`. The daily write limit is 300 GiB.
  Use `--state-disk-max-temp-c 75` to pause writes at 75 °C. The default is 0 (off).
  See [SSD wear](CONVERSATION_CACHE.md#ssd-wear) for read-only and unlimited writes.

## For an LLM agent that follows this guide

- Do the steps in order. Each step ends with a **Check**. Run it and compare the result.
- If a check fails, you may use only the fallback that the step names. If the fallback also fails, stop. Report the
  step, the command and its full output to the user. Do not try other changes.
- Step 1 needs `sudo`. Get permission before you use it. Use `sudo` nowhere else.
- Do not run any command of step 2, and do not answer `yes` to the kernel question of setup for the user. It changes the kernel
  command line, and an error there can stop the machine from starting. Show the user the parameters and the instructions,
  then wait for a confirmation that the machine has restarted. Never restart the machine yourself.
- For a prebuilt install, use the "One command" section in place of steps 3 to 6, then go to step 7. The one command downloads no
  model: ask the user which model to use, and name it with `--model`. Steps 1 and 2 still come first, because the command does not
  install a system ROCm, and the kernel change needs the typed yes of the user. `./crucible doctor` tests the result of steps 1 and 2.
- Step 6 runs the server until you stop it. Start it in the background as the step shows, and read its log.

## Steps by hand: Qwen3.8-Flash-Next at 4.05 bpw

Steps 1 and 2 apply to every model. Steps 3 to 6 build the server from source and start the 4.05 bpw pack with these settings:

- the n-gram table read from the SSD (`CRUCIBLE_PLE_HOST=1`),
- the optional SSD conversation cache (`--state-dir`) for reuse across restarts,
- 4 sessions of 262,144 tokens, image input, and an OpenAI-compatible server on `127.0.0.1:8790`.

They need a 128 GB machine, 110 GB of free disk for the pack and up to 200 GiB (215 GB) for the conversation cache. A 96 GB machine
runs the 3.05 bpw pack with 2 sessions of 262,144 tokens. The 3.05 bpw pack (faster, lower quality), the 4.18 bpw pack (the quality of
4.05, slower) and the 16-bit n-gram table are options at the end.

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
| `--conversation-cache-mib 9700` | Explicit budget for this configuration. The paged Qwen4 and Flash-Next pool can reuse prefixes with a separate host cache of 0 MiB. |
| `--state-dir ... --state-disk-gib 200` | States that leave the memory cache go to the SSD (at most 200 GiB), also at a stop. The folder can be on any disk and holds only the states (rules: docs/CONVERSATION_CACHE.md, "Where the state folder can be"). A guard limits the writes to 300 GiB per day. |
| `--vision` | Accepts images in requests. |
| `--clamp-max-tokens` | Lowers `max_tokens` to the room that is left instead of refusing the request. |
| `--default-thinking on` | The model thinks when a request does not say. This is the model's own default. |

If the server stops with an out-of-memory message, lower `--streams` or `--ctx`. The server needs no key on
`127.0.0.1`, and it has no TLS. Keep the default address, or read "Other machines and the API key" below
([security](../SECURITY.md)). Use `--update-check` or `CRUCIBLE_UPDATE_CHECK=1` for [startup release checks](UPDATES.md).
The default is off.

**Check:**

```sh
grep -m1 'Crucible is ready at' server.log
curl -sS http://127.0.0.1:8790/health    # expect: {"status": "ok"}
```

## Run as a service

The service is a systemd user unit. It runs the server as your user. It starts at boot and restarts after a fault.
Use it instead of the manual start of step 6. If a server from step 6 runs, stop it first: two servers cannot use one port.
Run the commands in the folder of the install (the folder `crucible` in your home folder after the one command, or the folder of step 3).
The service runs the model that `./crucible setup` saved. To change it, run `./crucible setup --model ALIAS`.

Install it:

```sh
./crucible service install
```

`./crucible setup --service yes` does this for you. It also turns on linger (see "Start at boot").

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

A user service runs only while you are logged in, unless "linger" is on. `./crucible service install` (and
`./crucible setup --service yes`) turns linger on if it is off. If linger is on already, it does nothing. Check it with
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

The model files stay on the disk. This holds for the Hugging Face cache and for the Flash-Next packs in the models folder, also
when the models folder is inside the install folder. Add `--remove-models` to delete the packs in the models folder too. The command
prints the path of a model that stays in the Hugging Face cache.

### Other machines and the API key

On `127.0.0.1` the server needs no key. To reach it from other machines, see [Remote access](REMOTE_ACCESS.md).
A public address needs an API key file. Make it with `./crucible api-key`, then give it to the server:

```sh
./crucible api-key                                                          # makes ~/.config/crucible/api-key and prints the path only
./crucible serve qwen4 --api-key-file ~/.config/crucible/api-key            # a server that you start by hand
./crucible setup --api-key                                                  # the saved settings and the service
```

## Step 7: send a test request

`./crucible setup` has sent one test request already (the reply "Hello!" is in its output). Send yours as
well to see the full reply.

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}],"max_tokens":2048}'
```

**Check:** the reply is JSON, and `choices[0].message.content` holds a short answer. With thinking on, the reply
also holds the model's reasoning. Use `--thinking-answer-room N` to reserve N tokens for the answer.

To use Crucible from a client, set the base URL to `http://127.0.0.1:8790/v1`, the model to `crucible`, and any
API key. More in [OpenAI clients](OPENAI_CLIENTS.md).

To watch the engine live (requests, rates, memory, engine switch), see
[Kiln](https://github.com/jaedync/crucible-kiln), a dashboard and OpenAI-compatible gateway for Crucible.

The default prefill launch rows (`CRUCIBLE_PF_LAUNCH_ROWS=16384+128`) fit 4 sessions of 262K with `--vision` on the 4.05 pack (stage arena 2,174 MiB); `8192+128` uses 1,439 MiB and gives a slower cold prefill.

## Option: a long context (YaRN)

For a Flash-Next model, setup offers three configurations by name. Each needs about the same GPU memory as the default.

| Name | Command | Sessions |
|---|---|---|
| default | `./crucible setup --model flash-next` | 4 of 262,144 tokens |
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

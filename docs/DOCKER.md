# Docker

The [Dockerfile](../Dockerfile) builds the engine for gfx1151 from a pinned release tag and installs the HTTP server.
The image holds no model. Mount an EXL3 pack as a volume.

## Prebuilt image from GHCR

Pull a prebuilt runtime image for gfx1151 from GitHub Container Registry instead of building from source:

```sh
podman pull ghcr.io/jaedync/crucible-strix-halo:v0.63.0
```

[Dockerfile.ghcr](../Dockerfile.ghcr) packages the verified release archive (`crucible` and all eight gfx1151 plugins) on `ubuntu:24.04` with `amdrocm-runtime10.2` (ROCm 10.2).
The image holds no model weights.
Mount a local model folder at `/models` as read-only (`:ro`).
The GitHub Actions workflow publishes `ghcr.io/jaedync/crucible-strix-halo:<tag>` for each release tag.
It also updates `ghcr.io/jaedync/crucible-strix-halo:latest` for the newest non-prerelease release.

### Rootless Podman

```sh
podman run --rm --name crucible \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups \
  --shm-size=4g --ulimit memlock=-1:-1 \
  --cap-drop=ALL --security-opt no-new-privileges \
  --security-opt seccomp=unconfined \
  -v "$CKPT":/models:ro \
  -p 127.0.0.1:8790:8790 \
  ghcr.io/jaedync/crucible-strix-halo:v0.63.0 \
  /models --host 0.0.0.0 --port 8790 --ctx 262144
```

### Docker

```sh
docker run --rm --name crucible \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --user "$(id -u):$(id -g)" \
  --shm-size=4g --ulimit memlock=-1:-1 \
  --cap-drop=ALL --security-opt no-new-privileges \
  --security-opt seccomp=unconfined \
  -v "$CKPT":/models:ro \
  -p 127.0.0.1:8790:8790 \
  ghcr.io/jaedync/crucible-strix-halo:v0.63.0 \
  /models --host 0.0.0.0 --port 8790 --ctx 262144
```

### User, group, and GPU device permissions

- The image sets no `USER` instruction, matching [Dockerfile](../Dockerfile).
- With rootless Podman, container UID 0 maps to your host user. Pass `--group-add keep-groups` to carry your host `video` and `render` groups to `/dev/kfd` and `/dev/dri`.
- Omit `--user` with rootless Podman so mounted model folders and `--api-key-file` keep your host user ownership.
- With Docker, pass numeric `--group-add` IDs for the host `video` and `render` groups.
- Add `--user "$(id -u):$(id -g)"` with Docker to run as your non-root host user.
- All files under `/opt/crucible` are world-readable, and the binary and plugins are world-executable. Non-root runs need no write access to `/opt/crucible`.
- On SELinux-enforcing hosts (Fedora, Fedora Atomic, Bazzite, RHEL), append `,z` to every bind mount (for example `-v "$CKPT":/models:ro,z` and `-v ~/.config/crucible/api-key:/run/crucible-api-key:ro,z`).
- For the Flash-Next speed-table options, see [Run](#run). Replace `crucible:v0.63.0` with `ghcr.io/jaedync/crucible-strix-halo:v0.63.0`.

## Tested setup

| Item | Version |
|---|---|
| Machine | Framework Desktop, Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB |
| Host | Ubuntu 26.04.1 LTS, kernel 7.0.0-42-generic, in-tree amdgpu driver |
| Host ROCm | None. ROCm is only in the image. |
| Image ROCm | 10.2 (build: `rocm/dev-ubuntu-24.04:10.2.0-full`, run: `ubuntu:24.04` with `amdrocm-runtime10.2`) |
| Docker | 29.1.3 |
| Crucible | `v0.63.0` (`CRUCIBLE_VERSION` default; initial Ubuntu 26.04.1 host GPU check ran `v0.32.0`, pack `4.05bpw_h6_ng6`) |

Each release image build checks `ldd` across `crucible` and all eight plugins.
The GHCR release workflow also runs a non-root container smoke test (`crucible setup --check` on ROCm 10.2) before publishing.

## Build

```sh
docker build -t crucible:v0.63.0 .
```

The Docker build uses the tag in `CRUCIBLE_VERSION`. You can build the image on a CPU.
The runtime image contains native C++/HIP and Rust code: the `crucible` server and eight gfx1151 plugins.
CMake and Ninja build the plugins:

- [Flash-Next](models/flash-next.md): `libcrucible_flashnext.so`
- [Qwen4](models/qwen4.md) ([design](QWEN4.md)): `libcrucible_qwen4.so`
- [GLM-5.3-Flash](models/glm5.md) ([design](GLM5.md)): `libcrucible_glm5next.so`
- [Inkling-2-Mini](models/inkling2.md): `libcrucible_inkling2.so`
- [DeepSeek-V4.1-Flash](models/deepseek.md) ([design](DEEPSEEK_V41_DESIGN.md)): `libcrucible_deepseekv41.so`
- [NemoChonk-Nano-95B-A7B](models/nemochonk.md) ([design](NEMOCHONK_DESIGN.md)): `libcrucible_nemochonk.so`
- [Muse-Glimmer-1.5-30B](models/muse-glimmer.md): `libcrucible_muse_glimmer.so`
- [Hy4.1-flash](models/hy4flash.md): `libcrucible_hy4flash.so`

The server uses `config.json` (or `params.json` for NemoChonk) from the mounted model to select the plugin.

These build arguments change the defaults:

| Argument | Default | Content |
|---|---|---|
| `CRUCIBLE_VERSION` | `v0.63.0` | The release tag to build |
| `BUILD_JOBS` | `1` | Parallel HIP compiles. Each compile needs some GB of RAM. |
| `ROCM_IMAGE` | `docker.io/rocm/dev-ubuntu-24.04:10.2.0-full` | Digest-pinned base image for the engine build stage |
| `RUNTIME_IMAGE` | `docker.io/library/ubuntu:24.04` | Digest-pinned runtime base image; verifies AMD's HTTPS signing key before installing `amdrocm-runtime10.2` |

Example: `docker build --build-arg BUILD_JOBS=2 -t crucible:v0.63.0 .`

## Model

Read the [model license note](THIRD_PARTY.md#model-weights) first.
Download a self-contained pack directory into `$CKPT` (for example, the 4.05 bpw Flash-Next pack, ~107 GB):

```sh
PACK=4.05bpw_h6_ng6
CKPT="$PWD/models/Qwen3.8-Flash-Next-exl3-$PACK"
hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision "$PACK" --local-dir "$CKPT"
```

Do not bind-mount a single `snapshots/<commit>` folder from `~/.cache/huggingface/hub` alone, because Hugging Face cache snapshots use relative symlinks (`../../blobs/...`) that break outside the repo cache directory.
For other models and packs, see [Choose a model](QUICKSTART.md#choose-a-model) and [Qwen 3.8 Flash Next](models/flash-next.md).

## Run

This run line pins the speed-table layout from the [main README](../README.md): the `-e` variables match `./crucible start`, and the CLI flags pin the explicit table configuration (`tools/crucible_cli/measured.py`; a test checks this page against it).

```sh
docker run --rm --name crucible \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --user "$(id -u):$(id -g)" \
  --shm-size=4g --ulimit memlock=-1:-1 \
  --cap-drop=ALL --security-opt no-new-privileges \
  --security-opt seccomp=unconfined \
  -e CRUCIBLE_PLE_HOST=1 -e CRUCIBLE_COMPACT_STATE=1 -e CRUCIBLE_PLE_FETCH=1 \
  -e CRUCIBLE_DRAFT_HEAD=q2 -e CRUCIBLE_DRAFT_CHAIN=hc8,lead -e CRUCIBLE_PF_LAUNCH_ROWS=16384+128 \
  -e CRUCIBLE_EXACT_RESUME=1 -e CRUCIBLE_TWIN=1 \
  -v "$CKPT":/models/pack:ro \
  -p 127.0.0.1:8790:8790 \
  crucible:v0.63.0 \
  /models/pack --host 0.0.0.0 --port 8790 --streams 4 --ctx 262144 --prefill 4096 \
  --conversation-cache-mib 9700 --host-reserve-mib 11264 --vision
```

- The image runs `crucible serve`, not `./crucible start`. The `-e` variables match the Flash-Next environment that `./crucible start` sets, and the CLI flags pin the explicit speed-table layout (`tools/crucible_cli/measured.py`). The service also sets `--default-thinking on` and a state folder; add them if you want them.
  `--clamp-max-tokens` is on by default (`--no-clamp-max-tokens` turns it off).
- The line is the layout of the speed table: the 4.05 pack, 4 sessions of 262,144 tokens, images on. For less memory, lower `--streams` or `--ctx` and keep the other words.
- The example explicitly sets a 9,700 MiB cache budget. Qwen4 and Flash-Next normally share prefixes in the paged KV pool.
  Their separate host cache defaults to 0 MiB, or 2,048 MiB with serial execution, fixed short slots or a loop adapter.
- `CRUCIBLE_DRAFT_HEAD` and `CRUCIBLE_DRAFT_CHAIN` change the drafts only. The verify pass checks every draft, so the tokens do not change.
- `CRUCIBLE_TWIN=1` (it needs `CRUCIBLE_EXACT_RESUME=1`): when several sessions send the same new prompt, one session prefills it
  and the others copy its state. Each session gets the tokens of the prompt alone.
- `--device /dev/kfd --device /dev/dri` give the container access to the GPU.
- `--group-add` adds the numeric IDs of the host groups `video` and `render`. The names in the image can have other IDs.
- `--cap-drop=ALL` and `--security-opt no-new-privileges` drop Linux capabilities and block privilege escalation. Keep `--security-opt seccomp=unconfined` only for ROCm seccomp compatibility.
- With vision on, the server writes image pixels to `/dev/shm` (`11.1 MB` per `2560x1440` image; the default 64 MB holds 4 images). Use `--shm-size=4g` (matching `./crucible doctor`, which warns below `2.0 GiB`). Do not use `--ipc=host`, because it shares the host IPC namespace. Larger requests spill to the container temp folder.
- The arguments after the image name go to `crucible serve`. The first argument is the pack directory in the container.
- `--host 0.0.0.0` is necessary in the container, because Docker forwards the port to the container address.
- `-p 127.0.0.1:8790:8790` publishes the port to your own machine only. Keep this form.
- `--name crucible` gives the container a name for the stop command (see [Stop](#stop)).

Without Docker, run the server from the install folder with `build/crucible serve`.
Pass the model folder and the server options to that command (add `--engine build/engine/crucible` only for a standalone source build).
Set `CRUCIBLE_PLE_HOST=1` first to keep the n-gram table on the host.
Or use the launcher: `./crucible api-key`, then `./crucible setup --bind 0.0.0.0 --api-key`.

### The key rule in the image

A key is required for a public address, except in the Docker image.
The image sets `CRUCIBLE_CONTAINER_OPEN_BIND=1`. With it, the server accepts `--host 0.0.0.0` (or `--host ::`) with no key,
so the line above works without a key file. Private addresses also need no key, as on the host.
Public, reserved and mapped IPv6 addresses still need a key file.
The server prints one `WARNING` line at start when it runs with no key in the container.
The switch works only inside a container. The server checks that the file `/.dockerenv` (Docker) or
`/run/.containerenv` (Podman) exists. On a host without one of these files, the switch does nothing, and a start on
`0.0.0.0` with no key exits with code 2. Do not set `CRUCIBLE_CONTAINER_OPEN_BIND=1` on a host.

**Do not use `--network host` with no key.** With `--network host`, the container shares the network of the host.
`--host 0.0.0.0` then opens the port `8790` on every address of the host, and `-p` does not limit it.
Anyone who can reach the host can send requests with no key. Use `-p 127.0.0.1:8790:8790` with the default network,
or make a key file (see below).

A published port on all addresses is an open server. `-p 8790:8790` publishes the port on every address of the host,
and Docker rules can go around the firewall of the host. Anyone who can reach the port can send requests with no key.
Do not use `-p 8790:8790` with no key. Use `-p 127.0.0.1:8790:8790`, or use a key.

### DNS rebinding with no key

Without `--api-key-file`, the server allows only `localhost`, `127.0.0.1`, and `[::1]` by default, even when bound to `0.0.0.0` or `::`.
The server refuses any other `Host` header with HTTP `403`, which blocks browser DNS rebinding.

- Behind a reverse proxy or container DNS name, set `-e CRUCIBLE_ALLOWED_HOSTS=<proxy>,localhost,127.0.0.1,[::1]` before the image name (or pass `--allowed-host`).
- For keyed access from any `Host` name, mount a key file and pass `--api-key-file` (see below).

A Host list blocks browser DNS rebinding, not a client that sends an allowed `Host` header.

A key is optional in the container. To reach the port from another machine, make a key file and mount it.
Use the full run line above for the measured configuration. Add the key mount and options shown below:

```sh
mkdir -p -m 700 ~/.config/crucible
( umask 077; printf 'crucible-%s\n' "$(openssl rand -base64 32)" > ~/.config/crucible/api-key )
chmod 600 ~/.config/crucible/api-key
docker run --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --user "$(id -u):$(id -g)" \
  --shm-size=4g --ulimit memlock=-1:-1 \
  --cap-drop=ALL --security-opt no-new-privileges \
  --security-opt seccomp=unconfined \
  -v "$CKPT":/models/pack:ro \
  -v ~/.config/crucible/api-key:/run/crucible-api-key:ro \
  -p 8790:8790 \
  crucible:v0.63.0 \
  /models/pack --host 0.0.0.0 --port 8790 --ctx 32768 --api-key-file /run/crucible-api-key
```

- Run `chmod 600 ~/.config/crucible/api-key` after writing so an existing file with looser permissions does not fail startup (exit code 78).
- With `--api-key-file`, every request but `GET /health` needs the key, also when the switch is set.
- The server refuses a key file that belongs to another user than the one that runs it (exit code 78). `--user` makes
  the container user the owner of the mounted file. With rootless podman the container user root is your user,
  so omit `--user`.
- The server has no TLS. Put a reverse proxy in front of it (see [Remote access](REMOTE_ACCESS.md)).

The server binds its port only after the engine is ready. Then `GET /health` answers `200`.
Test a request (omit the `Authorization` header when running without `--api-key-file`):

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $(cat ~/.config/crucible/api-key)" \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":32}'
```

## Qwen4

The same image serves `Qwen/Qwen4-35B-A3B-FP8` and the Qwen4 EXL3 checkpoint (see [Qwen4](QWEN4.md)). Mount the
checkpoint directory in place of the pack. The server finds Qwen4 in its `config.json`, loads
`libcrucible_qwen4.so` in-process, and serves the model ID `qwen4-35b-a3b`. The image sets `CRUCIBLE_PLE_HOST=1`, so the
n-gram table stays on the host.

Fresh Qwen4 EXL3 checkpoints need `mtp_fc_hidden_bf16.safetensors` inside the checkpoint folder.
By default, `crucible serve` writes that file on first start, which fails with `Read-only file system` on a `:ro` mount.
Before mounting `:ro`, either run `./crucible fetch-mtp "$QWEN4_CKPT"` (or `build/crucible fetch-mtp "$QWEN4_CKPT"`) on the host, mount `:rw` on the first start only, or pass `--no-auto-mtp` (or `--dflash`).

```sh
docker run --rm --name crucible \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --user "$(id -u):$(id -g)" \
  --shm-size=4g --ulimit memlock=-1:-1 \
  --cap-drop=ALL --security-opt no-new-privileges \
  --security-opt seccomp=unconfined \
  -v "$QWEN4_CKPT":/models/qwen4:ro \
  -p 127.0.0.1:8790:8790 \
  crucible:v0.63.0 \
  /models/qwen4 --host 0.0.0.0 --port 8790 --ctx 262144
```

- Without `--ctx`, the server defaults to 262,144 tokens (auto-fitted down when UMA memory is tight). The model's native limit is 1,048,576.
- The draft environment variables above are for Flash-Next packs.
- Qwen4, Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Mistral 5 Nano and Hy4.1-flash enable vision by default if the image encoder runs and fits in memory.
  Use `--no-vision` to disable vision. Use `--vision` to require it.
- Muse-Glimmer starts in text mode. For still images, use `--vision` with one or more batch streams.

## Stop

- Stop the container with `docker stop -t 130 crucible`. The server saves its conversation states first, so a stop
  can take up to two minutes. The Docker default (10 s) kills the engine during the save, and the states are lost.
- A run without `-d` stays in the foreground: Ctrl-C in that terminal stops it the same way. When the terminal or the
  SSH link closes, the container can keep running. Find it with `docker ps`.
- Without `--name crucible`, take the container ID from `docker ps`: `docker stop -t 130 CONTAINER`.
- Do not stop the engine process inside the container. Stop the container.

## Updates

The image sets `CRUCIBLE_NO_UPDATE_CHECK=1` and `CRUCIBLE_CONTAINER_OPEN_BIND=1`. Both settings suppress startup release checks.
For a new release, pull the new GHCR tag or build the image again with a new `CRUCIBLE_VERSION`. Host `./crucible update` does not apply inside a container image.

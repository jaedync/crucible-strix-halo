# Run GLM 5.3 Flash

Run `GLM-5.3-Flash` in EXL3 on `128 GB` unified memory.
The plugin supports `1M` context, vision, unified paged KV, and MTP-3 speculative decoding.

## 1. Install Crucible

Install Crucible and open the install folder:

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
cd ~/crucible
```

If the host lacks system ROCm 10.2, install the private runtime (`134 MiB`, `434 MB` unpacked) first:

```sh
./crucible setup --yes --model none --private-runtime yes
```

## 2. Choose a pack and serve

| Alias | Pack | Disk size | Memory |
| --- | --- | ---: | --- |
| `glm5` (default) | EXL3 `2.60 bpw` (`turboderp`) | `109 GB` | `128 GB` |
| `glm5-91g` | EXL3 `91 GB` (`2.32 bpw`, measured in README) | `98 GB` | `128 GB` |

Start the server in a terminal. The first run downloads the pack once:

```sh
./crucible serve glm5-91g
```

Run `./crucible serve glm5` to use the `2.60 bpw` pack.
Pass `--ablate <sidecar.safetensors>` to serve optional per-request abliterated mode (`-ablit`) alongside stock in one process ([ABLITERATED.md](../ABLITERATED.md)).
To install a persistent systemd user service with saved settings, run:

```sh
./crucible setup --yes --model glm5-91g --service yes
```

## 3. Client model ID and test request

The server advertises `glm-5.3-flash` with the aliases `glm5` and `crucible`.

Send a test request to the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## Technical details

- [GLM5.md](../GLM5.md): plugin architecture, paged KV cache, build commands, and measured speeds.
- [ABLITERATED.md](../ABLITERATED.md): optional `--ablate` sidecar format, prefix-cache isolation, and responsibility note.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.58.2` prefill (`762.49 tok/s` at 16K), single-stream decode (`30.65 / 29.91 tok/s`), and 4-stream decode (`48.74 / 47.35 tok/s`).
- [UNIFIED_KV_POOL.md](../UNIFIED_KV_POOL.md): dynamic paged KV segments, prefix sharing, and SSD spill.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and kernel parameter guide.

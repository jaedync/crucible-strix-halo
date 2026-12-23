# Run GLM 5.3 Flash

Run `GLM-5.3-Flash` in EXL3 (`128 GB` unified memory, `1M` context, vision, and MTP-3).

## 1. Install Crucible

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
cd ~/crucible
```

If your machine has no system ROCm 10.2 runtime, install Crucible's private runtime (`134 MB`) first:

```sh
./crucible setup --yes --model none --private-runtime yes
```

## 2. Choose a pack and serve

| Alias | Pack | Disk size | Memory |
| --- | --- | ---: | --- |
| `glm5` (default) | EXL3 `2.60 bpw` (`turboderp`) | `109 GB` | `128 GB` |
| `glm5-91g` | EXL3 `91 GB` (`2.32 bpw`, measured in README) | `98 GB` | `128 GB` |

Serve in the terminal (downloads the checkpoint once on first run):

```sh
./crucible serve glm5-91g
```

Use `./crucible serve glm5` for the `2.60 bpw` pack.
To install a persistent systemd user service with saved settings instead:

```sh
./crucible setup --yes --model glm5-91g --service yes
```

## 3. Client model ID and test request

The server advertises `glm-5.3-flash` (with the aliases `glm5` and `crucible`).

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## Technical details

- [GLM5.md](../GLM5.md): multimodal plugin build, EXL3 checkpoint layout, and measured speeds.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.53.0` prefill, decode, and 4-stream results.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and kernel parameter guide.

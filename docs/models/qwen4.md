# Run Qwen 4 35B-A3B

Run `Qwen4-35B-A3B` in EXL3 on `64` to `128 GB` of unified memory.
Features include `1M` native context, vision, MTP-7, and built-in `-prime`.

## 1. Install Crucible

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
cd ~/crucible
```

If your machine has no system ROCm 10.2 runtime, install the private Crucible runtime (`134 MB`) first:

```sh
./crucible setup --yes --model none --private-runtime yes
```

## 2. Choose a pack and serve

| Alias | Pack | Disk size | Memory |
| --- | --- | ---: | --- |
| `qwen4` (default) | EXL3 `4.08 HQ` | `31 GB` | `64` to `128 GB` |
| `qwen4-4.5` | EXL3 `4.5 bpw` | `39 GB` | `64` to `128 GB` |
| `qwen4-5.05` | EXL3 `5.05 bpw` | `46 GB` | `64` to `128 GB` |

Run the server in a terminal. The first run downloads the checkpoint once:

```sh
./crucible serve qwen4
```

Or install a persistent systemd user service with saved settings:

```sh
./crucible setup --yes --model qwen4 --service yes
```

## 3. Client model IDs and test request

Each `crucible serve qwen4` process advertises stock and `-prime` automatically with no extra download:

| Mode | Client `model` ID | Notes |
| --- | --- | --- |
| Stock | `qwen4-35b-a3b` (aliases `qwen4`, `crucible`) | Native `k=8` routing (`126.2 / 117.9 tok/s` `C=1`, `513.4 / 467.7 tok/s` `C=16` on `v0.58.2`) |
| Prime (built in) | `qwen4-35b-a3b-prime` (aliases `qwen4-prime`, `crucible-prime`) | Widens prefill and `<think>` to `k=12` with `alpha_norm` and verified phase sampling ([Prime guide](../PRIME.md)) |

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## 4. Optional sidecars

- **Abliterated mode (`--abliterated yes`, opt in):** Run `./crucible setup --model qwen4 --abliterated yes` or `--model qwen4-5.05`.
  Setup builds the pinned Heretic sidecar for that pack, checks its SHA-256, and saves the choice.
  For the `FP8` checkpoint, build the sidecar manually and pass `--ablate <sidecar.safetensors>`.
  One process serves stock, `-prime`, `-ablit`, and `-prime-ablit` ([ABLITERATED.md](../ABLITERATED.md)).
- **DFlash2 drafter (`--dflash`, opt in):** Download `RadixArk/Qwen4-35B-A3B-Dflash2` and pass `--dflash <dir>` for parallel block-diffusion drafting.

## Technical details

- [QWEN4.md](../QWEN4.md): build flags, EXL3 and FP8 checkpoints, batch exactness limits, and measured speeds.
- [PRIME.md](../PRIME.md): `-prime` routing, locked phase sampling, and `N=400` factorial results.
- [ABLITERATED.md](../ABLITERATED.md): Heretic sidecar setup, SHA-256 pins, and responsibility note.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.58.2` prefill, decode, copy, and 16-stream results.

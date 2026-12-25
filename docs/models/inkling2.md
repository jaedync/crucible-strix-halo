# Run Inkling-2-Mini

Run `Inkling-2-Mini` in EXL3 (`64` to `128 GB` unified memory, `16` to `20 GB` disk, compact BF16 KV cache, and DFlash2 speculative decoding).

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
| `inkling2` (default) | EXL3 `4.09 SAGE` | `16 GB` | `64` to `128 GB` |
| `inkling2-5.10` | EXL3 `5.10 bpw` | `20 GB` | `64` to `128 GB` |

Serve in the terminal (downloads the checkpoint once on first run):

```sh
./crucible serve inkling2
```

To install a persistent systemd user service with saved settings instead:

```sh
./crucible setup --yes --model inkling2 --service yes
```

The server keeps finished turns in memory, so a later turn computes only its new tokens.
Set the limit with `--conversation-cache-mib N`, or use `0` to turn it off.

Add `--dflash <drafter_dir>` to enable DFlash2 parallel block-diffusion drafting (`incoai/Inkling-2-Mini-DFlash2`).

## 3. Client model ID and test request

The server advertises `inkling2-mini` (with the aliases `inkling2` and `crucible`).

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling2-mini","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## Technical details

- [engine/model/inkling2/README.md](../../engine/model/inkling2/README.md): Inkling-2-Mini kernel architecture, compact BF16 KV storage, and DFlash2 runtime.
- [BENCHMARKS.md](../BENCHMARKS.md): measured Inkling-2-Mini speeds and DFlash2 results.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and kernel parameter guide.

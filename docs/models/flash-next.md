# Run Qwen 3.8 Flash Next

Run `Qwen3.8-Flash-Next` in EXL3 (`96` to `128 GB` unified memory, up to `524K` context, vision, MTP-7, and built-in `-prime`).

## 1. Install Crucible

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
| `flash-next` (default) | EXL3 `4.05 bpw` | `110 GB` | `128 GB` |
| `flash-next-96g` | EXL3 `3.05 bpw` | `90 GB` | `96` to `128 GB` |
| `flash-next-4.18` | EXL3 `4.18 bpw` | `125 GB` | `128 GB` |

Serve the model in the terminal (the first run downloads the checkpoint once):

```sh
./crucible serve flash-next
```

On a `96 GB` machine, run `./crucible serve flash-next-96g`.
To install a systemd user service with saved settings instead, run:

```sh
./crucible setup --yes --model flash-next --service yes
```

## 3. Client model IDs and test request

Every `crucible serve flash-next` process advertises both stock and `-prime` with no extra download:

| Mode | Client `model` ID | Notes |
| --- | --- | --- |
| Stock | `qwen3.8-flash-next` (aliases `flash-next`, `crucible`) | Native `k=10` routing (`81.2 / 77.7 tok/s` `C=1`, `177.3 / 170.7 tok/s` `C=8`, measured on `v0.58.2`) |
| Prime (built in) | `qwen3.8-flash-next-prime` (aliases `flash-next-prime`, `crucible-prime`) | Widens prompt prefill and `<think>` to `k=12` with `alpha_norm` when thinking is enabled ([Prime guide](../PRIME.md)) |

`./crucible serve flash-next` starts with `--default-thinking off`.
`./crucible setup` enables `--default-thinking on`.
To use widened `-prime` routing, send a `-prime` model ID (for example `qwen3.8-flash-next-prime`) and enable thinking.
Enable thinking with `--default-thinking on` at launch or `"enable_thinking": true` per request.
Requests that use the stock model ID keep native `k=10` routing even when thinking is enabled.

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## 4. Optional sidecars and modes

- **Abliterated mode (`--abliterated yes`, opt in):** Run `./crucible setup --model flash-next --abliterated yes` (or `--model flash-next-96g`) to download and verify the pinned Heretic sidecar. One server process advertises and serves stock, `-prime`, `-ablit`, and `-prime-ablit` per request ([ABLITERATED.md](../ABLITERATED.md)).
- **16-bit n-gram table (`--ngram16 yes`, opt in):** Run `./crucible setup --model flash-next --ngram16 yes` to build the opt-in n-gram table ([NGRAM16.md](../NGRAM16.md)).
- **Long context (`524K`):** Pass `--layout long` (`96` or `128 GB`) or `--layout two-long` (`128 GB`) to `./crucible setup` ([LONG_CONTEXT.md](../LONG_CONTEXT.md)).

## Technical details

- [FLASHNEXT_FORWARD.md](../FLASHNEXT_FORWARD.md): forward pass and MTP head architecture.
- [PRIME.md](../PRIME.md): `-prime` routing and `N=400` factorial evaluation.
- [ABLITERATED.md](../ABLITERATED.md): abliterated sidecar setup, measured costs, and responsibility note.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.58.2` prefill, decode, and 8-stream results.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and kernel parameter guide.

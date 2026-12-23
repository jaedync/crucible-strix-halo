# Run NemoChonk Nano (Mistral 5 Nano)

Run `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`4.41 bpw`, `64 GB` disk, `96` to `128 GB` unified memory, `1M` context, vision, MTP-5/3, and built-in `-prime`).

## 1. Install Crucible

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
cd ~/crucible
```

If your machine has no system ROCm 10.2 runtime, install Crucible's private runtime (`134 MB`) first:

```sh
./crucible setup --yes --model none --private-runtime yes
```

## 2. Serve in the terminal

The first command downloads the `64 GB` checkpoint into your Hugging Face cache and starts the server on `127.0.0.1:8790`:

```sh
./crucible serve nemochonk
```

To install a persistent systemd user service with saved settings instead:

```sh
./crucible setup --yes --model nemochonk --service yes
```

To save `3.63 GiB` of GPU memory when you do not need image input, add `--no-vision`.

## 3. Client model IDs and test request

Every `crucible serve nemochonk` process advertises both stock and `-prime` automatically with no extra download:

| Mode | Client `model` ID | Notes |
| --- | --- | --- |
| Stock (fastest) | `nemochonk-nano-95b-a7b-preview` (aliases `nemochonk`, `crucible`) | Native `k=10` routing (`97.5 / 93.4 tok/s` `C=1` on `v0.53.0`) |
| Prime (built in) | `nemochonk-nano-95b-a7b-preview-prime` (aliases `nemochonk-prime`, `crucible-prime`) | Widens `[THINK]` to `k=14`; native `k=10` prefill and answers ([Prime guide](../PRIME.md)) |

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano-95b-a7b-preview","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## 4. Optional sidecars

Setup downloads each sidecar, checks its SHA-256, and saves the choice for the server and the service:

```sh
./crucible setup --yes --model nemochonk --abliterated yes --nemo-trunk full-k54
```

To turn one off again, use `--abliterated no` or `--nemo-trunk stock`. The next two sections give the manual steps.

### Abliterated mode (`--ablate`, `1.03 MB`, opt in)

Download the pinned sidecar and pass `--ablate`.
One process serves stock, `-prime`, `-ablit`, and `-prime-ablit` with isolated prefix caches ([full guide and SHA-256](../ABLITERATED.md)):

```sh
hf download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored abliteration_edit.safetensors \
  --revision ebe02149e9b716be26b00563031bbeed35c69ba2 --local-dir ~/models/ablation/nemochonk-openuncensored

./crucible serve nemochonk \
  --ablate ~/models/ablation/nemochonk-openuncensored/abliteration_edit.safetensors
```

### Higher-quality EXL3 `full-k54` trunk sidecar (`1.88 GB`, opt in)

Download the optional K5/K4 EXL3 trunk sidecar and pass its folder with `--trunk`.
It requires default mode (`CRUCIBLE_EXACT=0`) and trades about `8.5%` single-stream (`C=1`) decode speed for higher trunk precision:

```sh
hf download jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54 \
  --revision 5ee92c6adbe501a6d158f3af1b174dc5d4ad2442 --local-dir ~/models/exl3/NemoChonk-Nano-95B-A7B-EXL3-full-k54

./crucible serve nemochonk --trunk ~/models/exl3/NemoChonk-Nano-95B-A7B-EXL3-full-k54
```

## Technical details

- [NEMOCHONK_DESIGN.md](../NEMOCHONK_DESIGN.md): architecture, tensor layout, vision, structured output, and exact mode.
- [PRIME.md](../PRIME.md): `-prime` routing details and evaluation numbers.
- [ABLITERATED.md](../ABLITERATED.md): runtime abliteration sidecars, SHA-256 pins, and responsibility note.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.53.0` prefill, decode, multi-user, and long-context results.

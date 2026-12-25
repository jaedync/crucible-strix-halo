# Run NemoChonk Nano (Mistral 5 Nano)

Run `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`4.41 bpw`, `64 GB` disk, `96` to `128 GB` unified memory, `1M` context, vision, built-in MTP-5/3, built-in `-prime`, and optional `--dflash` / `--dflash-tree`).
Default builds and `./crucible setup` use one unified configuration: the `full-k54` EXL3 trunk (`1.88 GB`), lossless `native_prefill`, and `16,384`-row prompt passes.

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

Setup downloads both the `64 GB` checkpoint and the `1.88 GB` `full-k54` EXL3 trunk by default, and checks every file by SHA-256.
Non-exact serving (`CRUCIBLE_EXACT=0`) enables lossless `native_prefill` (`+4,480 MiB` GPU memory) and `16,384`-row prompt passes by default.
To save `3.77 GiB` of GPU memory when you do not need image input, add `--no-vision`.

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

## 4. Trunk, native prefill, and optional sidecars

Setup installs the `full-k54` EXL3 trunk by default for `nemochonk`, checks its SHA-256, and saves the choice for the server and the service.
Add `--abliterated yes` to also install the opt-in abliterated sidecar:

```sh
./crucible setup --yes --model nemochonk --abliterated yes
```

To opt out of `full-k54` and use the stock trunk without the `1.88 GB` download, pass `--nemo-trunk stock`.
To turn off the abliterated sidecar, pass `--abliterated no`.

### EXL3 `full-k54` trunk (`1.88 GB`, default in setup)

`full-k54` replaces the trunk projections with K5/K4 EXL3 weights in non-exact mode (`CRUCIBLE_EXACT=0`).
It cuts KL divergence by `27%` across `12,288` tokens and trades about `8.5%` single-stream (`C=1`) decode speed.

When you run `./crucible serve` directly without `./crucible setup`, download the pinned sidecar and pass `--trunk`:

```sh
hf download jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54 \
  --revision 5ee92c6adbe501a6d158f3af1b174dc5d4ad2442 --local-dir ~/models/exl3/NemoChonk-Nano-95B-A7B-EXL3-full-k54

./crucible serve nemochonk --trunk ~/models/exl3/NemoChonk-Nano-95B-A7B-EXL3-full-k54
```

### Lossless `native_prefill` and `16,384`-row prompt passes (default on)

Non-exact mode (`CRUCIBLE_EXACT=0`) loads the lossless MXFP8 and BF16 Huffman prefill overlay (`native_prefill=all`, `+4,480 MiB`) by default for both `full-k54` and stock trunks.
Default builds also compile with `NEMOCHONK_PREFILL_16K=ON` (`16,384` prompt rows per pass when no other slot decodes).
On a `96 GB` or `128 GB` Strix Halo host, this unified default fits with vision enabled.

To disable the `4,480 MiB` native prefill overlay on tight memory, set `CRUCIBLE_NEMO_TRUNK`:

```sh
# With the full-k54 trunk (omit --trunk):
CRUCIBLE_NEMO_TRUNK=~/models/exl3/NemoChonk-Nano-95B-A7B-EXL3-full-k54,native_prefill=off \
  ./crucible serve nemochonk

# With the stock trunk:
CRUCIBLE_NEMO_TRUNK=native_prefill=off ./crucible serve nemochonk
```

CLI `--trunk` overrides `CRUCIBLE_NEMO_TRUNK`, so `.crucible/serve.sh` and `crucible-server.service` ignore `CRUCIBLE_NEMO_TRUNK` when `full-k54` is saved.
To use `native_prefill=off` with setup or the service, switch to `--nemo-trunk stock` first and set `CRUCIBLE_NEMO_TRUNK=native_prefill=off`.
To combine `full-k54` with `native_prefill=off`, run `./crucible serve nemochonk` without `--trunk` and pass `CRUCIBLE_NEMO_TRUNK=<dir>,native_prefill=off`.

### Abliterated mode (`--ablate`, `1.03 MB`, opt in)

Download the pinned sidecar and pass `--ablate`.
One process serves stock, `-prime`, `-ablit`, and `-prime-ablit` with isolated prefix caches ([full guide and SHA-256](../ABLITERATED.md)):

```sh
hf download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored abliteration_edit.safetensors \
  --revision ebe02149e9b716be26b00563031bbeed35c69ba2 --local-dir ~/models/ablation/nemochonk-openuncensored

./crucible serve nemochonk \
  --ablate ~/models/ablation/nemochonk-openuncensored/abliteration_edit.safetensors
```

### Optional DFlash2 drafters (`--dflash` and `--dflash-tree`, opt in)

**Built-in MTP-3 (omit `--dflash`) is the recommended default.**
Measurements below use Radeon 8060S (`gfx1151`, ROCm 10.2, `full-k54`, `--profile performance`, 2026-12-23).
Built-in MTP-3 is faster than DFlash2 on general workloads and multi-stream serving:

- **Prose (`C=1`, greedy):** `83.5 tok/s` with MTP-3 vs `77.4 tok/s` with `tlwu` tree DFlash2.
- **Coding (`C=1`, greedy):** `92.5 tok/s` with MTP-3 vs `81.7 tok/s` with `tlwu` tree DFlash2.
- **Code edits (`C=1`, greedy):** `97.6` (`spec=3`) to `99.5` (`spec=5`) `tok/s` with MTP-3 vs `88.0 tok/s` with `tlwu` tree DFlash2.
- **Tool calls (`C=1`, greedy):** `101.9` (`spec=3`) to `103.1` (`spec=5`) `tok/s` with MTP-3 vs `89.5 tok/s` with `tlwu` tree DFlash2.
- **Multi-stream (`C=4`, greedy):** `159.1 tok/s` aggregate with MTP-3 vs `122.1 tok/s` aggregate with `tlwu` DFlash2.

Use opt-in `--dflash` with `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` for single-stream math and reasoning workloads (`+1.12 GiB` GPU memory).
Linear `--dflash` with `tlwu` reaches `124.0 tok/s` on stock `k=10` greedy reasoning (`+20.8%` over MTP-3 `spec=3` at `102.6 tok/s`).
On `-prime` `k=14` greedy reasoning, it reaches `105.7 tok/s` (`+15.6%` over MTP-3).
Add `--dflash-tree` with `tlwu` when you run DFlash2 on mixed coding, editing, prose, or tool-calling traffic (`--streams 1` through `8`).

Crucible supports four Hugging Face DFlash2 checkpoints through one loader:

| Checkpoint | Size and format | Tap mode and block attention | KV ring / slot | Guidance on Radeon 8060S |
| --- | --- | --- | ---: | --- |
| `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` | `560M` BF16 (packed `Q4_G64`) | `readout`, causal, `conv=2` | `10.0 MiB` | Recommended opt-in `--dflash` for single-stream math and reasoning (`124.0 tok/s`); add `--dflash-tree` for mixed traffic |
| `sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code` | `921.7M` BF16 (packed `Q4_G64`) | `block_readout`, bidirectional, `conv=4` | `80.0 MiB` | Heavier drafter; trails built-in MTP-3 on prose, coding, tool calls, and general serving |
| `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` | `921.7M` BF16 (packed `Q4_G64`) | `block_readout`, bidirectional, `conv=4` | `80.0 MiB` | Same `921.7M` `block_readout` architecture as `sh0wie`; trails built-in MTP-3 on prose and general serving |
| `abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw` | `921.7M` EXL3 8bpw (`1.01 GiB`) | `block_readout`, bidirectional, `conv=4` | `80.0 MiB` | Heaviest drafter (`11.33 ms/round`); trails built-in MTP-3 by `18.5%` to `45.4%` |

The three `921.7M` `block_readout` drafters (`sh0wie`, `TensorFold`, and `abliter8-ai`) take more time per draft round than `tlwu`.
On Radeon 8060S, they trail built-in MTP-3 on prose and general serving (`sh0wie` peaks at `96.5 tok/s` on greedy reasoning and `83.4 tok/s` on tool calls).

Download and serve the recommended opt-in `tlwu` drafter:

```sh
hf download tlwu/NemoChonk-Nano-95B-A7B-DFlash2 --local-dir ~/models/dflash2/tlwu

# Single-stream math and reasoning (linear DFlash2):
./crucible serve nemochonk --dflash ~/models/dflash2/tlwu --streams 1

# Mixed traffic with tree verification:
./crucible serve nemochonk --dflash ~/models/dflash2/tlwu --dflash-tree --streams 1
```

DFlash2 verification is lossless against target decoding (`24/24` `CRUCIBLE_EXACT=1` parity checks pass across `tlwu`, `sh0wie`, and `abliter8-ai` in linear and tree modes).

## Technical details

- [NEMOCHONK_DESIGN.md](../NEMOCHONK_DESIGN.md): architecture, tensor layout, vision, structured output, and exact mode.
- [PRIME.md](../PRIME.md): `-prime` routing details and evaluation numbers.
- [ABLITERATED.md](../ABLITERATED.md): runtime abliteration sidecars, SHA-256 pins, and responsibility note.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.53.0` prefill, decode, multi-user, and long-context results.

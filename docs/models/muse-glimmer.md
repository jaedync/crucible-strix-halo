# Run Muse-Glimmer-1.5-30B

Run `Muse-Glimmer-1.5-30B` in EXL3 (`64` to `128 GB` unified memory, `18 GB` disk, compact BF16 KV cache, ATEM XML tool calling, and DFlash2 speculative decoding).

## 1. Install Crucible

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
cd ~/crucible
```

If your machine has no system ROCm 10.2 runtime, install Crucible's private runtime first:

```sh
./crucible setup --yes --model none --private-runtime yes
```

## 2. Choose a pack and serve

| Alias | Pack | Disk size | Memory |
| --- | --- | ---: | --- |
| `muse-glimmer` (default) | EXL3 `4.0 SC` | `18 GB` | `64` to `128 GB` |

Serve in the terminal (downloads the checkpoint once on first run):

```sh
./crucible serve muse-glimmer
```

The default mode accepts text. To send still images, start the server with `--vision` and one or more batch streams:

```sh
./crucible serve muse-glimmer --vision --streams 1
```

Use OpenAI image parts or Anthropic base64 image blocks. See [Image input](../SERVER.md#image-input) for the request format and limits.

Add `--dflash <drafter_dir>` to enable DFlash2 parallel block-diffusion drafting (`Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw` or `meta-models/Muse-Glimmer-1.5-30B-assistant`).
Add `--dflash-tree` with `--dflash` to enable 31-node tree verification for single-stream or multi-stream serving (`--streams 1` through `8`).

```sh
./crucible serve /path/to/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw \
  --dflash /path/to/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw \
  --dflash-tree --streams 1 --ctx 32768
```

Use `--dflash --dflash-tree` for single-stream interactive latency (`--streams 1`), where 31-node tree verification increases accepted tokens per round inside the memory-bandwidth regime.
Use linear `--dflash` (without `--dflash-tree`) for batched multi-stream throughput (`--streams 2` through `8`), where `4 x 16 = 64` rows already reach the compute knee on Radeon 8060S (`gfx1151`).

Linear DFlash2 can verify requests with top-k or top-p filtering in one GPU pass. The host samples each request with its own settings and seed.
Changing the batch size can change the logits and sampled tokens even with a fixed seed. Set `CRUCIBLE_EXACT=1` to keep verification serial.
Requests with penalties, batches mixing host and GPU sampling, and filtered tree verification also use separate passes.

## Measured performance on Radeon 8060S (`gfx1151`)

Measured on `Honkware/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw` with `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw` (`--profile performance`, paired A/B/B/A across 3 runs per arm on code, math, prose, and algorithm prompts, 128 output tokens per stream, 32K context):

| Mode | Concurrency | Median decode | Committed / round | Peak GTT |
| --- | --- | ---: | ---: | ---: |
| Plain AR | `C=1` | `9.15 tok/s` | `1.000` | `16.00 GiB` |
| Linear DFlash2 (`--dflash`) | `C=1` | `18.97 tok/s` (`2.07x`) | `2.886` | `18.38 GiB` |
| 31-node Tree DFlash2 (`--dflash --dflash-tree`) | `C=1` | `19.34 tok/s` (`2.11x`; math `28.51 tok/s`) | `3.239` | `18.39 GiB` |
| Plain AR | `C=4` | `21.98 tok/s` (`5.50 / stream`) | `1.000` | `16.00 GiB` |
| Linear DFlash2 (`--dflash`) | `C=4` | `43.40 tok/s` (`10.85 / stream`, `1.97x`) | `2.948` | `18.46 GiB` |
| 31-node Tree DFlash2 (`--dflash --dflash-tree`) | `C=4` | `32.08 tok/s` (`8.02 / stream`, `1.46x`) | `3.258` | `18.52 GiB` |

Prompt prefill throughput on Radeon 8060S: `393.5 tok/s` at 2,048 tokens (`5.20 s`) and `330.4 tok/s` at 16,384 tokens (`49.59 s`).

These measurements cover text requests. The plugin supports reasoning (`reasoning_effort`: `low`, `medium`, `high`, `xhigh`) and ATEM XML tool calls.

## 3. Client model ID and test request

The server advertises `muse-glimmer-1.5-30b` (with the aliases `muse-glimmer` and `crucible`).

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## Technical details

- [engine/model/muse_glimmer/README.md](../../engine/model/muse_glimmer/README.md): Muse-Glimmer-1.5-30B architecture, EXL3 half-integer kernel support, compact BF16 KV storage, and DFlash2 linear and tree verification.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and kernel parameter guide.

# Run Muse-Glimmer-1.5-30B

Run `Muse-Glimmer-1.5-30B` in EXL3 on `64` to `128 GB` unified memory.
The pack uses `18 GB` on disk, compact BF16 KV storage, ATEM XML tool calling, optional still-image vision, and DFlash2 speculative decoding.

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
| `muse-glimmer` (default) | `Honkware/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw` (`4.0 SC`) | `18 GB` | `64` to `128 GB` |

Serve in the terminal. The first run downloads the checkpoint:

```sh
./crucible serve muse-glimmer
```

Text mode is the default. To accept still images, pass `--vision` with one or more batch streams:

```sh
./crucible serve muse-glimmer --vision --streams 1
```

Send OpenAI image parts or Anthropic base64 image blocks. See [Image input](../SERVER.md#image-input) for request formats and limits.

Pass `--dflash <drafter_dir>` to enable DFlash2 parallel block-diffusion drafting (`Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw` or `meta-models/Muse-Glimmer-1.5-30B-assistant`).
Pass `--dflash-tree` with `--dflash` to enable 31-node tree verification for single-stream or multi-stream serving (`--streams 1` to `8`).

```sh
./crucible serve /path/to/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw \
  --dflash /path/to/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw \
  --dflash-tree --streams 1 --ctx 32768
```

Use `--dflash --dflash-tree` for single-stream latency (`--streams 1`), where tree verification raises accepted tokens per round in the bandwidth regime.
Use linear `--dflash` without `--dflash-tree` for multi-stream batches (`--streams 2` to `8`), where `4 x 16 = 64` rows reach the compute knee on Radeon 8060S (`gfx1151`).

Linear DFlash2 batches requests with `top_k` or `top_p` filtering in one GPU pass, and the host samples each request with its own settings and seed.
Changing the batch size or verification width can change logits and sampled tokens in fast mode even with a fixed seed. Set `CRUCIBLE_EXACT=1` to keep verification serial.
Requests with penalties, mixed host and GPU sampling batches, and filtered tree verification run in separate passes.

For filtered linear DFlash2 on Radeon 8060S, the server normally uses each request's `spec` value as a fixed cap.
Start with `spec=15` for a single stream. With four active requests generating mostly prose or code, consider `spec=7`.

For mixed content, copying or varying concurrency, start the server with `--dflash <drafter_dir> --dflash-adaptive` and use `spec=15`.
Adaptive width is off by default and cannot be combined with `--dflash-tree`.
The plugin uses recent accepted prefix lengths and measured pass times to choose a shared cap of 3, 7 or 15 drafts.
Each request keeps its own `spec` limit. Exact mode disables adaptation.

For experimental per-request widths, use `--dflash <drafter_dir> --dflash-ragged` in fast mode.
Each active lane keeps its own `spec` cap. With 2 to 8 compatible requests, the assistant still drafts one full block per lane in a single batch.
The server uses selector confidence and each request’s observed matches to allocate verification rows across lanes.
It scores expected output per cycle using a static 16-row tile cost estimate from short C4 EXL3 runs on Radeon 8060S.
This estimate ignores context length and graph capture overhead.
The target processes the selected prefixes and one anchor per lane in one packed pass.
With one active request, ragged mode uses standard fixed-width linear verification without adaptive width selection.
Exact mode disables ragged. The flag cannot be combined with `--dflash-tree` or `--dflash-adaptive`.

## 3. Measured performance on Radeon 8060S (`gfx1151`)

Decode throughput on `Honkware/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw` with `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw` (ROCm 10.2, `performance` profile, 3-run paired A/B/B/A):

| Mode | Concurrency | Median decode |
| --- | --- | ---: |
| Plain AR (`T=0`) | `C=1` | `15.05 tok/s` |
| Linear DFlash2 (`--dflash`, `T=0`) | `C=1` | `41.84 tok/s` |
| 31-node Tree DFlash2 (`--dflash --dflash-tree`, `T=1.0`) | `C=1` | `45.41 tok/s` |
| Plain AR (`T=0`) | `C=4` | `57.35 tok/s` |
| Linear DFlash2 (`--dflash`, `T=0`) | `C=4` | `93.89 tok/s` |

<sub>Decode measurements: v0.56.0 on Radeon 8060S, ROCm 10.2, 4.0bpw EXL3-SC with 6.0bpw assistant, performance profile (greedy `T=0` unless marked `T=1.0`). Exact mode (`CRUCIBLE_EXACT=1`) verified 0 ULP across 7 records; default fast mode matched 100% top-1 (`KL <= 7.98e-5`).</sub>

Cold prompt prefill throughput on the same hardware and pack:

| Prompt length | Cold prefill throughput |
| ---: | ---: |
| `2,048` tokens | `696.85 tok/s` |
| `16,384` tokens | `586.12 tok/s` |

<sub>Prefill measurements: v0.56.0 on Radeon 8060S, ROCm 10.2, 4.0bpw EXL3-SC.</sub>

Still-image encoding latency with `--vision` in default mode (two batch streams):

| Image side | GPU encode | HTTP TTFT |
| ---: | ---: | ---: |
| `1,536 px` | `2.07 s` | `6.80 s` |
| `1,792 px` | `3.06 s` | `9.48 s` |

<sub>Vision measurements: v0.62.0 on Radeon 8060S, ROCm 10.2, default mode, two batch streams.</sub>

The plugin supports reasoning (`reasoning_effort`: `low`, `medium`, `high`, `xhigh`) and ATEM XML tool calls.

## 4. Client model ID and test request

The server advertises `muse-glimmer-1.5-30b` with the aliases `muse-glimmer` and `crucible`.

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## 5. License and technical details

Muse-Glimmer-1.5-30B weights use the **Apache-2.0** license ([model weight licenses](../THIRD_PARTY.md#model-weights)). Crucible distributes no weights.

- [engine/model/muse_glimmer/README.md](../../engine/model/muse_glimmer/README.md): architecture, EXL3 half-integer kernel support, compact BF16 KV storage, vision encoder, and DFlash2 verification.
- [SERVER.md](../SERVER.md): server options, image input limits, endpoints, and sampling defaults.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and GPU memory kernel parameters.
- [Documentation index](../README.md): all Crucible guides and references.

# Run Hy4.1-flash

Run `Hy4.1-flash` in EXL3 on `128 GB` unified memory and `31 GiB` NVMe for the K4 Engram table.
The plugin supports `1M` context, vision, unified paged KV, and DFly2-LC speculative decoding.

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

| Alias | Pack | Revision | Disk size | Memory |
| --- | --- | --- | ---: | --- |
| `hy4flash` (default) | `Honkware/Hy4.1-flash-exl3-4.0bpw` (`4.10 bpw`, DFly2-LC) | `6525742a91e7f4dbb92d7736f004e955168ff588` | `116 GB` | `128 GB` + `31 GiB` NVMe |
| `hy4flash-xylo` | `Xylolabs/Hy4.1-flash-EXL3-4.0bpw` (`4.07 bpw`, no draft) | `2f9d4a70184917b98347e1ec5758c58960aad60b` | `115 GB` | `128 GB` + `31 GiB` NVMe |

Serve in the terminal. The first run downloads the checkpoint and its K4 Engram table:

```sh
./crucible serve hy4flash
```

To install a persistent systemd user service with saved settings instead, run:

```sh
./crucible setup --yes --model hy4flash --service yes
```

### Memory, NVMe Engram, and KV options

- **Weights in UMA:** Honkware text uses `76.285 GiB` (`75.702 GiB` for Xylolabs). The packed 27-layer vision encoder uses `0.394 GiB`. The embedded EXL3 DFly2-LC draft uses `0.471 GiB` (`1.587 GiB` for the official BF16 draft).
- **NVMe Engram tables:** The four Engram tables stay on NVMe and use `0 B` of wired GPU memory. Local K4 tables (`ngram_embedding.safetensors`) use `33.0 GB` on disk. Pass `--engram-dir DIR` to read the four official BF16 shards (`126.7 GB` total) instead.
- **Unified paged KV:** Default mode uses `bf16` KV storage (`--kv-tier bf16|fp8|q8`; exact mode forces `bf16`). Segments default to `256` pages (`--kv-pages-per-segment`, power of two from `1` to `1024`). One `1M`-token stream or four `256K`-token streams use `15 GiB` of KV memory.
- **Streams, context, and SSD spill:** Hy4.1-flash accepts `--streams 1` to `16` and `--ctx 1` to `1048576` with equal slot contexts. Pass `--kv-pool-tokens N` to share a fixed resident token pool across streams. Pass `--state-dir DIR` to spill cold pages to SSD.

### Vision, thinking, and DFly2-LC speculative decoding

- **Vision:** The server loads the vision tower automatically when the checkpoint includes it and UMA memory permits. Pass `--no-vision` to disable image input.
- **Thinking:** Default thinking is `on` (`--default-thinking on|off`). The two-level chat template accepts `high` and `no_think` (mapped to `off`). The renderer maps `xhigh` and `max` to `high`.
- **DFly2-LC drafting:** Speculative decoding drafts up to `7` tokens per round (`spec` defaults to `7`, maximum `7`; `--lookup` defaults to `0`). In non-exact multi-stream serving, `Hy4DflyBatchPass` batches uniform-depth drafting across active slots in one pass. Only verified target tokens enter the sequence.
- **External draft or plain decode:** Pass `--mtp FILE` to load an external EXL3 or official BF16 DFly2-LC shard (`model-00132-of-00132.safetensors` from `tencent/Hy4.1-flash`) instead of `mtp.safetensors`. Pass `--mtp-window 0` to disable DFly2-LC at startup. Running `./crucible serve hy4flash-xylo` uses plain decode automatically when `--mtp` is omitted; pass `--mtp FILE` to attach an external draft.

## 3. Measured performance on Radeon 8060S (`gfx1151`)

Decode throughput with the Honkware `4.10 bpw` pack and K4 Engram table (greedy `T=0`, paired A/B/B/A runs, ROCm 10.2, `performance` profile):

| Streams | Decode mode | Throughput (`T=0`) |
| ---: | --- | ---: |
| `1` | Plain decode (`--mtp-window 0`) | `19.25 tok/s` |
| `1` | Speculative, embedded EXL3 DFly2-LC | `47.60 tok/s` |
| `1` | Speculative, official BF16 DFly2-LC (`--mtp`) | `55.13 tok/s` |
| `4` | Speculative, embedded EXL3 DFly2-LC (total) | `67.21 tok/s` |

<sub>Decode measurements: v0.62.0 on Radeon 8060S, ROCm 10.2, 4.10 bpw EXL3, K4 Engram, 15 GiB KV cache, greedy (`T=0`).</sub>

Cold prompt prefill throughput on the same hardware and pack:

| Prompt length | Cold prefill throughput |
| ---: | ---: |
| `4,096` tokens | `785.02 tok/s` |
| `16,384` tokens | `741.47 tok/s` |
| `32,768` tokens | `709.72 tok/s` |

<sub>Prefill measurements: v0.60.0 on Radeon 8060S, ROCm 10.2, 4.10 bpw EXL3, K4 Engram.</sub>

## 4. Client model ID and test request

The server advertises `Hy4.1-flash` with the aliases `hy4flash` and `crucible`.

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-flash","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## 5. License and technical details

Hy4.1-flash checkpoints use the **Tencent HY License**, inherited from `tencent/Hy4.1-flash` ([model weight licenses](../THIRD_PARTY.md#hy41-flash)). Crucible distributes no weights.

- [HY4_FLASH_DESIGN.md](../HY4_FLASH_DESIGN.md): checkpoint contract, tensor layouts, Engram hashing, DFly2-LC blocks, and UMA allocation plan.
- [engine/model/hy4flash/README.md](../../engine/model/hy4flash/README.md): rank 3 plugin modules, CPU oracle, and GPU parity checks.
- [UNIFIED_KV_POOL.md](../UNIFIED_KV_POOL.md): dynamic paged KV segments, eviction, and SSD spill.
- [CONVERSATION_CACHE.md](../CONVERSATION_CACHE.md): prefix caching and SSD spill budgets.
- [SERVER.md](../SERVER.md): server options, endpoints, and sampling defaults.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and GPU memory kernel parameters.
- [Documentation index](../README.md): all Crucible guides and references.

# Run Inkling-2-Mini

Run `Inkling-2-Mini` in EXL3 on `64` to `128 GB` unified memory.
The pack uses `16` to `20 GB` on disk, compact BF16 KV storage, and DFlash2 speculative decoding.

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
| `inkling2` (default) | `r0b0tlab/Inkling-2-Mini-EXL3-4.09bpw-SAGE-REXL3` (`4.09 SAGE`) | `16 GB` | `64` to `128 GB` |
| `inkling2-5.10` | `turboderp/Inkling-2-Mini-exl3` (`sc_5.10bpw`, `5.10 bpw`) | `20 GB` | `64` to `128 GB` |

Serve in the terminal. The first run downloads the checkpoint:

```sh
./crucible serve inkling2
```

To install a persistent systemd user service with saved settings instead, run:

```sh
./crucible setup --yes --model inkling2 --service yes
```

The server keeps finished turns in host memory, so a follow-up turn computes only its new tokens.
Set the cache limit with `--conversation-cache-mib N`, or pass `0` to turn it off. See [Conversation cache](../CONVERSATION_CACHE.md).

Pass `--dflash <drafter_dir>` to enable DFlash2 parallel block-diffusion drafting (`incoai/Inkling-2-Mini-DFlash2`).
Pass `--dflash-tree` with `--dflash` and `--streams 1` to enable experimental 31-node tree verification.
Pass `--ablate <sidecar.safetensors>` to serve opt-in per-request abliterated mode (`-ablit`) alongside stock in one process ([ABLITERATED.md](../ABLITERATED.md)).

For experimental packed verification, add `--dflash-ragged` to linear `--dflash <drafter_dir>` in fast mode.
It is off by default and incompatible with `--dflash-tree` and `--dflash-adaptive`.
With 2 to 8 compatible requests, the drafter generates full blocks.
The target verifies one anchor per request plus a prefix of up to 7 drafts within its `spec` limit.
The planner uses selector confidence and past matches by depth to estimate output tokens per byte of weights read.
It accounts for the EXL3 kernel change at 16 rows. It does not measure bandwidth.
Fast kernels can round differently when row counts change, so token IDs can differ.
One request keeps fixed-width verification. `CRUCIBLE_EXACT=1` disables packing.

## 3. Measured performance on Radeon 8060S (`gfx1151`)

Decode throughput with the `4.09 SAGE` pack (ROCm 10.2, `performance` profile):

| Mode | Concurrency | Greedy (tok/s) | Sampled `T=1.0` (tok/s) |
| --- | --- | ---: | ---: |
| Plain AR (`spec=0`) | `C=1` | `52.07` | `49.35` |
| DFlash2 (`--dflash`) | `C=1` | `92.09` | `87.64` |
| DFlash2 (`--dflash`) | `C=8` | `190.69` | `156.42` |

<sub>Decode measurements: v0.44.28 on Radeon 8060S, ROCm 10.2, 4.09 SAGE EXL3, 21.77 GiB peak GTT. Verbatim copy (`T=0`, `--dflash`, `0` reasoning tokens): `122.6 tok/s` on v0.46.7.</sub>

Cold prompt prefill throughput on the same hardware and pack:

| Prompt length | Cold prefill throughput |
| ---: | ---: |
| `4K` (`4,283` tokens) | `1,109.12 tok/s` |
| `16K` (`17,051` tokens) | `1,024.58 tok/s` |
| `32K` (`34,075` tokens) | `900.30 tok/s` |

<sub>Prefill measurements: v0.44.28 on Radeon 8060S, ROCm 10.2, 4.09 SAGE EXL3.</sub>

## 4. Client model ID and test request

The server advertises `inkling2-mini` with the aliases `inkling2` and `crucible`.

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling2-mini","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## 5. License and technical details

Inkling-2-Mini weights use the **Apache-2.0** license ([model weight licenses](../THIRD_PARTY.md#model-weights)). Crucible distributes no weights.

- [engine/model/inkling2/README.md](../../engine/model/inkling2/README.md): Inkling-2-Mini kernel architecture, compact BF16 KV storage, head screening, and DFlash2 runtime.
- [RESULTS.md](../RESULTS.md#unified-v04428-sweep): full Inkling-2-Mini v0.44.28 sweep and [v0.46.7 verbatim copy sweep](../RESULTS.md#verbatim-copy-sweep-v0467).
- [CONVERSATION_CACHE.md](../CONVERSATION_CACHE.md): host prefix snapshot caching.
- [ABLITERATED.md](../ABLITERATED.md): optional `--ablate` sidecar format, SHA-256 pin, and responsibility note.
- [SERVER.md](../SERVER.md): server options, endpoints, and sampling defaults.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and GPU memory kernel parameters.
- [Documentation index](../README.md): all Crucible guides and references.

# Run DeepSeek V4.1 Flash

Run `DeepSeek-V4.1-Flash` in EXL3 on `128 GB` unified memory plus `189 GiB` NVMe for external Engram tables.
The plugin supports `1M` context, vision, unified paged KV, and DSpark 5 speculative decoding.

## 1. Install Crucible

Install the prebuilt release into `~/crucible`:

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
cd ~/crucible
```

If the host lacks system ROCm 10.2, install the private runtime (`134 MiB`, `434 MB` unpacked) first:

```sh
./crucible setup --yes --model none --private-runtime yes
```

## 2. Choose a pack and serve

| Alias or repo | Pack | Total disk (weights + NVMe Engram) | Memory |
| --- | --- | ---: | --- |
| `deepseek` (default) | `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` (`1214` EXL3 `1.60 bpw`, measured in [README](../../README.md)) | `328 GB` | `128 GB` + `189 GiB` NVMe |
| `deepseek-1017` | `turboderp/DeepSeek-V4.1-Flash-1017-exl3` (`1017` EXL3 `1.68 bpw`) | `333 GB` | `128 GB` + `189 GiB` NVMe |
| Direct repo (no alias) | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` (`1214` EXL3 `1.55 bpw`) | `108.5 GiB` weights + `188.8 GiB` NVMe Engram | `128 GB` + NVMe (lower UMA with expert streaming) |

Serve the default pack in the terminal. The first run downloads the checkpoint and external Engram shards once:

```sh
./crucible serve deepseek
```

To install a persistent systemd user service with saved settings instead:

```sh
./crucible setup --yes --model deepseek --service yes
```

Serve the `1.55 bpw` pack directly on `128 GB` unified memory:

```sh
./crucible serve Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark
```

For tighter memory budgets or co-residency, download the `1.55 bpw` pack and build the routed-expert sidecar ([streaming guide](../DSV41_EXPERT_STREAMING.md)).
Then serve the local checkpoint directory with `--dsv41-expert-cache`:

```sh
./crucible pull Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark
python3 tools/build_dsv41_expert_sidecar.py \
  --root "$CHECKPOINT" \
  --out "$CHECKPOINT-expert-sidecar"
./crucible serve "$CHECKPOINT" --dsv41-expert-cache 88064
```

Pass `--dsv41-expert-store <dir>` if the sidecar lives outside `<checkpoint>-expert-sidecar`.

DSpark 5 and vision load automatically when UMA memory allows.
Pass `--mtp-window 0` to disable DSpark at startup, or `--no-vision` to disable image input.

## 3. Client model ID and test request

The server advertises `deepseek-v4.1-flash` with the aliases `deepseek` and `crucible`.

Send a test request to the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## Technical details

- [DEEPSEEK_V41_DESIGN.md](../DEEPSEEK_V41_DESIGN.md): standalone plugin architecture, EXL3 K-bit coverage, and UMA budget.
- [DEEPSEEK_V41_VISION.md](../DEEPSEEK_V41_VISION.md): 32-layer vision tower, 3x3 aligner, and image-aware prefix caching.
- [DSV41_EXPERT_STREAMING.md](../DSV41_EXPERT_STREAMING.md): NVMe routed-expert streaming sidecar and UMA cache sizing.
- [UNIFIED_KV_POOL.md](../UNIFIED_KV_POOL.md): dynamic paged KV segments, eviction, and SSD spill.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.58.2` prefill (`1,136 tok/s` at 16K), single-stream (`36.3 / 27.7 tok/s`), and 8-stream (`84.0 / 72.7 tok/s`) results.
- [engine/model/deepseekv41/README.md](../../engine/model/deepseekv41/README.md): rank 3 plugin modules and invariants.
- [QUICKSTART.md](../QUICKSTART.md): full setup, ROCm runtime, and GPU memory kernel parameters.
- [Documentation index](../README.md): all Crucible guides and references.

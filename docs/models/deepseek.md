# Run DeepSeek V4.1 Flash

Run `DeepSeek-V4.1-Flash` in EXL3 (`128 GB` unified memory plus `189 GiB` NVMe for external Engram tables, `1M` context, vision, and DSpark 5).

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

| Alias | Pack | Total disk (weights + NVMe Engram) | Memory |
| --- | --- | ---: | --- |
| `deepseek` (default) | `1214` EXL3 `1.60 bpw` (measured in README) | `328 GB` | `128 GB` + NVMe |
| `deepseek-1017` | `1017` EXL3 `1.68 bpw` | `333 GB` | `128 GB` + NVMe |

Serve in the terminal (downloads the checkpoint and external Engram shards once on first run):

```sh
./crucible serve deepseek
```

To install a persistent systemd user service with saved settings instead:

```sh
./crucible setup --yes --model deepseek --service yes
```

For tighter memory budgets or co-residency, build the routed-expert sidecar first ([streaming guide](../DSV41_EXPERT_STREAMING.md)).
Then pass `--dsv41-expert-cache <MiB>` and `--dsv41-expert-store <dir>`.

## 3. Client model ID and test request

The server advertises `deepseek-v4.1-flash` (with the aliases `deepseek` and `crucible`).

Test the running server:

```sh
curl -s http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Reply with one word: ready."}],"max_tokens":64}'
```

## Technical details

- [DEEPSEEK_V41_DESIGN.md](../DEEPSEEK_V41_DESIGN.md): standalone plugin architecture, EXL3 K-bit coverage, and UMA budget.
- [DEEPSEEK_V41_VISION.md](../DEEPSEEK_V41_VISION.md): 32-layer vision tower, 3x3 aligner, and image-aware prefix caching.
- [DSV41_EXPERT_STREAMING.md](../DSV41_EXPERT_STREAMING.md): NVMe routed-expert streaming sidecar and UMA cache sizing.
- [BENCHMARKS.md](../BENCHMARKS.md): measured `v0.53.0` prefill, decode, and 8-stream results (`83.4 / 73.5 tok/s` at `C=8`).

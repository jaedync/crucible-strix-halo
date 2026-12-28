# Prime mode (`<model>-prime`)

Prime mode activates Crucible's verified MoE routing and phase-sampling recipe for a supported model family.
It is built in and enabled by default on every supported checkpoint.
It requires no extra download, no extra weight files, and no startup flag.

When `crucible serve` loads a supported MoE model, `/v1/models` advertises both `<model>` and `<model>-prime` from the same server process.
When reasoning is enabled, the engine widens active expert routing (`think_moe_top_k`) until reasoning closes, then returns to native routing for answers and tool calls.
Where a family recipe defines phase sampling, it applies separate sampling rules to thinking, answer, and tool-call phases.

## Quick start

Select the `-prime` model ID from `/v1/models` in your OpenAI Chat, OpenAI Responses, or Anthropic Messages client:

```sh
./crucible serve nemochonk
# Default client IDs: nemochonk-nano-95b-a7b-preview-prime (or crucible-prime)
```

For compatibility, `-canon` routes silently to `-prime` standalone and before `-loop[-tN]` or `-ablit`.
Use `-prime` (not `-canon`) when combining with `-pro`.
Every stock request to `<model>` keeps native routing and native speed in the same server process.

## Per-model recipes and measured results

Crucible enables `-prime` only for architectures with a verified recipe in [canon.rs](../rust/crucible-server/src/canon.rs).
The server selects the recipe from the engine's reported architecture, never from a caller-supplied alias.

| Model family | Native experts | `-prime` widened routing | Phase sampling | Verified evaluation summary |
| --- | --- | --- | --- | --- |
| **NemoChonk Nano (Mistral 5 Nano)** (`nemochonk`) | `k=10` of `512` | `think_moe_top_k=14`, `alpha_norm=false` (generated `[THINK]` only; prefill stays `k=10`) | Keeps caller sampling unchanged | `N=200` stratified dev+heldout: `171/200` (`85.5%`) vs `167/200` (`83.5%`) stock (`+2.0 pp` directional, exact McNemar `p=0.388`). |
| **Qwen 4 35B-A3B** (`qwen4_moe`) | `k=8` of `256` | `think_moe_top_k=12`, `alpha_norm=true` (prefill and `<think>` when thinking is on) | Locked thinking, answer, and tool phases | `N=400` 2x2 factorial (`1,600` receipts): `+19.9%` solves/Mtok (`+79.3`, 95% CI `[+29.2, +136.8]`), `-14.3%` generated tokens, `65.75%` vs `64.00%` pass rate (`p=0.39`), `0.00%` tool fallback. |
| **Qwen 3.8 Flash Next** (`qwen4_exp`) | `k=10` of `512` | `think_moe_top_k=12`, `alpha_norm=true` (prefill and `<think>` when thinking is on) | Locks stock base sampling (`T=1.0`, `top_p=0.95`, `top_k=20`) | `N=400` 2x2 factorial (`1,600` receipts): halves tool errors (`4.0%` to `2.0%`), overall accuracy within `-0.25 pp` of stock (`Suite B 0.00 pp`). |

### NemoChonk Nano (Mistral 5 Nano)

- **Routing:** Widens active routed experts from `k=10` to `k=14` during generated `[THINK]` tokens with `think_moe_alpha_norm=false`. Prompt prefill, final answers, and tool calls stay at native `k=10`.
- **Sampling:** Preserves all caller sampling parameters unchanged.
- **Category breakdown (`N=200`):** Math `40/40` vs `38/40` stock, Code `42/48` vs `40/48`, GPQA `32/48` vs `30/48`, Tools `39/40` vs `39/40`, and IFEval `18/24` vs `20/24`.
- **Multi-turn KV reuse:** `-prime` reuses routed reply KV caches across turns. Measured on `v0.52.0` at `35,000` prompt and `1,000` reply tokens, mean TTFT dropped from `716.0 ms` to `106.5 ms` (`6.7x` faster). Parity held at `48/48` KLD top-1 matches and max turn mean KL `0.0006311`.
- **Speed trade-off:** Widening `[THINK]` from `k=10` to `k=14` activates 40% more routed experts during reasoning tokens only. Use stock `<model>` when peak single-stream throughput is the priority.

### Qwen 4 35B-A3B

- **Routing:** When thinking is enabled, widens active routed experts from `k=8` to `k=12` across prompt prefill and `<think>` with `think_moe_alpha_norm=true`. Routing returns to native `k=8` after `</think>` closes.
- **Phase sampling:** Applies verified per-phase settings automatically:
  - Thinking base: `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, penalties off.
  - Final answer (`output_sampling`): `temperature=0.5`, `top_p=0.85`, `top_k=20`.
  - Tool calls (`tool_sampling`): `temperature=0.15`, `top_p=0.9`, `top_k=20`, `presence_penalty=0.0`.
- **Measured effect:** Cuts thinking tokens by `15.4%` and total generated tokens by `14.3%`. Pass rate rose directionally (`64.00%` to `65.75%`, McNemar `p=0.39`, `Suite A +3.50 pp`) with `0.00%` tool fallback.

### Qwen 3.8 Flash Next

- **Routing:** When thinking is enabled, widens active routed experts from `k=10` to `k=12` across prompt prefill and `<think>` with `think_moe_alpha_norm=true`. Routing returns to native `k=10` after `</think>` closes. Flash Next starts with `--default-thinking off`, so enable thinking per request or with `--default-thinking on` to use widened routing.
- **Sampling:** Locks stock base sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, penalties off) with no separate answer or tool phase override.
- **Measured effect:** Halves tool-call errors (`4.0%` to `2.0%`) while preserving stock accuracy (`Suite B 0.00 pp`) and avoiding cold-thinking truncation.

### Other model families

GLM 5.3 Flash, DeepSeek V4.1 Flash, Inkling-2-Mini, Muse-Glimmer-1.5-30B, and Hy4.1-flash advertise `-prime` only after a family recipe passes the two-stage evaluation in [PRIME_EVAL.md](PRIME_EVAL.md).
Sending a `-prime` model ID to a family without a verified recipe returns HTTP `400`.

## Composing modifiers and precedence

- **Suffix order:** Combine runtime modifiers in fixed order: `<id>[-prime][-loop[-tN]][-ablit]` (for example `nemochonk-nano-95b-a7b-preview-prime-ablit` or `qwen4-35b-a3b-prime-ablit`). The short alias of the loaded family takes the same suffixes (`nemochonk-prime`, `qwen4-prime-ablit`). Use canonical `-prime` and `-ablit` when combining with `-pro` or with each other. Legacy `-canon` and `-abliterated` return HTTP 400 in `-pro` or `-prime-abliterated` combinations. For experimental `-pro` synthesis (mutually exclusive with `-loop`), see [PRO_SYNTHESIS.md](PRO_SYNTHESIS.md).
- **Abliterated mode:** Set it up with `./crucible setup --abliterated yes`, or pass `--ablate <sidecar.safetensors>`. One process serves stock, `-prime`, `-ablit`, and `-prime-ablit` with isolated prefix caches ([ABLITERATED.md](ABLITERATED.md)).
- **Precedence:** Recipe fields take precedence over caller parameters after API dialect conversion. Fields omitted by a recipe stay under caller control.
- **Custom evaluation:** Run [tools/prime_eval.py](../tools/prime_eval.py) to test custom `think_moe_top_k` widths and phase sampling before promoting a recipe (guide in [PRIME_EVAL.md](PRIME_EVAL.md)).

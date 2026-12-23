# Prime mode (`<model>-prime`)

Prime mode activates Crucible's verified reasoning-time MoE routing and phase-sampling recipe for a supported model family.
It is built in and enabled by default on every supported checkpoint.
It requires no extra download, no extra weight files, and no startup flag.

When `crucible serve` loads a supported MoE model, `/v1/models` advertises both `<model>` and `<model>-prime` from the same server process.
During `[THINK]` tokens, the engine widens active expert routing (`think_moe_top_k`) and applies any verified phase-sampling rules.
Once `[THINK]` closes, routing returns to the model's native expert count for answer and tool tokens.

## Quick start

Select the `-prime` model ID from `/v1/models` in your OpenAI Chat, OpenAI Responses, or Anthropic Messages client:

```sh
./crucible serve nemochonk
# Client model ID: nemochonk-prime (stock stays available as nemochonk)
```

For compatibility, `-canon` routes silently to `-prime`.
Every stock request to `<model>` keeps native routing and native speed in the same server process.

## Per-model recipes and measured results

Crucible enables `-prime` only for architectures with a verified recipe in [canon.rs](../rust/crucible-server/src/canon.rs).
The server selects the recipe from the engine's reported architecture, never from a caller-supplied alias.

| Model family | Native experts | `-prime` thinking routing | Phase sampling | Verified evaluation summary |
| --- | --- | --- | --- | --- |
| **NemoChonk Nano (Mistral 5 Nano)** (`nemochonk`) | `k=10` of `512` | `think_moe_top_k=14`, `alpha_norm=false` | Keeps caller sampling unchanged | `N=200` stratified dev+heldout: `171/200` (`85.5%`) vs `167/200` (`83.5%`) stock (`+2.0 pp` directional, exact McNemar `p=0.388`). |
| **Qwen 4 35B-A3B** (`qwen4_moe`) | `k=8` of `256` | `think_moe_top_k=12`, `alpha_norm=true` | Locked thinking, answer, and tool phases | `N=400` 2x2 factorial (`1,600` receipts): `+19.9%` solves/Mtok (`+79.3`, 95% CI `[+29.2, +136.8]`), `-14.3%` generated tokens, `65.75%` vs `64.00%` pass rate, `0.00%` tool fallback. |
| **Qwen 3.8 Flash Next** (`qwen4_exp`) | `k=10` of `512` | `think_moe_top_k=12`, `alpha_norm=true` | Keeps stock base sampling (`T=1.0`, `top_p=0.95`, `top_k=20`) | `N=400` 2x2 factorial (`1,600` receipts): halves tool errors (`4.0%` to `2.0%`), overall accuracy within `-0.25 pp` of stock (`Suite B 0.00 pp`). |

### NemoChonk Nano (Mistral 5 Nano)

- **Routing:** Widens active routed experts from `k=10` to `k=14` during `[THINK]` tokens with `think_moe_alpha_norm=false`. Prefill, final answers, and tool calls stay at native `k=10`.
- **Sampling:** Preserves all caller sampling parameters unchanged.
- **Category breakdown (`N=200`):** Math `40/40` vs `38/40` stock, Code `42/48` vs `40/48`, GPQA `32/48` vs `30/48`, Tools `39/40` vs `39/40`, and IFEval `18/24` vs `20/24`.
- **Multi-turn KV reuse:** `-prime` reuses routed reply KV caches across turns, cutting `35,000 + 1,000 + 20` multi-turn TTFT from `710.1 ms` to `103.8 ms` (`6.8x` faster, `48/48` KLD top-1 matches).
- **Speed trade-off:** Widening `[THINK]` from `k=10` to `k=14` activates 40% more routed experts during reasoning tokens only. Use stock `<model>` when peak single-stream throughput is the priority.

### Qwen 4 35B-A3B

- **Routing:** Widens active routed experts from `k=8` to `k=12` during `[THINK]` tokens with `think_moe_alpha_norm=true`.
- **Phase sampling:** Applies verified per-phase settings automatically:
  - Thinking base: `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, penalties off.
  - Final answer (`output_sampling`): `temperature=0.5`, `top_p=0.85`, `top_k=20`.
  - Tool calls (`tool_sampling`): `temperature=0.15`, `top_p=0.9`, `top_k=20`, `presence_penalty=0.0`.
- **Measured effect:** Cuts thinking length by `15.4%` and total generated tokens by `14.3%` while raising pass rate (`Suite A +3.50 pp`) and holding tool fallback at `0.00%`.

### Qwen 3.8 Flash Next

- **Routing:** Widens active routed experts from `k=10` to `k=12` during `[THINK]` tokens with `think_moe_alpha_norm=true`.
- **Sampling:** Locks stock base sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, penalties off) with no separate answer or tool phase override.
- **Measured effect:** Halves tool-call errors (`4.0%` to `2.0%`) while preserving stock accuracy (`Suite B 0.00 pp`) and avoiding cold-thinking truncation.

### Other model families

GLM 5.3 Flash, DeepSeek V4.1 Flash, and Inkling-2-Mini advertise `-prime` only after a family recipe passes the two-stage evaluation in [PRIME_EVAL.md](PRIME_EVAL.md).
Sending a `-prime` model ID to a family without a verified recipe returns HTTP `400`.

## Composing modifiers and precedence

- **Suffix order:** Combine runtime modifiers in fixed order: `<id>[-prime][-loop][-ablit]` (for example `nemochonk-prime-ablit`).
- **Abliterated mode:** Pair `-prime` with `--ablate <sidecar.safetensors>` to serve stock, `-prime`, `-ablit`, and `-prime-ablit` from one process with isolated prefix caches. See [ABLITERATED.md](ABLITERATED.md) for sidecar pins and setup.
- **Precedence:** Recipe fields take precedence over caller parameters after API dialect conversion. Fields omitted by a recipe stay under caller control.
- **Custom evaluation:** Run [tools/prime_eval.py](../tools/prime_eval.py) to test custom `think_moe_top_k` widths and phase sampling before promoting a recipe (guide in [PRIME_EVAL.md](PRIME_EVAL.md)).

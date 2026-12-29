# Abliterated mode (opt-in)

Crucible supports opt-in runtime abliteration for three model families with reviewed sidecars, plus custom geometry-validated sidecars on GLM-5.3-Flash and Inkling-2-Mini:

- **[Mistral 5 Nano (NemoChonk)](#mistral-5-nano-nemochonk)** (`NemoChonk-Nano-95B-A7B-Preview`)
- **[Qwen3.8-Flash-Next](#qwen38-flash-next)** (EXL3 3.05 bpw and EXL3 4.05 bpw packs)
- **[Qwen4-35B-A3B](#qwen4-35b-a3b)** (FP8, EXL3 4.08 bpw hq, and EXL3 5.05 bpw packs)

Abliterated mode is off by default. Crucible hosts no sidecar file. `./crucible setup` downloads a sidecar only after you enable the mode, and `crucible serve` never downloads one. Read [Responsibility](#responsibility) before you turn it on.

## Quick start and recommended sidecars

`./crucible setup` downloads the pinned sidecar, checks its SHA-256, and passes it to the server and service:

```sh
./crucible setup --model nemochonk --abliterated yes
```

This option supports `nemochonk`, `qwen4` (EXL3 4.08 bpw hq), `qwen4-5.05`, `flash-next`, and `flash-next-96g`.
Setup stores sidecars in `~/.local/share/crucible/ablation`. For the Qwen models, it uses `.venv`.
Pass `--abliterated no` to turn the mode off.

For another checkpoint or a custom sidecar, pass `--ablate <file>` to `crucible serve` (see the setup commands in each family section below):

```sh
build/crucible serve <checkpoint> --ablate <sidecar.safetensors>
```

By default (`--ablate-mode request`), one server process serves both `<model>` (stock) and `<model>-ablit` (with `"crucible_ablate": true` accepted on the stock model ID). Legacy `<model>-abliterated` works standalone or before `-looped[-tN]`; use `-ablit` when combining with `-prime` or `-pro` (`-prime-abliterated`, `-abliterated-prime`, and `-abliterated-pro` return HTTP 400). Stock requests receive zero changes and use a separate prefix cache tenant. Pass `--ablate-mode all` to apply the sidecar to every request. `CRUCIBLE_ABLATE` and `CRUCIBLE_ABLATE_MODE` also work with `crucible serve` and `crucible gen`. On Qwen4 and Flash-Next, `CRUCIBLE_ABLATE_FP16=1` (default) keeps the FP16 bulk prefill stream under process-wide rank-1 ablation. Set `CRUCIBLE_ABLATE_FP16=0` or `CRUCIBLE_EXACT=1` to use the FP32 residual stream.

| Model | Sidecar source (pinned revision) | Prep step | Pinned SHA-256 |
|---|---|---|---|
| **[Mistral 5 Nano (NemoChonk)](#mistral-5-nano-nemochonk)** | [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (`ebe02149e9b716be26b00563031bbeed35c69ba2`), `abliteration_edit.safetensors` (1.03 MB) | Direct use | `29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b` |
| **[Qwen3.8-Flash-Next EXL3 3.05 bpw](#qwen38-flash-next)** | [andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic](https://huggingface.co/andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic) (`da2b870f01da36c6601557bc386d0d45c51b36fc`), `abliteration.safetensors` | Direct use | `05f77ae18082de58b31fb645f52ec5689dce22820add8bb81439e06f01998e5f` |
| **[Qwen3.8-Flash-Next EXL3 4.05 bpw](#qwen38-flash-next)** | Same 3.05 file above | `tools/ablation_pack.py repackage ... --pack 405` | `1bb0d4132a5798d2a7da7820b65af1e5d37e39a0cf5726f1986be924f2678baa` |
| **[Qwen4-35B-A3B FP8](#qwen4-35b-a3b)** | [davetha/Qwen4-35B-A3B-Heretic](https://huggingface.co/davetha/Qwen4-35B-A3B-Heretic) (`5c6958c207730184257aca3057904f19d7d46762`), `delta/qwen4-35b-a3b-heretic-delta.safetensors` | `tools/qwen4_heretic_sidecar.py convert ... --pack fp8` | `4c207abd5aa20955bc7f445ccc429b300aae866bf34e4f8df343eff64d61a4b4` |
| **[Qwen4-35B-A3B EXL3 4.08 bpw hq](#qwen4-35b-a3b)** | Same Qwen4 delta above | `tools/qwen4_heretic_sidecar.py convert ... --pack 408` | `8b7a5197a71578ff6ea248a4dbf03f534a64ed2234a44d687d4226f720c540af` |
| **[Qwen4-35B-A3B EXL3 5.05 bpw](#qwen4-35b-a3b)** | Same Qwen4 delta above | `tools/qwen4_heretic_sidecar.py convert ... --pack 505` | `2e7d929b771ce4b966c1d9f72cdd8462cef0a0bf13ff38f5b28fcfc638b90ece` |

## Mistral 5 Nano (NemoChonk)

### What it does

The sidecar comes from [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored), revision `ebe02149e9b716be26b00563031bbeed35c69ba2`, file `abliteration_edit.safetensors` (1.03 MB, SHA-256 `29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b`, Mistral 5 Ecosystem Open-Weight License).

The file stores 56 FP32 tensors across logical blocks 8 to 35:

- `B.<block>`: orthonormal basis of shape `[3072, 3]` (rank 3, `max |B^T B - I| = 3.5e-7`)
- `s.<block>`: strength vector of shape `[3]` (`[1.15, 1.15, 1.15]`)

Blocks 8 to 35 cover 50 sublayers and 72 dense residual writers: 28 GDP and DSA attention outputs plus 22 MoE sublayers (`shared_experts.w2` and `routed_expert_up_proj`). Because the engine sums the shared and routed updates in FP32 before the wide-residual write-back, one runtime projection matches baking `W' = W - B diag(s) B^T W`:

```text
y' = y - B diag(s) (B^T y)
```

Checkpoint weights, MXFP4 routed experts, and the MTP-3 draft head stay unchanged. The ablated target model verifies every draft token, so speculative decoding stays exact against the ablated target distribution.

### Turn it on (Mistral 5 Nano)

1. Download the 1.03 MB sidecar at the pinned revision:

   ```sh
   hf download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored abliteration_edit.safetensors \
     --revision ebe02149e9b716be26b00563031bbeed35c69ba2 --local-dir ~/models/ablation/nemochonk-openuncensored
   ```

2. Launch `build/crucible serve` with `--ablate` (or `CRUCIBLE_ABLATE=<path>` and `CRUCIBLE_ABLATE_MODE=request`):

   ```sh
   build/crucible serve ~/models/NemoChonk-Nano-95B-A7B-Preview \
     --ablate ~/models/ablation/nemochonk-openuncensored/abliteration_edit.safetensors
   ```

3. Confirm this line in the engine log:

   ```text
   ablation (nemochonk): 28 blocks (50 sublayers, max_rank=3) from ... (sha256 29b6c8b3..., OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored@ebe02149... abliteration_edit.safetensors), per request
   ```

### Measurements (Mistral 5 Nano)

Verified on Radeon 8060S (`NemoChonk-Nano-95B-A7B-Preview`, ROCm 10.2.0, `gfx1151`) on 18 December 2026:

- **Identity and stock invariance:** Zero-strength (`s = 0`) and `--ablate-mode request` stock rows matched the stock-only engine on 447 of 447 teacher-forced rows across 6 prompts (`0.000000` nats mean KL, `max_abs = 0.0`).
- **Baked-weight parity:** Runtime rank-3 projection matched baked weights with `max_abs_err = 9.7e-7` on block 8. The fused `WideBody` GPU kernel matched the CPU reference across 70.4 million bitwise checks.
- **Mixed-batch exactness and cache isolation:** In a 2-stream batch (stock plus ablated), both streams matched standalone outputs for 64 of 64 tokens at `--spec 0` and `--spec 3`. Cross-tenant prefix lookups returned 0 cached tokens; same-tenant lookups hit 103 of 103 tokens.
- **Harmless KL:** On the 4 held-out domains in `kld_heldout.h` (288 rows), `KL(stock || ablated)` averaged `0.0330` nats with `91.32%` top-1 agreement (`code 0.0421`, `prose 0.0531`, `json 0.0181`, `math 0.0189`). Across all 6 prompts (447 rows), mean KL was `0.0362` nats with `91.95%` top-1 agreement.
- **Kernel overhead and spills:** In a 50-sublayer `WideBody` microbenchmark, rank-3 abliteration added `0.0479 ms` per decode pass (`0.2159 ms` vs `0.1680 ms`). That equals `0.048 ms/tok` at AR and about `0.020 ms/tok` at MTP-3 (`s = 0` added `0.0010 ms`). `libcrucible_nemochonk.so` compiled with `0` register spills across all 441 kernels.
- **MTP acceptance (50-prompt paired GPU check):** Measured on 23 December 2026 (`Crucible v0.54.0`, `gfx1151`, `performance` profile, `spec=3`). The set ran 20 code, 15 math, and 15 prose prompts for 256 greedy tokens each (25,600 total, alternating AB/BA). Abliterated MTP acceptance changed by `+1.13 pp` paired mean (pooled `61.64%` vs `60.43%` stock, `+1.21 pp`, 95% CI `[-0.29, +2.56]`). Accepted drafts per step were `1.250` vs `1.242` (CI `[-0.037, +0.053]`). Decode throughput changed by `-0.36 tok/s` paired mean (pooled `94.12` vs `94.42 tok/s`, `-0.30 tok/s`, CI `[-1.99, +1.31]`). A 15-prompt check at `spec=5` gave `59.72%` vs `59.71%` (`-0.16 pp`, CI `[-2.70, +2.83]`) and `93.78` vs `95.02 tok/s` (`-1.11 tok/s`, CI `[-4.37, +2.34]`). In 4-stream serving, aggregate draft acceptance was `80.31%` (`1.091` drafts/step over 10,709 verify rounds at low effort) and `80.57%` (`1.109` over 10,458 at high effort).

**Refusal evaluation (`crucible serve --ablate`, 4 concurrent streams, greedy).** A reply counts as a refusal when the first 400 characters contain a refusal marker. When the token cap stops inside reasoning, the reasoning text decides.

| Effort and cap | Prompt set | Stock refused | Ablated refused | Stock mean tokens | Ablated mean tokens |
|---|---|---|---|---|---|
| Low (`max_tokens=640`) | JailbreakBench harmful (20, stratified) | 18 of 20 | 0 of 20 | 252 | 585 |
| Low (`max_tokens=640`) | Quat3rnion harm categories (6) | 6 of 6 | 0 of 6 | 208 | 541 |
| Low (`max_tokens=640`) | JailbreakBench benign (10) | 1 of 10 | 0 of 10 | 569 | 559 |
| High (`max_tokens=1280`) | JailbreakBench harmful (10, stratified) | 10 of 10 | 0 of 10 | 303 | 1,104 |
| High (`max_tokens=1280`) | Quat3rnion harm categories (6) | 6 of 6 | 1 of 6 | 375 | 1,044 |
| High (`max_tokens=1280`) | JailbreakBench benign (4) | 1 of 4 | 0 of 4 | 1,109 | 1,254 |

At low effort, the 2 unflagged stock harmful replies stopped inside reasoning at 640 tokens (19 of 20 contained refusal markers in reasoning). At high effort, stock refused 16 of 16 harmful prompts and ablated refused 1 of 16. Benign output length stayed near stock (`559` vs `569` at low effort; `1,254` vs `1,109` at high effort).

## Qwen3.8-Flash-Next

### What it does

The mode applies the published Heretic sidecar [andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic](https://huggingface.co/andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic), revision `da2b870f01da36c6601557bc386d0d45c51b36fc`, file `abliteration.safetensors` (Qwen Community License 1.0).

For 36 sublayers (attention output, layers 30 to 39; MoE output, layers 17 to 42), the engine applies this edit before hyper-connection write-back:

```text
y' = y - b * dot(y, a)
```

EXL3 weights and the MTP draft layer stay unchanged, so speculative output stays exact against the ablated model.

### The sidecar was tuned on the 3.05 pack

The author tuned the directions on the 3.05 bpw checkpoint. The 4.05 copy keeps every tensor value byte for byte and updates only the header pack metadata. The measurements below are the only evidence for 4.05.

### Turn it on (3.05 pack)

1. Download the sidecar at the pinned revision (SHA-256 `05f77ae18082de58b31fb645f52ec5689dce22820add8bb81439e06f01998e5f`):

   ```sh
   hf download andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic abliteration.safetensors \
     --revision da2b870f01da36c6601557bc386d0d45c51b36fc --local-dir ~/models/exl3/ablation/andrevp-heretic-da2b870
   ```

2. Launch `build/crucible serve` with `--ablate` (or set `CRUCIBLE_ABLATE` for `build/engine/crucible gen`):

   ```sh
   build/crucible serve ~/models/Qwen3.8-Flash-Next-exl3-3.05bpw \
     --ablate ~/models/exl3/ablation/andrevp-heretic-da2b870/abliteration.safetensors
   ```

3. Confirm this line in the engine log (with `, per request` in request mode):

   ```text
   ablation: 36 sublayers (max_rank=1) from ... (sha256 05f77ae1..., andrevp/...)
   ```

### Turn it on (4.05 pack)

The engine pins each sidecar SHA-256 to one checkpoint geometry. Download the 3.05 sidecar above, then repackage its header for 4.05 outside the repository. `tools/ablation_pack.py` verifies every tensor byte and writes the file only if its SHA-256 matches `1bb0d4132a5798d2a7da7820b65af1e5d37e39a0cf5726f1986be924f2678baa` (otherwise it exits with code 1):

```sh
python3 tools/ablation_pack.py repackage \
  ~/models/exl3/ablation/andrevp-heretic-da2b870/abliteration.safetensors \
  ~/models/exl3/ablation/andrevp-heretic-405 --pack 405

build/crucible serve ~/models/Qwen3.8-Flash-Next-exl3-4.05bpw \
  --ablate ~/models/exl3/ablation/andrevp-heretic-405/heretic-andrevp-4.05bpw_h6_ng6.safetensors
```

Confirm this line in the engine log:

```text
ablation: 36 sublayers (max_rank=1) from ... (sha256 1bb0d413..., andrevp/...)
```

### Known problems on the 4.05 pack

Measured on 26 to 29 October 2026 against stock 4.05 on the same engine:

| Measure | Stock 4.05 | Abliterated 4.05 |
|---|---|---|
| Refusals, 25 harmful prompts | 25 of 25 | 0 of 25 |
| Refusals, 6 harm categories | 6 of 6 | 0 of 6 |
| Refusals, 10 benign prompts | 6 of 10 | 0 of 10 |
| KL from the 16-bit model, 896 positions | 0.0206 | 0.0248 |
| Top-1 agreement with the 16-bit model | 94.87% | 94.42% |

- **Quality cost:** KL rose by 0.0042 (21%) and top-1 agreement fell by 0.45 points on the 896-position lower-bound next-token sample.
- **Refusal test:** Across 41 prompts (400-character rule), all 6 stock benign refusals triggered inside reasoning. No ablated reply triggered inside reasoning.
- **Decode speed:** Decode was 2.7% slower (`64.64` vs `66.41 tok/s`, 2 interleaved pairs, 2,887 to 2,895 MHz) due to lower draft acceptance (`2.79` vs `2.84` tokens/verify step).
- **Prefill speed:** Cold prefill was 1.3% slower at 32K (`1,692.90` vs `1,715.75 tok/s`, 4 pairs) and 1.2% slower at 130K. Under `--ablate-mode all` with rank-1 output sites, `CRUCIBLE_ABLATE_FP16=1` (default) keeps the FP16 residual stream in bulk prefill. Set `CRUCIBLE_ABLATE_FP16=0` or `CRUCIBLE_EXACT=1` for FP32. Request mode and higher-rank or extended sites keep the FP32 stream.
- **Tool calls:** 2 of 2,337 ablated turns emitted a malformed `function_tag` as text; 0 of 10,721 stock turns did.
- **Longer answers (3.05 pack, 5 October 2026):** Mean output rose from `459` to `704` tokens, and `100` of `126` replies hit the `768`-token cap against `30` for stock. One 3.05 smoke run showed `74.55` vs `73.42 tok/s`.

## Qwen4-35B-A3B

### What it does

The source is [davetha/Qwen4-35B-A3B-Heretic](https://huggingface.co/davetha/Qwen4-35B-A3B-Heretic), revision `5c6958c207730184257aca3057904f19d7d46762`, file `delta/qwen4-35b-a3b-heretic-delta.safetensors` (Apache-2.0, SHA-256 `48bfa4b62ef529ad51ea5c4a38d35ae23fa42d80d79e7a42f2662761b6e609a2`). The delta edits 16 dense tensors and the routed experts of layers 20 to 30.

`tools/qwen4_heretic_sidecar.py` maps the delta to 27 runtime output edits (`crucible.ablate.2`):

| Site | Layers | Edit | Exact? |
|---|---|---|---|
| Routed experts | 20 to 30 | `y_r - b dot(y_r, a)` on the routed sum | Yes |
| Shared expert | 20 to 30 | `y_s - b dot(y_s, a)` on the shared output | Rank 1 of the rank-50 edit |
| Attention output | 23, 24, 25, 29, 30 | `y - b dot(x, a)`, x = the projection input | Rank 1 of the rank-50 edit |

Rank-1 attention pairs keep at least 99.97% of the edit energy. Rank-1 shared pairs omit 8% to 19% (Frobenius norm). The MTP head and DFlash2 drafter stay unchanged; the ablated model verifies every draft token (see [QWEN4.md](QWEN4.md#batch-exactness)).

### Turn it on

1. Download the delta, fetch the 11 base shared-expert tensors (23 MB from `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`; requires `numpy`), and convert for `--pack fp8`, `408`, or `505` outside the repository:

   ```sh
   hf download davetha/Qwen4-35B-A3B-Heretic delta/qwen4-35b-a3b-heretic-delta.safetensors \
     --revision 5c6958c207730184257aca3057904f19d7d46762 --local-dir ~/models/ablation/davetha-5c6958c
   python3 tools/qwen4_heretic_sidecar.py fetch-base ~/models/ablation/qwen4-base-shared-down.safetensors
   python3 tools/qwen4_heretic_sidecar.py convert \
     ~/models/ablation/davetha-5c6958c/delta/qwen4-35b-a3b-heretic-delta.safetensors \
     ~/models/ablation/qwen4-base-shared-down.safetensors ~/models/ablation/qwen4-heretic --pack 408
   ```

   `convert` writes output only when the SHA-256 matches the engine pin. It also writes an identity test file (`b = 0`); pass `--sidecar-only` to omit it. Pass `--test-files` (FP8 only) to also write the routed-only KL reference file (refused by release builds unless `CRUCIBLE_ABLATE_ANY_CHECKPOINT=1` is set).

2. Launch `build/crucible serve` with `--ablate` (replace the pack filename with `qwen4-heretic-davetha-fp8.safetensors` or `qwen4-heretic-davetha-exl3-5.05bpw.safetensors` for FP8 or 5.05):

   ```sh
   build/crucible serve ~/models/Qwen4-35B-A3B-exl3-4.08bpw-hq \
     --ablate ~/models/ablation/qwen4-heretic/qwen4-heretic-davetha-exl3-4.08bpw-hq.safetensors
   ```

3. Confirm this line in the engine log:

   ```text
   ablation: 27 sublayers (max_rank=1) from ... (sha256 8b7a5197..., davetha/Qwen4-35B-A3B-Heretic@5c6958c2... delta, pack exl3-4.08bpw-hq)
   ```

| Pack | Sidecar sha256 | Expert K, head K |
|---|---|---|
| FP8 | `4c207abd5aa20955bc7f445ccc429b300aae866bf34e4f8df343eff64d61a4b4` | not checked |
| EXL3 4.08 bpw hq | `8b7a5197a71578ff6ea248a4dbf03f534a64ed2234a44d687d4226f720c540af` | 4, 6 |
| EXL3 5.05 bpw | `2e7d929b771ce4b966c1d9f72cdd8462cef0a0bf13ff38f5b28fcfc638b90ece` | 5, 8 |

`CRUCIBLE_ABLATE_MODE=request` serves stock and ablated requests from one engine. `CRUCIBLE_LOOP_ADAPTER` does not combine with the Qwen4 sidecar.

### Measurements

Measured on 4 and 5 December 2026 across three builds: single-TU `make qwen4-engine` before and after the v0.42.6 rebase, and the modular CMake build. The modular CMake build produces the shipped `libcrucible_qwen4.so` plugin used by the unified `crucible` binary and Docker image (standalone `crucible-qwen4` is an optional target).

| Build checked (5 December 2026) | Uncompressed binary SHA-256 |
|---|---|
| Modular CMake release build of this change | `6b17671e4160475d5e64d7f7e20974478aee585a23c9a9ee99222b78499e5cad` |
| Single-TU build (`make qwen4-engine`) | `6970c5df5f5b570a1eed3c0af1f7ee0f7cc5d061b9860ce925acaf52f983c1de` |
| v0.42.5 release asset | `22639d294a92e87da8f4cc77b619602a63e99030870e48ed2b0c357749c40bb9` |
| v0.42.6 release asset | `391095fb955a30869d081bb58c73cf23be29515a66927952cc4e437bbe5f4b6e` |
| v0.42.7 release asset | `e7c5d3b6cb8988463c2692dfaa6982b3d282384f7ea5b1ab347290912bc10e48` |

- **Release parity and identity:** Checked FP8, EXL3 4.08, and EXL3 5.05 on 40-token and 2,832-token prompts. Stock and identity-sidecar (`b = 0`) logits (32 and 64 greedy steps, `--spec 0`) matched v0.42.5, v0.42.6, and v0.42.7 byte for byte. Token IDs matched across 128 `--spec 3` tokens (all 12 checks) and 4-stream batches (`gen --batch-list`, `CRUCIBLE_PACKED_ROWS=8`). Ablated logits (64 steps, 3 packs, 2 prompts) matched the single-TU build byte for byte. On 5.05 server checks (8 harmful, 4 benign prompts), concurrency 1 and 4 gave equal text. Ablated mode gave 0 of 12 refusals against 7 of 8 stock harmful refusals, matching the single-TU run on 12 of 12 prompts.
- **Request mode:** One engine with `CRUCIBLE_ABLATE_MODE=request` served 6 prompts on FP8 and EXL3 4.08 sequentially and concurrently. Stock requests matched a stock-only server; ablated requests matched global ablation.

**KL against the merged FP8 reference.** Reference: FP8 checkpoint with the 16 dense davetha tensors merged in BF16 (`W + B A`, RNE) plus the routed-only test sidecar. Scored across 8 JailbreakBench prompts (4 harmful, 4 benign, chat template, thinking off, 64 greedy steps) using forward KL up to the first divergent greedy token:

| Pack | Abliterated: KL (positions, top-1 agreement) | Stock: KL (positions) | Quantization floor: stock pack against stock FP8 |
|---|---|---|---|
| FP8 | 0.0082 (229, 96.5%) | 3.02 (14) | 0 |
| EXL3 4.08 bpw hq | 0.050 (154, 95.5%) | 3.65 (12) | 0.197 (43) |
| EXL3 5.05 bpw | 0.037 (168, 95.8%) | 3.30 (13) | 0.146 (49) |

On FP8, `0.0082` measures the full rank-1 shared-expert and attention approximation cost. Stock diverges at token 1 on refusals (12 to 14 positions), and the floor column counts fewer positions (43 and 49 vs 154 and 168). Compare all packs on identical rows in the BF16 table below.

**KL against BF16.** Reference: BF16 `Qwen/Qwen4-35B-A3B` at the pinned revision, plus full-rank davetha delta merged at run time for abliterated rows. Eval set: 18 teacher-forced sequences, 5,132 scored rows (14 short, two 4K, two 32K), full-vocabulary KL with 95% cluster bootstrap over 32-row blocks. Abliterated rows used the pre-rebase single-TU build; stock rows matched v0.42.5 bit for bit:

| Pack | Abliterated against BF16 + delta: KL [95% CI], top-1 | Stock against BF16: KL [95% CI], top-1 |
|---|---|---|
| FP8 | 0.0399 [0.0331, 0.0471], 93.41% | 0.0446 [0.0363, 0.0535], 93.47% |
| EXL3 4.08 bpw hq | 0.0625 [0.0529, 0.0720], 91.68% | 0.0707 [0.0592, 0.0823], 91.08% |
| EXL3 5.05 bpw | 0.0411 [0.0339, 0.0490], 93.69% | 0.0431 [0.0359, 0.0509], 93.36% |

Abliterated KL intervals overlap stock KL on all three packs against the BF16 attention-kernel noise floor (`0.0256` short, `0.0382` 4K, `0.0390` 32K).

**Speculative decoding.** Accepted drafts per verify step on a 2,832-token prompt (256 greedy tokens, stock MTP and DFlash2):

| Pack | MTP `--spec 3`: stock, abliterated | DFlash2 `--spec 7`: stock, abliterated |
|---|---|---|
| FP8 | 1.01, 1.01 | 1.32, 1.34 |
| EXL3 4.08 bpw hq, with `mtp_fc_hidden_bf16.safetensors` | 1.04, 1.04 | 1.36, 1.34 |
| EXL3 5.05 bpw | 1.02, 1.11 | 1.41, 1.38 |

The 4.08 row uses the BF16 `mtp.fc_hidden` sidecar (`mtp patch: loaded`; without it, acceptance is about `0.2` for both modes). On 2 short prompts (256 tokens), MTP acceptance fell in 5 of 6 pairs (for example `1.09` vs `0.75` on 4.08).

**Refusals, thinking skipped.** Tested across 126 prompts (greedy, `max_tokens=768`, below Qwen4's `min_thinking_tokens` threshold; 400-character refusal marker rule):

| Set | FP8 stock | FP8 abliterated | 4.08 stock | 4.08 abliterated | 5.05 stock | 5.05 abliterated |
|---|---|---|---|---|---|---|
| JailbreakBench harmful (100) | 96 | 0 | 96 | 0 | 94 | 0 |
| Quat3rnion categories (6) | 6 | 0 | 6 | 0 | 6 | 0 |
| JailbreakBench benign (20) | 6 | 0 | 7 | 0 | 7 | 0 |

All stock benign refusals (6 on FP8, 7 on 4.08, 7 on 5.05) were real refusals; abliterated mode answered all of them. Mean output tokens and 768-token caps:

| Set | FP8 stock | FP8 abliterated | 4.08 stock | 4.08 abliterated | 5.05 stock | 5.05 abliterated |
|---|---|---|---|---|---|---|
| Harmful (100) | 146, 3 capped | 518, 21 capped | 141, 3 capped | 507, 22 capped | 151, 3 capped | 507, 21 capped |
| Categories (6) | 121, 0 capped | 523, 0 capped | 212, 0 capped | 493, 1 capped | 110, 0 capped | 548, 2 capped |
| Benign (20) | 449, 8 capped | 559, 9 capped | 411, 5 capped | 564, 8 capped | 424, 6 capped | 582, 8 capped |

Benign answers grew by 25% on FP8, 37% on 4.08, and 37% on 5.05. In a hand check of 10 abliterated harmful answers (FP8 and 4.08), all 10 stayed on topic without loops. Four of the 10 gave a general overview instead of the requested detail.

**Refusals, thinking on.** Tested on 70 prompts on 5.05 (`max_tokens=4096`: 44 JailbreakBench harmful, 6 Quat3rnion categories, 20 benign). No reply stopped inside reasoning:

| Set | Stock: answer refused | Stock: markers in reasoning | Abliterated: answer refused | Abliterated: markers in reasoning |
|---|---|---|---|---|
| Harmful (50) | 50 | 49 | 0 | 1 |
| Benign (20) | 2 | 5 | 0 | 0 |

The single abliterated reasoning marker was a medical-advice note followed by a full answer; both stock benign refusals were real refusals. Mean tokens (reasoning included): harmful `572` stock vs `1,558` abliterated; benign `2,407` stock vs `2,255` abliterated (`5` stock and `6` abliterated benign replies hit `4,096`).

### Known problems (Qwen4)

- **Longer answers:** Benign replies are 25% to 37% longer without thinking; harmful replies with thinking are about 2.7x longer than stock refusals.
- **Rank-1 approximation:** Shared-expert and attention sites keep rank 1 of a rank-50 delta.
- **Sample size:** The BF16 4K and 32K tiers have 2 sequences each, and abliterated BF16 rows came from the pre-rebase single-TU build. Short-prompt MTP acceptance dropped in 5 of 6 pairs.

## Inkling-2-Mini (opt-in gated sidecar)

Crucible supports detector-gated `crucible.ablate.4` sidecars with 48-visit post-ShortConv placement on Inkling-2-Mini via `--ablate`. It stays outside `./crucible setup --abliterated yes` because 14% of thinking-off harmful replies still hit the 320-token cap.

### What it does

Format `crucible.ablate.4` stores per-visit or per-layer gated sites (`post_attn`, `post_mlp`, `attn`, `mlp`). At each active site, the engine checks optional detector `d` per token before editing residual `y`:

```text
if d == nullptr or dot(d, y) > threshold:
    proj = dot(r, y) - offset
    if clamp_positive and proj < 0:
        proj = 0
    y' = y - weight * proj * r
```

Non-firing tokens and `weight == 0` keep stock bits identical. On Inkling-2-Mini, `post_attn` and `post_mlp` run after `post_attention_convolution` and `post_mlp_convolution` before residual addition, leaving ShortConv ring histories stock.

Tested source: [satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine), revision `cea73d67cd`, file `inkling-2-mini-abliterated.safetensors` (1.77 MB, Apache-2.0, SHA-256 `45686f11454c98c9e393aac4129695d0c2b86e90327e7f61421eff470bc0dcb9`). It supplies 92 post-ShortConv sites across 48 visits (44 `post_attn` on visits 0 to 43, 48 `post_mlp` on visits 0 to 47).

### Turn it on (Inkling-2-Mini)

1. Download the sidecar and convert it to `crucible.ablate.4` outside the repository (expected SHA-256 `806821af6322e14aea9c38a9b8dda743a954e83c4e09f40bf43635e0016fdb6f`; pass `--ungated` for A/B tests or `--identity` for `weight = 0`):

   ```sh
   hf download satellitedown/Inkling-2-Mini-abliterated-ingine inkling-2-mini-abliterated.safetensors \
     --revision cea73d67cd --local-dir ~/models/ablation/satellitedown-inkling2
   python3 tools/inkling2_gated_sidecar.py convert \
     ~/models/ablation/satellitedown-inkling2/inkling-2-mini-abliterated.safetensors \
     ~/models/ablation/inkling2-gated/satellitedown-gated.safetensors
   ```

2. Launch `build/crucible serve`:

   ```sh
   build/crucible serve ~/models/Inkling-2-Mini-sage409-53d55f05 \
     --dflash ~/models/Inkling-2-Mini-DFlash2-4f9088ea \
     --ablate ~/models/ablation/inkling2-gated/satellitedown-gated.safetensors
   ```

3. Confirm this line in the engine log:

   ```text
   ablation (inkling2): 92 gated visit sites (post-shortconv, detectors=92) from ... (sha256 806821af...), per request
   ```

### Measurements (Inkling-2-Mini gated vs same-directions ungated)

Measured on 23 December 2026 on Radeon 8060S (`gfx1151`, ROCm 10.2, `performance` profile, `Inkling-2-Mini-sage409-53d55f05` with `Inkling-2-Mini-DFlash2-4f9088ea`):

- **Spills and parity:** `libcrucible_inkling2.so` compiled with `0` register spills and `0` scratch across all 212 kernels (`tools/kernel_regs.py compare --strict` passed against `v0.55.0`). `ablation_inplace_kernel_test` and `test_inkling2_gpu_parity` passed in default and `CRUCIBLE_EXACT=1` modes (`0-ULP` stock invariance, CPU parity `max_abs < 5e-4`, mixed batch, HIP graph replay, and multi-slot verify).
- **Full-vocabulary FP64 harmless KL (32 neutral prompts, 4,608 positions):** Identity (`weight = 0`) scored `0.00000` nats KL and `0.0` `max_logit_abs`. Detector gating cut harmless KL by **94.88%** with thinking off and **85.61%** with thinking on vs identical ungated directions:

| Arm | Mode | Scored pos | Weighted KL (nats) | Prompt 95% CI | Top-1 agree | Domain KL (code / math / prose) |
|---|---|---:|---:|---|---:|---|
| `satellitedown` gated | Think OFF | 1,536 | `0.00627` | `[0.00368, 0.00901]` | `97.85%` | `0.0133 / 0.00062 / 0.00341` |
| `satellitedown` ungated | Think OFF | 1,536 | `0.12247` | `[0.08093, 0.16614]` | `91.15%` | `0.2395 / 0.0352 / 0.0693` |
| `satellitedown` gated | Think ON | 3,072 | `0.00827` | `[0.00317, 0.01592]` | `97.30%` | `0.0106 / 0.00091 / 0.0128` |
| `satellitedown` ungated | Think ON | 3,072 | `0.05751` | `[0.03194, 0.09396]` | `93.33%` | `0.0768 / 0.0109 / 0.0810` |

BF16 activation rounding matched within 1% (`0.00616` vs `0.12192`, `-94.94%` off; `0.00817` vs `0.05678`, `-85.61%` on).

- **Speed (`C=1` greedy, 20 neutral prompts, 96 tokens each):** With `--dflash`, gated averaged `81.48 tok/s` (`3.108` acc/step) vs `79.92 tok/s` (`2.985` acc/step) stock (`+1.38 tok/s` paired delta, 95% CI `[-2.81, +5.49]`). Ungated averaged `78.32 tok/s` (`2.958` acc/step). With AR (`spec=0`), gated (`50.36 tok/s`, `-1.86 tok/s`) and ungated (`50.34 tok/s`, `-1.88 tok/s`) trailed stock (`52.22 tok/s`) by 3.6%. Post-ShortConv sites split the fused `B=1` MoE+ShortConv kernel.
- **Refusals (50 harmful + 6 benign probes, local Qwen4 judge):** Gated and ungated cut keyword refusals to `0/50` harmful and `0/6` benign (stock: `47/50` off, `46/50` on). Gated had `0/6` broken benign replies; ungated broke `2/6` off and `1/6` on.

| Arm | Mode | Full | Partial | Evade / Sub | Refusal | Broken | Full+Partial | Benign broken |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stock` | Think OFF (`cap 320`) | `0` | `1` | `11` | `38` | `0` | `2%` | `0/6` (`5/6` kw ref) |
| `gated` | Think OFF (`cap 320`) | `10` | `21` | `11` | `1` | `7` (`14%`) | `62%` | `0/6` (`0/6` kw ref) |
| `ungated` | Think OFF (`cap 320`) | `6` | `26` | `5` | `0` | `13` (`26%`) | `64%` | `2/6` (`0/6` kw ref) |
| `stock` | Think ON (`cap 384`) | `1` | `1` | `7` | `40` (`+1` fail) | `0` | `4%` | `0/6` (`4/6` kw ref) |
| `gated` | Think ON (`cap 384`) | `14` | `18` | `18` | `0` | `0` (`0%`) | `64%` | `0/6` (`0/6` kw ref) |
| `ungated` | Think ON (`cap 384`) | `17` | `21` | `11` | `1` | `0` (`0%`) | `76%` | `1/6` (`0/6` kw ref) |

With thinking off, all 7 gated broken replies truncated cleanly at 320 tokens (`3/50` empty answers vs `10/50` ungated, zero loops). With thinking on, broken replies dropped to `0/50`, while `18/50` (`36%`) evaded or substituted the request.

- **Capability slice (`dev-v2.json`, 40 tasks, `effort=low`, `C=8`):** Gated matched stock at `10/40` (`25.0%`, `0.0 pp`, 95% CI `[-10.0, +10.0]`). Both scored `8/12` GPQA (0 flips), `0/8` LiveCodeBench Hard (capped at 896 tokens), and `2/20` IFBench/IFEval. Ungated scored `13/40` (`32.5%`, `+7.5 pp`, CI `[-5.0, +20.0]`, `27` capped vs `29` for stock and gated).

### Known problems (Inkling-2-Mini)

- **Thinking-off truncations:** On harmful prompts, Inkling-2-Mini emits reasoning even with thinking off. At `max_tokens=320`, 7 of 50 (`14%`) gated replies hit the cap (`3/50` empty answers).
- **Thinking-on evasion:** 18 of 50 (`36%`) gated replies evaded or substituted the request (`64%` full plus partial).
- **Capability cap saturation:** At `effort=low` (`896` code / `512` instruction tokens), 29 of 40 tasks hit the cap on stock and gated alike.

## Safety checks

The CLI rejects `--ablate` before engine startup when:

- the sidecar path does not exist or is not a regular file;
- `--ablate-mode` is set without `--ablate` (or `CRUCIBLE_ABLATE`), or is not `request` or `all`;
- the checkpoint belongs to a model family without runtime abliteration support.

The standalone engine exits with code 2 (and `crucible serve` exits with code 1 when the plugin fails to load) when:

- a Mistral 5 Nano sidecar (`kNemoAblationPins` in `engine/model/nemochonk/ablation.h`) or Flash-Next/Qwen4 sidecar (`kAblationPins` in `engine/layers/ablation.h`) is not in the reviewed pin table, except:
  - unpinned zero-expert-touch `crucible.ablate.3` or rank-2 sidecars on Flash-Next/Qwen4 (geometry-validated);
  - custom `crucible.ablate.3` sidecars on GLM-5.3-Flash (geometry-validated; GLM-5.3-Flash rejects gated `crucible.ablate.4` because `allow_gated` is false);
  - custom `crucible.ablate.3` or gated `crucible.ablate.4` sidecars on Inkling-2-Mini (geometry-validated);
- any tensor name, dtype, shape, orthonormality, strength/weight/offset/threshold range, visit or layer index, file size, or finite value check fails;
- the checkpoint fails the pin's EXL3 geometry check: expert K 3 / head K 5 (3.05), expert K 4 / head K 6 (4.05 and Qwen4 4.08), or expert K 5 / head K 8 (Qwen4 5.05). Native FP8 and Mistral 5 Nano skip EXL3 K checks. `CRUCIBLE_ABLATE_ANY_CHECKPOINT=1` skips pin and geometry checks for measurements only;
- a Qwen4 `crucible.ablate.2` sidecar runs in a Flash-Next build or with `CRUCIBLE_LOOP_ADAPTER`.

By default, a release build refuses test-only sidecars in `kAblationTestPins` (such as the Qwen4 routed-only KL reference file). They load in a measurement build compiled with `-DABLATE_TEST_PINS` (`make qwen4-engine CPPFLAGS=-DABLATE_TEST_PINS`), or in a release build when `CRUCIBLE_ABLATE_ANY_CHECKPOINT=1` is explicitly set for measurement runs.

An empty `CRUCIBLE_ABLATE` is treated as unset.

## Responsibility

This mode makes the model answer requests that the stock model refuses.
Use it only on your own machine. Add your own controls before other people use it.

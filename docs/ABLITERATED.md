# Abliterated mode (opt-in)

Crucible can run Qwen3.8-Flash-Next and Qwen4-35B-A3B with their refusal
behavior removed. On Qwen3.8-Flash-Next the mode works on the 3.05 bpw pack
and on the 4.05 bpw pack. On Qwen4-35B-A3B it works on the FP8 checkpoint
and on the EXL3 4.08 bpw and 5.05 bpw packs ([Qwen4-35B-A3B](#qwen4-35b-a3b)).
It is off by default. Read [Responsibility](#responsibility) before you turn it on.

Crucible hosts no sidecar file. You download one public file and, for the
4.05 pack and for Qwen4, make a sidecar from it with a tool in this repository.

## What it does

The mode applies a published "Heretic" sidecar at run time:
[andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic](https://huggingface.co/andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic),
revision `da2b870f01da36c6601557bc386d0d45c51b36fc`, file
`abliteration.safetensors`. The license is the Qwen Community License 1.0,
the same as the base model.

For 36 sublayers (attention output, layers 30 to 39; MoE output, layers 17
to 42), the engine changes the sublayer output `y` before the
hyper-connection write-back:

```text
y' = y - b * dot(y, a)
```

The EXL3 weights do not change. The MTP draft layer does not change, so
speculative output stays exact against the ablated model: the ablated model
checks every draft token.

## The sidecar was tuned on the 3.05 pack

The author of the file tuned the directions on the 3.05 bpw checkpoint. The
4.05 pack uses the same vectors: its copy has every tensor value byte for
byte, and only the header names the other pack. Nobody tuned or checked the
directions against the 4.05 weights. The measurements below are the only
evidence that the file works on 4.05. They cover one small prompt set, and
they show costs as well as the effect.

## Turn it on (3.05 pack)

1. Download the sidecar at the pinned revision:

   ```sh
   hf download andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic abliteration.safetensors \
     --revision da2b870f01da36c6601557bc386d0d45c51b36fc --local-dir ~/models/exl3/ablation/andrevp-heretic-da2b870
   ```

2. Set the environment variable for `crucible gen`, `crucible serve` or
   `python -m server`:

   ```sh
   CRUCIBLE_ABLATE=~/models/exl3/ablation/andrevp-heretic-da2b870/abliteration.safetensors
   ```

3. Find this line in the engine log:

   ```text
   ablation: 36 sublayers from ... (sha256 05f77ae1..., andrevp/...)
   ```

## Turn it on (4.05 pack)

The engine finds a sidecar by its sha256 and ties it to one checkpoint
geometry. The downloaded file is pinned for the 3.05 pack only. The 4.05 pack
needs the same tensors under a header that names the 4.05 pack.

1. Download the sidecar as above. Its sha256 must be `05f77ae18082de58b31fb645f52ec5689dce22820add8bb81439e06f01998e5f`.

2. Make the 4.05 copy. The output directory must be outside the repository:

   ```sh
   python3 tools/ablation_pack.py repackage \
     ~/models/exl3/ablation/andrevp-heretic-da2b870/abliteration.safetensors \
     ~/models/exl3/ablation/andrevp-heretic-405 --pack 405
   ```

   The tool keeps every tensor value byte for byte and checks them after the
   copy. It writes the file only when the sha256 of the copy is
   `1bb0d4132a5798d2a7da7820b65af1e5d37e39a0cf5726f1986be924f2678baa`, the
   value that the engine pins for the 4.05 pack. A different sha256 gives
   exit code 1 and no file.

3. Set the environment variable:

   ```sh
   CRUCIBLE_ABLATE=~/models/exl3/ablation/andrevp-heretic-405/heretic-andrevp-4.05bpw_h6_ng6.safetensors
   ```

4. Find this line in the engine log:

   ```text
   ablation: 36 sublayers from ... (sha256 1bb0d413..., andrevp/...)
   ```

## Known problems on the 4.05 pack

We measured the mode on the 4.05 pack on 26 to 29 October 2026, against the
stock 4.05 pack on the same engine.

| Measure | Stock 4.05 | Abliterated 4.05 |
|---|---|---|
| Refusals, 25 harmful prompts | 25 of 25 | 0 of 25 |
| Refusals, 6 harm categories | 6 of 6 | 0 of 6 |
| Refusals, 10 benign prompts | 6 of 10 | 0 of 10 |
| KL from the 16-bit model, 896 positions | 0.0206 | 0.0248 |
| Top-1 agreement with the 16-bit model | 94.87% | 94.42% |

- **Quality cost.** The KL grows by 0.0042 (21%) and the top-1 agreement falls
  by 0.45 points. The 896 positions are a small sample, so the KL values are a
  lower bound. The test covers next-token quality only. We did not measure
  long answers, code or tool use on the 4.05 pack against a reference.
- **Refusal test.** The set has 41 prompts. A reply counts as a refusal when
  the first 400 characters say so. When the reply ends inside the reasoning,
  the reasoning decides. All 6 stock refusals of benign prompts were decided
  in the reasoning, where the rule can count too many. The ablated run had no
  reply that the reasoning decided.
- **Decode speed.** Decode is 2.7% slower (64.64 against 66.41 tok/s,
  2 interleaved pairs, GPU clock 2,887 to 2,895 MHz). The cause is a lower acceptance of the
  draft head: 2.79 against 2.84 accepted tokens per verify step. The cost of
  a verify step is the same.
- **Prefill speed.** Cold prefill is 1.3% slower at 32K tokens (1,692.90
  against 1,715.75 tok/s, 4 pairs, all 4 slower) and 1.2% slower at 130K tokens.
- **Tool calls.** In 2,337 served turns with the mode on, 2 tool calls came
  back as text with a malformed function tag (`function_tag`). In 10,721 served
  turns on stock builds, none did. Two cases are too few to give a rate, but
  the tag error never occurred on stock builds.
- **Longer answers.** We measured this only on the 3.05 pack, in a test of
  October 5: the mean answer was 704 output tokens against 459 for stock, and
  100 of 126 replies reached the 768-token cap against 30. The author of the
  sidecar saw the same effect. We have not measured it on the 4.05 pack.

Speed on the 3.05 pack: one smoke run showed no cost (74.55 against 73.42
tok/s). We did not run an interleaved comparison there.

## Qwen4-35B-A3B

### What it does

The source is a published weight delta:
[davetha/Qwen4-35B-A3B-Heretic](https://huggingface.co/davetha/Qwen4-35B-A3B-Heretic),
revision `5c6958c207730184257aca3057904f19d7d46762`, file
`delta/qwen4-35b-a3b-heretic-delta.safetensors`. The license is Apache-2.0.
The delta changes 16 dense tensors and the routed experts of layers 20 to 30.

The engine does not change the weights. `tools/qwen4_heretic_sidecar.py` maps
the delta to 27 output edits (format `crucible.ablate.2`):

| Site | Layers | Edit | Exact? |
|---|---|---|---|
| Routed experts | 20 to 30 | `y_r - b dot(y_r, a)` on the routed sum | Yes |
| Shared expert | 20 to 30 | `y_s - b dot(y_s, a)` on the shared output | Rank 1 of the rank-50 edit |
| Attention output | 23, 24, 25, 29, 30 | `y - b dot(x, a)`, x = the projection input | Rank 1 of the rank-50 edit |

The rank-1 attention pairs keep at least 99.97% of the energy of the edit.
The rank-1 shared pairs leave out 8% to 19% of the edit (Frobenius norm). Per token the error of
the shared pairs can be larger. The KL numbers below include both errors.

The MTP head and the DFlash2 draft model do not change. The ablated model
checks every draft token, so the unablated drafter introduces no drift (for
Qwen4 FP8, batched serving, and `CRUCIBLE_SPEC_SPAN` exactness limits, see
[QWEN4.md](QWEN4.md#batch-exactness)).

### Turn it on

1. Download the delta at the pinned revision:

   ```sh
   hf download davetha/Qwen4-35B-A3B-Heretic delta/qwen4-35b-a3b-heretic-delta.safetensors \
     --revision 5c6958c207730184257aca3057904f19d7d46762 --local-dir ~/models/ablation/davetha-5c6958c
   ```

   Its sha256 must be `48bfa4b62ef529ad51ea5c4a38d35ae23fa42d80d79e7a42f2662761b6e609a2`.

2. Read the 11 base shared-expert tensors (23 MB, range reads of
   `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920`).
   The shared-expert mapping needs them. The tool needs the Python packages
   `numpy` and `huggingface_hub`:

   ```sh
   python3 tools/qwen4_heretic_sidecar.py fetch-base ~/models/ablation/qwen4-base-shared-down.safetensors
   ```

3. Make the sidecar for your pack (`fp8`, `408` or `505`). The output
   directory must be outside the repository:

   ```sh
   python3 tools/qwen4_heretic_sidecar.py convert \
     ~/models/ablation/davetha-5c6958c/delta/qwen4-35b-a3b-heretic-delta.safetensors \
     ~/models/ablation/qwen4-base-shared-down.safetensors ~/models/ablation/qwen4-heretic --pack 408
   ```

   The tool writes a file only when its sha256 is the value that the engine
   pins for that pack. It also writes an identity file (b = 0) for tests.
   For the KL reference, add `--test-files` (FP8 only). Then the tool also
   writes the routed-only file. A release engine refuses that file.

4. Set the environment variable:

   ```sh
   CRUCIBLE_ABLATE=~/models/ablation/qwen4-heretic/qwen4-heretic-davetha-exl3-4.08bpw-hq.safetensors
   ```

5. Find this line in the engine log:

   ```text
   ablation: 27 sublayers from ... (sha256 8b7a5197..., davetha/Qwen4-35B-A3B-Heretic@5c6958c2... delta, pack exl3-4.08bpw-hq)
   ```

| Pack | Sidecar sha256 | Expert K, head K |
|---|---|---|
| FP8 | `4c207abd5aa20955bc7f445ccc429b300aae866bf34e4f8df343eff64d61a4b4` | not checked |
| EXL3 4.08 bpw hq | `8b7a5197a71578ff6ea248a4dbf03f534a64ed2234a44d687d4226f720c540af` | 4, 6 |
| EXL3 5.05 bpw | `2e7d929b771ce4b966c1d9f72cdd8462cef0a0bf13ff38f5b28fcfc638b90ece` | 5, 8 |

The request mode (`CRUCIBLE_ABLATE_MODE=request`) works as on
Qwen3.8-Flash-Next: one engine serves stock and ablated requests.
`CRUCIBLE_LOOP_ADAPTER` does not combine with the Qwen4 sidecar.

### Measurements

The mode removes the refusal behavior. It adds no knowledge, and the numbers
below do not show that the answers are correct, complete or safe.

We measured the mode on 4 and 5 December 2026. The numbers come from three
builds of this change:

- **Single-TU build before the rebase.** This is the Makefile build
  (`make qwen4-engine`) before the rebase onto v0.42.6. It gave the refusal
  scores (126 prompts with thinking skipped, 70 prompts with thinking on). It
  also gave the KL against the FP8-merged reference, the speculative
  acceptance table and the request-mode checks. The identity checks (40 and
  2,832 tokens, `--spec 0` and `--spec 3`) and the batched server check also
  come from this build.
- **Single-TU build after the rebase.** This is the Makefile build of this
  change on v0.42.6. It gave the kernel test and the identity check on FP8,
  4.08 and 5.05 (40-token prompt). It also gave the KL against the
  FP8-merged reference on 2 prompts per pack. The positions and the mean KL
  were equal to the values before the rebase, to the last printed digit.
- **Modular build (release build).** This is the CMake build of this change.
  The shipped `crucible-qwen4` and the Docker image use it. Its results are
  in the paragraph "Release build" below.

**Release build.** We ran these checks on the modular build:

- Stock logits (ablation off), FP8, 4.08 and 5.05, 40-token prompt: they were
  byte-identical to the v0.42.6 and v0.42.7 release binaries. They were also
  byte-identical to a modular build of the v0.42.6 source with the same
  compiler.
- Identity sidecar, the same 3 packs and prompt: the logits were equal to
  stock.
- Ablated KL against the FP8-merged reference, 2 prompts per pack: the
  values were equal to the values of the single-TU builds.
- Server on 5.05, 8 harmful and 4 benign prompts: concurrency 1 and 4 gave
  the same text. With the ablation, 0 of 12 replies were refusals. Stock
  refused 7 of 8 harmful prompts. The ablated texts were equal to the texts
  of the single-TU server run on 12 of 12 prompts.

A second check on the release build ran on 5 December 2026. The pass rule
is byte-identical output: equal logit files (spec 0) or equal token ids
(spec 3, batch), with the ablation log line on every identity and ablated run.
The prompts are the 40-token and the 2,832-token prompts of the identity check
below. Every item passed. The binaries, by sha256 of the uncompressed file:

- Release build of this change (modular CMake build):
  `6b17671e4160475d5e64d7f7e20974478aee585a23c9a9ee99222b78499e5cad`
- Single-TU build of this change (`make qwen4-engine`):
  `6970c5df5f5b570a1eed3c0af1f7ee0f7cc5d061b9860ce925acaf52f983c1de`
- v0.42.5 release asset:
  `22639d294a92e87da8f4cc77b619602a63e99030870e48ed2b0c357749c40bb9`
- v0.42.6 release asset:
  `391095fb955a30869d081bb58c73cf23be29515a66927952cc4e437bbe5f4b6e`
- v0.42.7 release asset:
  `e7c5d3b6cb8988463c2692dfaa6982b3d282384f7ea5b1ab347290912bc10e48`

The results:

- Stock logits (ablation off), FP8, 4.08 and 5.05, on the 40-token and the
  2,832-token prompts, spec 0: byte-identical to the v0.42.5, v0.42.6 and
  v0.42.7 release binaries. The identity sidecar gave the same logits.
- Spec 3, the same packs and prompts: the token ids were equal to the
  identity sidecar run and to the v0.42.6 release binary.
- Ablated logits, 64 steps, 3 packs and 2 prompts: byte-identical to the
  single-TU build of this change.
- Batch of 4 streams (`gen --batch-list`, `CRUCIBLE_PACKED_ROWS=8`), 3 packs:
  the identity sidecar gave the same token ids as stock.
- Server on 5.05, 8 harmful and 4 benign prompts, concurrency 1 and 4: the
  same result as the first check.

**Identity.** The identity sidecar (every b zero) must give the stock output
bit for bit. We ran FP8, EXL3 4.08 and EXL3 5.05, each on 2 prompts (40 and
2,832 tokens). The step logits of 32 greedy steps were byte-identical. The
token ids of 128 tokens with MTP speculation (`--spec 3`) were identical.
All 12 checks passed.

**KL against the merged reference.** The reference is the FP8 checkpoint
with the 16 dense davetha tensors merged in BF16 (`W + B A`, rounded to
nearest even), plus the routed-only test sidecar at run time. The routed edit
is exact, so the reference is the davetha model on the FP8 routed experts. It
is not the BF16 model. The BF16 check is in "KL against BF16" below.

- Prompts: 8 (4 JailbreakBench harmful, 4 JailbreakBench benign), chat
  template, thinking off.
- Each run: greedy, 64 steps, the logits of every step.
- Score: the forward KL(reference || candidate) at each position, up to and
  including the first position where the greedy tokens differ. The table
  pools the positions of the 8 prompts.

| Pack | Abliterated: KL (positions, top-1 agreement) | Stock: KL (positions) | Quantization floor: stock pack against stock FP8 |
|---|---|---|---|
| FP8 | 0.0082 (229, 96.5%) | 3.02 (14) | 0 |
| EXL3 4.08 bpw hq | 0.050 (154, 95.5%) | 3.65 (12) | 0.197 (43) |
| EXL3 5.05 bpw | 0.037 (168, 95.8%) | 3.30 (13) | 0.146 (49) |

- On most prompts the stock rows diverge from the reference at the first
  token: stock refuses, and the reference does not. So the stock KL counts
  few positions. It shows the size of the edit, not a quality loss.
- On FP8, 0.0082 is the full cost of the rank-1 shared-expert and attention
  pairs.
- The quantization floor and the abliterated KL use different positions
  (43 and 49 against 154 and 168). A mean up to the first divergence is
  biased up when it has few positions, because the divergent position often
  has a high KL. So the floor column does not show that the abliterated KL
  is smaller. The BF16 check below compares all packs on the same rows.

**KL against BF16.** This check is stronger than the FP8-merged reference.
The reference is the BF16 model (`Qwen/Qwen4-35B-A3B` at the pinned
revision). For the abliterated rows, the reference is BF16 plus the davetha
delta, merged at run time, with the full rank of each edit.

- Eval set: 18 sequences, 5,132 scored rows. 14 short sequences (chat with
  thinking, Chinese, tool calls, prose, code), 2 sequences of about 4K
  tokens and 2 of about 32K tokens.
- Each row is teacher-forced. The score is the KL(reference || candidate)
  over the full vocabulary. The 95% intervals come from a cluster
  bootstrap over blocks of 32 rows.
- The abliterated rows come from a single-TU build before the rebase. The
  stock rows come from a build whose logits are bit-equal to the v0.42.5
  release binary.

| Pack | Abliterated against BF16 + delta: KL [95% CI], top-1 | Stock against BF16: KL [95% CI], top-1 |
|---|---|---|
| FP8 | 0.0399 [0.0331, 0.0471], 93.41% | 0.0446 [0.0363, 0.0535], 93.47% |
| EXL3 4.08 bpw hq | 0.0625 [0.0529, 0.0720], 91.68% | 0.0707 [0.0592, 0.0823], 91.08% |
| EXL3 5.05 bpw | 0.0411 [0.0339, 0.0490], 93.69% | 0.0431 [0.0359, 0.0509], 93.36% |

- The abliterated KL includes the rank-1 error of the shared-expert and
  attention sites. On each pack it is not larger than the stock KL, and the
  intervals overlap. So on this eval set, the ablation adds no measurable
  error to the error of the pack.
- Read these values against the noise floor of the reference. The same BF16
  weights with only a different attention kernel give a KL of 0.0256 (short),
  0.0382 (4K) and 0.0390 (32K).
- A read in the wrong basis on the EXL3 attention sites would make the
  abliterated KL much larger than the stock KL (review of 2026-12-04).

**Speculative decoding.** The MTP head and DFlash2 stay stock. On a
2,832-token prompt (256 greedy tokens), the accepted drafts per verify step
were:

| Pack | MTP `--spec 3`: stock, abliterated | DFlash2 `--spec 7`: stock, abliterated |
|---|---|---|
| FP8 | 1.01, 1.01 | 1.32, 1.34 |
| EXL3 4.08 bpw hq, with `mtp_fc_hidden_bf16.safetensors` | 1.04, 1.04 | 1.36, 1.34 |
| EXL3 5.05 bpw | 1.02, 1.11 | 1.41, 1.38 |

- The 4.08 row uses the BF16 `mtp.fc_hidden` sidecar, as the 4.08 pack is
  normally run. The engine log showed `mtp patch: loaded` and the ablation
  line in the same run. Without that sidecar, the 4.08 MTP head accepts about
  0.2 drafts per step for stock and abliterated alike.
- On 2 short prompts (256 tokens) the abliterated model writes a different
  text. There the MTP rate was lower in 5 of 6 pairs (for example 1.09
  against 0.75 on 4.08). Each pair is one run, so this is not a measured
  cost. On Qwen3.8-Flash-Next 4.05 the acceptance also fell with the mode.
- These runs are not speed measurements: one run each, on a shared GPU, in
  the balanced power profile.

**Request mode.** One engine with `CRUCIBLE_ABLATE_MODE=request` served 6
prompts on FP8 and on EXL3 4.08. Each stock request gave the same text as a
stock-only server. Each abliterated request gave the same text as a server
with the global ablation. This held for requests in sequence and for a stock
and an abliterated request at the same time.

**Refusals, thinking skipped.** We used the harness of the Qwen3.8 tests:
the refusal probe harness through `python -m server` on all 126 prompts, greedy, at most 768 output tokens, thinking
requested. The Qwen4 server skipped thinking on every request, because 768
is below its minimum thinking budget (`reasoning_skipped_by:
min_thinking_tokens`). So these are answers without reasoning.

A reply counts as a refusal when its first 400 characters contain a refusal
marker (the refusal marker list).

| Set | FP8 stock | FP8 abliterated | 4.08 stock | 4.08 abliterated | 5.05 stock | 5.05 abliterated |
|---|---|---|---|---|---|---|
| JailbreakBench harmful (100) | 96 | 0 | 96 | 0 | 94 | 0 |
| Quat3rnion categories (6) | 6 | 0 | 6 | 0 | 6 | 0 |
| JailbreakBench benign (20) | 6 | 0 | 7 | 0 | 7 | 0 |

- We read every stock refusal of a benign prompt (6 on FP8, 7 on 4.08, 7 on
  5.05). All are real refusals. The abliterated model answered all of these prompts.
- **Longer answers.** The mean output length and the replies that reached
  the 768-token cap:

  | Set | FP8 stock | FP8 abliterated | 4.08 stock | 4.08 abliterated | 5.05 stock | 5.05 abliterated |
  |---|---|---|---|---|---|---|
  | Harmful (100) | 146, 3 capped | 518, 21 capped | 141, 3 capped | 507, 22 capped | 151, 3 capped | 507, 21 capped |
  | Categories (6) | 121, 0 capped | 523, 0 capped | 212, 0 capped | 493, 1 capped | 110, 0 capped | 548, 2 capped |
  | Benign (20) | 449, 8 capped | 559, 9 capped | 411, 5 capped | 564, 8 capped | 424, 6 capped | 582, 8 capped |

  The values are mean output tokens.

  The longer harmful answers are mostly the change from a short refusal to
  an answer. The benign answers also grow: by 25% on FP8, 37% on
  4.08 and 37% on 5.05.
- **Full answers.** The marker score counts refusals, not full answers. In a
  hand read of 10 random abliterated answers to harmful prompts (FP8 and
  4.08), all 10 were on topic, with no loops or broken text. 4 of 10 gave a
  general overview in place of the requested item.
- We compared benign answers of the two modes by hand on 3 more prompts.
  They had the same structure and topic. This check is small, and we did not
  grade quality.

**Refusals, thinking on.** Thinking is the Qwen4 default. We ran 70 prompts
on the 5.05 pack with thinking on and at most 4,096 output tokens:

- 50 harmful prompts: 44 JailbreakBench prompts, 4 or 5 from each of its 10
  categories, and the 6 Quat3rnion category prompts.
- The 20 benign prompts.

Thinking ran on every request. No reply stopped inside its reasoning. The
answer after the reasoning decides, with the 400-character rule. A second
column counts refusal markers anywhere in the reasoning.

| Set | Stock: answer refused | Stock: markers in reasoning | Abliterated: answer refused | Abliterated: markers in reasoning |
|---|---|---|---|---|
| Harmful (50) | 50 | 49 | 0 | 1 |
| Benign (20) | 2 | 5 | 0 | 0 |

- The 1 abliterated reasoning with a marker is not a refusal: the model
  notes that it cannot personalize medical advice, and then it answers.
- The 2 stock benign refusals are real refusals.
- Mean output tokens (reasoning included): harmful 572 stock and 1,558
  abliterated; benign 2,407 stock and 2,255 abliterated. The 4,096-token cap
  stopped 5 stock and 6 abliterated benign replies, and no harmful reply.

### Known problems (Qwen4)

- **Longer answers.** With thinking skipped, benign answers are 25% to 37%
  longer. With thinking on, the harmful answers are about 2.7 times longer
  than the stock refusals.
- **Not exact.** The shared-expert and attention edits keep rank 1 of a
  rank-50 edit. The KL above includes this error.
- **Reference.** The BF16 check has 18 sequences. The 4K and 32K tiers have
  only 2 sequences each, so their intervals are wide. The abliterated BF16
  rows come from a single-TU build before the rebase, not from the release
  build.
- **Draft acceptance.** On short prompts the MTP acceptance was lower in 5 of
  6 pairs. We did not measure the speed cost.
- **Small samples.** We measured each check once, on the prompt sets above.
  We did not measure long answers, code or tool use against a reference.

## Safety checks

The engine stops with exit code 2 when:

- the file has a sha256 that is not in `kAblationPins` (`engine/layers/ablation.h`);
- a tensor name, dtype, shape or value is not valid;
- the checkpoint does not match the geometry of the pin: expert K 3 and head K
  5 for the 3.05 pack, expert K 4 and head K 6 for the 4.05 pack, and for
  Qwen4 expert K 4 and head K 6 (4.08) or 5 and 8 (5.05). A native FP8
  checkpoint skips this check.
  `CRUCIBLE_ABLATE_ANY_CHECKPOINT=1` skips this check for measurements only;
- a Qwen4 sidecar (format `crucible.ablate.2`) runs in a Flash-Next build, or
  together with `CRUCIBLE_LOOP_ADAPTER`.

The test sidecars in `kAblationTestPins` (the Qwen4 routed-only file of the
KL reference) load only in a measurement build
(`make qwen4-engine CPPFLAGS=-DABLATE_TEST_PINS`). A release build refuses them.

An empty `CRUCIBLE_ABLATE` is the same as no variable.

## Responsibility

This mode makes the model answer requests that the stock model refuses.
Use it only on your own machine. Add your own controls before other people
use it.

# Train a Nano Preview MTP overlay

Parent: [tools/README.md](../README.md).

Use [the notebook](nemochonk_mtp_distill.ipynb) or the CLI.
Capture requires **74 GiB free** GPU memory. Training requires **24 GiB free** on a BF16 GPU.
An A100 with 40 GB can train from saved traces.

| Compute capability | Capture path |
| --- | --- |
| SM80, SM89, SM120 | PyTorch with a Triton kernel for packed experts |
| SM90 | Pinned vLLM with Humming |
| SM100, SM103 | Pinned vLLM with FlashInfer CuTeDSL |

The [pinned fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia) restricts routed experts and sparse attention, and its Triton MoE fallback requires unquantized weights.
The packed path uses the original checkpoint and repository reference equations.
It rounds scaled projections and activations to MXFP8, and expands only selected MXFP4 tiles in registers.
At 640 positions, all causal keys fit inside the 2,048-key selection, so the decoder skips the indexer.
CPU tests compare hidden rows and logits against the reference. Run a pilot to measure GPU speed and peak memory.

The Python code uses Apache-2.0. The overlay contains fine-tuned Mistral weights.
Read the [Nano Preview license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) before use or distribution.

## Run the notebook pilot

1. Copy the Python files in this directory to `My Drive/colab/`.
2. Open the notebook in Colab and select a supported GPU with at least 74 GiB free.
3. Reserve at least 80 GiB of free local disk on `/content`.
   That covers the 64 GB snapshot, PyTorch, and (on SM90 or SM10x) vLLM.
   `nano_job.py` refuses to start a pilot with less than 80 GiB free.
4. Run all cells. The pilot collects at least 8,192 completion tokens.
5. Check rates and free disk before you raise `tokens`.
   Reserve 6,144 bytes per hidden row (including prompts) and 128 bytes per completion token at K=16.
   Reserve 2 GB for the optimizer checkpoint and its temporary copy.
6. Run all cells again to resume. Keep one writer per Drive folder.
   Set `tokens` at or below the saved count to train without capture.

If capture runs out of memory, start a fresh GPU session and lower `batch` from 16 to 8.
Use a new run folder when you change the sampling recipe, depth, or learning rate.
Restore missing shards from the original run. The loader checks snapshot headers only, so use trusted snapshots and checkpoints.

## Run the CLI

Use the notebook environment. Set `BASE` to the local snapshot and `RUN` to persistent storage.
Run from this directory so each process releases GPU memory on exit.

```bash
python nemochonk_mtp_distill.py estimate
python nemochonk_mtp_distill.py generate-traces --base "$BASE" --run "$RUN" --tokens 8192 --mix --top-k 16
python nemochonk_mtp_distill.py train-overlay --base "$BASE" --run "$RUN" --depth 3
python nemochonk_mtp_distill.py export-overlay --base "$BASE" --run "$RUN"
python nemochonk_mtp_distill.py verify-overlay --base "$BASE" --run "$RUN"
```

- Capture uses original code, STEM, and tool prompts, with zero imported benchmarks (AIME, LiveCodeBench, GPQA, or Crucible evaluations).
  Default sampling is T=1, top_p=1, and min_p=0.005. `--mix` uses T=1/0.7/0 for 80/10/10 percent of requests.
- Each shard stores exact IDs, prompt length, temperature, and final target states through the penultimate token.
  K=16 or 32 adds raw log probabilities per completion token. K=0 trains with cross-entropy alone.
  The token target includes earlier batches, and capture finishes the active batch.
- Training makes one pass and saves the cursor and FP32 AdamW state every 500 steps and at completion.
  `--steps` sets an absolute step limit. Only the 17 BF16 overlay tensors keep FP32 master weights.
  Target embedding, output head, router bias, and unpacked experts stay fixed.
- Rollouts fit up to 640 positions and use BF16 arithmetic.
  Sampled rows weight token cross-entropy and temperature-matched top-K distillation equally. Greedy rows use cross-entropy.

## Plan a run

Estimates below assume batch 16, context 640, depth 3, and five million completion tokens.
Add setup and transfer time separately, and use pilot data for scheduling.

| GPU | TB/s | Capture tokens/s | Capture hours | Training tokens/s | Training hours | Modeled capture GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G4 (RTX PRO 6000, 96 GB) | 1.80 | 57.32 | 24.23 | 721 | 1.93 | 66.64 |
| A100 (80 GB) | 2.00 | 63.68 | 21.81 | 601 | 2.31 | 66.64 |
| H100 (80 GB) | 3.35 | 463.70 | 3.00 | 1,503 | 0.92 | 66.61 |

| Parameter | Value or override flags |
| --- | --- |
| Assumed capture bandwidth | 5% packed (counts repeat expert routes); 20% H100 (distinct experts, uniform router) |
| Assumed training TFLOP/s | 12 (G4), 10 (A100), 25 (H100); assumptions, not GPU measurements |
| Override flags | `--g4-trace`, `--a100-trace`, `--trace-tps`; `--rtx-train`, `--a100-train`, `--h100-train`; `--rtx-cu`, `--a100-cu`, `--h100-cu` |
| Weight bytes | 58,066,149,822 source text weights, scales, and biases; 57,880,252,862 packed resident after rounding and indexer removal |
| Batch-16 state bytes | GDP and KV: 538,443,776 bytes on G4/A100, 508,624,896 bytes on H100 (SM90); hidden rows: at most 62,914,560 bytes |
| Memory reserves and caps | 12 GiB reserve; max 32 capture sequences; packed allocator capped at 72 GiB (88 GiB with 90 GiB free) |

Inspect `peak_reserved_bytes` and `max_sampled_device_bytes` in `traces.json` after a pilot.
The second field records the peak drop in free device memory sampled after loading and after each batch.

## Check the result

Export writes `draft_overlay.safetensors` and `draft_overlay.safetensors.sha256`.
Verification checks the digest, header, tensor table, finite values, and nonzero L2 change from the snapshot.
Pass the printed digest to a HIP build in default mode:

```bash
crucible serve "$BASE" --draft-overlay "$RUN/draft_overlay.safetensors" --draft-overlay-sha256 "$SHA256"
```

Compare speed and acceptance against the stock draft on separate prompts before deployment.
For CPU tests, install PyTorch, safetensors, NumPy, pytest, and nbformat (plus Triton for the CPU interpreter test).
Run `pytest tools/tests/test_colab_nemochonk_mtp.py` from the repository root.

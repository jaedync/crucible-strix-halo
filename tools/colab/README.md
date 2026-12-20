# Train a Nano Preview MTP overlay

Use [the notebook](nemochonk_mtp_distill.ipynb) with an H100 for trace capture.
Use an H100 or RTX PRO 6000 for offline training.
The [pinned Mistral fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
uses Humming on SM90. Its Blackwell expert kernels require SM100 or SM103.
The RTX PRO 6000 uses SM120.

The Python code uses Apache-2.0. The overlay contains fine-tuned Mistral weights.
Read the [Nano Preview license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) before use or distribution.

## Run the pilot

1. Copy the four Python files in this directory to `My Drive/colab/`.
2. Open the notebook in Colab. Select an H100 with at least 74 GiB free.
3. Reserve 64 GB of local disk for the snapshot, plus space for PyTorch and vLLM.
4. Run all cells. The pilot collects at least 8,192 completion tokens.
5. Check the rates and free space before you increase `tokens`.
   Allow 6,144 bytes per hidden row, including prompt rows, plus 128 bytes per completion token at K=16.
   Allow 2 GB for the optimizer checkpoint and its temporary copy.
6. To resume, run all cells again. Keep one writer per Drive folder.
   To train on the RTX, set `tokens` at or below the saved count.

If capture runs out of memory, start a fresh H100 session. Reduce `batch` from 16 to 8.
Use a new run folder to change the sampling recipe, depth or learning rate.
Restore missing shards from the original run. The loader checks the snapshot headers, not the full weight payload.
Use only trusted snapshots and checkpoints.

## Run the CLI

Use the notebook environment. Set `BASE` to the local snapshot and `RUN` to persistent storage.
Run from this directory. Each process releases GPU memory on exit.

```bash
python nemochonk_mtp_distill.py estimate
python nemochonk_mtp_distill.py generate-traces --base "$BASE" --run "$RUN" --tokens 8192 --mix --top-k 16
python nemochonk_mtp_distill.py train-overlay --base "$BASE" --run "$RUN" --depth 3
python nemochonk_mtp_distill.py export-overlay --base "$BASE" --run "$RUN"
python nemochonk_mtp_distill.py verify-overlay --base "$BASE" --run "$RUN"
```

- Capture uses original code, STEM and tool instructions. It imports no benchmark prompts, including AIME, LiveCodeBench, GPQA or Crucible evaluations.
  The default is T=1, top_p=1 and min_p=0.005. The mix uses T=1/0.7/0 for 80/10/10 percent of requests.
- Each shard stores exact IDs, the prompt length, temperature and final target states through the penultimate token.
  K=16 or 32 adds raw log probabilities per completion token. Use K=0 for cross-entropy alone.
  The token target includes previous batches. Capture finishes the last batch.
- Training makes one pass. It saves the next sample position and FP32 AdamW state every 500 steps and at the end.
  The optional `--steps` limit includes earlier steps. Only the 17 BF16 overlay tensors have FP32 master weights.
  The target embedding, output head, router bias and unpacked experts stay fixed.
- Each rollout uses recorded tokens and recurrent draft states. At most 640 positions fit in a trace.
  All causal keys fit inside the 2,048-key DSA selection. Training uses BF16 arithmetic, not the engine's packed projections.
  For sampled rows, the loss gives equal weight to token cross-entropy and temperature-matched top-K distillation.
  Greedy rows use token cross-entropy.
- The estimator uses tensor sizes and a 12 GiB reserve. Its batch limit covers memory only.
  The default rates assume 20% of 3.35 TB/s for capture and 25/12 effective TFLOP/s for H100/RTX training.
  Set `--trace-tps`, `--h100-train` and `--rtx-train` from the pilot.
  Enter the displayed hourly rates with `--h100-cu` and `--rtx-cu`. Add setup time separately.

## Check the result

Export writes `draft_overlay.safetensors` and `draft_overlay.safetensors.sha256`.
Verification checks the file digest, header, tensor table, finite values and nonzero L2 change from the snapshot.
Use the printed digest with a HIP build in default mode:

```bash
crucible serve "$BASE" --draft-overlay "$RUN/draft_overlay.safetensors" --draft-overlay-sha256 "$SHA256"
```

Compare speed and acceptance with the stock draft on separate prompts before deployment.
For the CPU tests, install PyTorch, safetensors, NumPy, pytest and nbformat.
Run `pytest tools/tests/test_colab_nemochonk_mtp.py` from the repository root.

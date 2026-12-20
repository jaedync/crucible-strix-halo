# Train a Nano Preview MTP overlay

Use [the notebook](nemochonk_mtp_distill.ipynb) or the local catcher.
Capture needs **74 GiB free**. Training needs **24 GiB free** on a BF16 GPU.
An A100 with 40 GB can train from saved traces.

| Compute capability | Capture path |
| --- | --- |
| SM80, SM89, SM120 | PyTorch with a Triton kernel for packed experts |
| SM90 | Pinned vLLM with Humming |
| SM100, SM103 | Pinned vLLM with FlashInfer CuTeDSL |

The [pinned fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia)
restricts both routed experts and sparse attention. Its Triton MoE fallback needs unquantized weights.
A Marlin switch alone cannot supply Nano's clamped activation and sparse attention.
The packed path uses the original checkpoint and the repository's reference equations.
It rounds scaled projections and activations to MXFP8 precision. It expands only the selected MXFP4 tiles in registers.
At 640 positions, all causal keys fit in the 2,048-key selection. The decoder skips the indexer.
The CPU tests compare hidden rows and logits with the reference. GPU speed and peak memory require a pilot.

The Python code uses Apache-2.0. The overlay contains fine-tuned Mistral weights.
Read the [Nano Preview license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) before use or distribution.

## Use the catcher

Use Python 3.12 or later on Linux. Put an authenticated `google-colab-cli` 0.8.1 or later on `PATH`.
Use one client per account. Run these commands from this folder.
The first command only prints the plan. Each command with `--max-units` can spend compute units.

```bash
python colab_catcher.py --gpus G4 A100:high-mem
python colab_catcher.py --mode pilot --max-units 40 --max-wall-s 7200
python colab_catcher.py --mode full --tokens 5000000 --max-units 40 --max-wall-s 21600
```

- The catcher checks the balance and all sessions before each attempt. Only HTTP 503 starts another attempt.
  It tries G4 first, then A100 with high memory. Each new round waits 300 seconds with 10% jitter.
- Each allocation needs 80 GiB of free local storage. It starts with a fresh 8,192-token pilot.
  The catcher checks the loss on the same trace before and after training. This is a smoke test, not a quality score.
  Full mode requires a lower loss, successful `verify-overlay` and a matching download digest.
- Full mode mounts Drive after the pilot. Grant access in the terminal if the CLI requests it.
  Each complete shard and its manifest go to `My Drive/nano-mtp-full`. Training saves every 500 steps and at the end.
  Allow about 40 GB on Drive for five million tokens, plus checkpoint space. Short answers increase prompt overhead.
  Repeat the full command to resume. Each invocation has a separate budget and a new pilot.
- The local folders `nano-results/pilot` and `nano-results/full` contain the verified overlay, its SHA-256 file and `metrics.json`.
  Set `--output` to keep separate runs. The CLI transfers the overlay in 8 MiB parts.
- The wall limit includes waiting. The catcher checks usage during long commands and reserves time for checkpoint and stop.
  It uses the larger of the balance decrease and elapsed time at the highest observed rate, with a rounding margin.
  Before assignment it assumes 60 units/hour for the startup reserve. Very small limits prevent allocation.
- On a limit, SIGINT, SIGHUP or SIGTERM, the catcher requests a checkpoint during execution and stops only its named session.
  It checks the session list, usage rate and assignment count. The CLI cannot set a server-side spending limit.
  A client crash, network loss or delayed billing can prevent enforcement.
  If shutdown is uncertain, check `colab sessions` and `colab usage` immediately.
  Stop the printed name with `colab stop --session NAME` if it remains active.
  If assignment times out before the CLI saves the name, check for an unnamed assignment in Colab.

## Run the notebook pilot

1. Copy the Python files in this directory to `My Drive/colab/`.
2. Open the notebook in Colab. Select a supported GPU with at least 74 GiB free.
3. Reserve 64 GB of local disk for the snapshot, plus space for PyTorch and, on SM90 or SM10x, vLLM.
4. Run all cells. The pilot collects at least 8,192 completion tokens.
5. Check the rates and free space before you increase `tokens`.
   Allow 6,144 bytes per hidden row, including prompt rows, plus 128 bytes per completion token at K=16.
   Allow 2 GB for the optimizer checkpoint and its temporary copy.
6. To resume, run all cells again. Keep one writer per Drive folder.
   To train without capture, set `tokens` at or below the saved count.

If capture runs out of memory, start a fresh GPU session. Reduce `batch` from 16 to 8.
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

## Plan a run

These are estimates for batch 16, context 640, depth 3 and five million completion tokens.
Add setup and transfer time separately. Use pilot measurements for scheduling.

| GPU | TB/s | Capture tokens/s | Capture hours | Training tokens/s | Training hours | Modeled capture GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G4 (RTX PRO 6000, 96 GB) | 1.80 | 57.32 | 24.23 | 721 | 1.93 | 66.64 |
| A100 (80 GB) | 2.00 | 63.68 | 21.81 | 601 | 2.31 | 66.64 |
| H100 (80 GB) | 3.35 | 463.70 | 3.00 | 1,503 | 0.92 | 66.61 |

The packed model assumes 5% effective bandwidth. It counts each expert route, including repeat reads.
The H100 model assumes 20% and counts distinct experts for a uniform router.
Training assumes 12, 10 and 25 effective TFLOP/s respectively. These rates are assumptions, not GPU measurements.
Use `--g4-trace`, `--a100-trace` and `--trace-tps` (H100) to replace capture rates.
Use `--rtx-train`, `--a100-train` and `--h100-train` for training.
Set `--rtx-cu`, `--a100-cu` and `--h100-cu` to the displayed hourly rates.

The four snapshot headers give 58,066,149,822 bytes for text weights, scales and biases.
The packed decoder retains 57,880,252,862 bytes after projection rounding and indexer removal.
At batch 16, GDP and KV use 538,443,776 bytes. Hidden rows use at most 62,914,560 bytes.
The estimate includes all source tensors and a 12 GiB reserve for loading, workspace, graphs, logits and allocator overhead.
The memory-only batch limit uses nominal capacity. Capture accepts at most 32 sequences.
The packed decoder limits the PyTorch allocator to 72 GiB, or 88 GiB with 90 GiB free.
Check `peak_reserved_bytes` and `max_sampled_device_bytes` in `traces.json`. The latter samples the change in free memory after loading and after each batch.

## Check the result

Export writes `draft_overlay.safetensors` and `draft_overlay.safetensors.sha256`.
Verification checks the file digest, header, tensor table, finite values and nonzero L2 change from the snapshot.
Use the printed digest with a HIP build in default mode:

```bash
crucible serve "$BASE" --draft-overlay "$RUN/draft_overlay.safetensors" --draft-overlay-sha256 "$SHA256"
```

Compare speed and acceptance with the stock draft on separate prompts before deployment.
For the CPU tests, install PyTorch, safetensors, NumPy, pytest and nbformat.
Install Triton to include the CPU interpreter test.
Run `pytest tools/tests/test_colab_nemochonk_mtp.py tools/tests/test_colab_catcher.py` from the repository root.

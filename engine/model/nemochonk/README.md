# NemoChonk Nano

This module defines the Nano Preview checkpoint, text model, MTP head and device operations.
The host and HIP builds use the same forward schedule. The FFI layer manages requests, sampling and rollback.

The default GPU path packs the GDP inputs as Q4 and the GDP outputs as Q6.
The DSA query, key, value and output projections use Q6.
The dense and shared FFNs use Q5.
These projections use one fitted BF16 scale per 32 weights.
The target uses Q8 for the router, routed down and up projections, index projections and first 65,536 vocabulary rows. The remaining rows use Q6.
The draft uses Q4 for large projections and the first 16,384 vocabulary rows.
For each remaining band of 32 IDs, the draft scores one candidate with the target weights.
The previous committed row ranks these candidates. It uses coarse scores when the target screens that row.

The target checks all 262,144 IDs. For eligible greedy and min-p requests, it first scores the vocabulary in Q4.
A Cauchy-Schwarz bound covers the difference from the stored Q8 and Q6 weights, including a rounding allowance.
The target skips an ID only if its upper bound is strictly below the cutoff from an exact candidate.
It computes the original score for every survivor. A full-logit request repeats the original projection from the saved input.
Each phase can use the screen for greedy or unpenalized min-p draws.
Penalties, sampled grammar constraints, top-k or top-p filtering, logprob requests, wide margins and batches above eight rows use the full projection.
Both modes keep the routed experts in MXFP4.

For the `full-k54` EXL3 trunk (default in `./crucible setup`; opt out with `--nemo-trunk stock`), set the `NEMO_TRUNK` environment variable (with the `CRUCIBLE_` prefix) to a directory with
`trunk.safetensors` and `trunk.safetensors.index.json`, or pass `--trunk DIR` to `crucible serve`.
Use the version 1 `nemochonk.exl3.mul1` pack with policy `full-k54`, beam 64 and sigma_reg 0.30.
The HIP loader checks the base shards and sidecar digest before it makes the weights available.
The pack has 144 logical projections and 240 matrices because each GDP input has four parts.
GDP keys use K4. The other matrices use K5. The draft and routed experts keep their original formats.
The sidecar requires non-exact inference. Unset the variable to use the stock trunk weights.

In non-exact mode (`EXACT=0` with the `CRUCIBLE_` prefix), `native_prefill` (`NativePrefill::kAll`, `+2,688 MiB`) is enabled by default for both `full-k54` and stock trunks.
Append `,native_prefill=off` to a trunk directory (or set `NEMO_TRUNK=native_prefill=off` with the `CRUCIBLE_` prefix for the stock trunk) to disable the native prefill overlay.
Override modes `native_prefill=mx8`, `native_prefill=bf16`, and `native_prefill=fp32_gdp` remain accepted.

Download the prebuilt `full-k54` sidecar (`1.88 GB`) from Hugging Face:

```sh
hf download jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54 \
  --local-dir ./NemoChonk-Nano-95B-A7B-EXL3-full-k54
(cd NemoChonk-Nano-95B-A7B-EXL3-full-k54 && sha256sum -c SHA256SUMS)
```

Or build the `full-k54` sidecar locally from `mistralai/NemoChonk-Nano-95B-A7B-Preview` on a ROCm host (`rocblas` and `rocsolver` required):

```sh
cmake --build build --target nemochonk_trunk_capture nemochonk_trunk_encode nemochonk_trunk_pack
uv run tools/nemochonk_trunk_windows.py /path/to/NemoChonk-Nano-95B-A7B-Preview/tekken.json ./cal
build/bin/nemochonk_trunk_capture /path/to/NemoChonk-Nano-95B-A7B-Preview ./cal/windows.i32 ./capture
build/bin/nemochonk_trunk_encode /path/to/NemoChonk-Nano-95B-A7B-Preview ./capture ./raw --no-control
build/bin/nemochonk_trunk_pack ./raw ./full-k54
```

Exact mode uses the original MXFP8 and BF16 projections.
Default builds (`NEMOCHONK_PREFILL_16K=ON`) process up to 16,384 prompt tokens per pass in non-exact mode and 256 in exact mode.
The CPU reference uses 256. With multiple slots, the default GPU mode yields after 512 prompt tokens while another slot decodes.

`NEMOCHONK_PREFILL_16K` is `ON` by default, and `NEMOCHONK_WIDE_PREFILL` is `OFF` by default.
To select a smaller pass size in a source build, pass `-DNEMOCHONK_PREFILL_16K=OFF` (4,096 rows) or `-DNEMOCHONK_PREFILL_16K=OFF -DNEMOCHONK_WIDE_PREFILL=ON` (8,192 rows).
If both are `ON`, `NEMOCHONK_PREFILL_16K` sets the limit.
The values below are for the `full-k54` pack on a Radeon 8060S:

| Option | Tokens per pass | GPU memory | Longest pass of a 16K prompt |
|---|---|---|---|
| `-DNEMOCHONK_PREFILL_16K=OFF` | 4,096 | base | about 1.5 s |
| `-DNEMOCHONK_PREFILL_16K=OFF -DNEMOCHONK_WIDE_PREFILL=ON` | 8,192 | +954 MB | about 2.8 s |
| `NEMOCHONK_PREFILL_16K=ON` (default) | 16,384 | +2,919 MB | about 5.4 s |

When no slot decodes, a cancel or a new request waits for the end of the current pass.
When a slot decodes, these options do not change the limit of a pass.
`NEMOCHONK_PREFILL_16K=ON` adds 1,152 MiB to `kWorkspaceBudget` relative to 4,096-row builds, and `kVisionWorkspaceBytes` stays at 528 MiB across all pass sizes.
Prompts of up to 16,384 tokens complete in one pass.

With one GPU slot, the server defaults to MTP-5 at temperature zero and MTP-3 at positive temperatures.
Set `spec` to select a depth from 0 through 5.
The verifier can check two extra alternatives at the first two steps, up to eight rows in total.
Only the target selects tokens. No pass emits more than `spec + 1` tokens from MTP.
Exact mode and sessions with multiple slots limit MTP to three steps.

Set `think_moe_top_k` to 1 through 32 to change the number of experts during thinking.
The router ranks experts by sigmoid score plus bias. The bias does not enter the weights.
By default, the router divides each score by the sum of the selected scores and multiplies by 3.16.
With `think_moe_alpha_norm: true`, the denominator uses the top 10 scores instead.
The native width of 10 uses the original kernels with either setting.

Nano prefills the original prompt at the native width of 10, even when thinking starts immediately.
Stock and routed requests share native prompt prefixes in RAM and on SSD within the same tenant and ablation mode.
A non-native width applies only to generated reasoning tokens. Nano keeps all generated rows private for these requests.

MTP and lookup can propose tokens during thinking.
The draft uses its native experts. The target verifies all proposed rows with the route and sampler of the first row.
When an emitted delimiter changes either setting, the verifier stops before it accepts the delimiter as an input.
The next pass consumes `[/THINK]` at width 10 with the output sampler.
On replay, `think_moe_start` gives the original prompt length. The engine advertises this field in `ready`.
The routed interval starts there and stops before `think_moe_end`, the zero-based position of the closing token.
An open reasoning interval extends to the end of the supplied IDs. Equal boundaries mean that the model skipped thinking.
A legacy request with only a positive `think_moe_end` replays from position zero.

Use `--lookup 7` for exact suffix proposals on copy and edit requests.
Default mode uses MTP-3 through five active requests, MTP-2 at six or seven, and MTP-1 at eight.
Exact mode keeps MTP-3 through eight active requests.
A session can use one to eight slots. Each slot owns its KV and GDP state.
The target packs up to 32 rows. The GPU groups expert routes across slots without a host synchronization.
Use `nemochonk_rollback_gpu CHECKPOINT --batch` to check token and logit parity across layouts.

Build `nemochonk_gpu_tests` to compile the device checks.
Run `bin/nemochonk_kld_gpu CHECKPOINT` to compare full logits on the same token prefixes.

See [the design](../../../docs/NEMOCHONK_DESIGN.md) for the tensor layout and the numerical contract.

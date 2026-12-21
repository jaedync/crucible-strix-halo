# NemoChonk kernel checks

These standalone HIP headers target gfx1151 Wave32. They use HIP streams and caller-owned buffers.
The launch functions return a HIP status. The caller checks for errors when it synchronizes the stream.
Use disjoint allocations unless the interface explicitly accepts the same buffer twice.

## Source formats

- Model: [NemoChonk Nano 95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
- Reference: [Mistral5 NemoChonk](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).
- Use the checkpoint layouts, not the swizzled CUDA working buffers.

### Projections

Include `engine/model/nemochonk/kernels/tiled.h`. Use the namespace `crucible::nemochonk::kernels`.

1. Keep unscaled BF16 weights intact. This includes the output head, which has 262144 rows of 3072 values.
2. For an MXFP8 target, call `PrepareDense` once on the mutable BF16 staging buffer. Clear the device error flag first.
   Reject the tensor if the flag becomes nonzero. Do this before you publish the read-only weight view.
   Each FP32 scale applies to 32 consecutive columns. The conversion divides by the scale, rounds to saturated E4M3FN, then restores the scale.
3. Call `PrepareInput` once per input. Set `mx=true` for MXFP8 projections and routed experts.
   This rounds through BF16 and applies dynamic MXFP8 scaling to each group of 32 values.
   For plain BF16, set `mx=false`. The resulting FP32 storage holds rounded values.
4. Use `DenseProject` with row-major FP32 activations. The output stride counts floats. K must be a multiple of 256.
5. Use `ExpertProject` with four device pointer arrays in one table. The order is W1, S1, W2, S2, with 512 entries each.
   W1 has shape [4096,384] and S1 has shape [4096,24]. W2 has shape [768,2048] and S2 has shape [768,128].
   The low nibble gives the even column. Scale byte zero means 2^-127. Call `format::ValidBlock` at load time to reject NaN and overflow.
   The two latent projections use BF16 [768,3072] and [3072,768] weights.
6. Pass ten IDs per token. Set `down=false` for W1 and `down=true` for W2. Only W1 accepts `activate=true`.
   The fused path rounds the projection and the tanh clamp to BF16 before it squares the positive part.
   Prepare the W2 activations after this step. W2 reads one row per route. Both projections keep the original route order.

Pass the engine's exact flag to both projection functions. Exact mode uses the decode reduction for all batch sizes.
This preserves the single-row arithmetic order. WMMA can differ from a serial FP32 sum and from decode.
In the other mode, `ExpertProject` uses decode through 16 tokens, then coalesced LDS tiles. The dense switch is at nine tokens.
For grouped prefill, allocate `TileBound(slots)` descriptors and two separate integer arrays of length `slots`.
Use `slots = 10 * rows` with at most 4096 rows. The grouping step requires no host synchronization.
Reuse the plan from `GroupRoutes` for W1 and W2 while the routes stay the same.
The register, LDS, packed and panel kernels all accept this plan.
A replay must run grouping again if the IDs change. IDs outside 0 through 511 produce zero outputs.

For two to four rows, call `ExpertDecode` once for the entire window. Do not loop over tokens.
W1 reads [R,768] and writes [R,10,4096]. W2 reads [R,10,4096] and writes [R,10,768].
Each expert that occurs twice or more shares its weight loads, even if its rank changes.
Forty distinct IDs in four rows still require forty matrices.

### Packed MXFP8 weights

Include `engine/model/nemochonk/kernels/mxfp8.h`. Use this option instead of `PrepareDense` when the checkpoint supplies scales.

1. Allocate separate device buffers for `n*k` E4M3FN bytes and `n*k/32` UE8M0 bytes.
2. Clear a separate device error flag. Call `PackMx8` on the original BF16 and FP32 pair.
3. Check the error flag after the stream completes. Use the packed matrix only when the flag is zero.
4. Prepare the input with `mx=true`. Call `Mx8Project` with the packed view, input, output, row count, output stride, exact flag and stream.

Only 104 of the 524 non-routed trunk matrices have scales. These 104 matrices all reside in shard 1.
The packed path preserves the projected arithmetic of the MXFP8 control. MXFP8 rounding can change the original BF16 weights.

### Lossless BF16 and WMMA

Include `engine/model/nemochonk/kernels/huffman_device.h` for the 3072-column head and unscaled BF16 matrices.
Use `huffman::Pack` once on the row-major host data. Upload the words, row descriptors and table into separate device allocations.
Set `groups = n*K/3072` for a row-major matrix with n outputs and K columns.
Construct `huffman::View{words, index, table, word_count, groups, escape_bits}` from those addresses and the host metadata.
Use `huffman::Project<K>(view, x, y, R, stream)` for R from 1 to 8. The contiguous output has shape [R,n].
For K=3072, each lane uses four FMA chains and an ascending XOR reduction.
For K=768 or 1536, each lane uses one chain and a descending reduction.
Native fallback groups use the same order as compressed groups.

For exact trunk projections, use `huffman::ProjectExact`. Pass the scratch capacity in BF16 elements.
For R above 8, this function restores all groups and calls `DenseDecode` with the original dimensions.

For prefill, `huffman::ExpandRows(view, first, count, scratch, stream)` writes `count*3072` BF16 values, starting at scratch[0].
Use the same stream for the next dense projection. Set the output address to `y+first*(3072/K)` and the stride to n.
Reuse the workspace for the next matrix or range. The largest GDP projection needs 54 MiB to restore all rows at once.
Use `DenseDecode` for exact arithmetic. A short output window can also use `huffman::Project` directly.

Include `engine/model/nemochonk/kernels/panel.h` for the 128-column WMMA variants.
Call `PrepareInput` first. Each FP32 input must already hold a BF16 value.
The panel kernels read the high half of each input. They use two LDS stages and retain ascending K order.
`DensePanel` takes the arguments of `DensePrefill`. `ExpertPanel` takes the arguments of `ExpertPrefill`.
`Mx8Panel` takes the arguments of `Mx8Project` except the exact flag. Use these variants only for WMMA.

### Recurrence and sparse attention

- `gdp.h`: use `GdpRows` for Q, head-major K and V, and the output gate. Put decay and head-major beta logits in a separate row.
  Stack the BF16 convolution filters in Q, K, V order. Zero the state and the three history rows at the start of a sequence.
  A verify call with snapshots leaves live state intact. Call `AcceptGdpPrefix` with the number of accepted rows, including zero.
  Supply the extra two history rows that overlap consecutive snapshots. Use `LaunchGdpPrefill` for a contiguous chunk.
  Set `native=true` on `LaunchWideResidual` to round the three streams, read factors, mix and normalized output through BF16.
- `dsa.h`: use one request per batch. Normalize index inputs before packing. Each target KV row occupies 528 bytes.
  Store the index keys in separate pages of 64 positions. Each page ends with 64 FP32 scales.
  Score the four index heads, select the best 2048 visible positions, then run split-K MQA with `dsa_workspace_bytes` of aligned storage.
  The draft uses a different KV type. Counts and positions are launch parameters. Update them before graph replay if they change.

## Reproduce the checks

Use ROCm 10.2 with Clang, C++20 and Python 3. Run the build from the repository root.
Set `MODEL` to the pinned checkpoint directory. Set `OUT` to an absolute path for the binaries and samples.
Run the device commands only on an available GPU under the required lease.

~~~sh
bash bench/nemochonk_kernels/build.sh "$OUT"
python3 bench/nemochonk_kernels/samples.py "$OUT" --checkpoint "$MODEL"
cd "$OUT"
for mode in 0 1; do
  export CRUCIBLE_EXACT=$mode
  ./linear$mode
  ./linear$mode --native
  ./mx8$mode
  ./gdp$mode
  ./dsa$mode
done
./gdp1 --bench
./dsa1 --bench
./linear_bench "$MODEL" decode
./linear_bench "$MODEL" verify
./linear_bench "$MODEL" panel
./linear_bench "$MODEL" prefill
./linear_bench "$MODEL" paired
./linear_bench "$MODEL" dense
./mx8_bench "$MODEL/consolidated-00001-of-00004.safetensors" verify
./mx8_bench "$MODEL/consolidated-00001-of-00004.safetensors" bench
./huffman_bench "$MODEL/consolidated-00004-of-00004.safetensors" 12849768 262144
./huffman_bench "$MODEL/consolidated-00001-of-00004.safetensors" 288793874 12288
./trunk_bench --self-test
./trunk_bench --exact
./trunk_bench "$MODEL" --prefill
for shard in 1 2 3; do
  ./trunk_bench "$MODEL" "$shard" > "trunk-$shard.log"
done
~~~

The native linear test uses one complete expert and 256 dense rows. It also tests the routing permutations with synthetic IDs.
The performance probe loads all 512 layer-12 experts in numeric order and uses synthetic, balanced top-10 routes.
Only use the benchmark offsets with the pinned checkpoint. The Huffman probe compares the stored BF16 values without MXFP8 preparation.

The `--exact` probe compares eight synthetic shapes at R=1, 4 and 8.
It checks each FP32 output against `DenseDecode` and flushes 64 MiB before each timed launch.
Use the CMake target `nemochonk_huffman_gpu` for full GPU parity checks, including prefill and native fallback.
Use `nemochonk_huffman_test --full` to check every output with the CPU reduction models.
Run `nemochonk_huffman_test --encode` to time CPU encoding for all 201 added target and draft matrices.

Run `python3 bench/nemochonk_kernels/trunk_stats.py "$OUT"/trunk-*.log` from the repository root.
The summary requires all 420 unscaled BF16 matrices and zero-ULP output checks. It rejects incomplete ABBA data.
For the expanded test, add `--all-widths` to each shard command and to the summary command.
This measures all 264 matrices with 3072 columns at R=1 through 4. Each other shape uses R=1.
The four-tap probe measures the filter dot only. It does not time the fused GDP update.

The earlier BF16 rule accepts whole rows of at least 2048 columns, aligned to 256, except multiples of 4096.
It also requires at least 128 MiB or a width above 2048 divisible by 2048 and at least 24 MiB.
None of these trunk shapes meets that rule. For a separate candidate test, measure the 3072-wide projections of at least 24 MiB at R=1 through 4.
Require a smaller payload and at least seven wins per eight pairs at every R. This test does not change the engine policy.

## Panel measurements on gfx1151

The device runs used code at `0d39612`, ROCm 10.2 and the performance profile. The linear test used `CRUCIBLE_EXACT=0` dispatch.
Both `ExpertPanel` and `DensePanel` matched their LDS controls bit for bit on native and synthetic inputs.
The expert checks included graph replay, padding and the combined 80-route tile.
The table gives median TFLOPS for eight cold pairs. The expert timings exclude route grouping. Both arms used the same plan.

| Tokens | W1 packed | W1 panel | W2 packed | W2 panel |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1.435 | 1.642 | 0.580 | 0.482 |
| 512 | 5.308 | 5.752 | 2.091 | 1.807 |
| 4096 | 11.566 | 14.050 | 7.891 | 9.002 |

W1 won all eight pairs at each size. W2 won all eight at 4096 and lost all eight at 128 and 512.
Use `ExpertPrefillPacked` for W2 at the two smaller sizes. At 4096, the balanced plan assigns 80 routes per expert.
The combined tile reads the weights once for all 80 routes. Both projections remain below the 35 TFLOPS target.

The lossless test checked partial ranges, a native fallback row and both layer-0 GDP matrices.
`huffman::ExpandRows` restored every BF16 bit. The projections also matched the native outputs bit for bit.
These rates count projection operations only. The second arm includes the time to restore the weights.

| Shape, 256 tokens | DensePanel | ExpandRows + DensePanel | Faster pairs with expansion |
| --- | ---: | ---: | ---: |
| 9216 × 3072 | 5.824 TFLOPS | 5.636 TFLOPS | 3/8 |
| 4608 × 3072 | 5.881 TFLOPS | 8.439 TFLOPS | 8/8 |

The two shapes gave different results. The expansion writes a fresh matrix immediately before the projection reads it.
The GPU clock rose from 1067 to 1219 MHz across these pairs. The results apply to this sequence, not to expansion alone.

The `Mx8Panel` device leases expired before execution. Its compiler check showed zero scratch and zero spills.
Use the verified `Mx8Project` LDS path for packed MXFP8 prefill. Keep exact projections on GEMV.

## Cold traffic bounds

For one main-model token, count all two-dimensional trunk tensors that end in `.weight`, except the routed experts.
The pinned headers give 6,774,128,640 bytes in BF16. Add the following reads:

- 28 routed layers × 10 experts × 3,342,336 bytes per expert = 935,854,080 bytes.
- 262144 × 3072 × 2 bytes for the output head = 1,610,612,736 bytes.

The total is 9,320,595,456 bytes. At 245.5 GB/s, this gives a ceiling of 26.34 tokens/s for single-token cold decode.
Packing only the official MXFP8 pairs reduces 2,466,250,752 bytes to 1,271,660,544 bytes.
The remaining 420 matrices still need 4,307,877,888 BF16 bytes. With a 1,120,305,012-byte compressed head, the total becomes 7,635,697,524 bytes.
The cold ceiling then rises to 32.15 tokens/s.
Lossless coding of all 64 large GDP matrices saves another 818,555,904 bytes, including the cost of their tables.
The corresponding read limit is 36.01 tokens/s at 6,817,141,620 bytes per token.

This calculation assumes one DRAM read per active weight. It excludes KV, state and activation traffic.
It also excludes staging, routing and compute time. It does not apply to speculative throughput or a different weight representation.

For T tokens with ten routes each, the balanced benchmark touches all 512 experts at T ≥ 52.
Each active weight costs 17/32 bytes with scales. With one cold read per expert, the limit in TFLOPS is
`2 * T * 10 * 245.5 / (512 * (17/32) * 1000)`. At T=128 and T=512 this gives 2.31 and 9.24 TFLOPS.
Larger batches allow more work per weight read. These bounds are calculations, not device timings.

## How to read the timings

HIP events exclude the 64 MiB read/write pass before each arm. The probe records the clock and package power for each arm.
Short runs can share a sensor interval. The readings give operating conditions, not energy per kernel.
The linear, GDP and DSA probes alternate AB and BA for eight adjacent pairs. The Huffman probe runs eight full ABBA rounds.

- MXFP8: verify the packed codes and scales against an independent CPU conversion for all 104 matrices.
  The benchmark uses one matrix of each of the six shapes. It compares the prepared BF16 equivalent with on-chip expansion.
  GEMV bandwidth uses BF16-equivalent bytes. Multiply the packed rate by 33/64 for the physical weight bytes per second.
- Expert decode: ascending versus channel-staggered reads. Both arms use `slc dlc`. W1 uses ascending reads. W2 uses staggered reads.
- Verify: compare separate route loads with shared reads. The bandwidth counts each distinct matrix once.
- Dense decode: one row per wave versus four independent chains. The second path reuses weights for two to four verify rows.
- Expert prefill: decode versus LDS at 9 and 16 rows. The LDS timing includes grouping. Larger batches compare the two tiles with a precomputed plan.
- Paired prefill: the LDS control expands E2M1 through FP32. The second path constructs the two BF16 bytes directly.
  Both paths keep the same WMMA order. The second path also maps a half wave to 64 adjacent inputs.
- Panel prefill: compare 64-column tiles with 128-column tiles. A final group of at most 16 routes can share the previous 64-row tile.
- Dense prefill: register versus LDS tiles. GDP: 256 versus 512 threads. DSA: the label gives the cache hints or split counts.
- Bandwidth counts useful weight or KV bytes. The head comparison counts native bytes for effective bandwidth and packed bytes for storage bandwidth.
  The prefill rate counts two operations per active weight per route. These are kernel measurements, not model token rates.

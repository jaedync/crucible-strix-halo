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
   The low nibble gives the even column. Scale byte zero means 2^-127. Reject byte 255 when you load the weights.
   The two latent projections use BF16 [768,3072] and [3072,768] weights.
6. Pass ten IDs per token. Set `down=false` for W1 and `down=true` for W2. Only W1 accepts `activate=true`.
   The fused path rounds the projection and the tanh clamp to BF16 before it squares the positive part.
   Prepare the W2 activations after this step. W2 reads one row per route. Both projections keep the original route order.

Pass the engine's exact flag to both projection functions. Exact mode uses the decode reduction for all batch sizes.
This preserves the single-row arithmetic order. WMMA can differ from a serial FP32 sum and from decode.
For grouped prefill, allocate `TileBound(slots)` descriptors and two separate integer arrays of length `slots`.
Use `slots = 10 * rows` with at most 4096 rows. The grouping step requires no host synchronization.
Reuse the plan from `GroupRoutes` with `ExpertPrefill` or `ExpertPrefillLds` while the routes stay the same.
A replay must run grouping again if the IDs change. IDs outside 0 through 511 produce zero outputs.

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
  ./gdp$mode
  ./dsa$mode
done
./gdp1 --bench
./dsa1 --bench
./linear_bench "$MODEL" decode
./linear_bench "$MODEL" prefill
./linear_bench "$MODEL" dense
./huffman_bench "$MODEL/consolidated-00004-of-00004.safetensors" 12849768 262144
./huffman_bench "$MODEL/consolidated-00001-of-00004.safetensors" 288793874 12288
~~~

The native linear test uses one complete expert and 256 dense rows. It also tests the routing permutations with synthetic IDs.
The performance probe loads all 512 layer-12 experts in numeric order and uses synthetic, balanced top-10 routes.
Only use the benchmark offsets with the pinned checkpoint. The Huffman probe compares the stored BF16 values without MXFP8 preparation.

## Cold traffic bounds

For one main-model token, count all two-dimensional trunk tensors that end in `.weight`, except the routed experts.
The pinned headers give 6,774,128,640 bytes in BF16. Add the following reads:

- 28 routed layers × 10 experts × 3,342,336 bytes per expert = 935,854,080 bytes.
- 262144 × 3072 × 2 bytes for the output head = 1,610,612,736 bytes.

The total is 9,320,595,456 bytes. At 245.5 GB/s, this gives a ceiling of 26.34 tokens/s for single-token cold decode.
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

- Expert decode: ascending versus channel-staggered reads. Both arms use `slc dlc`.
- Dense decode: one row per wave versus four independent chains. The second path reuses weights for four verify rows.
- Expert prefill: decode versus LDS at 9 and 16 rows. Larger batches compare register and LDS tiles with a precomputed routing plan.
- Dense prefill: register versus LDS tiles. GDP: 256 versus 512 threads. DSA: the label gives the cache hints or split counts.
- Bandwidth counts useful weight or KV bytes. The head comparison counts native bytes for effective bandwidth and packed bytes for storage bandwidth.
  The prefill rate counts two operations per active weight per route. These are kernel measurements, not model token rates.

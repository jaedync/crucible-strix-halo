# NemoChonk Nano

This module defines the Nano Preview checkpoint, text model, MTP head and device operations.
The host and HIP builds use the same forward schedule. The FFI layer manages requests, sampling and rollback.

The default GPU path packs the GDP inputs as Q4 and the GDP outputs as Q6.
The DSA query, key, value and output projections use Q6.
The dense and shared FFNs and routed down projections use Q5.
These projections use one fitted BF16 scale per 32 weights.
The target router, index projections and output head use Q8 with 64 weights per scale.
The draft uses Q4 for large projections and the first 16,384 vocabulary rows.
For each remaining band of 32 IDs, the draft scores one candidate with the target weights.
The previous committed target logits determine the candidate.
The target verifies each proposal against all 262,144 tokens.
Both modes keep the routed experts in MXFP4.

Exact mode uses the original MXFP8 and BF16 projections.
The GPU processes up to 2,048 prompt tokens per pass in default mode and 256 in exact mode.
The CPU reference uses 256. With multiple slots, the default GPU mode yields after 512 prompt tokens.

A session can use one to eight slots. Each slot owns its KV and GDP state.
The target packs up to 32 rows. The GPU groups expert routes across slots without a host synchronization.
Use `nemochonk_rollback_gpu CHECKPOINT --batch` to check token and logit parity across layouts.

Build `nemochonk_gpu_tests` to compile the device checks.
Run `bin/nemochonk_kld_gpu CHECKPOINT` to compare full logits on the same token prefixes.

See [the design](../../../docs/NEMOCHONK_DESIGN.md) for the tensor layout and the numerical contract.

# NemoChonk Nano

This module defines the Nano Preview checkpoint, text model, MTP head and device operations.
The host and HIP builds use the same forward schedule. The FFI layer manages requests, sampling and rollback.

The default GPU path packs the linear weights as Q8_G64 at load time.
Only draft proposals use the Q4_G64 head. The target verifies them with the Q8_G64 head.
Both modes keep the routed experts in MXFP4.

Exact mode uses the original MXFP8 and BF16 projections.
The GPU processes up to 2,048 prompt tokens per pass in default mode and 256 in exact mode.
The CPU reference uses 256.

Build `nemochonk_gpu_tests` to compile the device checks.
Run `bin/nemochonk_kld_gpu CHECKPOINT` to compare full logits on the same token prefixes.

See [the design](../../../docs/NEMOCHONK_DESIGN.md) for the tensor layout and the numerical contract.

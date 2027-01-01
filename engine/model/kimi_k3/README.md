# engine/model/kimi_k3: charter

Host-only descriptor, tensor inventory, byte planner and CPU reference for the text model of Kimi K3 (`KimiK3ForConditionalGeneration`) and Kimi K3.1 (`KimiK31ForConditionalGeneration`).
Parent: [engine/README.md](../../README.md). Upstream credits: [docs/THIRD_PARTY.md](../../../docs/THIRD_PARTY.md).

The module has no plugin, server entry or GPU kernel. A checkpoint of this family is not a supported model of the server.

## Files

- `geometry.h`: text geometry with range checks, and the layer schedule from the one-based checkpoint lists.
- `json_fields.h`: typed access to one JSON object. It refuses duplicate keys, wrong types and aliases that disagree.
- `config.h`: `ParseKimiK3Config` reads `config.json` into a `KimiK3Descriptor`. A missing field is an error, because the defaults of other runtimes differ from the released values.
- `inventory.h`: `ForEachTensorSpec` gives each text tensor with its shape and storage. `ValidateInventory` checks shard headers against that list.
- `checked_bytes.h`: 64-bit sums and products that throw in place of a wrap.
- `byte_plan.h`: exact sequence payload, paged pool, load and serve peaks, and admission.
- `ref_ops.h`: norms, SiTU-GLU and the top-k rule.
- `ref_kda.h`: Kimi Delta Attention, one token at a time.
- `ref_attn_res.h`: Block Attention Residuals.
- `ref_attention.h`: gated MLA with extra key channels, and the DSA token selection of K3.1.
- `ref_moe.h`: the latent mixture of experts.
- `ref_model.h`: weights, sequence state, checkpoints and the forward pass of a small synthetic model.

## Rules of the model

- Layer kinds come only from the lists in the checkpoint. The last layer is global and breaks the repeat of three KDA layers and one global layer.
- An Attention Residual read scores the normalized rows and mixes the raw rows. Its memory grows with the live rows of a pass and not with the context.
- The extra key channels of MLA come from the hidden row. They have no norm and no rotation, and all heads share them.
- DSA selects tokens for each query by itself. Each global layer has its own index, a lower token ID wins a tie, and a key after the query is never a candidate.
- The router ranks with the correction bias and weights without it. The RMSNorm runs on the routed sum in the latent space, before the expansion. The shared expert skips it.
- SiTU-GLU caps the gate side and the linear side at two different values from the configuration.

## State

| Part | Size | Can go back to an earlier token |
|---|---|---|
| KDA matrix and filter history | fixed for each slot | only from a checkpoint |
| Latent, extra key and index key rows | grows with the context, in pages | yes, by a cut |
| Attention Residual rows | fixed for each live row | not kept between passes |

`RestoreCheckpoint` needs a slot that still holds the checkpoint prefix with the same rows. The checkpoint has a digest of those rows, because a later pass over equal tokens can give other rows. A restore gives back exactly the saved slot, or it throws and changes nothing.

`Forward` refuses a pass with a logit or a state value that is not finite. Each error in `Forward` leaves the state as it was before the call.

## Limits

- The reference supports one expert group and prediction without MTP layers.
- Vision and projector tensors are counted in the inventory. Refuse image and video input until that path has its own parity test.
- `byte_plan.h` takes weight bytes as an input. Use the bytes of the pack manifest when a pack exists. Text, media and draft weights each need the size of their largest allocation.
- The reference stores FP32 rows and sums in FP64. It is for parity checks, not for speed.

## Tests

`tests/kimi_k3/` has four programs: descriptor and inventory, byte planner, single operations, and the whole forward pass against an independent FP64 oracle. All weights are synthetic.

## Invariants

- All headers compile on a host without HIP, also with ASan, UBSan and TSan.
- Each public operation checks the geometry and the sizes of its inputs before it reads or changes a value. Functions in `detail` rely on those checks.
- `RequireDescriptor` holds for each parsed file and each inventory: K3.1 has a token index, K3 has none, and the last layer is global.
- Includes stay inside this folder and `exl3/safetensors.h`.

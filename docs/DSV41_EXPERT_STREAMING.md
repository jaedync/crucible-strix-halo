# DeepSeek-V4.1-Flash routed-expert streaming

Crucible provides an opt-in runtime routed-expert cache for `DeepSeek-V4.1-Flash`.
It lets a `1.55 bpw` 1214 pack run on a `128 GiB` Strix Halo host without keeping every routed expert in UMA.
That pack holds `108.5 GiB` of total weights, including about `98.7 GiB` of routed experts.
When these options are unset, the resident weight path runs unchanged.
See [Run DeepSeek V4.1 Flash](models/deepseek.md) for setup commands and [DEEPSEEK_V41_DESIGN.md](DEEPSEEK_V41_DESIGN.md) for the resident UMA layout.

## CLI options

- `--dsv41-expert-cache MIB`: sets the UMA cache size in MiB. Omitted or `0` disables streaming. Values below `512` are rejected. Admission also requires room for one full layer of routed experts so every MoE and prefill pass fits without changing kernel dispatch or row partitioning. A cache of `88064` (`86 GiB`) leaves about `20 GiB` available on a `128 GiB` desktop while the server is loaded.
- `--dsv41-expert-store DIR`: sets the sidecar directory. Default: `<checkpoint>-expert-sidecar` (requires `--dsv41-expert-cache`).
- `--dsv41-expert-trace`: prints one stderr line per MoE layer with hits, misses, evictions, and load time.

The server forwards these options to the DeepSeek-V4.1 plugin through its engine options.
Rust memory-fit accounting validates the sidecar manifest and replaces the counted routed-expert device bytes.
It charges the configured cache size plus two 4 KiB-padded pinned staging buffers instead.
Admission therefore budgets dense weights plus the cache and staging conservatively, even when the plugin uses the integrated-UMA direct arena below.

## Sidecar

The sidecar stores one 4 KiB-aligned record per routed expert (`layers 0..39`, `384` experts per layer):

- `experts.bin`: repacked EXL3 tiles (`[out/16, in/16, tile_dwords]`) and F16 `suh`/`svh` scales with 256-byte section alignment.
- `manifest.tsv`: metadata header (format version `3`, geometry, and checkpoint fingerprint over metadata and source weight shards). It also lists the column header and `15,360` tab-separated rows with per-record SHA-256 digests. The plugin reads this file.
- `manifest.json`: the same metadata and record inventory in JSON for tooling.

The builder writes unique temporary files with `mkstemp` in the output directory, calls `fsync`, and publishes atomically with `os.replace`.
The checkpoint fingerprint covers all direct non-hidden, non-Engram `*.safetensors` shards.
The builder bounds-checks every source tensor slice against the shard mapping before copying bytes.
During startup validation, source shard hashing drops read pages with `POSIX_FADV_DONTNEED`.
The server forwards the verified fingerprint to the plugin so the C++ store skips re-hashing source shards.

Build the sidecar from a local checkpoint directory:

```sh
python3 tools/build_dsv41_expert_sidecar.py \
  --root "$CHECKPOINT" \
  --out "$CHECKPOINT-expert-sidecar"
```

## Runtime cache behavior

- **Validation:** Before opening the arena, the plugin checks metadata, checkpoint fingerprint, section alignment, exact tensor sizes, EXL3 width codes, and non-overlapping record spans. After reading each record, it verifies the SHA-256 digest before making the record visible to the compute stream.
- **Integrated UMA:** The store aligns an anonymous mapping to 2 MiB and requests transparent huge pages. It uses `mlock2(MLOCK_ONFAULT)` and `hipHostRegister`. The GPU uses the address from `hipHostGetDevicePointer`. Alignment does not guarantee huge GPU pages.
- **Reads:** The store registers the arena once with `io_uring`. It submits fixed-buffer `O_DIRECT` reads into the final slots. A bounded pool checks record digests. A single miss runs inline.
- **Fallback:** Check `RLIMIT_MEMLOCK` if the lock or buffer registration fails. A discrete GPU or a failed host mapping uses a device arena and two staging buffers. Without fixed buffers, the store uses `pread`. If direct reads fail, it retries buffered reads after all workers stop.
- **Eviction:** The store protects all requested experts. It evicts records from earlier passes first. Within each group, it selects the oldest complete round, then the layer farthest ahead in cyclic order. The store compacts the arena if the free blocks are too small.
- **Descriptor tables and graphs:** The store keeps one `Dsv41DeviceExpert` descriptor table per layer and uploads only layers whose entries changed. All-hit layers and decode steps perform zero table copies. Evicted slots clear, and moved records update their pointers after compaction. Existing MoE kernels and row partitioning run unchanged. The target decode graph is disabled while the cache is active because route-dependent host synchronization cannot be captured. DSpark drafting stays resident and keeps its graph.

## Mia 1214 pack compatibility

The target pack is `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` (EXL3 `1.55 bpw`, adaptive per-expert K widths).
Crucible supports its `external_engram.json` manifest and nested `external_engram/` Engram shards automatically.

## Related documents

- [Run DeepSeek V4.1 Flash](models/deepseek.md): curated packs, direct `1.55 bpw` serving, and sidecar quick start.
- [DEEPSEEK_V41_DESIGN.md](DEEPSEEK_V41_DESIGN.md): standalone plugin architecture and resident 128 GiB UMA budget.
- [engine/model/deepseekv41/README.md](../engine/model/deepseekv41/README.md): rank 3 plugin modules, including `expert_store.h`.
- [Documentation index](README.md): all Crucible guides and references.

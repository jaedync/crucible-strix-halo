# DeepSeek-V4.1-Flash routed-expert streaming

This change adds an opt-in runtime routed-expert cache for DeepSeek-V4.1-Flash so a 1.55 bpw
1214 pack (108.5 GiB total, ~98.7 GiB routed experts) can run on a 128 GiB desktop Strix Halo
without keeping every routed expert in UMA. With the options unset, the stock resident path
is unchanged.

## CLI options

- `--dsv41-expert-cache MIB` — UMA cache size in MiB. Omitted or `0` disables streaming.
  Values below `512` are rejected, and admission also requires room for one full layer of
  routed experts so any MoE/prefill pass fits without changing its kernel dispatch or row
  partition. `88064` (86 GiB) leaves ~20 GiB available on a 128 GiB desktop while the server
  is loaded.
- `--dsv41-expert-store DIR` — optional sidecar directory. Default:
  `<checkpoint>-expert-sidecar` (requires `--dsv41-expert-cache`).
- `--dsv41-expert-trace` — one stderr line per MoE layer (hits, misses, evictions, load time).

The server forwards these options to the DeepSeek-V4.1 plugin through its engine options. The
Rust memory-fit accounting validates the sidecar manifest and replaces the counted routed
expert device bytes with the configured cache size, both 4 KiB-padded pinned staging buffers,
and therefore admission counts the dense weights plus the cache and staging.

## Sidecar

The sidecar has one 4 KiB-aligned record per routed expert (`layers 0..39`, 384 experts each):

- `experts.bin`: already-repacked EXL3 tiles (`[out/16, in/16, tile_dwords]`) plus F16
  `suh`/`svh` scales, with 256-byte section alignment.
- `manifest.tsv`: a metadata header (format version 3, geometry, checkpoint fingerprint over
  checkpoint metadata plus source weight shard content), the column header, and 15,360
  tab-separated rows with per-record SHA-256 payload digests, consumed by the plugin.
- `manifest.json`: the same data in JSON for tooling.

The builder creates unique temporary files with `mkstemp` in the output directory, fsyncs
them, and publishes via atomic `os.replace`. The checkpoint fingerprint covers all direct
non-hidden, non-Engram `*.safetensors` shard content, and source tensor slices are
bounds-checked against the shard mapping before bytes are copied. Source shard hashing drops
read pages with `POSIX_FADV_DONTNEED`, and the preflight fingerprint is forwarded to the
plugin so the C++ store does not hash the 100+ GiB source shards a second time.

Build it from the checkpoint:

```sh
python3 tools/build_dsv41_expert_sidecar.py \
  --root "$CHECKPOINT" \
  --out  "$CHECKPOINT-expert-sidecar"
```

The plugin validates the metadata, checkpoint/geometry fingerprint, section alignment, exact
tensor sizes, EXL3 width codes and non-overlapping record spans before opening the arena. It
verifies each record's SHA-256 digest after reading and before the H2D upload. It reads complete
records with `O_DIRECT` (falling back to buffered reads on alignment/short-read errors), caches
them in a byte-addressed UMA arena with global LRU eviction, compacts resident records if
best-fit fragmentation exhausts the arena, and updates one shared `Dsv41DeviceExpert` table
(zeroing unused slots) before each MoE sublayer. The existing MoE kernels and row partition
run unchanged. The target decode graph is disabled while the cache is active because
route-dependent host synchronization cannot be captured. DSpark drafting stays resident and
keeps its graph.

## Mia 1214 pack compatibility

The pack is `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` (EXL3 1.55 bpw, adaptive
per-expert K widths). The nested `external_engram/` shard fallback is in `main` (#152).

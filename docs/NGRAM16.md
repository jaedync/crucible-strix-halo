# 16-bit n-gram table (opt-in, experimental)

The engine can read BF16 rows from the original n-gram table instead of the low-precision rows in a pack.
Build the table for your model. Use a separate output folder for each model.

```sh
python -m pip install "huggingface_hub>=0.23"

# Qwen3.8-Flash-Next (default, equivalent to --model flashnext)
python tools/ngram16/fetch.py --out /path/to/ngram16

# Qwen4-35B-A3B
python tools/ngram16/fetch.py --model qwen4 --out /path/to/ngram16-qwen4
```

Use `--dry-run` to see the files and disk requirements before you download the weights.
The command selects only files that contain `ngram_embedding.shard_N.weight` tensors.

| Model | Source files | Download | BF16 file (bytes) | Peak disk space |
|---|---|---:|---:|---:|
| `flashnext` | 33, `model-00005-of-00131.safetensors` through `model-00037-of-00131.safetensors` | 104.3 GB | 102,400,496,832 | 207 GB |
| `qwen4` | 11, `model-00001-of-00033.safetensors` through `model-00011-of-00033.safetensors` | 42,058,742,736 bytes | 40,960,922,816 | 83.02 GB |

The index for `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920` lists 128 n-gram shards in layer 1.
Each shard has 1,250,028 rows of 128 BF16 values.
The tensor uses 40,960,917,504 bytes, plus 5,312 bytes for the file header.

The command checks disk space and memory before the download. It exits with code 2 if either is too low.
It requires at least 15,625,000 kB of `MemAvailable`. During conversion, it pauses below 13,600,000 kB.
The Hugging Face client can also use space in `HF_HOME` (default `~/.cache/huggingface`).

The command checks each source file against the pinned SHA-256 list for the model.
Then `tools/ngram16/convert.py` writes `ngram_embedding_bf16.safetensors` in the output folder.
Use `--rate-mb` to set the write limit in MB/s (default 100).
Run the same command again to resume a download or conversion.

The command checks the output size and the SHA-256 digest from the converter:

- For Qwen4, it reads the finished file and calculates the digest again.
- For `Qwen/Qwen3.8-Flash-Next` at revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`, it compares the digest with
  `71205584be130551594a3e1f43949f47c576a3cc65486f1e51f4e7ba45fa42be`.

Add `--delete-source` to the same command to remove the downloaded files after verification.
You can also run `--delete-source` after the build, even on a full disk.

To use the file, set these two environment variables before you start the engine.
Set `CRUCIBLE_PLE_BF16` to the file path, and set `CRUCIBLE_PLE_HOST=1`:

```sh
CRUCIBLE_PLE_HOST=1 CRUCIBLE_PLE_BF16=/path/to/ngram16/ngram_embedding_bf16.safetensors
```

Use the path that the command prints for your model.
The engine reads rows from the SSD during decode.
When whole grid chunks merge during prefill, the host table hints the PLE rows of the next two launches.
When prefill interleaves with decoders or replays a turn, hints stay at two grid chunks.
Set `CRUCIBLE_PLE_FETCH=1,inflight=N` or `2,inflight=N` (`N` in `1..2048`) to limit concurrent SSD row reads.
That limit also pauses background hints while a gather runs.
An SSD can be slow for minutes after large writes, so one prefill chunk can take minutes.
While the engine reads 256 KiB/s or more, the server waits up to 1800 seconds for its next event.
The server stops an engine that stays silent and reads less for 300 seconds.
Do not change or move the file while the engine runs.

The Flash-Next build took 26 minutes on the test system (66 MB/s with a 100 MB/s limit).
Measurements for the Flash-Next 4.05 pack (same binary, 5 A/B pairs for speed):

| Measure | Own table (default) to BF16 table |
|---|---|
| KL against the BF16 reference | 5.7% lower (95% interval 1.2 to 9.9%) |
| 4 streams at 32K, decode | 1.3% slower |
| Code with speculation | 2.2% faster |
| Serial decode | flat (0.1% lower) |
| Cold 32K prefill | flat (0.4% higher) |

The quality gain is small, and speed results vary by workload.
Enable this option only if you need to test it.

## Related guides

- [Qwen 3.8 Flash Next](models/flash-next.md): run Flash Next and enable `--ngram16 yes` in `./crucible setup`.
- [Qwen 4 35B-A3B](models/qwen4.md): run Qwen 4 35B-A3B.
- [Flash Next forward specification](FLASHNEXT_FORWARD.md): PLE n-gram hashing and forward equations.
- [Documentation index](README.md): all Crucible guides and references.

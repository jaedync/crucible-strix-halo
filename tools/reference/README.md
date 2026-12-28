# crucible-reference: local verification

Parent: [tools/README.md](../README.md).

Use Python 3.11 or later with the dependencies in [pyproject.toml](pyproject.toml).
CPU replay uses NumPy and cryptography. The patch grader also requires Linux, Bubblewrap, system Python, and user namespaces.
A sandbox failure fails the behavioral check.
Only the optional upstream producer requires PyTorch, Transformers 5.26.0, and safetensors.

## Inspect the CPU protocol

Run these commands from the repository root:

~~~sh
python3 tools/crucible_ref.py plan --family all
python3 tools/crucible_ref.py corpus --family qwen4 --seed 20261227 --out work/recipes
python3 tools/crucible_ref.py verify-faults --require-all-red
~~~

Qwen4 is the first pilot, NemoChonk is the second, and DeepSeek is deferred.
These commands read local files only. The repository lock starts with zero approved cohorts.
Release approval requires official model parity and a reviewed dataset.

The generator writes 128 recipes (64 quick checks, or a separate 32-case split with `--pilot`).
With pinned Git history, it extracts real parent diffs; source archives use labeled synthetic patches.
Recipes store stimuli, not model IDs. Pass the official encoder to `tools.kld_reference.corpus.write_corpus` to freeze IDs.
Each sequence stores the full prefix and eight fixed labels.
For images, supply rotary coordinate triples in input order and include the seven consumed labels.
Row keys hash visible coordinates, ordered images, spans, mask, render options, tools, and visible IDs.

Run calibration exclusion against an inventory of calibration records:

~~~sh
python3 tools/crucible_ref.py exclude --corpus work/encoded \
  --calibration-index work/calibration.lock.json \
  --tokenizer-sha256 "$TOKENIZER_DIGEST" --pack-sha256 "$PACK_DIGEST"
~~~

Supply `KLD_EXCLUSION_KEY_HEX` (a 32-byte raw Ed25519 signing key in hex) through a secret manager for this command only.
The external lock pins the public key and the inventory SHA-256 digest.
The inventory holds `schema` (1), `tokenizer_sha256`, `pack_sha256`, and `sources` in packing order (each with relative `path`, `sha256`, and positive `records`).
Each JSONL record holds `ids` (unsigned integers), `text`, and `images` (RGB digests).
The checker includes packed joins and returns `UNVERIFIED_CALIBRATION` when evidence is missing.

## Verify a bundle

~~~sh
python3 tools/crucible_ref.py verify --family qwen4 --root "$BUNDLE" --lock "$LOCK" --compact
python3 tools/crucible_ref.py verify --family qwen4 --root "$BUNDLE" --lock "$LOCK" --full
~~~

Review the lock separately and keep it outside the bundle.
Pass `--pack` with the pack digest to select among variants.
Set `dataset_id` to `<account>/crucible-reference` in each lock entry; the verifier uses that account and the pinned `hf_commit`.
An external lock supports arithmetic replay. Only the repository lock authorizes release evidence (enforce it with `--published`).
Exit codes: `0` pass, `1` check failure, `2` syntax error, `130` interrupt.

| Scope | Coverage and rules |
| --- | --- |
| `compact_audit` | Checks both top-256 files and 96 native anchors. Reports a lower bound for native versus promoted control on common token IDs (omits native tail mass times conditional tail KL; does not certify full KL). |
| `full` | Checks 1,024 positions per role and grades 24 repeated behavioral tasks. Uses six KL directions, FP64 normalization, 10,000 paired source-cluster draws, and separate (possibly overlapping) entropy and router cohorts. |
| `smoke_only` | Runs 512 fixed quick rows and four repeated tasks. Cannot authorize a release. |

The [manifest inventory](../qualification/kld_manifest.py) defines required paths, roles, shapes, and scopes.
Use canonical UTF-8 JSON (sorted keys, compact separators, one LF per JSONL line) with declared files only.
The corpus ID hashes the raw SHA-256 digests of the case file and ID file in order.
The manifest binds source, reference, controls, baseline, and results; the external lock binds manifest, policy, and two Ed25519 public keys.
The producer signs the fault receipt for the exact source, producer, corpus, and reference.
Each negative control requires a distinct mutant digest and expected failure reason; synthetic CLI controls cannot sign a freeze.
See [the miniature fixture](../../tests/kld_test_pack.py) for an offline example.

## Qwen4 producer

Call `Qwen4.from_snapshot(root, device="cpu")` on a verified local snapshot.
The adapter applies the upstream PLE hash, cumulative compression counts, and recurrent mask.
Each layer runs one complete sequence without a cache, keeping the last label outside the input.
The indexer scores up to 1,024 queries per block and breaks ties by lower group ID.
Masked future groups do not change this tie order.
The output head uses FP32 in both precision modes.
Before a freeze, run `stream.verify_prefix` on all eight native rows of a 4,096-token case.
Use a separate prefix and unconsumed label per probe, and compare positions, routing decisions, and logit bits.

## Offline driver interface

```sh
cmake -S . -B build -G Ninja -DQWEN4_MODEL_TARGET=OFF
cmake --build build --target crucible_kld_qwen4 crucible_kld_nemochonk
```

Family qualification runs each standalone driver after other servers close.
Use `--kld-driver-dir DIR` to override `--bin-dir` and `--kld-timeout SECONDS` for per-arm deadlines.
Use `--kld-resume-dir DIR` for an existing private resume directory separate from bundle and report paths.
The suite hashes checkpoint files in relative path order (`path_bytes + 0x00 + raw_file_digest`).
Each driver checks `build_sha256` against its executable, so rebuilds require a new manifest and lock.
CPU tests use the [host driver](../../tests/qualification/kld_host_driver.cc) and [shared protocol](../../tests/qualification/kld_replay.h).

| Contract item | Requirement |
| --- | --- |
| `source.tokenizer_sha256` | Exact bytes of `tiktoken.model` (Qwen4) or `tekken.json` (NemoChonk). |
| Image check | Driver renders each image primitive and verifies its RGB SHA-256 against the case record. |
| `tower` digest | Hashes vision tensors in name order (`name`, dtype, compact JSON shape each terminated by `0x00`, then raw bytes). A dedicated tower file replaces shard tower tensors. |
| `kv_profile` | Names the shipping profile in both receipts. The shipping driver checks it against the engine; each driver logs its measured profile to stderr. Diagnostic profiles can differ. |
| `behavior.jsonl` and `behavior.u32` | Freeze 24 prompts as consecutive little-endian `uint32` IDs (`index`, `ids_offset`, `ids_count`, `prompt_sha256`, `stop_ids`, `specials` as `[id, text]` outside text ranks). Caps are 256, 768, and 64 tokens per eight-task group; the last eight recall tasks use 65,536 input IDs. |
| Wire stream | Little-endian `uint32` length-prefixed JSON receipt (`behavior_complete=true`), one `KLDGT001` file (eight rows) per requested sequence, then a length-prefixed behavior array and exact EOF. |

The last frame always sends behavior results, even when all sequences come from resume cache.
Each shipping task record holds `task_id` and two greedy captures (`output` and `repeat`).
Each capture holds `text`, `prompt_sha256`, `token_count`, and `stop_reason` (`stop` or `eos`).
The diagnostic arm sends an empty array. Failed drivers discard staged blocks; interrupts keep only verified blocks.
See [the binary reader](../qualification/kld_rows.py) and [capture code](../qualification/kld_capture.py).

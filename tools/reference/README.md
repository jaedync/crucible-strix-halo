# crucible-reference: local verification

Use Python 3.11 or later with the dependencies in [pyproject.toml](pyproject.toml).
CPU replay uses NumPy and cryptography. The patch grader also requires Linux, Bubblewrap and system Python.
Enable user namespaces for the sandbox. A sandbox failure fails the behavioral check.
Only the optional upstream producer uses PyTorch, Transformers 5.26.0 and safetensors.

## Inspect the CPU protocol

Run these commands from the repository root:

~~~sh
python3 tools/crucible_ref.py plan --family all
python3 tools/crucible_ref.py corpus --family qwen4 --seed 20261227 --out work/recipes
python3 tools/crucible_ref.py verify-faults --require-all-red
~~~

Qwen4 is the first pilot. NemoChonk is the second. The plan defers DeepSeek.
The commands use only local files. The repository lock starts with zero approved cohorts.
A pilot requires official model parity and a reviewed dataset before a release can pass.

The generator writes 128 recipes. It selects 64 for quick checks before scoring.
Use `--pilot` for a separate 32-case split.
With the pinned Git history, the generator extracts real parent diffs. Source archives use labeled synthetic patches.
The recipes contain stimuli, not model IDs.
Supply the official encoder to `tools.kld_reference.corpus.write_corpus` to freeze IDs.
Each sequence includes the complete prefix and eight fixed labels.
For images, supply the rotary coordinate triples in input order. Include the seven consumed labels.
The row key covers only visible coordinates, ordered images, spans, mask, render options, tools and visible IDs.

For exclusion, supply an inventory of actual calibration records:

~~~sh
python3 tools/crucible_ref.py exclude --corpus work/encoded \
  --calibration-index work/calibration.lock.json \
  --tokenizer-sha256 "$TOKENIZER_DIGEST" --pack-sha256 "$PACK_DIGEST"
~~~

Set `KLD_EXCLUSION_KEY_HEX` through a secret manager for this command only.
Use an Ed25519 signing key with 32 raw bytes in hexadecimal notation.
The external lock pins the public key and the SHA-256 digest of the inventory.
Inventory fields: `schema` (1), `tokenizer_sha256`, `pack_sha256` and `sources` in packing order.
Each source has a relative `path`, a `sha256` digest and a positive `records` count.
Each JSON line contains `ids` (unsigned integers), `text` and `images` (RGB digests).
The checker includes packed joins. Missing evidence gives `UNVERIFIED_CALIBRATION`.

## Verify a bundle

~~~sh
python3 tools/crucible_ref.py verify --family qwen4 --root "$BUNDLE" --lock "$LOCK" --compact
python3 tools/crucible_ref.py verify --family qwen4 --root "$BUNDLE" --lock "$LOCK" --full
~~~

Review the lock separately. Keep it outside the bundle. Use `--pack` with the pack digest to select one of several variants.
Set `dataset_id` to `<account>/crucible-reference` in each lock entry.
The verifier uses that account and the pinned `hf_commit` from the selected entry.
An external lock supports arithmetic replay. Only the repository lock can authorize release evidence.
Use `--published` to require that lock. Exit codes: 0 for success, 1 for failed checks, 2 for syntax errors, 130 for interruption.

- `compact_audit` checks both top-256 files and 96 native anchors.
  It reports a lower bound for the native versus promoted control on common token IDs.
  The omitted term is the native tail mass times the conditional tail KL. The bound cannot certify full KL.
- `full` checks 1,024 positions for each role and grades 24 repeated behavioral tasks.
  The scorer uses six KL directions, FP64 normalization and 10,000 paired source-cluster draws.
  It checks separate entropy and router cohorts. These sets can overlap.
- `smoke_only` uses the 512 fixed quick rows and four repeated tasks. It cannot authorize a release.

The [inventory](../qualification/kld_manifest.py) defines the required paths, roles, shapes and scopes.
Use canonical UTF-8 JSON with sorted keys, compact separators and one LF per JSONL record.
A bundle contains only declared files. The case records include patch text and RGB primitives.
The corpus ID hashes the raw SHA-256 digests of the case file and ID file, in that order.
The manifest binds the source, reference, controls, baseline and result files.
The external lock binds the manifest, policy and two Ed25519 public keys.
The producer signs the fault receipt for the specific source, producer, corpus and reference.
Each applicable negative control needs a distinct mutant digest and the expected failure reason.
The synthetic CLI controls supply a separate check. They cannot sign a freeze.
The policy can name the manifest without a circular hash.
See [the miniature fixture](../../tests/kld_test_pack.py) for an offline example.

## Qwen4 producer

Use `Qwen4.from_snapshot(root, device="cpu")` with a verified local snapshot.
The adapter uses the upstream PLE hash, cumulative compression counts and recurrent mask.
Each layer processes one complete sequence without a cache. The last label stays outside the input.
The indexer scores at most 1,024 queries per block. For equal scores, it selects the lower group ID first.
This matches the deterministic upstream selector. Masked future groups cannot change the tie order.
The head uses FP32 in both precision modes.
Before a freeze, use `stream.verify_prefix` on each of the eight native rows of a 4,096-token case.
Each probe uses a separate prefix and a different unconsumed label. Compare the positions, routing decisions and logit bits.

## Offline driver interface

```sh
cmake -S . -B build -G Ninja -DQWEN4_MODEL_TARGET=OFF
cmake --build build --target crucible_kld_qwen4 crucible_kld_nemochonk
```

Family qualification runs each standalone driver after other servers close.
Use `--kld-driver-dir DIR` to override `--bin-dir` and `--kld-timeout SECONDS` to set the deadline per arm.
For resume, supply an existing private directory via `--kld-resume-dir DIR`.
Keep that directory separate from the bundle and report directories. Neither directory can contain the other.
The suite hashes each checkpoint file, in relative path order. Each record contains the path bytes, a zero byte and the raw file digest.
The driver checks `build_sha256` against the executable. Issue a new manifest and lock after each rebuild.
The CPU tests use a [host driver](../../tests/qualification/kld_host_driver.cc) with the [shared protocol](../../tests/qualification/kld_replay.h).

- `source.tokenizer_sha256` covers the exact bytes of `tiktoken.model` for Qwen4 or `tekken.json` for NemoChonk.
- The driver renders each image from its primitive. It compares the SHA-256 digest of the RGB bytes with the case record.
- `tower` covers the vision tensors in name order. Hash each name, dtype and compact JSON shape with a zero byte after each field.
  Append the raw tensor bytes. A dedicated tower file replaces the tower tensors in the shards.
- `kv_profile` names the shipping profile in both receipts. The shipping driver checks that value against the engine.
  Each driver writes the measured profile to standard error. The diagnostic profile can differ.

Freeze 24 prompts in `behavior.jsonl` and `behavior.u32`. Store consecutive little-endian uint32 IDs.
Each record has an `index`, `ids_offset` and `ids_count` in tokens. The `prompt_sha256` digest covers the ID bytes for that prompt.
Include `stop_ids` and a list of `[id, text]` pairs in `specials`.
Use special tokens only for IDs outside the tokenizer's text ranks.
Set `cap` to 256, 768 or 64 tokens for the three groups of eight tasks, respectively.
Use exactly 65,536 input IDs for each of the last eight recall tasks.

The driver writes a length-prefixed JSON receipt, one KLDGT001 file per requested sequence and a length-prefixed behavior array.
Use little-endian unsigned 32-bit byte lengths. Each sequence has eight rows.
The receipt binds the flags and the model identity. `behavior_complete=true` confirms that the driver loaded the task list.
The last frame supplies the actual results, even when the resume cache contains all sequences.
The shipping arm supplies repeated greedy outputs.
Each task has a scope-local task ID and two captures, output and repeat.
Both captures must include text, the locked prompt digest, a token count and a stop reason of stop or eos.
The diagnostic arm supplies an empty array. The parent requires exact EOF and successful exit.
A failed driver discards its staged blocks. An interrupt preserves only complete, verified blocks.
See [the binary reader](../qualification/kld_rows.py) and [capture code](../qualification/kld_capture.py).

# Draft test data

Held-out chat prompts and frequency-ranked vocabulary corpora for draft-head tests.
Parent: [tests/README.md](../../README.md).

- The `.ids` files hold the seven chat prompts from `tools/draft_prepare.py`.
- `blocks*.txt` holds aligned 128-token EXL3 block IDs from the source-code corpus.
- `tokens*.txt` holds individual token IDs from the source-code corpus.
- `mixed-tokens*.txt` adds frequency counts from the Databricks Dolly 15K corpus.
- The manifest files record file counts, token counts, and corpus coverage.
- Neither corpus contains generated continuations.

## Mixed-corpus attribution

Copyright (2023) Databricks, Inc.

The mixed subsets use frequency counts from [Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k).

The dataset uses the [CC BY-SA 3.0 license](https://creativecommons.org/licenses/by-sa/3.0/legalcode).

Some dataset text comes from Wikipedia. Copyright belongs to the Wikipedia editors and contributors.

This repository does not include the raw dataset. The `mixed-tokens*.txt` files contain only selected tokenizer IDs.

The downloaded JSONL file has this SHA-256 hash:

```text
2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec
```

Run this command after downloading the dataset:

```sh
python3 tools/draft_prepare.py CKPT OUTPUT --chat-jsonl dolly.jsonl
```

The corpus includes local repository files and the Python standard library. Changes to those files or the Python version can change the selected IDs.

Use the committed selection files to reproduce the reported head contents exactly.

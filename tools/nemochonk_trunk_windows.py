# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = "==3.13.*"
# dependencies = ["mistral-common==2.0.0rc1", "tiktoken==0.14.0", "pyarrow==26.0.1"]
# ///
"""Freeze 16 calibration and four validation windows. Never load an evaluation prompt."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import struct
import subprocess

from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
import pyarrow.parquet as pq

TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
SOURCES = [
    ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
     "wikitext-103-raw-v1/train-00000-of-00002.parquet", "text",
     "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"),
    ("code-search-net/code_search_net", "bd0cf261e357a3eb5c8fba490d23ec1a1cd59555",
     "python/train-00000-of-00001.parquet", "whole_func_string",
     "ad9e3a4ab10c2c1d8926d2b26ca2bfcc3aadda1477ba29a933391f93806b9fed"),
    ("open-web-math/open-web-math", "fde8ef8de2300f5e778f56261843dab89f230815",
     "data/train-00000-of-00114-5a023365406cb9c4.parquet", "text",
     "18d7ef70a6ef61f09c020950626d7e6e61d1300f3f85beddbd3b3c6801071a41"),
]
SEED = 463
WINDOWS_SHA256 = "231b1dfbfd4d50cd630a5c76d13643d15b10df9e0bbfce1cabe7eab16b5d0761"


def verify(path, expected):
    with path.open("rb") as src:
        if file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected SHA-256: {path}")


def records(folder, source):
    if source == 3:
        rng = random.Random(SEED)
        for i in range(12000):
            yield json.dumps({"sample": i, "site": rng.choice(["bay", "delta", "ridge"]),
                              "readings": [rng.randrange(-999, 1000) for _ in range(rng.randrange(2, 9))],
                              "flags": {"active": rng.random() < .75, "tag": f"ch{rng.randrange(100)}"}})
        return
    repo, rev, name, field, digest = SOURCES[source]
    path = folder / (repo.split("/")[1] + ".parquet")
    if not path.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--limit-rate", "60M", "--max-time", "600", url, "-o", str(tmp)], check=True)
        verify(tmp, digest)
        tmp.replace(path)
    verify(path, digest)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=[field]):
        yield from batch.column(0).to_pylist()


def freeze(tokenizer, folder):
    # Keep disjoint record ranges, including a large unused gap before validation.
    windows = []
    for source in range(4):
        rows = iter(records(folder, source))
        index = 0
        for start, length in [(SEED + i * 2048, 4096) for i in range(4)] + [(10240, 256)]:
            while index < start:
                next(rows)
                index += 1
            ids = []
            while len(ids) < length:
                text = next(rows)
                index += 1
                if text.strip():
                    ids.extend(tokenizer.encode(text + "\n", bos=False, eos=False))
            if index > start + 2048:
                raise ValueError("overlapping records")
            raw = struct.pack(f"<{length}i", *ids[:length])
            windows.append((raw, dict(source=source, first=start, end=index, tokens=length,
                                      sha256=sha256(raw).hexdigest())))
    windows.sort(key=lambda pair: -len(pair[0]))
    blob = b"".join(raw for raw, _ in windows)
    return blob, [entry for _, entry in windows]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tekken", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    verify(args.tekken, TEKKEN)
    tokenizer = MistralTokenizer.from_file(str(args.tekken)).instruct_tokenizer.tokenizer
    blob, windows = freeze(tokenizer, args.folder)
    manifest = dict(tekken=TEKKEN, seed=SEED, sources=SOURCES, windows=windows, sha256=sha256(blob).hexdigest())
    if manifest["sha256"] != WINDOWS_SHA256:
        raise ValueError("calibration tokens changed")
    (args.folder / "windows.i32").write_bytes(blob)
    (args.folder / "windows.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest["sha256"])


if __name__ == "__main__":
    main()

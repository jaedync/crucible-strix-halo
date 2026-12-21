#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = "==3.13.*"
# dependencies = ["mistral-common==2.0.0rc1", "tiktoken==0.14.0"]
# ///
"""Build pinned Nano Preview evaluation inputs from local UTF-8 text.

Use the WikiText-2 test split, not train. Supply the complete calibration set
as text or little-endian .i32 files. Reject any shared 32-token span, at any
offset. Encode each source without BOS, EOS or a chat template.

uv run tools/build_nano_kld_corpora.py --tekken CHECKPOINT/tekken.json \
  --wt2 wiki.test.raw --ood code.txt math.txt reasoning.txt \
  --calibration train.i32 --out-dir nano-corpora
"""
import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
SIZES = {"wt2_4k": 4096, "ood_8k": 8192}
WINDOW = 32
VOCAB = 262144
BUILTIN_FIXTURES = (
    "tests/nemochonk/test_kld.hip",
    "tests/nemochonk/kld_heldout.h",
    "tests/nemochonk/kld_sealed.h",
    "tests/nemochonk/prompts.h",
)
_ARRAY_RE = re.compile(r"=\s*\{([0-9,\s]+)\}")


def builtin_windows(repo_root=ROOT):
    spans = set()
    root = Path(repo_root)
    for rel in BUILTIN_FIXTURES:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in _ARRAY_RE.finditer(text):
            ids = [int(tok) for tok in match.group(1).split(",") if tok.strip()]
            if len(ids) < WINDOW or any(not 0 <= t < VOCAB for t in ids):
                continue
            raw = struct.pack(f"<{len(ids)}I", *ids)
            spans.update(windows(raw))
    return spans


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validate(raw, name):
    if len(raw) % 4 or len(raw) < WINDOW*4 or any(t >= VOCAB for (t,) in struct.iter_unpack("<I", raw)):
        raise ValueError(f"{name}: expected at least {WINDOW} valid Tekken IDs")


def windows(raw):
    for start in range(0, len(raw) - WINDOW*4 + 1, 4):
        yield raw[start:start + WINDOW*4]


def build(encode, wt2, ood, calibration, dest, *, repo_root=ROOT):
    if not calibration or not 1 <= len(ood) <= SIZES["ood_8k"] // WINDOW:
        raise ValueError("Supply calibration data and at least one OOD source")
    sources = []

    def read(path, role, size=None):
        data = path.read_bytes()
        sources.append(dict(role=role, sha256=digest(data)))
        if role == "calibration" and path.suffix == ".i32":
            raw = data
        else:
            ids = encode(data.decode("utf-8"))[:size]
            raw = struct.pack(f"<{len(ids)}i", *ids)
        validate(raw, role)
        if size is not None and len(raw) != 4*size:
            raise ValueError(f"{role}: need {size} tokens from {path}")
        return raw

    wt = read(wt2, "wt2", SIZES["wt2_4k"])
    n, extra = divmod(SIZES["ood_8k"], len(ood))
    ood_parts = []
    ood_seen = set()
    for i, path in enumerate(ood):
        part = read(path, "ood", n + (i < extra))
        part_windows = set(windows(part))
        if not ood_seen.isdisjoint(part_windows):
            raise ValueError(f"OOD overlap: {path}")
        ood_seen.update(part_windows)
        ood_parts.append(part)
    mixed = b"".join(ood_parts)
    held = set(windows(wt))
    if not held.isdisjoint(windows(mixed)):
        raise ValueError("WikiText-2 and OOD overlap")
    held.update(windows(mixed))
    if not held.isdisjoint(builtin_windows(repo_root)):
        raise ValueError("builtin fixture overlap")
    for path in calibration:
        if not held.isdisjoint(windows(read(path, "calibration"))):
            raise ValueError(f"calibration overlap: {path}")

    dest.mkdir(parents=True, exist_ok=False)
    manifest = dict(tekken_sha256=TEKKEN_SHA256, exclusion_tokens=WINDOW, sources=sources, corpora={})
    for name, data in (("wt2_4k", wt), ("ood_8k", mixed)):
        (dest / f"{name}.i32").write_bytes(data)
        manifest["corpora"][name] = dict(tokens=len(data)//4, sha256=digest(data))
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def verify(dest, expected_sha256=None, *, repo_root=ROOT):
    raw = (dest / "manifest.json").read_bytes()
    if expected_sha256 is not None and digest(raw) != expected_sha256:
        raise ValueError("Nano manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    roles = {source["role"] for source in manifest["sources"]}
    if (manifest["tekken_sha256"] != TEKKEN_SHA256 or manifest["exclusion_tokens"] != WINDOW
            or roles != {"wt2", "ood", "calibration"}):
        raise ValueError("Invalid tokenizer or calibration manifest")
    ood_digests = [s["sha256"] for s in manifest["sources"] if s["role"] == "ood"]
    if not 1 <= len(ood_digests) <= SIZES["ood_8k"] // WINDOW or len(set(ood_digests)) != len(ood_digests):
        raise ValueError("Invalid or duplicate OOD sources in manifest")
    held = set()
    fixtures = builtin_windows(repo_root)
    for name, size in SIZES.items():
        data = (dest / f"{name}.i32").read_bytes()
        if len(data) != size*4 or manifest["corpora"][name] != dict(tokens=size, sha256=digest(data)):
            raise ValueError(f"{name}: token count or SHA-256 mismatch")
        validate(data, name)
        if name == "ood_8k" and len(ood_digests) > 1:
            n, extra = divmod(SIZES["ood_8k"], len(ood_digests))
            pos = 0
            ood_seen = set()
            for i in range(len(ood_digests)):
                part_len = (n + (i < extra)) * 4
                part_spans = set(windows(data[pos:pos + part_len]))
                if not ood_seen.isdisjoint(part_spans):
                    raise ValueError("OOD overlap in ood_8k")
                ood_seen.update(part_spans)
                pos += part_len
        spans = set(windows(data))
        if not held.isdisjoint(spans):
            raise ValueError("WikiText-2 and OOD overlap")
        if not fixtures.isdisjoint(spans):
            raise ValueError(f"{name}: builtin fixture overlap")
        held.update(spans)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tekken", type=Path, required=True)
    p.add_argument("--wt2", type=Path, required=True)
    p.add_argument("--ood", type=Path, nargs="+", required=True, help="equal shares in input order")
    p.add_argument("--calibration", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if digest(args.tekken.read_bytes()) != TEKKEN_SHA256:
            p.error("Expected Nano Preview Tekken v15")
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer
        tokenizer = Tekkenizer.from_file(args.tekken)
        build(lambda text: tokenizer.encode(text, bos=False, eos=False), args.wt2, args.ood,
              args.calibration, args.out_dir)
        pin = digest((args.out_dir / "manifest.json").read_bytes())
        print(json.dumps(dict(manifest_sha256=pin, **verify(args.out_dir)), indent=2))
    except (OSError, ValueError, ImportError, struct.error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()

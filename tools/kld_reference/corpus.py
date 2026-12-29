# SPDX-License-Identifier: Apache-2.0
"""Public KLD recipes and an offline, explicit native encoder boundary.

``generate`` does not estimate or invent token IDs. Without an encoder the
writer saves only source recipes, raw RGB and patch bytes. With an encoder it
also saves the exact input IDs followed by eight teacher labels per case.
Offsets count little-endian uint32 tokens, not bytes. Neither mode is a
calibration receipt or proof of upstream conformance.
"""
from __future__ import annotations

import struct
from bisect import bisect_left
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from . import corpus_fixtures as fixtures
from .corpus_diffs import REPO, TASKS, extract_diffs
from .corpus_fixtures import canonical
from .schema import rotary_axes

GENERATOR = "kld-corpus-v2"
# Keep the underlying records, image bytes and holdout assignments stable across prompt revisions.
_SOURCE_NAMESPACE = "kld-corpus-v1"
SEED = 20261227
LABELS = 8
LENGTHS = (4096, 16384, 32768, 65536)
VOCAB = {"qwen4": 248320, "nemochonk": 262144, "glm5next": 154880, "deepseekv41": 129280,
         "flashnext": 248320, "muse_glimmer": 202048, "inkling2": 200058, "hy4flash": 120832}


def _source(seed, pilot, category, kind, index):
    split = "pilot" if pilot else "release"
    key = f"{split}/{category}/{kind}/{index:02d}"
    digest = sha256(f"{_SOURCE_NAMESPACE}:{seed}:{key}".encode()).hexdigest()
    return key, split[0].upper() + digest[:8].upper(), int(digest[8:24], 16)


def _sources(seed, pilot, structured, repo):
    # Select complete source groups before rendering, never from model scores.
    for category, kinds, count in (("prose_factual", fixtures.PROSE, 4),
                                   ("math_and_reasoning_cot", fixtures.MATH, 2)):
        for kind in kinds:
            for i in range(1 if pilot else count):
                key, tag, n = _source(seed, pilot, category, kind, i)
                if category == "prose_factual":
                    yield category, key, i < count // 2, fixtures.prose(kind, tag, n)
                else:
                    for item in fixtures.reasoning(kind, tag, n):
                        yield category, key, i < count // 2, item

    category = "code_and_diffs"
    diffs = extract_diffs(repo, pilot=pilot, seed=seed)
    for i, diff in enumerate(diffs):
        key, _, _ = _source(seed, pilot, category, diff["kind"], i)
        prompt = TASKS[diff["kind"]] + " Begin with the affected symbol.\n" + diff["patch"]
        yield category, key, i < len(diffs) // 2, dict(messages=[dict(role="user", content=prompt)],
                                                      fixture=diff, continuation=diff["review"])

    category = "tool_calling_and_json"
    for kind in fixtures.TOOLS:
        for i in range(1 if pilot else 6):
            key, tag, n = _source(seed, pilot, category, kind, i)
            # Each half scores six recommendations, five argument keys and one opener.
            post_result = i % 3 >= {"parallel": 0, "single": 1, "retry": 2, "nested": 3}[kind]
            yield category, key, i < 3, fixtures.tool(kind, tag, n, post_result=post_result)

    category = "long_context_64k"
    for tier, length in enumerate(LENGTHS):
        for i in range(1 if pilot else 6):
            kind = fixtures.LONG[tier % 3 if pilot else i // 2]
            depth = (10, 50, 90)[(i + tier) % 3]
            key, tag, n = _source(seed, pilot, category, f"{length}/{kind}", i)
            yield category, key, tier < 2, fixtures.long_source(kind, tag, n, length, depth)

    category = "structured_text" if structured else "multimodal_vision"
    for kind in fixtures.VISUAL:
        for i in range(1 if pilot else 4):
            # Both renderings use the same record and question. The text-only
            # case gets no pixel evidence and a separate reporting stratum.
            key, tag, n = _source(seed, pilot, "multimodal_vision", kind, i)
            for item in fixtures.vision(kind, tag, n, i, pilot, structured):
                yield category, key.replace("multimodal_vision", category), i < 2, item


def generate(family: str, seed: int = SEED, *, pilot: bool = False, repo: Path | None = REPO) -> list[dict]:
    """Build 128 release recipes (64 quick), or 32 disjoint pilot recipes."""
    if family not in VOCAB:
        raise ValueError("unknown corpus family")
    if type(seed) is not int or seed < 0 or seed >= 2 ** 64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(pilot) is not bool:
        raise ValueError("invalid pilot selector")
    cases = []
    for category, key, quick, item in _sources(seed, pilot, family == "inkling2", repo):
        fixture = item["fixture"]
        raw = dict(messages=item["messages"], tools=item.get("tools", []), image_specs=item.get("image_specs", []))
        digest = fixture["sha256"] if category == "code_and_diffs" else sha256(canonical(raw).encode()).hexdigest()
        options = dict(frame="native", preserve_reasoning=True, thinking=category == "math_and_reasoning_cot")
        cases.append(dict(case_id=len(cases), family=family, category=category, cluster_id=key, source_id=key,
                          source_sha256=digest, license="Apache-2.0" if fixture.get("origin") == "git" else "synthetic",
                          generator=GENERATOR, seed=seed, split="pilot" if pilot else "release", **raw,
                          render_options=options, fixture=fixture, continuation=item["continuation"],
                          quick=quick and not pilot, target_len=item.get("target_len"), expected_spans=[], axes=None,
                          ids_offset=None, ids_count=None, prefix_len=None))
    return cases


@dataclass(frozen=True)
class Encoded:
    """Result of native rendering. Use half-open image spans in input order.

    Report the first token index of the decisive fact in a long prompt.
    For reasoning, put the last three IDs of the common worked step before
    the branch. At label 3 continue the step or emit the native close frame.
    For tools, score the indicated opener, argument key or answer. Never
    decode and retokenize a truncated prefix.
    """
    prefix: Sequence[int]
    labels: Sequence[int]
    spans: Sequence[tuple[int, int]] = ()
    fact_start: int | None = None
    transition_label: int | None = None
    axes: Sequence[tuple[int, int, int]] | None = None


Encoder = Callable[[dict], Encoded]


def _fit_block(fixture, section, target, measure):
    """Bracket the record count, then tune only a neutral field with the encoder."""
    records = []

    def block(count, pad=""):
        while len(records) < count:
            records.append(fixtures.background(fixture, section, len(records)))
        return "".join(records[:count]) + f"Index {section}: {pad}\n"

    def size(count):
        return measure(block(count))

    if size(0) > target:
        raise ValueError("long prompt framing exceeds the target")
    high = 1
    while size(high) < target:
        if high >= target:
            raise ValueError("encoder cannot reach the long target")
        high *= 2
    count = bisect_left(range(high), target, key=size)
    if size(count) == target:
        return block(count)
    # The native tokenizer can merge a separator with its neighbor (for example
    # " \n" splitting into 3 tokens on a leading digit). Try two neutral fields
    # at count - 1 first, then step back to count - 2 before failing closed.
    neutral = "".join(sha256(f"{fixture['tag']}:{section}:{i}".encode()).hexdigest() for i in range(6))
    for base_count in range(count - 1, max(count - 3, -1), -1):
        base = block(base_count)
        gap = target - measure(base)
        for pad in (" ".join(neutral), neutral):
            def padded(n, field=pad, b=base_count):
                return block(b, field[:n])

            if 0 <= gap <= len(pad) and measure(padded(gap)) == target:
                return padded(gap)
            length = bisect_left(range(len(pad)), target, key=lambda n: measure(padded(n)))
            if measure(padded(length)) == target:
                return padded(length)
    raise ValueError("cannot fit the exact long target with this encoder")


def _invoke(encoder, case):
    # Some chat renderers edit messages in place. Never publish their side
    # effects as if they were part of the frozen source record.
    request = deepcopy(case)
    result = encoder(request)
    if request != case:
        raise ValueError("encoder modified the source record")
    if not isinstance(result, Encoded):
        raise ValueError("encoder did not return an Encoded record")
    return result


def _long_case(case, encoder):
    f, length = case["fixture"], case["target_len"]
    position = length * f["depth_pct"] // 100

    def render(left, right):
        body = f["opening"] + "\n" + left + f["fact"] + "\n" + right + f["query"]
        return dict(case, messages=[dict(role="user", content=body)])

    def locate(left):
        start = _invoke(encoder, render(left, "")).fact_start
        if type(start) is not int or start < 0:
            raise ValueError("encoder did not locate the decisive fact")
        return start

    left = _fit_block(f, "A", position, locate)
    right = _fit_block(f, "B", length, lambda text: len(_invoke(encoder, render(left, text)).prefix))
    return render(left, right)


def encode_case(case: dict, encoder: Encoder, offset: int = 0) -> tuple[dict, bytes]:
    """Return the rendered record and all its IDs, preserving the eight fixed labels."""
    target = case["target_len"]
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid ID offset")
    if target is not None and (type(target) is not int or target not in LENGTHS):
        raise ValueError("invalid long target length")
    rendered = _long_case(case, encoder) if target is not None else case
    value = _invoke(encoder, rendered)
    p = len(value.prefix)
    if (target is None and not 0 < p <= LENGTHS[0]) or (target is not None and p != target):
        raise ValueError("wrong prefix length")
    if len(value.labels) != LABELS:
        raise ValueError("expected eight fixed labels")
    if target and (type(value.fact_start) is not int or value.fact_start != target * case["fixture"]["depth_pct"] // 100):
        raise ValueError("wrong fact position")
    transition = value.transition_label
    if transition != case["fixture"].get("transition_label") or (transition is not None and type(transition) is not int):
        raise ValueError("wrong reasoning transition")
    if len(value.spans) != len(case["image_specs"]):
        raise ValueError("missing or extra image span")
    previous = 0
    for start, stop in value.spans:
        if type(start) is not int or type(stop) is not int or not previous <= start < stop <= p:
            raise ValueError("invalid image span")
        previous = stop
    ids = tuple(chain(value.prefix, value.labels))
    width = VOCAB[case["family"]]
    if any(type(t) is not int or not 0 <= t < width for t in ids):
        raise ValueError("token ID outside the logical vocabulary")
    record = dict(rendered, prefix_len=p, ids_offset=offset, ids_count=len(ids),
                  axes=rotary_axes(value.axes, len(ids)-1, value.spans),
                  expected_spans=[list(span) for span in value.spans])
    return record, struct.pack(f"<{len(ids)}I", *ids)


def encode_cases(cases: Sequence[dict], encoder: Encoder) -> tuple[list[dict], bytes]:
    """Check both sides of each matched input before publishing any result."""
    records, pending = [], {}
    ids = bytearray()
    for case in cases:
        record, packed = encode_case(case, encoder, len(ids) // 4)
        category = case["category"]
        if category in ("math_and_reasoning_cot", "multimodal_vision"):
            key = case["cluster_id"]
            reasoning = category == "math_and_reasoning_cot"
            step = case["fixture"]["transition_label"] if reasoning else 0
            cut = (record["prefix_len"] + step) * 4
            # Check the complete common input, not just its token count.
            axes = record["axes"]
            shared = packed[:cut], record["expected_spans"], axes[:cut//4] if axes else None
            branch = packed[cut:cut + 4] if reasoning else packed[cut:]
            if key in pending:
                previous, other = pending.pop(key)
                if shared != previous or branch == other:
                    raise ValueError("misaligned or indistinguishable encoded pair")
            else:
                pending[key] = shared, branch
        records.append(record)
        ids.extend(packed)
    if pending:
        raise ValueError("missing member of an encoded pair")
    return records, bytes(ids)


def _assets(root: Path, cases: list[dict]):
    saved = set()
    for case in cases:
        f = case["fixture"]
        if case["category"] == "code_and_diffs":
            path = root / f["asset"]
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(f["patch"].encode())
        for image in case["image_specs"]:
            if image["sha256"] not in saved:
                path = root / image["path"]
                path.parent.mkdir(exist_ok=True)
                pixels = fixtures.raster(image["primitive"])
                if sha256(pixels).hexdigest() != image["sha256"]:
                    raise ValueError("inconsistent RGB recipe")
                path.write_bytes(pixels)
                saved.add(image["sha256"])


def write_corpus(out: Path, family: str, seed: int = SEED, *, pilot: bool = False,
                 repo: Path | None = REPO, encoder: Encoder | None = None) -> dict:
    """Publish a complete new corpus directory. Never mix recipes with stale IDs."""
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError("corpus output must be an empty directory or a new path")
    cases = generate(family, seed, pilot=pilot, repo=repo)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".corpus-", dir=out.parent) as staging:
        root = Path(staging)
        ids = b""
        if encoder is not None:
            cases, ids = encode_cases(cases, encoder)
            (root / "ids.u32").write_bytes(ids)
        _assets(root, cases)
        raw = "".join(canonical(c) + "\n" for c in cases).encode()
        (root / "cases.jsonl").write_bytes(raw)
        quick = sum(c["quick"] for c in cases)
        origin = next(c["fixture"]["origin"] for c in cases if c["category"] == "code_and_diffs")
        report = dict(family=family, seed=seed, generator=GENERATOR, split=cases[0]["split"],
                      mode="recipes" if encoder is None else "encoded", diff_source=origin,
                      cases=len(cases), rows=LABELS * len(cases), quick_cases=quick, quick_rows=LABELS * quick,
                      cases_sha256=sha256(raw).hexdigest(), ids_sha256=sha256(ids).hexdigest() if ids else None)
        (root / "corpus.json").write_bytes((canonical(report) + "\n").encode())
        root.rename(out)
    return report

# SPDX-License-Identifier: Apache-2.0
"""Offline source coverage, paired holdouts and forced-label alignment."""
import json
import re
import shutil
import struct
import subprocess
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256

import pytest

from tools.kld_reference import corpus
from tools.qualification import kld_inputs

FAMILIES = ("qwen4", "nemochonk", "flashnext", "glm5next", "deepseekv41",
            "muse_glimmer", "hy4flash", "inkling2")
COUNTS = {"prose_factual": 16, "math_and_reasoning_cot": 16, "code_and_diffs": 24,
          "tool_calling_and_json": 24, "long_context_64k": 24, "multimodal_vision": 24}


@pytest.fixture(scope="module")
def release():
    return corpus.generate("qwen4", repo=None)


def select(cases, category):
    return [c for c in cases if c["category"] == category]


def grouped(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[case["cluster_id"]].append(case)
    return list(groups.values())


@pytest.mark.parametrize("family", FAMILIES)
def test_release_and_quick_counts(family):
    cases = corpus.generate(family, repo=None)
    expected = COUNTS.copy()
    if family == "inkling2":
        expected["structured_text"] = expected.pop("multimodal_vision")
    assert [c["case_id"] for c in cases] == list(range(128))
    assert Counter(c["category"] for c in cases) == expected
    assert Counter(c["category"] for c in cases if c["quick"]) == {k: n // 2 for k, n in expected.items()}
    assert len(grouped(cases)) == 108  # 8 reasoning pairs and 12 visual pairs
    for group in grouped(cases):
        assert len({c["quick"] for c in group}) == 1
        assert len({c["source_id"] for c in group}) == 1
    for c in cases:
        assert c["family"] == family and c["seed"] == 20261227 and c["split"] == "release"
        assert type(c["case_id"]) is int and isinstance(c["cluster_id"], str) and type(c["quick"]) is bool
        assert c["prefix_len"] is c["ids_offset"] is c["ids_count"] is None
        assert len(bytes.fromhex(c["source_sha256"])) == 32
        assert c["messages"] and c["continuation"] and c["fixture"]["kind"]
        assert bool(c["image_specs"]) == (c["category"] == "multimodal_vision")
    for category in expected.keys() - {"long_context_64k"}:
        kinds = defaultdict(list)
        for c in select(cases, category):
            kinds[c["fixture"]["kind"]].append(c)
        for stratum in kinds.values():
            ordered = sorted(stratum, key=lambda c: c["source_id"])
            assert [c["quick"] for c in ordered] == [True] * (len(ordered) // 2) + [False] * (len(ordered) // 2)


def test_seed_and_pilot_separation(release):
    assert release == corpus.generate("qwen4", repo=None)
    assert corpus.generate("qwen4", seed=1, repo=None) != release
    pilot = corpus.generate("qwen4", pilot=True, repo=None)
    assert len(pilot) * 8 == 256 and all(c["split"] == "pilot" and not c["quick"] for c in pilot)
    assert {c["category"] for c in pilot} == set(COUNTS)
    for key in ("cluster_id", "source_id", "source_sha256"):
        assert {c[key] for c in pilot}.isdisjoint(c[key] for c in release)
    assert {im["sha256"] for c in pilot for im in c["image_specs"]}.isdisjoint(
        im["sha256"] for c in release for im in c["image_specs"])
    assert {str(c["messages"]) for c in pilot}.isdisjoint(str(c["messages"]) for c in release)
    with pytest.raises(ValueError, match="family"):
        corpus.generate("unknown")
    with pytest.raises(ValueError, match="seed"):
        corpus.generate("qwen4", seed=True)


def test_generator_is_uniform_across_the_frozen_release(tmp_path, release):
    assert corpus.GENERATOR == "kld-corpus-v2"
    assert all(c["generator"] == corpus.GENERATOR for c in release)
    cases, ids = corpus.encode_cases(release, byte_encoder)
    (tmp_path / "ids.u32").write_bytes(ids)

    def read(first, rest):
        lines = [corpus.canonical(dict(c, generator=first if i == 0 else rest)) for i, c in enumerate(cases)]
        (tmp_path / "cases.jsonl").write_bytes(("\n".join(lines) + "\n").encode())
        return kld_inputs.read_cases(tmp_path, "qwen4", corpus.VOCAB["qwen4"])

    for version in ("kld-corpus-v1", "kld-corpus-v2"):
        assert len(read(version, version)) == 128
    with pytest.raises(ValueError, match="generator"):
        read("kld-corpus-v1", "kld-corpus-v2")
    with pytest.raises(ValueError, match="Unexpected case"):
        read("unknown", "unknown")


@pytest.mark.parametrize("category", ["prose_factual", "long_context_64k", "multimodal_vision"])
def test_answer_then_operator_note(release, category):
    # Qwen4 uses a separate token for each digit. Leave room for words after the answer.
    for c in select(release, category):
        f = c["fixture"]
        answer = f["current"] if c["target_len"] else f["answer"]
        assert "precaution" in c["messages"][-1]["content"]
        assert c["continuation"].startswith(answer + ". ")
        note = c["continuation"][len(answer) + 2:]
        assert len(note.split()) >= 5 and note[0].isalpha()
        if category == "prose_factual":
            # The answer and period must leave at least two note tokens, even for gate codes.
            assert len(re.findall(r"[a-zA-Z]+|[0-9]|:| (?=[0-9])", answer)) <= 5
        if category == "multimodal_vision":
            assert answer.isdecimal() and len(answer) <= 4
            if f["kind"] != "chart":
                assert answer == c["image_specs"][0]["primitive"]["values"][0][-4:]
        if c["target_len"]:
            assert re.fullmatch(r"V[0-9]{3}", answer)
            assert f["obsolete"] not in c["continuation"]


def test_post_result_notes_cover_both_halves(release):
    cases = select(release, "tool_calling_and_json")
    for quick in (True, False):
        half = [c for c in cases if c["quick"] == quick]
        assert Counter(c["fixture"]["score"] for c in half) == {
            "post_result": 6, "tool_opener": 1, "argument_key": 5}
        for c in half:
            f = c["fixture"]
            if f["score"] != "post_result":
                continue
            assert "recommend" in c["messages"][0]["content"]
            assert not any(char.isdigit() for char in c["continuation"].split(".")[0])
            results = c["messages"][-len(f["calls"]):]
            assert c["messages"][-len(results)-1]["tool_calls"] == f["calls"]
            assert [m["tool_call_id"] for m in results] == [call["id"] for call in reversed(f["calls"])]
            for call, result in zip(f["calls"], reversed(results), strict=True):
                tag = json.loads(call["function"]["arguments"])["bin"]
                units = json.loads(result["content"])["units"]
                assert f"{tag}: {units} units" in c["continuation"]


def test_corrections_and_solved_branch_pairs(release):
    prose = select(release, "prose_factual")
    assert Counter(c["fixture"]["kind"] for c in prose) == dict.fromkeys(
        ("equipment", "travel", "inventory", "notices"), 4)
    for c in prose:
        assert [m["role"] for m in c["messages"]] == ["user", "assistant", "user"]
        assert c["fixture"]["answer"] in c["continuation"]
    pairs = grouped(select(release, "math_and_reasoning_cot"))
    assert Counter(pair[0]["fixture"]["kind"] for pair in pairs) == dict.fromkeys(
        ("schedule", "ledger", "conversion", "route"), 2)
    for a, b in pairs:
        assert a["messages"] == b["messages"] and len(a["messages"]) == 3
        assert a["messages"][0] is not b["messages"][0]
        assert a["continuation"] != b["continuation"]
        assert a["fixture"]["branch"] == "continue" and b["fixture"]["branch"] == "close_answer"
        assert a["fixture"]["transition_label"] == b["fixture"]["transition_label"] == 3
        f = b["fixture"]
        x, y, z = f["operands"]
        expected = {"schedule": x + y + z, "ledger": x + y - z,
                    "conversion": x * y + z, "route": min(x + y, z)}[f["kind"]]
        assert f["result"] == expected and str(expected) in f["worked"] and str(expected) in b["continuation"]


def test_tools_preserve_ids_order_and_escaped_argument_bytes(release):
    cases = select(release, "tool_calling_and_json")
    assert Counter(c["fixture"]["kind"] for c in cases) == dict.fromkeys(
        ("single", "parallel", "retry", "nested"), 6)
    ids = []
    for c in cases:
        f = c["fixture"]
        calls = f["calls"]
        ids.extend(call["id"] for call in calls)
        assert all(call["function"]["name"] == c["tools"][0]["function"]["name"] for call in calls)
        args = calls[0]["function"]["arguments"]
        assert isinstance(json.loads(args), dict)
        if f["score"] == "argument_key":
            assert "{" + c["continuation"] == args
        if f["kind"] == "parallel":
            assert len(calls) == 2 and c["messages"][1]["tool_calls"] == calls
            assert [m["tool_call_id"] for m in c["messages"][2:]] == [call["id"] for call in reversed(calls)]
        elif f["kind"] == "retry":
            assert c["messages"][2]["role"] == "tool" and "error" in c["messages"][2]["content"]
            assert c["messages"][1]["tool_calls"][0]["function"]["arguments"] != args
        elif f["kind"] == "nested":
            assert not args.isascii() and '\\"' in args and isinstance(json.loads(args)["item"], dict)
    assert len(ids) == len(set(ids))


def test_long_placement_strata_and_quick_membership(release):
    cases = select(release, "long_context_64k")
    assert sum(c["target_len"] for c in cases) == 712704
    for length in (4096, 16384, 32768, 65536):
        tier = [c for c in cases if c["target_len"] == length]
        assert Counter(c["fixture"]["kind"] for c in tier) == dict.fromkeys(("maintenance", "api", "history"), 2)
        assert Counter(c["fixture"]["depth_pct"] for c in tier) == {10: 2, 50: 2, 90: 2}
        for c in tier:
            f = c["fixture"]
            assert c["quick"] == (length <= 16384)
            assert f["current"] != f["obsolete"] and f["current"] in c["continuation"]
            assert len(f["current"]) == len(f["obsolete"])  # no length cue for recall
            assert f["obsolete"] in str(c["messages"]) and f["current"] in f["fact"]


def test_visual_pairs_and_inkling_transcriptions(release):
    visual = select(release, "multimodal_vision")
    text = select(corpus.generate("inkling2", repo=None), "structured_text")
    pairs = grouped(visual)
    assert Counter(a["fixture"]["kind"] for a, _ in pairs) == dict.fromkeys(("invoice", "chart", "order"), 4)
    for a, b in pairs:
        assert a["messages"] == b["messages"] and a["continuation"] != b["continuation"]
        assert a["image_specs"] != b["image_specs"]
        if a["fixture"]["kind"] == "order":
            assert len(a["image_specs"]) == 2 and a["image_specs"] == b["image_specs"][::-1]
        elif a["fixture"]["kind"] == "invoice":
            assert sum(x != y for x, y in zip(a["fixture"]["answer"], b["fixture"]["answer"], strict=True)) == 1
    for c, t in zip(visual, text, strict=True):
        assert c["messages"][-1] == t["messages"][-1] and c["continuation"] == t["continuation"]
        assert t["fixture"]["answer"] in str(t["messages"][0]) and not t["image_specs"]


def test_real_pinned_diffs_when_history_is_available():
    repo = corpus.REPO
    if not (repo / ".git").exists() or not shutil.which("git"):
        pytest.skip("source archive: no Git history")
    if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--is-shallow-repository"], timeout=10).strip() == b"true":
        pytest.skip("shallow checkout")
    diffs = corpus.extract_diffs(repo)
    assert len({d["path"] for d in diffs}) == len({d["commit"] for d in diffs}) == 24
    assert diffs[0]["commit"] == "70c6798aa03fe5ba7343ada909db8322d5f5c3b6"
    assert diffs[0]["sha256"] == "5ee8382eeee7ce294deaebac14058d2714b5e4dcdbd0a9ac96880d2680f88868"
    assert diffs[1]["sha256"].startswith("c0fb2a3df15c") and diffs[5]["sha256"].startswith("a704f0a4e9d0")
    assert {d["path"] for d in diffs}.isdisjoint(d["path"] for d in corpus.extract_diffs(repo, pilot=True))
    for d in diffs:
        assert len(d["parent"]) == 40 and d["origin"] == "git" and "test" not in d["path"]
        raw = d["patch"].encode()
        assert 500 <= len(raw) <= 3000 and b"\n@@ " in raw and sha256(raw).hexdigest() == d["sha256"]


def test_write_canonical_recipes_and_assets(tmp_path, release):
    out = tmp_path / "out"
    summary = corpus.write_corpus(out, "qwen4", repo=tmp_path)
    assert summary["mode"] == "recipes" and summary["diff_source"] == "synthetic"
    assert summary["generator"] == corpus.GENERATOR
    assert (summary["cases"], summary["rows"], summary["quick_cases"], summary["quick_rows"]) == (128, 1024, 64, 512)
    assert not (out / "ids.u32").exists()
    raw = (out / "cases.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == summary["cases_sha256"]
    assert raw == b"".join((json.dumps(c, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for c in release)
    changes = set()
    for i, c in enumerate(select(release, "code_and_diffs")):
        f = c["fixture"]
        changes.update(line for line in f["patch"].splitlines() if line.startswith("+    return "))
        assert f["kind"] == ("invariant", "failing_input", "repair")[i % 3]
        assert f["origin"] == "synthetic" and f["commit"] is f["parent"] is None
        patch = (out / f["asset"]).read_bytes()
        assert sha256(patch).hexdigest() == f["sha256"] and patch.decode() in c["messages"][0]["content"]
        assert f["symbol"] in c["continuation"] and f["symbol"] in patch.decode()
    assert len(changes) >= 8
    for c in release:
        for im in c["image_specs"]:
            assert im["width"] == im["height"] == 672 and im["format"] == "RGB"
            rgb = (out / im["path"]).read_bytes()
            assert len(rgb) == 672 * 672 * 3 and sha256(rgb).hexdigest() == im["sha256"]
    images = list((out / "images").glob("*.rgb"))
    assert len(images) == 24
    assert (out / "images/5c3dcebb3779d6ee8734843d86be59b6e56674a5b6f85282995a04d1a845b822.rgb").is_file()
    with pytest.raises(FileExistsError):
        corpus.write_corpus(out, "qwen4", repo=None)


def byte_encoder(case):
    # A control for placement and packing only. It is not an upstream tokenizer.
    text = case["messages"][0]["content"]
    f = case["fixture"]
    prefix = b"<user>" + str(text).encode() + b"<assistant>"
    fact = prefix.index(f["fact"].encode()) if "fact" in f else None
    spans = [(i, i + 1) for i in range(len(case["image_specs"]))]
    labels = list(range(8))
    if f.get("branch") == "close_answer":
        labels[3] = 111
    if "member" in f:
        labels[0] = f["member"]
    axes = [(i, i, i) for i in range(len(prefix)+7)] if spans else None
    return corpus.Encoded(prefix, labels, spans, fact, f.get("transition_label"), axes=axes)


def test_encoder_fits_records_and_preserves_all_eight_labels(tmp_path):
    out = tmp_path / "encoded"
    report = corpus.write_corpus(out, "inkling2", repo=None, encoder=byte_encoder)
    data = (out / "ids.u32").read_bytes()
    assert report["mode"] == "encoded" and report["ids_sha256"] == sha256(data).hexdigest()
    offset = 0
    for raw in (out / "cases.jsonl").read_bytes().splitlines():
        case = json.loads(raw)
        encoded = byte_encoder(case)
        p = case["prefix_len"]
        assert case["ids_offset"] == offset and case["ids_count"] == p + 8
        ids = struct.unpack_from(f"<{p + 8}I", data, offset * 4)
        assert ids[:p] == tuple(encoded.prefix) and ids[p:] == tuple(encoded.labels)
        offset += len(ids)
        if case["target_len"] is not None:
            assert p == case["target_len"] and encoded.fact_start == p * case["fixture"]["depth_pct"] // 100
            text = case["messages"][0]["content"]
            assert text.count(case["fixture"]["fact"]) == 1 and case["fixture"]["obsolete"] in text
            assert len(set(text.splitlines())) > 20
        else:
            assert 0 < p <= 4096
    assert len(data) == offset * 4


@pytest.mark.parametrize(("category", "mutation", "reason"), [
    ("prose_factual", {"prefix": []}, "prefix"),
    ("prose_factual", {"prefix": [1] * 4097}, "prefix"),
    ("prose_factual", {"labels": [0] * 7}, "label"),
    ("prose_factual", {"labels": [True] * 8}, "ID"),
    ("prose_factual", {"labels": [248320] * 8}, "ID"),
    ("math_and_reasoning_cot", {"transition_label": 4}, "transition"),
    ("math_and_reasoning_cot", {"transition_label": 3.0}, "transition"),
    ("multimodal_vision", {"axes": None}, "rotary"),
    ("multimodal_vision", {"axes": [(0, 0, 0)]}, "rotary"),
    ("multimodal_vision", {"spans": []}, "span"),
    ("multimodal_vision", {"spans": [(1, 99999)]}, "span"),
    ("long_context_64k", {"fact_start": None}, "fact"),
])
def test_encoder_rejects_misalignment(release, category, mutation, reason):
    case = select(release, category)[0]
    with pytest.raises(ValueError, match=reason):
        corpus.encode_case(case, lambda c: replace(byte_encoder(c), **mutation))


def test_encoder_cannot_modify_the_frozen_source(release):
    case = select(release, "prose_factual")[0]
    before = json.dumps(case)

    def mutate(record):
        record["messages"][0]["content"] = "different record"
        return byte_encoder(record)

    with pytest.raises(ValueError, match="modified"):
        corpus.encode_case(case, mutate)
    assert json.dumps(case) == before


def test_encoder_failure_does_not_publish(tmp_path):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="label"):
        corpus.write_corpus(out, "qwen4", repo=None, encoder=lambda _: corpus.Encoded([0], [1]))
    assert not out.exists()


@pytest.mark.parametrize("fault", ["early_branch", "same_branch", "image_prefix", "image_span", "image_axes"])
def test_encoder_rejects_bad_pairs(release, fault):
    def bad(case):
        value = byte_encoder(case)
        f = case["fixture"]
        if f.get("branch") == "close_answer":
            if fault == "early_branch":
                value.labels[0] += 1
            if fault == "same_branch":
                value.labels[3] = 3
        if f.get("member") == 1:
            if fault == "image_prefix":
                return replace(value, prefix=b"x" + value.prefix[1:])
            if fault == "image_axes":
                value.axes[1] = (1, 2, 1)
            if fault == "image_span":
                return replace(value, spans=[(start + 1, end + 1) for start, end in value.spans])
        return value

    category = "math_and_reasoning_cot" if "branch" in fault else "multimodal_vision"
    pair = select(release, category)[:2]
    with pytest.raises(ValueError, match="pair"):
        corpus.encode_cases(pair, bad)
    with pytest.raises(ValueError, match="pair"):
        corpus.encode_cases(pair[:1], byte_encoder)
    corpus.encode_cases(pair, byte_encoder)


def test_wordpiece_length_is_not_a_character_count(release):
    def wordpieces(c):
        pattern = re.compile(r"[a-zA-Z]{1,3}|\d{1,2}|[^\w\s]")
        text = c["messages"][0]["content"]
        before = text.partition(c["fixture"]["fact"])[0]
        return corpus.Encoded([5] * len(pattern.findall(text)), [7] * 8, fact_start=len(pattern.findall(before)))

    case = select(release, "long_context_64k")[0]
    record, _ = corpus.encode_case(case, wordpieces)
    assert record["prefix_len"] == 4096 and wordpieces(record).fact_start == 409
    assert len(record["messages"][0]["content"]) > 4096
    assert len(case["messages"][0]["content"]) < 4096  # do not edit the recipe
    with pytest.raises(ValueError, match="exact long"):
        corpus.encode_case(case, lambda c: replace(wordpieces(c), fact_start=2 * wordpieces(c).fact_start))


def test_inkling_padding_is_not_a_valid_near_boundary_label():
    case = corpus.generate("inkling2", repo=None)[0]
    with pytest.raises(ValueError, match="ID"):
        corpus.encode_case(case, lambda _: corpus.Encoded([1], [200058] * 8))


def test_fit_block_count_minus_two_fallback_for_merged_whitespace_digit_split(release):
    # Simulate Qwen4 tiktoken merging " \n" into 1 token while " 0\n" splits into 3 tokens.
    merged_re = re.compile(r" \n|[A-Za-z]{1,4}|\d|\s|[^\w\s]")

    def measure(text: str) -> int:
        return len(merged_re.findall(text))

    case91 = next(c for c in release if c["cluster_id"] == "release/long_context_64k/16384/history/05")
    fixture = case91["fixture"]
    assert sha256(f"{fixture['tag']}:B:0".encode()).hexdigest()[0].isdigit()

    prefix5 = "".join(corpus.fixtures.background(fixture, "B", i) for i in range(5))
    base_gap1 = prefix5 + "Index B: \n"
    target = measure(base_gap1) + 1
    assert measure(prefix5 + "Index B: 0\n") == target + 1

    fitted = corpus._fit_block(fixture, "B", target, measure)
    assert measure(fitted) == target
    assert fitted.startswith("".join(corpus.fixtures.background(fixture, "B", i) for i in range(4)))
    assert corpus.fixtures.background(fixture, "B", 4) not in fitted

    # Non-failing targets must keep the exact unmodified count-1 path.
    normal_target = measure(base_gap1) + 5
    normal = corpus._fit_block(fixture, "B", normal_target, measure)
    assert measure(normal) == normal_target
    assert normal.startswith(prefix5 + "Index B: ")

    # When count == 1 (count - 2 would be negative) and gap=1 jumps +2, fail closed cleanly.
    empty_base = "Index B: \n"
    one_record = corpus.fixtures.background(fixture, "B", 0) + empty_base
    assert measure(one_record) > measure(empty_base) + 1
    with pytest.raises(ValueError, match="exact long"):
        corpus._fit_block(fixture, "B", measure(empty_base) + 1, measure)

    # An impossible odd target under an always-even measure still fails closed.
    with pytest.raises(ValueError, match="exact long"):
        corpus._fit_block(fixture, "B", target | 1, lambda text: 2 * measure(text))

# SPDX-License-Identifier: Apache-2.0
"""Slice 3 CPU tests for Qwen4 producer gaps Q7-Q11 and freeze_real harness."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import struct

import numpy as np
import pytest

from tools.kld_reference import checkpoint, corpus, freeze, freeze_real, qwen4, qwen4_encoder, stream
from tools.kld_reference.schema import canonical, file_sha, parse, sha
from tools.qualification import kld_behavior, kld_manifest, kld_metrics, kld_rows


# ---- Synthetic tokenizer implementing Qwen4 TokenizerProtocol ----------------

_SPECIALS = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|image_pad|>": 248056,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<think>": 248068,
    "</think>": 248069,
}
_SPECIAL_RE = re.compile("|".join(re.escape(k) for k in sorted(_SPECIALS, key=len, reverse=True)))
_WORD_RE = re.compile(r"[A-Za-z_]{1,4}|\d|[^\sA-Za-z_\d]|[\r\n]+|[ \t]+")


class SyntheticQwen4Tokenizer:
    """Deterministic byte/word tokenizer with official Qwen4 special IDs."""

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in _WORD_RE.findall(text):
            digest_bytes = hashlib.sha256(piece.encode("utf-8")).digest()
            token = 1 + (int.from_bytes(digest_bytes[:4], "little") % 200000)
            ids.append(token)
        return ids

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not allow_special:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        for match in _SPECIAL_RE.finditer(text):
            if match.start() > pos:
                out.extend(self._encode_plain(text[pos : match.start()]))
            out.append(_SPECIALS[match.group(0)])
            pos = match.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def decode(self, token_ids: int | list[int], **kwargs) -> str:
        values = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return " ".join(str(v) for v in values)


# ---- Q8/Q9: Checkpointed streaming, resume parity & fault injection (NumPy) --

def test_checkpointed_stream_kill_and_resume_bit_identical(tmp_path):
    case = freeze.control_case()
    baseline = stream.capture(freeze.TinyModel(), [case], block_size=2)
    ckpt = tmp_path / "ckpt"

    class FailOnLayer1(freeze.TinyModel):
        def __init__(self):
            super().__init__()
            self.entered: list[int] = []

        @contextmanager
        def layer(self, index):
            self.entered.append(index)
            if index == 1:
                def crash(*args):
                    raise KeyboardInterrupt("simulated preemption mid-layer 1")
                yield crash
                return
            with super().layer(index) as fwd:
                yield fwd

    crashed = FailOnLayer1()
    with pytest.raises(KeyboardInterrupt, match="preemption"):
        stream.capture(crashed, [case], block_size=2, checkpoint_dir=ckpt)
    assert crashed.entered == [0, 1]
    state = parse((ckpt / "state.json").read_bytes(), strict=True)
    assert state["stage"] == "layer" and state["completed_visits"] == 1
    assert not any(p.name.endswith(".tmp") for p in ckpt.iterdir())

    class ResumeRecorder(freeze.TinyModel):
        def __init__(self):
            super().__init__()
            self.entered: list[int] = []

        @contextmanager
        def layer(self, index):
            self.entered.append(index)
            with super().layer(index) as fwd:
                yield fwd

    resumed_model = ResumeRecorder()
    resumed = stream.capture(resumed_model, [case], block_size=2, checkpoint_dir=ckpt)
    assert resumed_model.entered == [1]  # Layer 0 skipped cleanly on resume.
    np.testing.assert_array_equal(resumed.logits.view(np.uint32), baseline.logits.view(np.uint32))
    assert resumed.decisions == baseline.decisions
    assert resumed.keys == baseline.keys

    # Re-entering a completed checkpoint verifies final logits SHA-256 without running any layer.
    replay_model = ResumeRecorder()
    cached = stream.capture(replay_model, [case], block_size=2, checkpoint_dir=ckpt)
    assert replay_model.entered == []
    np.testing.assert_array_equal(cached.logits.view(np.uint32), baseline.logits.view(np.uint32))
    assert cached.decisions == baseline.decisions


def test_checkpoint_multi_preemption_property_across_all_stages(tmp_path):
    """Property check: interrupting at any combination of stages yields bit-identical output."""
    case = freeze.control_case()

    class DeepModel(freeze.TinyModel):
        visits = (0, 1, 0, 1)

    baseline = stream.capture(DeepModel(), [case], block_size=2)
    # Test repeated preemptions at embed, every layer ordinal, and project.
    schedules = (
        ["embed", "layer:0", "layer:2", "project"],
        ["layer:1", "layer:1", "layer:3"],
        ["embed", "layer:0", "layer:1", "layer:2", "layer:3", "project"],
    )
    for idx, kills in enumerate(schedules):
        ckpt = tmp_path / f"prop_{idx}"
        remaining = list(kills)

        class FlakyModel(DeepModel):
            def embedding(self, images):
                if remaining and remaining[0] == "embed":
                    remaining.pop(0)
                    raise KeyboardInterrupt("kill during embed")
                return super().embedding(images)

            @contextmanager
            def layer(self, index):
                tag = f"layer:{self._seen}"
                self._seen += 1
                if remaining and remaining[0] == tag:
                    remaining.pop(0)
                    def abort(*args):
                        raise KeyboardInterrupt(f"kill during {tag}")
                    yield abort
                    return
                with super().layer(index) as fwd:
                    yield fwd

            def project(self, selected):
                if remaining and remaining[0] == "project":
                    remaining.pop(0)
                    raise KeyboardInterrupt("kill during project")
                return super().project(selected)

        # Resume repeatedly until every scheduled kill has been survived.
        attempts = 0
        while True:
            attempts += 1
            assert attempts <= len(kills) + 2
            model = FlakyModel()
            state_file = ckpt / "state.json"
            model._seen = parse(state_file.read_bytes(), strict=True)["completed_visits"] if state_file.is_file() else 0
            try:
                result = stream.capture(model, [case], block_size=2, checkpoint_dir=ckpt)
                break
            except KeyboardInterrupt:
                continue

        assert not remaining
        assert not any(p.name.endswith(".tmp") for p in ckpt.iterdir())
        np.testing.assert_array_equal(result.logits.view(np.uint32), baseline.logits.view(np.uint32))
        assert result.decisions == baseline.decisions


def test_checkpointed_precision_pair_matches_uncheckpointed(tmp_path):
    case = freeze.control_case()
    expected = stream.precision_pair(freeze.TinyModel(), [case], block_size=2)
    actual = stream.precision_pair(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=tmp_path / "pair")
    np.testing.assert_array_equal(actual.native.logits.view(np.uint32), expected.native.logits.view(np.uint32))
    np.testing.assert_array_equal(actual.fp32.logits.view(np.uint32), expected.fp32.logits.view(np.uint32))
    assert actual.noise == expected.noise


@pytest.mark.parametrize("fault", [
    "corrupt_hidden", "truncate_hidden", "corrupt_routes", "corrupt_state",
    "slot_swap", "arm_mismatch", "case_mismatch", "fingerprint_mismatch",
    "corrupt_done_logits", "orphan_file", "symlink_dir",
])
def test_checkpoint_fault_injection_fails_closed(tmp_path, fault):
    case = freeze.control_case()
    ckpt = tmp_path / "ckpt"

    if fault == "symlink_dir":
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        with pytest.raises(ValueError, match="symlink"):
            stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=link)
        return

    if fault == "orphan_file":
        ckpt.mkdir(mode=0o700)
        os.chmod(ckpt, 0o700)
        (ckpt / "slot_0.f32").write_bytes(b"orphan")
        with pytest.raises(ValueError, match="unindexed"):
            stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=ckpt)
        return

    if fault == "corrupt_done_logits":
        stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=ckpt)
        raw = bytearray((ckpt / "logits.f32").read_bytes())
        raw[0] ^= 1
        (ckpt / "logits.f32").write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="digest"):
            stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=ckpt)
        return

    class StopAtLayer1(freeze.TinyModel):
        @contextmanager
        def layer(self, index):
            if index == 1:
                raise RuntimeError("stop after layer 0")
            with super().layer(index) as fwd:
                yield fwd

    with pytest.raises(RuntimeError, match="stop"):
        stream.capture(StopAtLayer1(), [case], block_size=2, checkpoint_dir=ckpt, model_fingerprint="fp_a")

    state_path = ckpt / "state.json"
    state = parse(state_path.read_bytes(), strict=True)
    hidden_path = ckpt / state["hidden_file"]
    routes_path = ckpt / state["routes_file"]

    if fault == "corrupt_hidden":
        data = bytearray(hidden_path.read_bytes())
        data[0] ^= 0xFF
        hidden_path.write_bytes(bytes(data))
    elif fault == "truncate_hidden":
        hidden_path.write_bytes(hidden_path.read_bytes()[:-4])
    elif fault == "corrupt_routes":
        routes_path.write_bytes(routes_path.read_bytes() + b" ")
    elif fault == "corrupt_state":
        raw = state_path.read_bytes()
        state_path.write_bytes(b'{"schema":1,' + raw[1:])
    elif fault == "slot_swap":
        state["slot"] = 1 - state["slot"]
        state_path.write_bytes(canonical(state))
    elif fault == "arm_mismatch":
        with pytest.raises(ValueError, match="identity"):
            stream.capture(freeze.TinyModel(), [case], arm="fp32", block_size=2, checkpoint_dir=ckpt,
                           model_fingerprint="fp_a")
        return
    elif fault == "case_mismatch":
        altered = replace(case, ids=(*case.ids[:-1], (case.ids[-1] + 1) % 11))
        with pytest.raises(ValueError, match="identity"):
            stream.capture(freeze.TinyModel(), [altered], block_size=2, checkpoint_dir=ckpt,
                           model_fingerprint="fp_a")
        return
    elif fault == "fingerprint_mismatch":
        with pytest.raises(ValueError, match="identity"):
            stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=ckpt,
                           model_fingerprint="fp_b")
        return

    with pytest.raises(ValueError):
        stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=ckpt, model_fingerprint="fp_a")


def test_spool_budget_adapts_to_layer_size():
    case = stream.Case("big", tuple(range(1001)), 993)
    small = checkpoint.estimate_spool_budget([case], width=8192, peak_layer_bytes=1 << 20, host_limit_bytes=1 << 30)
    assert small.single_spool_bytes == 1000 * 8192 * 4
    assert small.double_buffer_bytes == 2 * small.single_spool_bytes
    assert not small.requires_disk_spool and small.fits_host_limit

    tight = checkpoint.estimate_spool_budget(
        [case], width=8192, peak_layer_bytes=35 << 30, host_limit_bytes=48 << 30, resident_limit_bytes=16 << 20
    )
    assert tight.requires_disk_spool and tight.fits_host_limit and tight.recommended_block_size >= 1

    overflow = checkpoint.estimate_spool_budget([case], width=8192, peak_layer_bytes=50 << 30, host_limit_bytes=48 << 30)
    assert not overflow.fits_host_limit


# ---- Q11: Qwen4 encoder, M-RoPE axes, pinned loader & behavior prompts -------

def test_qwen4_encoder_encodes_pilot_corpus_and_mrope_axes(tmp_path):
    tok = SyntheticQwen4Tokenizer()
    enc = qwen4_encoder.Qwen4Encoder(tok, vision_unit=32)
    # Encode the 32-case disjoint pilot (covers all 6 categories, including 4K-64K long and 672x672 vision pairs).
    cases = [c for c in corpus.generate("qwen4", pilot=True, repo=None) if c["target_len"] in (None, 4096)]
    records, packed = corpus.encode_cases(cases, enc)
    assert len(records) == len(cases) and len(packed) % 4 == 0
    vis_cases = [r for r in records if r["category"] == "multimodal_vision"]
    assert vis_cases
    for rec in vis_cases:
        for start, stop in rec["expected_spans"]:
            assert stop - start == 441  # 672 / 32 = 21 -> 21 * 21 = 441 tokens
        assert len(rec["axes"]) == rec["ids_count"] - 1
        # Verify M-RoPE coordinates match ref/vision_ref.py mrope_positions.
        from ref import vision_ref
        part = list(struct.unpack_from(f"<{rec['ids_count']}I", packed, rec["ids_offset"] * 4))[:-1]
        grids = [(1, 42, 42) for _ in rec["image_specs"]]
        expected_axes = vision_ref.mrope_positions(part, grids, 248056).T.tolist()
        assert rec["axes"] == expected_axes

    # Stray image pad outside spans must fail closed.
    with pytest.raises(ValueError, match="stray"):
        qwen4_encoder.mrope_axes([1, 248056, 2], [], [], 248056)


def test_pinned_encoding_module_loader_and_tiktoken_hash(tmp_path):
    mod_file = tmp_path / "encoding_qwen4.py"
    marker = tmp_path / "executed.txt"
    mod_file.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
        "class Qwen4ChatEncoder:\n    pass\n"
    )
    good_sha = file_sha(mod_file)
    wrong_sha = ("0" if good_sha[0] != "0" else "1") + good_sha[1:]
    with pytest.raises(ValueError, match="SHA-256"):
        qwen4_encoder.load_pinned_encoding_module(mod_file, wrong_sha)
    assert not marker.exists()  # Must not execute unpinned code!
    loaded = qwen4_encoder.load_pinned_encoding_module(mod_file, good_sha)
    assert hasattr(loaded, "Qwen4ChatEncoder") and marker.exists()

    tik = tmp_path / "tiktoken.model"
    tokens = [b"a", b"bc", b"\x00\xff"]
    tik.write_text("\n".join(f"{base64.b64encode(b).decode()} {i}" for i, b in enumerate(tokens)) + "\n")
    h = hashlib.sha256()
    for b in tokens:
        h.update(struct.pack("<I", len(b)) + b)
    assert qwen4_encoder.tiktoken_vocabulary_sha256(tik) == h.hexdigest()

    tik.write_text(f"{base64.b64encode(b'a').decode()} 1\n")
    with pytest.raises(ValueError, match="non-contiguous"):
        qwen4_encoder.tiktoken_vocabulary_sha256(tik)


def test_build_behavior_prompts_passes_replay_validation():
    from types import SimpleNamespace

    pytest.importorskip("cryptography")
    from tools.qualification import kld_replay

    tok = SyntheticQwen4Tokenizer()
    records, raw, pins = qwen4_encoder.build_behavior_prompts(tok)
    assert len(records) == 24 and len(set(pins)) == 24
    assert all(r["ids_count"] == kld_behavior.VISIBLE_IDS for r in records[16:])
    bundle = SimpleNamespace(payload=lambda name: raw, vocab=qwen4_encoder.QWEN4_VOCAB_SIZE,
                             identity=dict(family="qwen4"))
    # Verify via kld_replay._prompts with monkeypatched lines reader.
    orig_lines = kld_replay.inputs.lines
    try:
        kld_replay.inputs.lines = lambda b, name, count=1024: records
        kld_replay._prompts(bundle, pins)
    finally:
        kld_replay.inputs.lines = orig_lines


# ---- Q10: Throttled weight fetch (<= 60 MB/s), HF staging & freeze roundtrip -

def test_throttled_weight_fetch_enforces_60mbps_and_sha256(tmp_path):
    rev = "a" * 40
    payload_a = b"shard-alpha-contents"
    payload_b = b"shard-beta-contents-longer"
    tree = [
        dict(type="file", path="config.json", size=len(payload_a), lfs=dict(oid=sha(payload_a))),
        dict(type="file", path="weights/part.safetensors", size=len(payload_b), lfs=dict(oid=sha(payload_b))),
    ]
    dest = tmp_path / "weights"

    # Rates above 60 MB/s (60,000,000 bytes/s) or non-positive must fail closed.
    for bad_rate in (0, -1, 60_000_001, 100_000_000, True):
        with pytest.raises(ValueError, match="60 MB/s"):
            freeze_real.plan_weight_fetch(tree, dest, repo="Qwen/Qwen4-35B-A3B", revision=rev,
                                          max_rate_bytes_per_sec=bad_rate)

    # Path traversal in tree entries must fail closed.
    with pytest.raises(ValueError, match="unsafe"):
        freeze_real.plan_weight_fetch([dict(type="file", path="../escape.bin", size=4)], dest,
                                      repo="Qwen/Qwen4-35B-A3B", revision=rev)

    plan = freeze_real.plan_weight_fetch(tree, dest, repo="Qwen/Qwen4-35B-A3B", revision=rev,
                                         min_free_bytes=1024)
    assert plan.rate_bytes_per_sec == 60_000_000
    for item in plan.items:
        idx = item.command.index("--limit-rate")
        assert int(item.command[idx + 1]) <= 60_000_000

    # Dry-run never invokes runner.
    called = []
    dry = freeze_real.fetch_source_weights(plan, dry_run=True, runner=lambda cmd: called.append(cmd))
    assert dry["dry_run"] is True and dry["executed"] is False and not called

    # Execute with injected runner and verify size + SHA-256 + reuse on second run.
    by_name = {"config.json.part": payload_a, "part.safetensors.part": payload_b}

    def fake_curl(cmd):
        called.append(cmd)
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(by_name[out_path.name])

    result = freeze_real.fetch_source_weights(
        plan, dry_run=False, runner=fake_curl, free_bytes_fn=lambda _: 10**9
    )
    assert result["downloaded"] == 2 and result["reused"] == 0 and len(called) == 2
    assert (dest / "config.json").read_bytes() == payload_a

    # Second run reuses verified files without downloading.
    called.clear()
    reused = freeze_real.fetch_source_weights(
        plan, dry_run=False, runner=fake_curl, free_bytes_fn=lambda _: 10**9
    )
    assert reused["downloaded"] == 0 and reused["reused"] == 2 and not called

    # Corrupt download fails closed and removes .part file.
    dest2 = tmp_path / "corrupt"
    plan2 = freeze_real.plan_weight_fetch(tree[:1], dest2, repo="Qwen/Qwen4-35B-A3B", revision=rev,
                                          min_free_bytes=1024)

    def corrupt_curl(cmd):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"X" * len(payload_a))

    with pytest.raises(ValueError, match="SHA-256"):
        freeze_real.fetch_source_weights(plan2, dry_run=False, runner=corrupt_curl, free_bytes_fn=lambda _: 10**9)
    assert not (dest2 / "config.json").exists() and not (dest2 / "config.json.part").exists()

    # Insufficient free disk space fails closed before calling curl.
    with pytest.raises(ValueError, match="disk space"):
        freeze_real.fetch_source_weights(plan2, dry_run=False, runner=corrupt_curl, free_bytes_fn=lambda _: 100)

    # CLI --arm fetch-plan dry-run and >60 MB/s rejection.
    tree_path = tmp_path / "tree.json"
    tree_path.write_text(json.dumps(tree))
    assert freeze_real.main([
        "--family", "qwen4", "--arm", "fetch-plan", "--tree-json", str(tree_path),
        "--dest", str(tmp_path / "cli_dst"), "--revision", rev, "--max-rate-mbps", "60",
    ]) == 0
    assert freeze_real.main([
        "--family", "qwen4", "--arm", "fetch-plan", "--tree-json", str(tree_path),
        "--dest", str(tmp_path / "cli_dst"), "--revision", rev, "--max-rate-mbps", "65",
    ]) == 1


def _mini_release_inputs(vocab=260):
    cases = corpus.generate("qwen4", repo=None)
    tokens, categories = [], []
    offset = 0
    for case in cases:
        length = case["target_len"] or 64
        ids = (np.arange(length + 8) % 250).astype("<u4")
        tokens.append(ids.tobytes())
        spans = [[i, i + 1] for i in range(len(case["image_specs"]))]
        axes = [[i, i, i] for i in range(length + 7)] if spans else None
        case.update(prefix_len=length, ids_offset=offset, ids_count=len(ids), expected_spans=spans, axes=axes)
        offset += len(ids)
        categories.extend([case["category"]] * 8)
    raw_ids = b"".join(tokens)

    # Synthetic 1024 x vocab logits covering syntax (H < 0.1), fork (H > 1.5), and router regimes.
    native_logits = np.zeros((1024, vocab), dtype=np.float32)
    native_logits[::2, 0] = 20.0  # low entropy -> syntax
    native_logits[1::2, :20] = 0.0  # uniform across 260 -> H = ln(260) > 5.5 -> fork
    fp32_logits = native_logits.copy()
    fp32_logits[:, 1] += np.float32(1e-3)

    keys = tuple(
        stream.Key(str(c["case_id"]), c["prefix_len"] + step, int(np.frombuffer(raw_ids, "<u4")[c["ids_offset"] + c["prefix_len"] + step]),
                   stream.position_digest(c["prefix_len"] + step, c["axes"]))
        for c in cases for step in range(8)
    )
    decisions = tuple(
        (stream.Route(tuple(range(8)), 7, 8, float((i % 8) / 10.0), visit=0),)
        for i in range(1024)
    )
    native = stream.Capture(keys, native_logits, decisions)
    fp32 = stream.Capture(keys, fp32_logits, decisions)
    noise = tuple(
        replace(stream.compare(a, b, ra, rb), repeatable=True)
        for a, b, ra, rb in zip(native_logits, fp32_logits, native.routes, fp32.routes, strict=True)
    )
    pair = stream.Pair(native, fp32, noise)

    # Behavior prompts (24 valid records)
    beh_records, beh_bytes = [], []
    beh_off = 0
    for i in range(24):
        if i < 16:
            ids = np.asarray([i + 1, 5, 6], dtype="<u4").tobytes()
        else:
            ids = np.asarray(kld_behavior.recall_ids(i - 16, lambda t: list(t.encode())), dtype="<u4").tobytes()
        count = len(ids) // 4
        beh_records.append(dict(
            index=i, ids_offset=beh_off, ids_count=count, prompt_sha256=sha(ids),
            cap=kld_behavior.TOKEN_CAPS[i // 8], stop_ids=[200], specials=[[2, "<2>"]],
        ))
        beh_bytes.append(ids)
        beh_off += count
    return cases, raw_ids, pair, beh_records, b"".join(beh_bytes)


def test_freeze_uses_fp32_router_boundaries_and_native_entropy():
    cases, raw_ids, pair, *_ = _mini_release_inputs()
    # BF16 ties at every row would select consecutive cases instead of the FP32 low gaps.
    tied = stream.Route(tuple(range(8)), 7, 9, 0.0, visit=0)
    native = replace(pair.native, decisions=((tied,),) * len(pair.native.keys))
    positions, _, summary, _ = freeze_real.build_positions_and_rows(
        cases, raw_ids, replace(pair, native=native), "qwen4"
    )

    assert len(summary) == 6
    for stats in summary.values():
        router = stats["router"]
        assert router["rows"] == (stats["rows"] + 9) // 10
        assert router["rows"] >= 8 and router["clusters"] >= 3
    logp = kld_metrics.log_softmax(native.logits)
    entropy = -np.sum(np.exp(logp) * logp, axis=1)
    for i, (row, boundary) in enumerate(zip(positions, pair.fp32.boundaries, strict=True)):
        assert row["route_gap"] == boundary.gap
        assert row["route_ids"] == [boundary.kth_id, boundary.next_id]
        assert row["route_visit"] == boundary.visit and row["route_k"] == boundary.k
        assert row["H_nats"] == pytest.approx(entropy[i], abs=1e-14)
        assert row["regime_bits"] & 3 == (1 if i % 2 == 0 else 2)
        if row["regime_bits"] & 4:
            assert i % 8 == 0


@pytest.mark.parametrize("family,mean", [("qwen4", 0.160), ("nemochonk", 0.080), ("glm5next", 0.125)])
def test_freeze_v1_policy_defaults(family, mean):
    manifest = dict(family=family, source=dict(upstream_commit="1" * 40), pack_sha256="2" * 64,
                    trunk=None, kv_profile="pool-bf16.kv-fp16", tower="3" * 64, corpus_id="4" * 64)
    entry = freeze_real.build_lock_entry(
        dataset_id="sample-user/crucible-reference", hf_commit="5" * 40,
        manifest=manifest, manifest_bytes=canonical(manifest), calibration_sha256="6" * 64,
        exclusion_key_hex="7" * 64, producer_key_hex="8" * 64,
    )
    policy = entry["policy"]
    assert entry["protocol_version"] == policy["identity"]["protocol_version"] == "1"
    assert policy == dict(identity=policy["identity"], sealed=True, mean=mean, top1=0.85, top5=0.95, delta=0.006)


def test_freeze_manifest_roundtrip_unverified_calibration_and_hf_staging(tmp_path, monkeypatch):
    vocab = 260
    monkeypatch.setitem(kld_manifest.VOCAB, "qwen4", vocab)
    monkeypatch.setitem(kld_manifest.TEXT_RANKS, "qwen4", range(2))
    cases, raw_ids, pair, beh_records, beh_bytes = _mini_release_inputs(vocab)
    source = dict(
        upstream="Qwen/Qwen4-35B-A3B",
        upstream_commit="1" * 40,
        code_commit="4" * 40,
        weights={"model.safetensors": "7" * 64},
        licenses=["Apache-2.0"],
        config_sha256="8" * 64,
        tokenizer_sha256="8" * 64,
        template_sha256="8" * 64,
        processor_sha256="8" * 64,
        environment_sha256="8" * 64,
        vocabulary_sha256="8" * 64,
    )
    cid_placeholder = sha(b"".join(bytes.fromhex(sha(x)) for x in (
        b"".join(canonical(c) + b"\n" for c in cases), raw_ids
    )))
    unverified_excl = freeze_real.build_exclusion_metadata(
        cases, raw_ids, corpus_id=cid_placeholder, tokenizer_sha256="8" * 64, pack_sha256="2" * 64
    )
    assert unverified_excl["status"] == freeze_real.UNVERIFIED

    def stub_faults(*, corpus_id, producer_sha256, reference_sha256, reference_bytes):
        reasons = dict(scale="scale changed the logit distribution", expert="selected expert changed",
                       position="position ID changed", image_span="image span missing",
                       byte="reference SHA-256 mismatch")
        return dict(
            schema=1, implementation="upstream", family="qwen4", corpus_id=corpus_id,
            source_sha256=sha(canonical(source)), producer_sha256=producer_sha256,
            reference_sha256=reference_sha256,
            failures={k: dict(observed=v, mutant_sha256=sha(k.encode())) for k, v in reasons.items()},
            signature="0" * 128,
        )

    bundle_dir = tmp_path / "bundle"
    packaged = freeze_real.package_bundle(
        bundle_dir,
        family="qwen4",
        vocab=vocab,
        source=source,
        case_records=cases,
        ids_bytes=raw_ids,
        behavior_records=beh_records,
        behavior_bytes=beh_bytes,
        pair=pair,
        build_sha256="9" * 64,
        pack_sha256="2" * 64,
        tower="3" * 64,
        kv_profile="pool-bf16.kv-fp16",
        exclusion_receipt=unverified_excl,
        faults_builder=stub_faults,
    )
    assert packaged["anchor_count"] == 96
    assert packaged["calibration_status"] == freeze_real.UNVERIFIED
    assert len(packaged["regime_summary"]) == 6
    for cat, stats in packaged["regime_summary"].items():
        assert stats["syntax"]["rows"] > 0 and stats["fork"]["rows"] > 0 and stats["router"]["rows"] > 0

    # Lock outside bundle validates structural manifest & compact layout.
    lock_path = tmp_path / "reference.lock.json"
    entry = freeze_real.build_lock_entry(
        dataset_id="sample-user/crucible-reference",
        hf_commit="4" * 40,
        manifest=packaged["manifest"],
        manifest_bytes=packaged["manifest_bytes"],
        calibration_sha256="6" * 64,
        exclusion_key_hex="5" * 64,
        producer_key_hex="7" * 64,
    )
    with pytest.raises(ValueError, match="outside"):
        freeze_real.write_lock(bundle_dir / "reference.lock.json", [entry], bundle_root=bundle_dir)
    freeze_real.write_lock(lock_path, [entry], bundle_root=bundle_dir)

    loaded = kld_manifest.load(bundle_dir, lock_path, "qwen4", "compact_audit")
    assert loaded.vocab == vocab and loaded.manifest["corpus_id"] == packaged["corpus_id"]

    # Stage dry-run HF release in separate directory (never modifies bundle_dir, never uploads).
    stage_dir = tmp_path / "hf_stage"
    staged = freeze_real.stage_hf_release(
        bundle_dir,
        lock_path,
        stage_dir,
        dataset_id="sample-user/crucible-reference",
        manifest=packaged["manifest"],
        manifest_sha256=packaged["manifest_sha256"],
        calibration_status=freeze_real.UNVERIFIED,
        calibration_sha256=None,
        regime_summary=packaged["regime_summary"],
    )
    assert staged["dry_run"] is True and staged["upload_executed"] is False and staged["release_eligible"] is False
    assert not (stage_dir / "dataset/full/reference.kld").exists()
    card = (stage_dir / "dataset/README.md").read_text()
    assert "UNVERIFIED_CALIBRATION" in card and "6 Categories x 3 Regimes" in card
    assert not (bundle_dir / "README.md").exists()  # Verified bundle stays clean!

    # Tampering a compact anchor byte fails closed on manifest load.
    anchors_path = bundle_dir / "compact/anchors.f32"
    raw_anchors = bytearray(anchors_path.read_bytes())
    raw_anchors[0] ^= 1
    anchors_path.write_bytes(bytes(raw_anchors))
    with pytest.raises(ValueError, match="digest"):
        kld_manifest.load(bundle_dir, lock_path, "qwen4", "compact_audit")


def test_freeze_verified_ed25519_compact_replay_and_d3_fail_closed(tmp_path, monkeypatch):
    ed25519 = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    from tools.qualification import kld_replay
    vocab = 260
    monkeypatch.setitem(kld_manifest.VOCAB, "qwen4", vocab)
    monkeypatch.setitem(kld_manifest.TEXT_RANKS, "qwen4", range(2))
    cases, raw_ids, pair, beh_records, beh_bytes = _mini_release_inputs(vocab)
    source = dict(
        upstream="Qwen/Qwen4-35B-A3B",
        upstream_commit="1" * 40,
        code_commit="4" * 40,
        weights={"model.safetensors": "7" * 64},
        licenses=["Apache-2.0"],
        config_sha256="8" * 64,
        tokenizer_sha256="8" * 64,
        template_sha256="8" * 64,
        processor_sha256="8" * 64,
        environment_sha256="8" * 64,
        vocabulary_sha256="8" * 64,
    )

    # Disjoint calibration inventory (IDs in 250..259 never overlap corpus IDs in 0..249).
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    cal_lines = [canonical(dict(ids=[250 + (i + j) % 9 for j in range(40)], text=f"cal record number {i}", images=[]))
                 for i in range(4)]
    cal_data = b"\n".join(cal_lines) + b"\n"
    (cal_dir / "cal.jsonl").write_bytes(cal_data)
    cal_lock = cal_dir / "calibration.lock.json"
    cal_lock.write_bytes(canonical(dict(
        schema=1, tokenizer_sha256="8" * 64, pack_sha256="2" * 64,
        sources=[dict(path="cal.jsonl", sha256=sha(cal_data), records=4)],
    )))

    excl_key = ed25519.Ed25519PrivateKey.generate()
    prod_key = ed25519.Ed25519PrivateKey.generate()
    cid = sha(b"".join(bytes.fromhex(sha(x)) for x in (
        b"".join(canonical(c) + b"\n" for c in cases), raw_ids
    )))
    excl_receipt = freeze_real.build_exclusion_metadata(
        cases, raw_ids, corpus_id=cid, tokenizer_sha256="8" * 64, pack_sha256="2" * 64,
        calibration_index=cal_lock, exclusion_signer=excl_key,
    )
    assert excl_receipt["status"] == "verified"

    def sign_faults(*, corpus_id, producer_sha256, reference_sha256, reference_bytes):
        reasons = dict(scale="scale changed the logit distribution", expert="selected expert changed",
                       position="position ID changed", image_span="image span missing",
                       byte="reference SHA-256 mismatch")
        body = dict(
            schema=1, implementation="upstream", family="qwen4", corpus_id=corpus_id,
            source_sha256=sha(canonical(source)), producer_sha256=producer_sha256,
            reference_sha256=reference_sha256,
            failures={k: dict(observed=v, mutant_sha256=sha(k.encode())) for k, v in reasons.items()},
        )
        return dict(body, signature=prod_key.sign(canonical(body)).hex())

    bundle_dir = tmp_path / "verified_bundle"
    packaged = freeze_real.package_bundle(
        bundle_dir,
        family="qwen4",
        vocab=vocab,
        source=source,
        case_records=cases,
        ids_bytes=raw_ids,
        behavior_records=beh_records,
        behavior_bytes=beh_bytes,
        pair=pair,
        build_sha256="9" * 64,
        pack_sha256="2" * 64,
        tower="3" * 64,
        kv_profile="pool-bf16.kv-fp16",
        exclusion_receipt=excl_receipt,
        faults_builder=sign_faults,
    )
    lock_path = tmp_path / "verified.lock.json"
    entry = freeze_real.build_lock_entry(
        dataset_id="sample-user/crucible-reference",
        hf_commit="4" * 40,
        manifest=packaged["manifest"],
        manifest_bytes=packaged["manifest_bytes"],
        calibration_sha256=excl_receipt["calibration_sha256"],
        exclusion_key_hex=excl_key.public_key().public_bytes_raw().hex(),
        producer_key_hex=prod_key.public_key().public_bytes_raw().hex(),
    )
    freeze_real.write_lock(lock_path, [entry], bundle_root=bundle_dir)

    # Full end-to-end verification via kld_manifest.load + kld_replay.verify (compact_audit)!
    bundle_obj = kld_manifest.load(bundle_dir, lock_path, "qwen4", "compact_audit")
    verified = kld_replay.verify(bundle_obj, "compact_audit")
    assert verified["passed"] is True and verified["anchors"] == 96 and verified["rows"] == 1024

    # Verified Ed25519 bundle stages cleanly with derived calibration_status="verified" and release_eligible=True.
    staged_ok = freeze_real.stage_hf_release(
        bundle_dir, lock_path, tmp_path / "stage_verified",
        dataset_id="sample-user/crucible-reference",
        regime_summary=packaged["regime_summary"],
    )
    assert staged_ok["calibration_status"] == "verified"
    assert staged_ok["calibration_sha256"] == excl_receipt["calibration_sha256"]
    assert staged_ok["release_eligible"] is True and staged_ok["dry_run"] is True

    # Verify UNVERIFIED_CALIBRATION fails closed under kld_replay.verify (owner D3).
    unverified_dir = tmp_path / "unverified_bundle"
    unverified_excl = freeze_real.build_exclusion_metadata(
        cases, raw_ids, corpus_id=cid, tokenizer_sha256="8" * 64, pack_sha256="2" * 64
    )
    unv_pkg = freeze_real.package_bundle(
        unverified_dir,
        family="qwen4",
        vocab=vocab,
        source=source,
        case_records=cases,
        ids_bytes=raw_ids,
        behavior_records=beh_records,
        behavior_bytes=beh_bytes,
        pair=pair,
        build_sha256="9" * 64,
        pack_sha256="2" * 64,
        tower="3" * 64,
        kv_profile="pool-bf16.kv-fp16",
        exclusion_receipt=unverified_excl,
        faults_builder=sign_faults,
    )
    unv_lock = tmp_path / "unverified.lock.json"
    unv_entry = freeze_real.build_lock_entry(
        dataset_id="sample-user/crucible-reference",
        hf_commit="4" * 40,
        manifest=unv_pkg["manifest"],
        manifest_bytes=unv_pkg["manifest_bytes"],
        calibration_sha256="6" * 64,
        exclusion_key_hex=excl_key.public_key().public_bytes_raw().hex(),
        producer_key_hex=prod_key.public_key().public_bytes_raw().hex(),
    )
    freeze_real.write_lock(unv_lock, [unv_entry], bundle_root=unverified_dir)
    unv_bundle = kld_manifest.load(unverified_dir, unv_lock, "qwen4", "compact_audit")
    with pytest.raises(ValueError):
        kld_replay.verify(unv_bundle, "compact_audit")


# ---- Synthetic CPU PyTorch + Transformers 5.26.0 Tests (Q7, Q8, Q9, Q10) -----

def _multimodal_torch_snapshot(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    safe = pytest.importorskip("safetensors.torch")
    m = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    c = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")

    for name in tuple(os.environ):
        if name.startswith("CRUCIBLE_"):
            monkeypatch.delenv(name)

    text_cfg = c.Qwen4MoeTextConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=4, hc_count=2, hc_lowrank=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, indexer_n_heads=4,
        indexer_head_dim=8, indexer_budget=16, indexer_compress_ratio=4,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=8,
        eos_token_id=31, ple_layer_ids=[2], heads_per_ngram=2, ngram_vocab_size_base=47, split_ngram_parts=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[2, 1, 1]),
    )
    vis_cfg = c.Qwen4MoeVisionConfig(
        depth=2, hidden_size=16, intermediate_size=32, num_heads=4, in_channels=3,
        patch_size=4, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=16,
        num_position_embeddings=16,
    )
    text_cfg._attn_implementation = text_cfg._experts_implementation = "eager"
    vis_cfg._attn_implementation = "eager"

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        text_model = m.Qwen4MoeTextModel(text_cfg).eval().bfloat16()
        text_model.rotary_emb = m.Qwen4MoeTextRotaryEmbedding(text_cfg).eval()
        vis_model = m.Qwen4MoeVisionModel(vis_cfg).eval().bfloat16()
        vis_model.rotary_emb = m.Qwen4MoeVisionRotaryEmbedding(vis_cfg).eval()
        tensors = {"model.language_model." + k: t for k, t in text_model.state_dict().items()}
        tensors.update({"model.visual." + k: t for k, t in vis_model.state_dict().items()})
        tensors["lm_head.weight"] = torch.randn(32, 16).bfloat16()

    ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    for idx, shard in enumerate(tensors.pop(ple_prefix + "weight").chunk(2)):
        tensors[f"{ple_prefix}shard_{idx}.weight"] = shard.clone()

    snap = tmp_path / "snapshot"
    snap.mkdir()
    safe.save_file(tensors, snap / "model.safetensors")
    (snap / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map=dict.fromkeys(tensors, "model.safetensors")))
    )
    full_cfg = dict(
        model_type="qwen4_moe",
        image_token_id=29,
        language_model_only=False,
        text_config=text_cfg.to_dict(),
        vision_config=vis_cfg.to_dict(),
    )
    (snap / "config.json").write_text(json.dumps(full_cfg))
    (snap / "preprocessor_config.json").write_text(
        json.dumps(dict(
            do_rescale=True, rescale_factor=1.0 / 255.0, do_normalize=True,
            image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
            patch_size=4, merge_size=2, temporal_patch_size=2,
        ))
    )
    return snap, text_model, vis_model, c.Qwen4MoeConfig(**full_cfg)


def test_torch_qwen4_q7_upstream_vision_tower_and_mrope_parity(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    m = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    snap, text_model, vis_model, full_cfg = _multimodal_torch_snapshot(tmp_path, monkeypatch)

    adapter = qwen4.Qwen4.from_snapshot(snap, device="cpu")
    assert adapter.vision_cfg is not None and adapter.image_token_id == 29
    tower_digest = adapter.store.tower_digest()
    assert isinstance(tower_digest, str) and len(tower_digest) == 64

    # 32x32 RGB image -> patch=4, merge=2 -> 8x8 patches -> 4x4 = 16 merged tokens.
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8).tobytes()
    # Build sequence: 2 text tokens + 16 image tokens + 3 text tokens + 8 labels.
    prefix_ids = (1, 2) + (29,) * 16 + (3, 4, 5)
    label_ids = (6, 7, 8, 9, 10, 11, 12, 13)
    all_ids = prefix_ids + label_ids
    span = stream.Span(2, 18, rgb)
    axes = qwen4.mrope_axes(all_ids[:-1], [(2, 18)], [(4, 4)], image_token_id=29)

    # Verify M-RoPE axes match upstream Qwen4MoeModel.get_rope_index bit-for-bit.
    with torch.device("meta"):
        mm_model = m.Qwen4MoeModel(full_cfg)
    mm_types = torch.tensor([[1 if t == 29 else 0 for t in all_ids[:-1]]], dtype=torch.int32)
    upstream_pos, _ = mm_model.get_rope_index(
        torch.tensor([list(all_ids[:-1])], dtype=torch.long),
        mm_types,
        image_grid_thw=torch.tensor([[1, 8, 8]], dtype=torch.long),
    )
    assert upstream_pos[:, 0, :].T.tolist() == [list(xyz) for xyz in axes]

    case = stream.Case("vision-real", all_ids, len(prefix_ids), images=(span,), axes=axes)

    for arm in ("native", "fp32"):
        actual = stream.capture(adapter, [case], arm=arm)
        assert actual.logits.shape == (8, 32) and np.isfinite(actual.logits).all()

        # Compare embedded visual patches directly against upstream Qwen4MoeVisionModel.
        patches_np, grid = qwen4.patchify_rgb(rgb, patch_size=4, spatial_merge_size=2, temporal_patch_size=2)
        dtype = torch.bfloat16 if arm == "native" else torch.float32
        vm_ref = vis_model.bfloat16() if arm == "native" else vis_model.float()
        vm_ref.rotary_emb = m.Qwen4MoeVisionRotaryEmbedding(full_cfg.vision_config).eval()
        with torch.inference_mode():
            expected_vis = vm_ref(
                torch.tensor(patches_np, dtype=dtype),
                torch.tensor([list(grid)], dtype=torch.long),
            ).pooler_output
        with adapter.execution(arm):
            emb_fn = adapter.embedding((span,))
            embedded = emb_fn(stream.Block(0, all_ids[:-1], axes, 8))
        np.testing.assert_array_equal(
            embedded[2:18, :16],
            expected_vis.float().numpy(),
        )

    # Corrupt preprocessor_config.json (incompatible patch_size) must fail closed.
    (snap / "preprocessor_config.json").write_text(json.dumps(dict(patch_size=8, merge_size=2)))
    with pytest.raises(ValueError, match="patch_size"):
        qwen4.Qwen4.from_snapshot(snap, device="cpu")

    # Restore valid preprocessor and verify multi-image spans + vision_k6.safetensors tower override.
    (snap / "preprocessor_config.json").write_text(json.dumps(dict(
        do_rescale=True, rescale_factor=1.0 / 255.0, do_normalize=True,
        image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
        patch_size=4, merge_size=2, temporal_patch_size=2,
    )))
    adapter2 = qwen4.Qwen4.from_snapshot(snap, device="cpu")
    rgb2 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8).tobytes()
    two_prefix = (1,) + (29,) * 16 + (2,) + (29,) * 16 + (3,)
    two_all = two_prefix + (4, 5, 6, 7, 8, 9, 10, 11)
    two_axes = qwen4.mrope_axes(two_all[:-1], [(1, 17), (18, 34)], [(4, 4), (4, 4)], image_token_id=29)
    two_case = stream.Case("two-images", two_all, len(two_prefix),
                           images=(stream.Span(1, 17, rgb), stream.Span(18, 34, rgb2)), axes=two_axes)
    two_out = stream.capture(adapter2, [two_case], arm="native")
    assert two_out.logits.shape == (8, 32) and np.isfinite(two_out.logits).all()

    safe = pytest.importorskip("safetensors.torch")
    override_tensors = {"model.visual.override.weight": torch.ones(4, dtype=torch.bfloat16)}
    safe.save_file(override_tensors, snap / "vision_k6.safetensors")
    override_digest = adapter2.store.tower_digest()
    assert override_digest != tower_digest and len(override_digest) == 64


@pytest.mark.parametrize("arm", ["native", "fp32"])
def test_torch_qwen4_q8_resumable_layer_streaming_and_fault_injection(tmp_path, monkeypatch, arm):
    pytest.importorskip("torch")
    snap, *_ = _multimodal_torch_snapshot(tmp_path, monkeypatch)
    adapter = qwen4.Qwen4.from_snapshot(snap, device="cpu")
    cases = (
        stream.Case("seq0", tuple(i % 28 for i in range(20)), 12),
        stream.Case("seq1", tuple((27 - i) % 28 for i in range(20)), 12),
    )
    baseline = adapter.capture(cases, arm=arm)
    ckpt = tmp_path / f"ckpt_{arm}"

    # Simulate preemption mid-layer 2 (after layers 0 and 1 have committed).
    visited: list[int] = []
    orig_layer = adapter.layer

    @contextmanager
    def interrupt_at_2(index):
        visited.append(index)
        if index == 2:
            def boom(*args):
                raise KeyboardInterrupt("lease preempted mid-layer 2")
            yield boom
            return
        with orig_layer(index) as fwd:
            yield fwd

    monkeypatch.setattr(adapter, "layer", interrupt_at_2)
    with pytest.raises(KeyboardInterrupt, match="preempted"):
        adapter.capture(cases, arm=arm, checkpoint_dir=ckpt)
    assert visited == [0, 1, 2]

    # Resume with clean adapter: layers 0 and 1 must NOT re-run; logits must be bit-identical!
    visited.clear()
    monkeypatch.setattr(adapter, "layer", orig_layer)

    @contextmanager
    def record_layers(index):
        visited.append(index)
        with orig_layer(index) as fwd:
            yield fwd

    monkeypatch.setattr(adapter, "layer", record_layers)
    resumed = adapter.capture(cases, arm=arm, checkpoint_dir=ckpt)
    assert visited == [2, 3]
    np.testing.assert_array_equal(resumed.logits.view(np.uint32), baseline.logits.view(np.uint32))
    assert resumed.decisions == baseline.decisions

    # Fault injection: corrupt 1 byte in model.safetensors -> resume MUST fail closed!
    ckpt_shard = tmp_path / f"ckpt_shard_{arm}"
    monkeypatch.setattr(adapter, "layer", interrupt_at_2)
    with pytest.raises(KeyboardInterrupt):
        adapter.capture(cases, arm=arm, checkpoint_dir=ckpt_shard)
    monkeypatch.setattr(adapter, "layer", orig_layer)

    shard_path = snap / "model.safetensors"
    corrupt = bytearray(shard_path.read_bytes())
    corrupt[-1] ^= 1
    shard_path.write_bytes(bytes(corrupt))
    with pytest.raises(ValueError, match="identity"):
        adapter.capture(cases, arm=arm, checkpoint_dir=ckpt_shard)


def test_torch_qwen4_q9_memory_budget_and_cli(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    snap, *_ = _multimodal_torch_snapshot(tmp_path, monkeypatch)
    adapter = qwen4.Qwen4.from_snapshot(snap, device="cpu")
    case = stream.Case("b0", tuple(i % 28 for i in range(24)), 16)

    native_budget = adapter.memory_budget([case], arm="native")
    fp32_budget = adapter.memory_budget([case], arm="fp32")
    assert native_budget.total_snapshot_bytes > 0
    assert fp32_budget.peak_layer_bytes > native_budget.peak_layer_bytes > 0
    assert fp32_budget.vision_tower_bytes == 2 * native_budget.vision_tower_bytes > 0
    assert native_budget.spool.single_spool_bytes == 23 * adapter.width * 4
    assert native_budget.spool.fits_host_limit is True

    # Exercise CLI --arm budget and --arm native --resume on a miniature encoded corpus.
    corpus_dir = tmp_path / "mini_corpus"
    corpus_dir.mkdir()
    ids_u32 = np.asarray(case.ids, dtype="<u4").tobytes()
    (corpus_dir / "ids.u32").write_bytes(ids_u32)
    rec = dict(
        case_id=0, family="qwen4", category="prose_factual", cluster_id="c0", source_id="c0",
        source_sha256="1" * 64, license="synthetic", generator=corpus.GENERATOR, seed=20261227,
        split="pilot", messages=[dict(role="user", content="hi")], tools=[], image_specs=[],
        render_options=dict(frame="native", preserve_reasoning=True, thinking=False),
        fixture=dict(kind="equipment"), continuation="answer", quick=False, target_len=None,
        expected_spans=[], axes=None, ids_offset=0, ids_count=len(case.ids), prefix_len=case.prefix_len,
    )
    (corpus_dir / "cases.jsonl").write_bytes(canonical(rec) + b"\n")

    assert freeze_real.main(["--family", "qwen4", "--arm", "budget", "--snapshot", str(snap),
                             "--corpus", str(corpus_dir)]) == 0
    budget_out = json.loads(capsys.readouterr().out)
    assert budget_out["fp32"]["peak_layer_bytes"] > budget_out["native"]["peak_layer_bytes"]

    resume_dir = tmp_path / "cli_resume"
    assert freeze_real.main(["--family", "qwen4", "--arm", "native", "--snapshot", str(snap),
                             "--corpus", str(corpus_dir), "--resume", str(resume_dir)]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["rows"] == 8 and len(run_out["logits_sha256"]) == 64


def test_torch_qwen4_q10_real_upstream_fault_controls(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    snap, *_ = _multimodal_torch_snapshot(tmp_path, monkeypatch)
    adapter = qwen4.Qwen4.from_snapshot(snap, device="cpu")

    rng = np.random.default_rng(19)
    rgb = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8).tobytes()
    prefix_ids = (1, 2) + (29,) * 16 + (3, 4, 5)
    all_ids = prefix_ids + (6, 7, 8, 9, 10, 11, 12, 13)
    axes = qwen4.mrope_axes(all_ids[:-1], [(2, 18)], [(4, 4)], image_token_id=29)
    vis_case = stream.Case("vis", all_ids, len(prefix_ids), images=(stream.Span(2, 18, rgb),), axes=axes)
    text_case = stream.Case("txt", tuple(i % 28 for i in range(20)), 12)

    source = dict(upstream="Qwen/Qwen4-35B-A3B", upstream_commit="1" * 40)
    ref_bytes = b"KLDGT001-reference-payload-bytes"
    receipt = freeze_real.run_upstream_fault_controls(
        adapter,
        text_case,
        ref_bytes,
        family="qwen4",
        source=source,
        corpus_id="a" * 64,
        producer_sha256="b" * 64,
        reference_sha256=sha(ref_bytes),
        image_sentinel_case=vis_case,
    )
    assert receipt["implementation"] == "upstream" and receipt["family"] == "qwen4"
    expected_reasons = dict(
        scale="scale changed the logit distribution",
        expert="selected expert changed",
        position="position ID changed",
        image_span="image span missing",
        byte="reference SHA-256 mismatch",
    )
    assert set(receipt["failures"]) == set(expected_reasons)
    digests = {item["mutant_sha256"] for item in receipt["failures"].values()}
    assert len(digests) == 5 and sha(ref_bytes) not in digests
    for name, expected in expected_reasons.items():
        assert receipt["failures"][name]["observed"] == expected


# ---- R1 Review Regression Tests (H1-H4, M1-M5, L1-L4) -----------------------

def test_r1_h2_build_positions_rejects_mismatched_keys_and_noise():
    cases, raw_ids, pair, *_ = _mini_release_inputs(260)
    # Wrong case_id in pair.native.keys must fail closed.
    bad_keys = (replace(pair.native.keys[0], case_id="WRONG_CASE"), *pair.native.keys[1:])
    bad_pair = replace(
        pair,
        native=replace(pair.native, keys=bad_keys),
        fp32=replace(pair.fp32, keys=bad_keys),
    )
    with pytest.raises(ValueError, match="key|alignment|mismatch"):
        freeze_real.build_positions_and_rows(cases, raw_ids, bad_pair, "qwen4")

    # Reversed logits with stale noise metrics must fail closed.
    reversed_logits = pair.native.logits[::-1].copy()
    stale_noise_pair = replace(pair, native=replace(pair.native, logits=reversed_logits))
    with pytest.raises(ValueError, match="noise|mismatch"):
        freeze_real.build_positions_and_rows(cases, raw_ids, stale_noise_pair, "qwen4")


def test_r1_h3_stage_hf_release_verifies_bundle_and_derives_calibration(tmp_path, monkeypatch):
    vocab = 260
    monkeypatch.setitem(kld_manifest.VOCAB, "qwen4", vocab)
    monkeypatch.setitem(kld_manifest.TEXT_RANKS, "qwen4", range(2))
    cases, raw_ids, pair, beh_records, beh_bytes = _mini_release_inputs(vocab)
    source = dict(
        upstream="Qwen/Qwen4-35B-A3B", upstream_commit="1" * 40, code_commit="4" * 40,
        weights={"model.safetensors": "7" * 64}, licenses=["Apache-2.0"],
        config_sha256="8" * 64, tokenizer_sha256="8" * 64, template_sha256="8" * 64,
        processor_sha256="8" * 64, environment_sha256="8" * 64, vocabulary_sha256="8" * 64,
    )
    cid = sha(b"".join(bytes.fromhex(sha(x)) for x in (
        b"".join(canonical(c) + b"\n" for c in cases), raw_ids
    )))
    unv_excl = freeze_real.build_exclusion_metadata(
        cases, raw_ids, corpus_id=cid, tokenizer_sha256="8" * 64, pack_sha256="2" * 64
    )

    def stub_faults(*, corpus_id, producer_sha256, reference_sha256, reference_path=None):
        reasons = dict(scale="scale changed the logit distribution", expert="selected expert changed",
                       position="position ID changed", image_span="image span missing",
                       byte="reference SHA-256 mismatch")
        return dict(
            schema=1, implementation="upstream", family="qwen4", corpus_id=corpus_id,
            source_sha256=sha(canonical(source)), producer_sha256=producer_sha256,
            reference_sha256=reference_sha256,
            failures={k: dict(observed=v, mutant_sha256=sha(k.encode())) for k, v in reasons.items()},
            signature="0" * 128,
        )

    bundle_dir = tmp_path / "bundle"
    pkg = freeze_real.package_bundle(
        bundle_dir, family="qwen4", vocab=vocab, source=source, case_records=cases,
        ids_bytes=raw_ids, behavior_records=beh_records, behavior_bytes=beh_bytes,
        pair=pair, build_sha256="9" * 64, pack_sha256="2" * 64, tower="3" * 64,
        kv_profile="pool-bf16.kv-fp16", exclusion_receipt=unv_excl, faults_builder=stub_faults,
    )
    lock_path = tmp_path / "reference.lock.json"
    entry = freeze_real.build_lock_entry(
        dataset_id="sample-user/crucible-reference", hf_commit="4" * 40,
        manifest=pkg["manifest"], manifest_bytes=pkg["manifest_bytes"],
        calibration_sha256="6" * 64, exclusion_key_hex="5" * 64, producer_key_hex="7" * 64,
    )
    freeze_real.write_lock(lock_path, [entry], bundle_root=bundle_dir)

    # Caller cannot spoof calibration_status="verified" on an UNVERIFIED_CALIBRATION bundle.
    with pytest.raises(ValueError, match="calibration"):
        freeze_real.stage_hf_release(
            bundle_dir, lock_path, tmp_path / "stage_spoof",
            dataset_id="sample-user/crucible-reference", manifest=pkg["manifest"],
            manifest_sha256=pkg["manifest_sha256"], calibration_status="verified",
            calibration_sha256="6" * 64, regime_summary=pkg["regime_summary"],
        )

    # XOR-corrupting compact/anchors.f32 must fail closed during stage_hf_release.
    anchors = bundle_dir / "compact/anchors.f32"
    raw = bytearray(anchors.read_bytes())
    raw[0] ^= 0xFF
    anchors.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="digest"):
        freeze_real.stage_hf_release(
            bundle_dir, lock_path, tmp_path / "stage_corrupt",
            dataset_id="sample-user/crucible-reference", manifest=pkg["manifest"],
            manifest_sha256=pkg["manifest_sha256"], calibration_status=freeze_real.UNVERIFIED,
            calibration_sha256=None, regime_summary=pkg["regime_summary"],
        )


def test_r1_m1_initial_embed_crash_recovery_without_bricking_resume(tmp_path, monkeypatch):
    case = freeze.control_case()
    baseline = stream.capture(freeze.TinyModel(), [case], block_size=2)
    ckpt = tmp_path / "embed_crash"

    orig_atomic = checkpoint._atomic_write_bytes

    def crash_on_state(root, name, data):
        if name == "state.json":
            raise KeyboardInterrupt("simulated kill before state.json commit")
        return orig_atomic(root, name, data)

    monkeypatch.setattr(checkpoint, "_atomic_write_bytes", crash_on_state)
    with pytest.raises(KeyboardInterrupt, match="state.json"):
        stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=ckpt)
    assert not (ckpt / "state.json").exists()

    # Recovery must succeed cleanly and produce bit-identical logits.
    monkeypatch.setattr(checkpoint, "_atomic_write_bytes", orig_atomic)
    recovered = stream.capture(freeze.TinyModel(), [case], block_size=2, checkpoint_dir=ckpt)
    np.testing.assert_array_equal(recovered.logits.view(np.uint32), baseline.logits.view(np.uint32))


def test_r1_m3_git_blob_sha1_verification_and_complete_part_no_416(tmp_path):
    rev = "a" * 40
    cfg_bytes = b'{"model_type":"qwen4_moe"}\n'
    git_oid = hashlib.sha1(f"blob {len(cfg_bytes)}\0".encode() + cfg_bytes).hexdigest()
    tree = [dict(type="file", path="config.json", size=len(cfg_bytes), oid=git_oid)]
    dest = tmp_path / "weights"

    plan = freeze_real.plan_weight_fetch(
        tree, dest, repo="Qwen/Qwen4-35B-A3B", revision=rev, min_free_bytes=1024
    )
    assert plan.items[0].git_blob_sha1 == git_oid

    # Corrupt non-LFS download must fail Git blob SHA-1 verification.
    def bad_curl(cmd):
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"X" * len(cfg_bytes))

    with pytest.raises(ValueError, match="SHA-1|blob"):
        freeze_real.fetch_source_weights(plan, dry_run=False, runner=bad_curl, free_bytes_fn=lambda _: 10**9)
    assert not (dest / "config.json").exists()

    # Pre-existing complete .part file must be verified & renamed WITHOUT invoking curl (no HTTP 416).
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "config.json.part").write_bytes(cfg_bytes)
    calls = []
    res = freeze_real.fetch_source_weights(
        plan, dry_run=False, runner=lambda cmd: calls.append(cmd), free_bytes_fn=lambda _: 10**9
    )
    assert not calls and res["downloaded"] == 1 and (dest / "config.json").read_bytes() == cfg_bytes


def test_r1_m4_m5_l1_builtin_chat_parity_and_in_memory_loader(tmp_path):
    tok = SyntheticQwen4Tokenizer()
    chat = qwen4_encoder._BuiltinQwen4ChatEncoder(tok)

    # M4(1): Outer whitespace strip on historical assistant content.
    segs = chat.encode([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "  hello world  \n"},
        {"role": "user", "content": "next"},
    ])
    asst_content = [s.text for s in segs if s.tag == "asst/content"]
    assert asst_content == ["hello world"]

    # M4(2) & M4(5): preserve_thinking=False strips reasoning only before last user turn;
    # supports `reasoning` alias and list-of-parts reasoning_content.
    segs2 = chat.encode(
        [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "reasoning": "old thought", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "reasoning_content": [{"type": "text", "text": " kept thought "}], "content": "a2"},
        ],
        preserve_thinking=False,
    )
    think_texts = [s.text for s in segs2 if s.tag == "asst/think" and not s.allow_special]
    assert think_texts == ["kept thought"]

    # M4(3): role="developer" maps to system.
    dev_segs = chat.encode([{"role": "developer", "content": "be concise"}, {"role": "user", "content": "go"}])
    assert any(s.tag == "sys/content" and s.text == "be concise" for s in dev_segs)

    # M4(4): Conflicting enable_thinking and reasoning_effort must fail closed.
    with pytest.raises(ValueError, match="conflict"):
        chat.encode([{"role": "user", "content": "hi"}], enable_thinking=False, reasoning_effort="high")

    # M5: load_pinned_encoding_module compiles hashed bytes directly with no __pycache__ mutation.
    snap = tmp_path / "snap"
    snap.mkdir()
    mod_file = snap / "encoding_qwen4.py"
    mod_file.write_text("class Qwen4ChatEncoder:\n    pass\n")
    loaded = qwen4_encoder.load_pinned_encoding_module(mod_file, file_sha(mod_file))
    assert hasattr(loaded, "Qwen4ChatEncoder")
    assert not (snap / "__pycache__").exists()

    # M5 error path cleans up sys.modules.
    bad_file = snap / "bad_enc.py"
    bad_file.write_text("raise RuntimeError('boom')\n")
    bad_sha = file_sha(bad_file)
    with pytest.raises(RuntimeError, match="boom"):
        qwen4_encoder.load_pinned_encoding_module(bad_file, bad_sha)
    assert f"_pinned_encoding_qwen4_{bad_sha[:16]}" not in __import__("sys").modules

    # L1: Reasoning continuation must not duplicate "The result is ...".
    enc = qwen4_encoder.Qwen4Encoder(tok)
    rcase = next(
        c for c in corpus.generate("qwen4", pilot=True, repo=None)
        if c["category"] == "math_and_reasoning_cot" and c["fixture"]["branch"] == "continue"
    )
    _, raw_labels, trans = enc._encode_reasoning_case(rcase, [])
    thought = f"Checking the correction gives {rcase['fixture']['worked']}."
    expected_tail = tok.tokenize_segment(rcase["continuation"][len(thought):], allow_special=False)
    assert raw_labels[trans:] == expected_tail


def test_r1_l4_pyproject_declares_tiktoken():
    import tomllib

    path = Path(__file__).resolve().parents[1] / "tools/reference/pyproject.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    deps = data["project"]["optional-dependencies"]["producer"]
    assert any(dep.startswith("tiktoken") for dep in deps)


def test_r1_torch_h1_h4_m2_l2_l3_regressions(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    snap, *_ = _multimodal_torch_snapshot(tmp_path, monkeypatch)
    adapter = qwen4.Qwen4.from_snapshot(snap, device="cpu")
    case = stream.Case("r1", tuple(i % 28 for i in range(20)), 12)

    # H1: Changing rope_theta or rms_norm_eps must change fingerprint and fail resume!
    fp_base = adapter.fingerprint("native")
    h1_ckpt = tmp_path / "h1_ckpt"
    orig_layer = adapter.layer

    @contextmanager
    def stop_l2(index):
        if index == 2:
            def boom(*args):
                raise KeyboardInterrupt("stop before layer 2")
            yield boom
            return
        with orig_layer(index) as fwd:
            yield fwd

    monkeypatch.setattr(adapter, "layer", stop_l2)
    with pytest.raises(KeyboardInterrupt):
        adapter.capture([case], arm="native", checkpoint_dir=h1_ckpt)
    monkeypatch.setattr(adapter, "layer", orig_layer)

    cfg_path = snap / "config.json"
    cfg_data = json.loads(cfg_path.read_text())
    cfg_data["text_config"]["rms_norm_eps"] = 1e-4
    cfg_data["text_config"]["rope_parameters"]["rope_theta"] = 50000.0
    cfg_path.write_text(json.dumps(cfg_data))
    adapter_changed = qwen4.Qwen4.from_snapshot(snap, device="cpu")
    assert adapter_changed.fingerprint("native") != fp_base
    with pytest.raises(ValueError, match="identity"):
        adapter_changed.capture([case], arm="native", checkpoint_dir=h1_ckpt)

    # H1: Unpinned custom image_encoder must be rejected when fingerprinting for checkpoints.
    adapter_custom = qwen4.Qwen4.from_snapshot(
        snap, device="cpu", image_encoder=lambda span, dtype: None
    )
    with pytest.raises(ValueError, match="image_encoder_fingerprint"):
        adapter_custom.fingerprint("native")

    # H4: layer_bytes(1) must exclude on-disk PLE shards and report ple_table_bytes separately.
    ple_bytes = adapter.ple_table_bytes(arm="native")
    assert ple_bytes > 0
    assert adapter.layer_bytes(1, arm="native") < adapter.layer_bytes(1, arm="native", include_ple_shards=True)
    budget = adapter.memory_budget([case], arm="native")
    assert budget.ple_table_bytes == ple_bytes
    assert budget.ple_working_bytes > 0

    # L3: Dangling symlink and bool values in preprocessor_config.json must fail closed.
    proc_path = snap / "preprocessor_config.json"
    proc_path.write_text(json.dumps(dict(rescale_factor=True, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])))
    with pytest.raises(ValueError, match="rescale"):
        qwen4.vision_processor_config(snap, adapter.vision_cfg)
    proc_path.unlink()
    proc_path.symlink_to(tmp_path / "does_not_exist.json")
    with pytest.raises(ValueError):
        qwen4.vision_processor_config(snap, adapter.vision_cfg)
    proc_path.unlink()

    # L3: precision_pair caches shard_digests across arms (called once, not three times).
    hash_calls = []
    orig_digests = adapter.store.shard_digests

    def count_digests():
        hash_calls.append(1)
        return orig_digests()

    monkeypatch.setattr(adapter.store, "shard_digests", count_digests)
    adapter.precision_pair([case], checkpoint_dir=tmp_path / "pair_cached")
    assert len(hash_calls) == 1

    # M2 + L2: run_upstream_fault_controls accepts Path reference_path and block_size > 32.
    ref_file = tmp_path / "reference.kld"
    ref_file.write_bytes(b"KLDGT001-streamed-reference-payload")
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8).tobytes()
    vis_ids = (1, 2) + (29,) * 16 + (3, 4, 5) + (6, 7, 8, 9, 10, 11, 12, 13)
    vis_axes = qwen4.mrope_axes(vis_ids[:-1], [(2, 18)], [(4, 4)], image_token_id=29)
    vis_case = stream.Case("v", vis_ids, 21, images=(stream.Span(2, 18, rgb),), axes=vis_axes)
    receipt = freeze_real.run_upstream_fault_controls(
        adapter, case, ref_file, family="qwen4",
        source=dict(upstream="Qwen/Qwen4-35B-A3B", upstream_commit="1" * 40),
        corpus_id="a" * 64, producer_sha256="b" * 64, reference_sha256=file_sha(ref_file),
        image_sentinel_case=vis_case, block_size=64,
    )
    assert len(receipt["failures"]) == 5


def test_torch_qwen4_recommended_block_and_scoped_shard_caches_without_transformers(tmp_path, monkeypatch):
    """Transformers-free torch+safetensors regression for Bugs 2 & 3 (runs in hy4-ref venv)."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    safe = pytest.importorskip("safetensors.torch")
    import safetensors

    for name in tuple(os.environ):
        if name.startswith("CRUCIBLE_"):
            monkeypatch.delenv(name)

    cfg = SimpleNamespace(
        hidden_size=4, hc_count=2, vocab_size=16, num_hidden_layers=2,
        ple_layer_ids=[2], split_ngram_parts=4, heads_per_ngram=2,
        num_experts_per_tok=1, num_experts=2,
    )
    nn = torch.nn

    class Gate(nn.Module):
        def forward(self, x):
            scores = x[:, :2]
            ranking = scores + scores.new_tensor([2.0, 0.0])
            self.ranking = ranking
            return scores, ranking.max(dim=-1).values, ranking.argmax(dim=-1, keepdim=True)

    class Decoder(nn.Module):
        def __init__(self, c, index):
            super().__init__()
            self.layer_type = "linear_attention"
            self.ple = None
            if index == 1:
                self.ple = nn.Module()
                self.ple.ple_embedding = nn.Module()
                self.ple.ple_embedding.ngram_embedding = nn.Embedding(16, 4)
            self.mlp = nn.Module()
            self.mlp.gate = Gate()
            self.factor = nn.Parameter(torch.empty(1))

        def forward(self, hidden_states, position_embeddings, ple_input_ids, cache, conv_mask, attention_mask):
            x = hidden_states
            if self.ple is not None:
                x = x + self.ple.ple_embedding.ngram_embedding(ple_input_ids).repeat(1, 1, 2)
            self.mlp.gate(x[0])
            return x * self.factor

    class Mixer(nn.Module):
        def __init__(self, c, use_combine):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(4))

        def forward(self, x):
            return x[..., :4] * self.weight

    class Rotary(nn.Module):
        def __init__(self, config):
            super().__init__()

        def forward(self, x, positions):
            return positions

    prefix = "model.language_model."
    ple = prefix + "layers.1.ple.ple_embedding.ngram_embedding."
    table = (torch.arange(64).view(16, 4) / 31.0).bfloat16()
    head = (torch.arange(64).view(16, 4) / 29.0).bfloat16()
    embed_t = {prefix + "embed_tokens.weight": table.clone()}
    ple0_t = {ple + "shard_0.weight": table[0:4].clone(), ple + "shard_1.weight": table[4:8].clone()}
    ple1_t = {ple + "shard_2.weight": table[8:12].clone(), ple + "shard_3.weight": table[12:16].clone()}
    main_t = {
        prefix + "layers.0.factor": torch.tensor([0.9]).bfloat16(),
        prefix + "layers.1.factor": torch.tensor([1.1]).bfloat16(),
        prefix + "hyper_connection_mixer.weight": torch.tensor([1.0, 0.8, 0.6, 0.4]).bfloat16(),
        "lm_head.weight": head,
    }
    snap = tmp_path / "stub_multi"
    snap.mkdir()
    safe.save_file(embed_t, snap / "embed.safetensors")
    safe.save_file(ple0_t, snap / "ple_0.safetensors")
    safe.save_file(ple1_t, snap / "ple_1.safetensors")
    safe.save_file(main_t, snap / "model.safetensors")
    wm = {}
    wm.update(dict.fromkeys(embed_t, "embed.safetensors"))
    wm.update(dict.fromkeys(ple0_t, "ple_0.safetensors"))
    wm.update(dict.fromkeys(ple1_t, "ple_1.safetensors"))
    wm.update(dict.fromkeys(main_t, "model.safetensors"))
    (snap / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=wm)))

    bindings = SimpleNamespace(
        Qwen4MoeTextDecoderLayer=Decoder,
        Qwen4MoeTextGatedResidual=Mixer,
        Qwen4MoeTextRotaryEmbedding=Rotary,
        create_compression_mask=lambda inputs_embeds, **kw: torch.arange(inputs_embeds.shape[1] + 1)[None],
        create_recurrent_attention_mask=lambda **kw: None,
    )
    adapter = qwen4.Qwen4(
        cfg, qwen4.Shards(snap), upstream=bindings, head_tile=8,
        route_scores=lambda gate, args, output: gate.ranking,
    )
    cases = (
        stream.Case("s0", tuple(i % 16 for i in range(72)), 64),
        stream.Case("s1", tuple((15 - i) % 16 for i in range(72)), 64),
    )

    # Track safe_open calls and live open handles.
    orig_open = safetensors.safe_open
    opened: dict[str, int] = {}
    closed: dict[str, int] = {}
    active: dict[str, int] = {}

    class Tracked:
        def __init__(self, path, *args, **kwargs):
            self._name = os.path.basename(os.fspath(path))
            self._inner = orig_open(path, *args, **kwargs)
            opened[self._name] = opened.get(self._name, 0) + 1

        def __enter__(self):
            res = self._inner.__enter__()
            active[self._name] = active.get(self._name, 0) + 1
            return res

        def __exit__(self, *exc):
            try:
                return self._inner.__exit__(*exc)
            finally:
                active[self._name] -= 1
                if active[self._name] == 0:
                    del active[self._name]
                closed[self._name] = closed.get(self._name, 0) + 1

    monkeypatch.setattr(safetensors, "safe_open", Tracked)
    baseline = adapter.capture(cases, arm="native", block_size=stream.MAX_QUERIES)
    opened.clear()
    closed.clear()

    ckpt = tmp_path / "ckpt_rec"
    out = adapter.capture(cases, arm="native", checkpoint_dir=ckpt)
    state = json.loads((ckpt / "state.json").read_text())
    assert state["identity"]["block_size"] == 1024
    assert opened.get("embed.safetensors") == 1 and closed.get("embed.safetensors") == 1
    assert opened.get("ple_0.safetensors") == 1 and closed.get("ple_0.safetensors") == 1
    assert opened.get("ple_1.safetensors") == 1 and closed.get("ple_1.safetensors") == 1
    assert active == {}
    np.testing.assert_array_equal(out.logits.view(np.uint32), baseline.logits.view(np.uint32))
    assert out.decisions == baseline.decisions

    # Exception inside layer 1 closes every cached PLE handle.
    opened.clear()
    closed.clear()
    with pytest.raises(RuntimeError, match="abort"):
        with adapter.execution("native"), adapter.layer(1):
            assert active == {"ple_0.safetensors": 1, "ple_1.safetensors": 1}
            raise RuntimeError("abort")
    assert closed.get("ple_0.safetensors") == 1 and closed.get("ple_1.safetensors") == 1
    assert active == {}

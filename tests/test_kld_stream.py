"""Offline producer tests. The optional adapter tests need only CPU PyTorch and safetensors."""

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from tools.kld_reference import freeze, stream


FAULTS = {
    "scale": "scale changed the logit distribution",
    "expert": "selected expert changed",
    "position": "position ID changed",
    "image_span": "image span missing",
    "byte": "reference SHA-256 mismatch",
}


def test_layer_outer_schedule_spill_and_state_reset(tmp_path):
    events = []

    class Recorder(freeze.TinyModel):
        visits = (0, 1, 0)  # A logical visit can repeat a physical layer.

        @contextmanager
        def layer(self, index):
            events.append(("load", index))
            with super().layer(index) as step:
                def record(block, hidden, state):
                    assert (state is None) == (block.start == 0)
                    events.append((block.start, block.ids))
                    return step(block, hidden, state)
                yield record
            events.append(("release", index))

        def project(self, selected):
            assert selected.shape == (5, self.width)
            events.append(("project", len(selected)))
            return super().project(selected)

    cases = (stream.Case("a", (1, 2, 3, 4, 5, 6), 3), stream.Case("b", (8, 7, 3, 1), 2))
    out = stream.capture(Recorder(), cases, block_size=2, memory_bytes=1, scratch=tmp_path)
    blocks = [(0, (1, 2)), (2, (3,)), (3, (4,)), (4, (5,)), (0, (8, 7)), (2, (3,))]
    expected = []
    for layer in Recorder.visits:
        expected.extend([("load", layer), *blocks, ("release", layer)])
    assert events == [*expected, ("project", 5)]
    assert [(key.case_id, key.visible, key.label) for key in out.keys] == [
        ("a", 3, 4), ("a", 4, 5), ("a", 5, 6), ("b", 2, 3), ("b", 3, 1)]
    assert all(len(row) == len(Recorder.visits) for row in out.routes)
    assert not list(tmp_path.iterdir())


def test_fault_during_visit_aborts_and_removes_spool(tmp_path):
    class Interrupt(freeze.TinyModel):
        @contextmanager
        def layer(self, index):
            def stop(*args):
                raise KeyboardInterrupt
            yield stop

    with pytest.raises(KeyboardInterrupt):
        stream.capture(Interrupt(), [freeze.control_case()], memory_bytes=1, scratch=tmp_path)
    assert not list(tmp_path.iterdir())


def test_future_label_change_does_not_change_current_row():
    case = freeze.control_case()
    full = stream.capture(freeze.TinyModel(), [case], block_size=2)
    assert len(full.keys) == 8
    for step, key in enumerate(full.keys):
        # Prefix-only replay, with a different next token and block boundaries.
        changed = (key.label + 1) % freeze.TinyModel.vocab_size
        short = replace(case, ids=(*case.ids[:key.visible], changed), prefix_len=key.visible)
        one = stream.capture(freeze.TinyModel(), [short], block_size=3)
        np.testing.assert_array_equal(full.logits[step], one.logits[0])
        assert full.routes[step] == one.routes[0]
    ids = list(case.ids)
    ids[case.prefix_len] = (ids[case.prefix_len] + 1) % freeze.TinyModel.vocab_size
    forced = stream.capture(freeze.TinyModel(), [replace(case, ids=tuple(ids))])
    np.testing.assert_array_equal(full.logits[0], forced.logits[0])
    assert not np.array_equal(full.logits[1], forced.logits[1])


def test_prefix_gate_rejects_lookahead_and_misalignment():
    case = freeze.control_case()
    full = stream.capture(freeze.TinyModel(), [case], block_size=2)
    for row in range(len(full.keys)):
        stream.verify_prefix(freeze.TinyModel(), case, full, row, block_size=2)
    with pytest.raises(ValueError, match="alignment"):
        stream.verify_prefix(freeze.TinyModel(), replace(case, case_id="other"), full, 0)

    class Lookahead(freeze.TinyModel):
        def project(self, selected):
            return super().project(selected + selected[-1])

    leaked = stream.capture(Lookahead(), [case])
    with pytest.raises(ValueError, match="prefix"):
        stream.verify_prefix(Lookahead(), case, leaked, 0)


def test_bf16_even_rounding_and_changed_routes():
    halfway = np.array([1 + 1 / 256, 1 + 3 / 256, -1 - 3 / 256], dtype=np.float32)
    np.testing.assert_array_equal(freeze._bf16(halfway), [1, 1 + 1 / 64, -1 - 1 / 64])
    p = np.array([0, 0, -1], dtype=np.float32)
    change = stream.compare(p, p[::-1], ((1, 2), (3,)), ((2, 1), (4,)))
    assert change.route_changes == 1 and change.top1_flip
    assert change.repeatable is None  # A single comparison proves no repeatability.
    assert (change.native_top1, change.fp32_top1) == (0, 1)


def test_router_boundary_uses_actual_selection_and_minimum_visit():
    tie = stream.route((2, 0), np.array([1., 1., 1., -4.]))
    assert (tie.k, tie.kth_id, tie.next_id, tie.gap) == (2, 2, 1, 0.0)
    gap = stream.route((1,), np.array([-4., 2., 1.]))
    assert (gap.kth_id, gap.next_id, gap.gap) == (1, 2, 0.25)
    for bad in (np.array([0., 1.]), np.array([np.nan, 0.]), np.array([1.])):
        with pytest.raises(ValueError):
            stream.route((0,), bad)
    result = stream.capture(freeze.TinyModel(), [freeze.control_case()])
    for visits, boundary in zip(result.decisions, result.boundaries, strict=True):
        assert boundary == min(visits, key=lambda r: r.gap)
        assert visits[boundary.visit] == boundary


def test_precision_metrics_and_native_repetition():
    pair = stream.precision_pair(freeze.TinyModel(), [freeze.control_case()], block_size=2)
    a, b = pair.native.logits, pair.fp32.logits
    assert a.dtype == b.dtype == np.float32
    assert pair.native.keys == pair.fp32.keys and len(pair.noise) == len(a)
    assert np.any(a != b)
    for index, row in enumerate(pair.noise):
        p, q = np.exp(a[index].astype(np.float64)), np.exp(b[index].astype(np.float64))
        p, q = p / p.sum(), q / q.sum()
        assert row.repeatable and row.max_error == np.max(abs(a[index].astype(np.float64) - b[index]))
        assert row.native_top1 == p.argmax() and row.fp32_top1 == q.argmax()
        assert row.top1_flip == (p.argmax() != q.argmax())
        assert row.kl_native_fp32 == pytest.approx(np.sum(p * np.log(p / q)), abs=1e-14)
        assert row.kl_fp32_native == pytest.approx(np.sum(q * np.log(q / p)), abs=1e-14)
        assert row.route_changes == sum(set(x) != set(y) for x, y in zip(
            pair.native.routes[index], pair.fp32.routes[index], strict=True))


def test_not_repeatable_or_unusable_output_fails_closed():
    class Drift(freeze.TinyModel):
        count = 0

        def project(self, selected):
            self.count += 1
            return super().project(selected) + np.float32(self.count)

    with pytest.raises(ValueError, match="repeat"):
        stream.precision_pair(Drift(), [freeze.control_case()])
    for bad in (np.nan, np.inf, -np.inf):
        model = freeze.TinyModel()
        model.project = lambda x, value=bad, v=model.vocab_size: np.full((len(x), v), value, dtype=np.float32)
        with pytest.raises(ValueError, match="finite"):
            stream.capture(model, [freeze.control_case()])
    model = freeze.TinyModel()
    model.project = lambda x: np.ones((len(x), model.vocab_size + 1), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        stream.capture(model, [freeze.control_case()])


def test_invalid_alignment_and_schedule():
    case = freeze.control_case()
    model = freeze.TinyModel()
    for bad in ((), (case, case), (replace(case, ids=(*case.ids[:-1], model.vocab_size)),)):
        with pytest.raises(ValueError):
            stream.capture(model, bad)
    for opts in ({"arm": "exact"}, {"block_size": 0}, {"block_size": 33}, {"memory_bytes": 1}):
        with pytest.raises(ValueError):
            stream.capture(model, [case], **opts)
    for opts in ({"prefix_len": 0}, {"prefix_len": len(case.ids)}, {"ids": (True, *case.ids[1:])},
                 {"images": case.images * 2}, {"axes": ((0, 0, 0),)}):
        with pytest.raises(ValueError):
            replace(case, **opts)


def test_faults_have_real_effects_and_resigned_numerical_rows():
    good = freeze._control()
    assert freeze.verify_faults() == FAULTS
    for fault in FAULTS:
        mutant = freeze._control(fault)
        assert mutant.payload != good.payload
        assert (hashlib.sha256(mutant.payload).digest() == mutant.digest) == (fault != "byte")
        if fault == "byte":
            assert sum(x != y for x, y in zip(good.payload, mutant.payload, strict=True)) == 1
        else:
            x, y = (np.frombuffer(r.payload, dtype="<f4").reshape(8, -1) for r in (good, mutant))
            assert np.any(np.ptp(x - y, axis=1) > 0)
        if fault == "expert":
            assert good.routes != mutant.routes
        if fault == "position":
            assert np.max(np.subtract(mutant.positions, good.positions)) == 1
        if fault == "image_span":
            assert good.images and not mutant.images


@pytest.mark.parametrize("fault", FAULTS)
def test_missed_or_wrong_stage_fails(monkeypatch, fault):
    control = freeze._control
    for replacement in (None, "byte" if fault != "byte" else "scale"):
        monkeypatch.setattr(freeze, "_control", lambda name=None, alt=replacement: control(alt if name == fault else name))
        with pytest.raises(ValueError, match=fault):
            freeze.verify_faults()


def test_fixture_is_optional_but_must_match(tmp_path):
    local = tmp_path / "control.f32"
    data = freeze.control_bytes()
    local.write_bytes(data)
    assert freeze.verify_faults(local) == freeze.verify_faults(tmp_path) == FAULTS
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="reference"):
        freeze.verify_faults(alias)
    for invalid in (data[:-1], data + b"!", bytes(len(data))):
        local.write_bytes(invalid)
        with pytest.raises(ValueError, match="reference"):
            freeze.verify_faults(local)
    local.unlink()
    with pytest.raises(ValueError, match="reference"):
        freeze.verify_faults(tmp_path)


def _torch_fixture(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    safe = pytest.importorskip("safetensors.torch")
    from tools.kld_reference.qwen4 import Qwen4, Shards

    for key in tuple(os.environ):
        if key.startswith("CRUCIBLE_"):
            monkeypatch.delenv(key)
    config = SimpleNamespace(hidden_size=2, hc_count=2, vocab_size=7, num_hidden_layers=2,
                             ple_layer_ids=[2], num_experts_per_tok=1, num_experts=2)
    seen = {"layers": [], "mixed": [], "ple": []}
    nn = torch.nn

    class Gate(nn.Module):
        def forward(self, x):
            scores = x[:, :2]
            self.ranking = scores + scores.new_tensor([2.0, 0.0])
            return scores, self.ranking.max(dim=-1).values, self.ranking.argmax(dim=-1, keepdim=True)

    class Decoder(nn.Module):
        def __init__(self, cfg, index):
            super().__init__()
            self.layer_type = "full_attention" if index else "linear_attention"
            self.ple = None
            if index:
                self.ple = nn.Module()
                self.ple.ple_embedding = nn.Module()
                self.ple.ple_embedding.ngram_embedding = nn.Embedding(7, 2)
            self.mlp = nn.Module()
            self.mlp.gate = Gate()
            self.factor = nn.Parameter(torch.empty(1))
            seen["layers"].append(index)

        def forward(self, hidden_states, position_embeddings, ple_input_ids, cache, conv_mask, attention_mask):
            assert torch.is_inference_mode_enabled() and not self.training
            x = hidden_states
            assert x.dtype == self.factor.dtype and cache is None and conv_mask is None
            assert position_embeddings.shape == (3, 1, x.shape[1])
            assert attention_mask.tolist() == [list(range(x.shape[1]+1))]
            if self.ple is not None:
                values = self.ple.ple_embedding.ngram_embedding(ple_input_ids)
                seen["ple"].append(values.clone())
                x = x + values.repeat(1, 1, 2)
            self.mlp.gate(x[0])
            return x * self.factor

    class Mixer(nn.Module):
        def __init__(self, cfg, use_combine):
            super().__init__()
            assert not use_combine
            self.weight = nn.Parameter(torch.empty(2))

        def forward(self, x):
            result = x[..., :2] * self.weight
            seen["mixed"].append(result.clone())
            return result

    class Rotary(nn.Module):
        def __init__(self, config):
            super().__init__()

        def forward(self, x, positions):
            return positions

    prefix = "model.language_model."
    ple = prefix + "layers.1.ple.ple_embedding.ngram_embedding."
    table = (torch.arange(14).view(7, 2) / 17).bfloat16()
    head = (torch.arange(14).view(7, 2) / 13).bfloat16()
    tensors = {
        prefix + "embed_tokens.weight": table.clone(),
        prefix + "layers.0.factor": torch.tensor([0.81]).bfloat16(),
        prefix + "layers.1.factor": torch.tensor([1.12]).bfloat16(),
        prefix + "hyper_connection_mixer.weight": torch.tensor([1.03, 0.8]).bfloat16(),
        ple + "shard_0.weight": table[:3].clone(), ple + "shard_1.weight": table[3:].clone(),
        "lm_head.weight": head,
    }
    safe.save_file(tensors, tmp_path / "fixture.safetensors")
    index = {key: "fixture.safetensors" for key in tensors}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    def counts(inputs_embeds, **kwargs):
        return torch.arange(inputs_embeds.shape[1]+1)[None]

    bindings = SimpleNamespace(Qwen4MoeTextDecoderLayer=Decoder, Qwen4MoeTextGatedResidual=Mixer,
                               Qwen4MoeTextRotaryEmbedding=Rotary, create_compression_mask=counts,
                               create_recurrent_attention_mask=lambda **kwargs: None)
    model = Qwen4(config, Shards(tmp_path), upstream=bindings, head_tile=3,
                  route_scores=lambda gate, args, output: gate.ranking)
    return model, seen, table, head


def test_torch_qwen4_causal_adapter_ple_and_fp32_head(tmp_path, monkeypatch):
    model, seen, table, head = _torch_fixture(tmp_path, monkeypatch)
    case = stream.Case("text", (2, 5, 2, 1, 4, 0), 4)
    pair = stream.precision_pair(model, [case], block_size=3)
    assert seen["layers"] == [0, 1] * 3
    assert all(len(row) == 2 for row in pair.native.routes)
    np.testing.assert_array_equal(seen["ple"][0].float().numpy(), table[[2, 5, 2, 1, 4]].float().numpy()[None])
    mixed = np.vstack([row.float().numpy() for row in seen["mixed"][:len(pair.native.keys)]])
    product = mixed @ head.float().numpy().T
    np.testing.assert_allclose(pair.native.logits, product, atol=1e-7)
    assert not np.array_equal(pair.native.logits, freeze._bf16(product))
    assert np.any(pair.native.logits != pair.fp32.logits)
    assert all((b.kth_id, b.next_id) == (0, 1) and b.gap > 0 for b in pair.native.boundaries)
    model.route_scores = lambda gate, args, output: output[0]  # Raw logits omit the selection bias.
    with pytest.raises(ValueError, match="ranking"):
        stream.capture(model, [case])
    model.route_scores = None
    with pytest.raises(ValueError, match="post-bias"):
        stream.capture(model, [case])


def test_torch_qwen4_blocks_cross_contamination_and_missing_vision(tmp_path, monkeypatch):
    model, *_ = _torch_fixture(tmp_path, monkeypatch)
    case = stream.Case("text", (2, 5, 2, 1, 4, 0), 4)
    with monkeypatch.context() as patch:
        patch.setenv("CRUCIBLE_EXACT", "1")
        with pytest.raises(ValueError, match="environment"):
            stream.capture(model, [case])
    with pytest.raises(ValueError, match="image"):
        stream.capture(model, [replace(case, images=(stream.Span(1, 2, b"rgb"),))])
    with model.execution("native"), model.layer(0) as forward:
        with pytest.raises(ValueError, match="cache"):
            forward(stream.Block(0, (1,), None), np.zeros((1, 4)), object())


def test_torch_qwen4_image_slots_across_embedding_chunks(tmp_path, monkeypatch):
    model, _, table, _ = _torch_fixture(tmp_path, monkeypatch)
    model.image_token_id = 5
    case = stream.Case("vision", (2, 5, 5, 5, 4, 0), 5, axes=tuple((i, i, i) for i in range(5)))
    with pytest.raises(ValueError, match="image"):
        stream.capture(model, [case], block_size=2)
    calls = []

    def encode(image, dtype):
        calls.append(image)
        return table[:3].to(dtype)

    model.image_encoder = encode
    image = stream.Span(1, 4, b"synthetic")
    complete = replace(case, images=(image,))
    stream.capture(model, [complete], block_size=2)
    assert calls == [image]
    with pytest.raises(ValueError, match="image"):
        stream.capture(model, [replace(complete, ids=(2, 5, 3, 5, 4, 0))])


def test_torch_qwen4_rejects_partial_ple_and_non_bf16_head(tmp_path, monkeypatch):
    model, *_ = _torch_fixture(tmp_path, monkeypatch)
    case = stream.Case("text", (1, 2, 3, 4, 5, 6), 5)
    model.cfg.split_ngram_parts = 3
    with pytest.raises(ValueError, match="PLE"):
        stream.capture(model, [case])
    model.cfg.split_ngram_parts = 2
    read = model.store.get

    def altered(name, selection=None):
        value = read(name, selection)
        return value.int() if name == "lm_head.weight" else value

    monkeypatch.setattr(model.store, "get", altered)
    with pytest.raises(ValueError, match="BF16"):
        stream.capture(model, [case])


def test_vtf04_layer_checkpoint_dir_permissions_owner_temp_files_and_single_fd(tmp_path, monkeypatch):
    import stat
    from tools.kld_reference import checkpoint

    case = freeze.control_case()
    model = freeze.TinyModel()
    keys = tuple(
        stream.Key(case.case_id, p, case.ids[p], stream.position_digest(p, case.axes))
        for p in range(case.prefix_len, len(case.ids))
    )
    identity, identity_sha = checkpoint.run_identity(
        arm="native", width=model.width, vocab_size=model.vocab_size, visits=model.visits,
        full_sequence=False, block_size=2, cases=(case,), keys=keys,
        position_digest_fn=stream.position_digest,
    )

    # 1. Pre-existing directory with non-private mode (0o755 / 0o770) must fail closed.
    for bad_mode in (0o755, 0o770, 0o705):
        pub_dir = tmp_path / f"pub_{oct(bad_mode)}"
        pub_dir.mkdir(mode=0o700)
        os.chmod(pub_dir, bad_mode)
        with pytest.raises(ValueError, match="private|permission|mode"):
            checkpoint.LayerCheckpoint(pub_dir, identity, identity_sha, len(keys))

    # 2. Pre-existing directory owned by a different uid must fail closed.
    wrong_owner = tmp_path / "wrong_owner"
    wrong_owner.mkdir(mode=0o700)
    os.chmod(wrong_owner, 0o700)
    real_uid = wrong_owner.stat().st_uid
    with monkeypatch.context() as mp:
        mp.setattr(os, "geteuid", lambda: real_uid + 1)
        with pytest.raises(ValueError, match="owner|owned|uid"):
            checkpoint.LayerCheckpoint(wrong_owner, identity, identity_sha, len(keys))

    # 3. stage_writer uses randomized O_CREAT|O_EXCL|O_NOFOLLOW mode 0o600 temp files,
    #    and HashingWriter rejects pre-existing files or symlinks.
    ckpt_dir = tmp_path / "ckpt_temps"
    store = checkpoint.LayerCheckpoint(ckpt_dir, identity, identity_sha, len(keys))
    t1, _, w1 = store.stage_writer(0)
    t2, _, w2 = store.stage_writer(0)
    try:
        assert t1.name != t2.name
        assert stat.S_IMODE(t1.lstat().st_mode) == 0o600
        assert stat.S_IMODE(t2.lstat().st_mode) == 0o600
    finally:
        w1.abort()
        w2.abort()

    existing = ckpt_dir / "existing.tmp"
    existing.write_bytes(b"already here")
    with pytest.raises((FileExistsError, ValueError, OSError)):
        checkpoint.HashingWriter(existing)
    existing.unlink()

    dangling = ckpt_dir / "dangling.tmp"
    dangling.symlink_to(tmp_path / "outside_target")
    with pytest.raises((FileExistsError, ValueError, OSError)):
        checkpoint.HashingWriter(dangling)
    dangling.unlink()

    # 4. _atomic_write_bytes must not follow a pre-planted predictable .state.json.tmp symlink.
    outside = tmp_path / "outside_atomic"
    predictable = ckpt_dir / ".state.json.tmp"
    predictable.symlink_to(outside)
    checkpoint._atomic_write_bytes(ckpt_dir, "state.json", b'{"ok":true}')
    assert not outside.exists()
    assert stat.S_IMODE((ckpt_dir / "state.json").lstat().st_mode) == 0o600
    predictable.unlink()

    # 5. Single-FD read without reopening in LayerCheckpoint.load() for both "done" and "layer".
    done_dir = tmp_path / "done_ckpt"
    expected = stream.capture(model, [case], block_size=2, checkpoint_dir=done_dir)
    done_store = checkpoint.LayerCheckpoint(done_dir, identity, identity_sha, len(keys))

    open_counts: dict[str, int] = {}
    orig_os_open = os.open

    def count_os_open(path, flags, *args, **kwargs):
        name = os.path.basename(os.fspath(path))
        open_counts[name] = open_counts.get(name, 0) + 1
        return orig_os_open(path, flags, *args, **kwargs)

    from tools.kld_reference import schema as kld_schema

    with monkeypatch.context() as mp:
        mp.setattr(os, "open", count_os_open)
        mp.setattr(kld_schema, "file_sha", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("reopened via file_sha")))
        mp.setattr(kld_schema, "bounded", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("reopened via bounded")))
        mp.setattr(np, "fromfile", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("reopened via np.fromfile")))
        loaded_done = done_store.load(stream.Route)
    assert loaded_done is not None and loaded_done["stage"] == "done"
    np.testing.assert_array_equal(loaded_done["logits"].view(np.uint32), expected.logits.view(np.uint32))
    assert open_counts.get("state.json", 0) == 1
    assert open_counts.get("logits.f32", 0) == 1
    assert open_counts.get("routes_0.json", 0) + open_counts.get("routes_1.json", 0) == 1

    # Layer stage single-FD verification and pinned hidden_path swap detection.
    layer_dir = tmp_path / "layer_ckpt"

    class StopAt1(freeze.TinyModel):
        @contextmanager
        def layer(self, index):
            if index == 1:
                raise RuntimeError("stop at 1")
            with super().layer(index) as fwd:
                yield fwd

    with pytest.raises(RuntimeError, match="stop at 1"):
        stream.capture(StopAt1(), [case], block_size=2, checkpoint_dir=layer_dir)
    layer_store = checkpoint.LayerCheckpoint(layer_dir, identity, identity_sha, len(keys))
    open_counts.clear()
    with monkeypatch.context() as mp:
        mp.setattr(os, "open", count_os_open)
        mp.setattr(kld_schema, "file_sha", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("reopened via file_sha")))
        mp.setattr(kld_schema, "bounded", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("reopened via bounded")))
        loaded_layer = layer_store.load(stream.Route)
    assert loaded_layer is not None and loaded_layer["stage"] == "layer"
    assert open_counts.get("state.json", 0) == 1
    assert open_counts.get("slot_0.f32", 0) + open_counts.get("slot_1.f32", 0) == 1
    assert open_counts.get("routes_0.json", 0) + open_counts.get("routes_1.json", 0) == 1

    # Swapping the verified hidden slot file after load() must fail closed on open().
    hidden_path = loaded_layer["hidden_path"]
    replacement = layer_dir / "swapped_payload"
    replacement.write_bytes(bytes(layer_store.payload_bytes))
    os.replace(replacement, hidden_path)
    with pytest.raises(ValueError, match="changed"):
        with hidden_path.open("rb"):
            pass


def test_vtf07_qwen4_safetensors_header_tensor_meta_and_single_read_processor_config(tmp_path, monkeypatch):
    import struct
    from tools.kld_reference import qwen4
    from tools.kld_reference.schema import sha

    def write_st(path, header_bytes: bytes, payload: bytes = b""):
        path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)

    # 1. _read_safetensors_header rejects non-dict JSON, NaN/Inf, header > file size, and symlinks.
    for idx, raw_hdr in enumerate((b"[]", b'"str"', b"123", b"null", b'{"x": NaN}', b'{"x": Infinity}')):
        bad = tmp_path / f"bad_hdr_{idx}.safetensors"
        write_st(bad, raw_hdr)
        with pytest.raises(ValueError):
            qwen4._read_safetensors_header(bad)

    real_st = tmp_path / "real.safetensors"
    good_hdr = json.dumps({"w": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]}}).encode()
    write_st(real_st, good_hdr, bytes(16))
    link_st = tmp_path / "link.safetensors"
    link_st.symlink_to(real_st)
    with pytest.raises(ValueError, match="symlink"):
        qwen4._read_safetensors_header(link_st)

    # 2. Shards.tensor_meta rejects negative dims, non-int dims, and mismatched/out-of-bounds byte spans.
    bad_cases = (
        {"w": {"dtype": "BF16", "shape": [-4, 4], "data_offsets": [0, 32]}},
        {"w": {"dtype": "BF16", "shape": [-2, -2], "data_offsets": [0, 8]}},
        {"w": {"dtype": "BF16", "shape": [True, 4], "data_offsets": [0, 8]}},
        {"w": {"dtype": "BF16", "shape": [2.0, 4], "data_offsets": [0, 16]}},
        {"w": {"dtype": "BF16", "shape": ["2", 4], "data_offsets": [0, 16]}},
        {"w": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 8]}},
        {"w": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 32]}},
        {"w": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [16, 32]}},
    )
    for idx, hdr_obj in enumerate(bad_cases):
        snap = tmp_path / f"snap_{idx}"
        snap.mkdir()
        write_st(snap / "m.safetensors", json.dumps(hdr_obj).encode(), bytes(16))
        (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "m.safetensors"}}))
        shards = qwen4.Shards(snap)
        with pytest.raises(ValueError):
            shards.tensor_meta("w")

    # Valid tensor_meta succeeds.
    ok_snap = tmp_path / "snap_ok"
    ok_snap.mkdir()
    write_st(ok_snap / "m.safetensors", good_hdr, bytes(16))
    (ok_snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "m.safetensors"}}))
    assert qwen4.Shards(ok_snap).tensor_meta("w") == ("BF16", (2, 4), 16)

    # 3. vision_processor_config parses and hashes from ONE single read (no reopen via file_sha).
    proc_snap = tmp_path / "proc_snap"
    proc_snap.mkdir()
    proc_file = proc_snap / "preprocessor_config.json"
    first_bytes = json.dumps({
        "do_rescale": True, "rescale_factor": 1.0 / 255.0,
        "do_normalize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    }).encode()
    second_bytes = json.dumps({
        "do_rescale": True, "rescale_factor": 0.5,
        "do_normalize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    }).encode()
    proc_file.write_bytes(first_bytes)

    orig_loads = json.loads

    def swap_on_parse(text, *args, **kwargs):
        proc_file.write_bytes(second_bytes)
        return orig_loads(text, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(qwen4, "file_sha", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("reopened via file_sha")))
        mp.setattr(json, "loads", swap_on_parse)
        cfg = qwen4.vision_processor_config(proc_snap)
    assert cfg["rescale_factor"] == pytest.approx(1.0 / 255.0)
    assert cfg["source_sha256"] == sha(first_bytes)

    # Reject non-dict JSON and NaN in preprocessor_config.json.
    for bad_proc in (b"[]", b"123", b'{"rescale_factor": NaN}', b'{"rescale_factor": Infinity}'):
        proc_file.write_bytes(bad_proc)
        with pytest.raises(ValueError):
            qwen4.vision_processor_config(proc_snap)


def _run_with_alarm(seconds: int, fn):
    import signal

    class _AlarmExpired(RuntimeError):
        pass

    def _on_alarm(signum, frame):
        raise _AlarmExpired("blocking open(2) deadlock detected")

    prev = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(seconds)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def test_r1_h1_checkpoint_fifo_no_deadlock(tmp_path):
    from tools.kld_reference import checkpoint
    from tools.kld_reference.schema import canonical, sha

    case = freeze.control_case()
    model = freeze.TinyModel()
    keys = tuple(
        stream.Key(case.case_id, p, case.ids[p], stream.position_digest(p, case.axes))
        for p in range(case.prefix_len, len(case.ids))
    )
    identity, identity_sha = checkpoint.run_identity(
        arm="native", width=model.width, vocab_size=model.vocab_size, visits=model.visits,
        full_sequence=False, block_size=2, cases=(case,), keys=keys,
        position_digest_fn=stream.position_digest,
    )

    fifo_state_dir = tmp_path / "fifo_state"
    fifo_state_dir.mkdir(mode=0o700)
    os.chmod(fifo_state_dir, 0o700)
    os.mkfifo(fifo_state_dir / "state.json")
    s1 = checkpoint.LayerCheckpoint(fifo_state_dir, identity, identity_sha, len(keys))
    with pytest.raises(ValueError):
        _run_with_alarm(2, lambda: s1.load(stream.Route))

    fifo_routes_dir = tmp_path / "fifo_routes"
    fifo_routes_dir.mkdir(mode=0o700)
    os.chmod(fifo_routes_dir, 0o700)
    os.mkfifo(fifo_routes_dir / "routes_0.json")
    fake_state = dict(
        schema=checkpoint.SCHEMA, identity_sha256=identity_sha, identity=identity,
        stage="layer", completed_visits=0, slot=0, hidden_file="slot_0.f32",
        hidden_sha256="a" * 64, routes_file="routes_0.json", routes_sha256="b" * 64,
        logits_file=None, logits_sha256=None,
    )
    (fifo_routes_dir / "state.json").write_bytes(canonical(fake_state))
    s2 = checkpoint.LayerCheckpoint(fifo_routes_dir, identity, identity_sha, len(keys))
    with pytest.raises(ValueError):
        _run_with_alarm(2, lambda: s2.load(stream.Route))

    fifo_hidden_dir = tmp_path / "fifo_hidden"
    fifo_hidden_dir.mkdir(mode=0o700)
    os.chmod(fifo_hidden_dir, 0o700)
    routes_bytes = checkpoint.serialize_routes([[] for _ in keys])
    (fifo_hidden_dir / "routes_0.json").write_bytes(routes_bytes)
    os.mkfifo(fifo_hidden_dir / "slot_0.f32")
    fake_state["routes_sha256"] = sha(routes_bytes)
    (fifo_hidden_dir / "state.json").write_bytes(canonical(fake_state))
    s3 = checkpoint.LayerCheckpoint(fifo_hidden_dir, identity, identity_sha, len(keys))
    with pytest.raises(ValueError):
        _run_with_alarm(2, lambda: s3.load(stream.Route))


def test_r1_m1_l3_checkpoint_inplace_overwrite_dir_swap_and_abort(tmp_path):
    from tools.kld_reference import checkpoint

    case = freeze.control_case()
    model = freeze.TinyModel()
    keys = tuple(
        stream.Key(case.case_id, p, case.ids[p], stream.position_digest(p, case.axes))
        for p in range(case.prefix_len, len(case.ids))
    )
    identity, identity_sha = checkpoint.run_identity(
        arm="native", width=model.width, vocab_size=model.vocab_size, visits=model.visits,
        full_sequence=False, block_size=2, cases=(case,), keys=keys,
        position_digest_fn=stream.position_digest,
    )

    layer_dir = tmp_path / "m1_layer"

    class StopAt1(freeze.TinyModel):
        @contextmanager
        def layer(self, index):
            if index == 1:
                raise RuntimeError("stop at 1")
            with super().layer(index) as fwd:
                yield fwd

    with pytest.raises(RuntimeError, match="stop at 1"):
        stream.capture(StopAt1(), [case], block_size=2, checkpoint_dir=layer_dir)
    layer_store = checkpoint.LayerCheckpoint(layer_dir, identity, identity_sha, len(keys))
    loaded = layer_store.load(stream.Route)
    assert loaded is not None and loaded["stage"] == "layer"
    hidden_path = loaded["hidden_path"]
    before_st = hidden_path.lstat()
    with open(hidden_path, "r+b") as fh:
        fh.seek(0)
        fh.write(bytes(before_st.st_size))
    os.utime(hidden_path, ns=(before_st.st_atime_ns, before_st.st_mtime_ns + 1_000_000))
    after_st = hidden_path.lstat()
    assert (after_st.st_dev, after_st.st_ino, after_st.st_size) == (
        before_st.st_dev, before_st.st_ino, before_st.st_size
    )
    with pytest.raises(ValueError, match="changed"):
        with hidden_path.open("rb") as fh:
            fh.read(1)

    # Replacing the checkpoint directory itself must fail dir_identity check.
    moved = tmp_path / "m1_moved"
    layer_dir.rename(moved)
    layer_dir.mkdir(mode=0o700)
    os.chmod(layer_dir, 0o700)
    (layer_dir / hidden_path.name).write_bytes(bytes(before_st.st_size))
    with pytest.raises(ValueError, match="directory changed"):
        with hidden_path.open("rb") as fh:
            fh.read(1)

    # L-3: commit_done cleans up its temp file if writer.written != logits_bytes.
    abort_dir = tmp_path / "l3_abort"
    abort_store = checkpoint.LayerCheckpoint(abort_dir, identity, identity_sha, len(keys))
    with pytest.raises(ValueError, match="logits byte count"):
        abort_store.commit_done(slot=0, routes=[[] for _ in keys], logits=np.zeros((1, 1), dtype=np.float32))
    assert list(abort_dir.iterdir()) == []


def test_r1_h1_qwen4_fifo_no_deadlock(tmp_path):
    from tools.kld_reference import qwen4

    fifo_dir = tmp_path / "qwen4_fifo"
    fifo_dir.mkdir()
    fifo_st = fifo_dir / "model.safetensors"
    os.mkfifo(fifo_st)
    with pytest.raises(ValueError, match="regular"):
        _run_with_alarm(2, lambda: qwen4._read_safetensors_header(fifo_st))
    with pytest.raises(ValueError, match="regular"):
        _run_with_alarm(2, lambda: qwen4._read_regular_bytes(fifo_st, limit=1024, label="test"))

    fifo_proc = fifo_dir / "preprocessor_config.json"
    os.mkfifo(fifo_proc)
    with pytest.raises(ValueError, match="regular"):
        _run_with_alarm(2, lambda: qwen4.vision_processor_config(fifo_dir))


def test_r1_l1_l3_qwen4_overflow_and_tower_pin(tmp_path, monkeypatch):
    import struct
    from tools.kld_reference import qwen4

    # L-1: 400-digit integer raises ValueError, not OverflowError.
    with pytest.raises(ValueError, match="rescale_factor"):
        qwen4._finite_number(10**400, "rescale_factor", positive=True)
    proc_dir = tmp_path / "qwen4_overflow"
    proc_dir.mkdir()
    (proc_dir / "preprocessor_config.json").write_text('{"rescale_factor": ' + "1" + "0" * 400 + "}")
    with pytest.raises(ValueError, match="rescale_factor"):
        qwen4.vision_processor_config(proc_dir)

    # L-3: Shards.tower_digest pins shard inode/stat between header read and payload hash.
    vis_dir = tmp_path / "qwen4_tower_swap"
    vis_dir.mkdir()
    hdr = json.dumps({"model.visual.w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    shard = vis_dir / "model.safetensors"
    shard.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"AAAAAAAA")
    (vis_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.visual.w": "model.safetensors"}})
    )
    shards = qwen4.Shards(vis_dir)
    orig_os_open = os.open
    opens = [0]

    def swap_after_header_open(path, flags, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == "model.safetensors":
            opens[0] += 1
            if opens[0] == 2:
                alt = vis_dir / "alt.safetensors"
                alt.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"BBBBBBBB")
                os.replace(alt, shard)
        return orig_os_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os, "open", swap_after_header_open)
        with pytest.raises(ValueError, match="changed"):
            shards.tower_digest()

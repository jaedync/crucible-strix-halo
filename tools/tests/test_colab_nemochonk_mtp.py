# SPDX-License-Identifier: Apache-2.0
"""Offline tests. The only teacher weights here come from the CPU oracle."""

import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / "tools/colab"
sys.path.insert(0, str(COLAB))
sys.path.insert(0, str(ROOT / "tests/nemochonk"))
import nemochonk_mtp_distill as cli


def test_notebook():
    nb = json.loads((COLAB / "nemochonk_mtp_distill.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for cmd in (
        "estimate",
        "generate-traces",
        "train-overlay",
        "export-overlay",
        "verify-overlay",
        "drive.mount",
    ):
        assert cmd in code
    compile(code, "colab", "exec")
    pytest.importorskip("nbformat").validate(nb)
    assert "compute_cap" in code or "gpu(capture)" in code
    assert '"H100" not in name' not in code


def test_estimate():
    rows = cli.main(["estimate", "--h100-cu", "12", "--rtx-cu", "6", "--a100-cu", "12"])
    assert {r["gib"] for r in rows} == {80, 96}
    for row in rows[1:]:
        assert row["resident_weight_bytes"] == 57_880_252_862
        assert (row["gdp_bytes_per_seq"] + row["kv_bytes_per_seq"]) * 16 == 538_443_776
        assert row["dequant_bank_bytes"] == 0
    assert {r["sm"]: r["tb_s"] for r in rows} == {90: 3.35, 120: 1.8, 80: 2.0}
    for r in rows:
        assert r["target_bytes"] == 58_066_149_822
        assert r["kv_bytes_per_seq"] == 8 * (660 if r["sm"] == 90 else 1024) * r["context"]
        assert r["total_bytes"] <= r["gib"] * 2**30 < r["total_bytes"] + r["sequence_bytes"]
        assert [p["tokens"] for p in r["plans"]] == [5_000_000, 20_000_000, 50_000_000]
        a, b, c = r["plans"]
        assert c["train_hours"] == pytest.approx(a["train_hours"] * 10, rel=0.001)
        assert a["train_cu"] == pytest.approx(a["train_hours"] * (12 if r["gib"] == 80 else 6), rel=0.001)
        assert b["trace_hours"] > 0 and b["trace_cu"] > 0
        assert r["modeled_bytes_at_batch"] <= (r["gib"] - 6) * 2**30


def test_schema():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from nano_overlay import BIAS, Shape, schema

    header = (ROOT / "engine/model/nemochonk/draft_loader.h").read_text()
    names = re.findall(r'"(mtp_[^" ]+)"', header.split("required = {")[1].split("};")[0])
    bias = re.search(r'e.name == "([^"]+)".*?t.dtype == "([^"]+)"', header, re.DOTALL)
    assert bias.groups() == (BIAS, "F32") and len(names) == 17
    dtype = re.search(r't.dtype == "([A-Z0-9]+)" && required.erase', header)[1]
    table = schema(Shape())
    assert {k: v[1] for k, v in table.items()} == {**dict.fromkeys(names, dtype), BIAS: "F32"}
    assert sum(2 * math.prod(table[k][0]) for k in names) == int(
        re.search(r"kBf16Bytes = ([0-9]+)", header)[1]
    )
    assert table[BIAS][0] == (512,)


@pytest.fixture(scope="module")
def single_thread():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny(tmp_path, single_thread):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from nano_overlay import schema
    from nemochonk_oracle import TinyConfig, tiny_weights

    c = TinyConfig(index_topk=2048)
    w = tiny_weights(c)
    for k, (shape, dtype) in schema(c).items():
        assert tuple(w[k].shape) == shape
        assert w[k].dtype == (torch.bfloat16 if dtype == "BF16" else torch.float32)
    name = "consolidated-00001-of-00004.safetensors"
    st.save_file(w, tmp_path / name)
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(w, name)})
    )
    return c, tmp_path, w


def test_horizons_match_serial_kv(tiny):
    import torch
    from nano_overlay import Draft
    from nemochonk_oracle import TinyModel, dequant_mxfp4

    c, base, w = tiny
    draft = Draft(base, c, "cpu")
    p = "mtp_layers.0.experts.0.w1.weight"
    assert torch.equal(draft.w1[0], dequant_mxfp4(w[p], w[p + "_scale"]).bfloat16())
    assert all(t.requires_grad is False for t in (draft.w1, draft.w2, draft.head, draft.embedding))
    # Compare the serial oracle at the trainer's BF16 precision, not exact-mode MXFP8.
    reference = {k: v for k, v in w.items() if not k.endswith(("qscale_weight", "weight_scale"))}
    for key, t in reference.items():
        if t.dtype == torch.uint8:
            reference[key] = dequant_mxfp4(t, w[key + "_scale"]).bfloat16()
    oracle = TinyModel(c, reference)
    ids = torch.arange(1, 9)
    h = w["tok_embeddings.weight"][:8]
    with torch.no_grad():
        rows = list(draft.rollout(ids, h, 3))
        for i in range(6):
            history = None
            out = None
            for depth in range(3):
                if depth == 0:
                    tokens, hidden = ids[: i + 1], h[: i + 1]
                else:
                    tokens, hidden = ids[i + depth : i + depth + 1], out[-1:]
                out, _, history = oracle.mtp(tokens, hidden.float(), history)
                torch.testing.assert_close(rows[depth][i].float(), out[-1], atol=0.03, rtol=0.03)


def synthetic(c, k=16):
    import torch

    g = torch.Generator().manual_seed(751)
    ids = torch.arange(10, dtype=torch.int32)
    hidden = torch.randn(9, c.dim, generator=g, dtype=torch.bfloat16)
    return {
        "ids": ids,
        "hidden": hidden,
        "prompt": torch.tensor(3),
        "temperature": torch.tensor(1.0),
        "top_ids": torch.arange(k, dtype=torch.int32).expand(7, k).clone(),
        "logp": torch.randn(7, c.vocab_size, generator=g).log_softmax(-1)[:, :k].contiguous(),
    }


def run(tiny, run_dir, cmd, *extra):
    c, base, _ = tiny
    return cli.main([cmd, "--base", str(base), "--run", str(run_dir), *extra], config=c)


def test_pipeline(tiny, monkeypatch):
    import nano_traces
    import safetensors.torch as st
    import torch
    from nano_overlay import BIAS

    c, base, _ = tiny
    calls = []

    def generate(args, start):
        calls.append(start)
        return [synthetic(c) for _ in range(args.batch)]

    monkeypatch.setattr(nano_traces, "teacher", lambda args: generate)
    roots = [base / "a", base / "b"]
    for root in roots:
        for n in (7, 14, 14):
            run(tiny, root, "generate-traces", "--batch", "1", "--tokens", str(n), "--top-k", "16")
        with pytest.raises(ValueError, match="recipe"):
            run(tiny, root, "generate-traces", "--batch", "1", "--tokens", "21", "--min-p", "0.2")
    assert calls == [0, 1, 0, 1]
    train = ["train-overlay", "--lr", "0.0002", "--device", "cpu"]
    first = run(tiny, roots[0], *train, "--steps", "1")
    second = run(tiny, roots[0], *train, "--steps", "2")
    assert second["step"] == 2 and 0 < second["loss"] < first["loss"]
    assert run(tiny, roots[1], *train) == second
    probe = run(tiny, roots[1], *train, "--pilot-check")
    assert 0 < probe["loss_after"] < probe["loss_before"]
    assert run(tiny, roots[0], *train) == second
    for root in roots:
        run(tiny, root, "export-overlay")
        check = run(tiny, root, "verify-overlay")
        assert check["delta_l2"] > 0 and check["tensors"] == 18
    file = roots[0] / "draft_overlay.safetensors"
    sha = file.with_suffix(".safetensors.sha256")
    assert sha.read_text().split()[0] == hashlib.sha256(file.read_bytes()).hexdigest() == check["sha256"]
    sha.write_text("0" * 64)
    with pytest.raises(ValueError, match="SHA"):
        run(tiny, roots[0], "verify-overlay")
    weights = st.load_file(file)
    for key, value in (
        (BIAS, None),
        (BIAS, torch.zeros(c.experts)),
        ("bad", torch.ones(1)),
        ("mtp_norm.weight", torch.ones(4, dtype=torch.bfloat16)),
        ("mtp_norm.weight", torch.ones(c.dim)),
        (BIAS, torch.full((c.experts,), torch.inf)),
        ("mtp_norm.weight", torch.full((c.dim,), torch.nan, dtype=torch.bfloat16)),
    ):
        bad = {**weights, key: value}
        if value is None:
            del bad[key]
        st.save_file(bad, file)
        sha.write_text(hashlib.sha256(file.read_bytes()).hexdigest())
        if value is None or (key == BIAS and torch.isfinite(value).all()):
            assert run(tiny, roots[0], "verify-overlay")["tensors"] == len(bad)
        else:
            with pytest.raises(ValueError):
                run(tiny, roots[0], "verify-overlay")


def test_capture_interleavings(tiny):
    import torch
    from nano_traces import drain_capture, install_capture

    rng = random.Random(137)
    runner = SimpleNamespace(sample_tokens=lambda _: 42)
    worker = SimpleNamespace(model_runner=runner)
    install_capture(worker)
    for trial in range(20):
        todo = {str(i): list(range(10 * i, 10 * i + rng.randint(2, 10))) for i in range(5)}
        expected = {tuple(seq) for seq in todo.values()}
        while todo:
            keys = rng.sample(list(todo), rng.randint(1, len(todo)))
            flat = []
            offsets = [0]
            for key in keys:
                seq = todo[key]
                n = rng.randint(1, len(seq))
                flat += seq[:n]
                offsets.append(len(flat))
                if seq[n:]:
                    todo[key] = seq[n:]
                else:
                    del todo[key]
            ids = torch.tensor(flat + [-1])
            batch = SimpleNamespace(
                req_ids=keys,
                query_start_loc_np=offsets,
                input_ids=ids,
                num_tokens=len(flat),
                num_draft_tokens=0,
            )
            runner.execute_model_state = SimpleNamespace(
                input_batch=batch, hidden_states=ids[:, None].bfloat16()
            )
            assert runner.sample_tokens(None) == 42
            ids.zero_()
        result = drain_capture(worker)
        assert set(result) == expected
        assert all(tuple(rows[:, 0].tolist()) == ids for ids, rows in result.items())


def test_pins_match_rust():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from nano_traces import SNAPSHOT

    rust = (ROOT / "rust/crucible-server/src/cli/nemochonk.rs").read_text().replace("_", "")
    for name, (length, prefix, sha) in SNAPSHOT.items():
        assert sha in rust
        if name.endswith(".safetensors"):
            assert f'({prefix - 8}, {length - prefix}, "{sha}")' in rust
        else:
            assert length == prefix and str(length) in rust


def test_teacher_adapter(tiny, monkeypatch):
    import nano_traces as traces
    import torch

    monkeypatch.setattr(traces, "check_base", lambda _: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (78 * 2**30, 80 * 2**30))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    args = cli.parse(
        ["generate-traces", "--base", "x", "--run", "x", "--tokens", "1", "--batch", "10", "--mix"]
    )
    import nano_teacher

    monkeypatch.setattr(nano_teacher, "portable_teacher", lambda args: "packed")
    for sm in [(12, 0), (8, 0), (8, 9)]:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda sm=sm: sm)
        assert traces.teacher(args) == "packed"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    class Engine:
        def __init__(self, **kw):
            assert not kw["enable_prefix_caching"] and not kw["async_scheduling"]
            self.model_runner = SimpleNamespace(sample_tokens=lambda _: None)

        def collective_rpc(self, func):
            return [func(self)]

        def chat(self, dialogs, sampling_params, use_tqdm):
            assert len(dialogs) == 10 and len(dialogs[1]) == 3
            outputs = []
            for i, params in enumerate(sampling_params):
                lp = {t: SimpleNamespace(logprob=-float(t + 1)) for t in range(16, -1, -1)}
                answer = SimpleNamespace(token_ids=[16, 2], logprobs=[lp, lp])
                outputs.append(SimpleNamespace(prompt_token_ids=[1, i], outputs=[answer]))
                assert params.seed == i
            flat = torch.tensor([[1, i, 16] for i in reversed(range(10))]).flatten()
            b = SimpleNamespace(
                req_ids=list(range(10)),
                input_ids=flat,
                num_tokens=30,
                num_draft_tokens=0,
                query_start_loc_np=list(range(0, 31, 3)),
            )
            self.model_runner.execute_model_state = SimpleNamespace(
                input_batch=b, hidden_states=flat[:, None].expand(30, 3072).bfloat16()
            )
            self.model_runner.sample_tokens(None)
            return outputs

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace))
    rows = traces.teacher(args)(args, 0)
    assert [float(x["temperature"]) for x in rows] == pytest.approx([1.0] * 8 + [0.7, 0.0])
    for i, row in enumerate(rows):
        assert row["ids"].tolist() == [1, i, 16, 2]
        assert row["hidden"][:, 0].tolist() == [1, i, 16]
        assert row["top_ids"][1].tolist() == list(range(16))
        assert row["logp"][0, -1] == -16


def test_row_resume_and_no_kd(tiny, monkeypatch):
    import nano_traces

    c, base, _ = tiny

    def batch(args, start):
        return [synthetic(c, 0) for _ in range(args.batch)]

    monkeypatch.setattr(nano_traces, "teacher", lambda args: batch)
    run(tiny, base, "generate-traces", "--tokens", "21", "--batch", "3", "--top-k", "0")
    args = ["train-overlay", "--device", "cpu"]
    first = run(tiny, base, *args, "--steps", "1")
    assert (first["shard"], first["row"]) == (0, 1)
    with pytest.raises(ValueError, match="recipe"):
        run(tiny, base, *args, "--depth", "1")
    last = run(tiny, base, *args)
    assert (last["shard"], last["row"], last["step"]) == (1, 0, 3)


def test_incomplete_trace_and_stale_cursor(tiny, monkeypatch):
    import nano_traces
    import torch

    c, base, _ = tiny
    monkeypatch.setattr(nano_traces, "teacher", lambda args: lambda a, n: [synthetic(c)])
    gen = ["generate-traces", "--tokens", "7", "--batch", "1"]
    train = ["train-overlay", "--device", "cpu"]
    run(tiny, base, *gen)
    run(tiny, base, *train)
    state = torch.load(base / "train.pt", weights_only=True)
    state["cursor"].update(shard=2, step=10)
    torch.save(state, base / "train.pt")
    with pytest.raises(ValueError, match="cursor"):
        run(tiny, base, *train)
    nano_traces.shard(base, 0).rename(base / "incomplete.part")
    with pytest.raises(ValueError, match="Missing"):
        run(tiny, base, *gen)
    with pytest.raises(ValueError, match="Missing"):
        run(tiny, base, *train)


def test_reversed_or_short_scores(tiny):
    import torch
    from nano_traces import pack

    rows = [{token: SimpleNamespace(logprob=-1.0)} for token in (100, 200)]
    for scores in (rows, rows[:1]):
        output = SimpleNamespace(
            prompt_token_ids=[1, 2], outputs=[SimpleNamespace(token_ids=[200, 100], logprobs=scores)]
        )
        with pytest.raises(ValueError, match="score"):
            pack(output, {(1, 2, 200): torch.ones(3, 3072, dtype=torch.bfloat16)}, 1.0, 1)


def test_strict_header(tiny):
    from nano_overlay import OVERLAY, schema, verify
    from safetensors.torch import save_file

    c, base, w = tiny
    path = base / OVERLAY
    weights = {k: w[k] for k in schema(c)}
    weights["mtp_norm.weight"] = weights["mtp_norm.weight"] + 1
    save_file(weights, path)
    blob = path.read_bytes()
    offset = int.from_bytes(blob[:8], "little") + 8
    header = json.loads(blob[8:offset])
    k = next(iter(header))
    duplicate = "{" + json.dumps(k) + ":" + json.dumps(header[k]) + "," + json.dumps(header)[1:]
    header[k]["extra"] = "invalid"
    for text in (duplicate, json.dumps(header)):
        padded = text.encode() + b" " * (-len(text) % 8)
        data = len(padded).to_bytes(8, "little") + padded + blob[offset:]
        path.write_bytes(data)
        path.with_suffix(".safetensors.sha256").write_text(hashlib.sha256(data).hexdigest())
        with pytest.raises(ValueError, match="header"):
            verify(base, base, c)


def test_grouped_route_matches_padded(tiny, monkeypatch):
    import nano_overlay as overlay
    import torch

    if not hasattr(torch.nn.functional, "grouped_mm"):
        pytest.skip("Use PyTorch 2.14 for grouped GEMM")
    c, base, w = tiny
    model = overlay.Draft(base, c, "cpu")
    # Expert 1 has zero rows. Expert 0 has rows at both ends of the batch.
    ids = torch.tensor([[3, 0], [2, 3], [0, 2]])
    source = w["tok_embeddings.weight"][:3, : c.latent_dim]

    def evaluate(grouped):
        monkeypatch.setattr(overlay, "use_grouped", lambda _: grouped)
        x = source.clone().requires_grad_()
        result = overlay.routed(x, ids, model.w1, model.w2)
        result.square().sum().backward()
        return result.detach(), x.grad

    torch.testing.assert_close(evaluate(True), evaluate(False))


def test_resume_after_first_shard_write(tiny, monkeypatch):
    import nano_traces as traces

    c, base, _ = tiny
    write = traces.atomic

    def interrupt(path, callback):
        write(path, callback)
        if path.suffix == ".safetensors":
            raise InterruptedError("session ended")

    monkeypatch.setattr(traces, "teacher", lambda args: lambda a, n: [synthetic(c)])
    args = ["generate-traces", "--tokens", "7", "--batch", "1"]
    with monkeypatch.context() as patch:
        patch.setattr(traces, "atomic", interrupt)
        with pytest.raises(InterruptedError):
            run(tiny, base, *args)
    result = run(tiny, base, *args)
    assert (result["shards"], result["samples"], result["tokens"]) == (1, 1, 7)


def test_job_cpu_pilot_and_resume(tiny, monkeypatch):
    import nano_job
    import nano_traces

    c, base, _ = tiny
    marker = base / "nano.stop"
    monkeypatch.setenv("NANO_STOP_FILE", str(marker))
    monkeypatch.setattr(nano_traces, "teacher", lambda args: lambda a, n: [synthetic(c)])
    commands = []

    def stage(command, *opts):
        commands.append(command)
        extra = ["--device", "cpu", "--lr", "0.0002"] if command == "train-overlay" else []
        return run(tiny, base, command, *map(str, opts), *extra)

    marker.touch()
    with pytest.raises(InterruptedError):
        stage("generate-traces", "--tokens", 14)
    monkeypatch.delenv("NANO_STOP_FILE")
    # Use the same recipe after a checkpoint request.
    stage("generate-traces", "--tokens", 14)
    monkeypatch.setenv("NANO_STOP_FILE", str(marker))
    with pytest.raises(InterruptedError):
        stage("train-overlay")
    monkeypatch.delenv("NANO_STOP_FILE")
    assert stage("train-overlay")["step"] == 2
    pilot = base / "pilot"
    base = pilot
    pilot.mkdir()
    commands.clear()
    result = nano_job.pipeline(stage, 14, pilot=True)
    assert commands == ["generate-traces", "train-overlay", "export-overlay", "verify-overlay"]
    assert result["loss_after"] < result["loss_before"] and result["tokens"] == 14
    dest = pilot / "out"
    dest.mkdir()
    nano_job.package(pilot, dest, result)
    assert json.loads((dest / "metrics.json").read_text())["chunks"] == 1
    assert (dest / "overlay-0.bin").read_bytes() == (pilot / "draft_overlay.safetensors").read_bytes()


def test_gemv_interpreter():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("triton")
    # Triton selects interpreter mode once, at import time.
    subprocess.run(
        [sys.executable, "-c", "from test_colab_nemochonk_mtp import check_gemv; check_gemv()"],
        cwd=Path(__file__).parent,
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=60,
    )


def check_gemv():
    import nano_mx
    import torch
    from nano_overlay import unpack

    rng = torch.Generator().manual_seed(11)
    ids = torch.tensor([[1, 0], [1, 1]])
    for repeat, k in [(1, 4096), (2, 768)]:
        w = torch.randint(0, 256, (2, 8, k // 2), dtype=torch.uint8, generator=rng)
        s = torch.randint(121, 125, (2, 8, k // 32), dtype=torch.uint8, generator=rng)
        x = torch.randint(-5, 6, (4 // repeat, k), generator=rng).bfloat16()
        got = nano_mx.gemv(x, ids, w, s, repeat)
        inputs = x.float().repeat_interleave(repeat, 0).unsqueeze(-1)
        expected = torch.bmm(unpack(w, s)[ids.flatten()].float(), inputs).squeeze(-1)
        torch.testing.assert_close(got.float(), expected, rtol=0.008, atol=0.001)


def test_routed_non_sm90_memory_bounded_under_skew(monkeypatch):
    torch = pytest.importorskip("torch")
    import nano_overlay as overlay

    monkeypatch.setattr(overlay, "use_grouped", lambda _: False)
    experts, rows, latent, hidden = 64, 32, 16, 128
    # Skew all rows onto experts 0 and 1 so 62 experts are empty (max_count == 32).
    ids = torch.tensor([[0, 1]] * rows, dtype=torch.long)
    x = torch.randn(rows, latent, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(experts, hidden, latent, dtype=torch.bfloat16)
    w2 = torch.randn(experts, latent, hidden, dtype=torch.bfloat16)

    saved = {}

    def pack(t):
        if t.data_ptr() not in (w1.data_ptr(), w2.data_ptr()):
            saved.setdefault(id(t), t.numel() * t.element_size())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = overlay.routed(x, ids, w1, w2)
        out.square().sum().backward()

    # Old padded [64, 32, 128] would save > 2 MiB; active-only stays ~160 KiB.
    assert sum(saved.values()) < 512 * 1024
    # Exact parity against direct per-expert reference.
    ref0 = torch.nn.functional.linear(overlay.relu2(torch.nn.functional.linear(x, w1[0])), w2[0])
    ref1 = torch.nn.functional.linear(overlay.relu2(torch.nn.functional.linear(x, w1[1])), w2[1])
    torch.testing.assert_close(out, torch.stack([ref0, ref1], dim=1))


@pytest.mark.parametrize("sm", [(8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0)])
def test_gpu_limits(sm):
    assert cli.backend(sm, 74 * 1024) in {"vllm", "packed"}
    for free in (40 * 1024, 74 * 1024 - 1):
        with pytest.raises(RuntimeError, match="74 GiB"):
            cli.backend(sm, free)
        assert cli.backend(sm, free, capture=False) == "train"
    with pytest.raises(RuntimeError, match="24 GiB"):
        cli.backend(sm, 24 * 1024 - 1, capture=False)
    with pytest.raises(RuntimeError, match="capability"):
        cli.backend((7, 5), 96 * 1024)


def test_train_other_bf16_device():
    assert cli.backend((8, 6), 24 * 1024, capture=False) == "train"
    with pytest.raises(RuntimeError, match="capability"):
        cli.backend((8, 6), 80 * 1024)


def test_resume_keeps_memory_peaks(tiny, monkeypatch):
    import nano_traces
    import torch

    c, base, _ = tiny
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    peaks = iter([100, 80])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: next(peaks))

    def generate(args, start):
        return [synthetic(c)]

    generate.max_sampled_device_bytes = 110
    monkeypatch.setattr(nano_traces, "teacher", lambda _: generate)
    run(tiny, base, "generate-traces", "--tokens", "7")
    del generate.max_sampled_device_bytes
    result = run(tiny, base, "generate-traces", "--tokens", "14")
    assert result["max_sampled_device_bytes"] == 110 and result["peak_reserved_bytes"] == 100


def test_packed_teacher_matches_oracle(tiny):
    import torch
    from nano_teacher import Decoder
    from nemochonk_oracle import TinyModel

    c, base, weights = tiny
    decoder = Decoder(base, c, "cpu")
    ref = TinyModel(c, weights)
    batch = torch.tensor([[1, 9, 5], [4, 3, 1]])
    expected = [ref.forward(seq) for seq in batch]
    for _ in range(2):
        decoder.reset(len(batch))
        for pos, ids in enumerate(batch.T):
            hidden, logits = decoder.step(ids, torch.tensor([pos]))
            for got, index in ((hidden.float(), 0), (logits, 1)):
                want = torch.stack([result[index][pos] for result in expected])
                torch.testing.assert_close(got, want, rtol=0.025, atol=0.025)


def test_packed_full_pattern(tmp_path, single_thread):
    import torch
    from nano_teacher import Decoder
    from nemochonk_oracle import TinyConfig, TinyModel, tiny_weights
    from safetensors.torch import save_file

    # A BF16 accumulation difference at sublayer 50 can change a later route.
    c = TinyConfig(
        pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-", index_topk=2048
    )
    weights = tiny_weights(c, seed=917)
    name = "consolidated-00001-of-00004.safetensors"
    save_file(weights, tmp_path / name)
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, name)})
    )
    tokens = torch.arange(1, 9)
    hidden, logits, _ = TinyModel(c, weights).forward(tokens)
    decoder = Decoder(tmp_path, c, "cpu")
    decoder.reset(1)
    for pos, token in enumerate(tokens):
        h, scores = decoder.step(token.view(1), torch.tensor([pos]))
        torch.testing.assert_close(h[0].float(), hidden[pos], rtol=0.025, atol=0.025)
        torch.testing.assert_close(scores[0], logits[pos], rtol=0.025, atol=0.025)


def test_capture_memory_budget(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import nano_teacher

    for free, limit in [(74, 74), (79, 74), (95, 90)]:
        settings = []
        monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", settings.append)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda free=free: (free * 2**30, 96 * 2**30))
        check = nano_teacher.memory_guard()
        assert settings == [(limit - 2) / 96]
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda free=free: ((free - 67) * 2**30, 96 * 2**30))
        assert check() == 67 * 2**30
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 96 * 2**30))
        if free > limit:
            with pytest.raises(RuntimeError, match="budget"):
                check()


def test_packed_per_request_seed_and_invalid_logits(tiny):
    import torch
    from nano_teacher import sample_batch

    class Uniform:
        c = tiny[0]
        device = "cpu"
        value = 0.0

        def prepare(self, batch):
            self.batch = batch

        def decode(self, ids, pos):
            return torch.zeros(self.batch, self.c.dim), torch.full(
                (self.batch, self.c.vocab_size), self.value
            )

    decoder = Uniform()
    args = SimpleNamespace(top_k=0, top_p=1, min_p=0, max_new=8)
    prompts = [[1, 2], [1, 5, 6, 7]]
    both = sample_batch(decoder, prompts, [1.0, 1.0], -1, args, 10)
    for i, prompt in enumerate(prompts):
        single = sample_batch(decoder, [prompt], [1.0], -1, args, 10 + i)
        assert torch.equal(single[0]["ids"], both[i]["ids"])
    decoder.value = math.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        sample_batch(decoder, prompts, [1.0, 1.0], -1, args, 10)


@pytest.mark.parametrize(
    "key,value", [("layers.3.experts.0.w2.weight_scale", 255), ("layers.1.ffn.ffn.w1.qscale_weight", 0)]
)
def test_reject_invalid_scales(tiny, key, value):
    from nano_teacher import Decoder
    from safetensors.torch import save_file

    c, base, weights = tiny
    weights[key].flatten()[0] = value
    save_file(weights, base / "consolidated-00001-of-00004.safetensors")
    with pytest.raises(ValueError, match="scale"):
        Decoder(base, c, "cpu")


def test_packed_sampling_alignment(tiny):
    import torch
    from nano_teacher import Decoder, sample_batch

    c, base, _ = tiny
    decoder = Decoder(base, c, "cpu")
    prompts = [[1, 4], [1, 2, 4, 6]]
    args = SimpleNamespace(top_p=0.9, min_p=0.005, max_new=3, top_k=16)
    rows = sample_batch(decoder, prompts, [0.0, 1.0], -1, args, 12)
    for prompt, row in zip(prompts, rows):
        assert row["ids"][: len(prompt)].tolist() == prompt
        assert len(row["ids"]) == len(prompt) + 3
        decoder.reset(1)
        for pos, token in enumerate(row["ids"][:-1]):
            h, logits = decoder.step(token.view(1), torch.tensor([pos]))
            torch.testing.assert_close(row["hidden"][pos], h[0])
            j = pos + 1 - len(prompt)
            if j >= 0:
                scores, ids = logits[0].log_softmax(-1).topk(16)
                torch.testing.assert_close(row["logp"][j], scores)
                assert row["top_ids"][j].tolist() == ids.tolist()
                if not row["temperature"]:
                    assert row["ids"][pos + 1] == ids[0]


@pytest.mark.parametrize("phase", ["pilot", "full"])
def test_runtime_phases(tmp_path, monkeypatch, phase):
    import nano_job as job

    monkeypatch.setattr(job, "ROOT", tmp_path)
    monkeypatch.setattr(job, "HERE", tmp_path)
    monkeypatch.setattr(job, "gpu", lambda _: "packed")
    monkeypatch.setattr(job.shutil, "disk_usage", lambda _: SimpleNamespace(free=96 * 2**30))
    calls = []
    monkeypatch.setattr(job, "setup", lambda method: calls.append(method))
    tokens = 8192 if phase == "pilot" else 5000000
    if phase == "full":
        with pytest.raises(RuntimeError, match="Drive"):
            job.main(phase, tokens)
        (tmp_path / "drive/MyDrive").mkdir(parents=True)

    def run(argv, *, check, env):
        assert check and env["NANO_STOP_FILE"] == str(tmp_path / "nano.stop")
        command = argv[2]
        calls.append(command)
        target = argv[argv.index("--run") + 1]
        target.mkdir(exist_ok=True)
        assert target.name == ("nano-pilot" if phase == "pilot" else "nano-mtp-full")
        if command == "train-overlay":
            assert ("--pilot-check" in argv) == (phase == "pilot")
        if command == "export-overlay":
            (target / job.OVERLAY).write_bytes(b"overlay")
            (target / (job.OVERLAY + ".sha256")).write_text("fixture")
        result = argv[argv.index("--result") + 1]
        result.write_text(json.dumps({"tokens": tokens, "loss_before": 3.0, "loss_after": 2.0}))

    monkeypatch.setattr(subprocess, "run", run)
    job.main(phase, tokens)
    assert calls == (["packed"] if phase == "pilot" else []) + [
        "generate-traces",
        "train-overlay",
        "export-overlay",
        "verify-overlay",
    ]
    assert json.loads((tmp_path / "metrics.json").read_text())["tokens"] == tokens
    assert (tmp_path / "overlay-0.bin").read_bytes() == b"overlay"


def test_setup_pin_and_gpu_preflight(monkeypatch, tmp_path):
    import nano_job

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA RTX PRO 6000, 12.0, 89000\n")
    assert nano_job.gpu(True) == "packed"
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: commands.append(list(map(str, argv))))
    nano_job.setup("packed", tmp_path)
    flat = " ".join(arg for cmd in commands for arg in cmd)
    assert "torch==2.14.0" in flat and "mistral-common==2.0.0rc1" in flat
    assert "vllm" not in flat and "9cd610c3" in flat
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "A100, 8.0, 40100\n")
    with pytest.raises(RuntimeError, match="74 GiB"):
        nano_job.gpu(True)
    assert nano_job.gpu(False) == "train"

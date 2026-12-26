"""Regression coverage for the locked NemoChonk comparison and its wire protocol."""
import hashlib
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree

import pytest

from tools.rival import agentx, benchmark, client, kld, receipts
from tools.rival import nemochonk_scoreboard as board

FIXTURE = Path(__file__).with_name("rival_v2.json")
V2 = os.getenv("RIVAL_V2")


@pytest.fixture
def candidate(tmp_path):
    data = json.loads(FIXTURE.read_text())
    (tmp_path / "post_analysis_summary.json").write_text(json.dumps(data["summary"]))
    (tmp_path / "crucible_results.json").write_text(json.dumps(data["speed"]))
    return tmp_path


def test_v2(candidate):
    values = receipts.load(candidate)
    result = board.grade(values)
    assert len(result["cells"]) == 12
    assert result["status"] == "FAIL"
    rows = result["metrics"]
    assert set(rows) - set(values) == {"c4_identical_sampled"}
    assert rows["c4_identical_sampled"]["status"] == "WARN"
    assert rows["c4_identical_sampled"]["best"] is None
    assert [values[f"cold_{n}k"] for n in (4, 16, 32, 128)] == [2665.93, 3251.31, 3218.34, 2895.43]
    assert values["cold_loss_pct"] == pytest.approx(100 * (1 - 2895.43 / 3251.31))
    assert rows["cold_4k"]["best"] == 2790.05
    assert rows["cold_4k"]["vs_best_pct"] == pytest.approx(100 * (2665.93 / 2790.05 - 1))
    assert rows["warm_ttft_t1"]["vs_target"] == pytest.approx(-268.6)
    assert rows["warm_ttft_t2"]["vs_best"] == pytest.approx(355.3 - 615.6)
    assert rows["warm_decode_t2"]["best"] == 81.96
    assert rows["copy_default"]["leader"] == "FAF 3f0a8a1"
    assert rows["copy_default"]["best"] == 215.23
    assert rows["copy_nothink_think"]["value"] == 111
    assert rows["copy_nothink_think"]["vs_best_pct"] is None
    assert rows["idle_gtt"]["best"] == 55967.2
    assert rows["c8_identical_sampled"]["value"] == 189.44
    assert rows["c1_4096_sampled"]["vs_best"] == pytest.approx(0.02)
    assert rows["c1_4096_sampled"]["status"] == "WARN"
    assert rows["prefill_kl_mean"]["value"] == 0.005056
    assert rows["prefill_kl_p99"]["best"] == 0.062260
    assert rows["prefill_fork_bot05_kl_mean"]["best"] == 0.014787
    assert rows["decode_kl_mean"]["value"] == 0.005141
    assert rows["decode_kl_p95"]["status"] == "FAIL"
    assert rows["decode_kl_p99"]["status"] == "PASS"
    assert rows["decode_top1_agreement_pct"]["value"] == 98.14
    assert rows["decode_math"]["best"] == 0.001902
    assert rows["decode_prose"]["value"] == 0.007522


@pytest.mark.skipif(not V2, reason="set RIVAL_V2 to the archived v2 receipt directory")
def test_full_archive_matches_public_projection(candidate):
    assert receipts.load(Path(V2)) == receipts.load(candidate)


def test_each_measured_regression_fails(candidate):
    rows = board.grade(receipts.load(candidate))["metrics"]
    winners = {}
    for key, row in rows.items():
        if row["best"] is None:
            continue
        bound = row["target"] if row["target"] is not None else row["best"]
        if row["lower"]:
            winners[key] = min(bound, row["best"]) * 0.9 if bound else 0
        else:
            winners[key] = max(bound, row["best"])
    assert board.grade(winners)["status"] == "WARN"  # Only the unmeasured arm remains.
    assert board.grade({**winners, "c4_identical_sampled": 178})["status"] == "PASS"
    for key in winners:
        row = rows[key]
        worse = row["best"] + 1 if row["lower"] else row["best"] - 1
        failed = board.grade({**winners, key: worse})
        assert failed["status"] == "FAIL", key
        assert failed["metrics"][key]["status"] == "FAIL"
        assert board.grade({**winners, key: None})["status"] == "FAIL", key


@pytest.mark.parametrize("invalid", [False, -1, float("inf"), float("nan"), "91.0", 0])
def test_bad_speed_fails_closed(candidate, invalid):
    with pytest.raises(ValueError):
        board.grade({**receipts.load(candidate), "cold_4k": invalid})


@pytest.mark.parametrize("problem", ["missing", "common", "divergence", "partial", "domain", "bos"])
def test_incomplete_quality_is_not_a_win(candidate, problem):
    path = candidate / "post_analysis_summary.json"
    data = json.loads(path.read_text())
    row = next(iter(data["decode_kld_all_1024"].values()))
    if problem == "missing":
        row["overall"].pop("kl_p95")
    elif problem == "common":
        data["decode_kld_common_prefix"] = data.pop("decode_kld_all_1024")
    elif problem == "divergence":
        row["divergent_y0_missing"] = 1
    elif problem == "partial":
        row["overall"]["kl_positions"] = 1023
    elif problem == "domain":
        row["by_domain"]["code"]["positions"] = 255
    else:
        row["bos_mode"] = "nobos"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        receipts.load(candidate)


def test_cli_gates_and_renders(candidate):
    output = candidate / "report"
    cmd = [sys.executable, str(Path(board.__file__)), str(candidate), "--out", str(output)]
    run = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert run.returncode == 1, run.stderr
    assert json.loads((output / "scoreboard.json").read_text()) == board.grade(receipts.load(candidate))
    text = (output / "scoreboard.md").read_text()
    assert "0.005056" in text and "215.23" in text and str(candidate) not in text
    for filename in ("bars.svg", "radar.svg"):
        chart = ElementTree.parse(output / filename)
        assert chart.getroot().tag.endswith("svg")
        assert "FAIL" in "".join(chart.getroot().itertext())


@pytest.mark.skipif(not V2, reason="set RIVAL_V2 to verify original JSONL files")
@pytest.mark.parametrize("engine,mode", [("crucible", "bos"), ("llama", "bos"), ("gufo", "nobos"), ("faf", "nobos")])
def test_original_kld_jsonl(engine, mode):
    root = Path(V2)
    exact = root / "crucible"
    actual = kld.score(root / engine / kld.PAIRS, exact, mode, paired=engine == "crucible")
    archived = json.loads((root / "post_analysis_summary.json").read_text())
    for key in receipts.PHASES.values():
        row = next(v for k, v in archived[key].items() if k.startswith(engine + "_"))
        measured = actual[key]["crucible"]
        for field in receipts.QUALITY:
            assert measured["overall"][field] == row["overall"][field]
        for domain in receipts.DOMAINS:
            assert measured["by_domain"][domain]["kl_mean"] == row["by_domain"][domain]["kl_mean"]
        if key.startswith("decode"):
            assert measured["divergent_y0_scored"] == row["divergent_y0_scored"]
        if engine != "crucible":
            rival = next(r for r in board.grade({})["metrics"]["cold_4k"]["rivals"]
                         if r.lower().startswith(engine))
            phase = key.split("_")[0]
            for metric in receipts.QUALITY:
                assert board.grade({})["metrics"][phase + "_" + metric]["rivals"][rival] == row["overall"][metric]


def test_dataset_and_deduplication():
    positions = list(kld.positions())
    assert [i for i, _ in positions[:4]] == [0, 256, 512, 768]
    assert len(positions) == 1024
    assert all(len(ids) == 65 + (i % 256) * 4 and ids[0] == 1 for i, ids in positions)
    entries = [{"token_id": i, "logprob": -4.0 - i} for i in range(20)]
    distribution = kld.distribution(entries, {i: str(max(i, 1)) for i in range(20)})
    assert distribution["1"] == -4
    assert kld.kl(distribution, distribution) == 0
    with pytest.raises(ValueError):
        kld.distribution(entries[:5], {i: str(i) for i in range(5)})


def test_paired_mock_exact_and_corrupt_receipts(tmp_path):
    mock = client.Mock()
    kld.collect(mock, tmp_path, None, exact=False)
    kld.collect(mock, tmp_path, None, exact=True)
    pairs = tmp_path / kld.PAIRS
    summary = kld.score(pairs, tmp_path)
    assert summary["synthetic"]
    assert summary["decode_kld_all_1024"]["crucible"]["overall"]["kl_mean"] == 0
    with pytest.raises(ValueError, match="measured"):
        receipts.quality(summary)
    lines = pairs.read_text().splitlines(keepends=True)
    for field, bad in (("cached_tokens", 1), ("decode_cached_tokens", 0), ("pos_id", 256),
                       ("domain", "code"), ("alignment_ok", False), ("y0_token_id", 9999)):
        row = {**json.loads(lines[0]), field: bad}
        pairs.write_text(json.dumps(row) + "\n" + "".join(lines[1:]))
        with pytest.raises(ValueError):
            kld.score(pairs, tmp_path)
    pairs.write_text("".join(lines[:-1]))
    with pytest.raises(ValueError):
        kld.score(pairs, tmp_path)


@pytest.fixture
def endpoint():
    requests = []

    class Server(ThreadingHTTPServer):
        request_queue_size = 32

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/v1/identity"
            self.send_response(200)
            self.end_headers()
            data = identity(self.server.shape, default_thinking=self.server.shape != client.SHAPES["copy-off"])
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *args):
            return None

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            if self.path == "/v1/chat/completions":
                word = body["messages"][0]["content"].split("\n\n")[-1][:150]
                chunks = [{"choices": [{"delta": {"content": text}}]} for text in ("start", word or "ok")]
                chunks[-1]["choices"][0]["finish_reason"] = "length"
                chunks.append({"choices": [], "usage": {"prompt_tokens": 4109, "cached_tokens": 4096 if len(body["messages"]) > 1 else 0,
                              "completion_tokens": body["max_tokens"], "completion_tokens_details": {"reasoning_tokens": 0}}})
                data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            else:
                data = json.dumps(client.Mock().post("completions", body))
            self.send_response(200)
            self.send_header("Content-Length", str(len(data.encode())))
            self.end_headers()
            self.wfile.write(data.encode())

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests, server
        finally:
            server.shutdown()
            thread.join()


def test_live_http_benchmark_and_replay(endpoint, tmp_path, monkeypatch):
    url, requests, server = endpoint
    sample = "int main() { return 0; } // mock source line\n" * 12000
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_bytes(sample.encode())
    monkeypatch.setattr(benchmark.corpus, "SHA256", hashlib.sha256(sample.encode()).hexdigest())
    args = ["--url", url, "--model", "nano"]
    gtt = tmp_path / "gtt"
    gtt.write_text(str(52100 * 2**20))
    stages = {"single": (1, 140000, 0, 7), "copy-off": (1, 8192, 0, 7),
              "c4": (4, 40960, 2048, 7), "c8": (8, 8192, 2048, 7)}
    for stage, shape in stages.items():
        server.shape = shape
        benchmark.main([str(tmp_path), *args, "--corpus", str(corpus_file), "--gtt", str(gtt), "--stage", stage])
    result = receipts.read(tmp_path / "benchmark_results.json")
    values = receipts.speed(result)
    assert values["idle_gtt"] == 52100
    assert values["c4_identical_sampled"] > 0
    assert values["warm_decode_t2"] > 0
    assert values["copy_nothink_think"] == 0
    assert all(p == "/v1/chat/completions" and b["model"] == "nano" and b["stream"] for p, b in requests)
    assert sum(b.get("cache_control") == "bypass" for _, b in requests) == 11
    assert sum(b.get("enable_thinking") is False for _, b in requests) == 3
    assert sum(b["messages"][0]["content"] == "Hello." for _, b in requests) == 4
    assert sum(b["max_tokens"] == 4096 for _, b in requests) == 9
    assert any(len(b["messages"]) == 5 for _, b in requests)
    api = client.HTTP(url, "nano")
    kld.request(api, list(range(65)), {i: str(i) for i in range(20)}, 0)
    assert requests[-1][1]["spec"] == 0
    with pytest.raises(ValueError, match="Cache"):
        kld.request(api, list(range(66)), {i: str(i) for i in range(20)}, 0)
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"block_size": 4, "requests": [
        {"type": "n", "t": 0.0, "in": 8, "out": 17, "hash_ids": [11, 22]},
        {"type": "s", "t": 0.0, "in": 12, "out": 23, "hash_ids": [11, 22, 33]},
    ]}))
    out = tmp_path / "replay.json"
    agentx.main([*args, "--trace", str(trace), "--out", str(out)])
    first, second = requests[-2:]
    assert first[0] == second[0] == "/v1/completions"
    assert first[1]["prompt"] == second[1]["prompt"][:8]
    assert first[1]["ignore_eos"] is second[1]["ignore_eos"] is True
    assert second[1]["max_tokens"] == 23
    assert receipts.read(out)["completion_tokens"] == 40


def test_benchmark_dry_run(tmp_path):
    benchmark.main([str(tmp_path), "--dry-run"])
    result = receipts.read(tmp_path / "benchmark_results.json")
    assert result["synthetic"]
    with pytest.raises(ValueError, match="measured"):
        receipts.speed(result)
    assert result["cells"]["c1_4096_sampled"]["tok_s"] == 100
    assert result["cells"]["copy_t0"]["verbatim_hits"] == 3
    assert len(result["cells"]["cold_prefill"]) == 4


def test_trace_guards_and_official_runner(tmp_path, monkeypatch):
    entry = {"type": "n", "t": 0.0, "in": 8, "out": 3, "hash_ids": [11]}
    for bad in ({"in": 0}, {"out": True}, {"t": float("inf")}, {"type": "subagent"}):
        with pytest.raises(ValueError):
            agentx.replay(client.Mock(), {"block_size": 8, "requests": [{**entry, **bad}]})
    calls = []
    monkeypatch.setattr(agentx.subprocess, "run", lambda cmd, check: calls.append(cmd))
    for runner in ("finite", "agentx"):
        agentx.main(["--runner", runner, "--url", "http://localhost:8080", "--tokenizer", "nano"])
        args = calls[-1]
        assert args[:2] == ["aiperf", "profile"]
        assert "ignore_eos:true" in args
        assert "semianalysis_cc_traces_weka_062126" in args
    assert "--agentic-replay-lifecycle" in calls[0]
    assert "--scenario" in calls[1]


@pytest.mark.parametrize("bad", ["cold", "nocache", "wrong-role", "build", "copy", "domain", "sign"])
def test_guards_against_false_wins(candidate, bad):
    data = receipts.read(FIXTURE)
    speed, summary = data["speed"], data["summary"]
    if bad == "cold":
        speed["cells"]["cold_prefill"]["4k"]["cached_tokens_max"] = 42
    elif bad == "nocache":
        speed["cells"]["warm_multiturn_32k"]["turns"][0]["cached_tokens"] = 0
    elif bad == "wrong-role":
        with pytest.raises(ValueError):
            client.check_server({"effective_runtime_flags": {"crucible_exact": False, "streams": 1}}, exact=True)
        return
    elif bad == "build":
        speed["build_id"] = "different"
        summary["build_id"] = "original"
    elif bad == "copy":
        speed["cells"]["copy_t0_nothink_l7"].update(think_tokens_median=0, think_tokens_max=5)
        assert receipts.speed(speed)["copy_nothink_think"] == 5
        return
    else:
        row = next(iter(summary["decode_kld_all_1024"].values()))
        if bad == "domain":
            row["by_domain"]["prose"]["kl_mean"] = 0
        else:
            row.update(agreed_y0_positions=1025, divergent_y0_scored=-1)
    receipts.write(candidate / "crucible_results.json", speed)
    receipts.write(candidate / "post_analysis_summary.json", summary)
    with pytest.raises(ValueError):
        receipts.load(candidate)


def test_short_generation_and_timeout_guards():
    class Early(client.Mock):
        def post(self, endpoint, body):
            return {"usage": {"completion_tokens": 1, "prompt_tokens": 8}}

    entry = {"type": "s", "t": 0, "in": 8, "out": 3, "hash_ids": [12]}
    with pytest.raises(ValueError, match="token counts"):
        agentx.replay(Early(), {"block_size": 8, "requests": [entry]})
    with pytest.raises(ValueError, match="Incomplete"):
        client.stream([], 0)
    with pytest.raises(ValueError, match="HTTP"):
        client.HTTP("file:///sample", "test")


def test_portable_corpus_without_git(tmp_path, monkeypatch):
    sample = "portable corpus line\n" * 64
    monkeypatch.setattr(benchmark.corpus, "SHA256", hashlib.sha256(sample.encode()).hexdigest())
    monkeypatch.setattr(benchmark.corpus, "__file__", str(tmp_path / "corpus.py"))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match="full clone"):
        benchmark.corpus.load()
    (tmp_path / "corpus.txt").write_bytes(sample.encode())
    assert benchmark.corpus.load() == sample


def test_full_clone_corpus_matches_pinned_digest():
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"],
        cwd=Path(benchmark.corpus.__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if shallow.returncode != 0 or shallow.stdout.strip() != "false":
        pytest.skip("requires a full git clone for historical benchmark blobs")
    assert len(benchmark.corpus.load()) > benchmark.corpus.SIZES["128k"]


def test_pinned_corpus_and_duplicate_keys(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"cell": 1, "cell": 2}')
    with pytest.raises(ValueError, match="Duplicate"):
        receipts.read(bad)
    with pytest.raises(ValueError, match="corpus"):
        benchmark.corpus.load(bad)


def identity(shape=(1, 140000, 0, 7), **overrides):
    flags = dict(zip(("streams", "ctx", "conversation_cache_mib", "lookup"), shape))
    flags.update(crucible_exact=False, vision_enabled=False, crucible_nemo_trunk_enabled=False)
    return {"version": "test", "commit": "dev", "model": {"id": "nano"},
            "weights": {"manifest_sha256": "b" * 64}, "effective_runtime_flags": {**flags, **overrides}}


@pytest.mark.parametrize("stage", ["single", "copy-off", "c4", "c8"])
def test_speed_stage_checks_default_thinking(stage):
    shape = client.SHAPES[stage]
    expected = stage != "copy-off"
    client.check_server(identity(shape, default_thinking=expected), exact=False, stage=stage)
    for invalid in (not expected, None, int(expected)):
        with pytest.raises(ValueError, match="thinking"):
            client.check_server(identity(shape, default_thinking=invalid), exact=False, stage=stage)


@pytest.mark.parametrize("bad", ["negative", "fraction", "boolean", "cached", "complete", "audit", "missing"])
def test_invalid_receipt_counts(bad):
    data = receipts.read(FIXTURE)
    speed = data["speed"]
    cells = speed["cells"]
    arm = cells["copy_t0_nothink_l7"]
    if bad == "cached":
        cells["cold_prefill"]["4k"]["cached_tokens_max"] = False
    elif bad == "complete":
        speed["complete"] = None
    elif bad == "audit":
        cells["kld_prefill_decode_1024"] = {"log_audit": None}
    elif bad == "missing":
        report = data["summary"]
        next(iter(report["decode_kld_all_1024"].values()))["divergent_y0_missing"] = False
        with pytest.raises(ValueError):
            receipts.quality(report)
        return
    else:
        arm.update(think_tokens_median=0, raw_runs=[{"think_tokens": {"negative": -1, "fraction": 0.0, "boolean": False}[bad]}])
    with pytest.raises(ValueError):
        receipts.speed(speed)


def test_inline_think_even_if_split_between_events():
    events = [b'data: {"choices":[{"delta":{"content":"[TH"}}]}',
              b'data: {"choices":[{"delta":{"content":"INK]x"}}],"usage":{"prompt_tokens":10,"completion_tokens":8}}',
              b'data: [DONE]']
    assert client.stream(events, 0)["think_tokens"] is None


def test_atomic_write_failure_preserves_original(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    path.write_text("original")

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        receipts.write(path, {"new": True})
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text() == "original"


def test_replay_relative_timing(monkeypatch):
    delays = []
    monkeypatch.setattr(agentx.time, "monotonic", lambda: 12.0)
    monkeypatch.setattr(agentx.time, "sleep", delays.append)
    api = client.Mock()
    api.synthetic = False
    rows = [{"type": "n", "t": t, "in": 8, "out": 2, "hash_ids": [1]} for t in (100, 101.5)]
    agentx.replay(api, {"block_size": 8, "requests": rows})
    assert delays == [0, 1.5]


@pytest.mark.parametrize("runner", ["agentx", "finite"])
def test_external_rejects_paths_and_output(monkeypatch, runner):
    monkeypatch.setattr(agentx.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected external call"))
    for args in (["--url", "http://localhost:8080/v1"], ["--dry-run", "--out", "result.json"]):
        with pytest.raises(SystemExit) as exc:
            agentx.main(["--runner", runner, *args])
        assert exc.value.code == 2


def test_configuration_guards():
    original = client.check_server(identity(), exact=False)
    assert client.check_server(identity(crucible_moe_top_k=4), exact=False) != original
    assert client.check_server(identity((4, 40960, 2048, 7)), exact=False) == original
    changed = identity()
    changed["weights"]["manifest_sha256"] = "a" * 64
    assert client.check_server(changed, exact=False) != original
    with pytest.raises(ValueError, match="trunk"):
        client.check_server(identity(crucible_nemo_trunk_enabled=True), exact=False)
    with pytest.raises(ValueError, match="shape"):
        client.check_server(identity(), exact=False, stage="c8")


def test_short_reply_cannot_win():
    class Short(client.Mock):
        def post(self, endpoint, body):
            return {**super().post(endpoint, body), "tokens": 2}

    for cap in (256, 512, 4096):
        with pytest.raises(ValueError, match="length"):
            benchmark.chat(Short(), "text", cap, 1)
    single = [b'data: {"choices":[{"delta":{"content":"one"}}],"usage":{"prompt_tokens":10,"completion_tokens":1}}',
              b'data: [DONE]']
    assert client.stream(single, 0, ttft_only=True)["tokens"] == 1


def test_interrupted_collection_keeps_complete_units(tmp_path, monkeypatch):
    class Interrupted(client.Mock):
        count = 0

        def post(self, endpoint, body):
            self.count += 1
            if self.count == 30:
                raise RuntimeError("interrupted")
            return super().post(endpoint, body)

    monkeypatch.setattr(client, "connect", lambda args: Interrupted())
    with pytest.raises(RuntimeError, match="interrupted"):
        benchmark.main([str(tmp_path), "--dry-run", "--stage", "single"])
    partial = receipts.read(tmp_path / "benchmark_results.json")
    assert "c1_512_greedy" in partial["cells"] and not partial["complete"]
    with pytest.raises(RuntimeError, match="interrupted"):
        kld.collect(Interrupted(), tmp_path, None, exact=False)
    assert len(list(kld.records(tmp_path / (kld.PAIRS + ".partial")))) == 14
    kld.collect(client.Mock(), tmp_path, None, exact=False)
    assert len(list(kld.records(tmp_path / kld.PAIRS))) == 1024


@pytest.mark.parametrize("cut", [1, 8, 120])
def test_resume_partial_line(tmp_path, cut):
    pending = tmp_path / (kld.PAIRS + ".partial")
    pending.write_bytes(b'{"pos_id":0,"domain":"prose","prefill_top_logprobs":{'[:cut])
    kld.collect(client.Mock(), tmp_path, None, exact=False)
    assert len(kld.load_pairs(tmp_path / kld.PAIRS, "bos", paired=True)) == 1024


def test_direct_rejects_concurrency(tmp_path):
    with pytest.raises(SystemExit) as exc:
        agentx.main(["--dry-run", "--trace", str(Path(agentx.__file__).with_name("example_weka.json")),
                     "--out", str(tmp_path / "replay.json"), "--concurrency", "2"])
    assert exc.value.code == 2

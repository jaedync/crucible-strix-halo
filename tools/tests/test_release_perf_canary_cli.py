"""CPU contracts for the release canary. The HTTP server never loads a model."""
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
from typing import ClassVar

import pytest

from tools import release_perf_canary as canary


@pytest.mark.parametrize("metric,boundary,bad", [
    ("prefill_tok_s", 97, 96.99), ("ttft_s", 103, 103.01),
    ("decode_c1_tok_s", 97, 96.99), ("decode_c4_tok_s", 97, 96.99),
])
def test_threshold(metric, boundary, bad):
    ref = dict.fromkeys(canary.METRICS, 100)
    assert not canary.regressions(ref, dict(ref, **{metric: boundary}), 3.0)
    assert canary.regressions(ref, dict(ref, **{metric: bad}), 3.0) == [metric]
    assert not canary.regressions(ref, dict(ref, **{metric: bad}), 3.1)


@pytest.mark.parametrize("bad", [None, True, 0, -1, float("inf"), float("nan"), "99"])
def test_missing_or_invalid_never_passes(bad):
    ref = dict.fromkeys(canary.METRICS, 100)
    damaged = dict(ref, ttft_s=bad)
    del damaged["decode_c4_tok_s"]
    for left, right in [(damaged, ref), (ref, damaged)]:
        assert set(canary.regressions(left, right, 3)) == {"ttft_s", "decode_c4_tok_s"}


def test_exact_salted_prompts():
    encode = lambda s: list(s.encode())
    body = list(range(263000))
    for length in (30720, 122880, 262144):
        prompt = canary.prompt(encode, body, length, 2)
        assert len(prompt) == length
        assert prompt == canary.prompt(encode, body, length, 2)
        assert prompt[:64] != canary.prompt(encode, body, length, 3)[:64]
        assert prompt[-30:] == encode(canary.bench_prompts.TASKS["code"])[-30:]


@pytest.fixture
def server(monkeypatch):
    # Rendezvous after each client's first ID, not a fixed delay in the mock.
    # Queue the whole wave before any handler waits for its peers.
    class WaveServer(ThreadingHTTPServer):
        request_queue_size = 32

    barriers = {n: threading.Barrier(n, timeout=60) for n in (4, 8)}
    observe = canary.bench_http._observe
    monkeypatch.setattr(canary.bench_parity, "MIN_WINDOW_S", 0)

    def synced(choice, now, ids, events, tools):
        observe(choice, now, ids, events, tools)
        if len(ids) == 1 and choice.get("text", "").startswith("parallel"):
            barriers[int(choice["text"][-1])].wait()

    monkeypatch.setattr(canary.bench_http, "_observe", synced)

    class Mock(BaseHTTPRequestHandler):
        calls: ClassVar[list] = []
        sessions = 4
        kv_pool = False
        parity_calls: ClassVar[list] = []
        cold_rates = iter([777, 120, 900, 125])
        fault = None
        primed = False
        model = "qwen4-35b-a3b"

        def log_message(self, *args):
            pass

        def reply(self, obj):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode())

        def do_GET(self):
            if self.path.startswith("/v1/crucible/trace?since="):
                count, spec, *_ = self.parity_calls[-1]
                width = 1 if self.fault == "serial" else count
                step = {"t_start": time.monotonic(), "op": "verify_step" if spec else "step",
                            "request_ids": list(range(width))}
                steps = [step] * 2
                if self.fault == "edge-draft" and spec and count > 1:
                    steps.extend(dict(step, request_ids=[i]) for i in range(count) for _ in range(2))
                return self.reply({"data": steps})
            counts = {} if self.sessions is None else {"sessions": self.sessions}
            data = {
                "/health": {"status": "ok", "context": 300000, **counts},
                "/v1/crucible/version": {"version": "1.2.3", "commit": "a" * 40},
                "/v1/identity": {"model": {"kv_pool": self.kv_pool},
                                 "effective_runtime_flags": {"crucible_exact": True, "dflash_enabled": True}},
                "/v1/crucible/kv-pool": {"schema_version": 1, "supported": self.fault != "flat", "model": self.model,
                                             "pages": {"page_tokens": 64}, "stats": {"prefix_hits": 4}},
            }
            self.reply(data[self.path])

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                return self.reply({"tokens": list(req["content"].encode())})
            assert self.path == "/v1/completions"
            assert req["stream"] and req["stream_options"]["include_usage"] and req["return_token_ids"]
            assert req["model"] == self.model
            p, n = len(req["prompt"]), req["max_tokens"]
            cold = req["cache_control"] == "refresh"
            self.calls.append((req["cache_control"], p, n, req["prompt"][:60]))
            if cold:
                Mock.primed = False
                cached = int(self.fault == "hit")
            else:
                if Mock.primed and self.fault == "partial-hit":
                    cached = 64
                else:
                    cached = p - 64 if Mock.primed and self.fault != "miss" else 0
                Mock.primed = True
            rate = next(self.cold_rates) if cold else 20
            if self.fault == "no-rate":
                rate = None
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(**packet):
                self.wfile.write(b"data: " + json.dumps(packet).encode() + b"\n\n")

            rid = self.headers["X-Client-Request-Id"]
            count = int(rid[1]) if rid.startswith(("c4-", "c8-")) else 1
            if "spec" in req:
                self.parity_calls.append((count, req["spec"], req["seed"], req["temperature"], req["prompt"]))
            for i in range(n):
                token_text = f"parallel{count}" if count > 1 else ""
                if self.fault == "timings-token":
                    token_text = "timings" if count == 1 else token_text
                wrong = self.fault == "diverge" and i == 39 and rid == "c4-3" and req.get("spec") == 0
                emit(choices=[{"token_id": 999 if wrong else i, "text": token_text, "finish_reason": None}],
                     **({"timings": None} if self.fault == "timings-token" else {}))
            emit(choices=[{"finish_reason": "length", "text": ""}])
            draft = {"draft_n": 5, "draft_rounds": 2} if req.get("spec") and self.fault != "no-spec" else {}
            emit(choices=[], timings=dict(prompt_per_second=rate, prompt_n=p - cached, cache_n=cached, **draft),
                 usage={"prompt_tokens": p + int(self.fault == "length"), "completion_tokens": n,
                            "prompt_tokens_details": {"cached_tokens": cached}})
            if self.fault != "truncated":
                self.wfile.write(b"data: [DONE]\n\n")

    with WaveServer((str(IPv4Address(socket.INADDR_LOOPBACK)), 0), Mock) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield Mock, ["--models", "qwen4", "--port", f"qwen4={httpd.server_port}",
                         "--hardware", "test GPU", "--lengths", "30720", "--decode-tokens", "8"]
        finally:
            httpd.shutdown()
            thread.join()


def test_sse_cli_round_trip(server, tmp_path, capsys):
    mock, args = server
    path = tmp_path / "baseline.json"
    assert canary.main(args + ["--record-baseline", str(path)]) == 0
    report = json.loads(path.read_text())
    assert report["hardware"] == "test GPU" and report["date"] and report["commit"] and report["version"]
    assert report["argv"] == canary.sanitize_argv(args + ["--record-baseline", str(path)])
    row = report["results"]["qwen4"]["30720"]
    assert row["metrics"]["prefill_tok_s"] == 125
    assert all(row["metrics"][k] > 0 for k in canary.METRICS)
    assert len(row["runs"]) == 3 and row["runs"][0]["pool"]["stats"]["prefix_hits"] == 4
    assert len(mock.calls) == 28
    for i in range(0, 28, 7):
        cold, prime, *warm = mock.calls[i:i+7]
        assert cold[:3] == ("refresh", 30720, 1)
        assert prime == ("auto", 30720 - 64, 1, cold[3])
        assert warm == [("auto", 30720, 8, cold[3])] * 5
    assert len({tuple(call[3]) for call in mock.calls}) == 4
    mock.cold_rates = iter([123] * 4)
    row["metrics"]["prefill_tok_s"] = 200
    path.write_text(json.dumps(report))
    result = tmp_path / "failed.json"
    assert canary.main(args + ["--baseline", str(path), "--output", str(result)]) == 1
    assert json.loads(result.read_text())["status"] == 1
    assert canary.main(args + ["--baseline", str(result)]) == 2
    out = capsys.readouterr().out
    assert "qwen4" in out and "prefill_tok_s" in out and "FAIL" in out


@pytest.mark.parametrize("family", list(canary.MODELS))
def test_long_context_per_family(server, family, tmp_path):
    mock, args = server
    mock.model = canary.MODELS[family]
    args[1] = family
    args[3] = args[3].replace("qwen4", family)
    length = 262144 if family == "flashnext" else 122880
    args[args.index("--lengths") + 1] = str(length)
    path = tmp_path / f"{family}.json"
    assert canary.main(args + ["--runs", "1", "--output", str(path)]) == 0
    row = json.loads(path.read_text())["results"][family][str(length)]
    assert row["model"] == mock.model and row["metrics"]["prefill_tok_s"] == 120
    assert len(row["runs"][0]["c4"]["cached_tokens"]) == 4
    assert all(p == length for policy, p, *_ in mock.calls if policy == "refresh")


@pytest.mark.parametrize("fault", ["hit", "miss", "partial-hit", "length", "truncated", "flat", "no-rate"])
def test_bad_stream_cannot_create_baseline(server, tmp_path, fault):
    mock, args = server
    mock.fault = fault
    path = tmp_path / "bad.json"
    assert canary.main(args + ["--record-baseline", str(path)]) == 2
    assert not path.exists()


def test_generated_timings_token_and_null_timings_field(server, tmp_path):
    mock, args = server
    mock.fault = "timings-token"
    path = tmp_path / "timings-token.json"
    assert canary.main(args + ["--runs", "1", "--output", str(path)]) == 0
    assert path.exists()


def test_baseline_validated_before_server_requests(server, tmp_path):
    mock, args = server
    bad = tmp_path / "bad-baseline.json"
    bad.write_text(json.dumps({
        "schema": True, "status": 0, "hardware": "test GPU", "decode_tokens": 8, "results": {},
    }))
    assert canary.main(args + ["--baseline", str(bad)]) == 2
    assert not mock.calls
    bad_runs = tmp_path / "bad-runs.json"
    bad_runs.write_text(json.dumps({
        "schema": 1, "status": 0, "hardware": "test GPU", "decode_tokens": 8,
        "results": {"qwen4": {"30720": {"model": "qwen4-35b-a3b", "runs": []}}},
    }))
    assert canary.main(args + ["--baseline", str(bad_runs)]) == 2
    assert not mock.calls


def test_exact_threshold_decimal_and_missing_cell(capsys):
    ref = dict.fromkeys(canary.METRICS, 0.1)
    assert not canary.regressions(ref, dict(ref, ttft_s=0.103, decode_c1_tok_s=0.097), 3)
    report = {"results": {"glm5next": {"122880": {"metrics": ref}}}}
    assert canary.table(report, {"results": {}}, 3) == 1
    assert capsys.readouterr().out.count("FAIL") == 4


def test_paired_inputs_and_noisy_rates(capsys):
    def report(scale=1, prompt="source"):
        rates = {k: 100 * scale for k in canary.METRICS}
        row = {"model": "test", "metrics": rates, "runs": [{"prompt_hash": prompt}]}
        return {"results": {"flashnext": {"30720": row}}}

    assert canary.table(report(0.99), report(), 3) == 0
    assert capsys.readouterr().out.count("PASS") == 4
    with pytest.raises(ValueError, match="prompts"):
        canary.table(report(prompt="other"), report(), 3)


def test_model_matrix():
    ports = [arg for i, name in enumerate(canary.MODELS) for arg in ("--port", f"{name}={9000+i}")]
    args = canary.parse(["--hardware", "test", "--models", "all", *ports])
    assert len(args.models) == 8 and args.runs == 3 and tuple(args.lengths) == (30720, 122880)
    with pytest.raises(SystemExit):
        canary.parse(["--hardware", "test", "--models", "all", *ports[:-2]])


def test_common_window_excludes_staggered_starts():
    rows = [{"start": 0, "events": [1, 2, 4, 5, 6, 7, 8], "end": 9} for _ in range(3)]
    rows.append({"start": 0, "events": [4, 5, 6, 7], "end": 8})
    assert canary.bench_parity.score(rows)["steady_tok_s"] == 4
    rows[-1] = {"start": 0, "events": [8, 9, 10], "end": 11}
    with pytest.raises(ValueError, match="interval"):
        canary.bench_parity.score(rows)


def test_spill_gate_checks_every_plugin(tmp_path):
    a, b = (tmp_path / name for name in ("a.json", "b.json"))
    a.write_text(json.dumps({"kernels": {"shared": {"vgpr": 99}}}))
    canary.check_spills([a])
    b.write_text(json.dumps({"kernels": {"shared": {"sgpr_spill": 1}}}))
    with pytest.raises(ValueError, match="spill"):
        canary.check_spills([a, b])
    assert canary.main(["--models", "qwen4", "--port", "qwen4=9999", "--hardware", "test GPU",
                        "--plugins", str(a), str(b)]) == 2


def test_short_c8_and_legacy_baseline(server, tmp_path):
    mock, args = server
    args[args.index("30720")] = "4096"
    args += ["--concurrency", "8", "--runs", "1"]
    path = tmp_path / "c8.json"
    assert canary.main(args) == 2 and not mock.calls
    mock.sessions = 8
    assert canary.main(args + ["--record-baseline", str(path)]) == 0
    report = json.loads(path.read_text())
    row = report["results"]["qwen4"]["4096"]
    assert len(row["runs"][0]["c8"]["cached_tokens"]) == 8
    assert row["metrics"]["decode_c8_tok_s"] > 0
    ref = dict.fromkeys(canary.METRICS, 100)
    assert canary.regressions(ref, ref, 3) == []
    assert canary.regressions(ref, dict(ref, decode_c8_tok_s=90), 3) == ["decode_c8_tok_s"]
    row["metrics"].pop("decode_c8_tok_s")
    path.write_text(json.dumps(report))
    assert canary.main(args + ["--baseline", str(path)]) != 0


def test_paged_server_without_a_session_count(server, capsys):
    mock, args = server
    args += ["--runs", "1"]
    mock.sessions = None
    assert canary.main(args) == 2 and not mock.calls
    assert "at least 4 slots" in capsys.readouterr().err
    mock.kv_pool = True
    assert canary.main(args) == 0
    # A reported count still has to hold the matrix.
    mock.sessions = 3
    assert canary.main(args) == 2


@pytest.mark.parametrize("family", canary.MODELS)
def test_parity_matrix(server, tmp_path, family):
    mock, args = server
    mock.sessions = 8
    mock.model = canary.MODELS[family]
    args[1] = family
    args[3] = args[3].replace("qwen4", family)
    path = tmp_path / "parity.json"
    assert canary.main(args + ["--parity-only", "--concurrency", "8", "--output", str(path)]) == 0
    calls = mock.parity_calls
    assert len(calls) == 26
    assert all(seed == 42 and temp == 0 and prompt == calls[0][-1] for _, _, seed, temp, prompt in calls)
    assert {(c, spec) for c, spec, *_ in calls} == {(c, s) for c in [1, 4, 8] for s in [0, 3]}
    row = json.loads(path.read_text())["parity"][family]
    assert row["token_digest"] == canary.bench_http.digest(list(range(8)))
    assert len(row["arms"]) == 6
    if family == "muse_glimmer":
        assert row["arms"][-1]["verification"] == "serial"
        assert "full_width_proposals_min" not in row["arms"][-1]
    assert [arm["ar_rows"] for arm in row["arms"] if arm["spec"] == 0] == [1, 4, 8]


@pytest.mark.parametrize("fault,diagnostic", [("diverge", "token 39"), ("no-spec", "draft"),
                                        ("serial", "width"), ("edge-draft", "full-width")])
def test_parity_fails_closed(server, capsys, fault, diagnostic):
    mock, args = server
    mock.fault = fault
    args[args.index("8")] = "64"
    assert canary.main(args + ["--parity-only"]) != 0
    assert diagnostic in capsys.readouterr().err
    if fault == "diverge":
        assert all(spec == 0 for _, spec, *_ in mock.parity_calls)


@pytest.mark.parametrize("op", ["step", "verify_step"])
def test_drafts_only_on_narrow_commands_do_not_prove_c8(op):
    # Qwen counts pure AR commands as rounds even when no proposal ran.
    def entry(ids, cmd="verify_step"):
        return {"t_start": 1, "op": cmd, "request_ids": list(ids)}

    trace = [entry(range(4))] * 2 + [entry(range(8), op)] * 125 + [entry(range(4, 8))] * 2

    class Client:
        def json(self, path):
            return {"data": trace}

    rows = [{"start": 0, "draft_n": 2, "draft_rounds": 127} for _ in range(8)]
    with pytest.raises(ValueError, match="full-width"):
        canary.decode_evidence(Client(), rows, 3)


@pytest.mark.parametrize("mode", [[], ["--parity-only"]])
def test_wrong_server_commit_fails_before_measurement(server, mode):
    mock, args = server
    assert canary.main(args + mode + ["--expect-commit", "b" * 40]) == 2
    assert not mock.calls


def test_divergence_stops_sibling_streams(monkeypatch):
    stopped = threading.Event()

    def lane(client, ids, cap, phase, index, gate, **kw):
        gate.wait(timeout=5)
        if index == 1:
            raise ValueError("token 39")
        if kw.get("cancel") and kw["cancel"].wait(timeout=5):
            stopped.set()

    monkeypatch.setattr(canary, "complete", lane)
    with pytest.raises(ValueError, match="token 39"):
        canary.wave(None, [1], 2, 128, spec=3)
    assert stopped.is_set()


def test_pre_barrier_failure_aborts_barrier_immediately(monkeypatch):
    def lane(client, ids, cap, phase, index, gate, **kw):
        if index == 0:
            raise ValueError("pre-barrier failure")
        gate.wait(timeout=60)

    monkeypatch.setattr(canary, "complete", lane)
    start = time.monotonic()
    with pytest.raises(ValueError, match="pre-barrier failure"):
        canary.wave(None, [1], 2, 8, spec=0)
    assert time.monotonic() - start < 5.0


def test_parity_spec_max_concurrency_and_tight_proposal_bound(server, tmp_path):
    mock, args = server
    mock.sessions = 8
    mock.model = canary.MODELS["nemochonk"]
    args[1] = "nemochonk"
    args[3] = args[3].replace("qwen4", "nemochonk")
    path = tmp_path / "nano-shipping-parity.json"
    assert canary.main(args + ["--parity-only", "--concurrency", "8",
                               "--parity-spec-max-concurrency", "4", "--output", str(path)]) == 0
    arms = json.loads(path.read_text())["parity"]["nemochonk"]["arms"]
    assert {(a["concurrency"], a["spec"]) for a in arms} == {(1, 0), (4, 0), (8, 0), (1, 3), (4, 3)}

    # With spec=3 and --lookup 0 on non-Nano models, max narrow proposals is 3 (not hardcoded 7).
    trace = [{"t_start": 1, "op": "verify_step", "request_ids": list(range(4))}] * 4
    trace += [{"t_start": 1, "op": "verify_step", "request_ids": list(range(8))}] * 10

    class Client:
        model = canary.MODELS["qwen4"]

        def json(self, p):
            return {"data": trace}

    # 16 narrow slot-steps * 3 = 48 max narrow proposals; 80 total proposals proves >= 32 full-width proposals.
    rows = [{"start": 0, "draft_n": 10, "draft_rounds": 12} for _ in range(8)]
    ev = canary.decode_evidence(Client(), rows, 3)
    assert ev["full_width_proposals_min"] == 32

    # Nano C=1 tree emits up to TreeRows(min(spec, 5)) - 1 = 6 at spec=4 and 7 at spec=5.
    class NanoClient:
        model = canary.MODELS["nemochonk"]

        def json(self, p):
            return {"data": [{"t_start": 1, "op": "spec_step", "request_ids": [0]}] * 4}

    assert canary.decode_evidence(NanoClient(), [{"start": 0, "draft_n": 24, "draft_rounds": 4}], 4)["full_width_proposals_min"] == 24
    assert canary.decode_evidence(NanoClient(), [{"start": 0, "draft_n": 28, "draft_rounds": 4}], 5)["full_width_proposals_min"] == 28


def test_canary_argv_sanitizes_home_paths():
    fake_home = "/" + "home" + "/alice"
    redacted = canary.sanitize_argv(["--baseline", f"{fake_home}/baseline.json", "--hardware", "gfx1151"])
    assert redacted == ["--baseline", "<HOME>/baseline.json", "--hardware", "gfx1151"]

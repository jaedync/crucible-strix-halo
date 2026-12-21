"""Offline OpenAI streams and paged KV telemetry for the churn gate."""
import json
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tools import kv_churn_soak as soak


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, mime="application/json"):
        raw = json.dumps(data).encode() if isinstance(data, dict) else data
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/models":
            return self.send({"data": [{"id": "mock"}]})
        assert self.path == "/v1/crucible/kv-pool"
        s = self.server
        active = int(bool(s.calls) and s.fault == "leak")
        pages = dict(total_pages=64, active_unique_pages=active, active_shared_pages=0,
                     cold_cached_pages=8, spilling_pages=0, free_pages=56-active)
        if s.fault == "missing":
            del pages["active_unique_pages"]
        if s.fault == "balance" or (s.fault == "mid-wave" and len(s.calls) == 6):
            pages["free_pages"] += 1
        spill = dict(enabled=s.fault != "disabled", pending_bytes=0,
                     pages_spilled_total=10 + int(len(s.calls) > 6 and s.fault != "no-spill"),
                     pages_reloaded_total=7 + int(len(s.calls) > 12 and s.fault != "no-reload"))
        self.send(dict(supported=s.fault != "flat", schema_version=1, pages=pages, spill=spill))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] == "mock"
        if self.path == "/tokenize":
            return self.send(dict(tokens=[3] * (len(body["content"]) // 4)))
        assert self.path == "/v1/chat/completions"
        assert body["stream"] and body["stream_options"]["include_usage"] and body["return_token_ids"]
        s = self.server
        messages = body["messages"]
        with s.lock:
            n = len(s.calls)
            s.calls.append(messages)
        # All agents must overlap on the wire before the first wave can finish.
        if n < s.barrier.parties:
            s.barrier.wait(timeout=15)
        prefix = len(messages[0]["content"]) // 4 if messages[0]["role"] == "system" else 0
        cached = 0 if n < s.barrier.parties or s.fault == "cold" else max(0, prefix - 64)
        if s.fault == "partial" and n >= s.barrier.parties:
            cached = 64
        prompt = sum(len(m.get("content") or "") for m in messages) // 4 + 32
        usage = dict(prompt_tokens=prompt, completion_tokens=3, prompt_tokens_details=dict(cached_tokens=cached))
        if s.fault == "usage":
            usage.pop("prompt_tokens_details")
        packets = [dict(choices=[dict(index=0, token_id=i, delta=dict(content="yes"))]) for i in range(3)]
        packets += [dict(choices=[dict(index=0, finish_reason="length", delta={})]), dict(usage=usage, choices=[])]
        data = "".join(f"data: {json.dumps(p)}\n\n" for p in packets)
        if s.fault != "truncated":
            data += "data: [DONE]\n\n"
        self.send(data.encode(), "text/event-stream")


@pytest.fixture
def server():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as s:
        s.barrier = threading.Barrier(6)
        s.calls, s.fault, s.lock = [], None, threading.Lock()
        thread = threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield s
        finally:
            s.shutdown()
            thread.join()


def run(server, *extra):
    return soak.main(["--url", f"http://127.0.0.1:{server.server_port}", "--agents", "6", "--rounds", "4",
                      "--min-prefix", "256", "--max-prefix", "512", "--tool-tokens", "80",
                      "--decode-tokens", "3", "--drain-timeout", "0", *extra])


def test_default_cli_workload(server):
    server.barrier = threading.Barrier(8)
    result = subprocess.run([sys.executable, str(Path(soak.__file__)), "--url",
                             f"http://127.0.0.1:{server.server_port}", "--require-ssd"],
                            timeout=60, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["requests"] == 58 and report["resumes"] == 6
    systems = [m[0]["content"] for m in server.calls[:8] if m[0]["role"] == "system"]
    assert sorted(len(text) // 4 for text in systems) == [16384] * 3 + [81920] * 3
    assert all(2048 <= len(m[-1]["content"]) // 4 < 2100 for m in server.calls)
    # The fork uses only a previously seen system prefix. A paused lane retains its history.
    fork = next(m for m in server.calls[8:15] if m[0]["role"] == "system" and len(m) == 4)
    original = next(m for m in server.calls[:8] if "agent_5/" in m[-3]["content"])
    assert fork[0] != original[0] and fork[0]["content"] in systems
    paused = [m for m in server.calls if "agent_0/part_0" in m[-3]["content"]]
    assert len(paused) == 1
    assert not any(m[:4] == paused[0] for m in server.calls[8:15])
    assert any(m[:4] == paused[0] for m in server.calls[15:22])


def test_concurrent_churn(server, capsys):
    assert run(server, "--require-ssd") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["requests"] == len(server.calls) and report["resumes"] >= 1
    assert report["pages_spilled"] == report["pages_reloaded"] == 1
    assert report["active_pages"] == 0 and report["itl_p95_ms"] >= 0
    first = server.calls[:6]
    systems = [m[0]["content"] for m in first if m[0]["role"] == "system"]
    assert len(set(systems)) < len(systems) and max(map(len, systems)) >= 2000
    assert any(sum(len(x.get("content") or "") for x in m) < 1024 for m in first)
    assert len({m[-1]["content"].split("\n", 1)[1] for m in server.calls}) == len(server.calls)
    assert any(x.get("content") == "yesyesyes" for m in server.calls for x in m)
    assert any(m[:len(old)] == old for m in server.calls[6:] for old in first)


@pytest.mark.parametrize("fault,reason", [
    ("cold", "cold"), ("partial", "partial"), ("leak", "active_pages"), ("missing", "active_unique_pages"),
    ("mid-wave", "accounting"), ("balance", "accounting"), ("truncated", "truncated"), ("usage", "cache count"),
    ("no-reload", "reload"), ("no-spill", "spill"), ("disabled", "state-dir"), ("flat", "paged"),
])
def test_fails_closed(server, capsys, fault, reason):
    server.fault = fault
    assert run(server, "--require-ssd") == 1
    assert reason in capsys.readouterr().err.lower()


def test_ram_only(server):
    server.fault = "disabled"
    assert run(server) == 0


def test_one_starved_agent_fails(server, monkeypatch, capsys):
    receive = soak.bench_http.receive
    delayed = threading.Event()

    def slow(*args, **kwargs):
        reply = receive(*args, **kwargs)
        if not delayed.is_set():
            delayed.set()
            reply["events"] = [0.0, 1.5, 3.0]
        return reply

    monkeypatch.setattr(soak.bench_http, "receive", slow)
    assert run(server, "--max-itl-ms", "1000") == 1
    assert "p95" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("args", [["--max-itl-ms", "nan"], ["--rounds", "2"], ["--agents", "0"],
                                  ["--url", "http://localhost:8790"]])
def test_invalid_config(args):
    with pytest.raises(SystemExit, match="2"):
        soak.main(args)

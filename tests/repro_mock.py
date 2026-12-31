"""A loopback Crucible fixture with synthetic token events and a separate sysfs tree."""
import hashlib
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tools.repro import bench_power


def packets(tokens, *, prompt=3, cached=0, finish="length", thinking=False, calls=()):
    result = [{"choices": [{"delta": {"role": "assistant", "content": ""}}]}]
    for token in tokens:
        result.append({"choices": [{"delta": {"content": "x"}, "token_id": token}]})
    for call in calls:
        result.append({"choices": [{"delta": {"tool_calls": [call]}}]})
    usage = {"prompt_tokens": prompt, "completion_tokens": len(tokens),
             "prompt_tokens_details": {"cached_tokens": cached}}
    if thinking:
        usage["completion_tokens_details"] = {"reasoning_tokens": 1}
    return [*result, {"choices": [{"delta": {}, "finish_reason": finish}]}, {"choices": [], "usage": usage}]


def wire(events):
    return [*(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events), b"data: [DONE]\n\n"]


def fixture(body):
    return packets(range(body["max_tokens"]), thinking=body["enable_thinking"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    def send_json(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/health":
            counts = {} if self.server.sessions is None else {"sessions": self.server.sessions}
            self.send_json({"status": "ok", "context": 16384, **counts})
        elif self.path == "/v1/identity":
            self.send_json({"model": {"kv_pool": self.server.kv_pool}})
        elif self.path == "/v1/models":
            self.send_json({"data": [{"id": "bench"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            key = json.dumps(body["messages"]).encode()
            self.send_json({"tokens": list(hashlib.sha256(key).digest()[:3])})
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if self.headers["X-Client-Request-Id"] == "warm":
            events = packets([40, 41], finish="stop")
        else:
            self.server.calls.append(body)
            events = self.server.respond(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.writelines(wire(events))


@contextmanager
def local_server(tmp_path, monkeypatch, respond=fixture, watts=120):
    monkeypatch.setenv("CRUCIBLE_BENCH_SYSFS", str(tmp_path))
    monkeypatch.setattr(bench_power, "STABLE_SECONDS", 0)
    profile = tmp_path / "firmware/acpi/platform_profile"
    profile.parent.mkdir(parents=True, exist_ok=True)
    profile.write_text("performance")
    device = tmp_path / "class/drm/card0/device"
    ppt = device / "hwmon/hwmon1/power1_average"
    ppt.parent.mkdir(parents=True, exist_ok=True)
    (device / "vendor").write_text("0x1002")
    (device / "pp_dpm_sclk").write_text("1: 2350Mhz *")
    ppt.write_text(str(watts * 1000000))
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.calls, server.respond, server.ppt = [], respond, ppt
        server.sessions, server.kv_pool = 16, False
        server.args = ["--live", "--port", str(server.server_port), "--model", "bench", "--build", "mock",
                       "--pack", "sample", "--out", str(tmp_path / "run")]
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()

"""The RPC server of the test process: the Rust binary calls the test's Python objects (one thread per Rust thread).

Each helper is one attribute access or call of server/http.py, with the same getattr defaults, so the Rust server sees
the fakes as the Python Service sees them."""
import base64
import json
import os
import queue
import select
import socket
import sys
import threading
from email.message import Message

from server import api
from server.tests.rust_parity.codec import OBJECTS, decode, encode, failure

CANARY_HEADER = "X-Crucible-Rust"


def _legacy_vocab():
    return sys.modules["server.http"].LEGACY_MODEL.vocab


def _session_counts(backend):
    counts = getattr(backend, "session_counts", None)
    if not callable(counts):
        return {"missing": True}
    return {"ok": encode(counts())}


def _closed_think_ids(tokenizer, reasoning, ids):
    canonical = getattr(tokenizer, "closed_think_ids", None)
    return None if canonical is None else list(canonical(reasoning, ids))


def _optional_call(name):
    def call(tokenizer, *args):
        function = getattr(tokenizer, name, None)
        return None if function is None else function(*args)
    return call


def _end_of_turn_text_ids(tokenizer, token):
    function = getattr(tokenizer, "end_of_turn_text_ids", None)
    if function is None:
        return None
    ids = function(token)
    return None if ids is None else list(ids)


def _shared_prefix_tokens(tokenizer, request, ids):
    return getattr(tokenizer, "shared_prefix_tokens", lambda request, ids: 0)(request, ids)


def _render_prompt(tokenizer, request):
    render = getattr(tokenizer, "render_prompt", None)
    if render is None:
        return None
    text, restore = render(request)
    return [text, dict(restore or {})]


def _next_prompt_ids(tokenizer, request):
    """tool_tail.next_prompt_ids after the message is in the request."""
    if getattr(tokenizer, "qwen4", False) and hasattr(tokenizer, "encode_chat"):
        return list(tokenizer.encode_chat(request, add_generation_prompt=False))
    return list(tokenizer.encode_prompt(*tokenizer.render_prompt(request, add_generation_prompt=False)))


def _set_turn(job, key, value):
    turn = getattr(job, "turn", None)
    if isinstance(turn, dict):
        turn[key] = value


def _key_check(gate, pairs):
    headers = Message()
    for name, value in pairs:
        headers[name] = value
    gate.check(headers)


def _encode_images(tokenizer, request):
    ids, offsets = tokenizer.encode_images(request)
    return [list(ids), list(offsets)]


def _setattr_none(obj, name):
    setattr(obj, name, None)


HELPERS = {
    "cancel": lambda job: job.cancelled.set(),
    "turn": lambda job: getattr(job, "turn", None),
    "set_turn": _set_turn,
    "getattr_none": lambda obj, name: getattr(obj, name, None),
    "setattr_none": _setattr_none,
    "not_none": lambda obj, name: getattr(obj, name, None) is not None,
    "is_true": lambda obj, name: getattr(obj, name, False) is True,
    "has": hasattr,
    "submit": lambda backend, ids, request, options: backend.submit(ids, request, **options),
    "continue_job": lambda backend, first, ids, request, options: backend.continue_job(first, ids, request, **options),
    "trace_since": lambda backend, since: backend.trace.since(since),
    "model_vocab": lambda backend: getattr(backend, "model", sys.modules["server.http"].LEGACY_MODEL).vocab,
    "model_info_vocab": lambda backend: getattr(getattr(backend, "model_info", None), "vocab", _legacy_vocab()),
    "encode": lambda tokenizer, request: list(tokenizer.encode(request)),
    "encode_images": _encode_images,
    "render_chat": lambda tokenizer, request: tokenizer.render_chat(request),
    "render_prompt": _render_prompt,
    "call0": lambda obj, name: getattr(obj, name)(),
    "step": lambda tokenizer, stream, token: tokenizer.step(stream, token),
    "decode": lambda tokenizer, ids: tokenizer.decode(ids),
    "list_call": lambda obj, name: list(getattr(obj, name)()),
    "closed_think_ids": _closed_think_ids,
    "cache_prefix_tokens": lambda tokenizer, request, ids: tokenizer.cache_prefix_tokens(request, ids),
    "shared_prefix_tokens": _shared_prefix_tokens,
    "prefix_marks": _optional_call("prefix_marks"),
    "end_of_turn_text_ids": _end_of_turn_text_ids,
    "stop_ids": lambda tokenizer: list(getattr(tokenizer, "stop_ids", api.STOP_IDS)),
    "remember_output": _optional_call("remember_output"),
    "next_prompt_ids": _next_prompt_ids,
    "pending_add": lambda pending, ids: pending.add(ids),
    "pending_finish": lambda pending, entry: pending.finish(entry),
    "pending_running": lambda pending, ids: pending.running(ids),
    "entry_set": lambda entry: entry[1].set(),
    "entry_is_set": lambda entry: entry[1].is_set(),
    "entry_wait": lambda entry, seconds: entry[1].wait(seconds),
    "capture_record": lambda capture, tools, thinking, prompt_ids, output_ids: capture.record(
        tools=tools, thinking=thinking, prompt_ids=prompt_ids, output_ids=output_ids),
    "capture_draft": lambda capture, tools, thinking, events: capture.record_draft(
        tools=tools, thinking=thinking, events=events),
    "key_check": _key_check,
}
# Results that the Rust side keeps as a handle even when JSON could hold them.
HANDLE_RESULTS = {"submit", "continue_job", "pending_add"}


def client_gone(handler):
    """Handler.client_gone of server/http.py."""
    connection = getattr(handler, "connection", None)
    if not isinstance(connection, socket.socket):
        return False
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return bool(readable) and connection.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def conn_op(handler, method, args):
    """A call of the Rust handler on the test's handler object (an invoke() test)."""
    if method == "send_response":
        handler._rust_statuses += 1
        return handler.send_response(*args)
    if method == "send_header":
        name, value = args
        if name == CANARY_HEADER:
            handler._rust_canary += 1
            return None
        return handler.send_header(name, value)
    if method == "end_headers":
        return handler.end_headers()
    if method == "write":
        handler.wfile.write(base64.b64decode(args[0]))
        flush = getattr(handler.wfile, "flush", None)
        if flush is not None:
            flush()
        return None
    if method == "read":
        return base64.b64encode(handler.rfile.read(args[0])).decode()
    if method == "client_gone":
        return client_gone(handler)
    raise AttributeError(f"conn op {method}")


def dispatch(op):
    kind = op["op"]
    if kind == "emit":
        sys.modules["server.http"].metrics.emit(op["line"])
        return {"ok": None}
    if kind == "stderr":
        sys.stderr.write(op["text"])
        sys.stderr.flush()
        return {"ok": None}
    if kind == "next_event":
        job = OBJECTS.get(op["obj"])
        try:
            event = job.events.get(timeout=op["timeout"])
        except queue.Empty:
            return {"empty": True}
        return {"ok": encode(event)}
    if kind == "conn":
        return {"ok": encode(conn_op(OBJECTS.get(op["conn"]), op["method"], decode(op["args"])))}
    if kind == "startup":  # the watchdog of the Rust main() (rust_parity/startup.py)
        from server.tests.rust_parity.startup import watch
        return watch(op)
    if kind == "helper":
        name, obj = op["name"], OBJECTS.get(op["obj"])
        if name == "session_counts":
            return _session_counts(obj)
        result = HELPERS[name](obj, *decode(op["args"]))
        if name == "pending_running":  # each entry by handle: the Rust side waits on its event
            return {"ok": [encode(entry, force=True) for entry in result]}
        return {"ok": encode(result, force=name in HANDLE_RESULTS)}
    raise ValueError(f"unknown rpc op {kind}")


def serve_connection(connection):
    reader = connection.makefile("rb")
    with connection, reader:
        for line in reader:
            try:
                reply = dispatch(json.loads(line))
            except Exception as error:  # noqa: BLE001 (the error goes to the Rust caller, as the Python call raised it)
                reply = failure(error)
            # Raw text with "surrogatepass": a lone surrogate of a request comes back on its own (an escape of a high and
            # a low one would read as one character). The Rust side reads it as its stand-in (crucible_chat surrogates).
            connection.sendall(json.dumps(reply, separators=(",", ":"), ensure_ascii=False).encode("utf-8", "surrogatepass")
                               + b"\n")


class RpcServer:
    def __init__(self, path):
        self.path = path
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(path)
        self.listener.listen(64)
        threading.Thread(target=self.accept, daemon=True, name="rust-parity-rpc").start()

    def accept(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=serve_connection, args=(connection,), daemon=True).start()

    def close(self):
        self.listener.close()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

"""Local HTTP transport. Count token IDs, including empty text deltas."""
import errno
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from http.client import HTTPConnection, HTTPException
from itertools import count

from tools.release_perf_canary import packets, positive, sanitize_text
from tools.repro.bench_http import receive

CHAT = "/v1/chat/completions"
COMPLETE = "/v1/completions"
WIRE_ERRORS = (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, HTTPException, OverflowError)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def wait_for(check, seconds, error):
    deadline = time.monotonic() + seconds
    while True:
        value = check()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError(error)
        time.sleep(0.02)


def bounded(lines, deadline):
    # The server can keep a socket alive with SSE comments while a request makes no progress.
    for line in lines:
        if time.monotonic() >= deadline:
            raise TimeoutError("The stream exceeded its request deadline")
        yield line


def confirm(response, path, expected):
    if response.status != expected:
        error = response.read(2048).decode(errors="replace")
        raise ValueError(f"{path}: HTTP {response.status}, expected {expected}: {sanitize_text(error)[:400]}")


class RequestBarrier(threading.Barrier):
    """Release peers before the barrier and interrupt readers after it."""

    def __init__(self, width):
        super().__init__(width)
        self.sockets = set()
        self.lock = threading.Lock()

    @contextmanager
    def track(self, sock):
        with self.lock:
            self.sockets.add(sock)
        try:
            yield
        finally:
            with self.lock:
                self.sockets.discard(sock)

    def abort(self):
        super().abort()
        with self.lock:
            for sock in self.sockets:
                try:
                    # close() alone leaves the file object in HTTPResponse blocked on read.
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError as exc:
                    if exc.errno not in (errno.EBADF, errno.ENOTCONN):
                        raise


@contextmanager
def request_pool(width):
    barrier = RequestBarrier(width)
    pool = ThreadPoolExecutor(width)
    try:
        yield pool, barrier
    except BaseException as primary:
        # Let the server owner terminate its process before the lease escalates to SIGKILL.
        try:
            barrier.abort()
        except OSError as exc:
            primary.add_note(f"Cannot shut down a request socket: {exc.strerror}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown()


class Client:
    def __init__(self, port, model, timeout):
        self.port, self.model, self.timeout = port, model, timeout
        self.counter = count(1)
        self.prompts = {}

    @contextmanager
    def send(self, path, body=None, *, rid=None, barrier=None):
        payload = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
        headers = {"Content-Type": "application/json", "X-Client-Request-Id": rid or f"qual-{next(self.counter)}"}
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)) as conn:
            conn.connect()
            tracking = barrier.track(conn.sock) if isinstance(barrier, RequestBarrier) else nullcontext()
            with tracking:
                if barrier:
                    barrier.wait(timeout=self.timeout)
                start = time.monotonic()
                conn.request("GET" if body is None else "POST", path, payload, headers)
                yield conn, start

    @contextmanager
    def open(self, path, body=None, *, expected=200, **options):
        with self.send(path, body, **options) as (conn, start):
            with conn.getresponse() as reply:
                confirm(reply, path, expected)
                yield reply, start

    def json(self, path, body=None, **options):
        with self.open(path, body, **options) as (reply, _):
            return json.load(reply)

    def prompt(self, n, salt=0):
        # Unique leading tokens prevent accidental hits on unrelated measurements.
        if not self.prompts:
            source = "".join(f"int sample_{i}(int x) {{ return x + {i}; }}\n" for i in range(512))
            tokens = self.json("/tokenize", {"model": self.model, "content": source})["tokens"]
            require(len(tokens) > 256 and all(type(x) is int and x >= 0 for x in tokens), "Bad tokenizer IDs")
            self.prompts["body"] = tokens
        body = self.prompts["body"]
        return [1000 + salt] + (body * (n // len(body) + 1))[:n-1]

    def request(self, ids, cap, spec=0, cache="bypass"):
        return dict(model=self.model, prompt=ids, max_tokens=cap, temperature=0, seed=42, spec=spec,
                    ignore_eos=True, cache_control=cache, stream=True, return_token_ids=True,
                    stream_options={"include_usage": True}, crucible_metrics=True)

    def complete(self, ids, cap=1, spec=0, cache="bypass", **options):
        body = self.request(ids, cap, spec, cache)
        with self.open(COMPLETE, body, **options) as (reply, start):
            row = read_tokens(bounded(reply, start + self.timeout), start)
        require(row["prompt_tokens"] == len(ids), f"Expected {len(ids)} prompt tokens")
        require(len(row["ids"]) == cap and row["finish"] == "length", f"Expected {cap} generated IDs")
        if cache in ("bypass", "refresh"):
            require(row["cached_tokens"] == 0, f"{cache} used a cached prefix")
        return row

    def chat(self, messages, cap, *, cache="bypass", thinking=False):
        req = dict(model=self.model, messages=messages, max_tokens=cap, temperature=0, seed=42, spec=0,
                   enable_thinking=thinking, cache_control=cache, stream=True, return_token_ids=True,
                   stream_options={"include_usage": True}, ignore_eos=thinking)
        with self.open(CHAT, req) as (reply, start):
            row = read_tokens(bounded(reply, start + self.timeout), start, thinking)
        if cache == "bypass":
            require(row["cached_tokens"] == 0, "Chat bypass used a cached prefix")
        return row


def read_tokens(response, start, thinking=False):
    timings, ids = {}, []
    data = packets(response, timings, ids, None, "decode", None)
    row = receive(data, start, thinking, 42)
    require(timings["predicted_n"] == len(ids) and timings["cache_n"] == row["cached_tokens"]
            and timings["prompt_n"] + timings["cache_n"] == row["prompt_tokens"], "Inconsistent timings")
    if timings["prompt_n"]:
        require(positive(timings["prompt_per_second"]), "Missing prefill rate")
    row.update(ids=ids, timing=timings, ttft_ms=row["first_token_s"] * 1000)
    if len(ids) > 1:
        require(positive(timings["predicted_ms"]), "Missing decode time")
        row["decode_tok_s"] = 1000 * (len(ids) - 1) / timings["predicted_ms"]
    return row

"""The Rust binary in --test-rpc mode and its control socket."""
import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from threading import local as thread_slots

from server.tests.rust_parity.rpc import RpcServer

# Not CRUCIBLE_*: the run environment check of bench/suite refuses unknown CRUCIBLE_ keys.
BIN_ENV = "RUST_PARITY_SERVER_BIN"


# The constants of server/http.py that tests patch: the Rust server takes their current values with each call.
TUNABLES = ("POLL_SECONDS", "KEEPALIVE_SECONDS", "FIRST_EVENT_SECONDS", "NEXT_EVENT_SECONDS", "MAX_CONNECTIONS",
            "READ_DEADLINE_SECONDS", "HEAD_DEADLINE_SECONDS", "UNKEYED_PER_ADDRESS", "UNKEYED_ROOM_WAIT_SECONDS",
            "UNKEYED_GRACE_SECONDS", "WATCH_SECONDS")


def current_tunables():
    module = sys.modules["server.http"]
    return {name: getattr(module, name) for name in TUNABLES}


class RustDied(RuntimeError):
    """The Rust binary closed its control socket: it crashed or panicked. The test fails."""


class Binary:
    def __init__(self, path):
        self.dir = tempfile.mkdtemp(prefix="crs-")
        self.rpc = RpcServer(os.path.join(self.dir, "rpc"))
        self.control_path = os.path.join(self.dir, "control")
        # One binary serves the whole session (pytest_unconfigure ends it), so it does not carry the id of the test that
        # happened to start it: the per-test leak guard of conftest.py would kill it after that test.
        env = {name: value for name, value in os.environ.items() if name != "PYTEST_CURRENT_TEST"}
        self.process = subprocess.Popen([path, "--test-rpc", self.rpc.path, self.control_path],
                                        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                        env=dict(env, RUST_BACKTRACE="1"))
        ready = self.process.stdout.readline()
        if b"test-rpc ready" not in ready:
            self.process.kill()
            raise RustDied(f"the Rust binary did not start: {ready!r}")
        self.per_thread = thread_slots()
        atexit.register(self.close)

    @property
    def pid(self):
        return self.process.pid

    def served(self):
        """The requests that the binary handled so far (not a test call: CALLS stays)."""
        return self._call(dict(op="served"))["ok"]

    def call(self, **op):
        global CALLS
        CALLS += 1
        op["tunables"] = current_tunables()
        return self._call(op)

    def _call(self, op):
        connection = getattr(self.per_thread, "connection", None)
        if connection is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(self.control_path)
            connection = self.per_thread.connection = (sock, sock.makefile("rb"))
        sock, reader = connection
        sock.sendall(json.dumps(op, separators=(",", ":")).encode() + b"\n")
        line = reader.readline()
        if not line:
            self.per_thread.connection = None
            raise RustDied(f"the Rust binary closed the control socket (exit {self.process.poll()})")
        return json.loads(line)

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        self.rpc.close()
        shutil.rmtree(self.dir, ignore_errors=True)


# Control calls in this process: the plugin records how many each test made (the report counts the tests that
# reached the Rust binary).
CALLS = 0
_BINARY = None
_LOCK = threading.Lock()


def note_call():
    global CALLS
    CALLS += 1


def served():
    """The binary's served count, or None when no binary runs in this process yet."""
    with _LOCK:
        running = _BINARY if _BINARY is not None and _BINARY.process.poll() is None else None
    return None if running is None else running.served()


def close():
    with _LOCK:
        if _BINARY is not None:
            _BINARY.close()


def binary():
    global _BINARY
    with _LOCK:
        if _BINARY is None or _BINARY.process.poll() is not None:
            path = os.environ.get(BIN_ENV)
            if not path:
                raise RuntimeError(f"rust_parity: set {BIN_ENV} to the crucible-server binary")
            _BINARY = Binary(path)
        return _BINARY

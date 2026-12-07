"""server/__main__.py main() of the Rust binary (src/cli): the plugin puts rust_main in the place of main.

The Rust binary runs main() and calls back for each collaborator: the name of server/__main__.py (or the module that
main() imports it from) at call time, so a test's patch applies. The calls run in the thread that called main(), so
signal.signal works there and a KeyboardInterrupt of serve_forever reaches the Rust main() as in Python. Fail closed: an
unknown call or a lost connection fails the test; it never falls back to the Python main()."""
import argparse
import base64
import dataclasses
import importlib
import ipaddress
import json
import os
import shutil
import signal
import socket
import sys
from pathlib import Path

from server.tests.rust_parity.binary import RustDied, binary, note_call
from server.tests.rust_parity.codec import OBJECTS, encode


class NotParity(AssertionError):
    """A main() path that the adapter does not map. The test fails: it never runs on the Python main()."""


def _main():
    return sys.modules["server.__main__"]


def _module(name):
    return importlib.import_module(name)


# The functions of server/__main__.py before any test patch (the plugin imports this module at configure time).
ORIGINAL = {}


def record_originals(module):
    ORIGINAL["bind_server"] = module.bind_server


# The names that main() calls, resolved at call time as main() resolves them.
NAMES = {
    "ModelTokenizer": lambda: _main().ModelTokenizer,
    "EngineBackend": lambda: _main().EngineBackend,
    "BatchedEngineBackend": lambda: _module("server.batch_backend").BatchedEngineBackend,
    "DraftCapture": lambda: _module("server.draft_capture").DraftCapture,
    "VisionSettings": lambda: _module("server.vision").VisionSettings,
    "ServerDefaults.checked": lambda: _main().ServerDefaults.checked,
    "KeyGate": lambda: _main().KeyGate,
    "Service": lambda: _main().Service,
    "handler_for": lambda: _main().handler_for,
    "bind_server": lambda: _main().bind_server,
    "ThreadingHTTPServer": lambda: _main().ThreadingHTTPServer,
    "Ipv6Server": lambda: _main().Ipv6Server,
}
REFS = {
    "HY4_VISION": lambda: _module("server.vision").HY4_VISION,
    "QWEN_VISION": lambda: _module("server.vision").QWEN_VISION,
}


def arg(value):
    if isinstance(value, list):
        return [arg(item) for item in value]
    if isinstance(value, dict):
        if len(value) == 1:
            (tag, item), = value.items()
            if tag == "__obj__":
                return OBJECTS.get(item)
            if tag == "__tuple__":
                return tuple(arg(entry) for entry in item)
            if tag == "__path__":
                return Path(item)
            if tag == "__bytes__":
                return base64.b64decode(item)
            if tag == "__ip__":
                return ipaddress.ip_address(item)
            if tag == "__ref__":
                return REFS[item]()
        return {key: arg(item) for key, item in value.items()}
    return value


def _install_stop():
    def stop(_signal, _frame):
        # REPORT C #8: the first SIGTERM or SIGINT starts the stop; later ones are ignored.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt
    return OBJECTS.add((signal.signal(signal.SIGTERM, stop), signal.signal(signal.SIGINT, stop)))


def _restore_stop(message):
    old = OBJECTS.get(message["obj"])
    signal.signal(signal.SIGTERM, old[0])
    signal.signal(signal.SIGINT, old[1])


def _write(message):
    stream = getattr(sys, message["stream"])
    stream.write(message["text"])
    flush = getattr(stream, "flush", None)
    if flush is not None:
        flush()


def _set_log_engine_text(message):
    _main().metrics.LOG_ENGINE_TEXT = message["on"]


def _setattr(message):
    setattr(OBJECTS.get(message["obj"]), message["name"], arg(message["value"]))


def _new(message):
    if message["name"] not in NAMES:
        raise NotParity(f"main() called {message['name']}, which the adapter does not map")
    function = NAMES[message["name"]]()
    kwargs = {name: arg(value) for name, value in message["kwargs"]}
    return OBJECTS.add(function(*arg(message["args"]), **kwargs))


def _backend_fit(message):
    fit = _main().memory_fit.backend_fit(OBJECTS.get(message["obj"]))
    return dataclasses.asdict(fit) if fit else None


def _memory_holders_now(message):
    backend = OBJECTS.get(message["obj"])
    holders = _main().memory_fit.memory_holders_now(exclude={os.getpid(), backend.process.pid})
    if holders is None:
        return None
    return [[f"{h.pid}", f"{h.name}", float(h.rss), float(h.gtt)] for h in holders]


def _session_facts(message):
    """memory_fit.sessions_line's reads: counts()[1] and backend.context, each when it is an int."""
    backend = OBJECTS.get(message["obj"])
    counts = getattr(backend, "session_counts", None)
    context = getattr(backend, "context", None)
    sessions = counts()[1] if callable(counts) else None
    return [sessions if type(sessions) is int else None, context if type(context) is int else None]


def _update_check(message):
    _main().update_check.start(message["version"], label=message["label"], disabled=message["disabled"])


def _patched(message):
    name = message["name"]
    return getattr(_main(), name) is not ORIGINAL[name]


CALLS = {
    "write": _write,
    "env_pop": lambda message: os.environ.pop(message["name"], None),
    "env_set": lambda message: os.environ.__setitem__(message["name"], message["value"]),
    "container_markers": lambda message: [str(path) for path in _module("server.api_key").CONTAINER_MARKERS],
    "tower_fault": lambda message: _module("server.vision").tower_fault(arg(message["checkpoint"])),
    "log_engine_text": _set_log_engine_text,
    "install_stop": lambda message: _install_stop(),
    "restore_stop": _restore_stop,
    "new": _new,
    "getattr_str": lambda message: str(getattr(OBJECTS.get(message["obj"]), message["name"])),
    "setattr": _setattr,
    "method": lambda message: getattr(OBJECTS.get(message["obj"]), message["name"])(),
    "patched": _patched,
    "backend_fit": _backend_fit,
    "backend_output_sampling_ready": lambda message: bool(getattr(OBJECTS.get(message["obj"]), "output_sampling_ready", False)),
    "memory_holders_now": _memory_holders_now,
    "session_facts": _session_facts,
    "update_check": _update_check,
}


def raised(error):
    admission = _module("server.engine_messages").AdmissionRefused
    if isinstance(error, KeyboardInterrupt):
        kind = "keyboard"
    elif isinstance(error, admission):
        kind = "admission"
    elif isinstance(error, Exception):
        kind = "exception"
    else:
        kind = "base"
    return {"raised": {"class": kind, "kind": type(error).__name__, "text": str(error),
                       "capture_error": isinstance(error, (OSError, ValueError, RuntimeError)),
                       "handle": OBJECTS.add(error)}}


def run_call(message):
    name = message.get("call")
    if name not in CALLS:
        raise NotParity(f"the Rust main() made the call {name!r}, which the adapter does not map")
    try:
        return {"ok": encode(CALLS[name](message))}
    except NotParity:
        raise
    except BaseException as error:  # noqa: BLE001 (the Rust main() handles it as main() handles the Python exception)
        return raised(error)


def facts():
    return {"op": "main", "argv": [str(item) for item in sys.argv], "env": dict(os.environ), "cwd": os.getcwd(),
            "pid": os.getpid(), "uid": os.geteuid(),
            "root": str(Path(_main().__file__).resolve().parents[1]),
            "prog": argparse.ArgumentParser(add_help=False).prog,
            "columns": shutil.get_terminal_size().columns}


def rust_main():
    """main() of the Rust binary: the return value, SystemExit, or the exception that main() raises."""
    note_call()
    rust = binary()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(rust.control_path)
    reader = sock.makefile("rb")

    def send(value):
        sock.sendall(json.dumps(value, separators=(",", ":")).encode() + b"\n")

    pending = None
    with sock, reader:
        send(facts())
        while True:
            try:
                line = reader.readline()
            except KeyboardInterrupt as error:  # a signal between two calls: the next call raises it
                pending = error
                continue
            if not line:
                raise RustDied(f"the Rust binary closed the control socket of main() (exit {rust.process.poll()})")
            message = json.loads(line)
            if "done" in message:
                break
            if pending is not None:
                reply, pending = raised(pending), None
            else:
                reply = run_call(message)
            send(reply)
    done = message["done"]
    if pending is not None:
        raise pending
    if "return" in done:
        return done["return"]
    if "exit" in done:
        raise SystemExit(done["exit"])
    if "raise" in done:
        raise OBJECTS.get(done["raise"])
    kind, text = done["raise_new"]
    error = getattr(__import__("builtins"), kind, None)
    if isinstance(error, type) and issubclass(error, BaseException):
        raise error(text)
    raise RuntimeError(f"{kind}: {text}")


def _number(value):
    return value if type(value) in (int, float) else None


def _fatal(backend, server, op):
    fatal = backend.fatal
    return [bool(fatal), str(fatal), isinstance(fatal, str)]


def _last_event_at(backend, server, op):
    value = backend.last_event_at
    if _number(value) is None:
        raise TypeError(f"'>' not supported between instances of 'float' and '{type(value).__name__}'")
    return value


def _session_counts(backend, server, op):
    busy, total = backend.session_counts()
    return [str(busy), str(total)]


def _exit_code(backend, server, op):
    """sd_notify._exit_code(getattr(backend, "process", None)): the engine's exit code, or None."""
    process = getattr(backend, "process", None)
    if process is None:
        return None
    try:
        code = process.wait(timeout=op["seconds"])
    except Exception:  # noqa: BLE001 (still running, or a stand-in without wait: as sd_notify._exit_code)
        code = process.poll() if hasattr(process, "poll") else None
    return code if isinstance(code, int) else None


def _server_port(backend, server, op):
    port = getattr(server, "server_port", None)
    return str(port) if port else None


def _http_alive_at(backend, server, op):
    value = getattr(server, "http_alive_at", None)
    if value is not None and _number(value) is None:
        raise TypeError(f"unsupported operand type(s) for -: 'float' and '{type(value).__name__}'")
    return value


def _pid(backend, server, op):
    pid = backend.process.pid
    return pid if type(pid) is int else None


WATCH = {
    "fatal": _fatal,
    "ping_op": lambda backend, server, op: bool(backend.ping_op),
    "awaiting": lambda backend, server, op: bool(backend.awaiting),
    "pid": _pid,
    "last_event_at": _last_event_at,
    "session_counts": _session_counts,
    "exit_code": _exit_code,
    "server_port": _server_port,
    "http_alive_at": _http_alive_at,
    "shutdown": lambda backend, server, op: server.shutdown(),
}


def watch(op):
    """The watchdog's reads of the backend and the server (sd_notify.Watchdog.tick), from the Rust watchdog thread."""
    backend, server = OBJECTS.get(op["backend"]), OBJECTS.get(op["server"])
    try:
        return {"ok": encode(WATCH[op["what"]](backend, server, op))}
    except Exception as error:  # noqa: BLE001 (the watchdog logs it, as Watchdog._run does)
        return {"fault": [type(error).__name__, str(error)]}


ENTRY = "raise SystemExit(main())"


def wrap_module_entry(module):
    """runpy.run_module("server.__main__", run_name="__main__"): the module guard calls the Rust main()."""
    loader = module.__spec__.loader
    original = loader.get_code

    def get_code(name):
        if name != module.__spec__.name:
            return original(name)
        path = loader.get_filename(name)
        source = Path(path).read_text()
        if source.count(ENTRY) != 1:
            raise NotParity(f"{path}: the module guard {ENTRY!r} is not there exactly once")
        source = source.replace(ENTRY, "raise SystemExit(__import__('server.tests.rust_parity.startup', "
                                       "fromlist=['rust_main']).rust_main())")
        return compile(source, path, "exec", dont_inherit=True)

    loader.get_code = get_code


def runs_this_server(kwargs):
    """True when `python -m server` in the child imports this repository's server package: the child's sys.path starts
    with its working folder, then PYTHONPATH. A test that runs its own fake server package keeps it."""
    env = kwargs.get("env")
    env = os.environ if env is None else env
    folders = [kwargs.get("cwd") or os.getcwd(), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
    real = Path(_main().__file__).resolve()
    for folder in folders:
        candidate = Path(os.fsdecode(folder)) / "server" / "__main__.py"
        if candidate.exists():
            return candidate.resolve() == real
    return False


def rewrite_module_runs(bin_path):
    """[sys.executable, "-m", "server", ...] of this repository's server runs the product binary:
    crucible-server serve ..."""
    import subprocess
    original = subprocess.Popen.__init__

    def init(self, args, *rest, **kwargs):
        if isinstance(args, (list, tuple)) and len(args) >= 3 and list(args[:3]) == [sys.executable, "-m", "server"] \
                and runs_this_server(kwargs):
            note_call()
            args = [bin_path, "serve", *args[3:]]
        original(self, args, *rest, **kwargs)

    subprocess.Popen.__init__ = init

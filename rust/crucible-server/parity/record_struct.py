"""Record the inputs and outputs of the server's structured-output and schema code while its tests run (Pillar 2 M2).

Load with: STRUCT_PARITY_OUT=DIR python -m pytest -p rust.crucible-server.parity... (see run_struct_parity.sh). Each
recorded call goes to DIR/cases-<pid>.jsonl as one JSON line {"fn", "args", "result"} or {"fn", "args", "error"}.
tests/structured_parity.rs replays the file against the Rust crate. A call whose values JSON cannot hold (a tuple key,
a lone surrogate, a NaN) is counted in DIR/skipped-<pid>.json, not dropped silently. The same input is kept once.
"""
import atexit
import collections
import functools
import inspect
import json
import os
import sys
import threading
from pathlib import Path

OUT = Path(os.environ.get("STRUCT_PARITY_OUT", "struct-parity-out"))
LOCK = threading.Lock()
SEEN = set()
SKIPPED = collections.Counter()
RECORDED = collections.Counter()
# (module, function): the functions that the Rust port replays.
TARGETS = (
    ("server.structured", "constraint"),
    ("server.structured", "response_format"),
    ("server.schema_exact", "check_exact"),
    ("server.pattern_grammar", "refusal"),
    ("server.pattern_grammar", "engine_pattern"),
    ("server.grammar_limits", "pattern_expansion"),
    ("server.format_grammar", "grammar_schema"),
    ("server.tool_requests", "validate_tools"),
    ("server.json_values", "history_arguments"),
)


def dumps(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    text.encode("utf-8")  # a lone surrogate fails here
    return text


def plain(value):
    """The JSON form of an argument or a result: tuples become lists; anything else that JSON lacks fails."""
    if isinstance(value, tuple):
        return [plain(item) for item in value]
    if isinstance(value, list):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("a key that is not text")
        return {key: plain(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(type(value).__name__)


def record(name, function):
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dumps(plain(dict(bound.arguments)))
        except Exception:  # noqa: BLE001 (the recorder never changes the test)
            arguments = None
        try:
            result = function(*args, **kwargs)
        except Exception as error:
            save(name, arguments, error=error)
            raise
        save(name, arguments, result=result)
        return result

    wrapper.__struct_parity__ = True
    return wrapper


def save(name, arguments, result=None, error=None):
    if arguments is None:
        SKIPPED[name] += 1
        return
    try:
        if error is not None:
            outcome = dict(error=dict(type=type(error).__name__, message=str(error),
                                      param=getattr(error, "param", None), code=getattr(error, "code", None),
                                      status=getattr(error, "status", None)))
        else:
            outcome = dict(result=plain(result))
        line = dumps(dict(fn=name, args=json.loads(arguments), **outcome))
    except Exception:  # noqa: BLE001
        SKIPPED[name] += 1
        return
    key = (name, arguments)
    with LOCK:
        if key in SEEN:
            return
        SEEN.add(key)
        RECORDED[name] += 1
        with open(OUT / f"cases-{os.getpid()}.jsonl", "a", encoding="utf-8") as out:
            out.write(line + "\n")


def pytest_configure(config):
    import importlib
    OUT.mkdir(parents=True, exist_ok=True)
    originals = {}
    for module_name, name in TARGETS:
        module = importlib.import_module(module_name)
        original = getattr(module, name)
        originals[id(original)] = (original, record(f"{module_name.split('.')[-1]}.{name}", original))
    for module_name, module in list(sys.modules.items()):
        if not (module_name == "server" or module_name.startswith("server.")) or module is None:
            continue
        for attribute, value in list(vars(module).items()):
            if id(value) in originals and value is originals[id(value)][0]:
                setattr(module, attribute, originals[id(value)][1])
    atexit.register(report)


def report():
    with open(OUT / f"skipped-{os.getpid()}.json", "w", encoding="utf-8") as out:
        json.dump(dict(skipped=SKIPPED, recorded=RECORDED), out)

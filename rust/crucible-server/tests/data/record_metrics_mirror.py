"""Records the server.metrics calls of the Python tests for tests/metrics_mirror.rs (a pytest plugin).

Regenerate tests/data/metrics_mirror.jsonl (from the repository root):
  for f in <test files>; do MIRROR_OUT=/tmp/m.jsonl PYTHONPATH=rust/crucible-server/tests/data \
      .venv/bin/python -m pytest -q -p no:cacheprovider -p record_metrics_mirror server/tests/$f; done
  python3 -I rust/crucible-server/tests/data/trim_metrics_mirror.py /tmp/m.jsonl rust/crucible-server/tests/data/metrics_mirror.jsonl
The file list is in tests/metrics_mirror.rs (one #[test] per file)."""
import copy
import json
import os
import threading

OUT = os.environ["MIRROR_OUT"]
LOCK = threading.Lock()
SEEN = set()
COUNT = {}
LIMIT = 40
RECORDS = []


def test_id():
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]


def plain(v):
    if v is None or type(v) in (bool, int, float, str):
        return True
    if type(v) in (list, tuple):
        return all(plain(x) for x in v)
    if type(v) is dict:
        return all(type(k) is str and plain(x) for k, x in v.items())
    return False


def size(v):
    return len(json.dumps(v))


def record(name, inputs, out, post=None):
    tid = test_id()
    if not tid:
        return
    try:
        if not plain(inputs) or not plain(out) or (post is not None and not plain(post)):
            return
        text = json.dumps(dict(fn=name, inp=inputs), sort_keys=True)
        if len(text) > 20000:
            return
    except (TypeError, ValueError):
        return
    with LOCK:
        key = (tid, text)
        if key in SEEN:
            return
        count = COUNT.get((tid, name), 0)
        if count >= LIMIT:
            return
        COUNT[(tid, name)] = count + 1
        SEEN.add(key)
        RECORDS.append(dict(test=tid, fn=name, inp=inputs, out=out, post=post))


def snap(v):
    try:
        return copy.deepcopy(v)
    except Exception:
        return None


def pytest_configure(config):
    from server import metrics, engine_messages

    def wrap(name, before, after):
        orig = getattr(metrics, name)

        def wrapper(*args, **kwargs):
            try:
                inputs = before(*args, **kwargs)
            except Exception:
                inputs = None
            try:
                result = orig(*args, **kwargs)
            except Exception as error:
                if inputs is not None:
                    record(name, inputs, dict(raise_=type(error).__name__))
                raise
            if inputs is not None:
                try:
                    out, post = after(result, *args, **kwargs)
                    record(name, inputs, out, post)
                except Exception:
                    pass
            return result
        wrapper.__wrapped__ = orig
        setattr(metrics, name, wrapper)

    def same(result, *a, **k):
        return result, None

    def args_of(names):
        def before(*args, **kwargs):
            values = dict(zip(names, args))
            values.update(kwargs)
            return {k: snap(v) for k, v in values.items()}
        return before

    wrap("turn_line", args_of(("summary", "event", "draft", "load")), same)
    wrap("finalize", args_of(("turn", "event")), same)
    wrap("load_fields", lambda turns: dict(turns=[snap(t) for t in turns]), same)
    wrap("draft_position_fields", lambda events: dict(events=[snap(e) for e in events]), same)
    wrap("draft_fields", lambda *parts: dict(parts=[[snap(t), snap(e)] for t, e in parts]), same)

    def request_before(first, event, closed=None, cont_turn=None, cont_event=None):
        return dict(first=snap(first), event=snap(event),
                    closed=None if closed is None else [closed.tokens, closed.by],
                    cont=snap(cont_turn), cont_event=snap(cont_event))
    wrap("request_line", request_before, same)

    def decode_before(job, t):
        first = getattr(job, "after", None)
        owner = (first or job).turn
        return dict(owner=snap(owner), cont=snap(job.turn) if first is not None else None,
                    think_cap=getattr(job, "think_cap", None), t=t, every=metrics.DECODE_LINE_SECONDS)

    def decode_after(result, job, t):
        first = getattr(job, "after", None)
        return result, snap((first or job).turn)
    wrap("decode_line", decode_before, decode_after)
    wrap("final_decode_line", lambda text, owner: dict(text=text, owner=snap(owner)), same)
    wrap("note_token", lambda turn, event: dict(turn=snap(turn), event=snap(event)),
         lambda result, turn, event: (None, snap(turn)))

    def count_before(turn, token_id, markers=metrics.MARKERS):
        return dict(turn=snap(turn), token_id=token_id, markers=list(markers))
    wrap("count_token", count_before, lambda result, turn, *a, **k: (None, snap(turn)))
    wrap("count_pass", lambda turn, decoders, rows: dict(turn=snap(turn), decoders=decoders, rows=rows),
         lambda result, turn, *a: (None, snap(turn)))
    wrap("add_chunk", lambda turn, start, end, rows: dict(turn=snap(turn), start=start, end=end, rows=rows),
         lambda result, turn, *a: (None, snap(turn)))
    wrap("prefill_line", args_of(("turn", "done", "total", "end", "turn_request_id")), same)

    def engine_before(request_id, op, error, recoverable):
        return dict(request_id=request_id, op=op, error=error if isinstance(error, str) else None,
                    error_is_str=isinstance(error, str), recoverable=recoverable, log_text=metrics.LOG_ENGINE_TEXT)
    wrap("engine_error_line", engine_before, same)

    def worker_before(error):
        if isinstance(error, engine_messages.ProtocolError):
            return dict(protocol=str(error))
        return dict(type_name=type(error).__name__, at=metrics.code_frames(error))
    wrap("worker_error_line", worker_before, same)
    wrap("engine_exit_line", lambda code: dict(code=code), same)
    wrap("cancel_line", args_of(("request_id", "completion_tokens", "streamed", "client_request_id")), same)
    wrap("end_of_turn_kept_line", args_of(("request_id", "where", "completion_tokens", "kept")), same)
    wrap("tool_pass_line", lambda request_id, streamed, calls, reasons: dict(
        request_id=request_id, streamed=streamed, calls=calls, reasons=list(reasons)), same)
    wrap("fallback_line", args_of(("request_id", "completion_tokens", "streamed", "invalid", "client_request_id",
                                   "violation")), same)
    wrap("error_line", lambda request_id, status, message, streamed, client_request_id=None: dict(
        request_id=request_id, status=status, message=str(message), streamed=streamed,
        client_request_id=client_request_id), same)
    wrap("client_request_id", lambda value: dict(value=value), same)


def pytest_unconfigure(config):
    with open(OUT, "a") as file:
        for item in RECORDS:
            file.write(json.dumps(item) + "\n")


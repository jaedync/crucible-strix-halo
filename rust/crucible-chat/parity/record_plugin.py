"""Record the inputs and outputs of the server's chat code while its tests run (Pillar 2 M1 parity harness).

Load with: PARITY_OUT=DIR python -m pytest -p parity.record_plugin server/tests/... (PYTHONPATH holds
rust/crucible-chat). Each recorded call goes to DIR/cases-<pid>.jsonl as one JSON line; stateful objects (ThinkSplitter,
ToolOutput, ToolCallStream, Qwen4ToolParser, ContentEncoder) become one "session" case with their calls in order.
Tokenizers and templates go to DIR/files/<sha256> by content. tests/parity.rs replays the file against the Rust
crate. Only the outermost call is recorded: a call made inside another recorded call is part of that case. A case
whose values JSON cannot hold (a mock, a lone surrogate) is counted in DIR/skipped-<pid>.json, not dropped silently.
"""
import atexit
import collections
import functools
import hashlib
import json
import os
import threading
from pathlib import Path

OUT = Path(os.environ.get("PARITY_OUT", "parity-out"))
FILES = OUT / "files"
LOCAL = threading.local()
LOCK = threading.Lock()
SKIPPED = collections.Counter()
SESSIONS = []
CASES = []
# Tests whose calls depend on thread timing: a client of the HTTP fuzz test stops reading a stream after its first
# event, so the number of tokens before the stop changes from run to run. The corpus digest (parity/digest.py) needs
# the same cases from every run, so the recorder pauses there and counts each call that it does not record.
TIMING_DEPENDENT = ("server/tests/test_server_fuzz.py::test_random_requests_keep_the_server_invariants",)
PAUSED = threading.Event()


def pytest_runtest_logstart(nodeid, location):
    if nodeid.startswith(TIMING_DEPENDENT):
        PAUSED.set()


def pytest_runtest_logfinish(nodeid, location):
    PAUSED.clear()


class Unrepresentable(Exception):
    pass


def safely(encode, *args, **kwargs):
    """Run an encoder; any failure of the recorder itself makes the case unrepresentable, never a test failure."""
    try:
        return encode(*args, **kwargs)
    except Unrepresentable:
        raise
    except Exception as error:
        raise Unrepresentable("recorder: " + type(error).__name__) from None


def depth():
    return getattr(LOCAL, "depth", 0)


def jsonable(value):
    """A JSON-safe copy (tuples as lists), or Unrepresentable."""
    if value is None or isinstance(value, (bool, int, str)):
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeError:
                raise Unrepresentable("lone surrogate") from None
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return {"$float": repr(value)}
        return value
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise Unrepresentable("non-str key")
            out[jsonable(key)] = jsonable(item)
        return out
    raise Unrepresentable(type(value).__name__)


def save_file(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    FILES.mkdir(parents=True, exist_ok=True)
    path = FILES / digest
    if not path.exists():
        path.write_bytes(data)
    return digest


def error_info(error):
    from server.api import ApiError
    info = {"class": type(error).__name__}
    if isinstance(error, ApiError):
        # The client gets the message (api.py), so the replay compares it.
        info.update(api=True, status=error.status, code=getattr(error, "code", None), message=str(error))
    for base in ("ValueError", "TypeError", "KeyError", "AttributeError", "RecursionError"):
        if any(cls.__name__ == base for cls in type(error).__mro__):
            info["base"] = base
            break
    return info


def add_case(case):
    with LOCK:
        CASES.append(case)


def outermost(kind, encode, result_encode=jsonable):
    """Wrap a function: record (args, result or error) when no other recorded call is running."""
    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if depth():
                return function(*args, **kwargs)
            if PAUSED.is_set():
                SKIPPED["paused: " + kind] += 1
                return function(*args, **kwargs)
            LOCAL.depth = 1
            try:
                try:
                    inputs = safely(encode, *args, **kwargs)
                except Unrepresentable as why:
                    inputs, skip = None, str(why)
                else:
                    skip = None
                try:
                    result = function(*args, **kwargs)
                except Exception as error:
                    if skip is None and inputs is not None:
                        add_case({"kind": kind, "in": inputs, "error": error_info(error)})
                    elif skip is not None:
                        SKIPPED[kind + ": " + skip] += 1
                    raise
                if skip is None and inputs is not None:
                    try:
                        add_case({"kind": kind, "in": inputs, "out": safely(result_encode, result)})
                    except Unrepresentable as why:
                        SKIPPED[kind + ": result " + str(why)] += 1
                elif skip is not None:
                    SKIPPED[kind + ": " + skip] += 1
                return result
            finally:
                LOCAL.depth = 0
        return wrapper
    return decorate


class Session:
    def __init__(self, kind, init):
        self.kind, self.init, self.ops, self.broken = kind, init, [], None
        with LOCK:
            SESSIONS.append(self)

    def to_case(self):
        return {"kind": "session:" + self.kind, "init": self.init, "ops": self.ops}


def session_init(cls, kind, encode_init):
    original = cls.__init__

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        if depth() or type(self) is not cls:
            return original(self, *args, **kwargs)
        if PAUSED.is_set():
            SKIPPED["paused: session:" + kind] += 1
            return original(self, *args, **kwargs)
        LOCAL.depth = 1
        try:
            original(self, *args, **kwargs)
            try:
                init = safely(encode_init, self, *args, **kwargs)
            except Unrepresentable as why:
                SKIPPED[kind + ": init " + str(why)] += 1
                return
            if init is not None:
                self._parity = Session(kind, init)
        finally:
            LOCAL.depth = 0
    cls.__init__ = __init__


def session_method(cls, name, encode_args, encode_result=jsonable, state=None):
    original = getattr(cls, name)

    @functools.wraps(original)
    def method(self, *args, **kwargs):
        session = getattr(self, "_parity", None) if type(self) is cls else None
        if depth() or session is None or session.broken:
            return original(self, *args, **kwargs)
        LOCAL.depth = 1
        try:
            try:
                op_args = safely(encode_args, self, *args, **kwargs)
            except Unrepresentable as why:
                if op_args_needed(name):
                    session.broken = name + ": " + str(why)
                return original(self, *args, **kwargs)
            if op_args is None:
                return original(self, *args, **kwargs)
            op = {"op": name, "args": op_args}
            try:
                result = original(self, *args, **kwargs)
            except Exception as error:
                op["error"] = error_info(error)
                session.ops.append(op)
                raise
            try:
                op["out"] = safely(encode_result, result)
                if state is not None:
                    op["state"] = safely(state, self)
            except Unrepresentable as why:
                session.broken = name + ": result " + str(why)
            session.ops.append(op)
            return result
        finally:
            LOCAL.depth = 0
    setattr(cls, name, method)


def op_args_needed(name):
    # A call that changes the object's state must be replayed, so an op that cannot be recorded breaks the session.
    return name not in ("generated_strings", "has_special", "sentinels", "open_call", "prose_start")


# ---- tokenizer references ----

def tokenizer_ref(tok):
    """A replayable reference to a tokenizer object, or Unrepresentable."""
    ref = getattr(tok, "_parity_ref", None)
    if ref is not None:
        return ref
    try:
        from tokenizers import Tokenizer
    except ImportError:
        Tokenizer = None
    if Tokenizer is not None and isinstance(tok, Tokenizer):
        return {"hf_json": save_file(tok.to_str())}
    raise Unrepresentable("tokenizer " + type(tok).__name__)


def install_tokenizers(q4):
    cls = q4.Qwen4SegmentTokenizer
    original_init = cls.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        path = kwargs.get("tokenizer_path")
        if kwargs.get("backend_name") == "hf" and path is not None and Path(path).is_file():
            self._parity_ref = {"qwen4_hf": save_file(Path(path).read_bytes())}
    cls.__init__ = __init__

    original_tt = cls.from_tiktoken.__func__

    @classmethod
    @functools.wraps(original_tt)
    def from_tiktoken(klass, vocab_path, special_tokens=None):
        tok = original_tt(klass, vocab_path, special_tokens)
        try:
            tok._parity_ref = {"qwen4_tiktoken": save_file(Path(vocab_path).read_bytes()),
                               "specials": jsonable(dict(special_tokens or {}))}
        except (OSError, Unrepresentable):
            pass
        return tok
    cls.from_tiktoken = from_tiktoken

    def seg_args(self, text, *, allow_special=False):
        return {"tok": tokenizer_ref(self), "text": jsonable(text), "allow_special": allow_special}
    cls.tokenize_segment = outermost("qwen4_tokenize", seg_args)(cls.tokenize_segment)

    def decode_args(self, token_ids, **kwargs):
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return {"tok": tokenizer_ref(self), "ids": ids}
    cls.decode = outermost("qwen4_decode", decode_args)(cls.decode)


# ---- the Qwen4 encoder ----

def segments(segs):
    return [[s.text, s.allow_special, s.trainable, s.tag] for s in segs]


def install_qwen4(q4):
    enc = q4.Qwen4ChatEncoder

    def encode_args(self, messages, tools=None, **kw):
        return {"messages": jsonable(messages), "tools": jsonable(tools), "kw": jsonable(kw),
                "strict_arguments": self.strict_arguments, "reorder_tool_results": self.reorder_tool_results}
    enc.encode = outermost("qwen4_encode", encode_args, segments)(enc.encode)

    def render_args(self, messages, tools=None, **kw):
        out = encode_args(self, messages, tools, **kw)
        out["tok"] = tokenizer_ref(self.tok)
        return out
    enc.render_tokens = outermost("qwen4_render_tokens", render_args)(enc.render_tokens)
    enc.render_tokens_and_labels = outermost("qwen4_render_tokens_and_labels", render_args)(
        enc.render_tokens_and_labels)

    def to_tokens_args(self, segs):
        return {"tok": tokenizer_ref(self.tok), "segments": segments(segs)}
    enc.to_tokens = outermost("qwen4_to_tokens", to_tokens_args)(enc.to_tokens)
    enc.to_tokens_and_labels = outermost("qwen4_to_tokens_and_labels", to_tokens_args)(enc.to_tokens_and_labels)

    q4.prepare_chat_inputs = outermost(
        "prepare_chat_inputs",
        lambda messages, tools=(), tool_choice="auto": {"messages": jsonable(messages), "tools": jsonable(tools),
                                                       "tool_choice": jsonable(tool_choice)})(q4.prepare_chat_inputs)
    q4.template_effort = outermost(
        "template_effort",
        lambda thinking, word=None, level=None: {"thinking": jsonable(thinking), "word": jsonable(word),
                                                 "level": jsonable(level)})(q4.template_effort)

    def detector_args(raw, schema=None, root=None, budget=None):
        return {"raw": jsonable(raw), "schema": jsonable(schema), "root": jsonable(root)}
    q4.decode_parameter_value = outermost("decode_parameter_value", detector_args)(q4.decode_parameter_value)

    def response_args(token_ids, tokenizer, tools=None):
        return {"ids": list(token_ids), "tok": tokenizer_ref(tokenizer), "tools": jsonable(list(tools or ()))}
    q4.parse_assistant_response_ids = outermost("parse_assistant_response_ids", response_args)(
        q4.parse_assistant_response_ids)

    parser = q4.Qwen4ToolParser
    session_init(parser, "qwen4_tool_parser", lambda self: {})
    result = lambda r: {"normal_text": r.normal_text,
                        "calls": [[c.tool_index, c.name, c.parameters] for c in r.calls]}
    def text_tools(self, text, tools=None):
        return {"text": jsonable(text), "tools": jsonable(list(tools or ()))}
    session_method(parser, "detect_and_parse", text_tools, result)
    session_method(parser, "parse_streaming_increment", text_tools, result)
    session_method(parser, "finish", lambda self, tools=None: {"tools": jsonable(list(tools or ()))}, result)


# ---- tools ----

def request_info(request):
    choice = getattr(request, "tool_choice", "auto")
    return {"tools": jsonable(list(request.tools)), "tool_choice": jsonable(choice),
            "parallel_tool_calls": bool(getattr(request, "parallel_tool_calls", True)),
            "constraint": getattr(request, "constraint", None) is not None}


def output_state(self):
    return {"content": self.content, "pending": self.pending, "calls_text": self.calls_text,
            "fallback": self.fallback, "invalid": self.invalid, "unchecked": list(self.unchecked),
            "free_text": self.free_text}


def install_tools(q4):
    from server import tool_output, tool_stream, tool_schema, tool_frame, tool_invoke

    for cls, kind in ((tool_output.ToolOutput, "tool_output"), (q4.Qwen4ToolOutput, "qwen4_tool_output")):
        session_init(cls, kind, lambda self, request, stream=False, whole=False: {
            "request": request_info(request), "stream": bool(stream), "whole": bool(whole)})
        # A test can set or replace the stream after the constructor (test_tools.py): record it with each piece.
        session_method(cls, "feed", lambda self, text: {"text": jsonable(text), "stream": self.stream is not None})
        session_method(cls, "take_deltas", lambda self: {})
        session_method(cls, "open_call", lambda self: {})
        session_method(cls, "finish", lambda self, reason: {"reason": jsonable(reason)}, state=output_state)

    def advance_args(self, text):
        # advance gets the whole call text each time: record only what is new when the text grew.
        last = getattr(self, "_parity_text", None)
        self._parity_text = text
        if last is not None and text.startswith(last):
            return {"keep": len(last), "tail": jsonable(text[len(last):])}
        return {"text": jsonable(text)}

    for cls, kind in ((tool_stream.ToolCallStream, "tool_stream"), (q4.Qwen4ToolCallStream, "qwen4_tool_stream")):
        session_init(cls, kind, lambda self, request, definitions, whole=False: {
            "request": request_info(request), "definitions": jsonable(definitions), "whole": bool(whole)})
        session_method(cls, "advance", advance_args,
                       state=lambda self: {"stopped": self.stopped,
                                           "calls": [[c["id"], c["name"], c["sent"]] for c in self.calls]})

    def matches_args(value, schema, root, depth=0, budget=None, scope=None, path=()):
        if depth or scope is not None or path or budget is not None:
            return None
        return {"value": jsonable(value), "schema": jsonable(schema), "root": jsonable(root)}
    tool_schema.matches = outermost("schema_matches", matches_args)(tool_schema.matches)

    def parse_args(block, definitions, budget, soft=None, form=tool_output.CHECKPOINT, whole=False):
        return {"block": jsonable(block), "definitions": jsonable(definitions),
                "soft": None if soft is None else jsonable(list(soft)),
                "form": "invoke" if form is tool_invoke.INVOKE else "checkpoint", "whole": bool(whole)}
    tool_output.parse_function = outermost("parse_function", parse_args)(tool_output.parse_function)

    def q4_parse_args(block, definitions, budget, soft=None, whole=False):
        return {"block": jsonable(block), "definitions": jsonable(definitions),
                "soft": None if soft is None else jsonable(list(soft)), "whole": bool(whole)}
    q4.parse_qwen4_function = outermost("parse_qwen4_function", q4_parse_args)(q4.parse_qwen4_function)

    tool_frame.call_end = outermost(
        "call_end", lambda text, start, definitions, budget: {"text": jsonable(text), "start": start,
                                                              "definitions": jsonable(definitions)})(
        tool_frame.call_end)
    tool_invoke.block_end = outermost(
        "block_end", lambda text, pos, definitions, budget, final=False: {
            "text": jsonable(text), "pos": pos, "definitions": jsonable(definitions), "final": bool(final)})(
        tool_invoke.block_end)


# ---- thinking ----

def install_thinking():
    from server import thinking, think_budget
    session_init(thinking.ThinkSplitter, "think_splitter", lambda self, enabled, end=thinking.END, end_id=None: {
        "enabled": bool(enabled), "end": jsonable(end), "end_id": end_id})
    session_method(thinking.ThinkSplitter, "feed",
                   lambda self, text, token=None: {"text": jsonable(text), "token": token})
    session_method(thinking.ThinkSplitter, "flush", lambda self: {},
                   state=lambda self: {"reasoning": self.reasoning, "answer": self.answer})

    cap = lambda c: None if c is None else [c.tokens, c.by]
    think_budget.think_cap = outermost(
        "think_cap", lambda max_tokens, budget=None, room_setting=None: {
            "max_tokens": max_tokens, "budget": budget, "room": room_setting}, cap)(think_budget.think_cap)
    think_budget.answer_room = outermost(
        "answer_room", lambda max_tokens, setting=None: {"max_tokens": max_tokens, "room": setting})(
        think_budget.answer_room)
    think_budget.skips_thinking = outermost(
        "skips_thinking", lambda max_tokens, budget=None, room_setting=None, minimum=0: {
            "max_tokens": max_tokens, "budget": budget, "room": room_setting, "minimum": minimum})(
        think_budget.skips_thinking)
    think_budget.close_ids = outermost(
        "close_ids", lambda tokenizer, end_tag=think_budget.THINK_END, before="\n", after="\n\n": {
            "tok": tokenizer_ref(tokenizer), "end_tag": end_tag, "before": before, "after": after},
        lambda ids: list(ids))(think_budget.close_ids)


# ---- the Flash-Next template and RA-8 ----

def kept_list(kept):
    return sorted([offset, string] for offset, string in kept)


def install_template():
    from server import template, content_tokens, hy4_format, qwen4_format
    cls = template.ChatTemplate

    def init(self, checkpoint):
        if self.hy4:
            return None
        config, source = template._read_template_sources(Path(checkpoint))
        return {"source": save_file(source), "qwen4": bool(self.qwen4),
                "special_tokens": jsonable(self.special_tokens)}
    session_init(cls, "chat_template", init)

    def render_args(self, messages, enable_thinking=False, reasoning_effort="xhigh", tools=(), tool_choice="auto",
                    add_generation_prompt=True, preserve_thinking=None, effort_word=None):
        return {"messages": jsonable(list(messages)), "enable_thinking": jsonable(enable_thinking),
                "reasoning_effort": jsonable(reasoning_effort), "tools": jsonable(list(tools)),
                "tool_choice": jsonable(tool_choice), "add_generation_prompt": jsonable(add_generation_prompt),
                "preserve_thinking": jsonable(preserve_thinking), "effort_word": jsonable(effort_word)}
    session_method(cls, "render", render_args)

    enc = content_tokens.ContentEncoder

    def enc_init(self, tokenizer, tokenizer_path, stop_ids=content_tokens.STOP_IDS):
        return {"tokenizer": save_file(Path(tokenizer_path).read_bytes()), "stop_ids": sorted(self.stop_ids)}
    session_init(enc, "content_encoder", enc_init)
    escape_out = lambda r: {"messages": jsonable(list(r[0][0])), "tools": jsonable(list(r[0][1])),
                            "restore": jsonable(r[1])}
    session_method(enc, "escape", lambda self, messages, tools=(): {"messages": jsonable(list(messages)),
                                                                     "tools": jsonable(list(tools))}, escape_out)
    session_method(enc, "encode", lambda self, text, restore: {"text": jsonable(text),
                                                                "restore": jsonable(restore or {})})
    session_method(enc, "encode_text", lambda self, text, kept=frozenset(): {"text": jsonable(text),
                                                                             "kept": kept_list(kept)})
    # A test can lower the module limits: record the values in force at each call.
    session_method(enc, "remember", lambda self, text, kept: {"text": jsonable(text), "kept": kept_list(kept),
                                                              "limit": content_tokens.GENERATED_LIMIT})
    session_method(enc, "kept", lambda self, text: {"text": jsonable(text)}, kept_list)
    session_method(enc, "has_special", lambda self, text: {"text": jsonable(text)})

    def generated_args(self, decode, ids, text):
        owner = getattr(decode, "__self__", None)
        if owner is None or getattr(owner, "content", None) is not self:
            return None
        return {"ids": list(ids), "text": jsonable(text), "max_copies": content_tokens.MAX_COPIES}
    session_method(enc, "generated_strings", generated_args, kept_list)


# server/prefix_marks.py makes a random key and sentinel nonce for each process. The sentinels reach the rendered
# prompts and their token IDs, so a corpus would change from run to run and its digest (parity/digest.py) could not
# be pinned. The recorder process uses fixed values; the module reads them as globals, so no server code changes.
FIXED_PREFIX_KEY = bytes(range(16))
FIXED_PREFIX_NONCE = "70a417e5c0ffee00"


def fix_prefix_marks():
    from server import prefix_marks
    prefix_marks._KEY = FIXED_PREFIX_KEY
    prefix_marks._NONCE = FIXED_PREFIX_NONCE
    prefix_marks.SYSTEM_SENTINEL = "\u2063crucible-system-mark-" + FIXED_PREFIX_NONCE + "\u2063"
    prefix_marks.USER_SENTINEL = "\u2063crucible-user-mark-" + FIXED_PREFIX_NONCE + "\u2063"


def install():
    from server import qwen4_format as q4
    fix_prefix_marks()
    install_tokenizers(q4)
    install_qwen4(q4)
    install_tools(q4)
    install_thinking()
    install_template()


def dump(name=None):
    """Write the recorded cases of this process (name: the file stem, cases-<pid> by default)."""
    OUT.mkdir(parents=True, exist_ok=True)
    count = collections.Counter()
    # One file per process: pytest-xdist workers write at the same time.
    with open(OUT / f"{name or 'cases-' + str(os.getpid())}.jsonl", "w", encoding="utf-8") as f:
        for case in CASES:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
            count[case["kind"]] += 1
        for session in SESSIONS:
            if session.broken:
                SKIPPED["session:" + session.kind + ": " + session.broken] += 1
                continue
            if not session.ops:
                continue
            f.write(json.dumps(session.to_case(), ensure_ascii=False) + "\n")
            count["session:" + session.kind] += 1
    (OUT / f"skipped-{os.getpid()}.json").write_text(json.dumps(dict(SKIPPED), indent=1, sort_keys=True) + "\n")
    print("parity recorder:", dict(count), "skipped:", sum(SKIPPED.values()))


def pytest_configure(config):
    install()
    atexit.register(dump)

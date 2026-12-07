"""Generate Rust mirror tests (rust/crucible-server/tests/e1_*.rs) from the Python outcomes of the same calls.

Each Python call runs here against the Python server code; the Rust test gets the call's input and the Python outcome.
"""
import dataclasses
import json
import math
import os
import sys

# This folder is rust/crucible-server/parity/e1gen: the repository root is four levels up.
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 4))
sys.path.insert(0, ROOT)
from server import api  # noqa: E402
from server.api import ApiError, ServerDefaults  # noqa: E402

OUT = os.path.join(ROOT, "rust", "crucible-server", "tests")


def rs_str(s):
    """A Rust string literal of s."""
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif o < 0x20 or o == 0x7f or 0x80 <= o < 0xa0 or o in (0x2028, 0x2029) or ch.isspace() and ch != " ":
            out.append("\\u{%x}" % o)
        elif 0xd800 <= o < 0xe000:
            raise ValueError("lone surrogate: no Rust string")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def rs_opt_str(s):
    return "None" if s is None else f"Some({rs_str(s)})"


def to_json(value):
    """A Python value in JSON form: tuples as lists, sets as sorted lists."""
    if isinstance(value, (tuple, list)):
        return [to_json(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(to_json(v) for v in value)
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    return value


def raw(text):
    """A Rust raw string literal of text."""
    hashes = "#"
    while '"' + hashes in text:
        hashes += "#"
    return f'r{hashes}"{text}"{hashes}'


def jlit(value):
    """A Rust literal of json.dumps(value)."""
    text = json.dumps(to_json(value), allow_nan=True)
    return raw(text)


def defaults_rs(dft):
    mt = "MaxDefault::All" if dft.max_tokens == api.MAX_ALL else f"MaxDefault::Count({dft.max_tokens})"
    nt = "None" if dft.non_thinking is None else f"Some(Box::new({defaults_rs(dft.non_thinking)}))"
    return (f"ServerDefaults {{ temperature: {float(dft.temperature)!r}, top_k: {dft.top_k}, top_p: {float(dft.top_p)!r}, "
            f"min_p: {float(dft.min_p)!r}, max_tokens: {mt}, spec: {dft.spec}, max_spec: {dft.max_spec}, "
            f"presence_penalty: {float(dft.presence_penalty)!r}, non_thinking: {nt} }}")


def opts_rs(model="crucible", **kw):
    parts = []
    for k, v in kw.items():
        if k == "defaults":
            parts.append(f"o.defaults = {defaults_rs(v)};")
        elif k in ("default_thinking", "ablate_available", "structured", "render_strict"):
            parts.append(f"o.{k} = {'true' if v else 'false'};")
        elif k in ("vocab", "default_mtp_prefix"):
            parts.append(f"o.{k} = {v};")
        elif k == "ablated_names":
            parts.append("o.ablated_names = Some(vec![" + ", ".join(f"{rs_str(n)}.to_string()" for n in v) + "]);")
        elif k == "format_field":
            parts.append(f"o.format_field = {rs_str(v)}.into();")
        elif k == "call_form":
            parts.append("o.call_form = " + ("None" if v is None else f"Some({rs_str(v)}.into())") + ";")
        else:
            raise NotImplementedError(k)
    if not parts:
        return f"opts({rs_str(model)})"
    return "{ let mut o = opts(" + rs_str(model) + "); " + " ".join(parts) + " o }"


def outcome(fn, *args, **kw):
    try:
        return ("ok", fn(*args, **kw))
    except ApiError as e:
        return ("err", e)


def err_rs(e):
    return f"Expect::Err({rs_str(str(e))}, {rs_opt_str(e.param)}, {e.status})"


class Test:
    def __init__(self, name, origin, ignore=None):
        self.name, self.origin, self.ignore, self.lines = name, origin, ignore, []

    def raw(self, text):
        self.lines.extend(text.strip("\n").splitlines())

    def expect_rs(self, status, value, body, fields=()):
        """The Rust Expect of a Python outcome of validate_request (or of a call that ends in it)."""
        if status == "err":
            return err_rs(value)
        if fields:
            pairs = ", ".join(f"({rs_str(f)}, {jlit(getattr(value, f))})" for f in fields)
            return f"Expect::Fields(&[{pairs}])"
        full = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        if not isinstance(body, dict) or body.get("seed") is None:
            del full["seed"]
        return f"Expect::Full({jlit(full)})"

    def custom(self, rs_fn, rs_args, body, pyfn, want=None, fields=()):
        """rs_fn(body, *rs_args, expect) in Rust; pyfn(body) gives the Python outcome (a Request or ApiError)."""
        status, value = outcome(pyfn, body)
        if want and status != want:
            raise AssertionError(f"{self.name}: Python gives {status} for {body}: {value}")
        args = "".join(f", {a}" for a in rs_args)
        self.lines.append(f"{rs_fn}({jlit(body)}{args}, {self.expect_rs(status, value, body, fields)});")
        return value

    def vr(self, body, kind="chat", model="crucible", fields=(), want=None, **kw):
        """One validate_request call. want: "ok" or "err" (the Python test's own expectation, checked here)."""
        status, value = outcome(api.validate_request, body, kind, model, **kw)
        if want and status != want:
            raise AssertionError(f"{self.name}: Python gives {status} for {body}: {value}")
        o = opts_rs(model, **kw)
        if status == "err":
            self.lines.append(f"check({jlit(body)}, {rs_str(kind)}, &{o}, {err_rs(value)});")
        elif fields:
            pairs = ", ".join(f"({rs_str(f)}, {jlit(getattr(value, f))})" for f in fields)
            self.lines.append(f"check({jlit(body)}, {rs_str(kind)}, &{o}, Expect::Fields(&[{pairs}]));")
        else:
            full = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
            if not isinstance(body, dict) or body.get("seed") is None:
                del full["seed"]  # random in both servers
            self.lines.append(f"check({jlit(body)}, {rs_str(kind)}, &{o}, Expect::Full({jlit(full)}));")
        return value


class RustFile:
    def __init__(self, name, doc, uses=(), helpers=""):
        self.name, self.doc, self.uses, self.tests, self.helpers = name, doc, list(uses), [], helpers

    def test(self, name, origin, ignore=None):
        t = Test(name, origin, ignore)
        self.tests.append(t)
        return t

    def text(self):
        out = [f"//! {line}" if line else "//!" for line in self.doc.strip().splitlines()]
        out += ["mod e1_common;", "#[allow(unused_imports)]", "use e1_common::*;"] + [f"use {u};" for u in self.uses] + [""]
        if self.helpers:
            out += self.helpers.strip("\n").splitlines() + [""]
        for t in self.tests:
            out.append(f"/// {t.origin}")
            if t.ignore:
                out.append(f'#[ignore = "M2 parity gap: {t.ignore}"]')
            out.append("#[test]")
            out.append(f"fn {t.name}() {{")
            out += ["    " + line if line else "" for line in t.lines]
            out.append("}")
            out.append("")
        return "\n".join(out)

    def ignore(self, name, reason):
        [t] = [t for t in self.tests if t.name == name]
        t.ignore = reason

    def write(self):
        names = [t.name for t in self.tests]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise AssertionError(f"duplicate test names: {dup}")
        with open(os.path.join(OUT, self.name + ".rs"), "w") as f:
            f.write(self.text())
        print(f"{self.name}.rs: {len(self.tests)} tests")

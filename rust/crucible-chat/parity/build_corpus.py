"""Add the real-tokenizer and eval-set cases to a parity corpus (Pillar 2 M1). Run after the recorder pass:

    PARITY_OUT=DIR PYTHONPATH=rust/crucible-chat:. python -m parity.build_corpus --repo . \
        --qwen4 ~/.cache/qwen4-bf16-gold/hf-small --flashnext ~/.cache/replay-toolcall/ckpt \
        --evalset ~/.cache/qwen4-bf16-gold/evalset

It reads the recorded cases of DIR and writes DIR/cases-corpus.jsonl:
- "evalset": the 18 sequences of the Qwen4 BF16-gold eval set (messages, the gold IDs and labels).
- "qwen4_prompt": every recorded conversation (Qwen4 and Flash-Next tests) through the Qwen4 prompt path
  (prepare_chat_inputs, template_effort, Qwen4ChatEncoder, to_tokens_and_labels) with the real Qwen4 tokenizer, in
  its HF form (production) and its tiktoken form.
- "flashnext_prompt": every recorded Flash-Next render through ModelTokenizer's prompt path (RA-8 escape, the real
  chat template, ContentEncoder.encode) with the real Flash-Next tokenizer.
- sessions of Qwen4ToolOutput and Qwen4ToolParser that replay the model text of every recorded ToolOutput session.
- "fuzz" sessions: seeded random model text (the pieces of tests/stream_props.rs) cut at random points, through
  ToolOutput and Qwen4ToolOutput (with and without the call stream), Qwen4ToolParser and ThinkSplitter.
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

from parity import record_plugin as rec


def recorded_cases(out):
    for path in sorted(glob.glob(str(out / "cases-*.jsonl"))):
        if path.endswith("cases-corpus.jsonl"):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def decode_floats(value):
    if isinstance(value, dict):
        if set(value) == {"$float"}:
            return float(value["$float"])
        return {k: decode_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_floats(v) for v in value]
    return value


def add(case):
    rec.add_case(case)


def error_or(function):
    try:
        return {"out": function()}
    except Exception as error:  # the error class is part of the parity record
        return {"error": rec.error_info(error)}


def conversations(cases):
    """(messages, tools, tool_choice, thinking, effort, word, preserve) of each recorded render or encode.

    Deduplicated.
    """
    seen = set()
    for case in cases:
        kind = case["kind"]
        found = []
        if kind == "session:chat_template":
            for op in case["ops"]:
                a = op["args"]
                found.append((a["messages"], a["tools"], a["tool_choice"], a["enable_thinking"],
                              a["reasoning_effort"], a["effort_word"], a["preserve_thinking"]))
        elif kind == "qwen4_encode":
            a = case["in"]
            found.append((a["messages"], a["tools"] or [], "auto", True, "high", None,
                          a["kw"].get("preserve_thinking")))
        for item in found:
            key = json.dumps(item, sort_keys=True)
            if key not in seen:
                seen.add(key)
                yield item


def qwen4_prompts(cases, tokenizers):
    from server import qwen4_format as q4
    count = 0
    for messages, tools, choice, thinking, effort, word, preserve in conversations(cases):
        messages, tools = decode_floats(messages), decode_floats(tools)
        for ref, tok in tokenizers:
            def run():
                prepared, available = q4.prepare_chat_inputs(messages, tools, choice)
                level = q4.template_effort(thinking, word, level=effort)
                enc = q4.Qwen4ChatEncoder(tok)
                segs = enc.encode(prepared, available, add_generation_prompt=True, reasoning_effort=level,
                                  preserve_thinking=preserve)
                ids, labels = enc.to_tokens_and_labels(segs)
                return {"ids": ids, "labels": labels}
            rec.LOCAL.depth = 1
            try:
                result = error_or(run)
            finally:
                rec.LOCAL.depth = 0
            add({"kind": "qwen4_prompt", "in": {"tok": ref, "messages": messages, "tools": tools,
                                                "tool_choice": choice, "enable_thinking": thinking,
                                                "reasoning_effort": effort, "effort_word": word,
                                                "preserve_thinking": preserve}} | result)
            count += 1
    return count


def flashnext_prompts(cases, checkpoint):
    from server.tokenization import ModelTokenizer
    from server import template
    mt = ModelTokenizer(checkpoint)
    config, source = template._read_template_sources(Path(checkpoint))
    refs = {"tokenizer": rec.save_file((Path(checkpoint) / "tokenizer.json").read_bytes()),
            "source": rec.save_file(source), "special_tokens": mt.template.special_tokens,
            "stop_ids": sorted(mt.stop_ids)}
    count = 0
    for messages, tools, choice, thinking, effort, word, preserve in conversations(cases):
        messages, tools = decode_floats(messages), decode_floats(tools)
        request = types.SimpleNamespace(kind="chat", messages=tuple(messages), tools=tuple(tools), tool_choice=choice,
                                        enable_thinking=thinking, reasoning_effort=effort, effort_word=word,
                                        preserve_thinking=preserve, render_tools=None, prompt=None)
        rec.LOCAL.depth = 1
        try:
            result = error_or(lambda: mt.encode(request))
        finally:
            rec.LOCAL.depth = 0
        add({"kind": "flashnext_prompt", "in": refs | {"messages": messages, "tools": tools, "tool_choice": choice,
                                                       "enable_thinking": thinking, "reasoning_effort": effort,
                                                       "effort_word": word, "preserve_thinking": preserve}} | result)
        count += 1
    return count


def qwen4_tool_mirror(cases):
    """Replay the model text of each recorded ToolOutput session through Qwen4ToolOutput and Qwen4ToolParser; the
    recorder's session hooks record both (they run at depth 0)."""
    from server import qwen4_format as q4
    seen, count = set(), 0
    for case in cases:
        if case["kind"] != "session:tool_output":
            continue
        init = case["init"]
        texts = [op["args"]["text"] for op in case["ops"] if op["op"] == "feed"]
        key = json.dumps([init, texts], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        r = init["request"]
        request = types.SimpleNamespace(tools=tuple(decode_floats(r["tools"])), tool_choice=r["tool_choice"],
                                        parallel_tool_calls=r["parallel_tool_calls"],
                                        constraint=object() if r["constraint"] else None)
        output = q4.Qwen4ToolOutput(request, stream=init["stream"], whole=init["whole"])
        try:
            for text in texts:
                output.feed(text)
                output.take_deltas()
            output.open_call()
            output.finish("stop")
        except Exception:  # recorded in the session as the op's error
            pass
        parser = q4.Qwen4ToolParser()
        try:
            for text in texts:
                parser.parse_streaming_increment(text, list(request.tools))
            parser.finish(list(request.tools))
            q4.Qwen4ToolParser().detect_and_parse("".join(texts), list(request.tools))
        except Exception:
            pass
        count += 1
    return count


FUZZ_PIECES = [
    "Hello ", " ", "\n", "\r\n", "\u00e9", "\U0001F600", "<", ">", "{", "x</para", "<tool_call>", "</tool_call>",
    "\n<function=read>\n", "<function=ping>", "<function=strict_read>\n", "<parameter=path>\na.py\n</parameter>\n",
    "<parameter=path>\nsay </parameter> twice\n</parameter>\n", "<parameter=offset>\n4\n</parameter>\n",
    "<parameter=offset>\nfour\n</parameter>\n", "<parameter=flags>\n{\"full\":true}\n</parameter>\n",
    "<parameter=flags>\n{\"a\": \"</tool_call>\"}\n</parameter>\n", "</function>\n", "<invoke name=\"read\">",
    "<parameter name=\"path\">b.py</parameter>", "</invoke>", "<think>", "</think>",
    "<tool_call>\n<function=read>\n<parameter=path>\nc.py\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\r\n<function=read>\r\n<parameter=path>\r\nd.py\r\n</parameter>\r\n</function>\r\n</tool_call>",
    "<tool_call>\n<function=strict_read>\n<parameter=path>\ne.py\n</parameter>\n<parameter=flags>\n"
    "{\"q\": \"</parameter>\"}\n</parameter>\n</function>\n</tool_call>",
    "<parameter=offset>\n1e999\n</parameter>\n", "<parameter=flags>\n{\"a\": 1, \"a\": 2}\n</parameter>\n",
    "<parameter=offset>\n\"\\ud800\"\n</parameter>\n", "<function=no such>\n", "<parameter=path>\n</parameter>\n",
]
FUZZ_TOOLS = [
    {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}},
        "required": ["path"]}}},
    {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "strict_read", "strict": True, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "flags": {"type": "object"}},
        "required": ["path"], "additionalProperties": False}}},
]


def fuzz(count, seed=20261206):
    """Seeded random model text through the stream parsers; the session hooks record each run."""
    import random
    from server import qwen4_format as q4
    from server.thinking import ThinkSplitter
    from server.tool_output import ToolOutput
    rng = random.Random(seed)
    choices = ["auto", "auto", "required", "none", {"type": "function", "function": {"name": "read"}}]
    for _ in range(count):
        text = "".join(rng.choice(FUZZ_PIECES) for _ in range(rng.randrange(0, 14)))
        cuts = sorted({rng.randrange(0, len(text) + 1) for _ in range(rng.randrange(0, 12))})
        pieces = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
        request = types.SimpleNamespace(tools=tuple(FUZZ_TOOLS), tool_choice=rng.choice(choices),
                                        parallel_tool_calls=rng.random() < 0.8, constraint=None)
        for cls in (ToolOutput, q4.Qwen4ToolOutput):
            output = cls(request, stream=rng.random() < 0.5)
            try:
                for piece in pieces:
                    output.feed(piece)
                    output.take_deltas()
                    output.open_call()
                output.finish("stop")
            except Exception:
                pass
        parser = q4.Qwen4ToolParser()
        try:
            for piece in pieces:
                parser.parse_streaming_increment(piece, FUZZ_TOOLS)
            parser.finish(FUZZ_TOOLS)
        except Exception:
            pass
        splitter = ThinkSplitter(rng.random() < 0.8)
        for piece in pieces:
            splitter.feed(piece)
        splitter.flush()
    return count


def evalset(repo, tokenizer_dir, evalset_dir):
    """The 18 eval-set sequences: run the builder with Builder.add recording its inputs; check them against the
    gold samples.jsonl."""
    build = Path(evalset_dir) / "build" / "build_evalset.py"
    spec = importlib.util.spec_from_file_location("build_evalset", build)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    gold = {}
    with open(Path(evalset_dir) / "samples.jsonl", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            gold[sample["id"]] = sample
    calls = []
    original = module.Builder.add

    def add_sample(self, sid, category, tier, messages, tools=None, effort="high", max_scored=None):
        calls.append((sid, messages, tools, effort, self.tok))
        rec.LOCAL.depth = 1
        try:
            return original(self, sid, category, tier, messages, tools, effort, max_scored)
        finally:
            rec.LOCAL.depth = 0
    module.Builder.add = add_sample
    scratch = rec.OUT / "evalset-build"
    argv = sys.argv
    sys.argv = ["build_evalset.py", "--repo", str(repo), "--tokenizer", str(tokenizer_dir), "--out", str(scratch)]
    try:
        module.main()
    finally:
        sys.argv = argv
    built = {}
    with open(scratch / "samples.jsonl", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            built[sample["id"]] = sample
    assert built.keys() == gold.keys(), "the builder made other samples than the gold set"
    for sid, messages, tools, effort, tok in calls:
        assert built[sid]["ids"] == gold[sid]["ids"], f"{sid}: the Python encoder no longer gives the gold IDs"
        from server import qwen4_format as q4
        _, labels = q4.Qwen4ChatEncoder(tok).render_tokens_and_labels(messages, tools, reasoning_effort=effort)
        add({"kind": "evalset", "in": {"id": sid, "tok": rec.tokenizer_ref(tok), "messages": messages,
                                       "tools": tools, "effort": effort},
             "out": {"ids": gold[sid]["ids"], "labels": labels}})
    return len(calls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--qwen4", required=True, help="the Qwen4 checkpoint folder (tokenizer-compat/, tiktoken.model)")
    ap.add_argument("--flashnext", required=True, help="a Flash-Next checkpoint folder with tokenizer.json")
    ap.add_argument("--evalset", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.repo)
    rec.install()
    cases = list(recorded_cases(rec.OUT))
    from server import qwen4_format as q4
    qwen4 = Path(args.qwen4)
    hf = q4.load_qwen4_tokenizer(qwen4)
    tiktoken_tok = q4.Qwen4SegmentTokenizer.from_tiktoken(qwen4 / "tiktoken.model", q4._read_config_specials(qwen4))
    tokenizers = [(rec.tokenizer_ref(hf), hf), (rec.tokenizer_ref(tiktoken_tok), tiktoken_tok)]
    counts = {
        "evalset": evalset(args.repo, qwen4, args.evalset),
        "qwen4_prompt": qwen4_prompts(cases, tokenizers),
        "flashnext_prompt": flashnext_prompts(cases, args.flashnext),
        "qwen4_tool_mirror": qwen4_tool_mirror(cases),
        "fuzz": fuzz(4000),
    }
    rec.dump("cases-corpus")
    print("corpus:", counts)


if __name__ == "__main__":
    main()

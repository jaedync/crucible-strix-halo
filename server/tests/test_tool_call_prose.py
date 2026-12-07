"""Prose that names `<tool_call>` before a real call (audit 1118 A4 F2). With no grammar armed, a `<tool_call>` whose
next text that is not white space cannot start `<function=` is prose: it goes to the content, as `<invoke` prose does,
and the search for the call goes on after it."""
import dataclasses
import json
import unittest
from server.api import validate_request
from server.tests.serve_fixtures import joined_calls
from server.tests.test_end_of_turn_guard import GuardTokenizer, IM_END, run
from server.tests.test_think_budget import SequenceBackend
from server.tests.test_tools import TOOLS
from server.tool_output import ToolOutput

PROSE = "I will make a <tool_call> now.\n"
QUOTED = "I emit a `<tool_call>` block:\n"
CALL = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"


def request(constraint=None):
    body = dict(messages=[dict(role="user", content="Read")], tools=TOOLS, tool_choice="auto")
    return dataclasses.replace(validate_request(body, "chat", "crucible"), constraint=constraint)


def parse(pieces, stream=False, constraint=None):
    """(content as fed, message, finish, streamed call deltas joined)."""
    output = ToolOutput(request(constraint), stream)
    fed = "".join(output.feed(piece) for piece in pieces)
    early = output.take_deltas()
    message, deltas, finish = output.finish("stop")
    return fed, message, finish, joined_calls(c for d in early + deltas for c in d.get("tool_calls") or ())


class Tok(GuardTokenizer):
    """One token for each text piece."""
    def __init__(self):
        self.pieces, self.ids = dict(GuardTokenizer.pieces), {}

    def id(self, text):
        if text not in self.ids:
            self.ids[text] = 3000 + len(self.ids)
            self.pieces[self.ids[text]] = text
        return self.ids[text]


def serve(parts, stream):
    """(finish, call arguments, engine jobs) of a reply whose output is parts (one token each)."""
    tokenizer = Tok()
    ids = [part if isinstance(part, int) else tokenizer.id(part) for part in parts]
    backend = SequenceBackend((ids, "stop"), *[([IM_END], "stop")] * 17)
    body = dict(model="crucible", messages=[dict(role="user", content="Hi")], enable_thinking=True,
                max_tokens=4096, stream=stream, tools=TOOLS)
    _, out = run(backend, body, tokenizer=tokenizer)
    if stream:
        choices = [event["choices"][0] for event in out if event.get("choices")]
        calls = joined_calls(c for choice in choices for c in choice["delta"].get("tool_calls") or ())
        finish = choices[-1]["finish_reason"]
    else:
        finish, calls = out["choices"][0]["finish_reason"], out["choices"][0]["message"].get("tool_calls") or []
    return finish, [call["function"]["arguments"] for call in calls], len(backend.submissions)


class ProseToolCallTests(unittest.TestCase):
    def assert_call(self, prose, pieces, stream):
        fed, message, finish, streamed = parse(pieces, stream)
        self.assertEqual(finish, "tool_calls", pieces)
        self.assertEqual(fed, prose)
        self.assertEqual(message["content"], prose)
        self.assertEqual([json.loads(call["function"]["arguments"]) for call in message["tool_calls"]],
                         [dict(path="a.py")])
        if stream:
            self.assertEqual([call["function"]["arguments"] for call in streamed], ['{"path":"a.py"}'])

    def test_prose_then_call_makes_the_call(self):
        for prose in (PROSE, QUOTED, "<tool_call> is the tag. ", "a <tool_call><tool_call> b\n"):
            for stream in (False, True):
                with self.subTest(prose=prose, stream=stream):
                    self.assert_call(prose, [prose + CALL], stream)

    def test_every_split_point(self):
        text = PROSE + CALL
        for stream in (False, True):
            for split in range(len(text) + 1):
                with self.subTest(stream=stream, split=split):
                    self.assert_call(PROSE, [text[:split], text[split:]], stream)
            with self.subTest(stream=stream, split="each character"):
                self.assert_call(PROSE, list(text), stream)

    def test_prose_with_no_call_is_content_without_fallback(self):
        output = ToolOutput(request())
        output.feed("Write <tool_call> then the function tag.")
        message, _, finish = output.finish("stop")
        self.assertEqual((message["content"], finish, output.fallback),
                         ("Write <tool_call> then the function tag.", "stop", False))

    def test_a_cut_call_start_stays_a_fallback(self):
        for tail in ("<tool_call>", "<tool_call>\n", "<tool_call>\n<funct", '<tool_call>{"name":"read"}'):
            with self.subTest(tail=tail):
                output = ToolOutput(request())
                output.feed("Now " + tail)
                message, _, finish = output.finish("length")
                self.assertEqual((message["content"], finish, output.fallback), ("Now " + tail, "length", True))

    def test_an_armed_grammar_keeps_the_first_start(self):
        _, message, finish, _ = parse([PROSE + CALL], constraint=dict(kind="chat", spec="{}"))
        self.assertEqual((finish, message["content"]), ("stop", PROSE + CALL))

    def test_answer_prose_then_call(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(serve(["r </think>\n\n", PROSE, CALL, IM_END], stream),
                                 ("tool_calls", ['{"path":"a.py"}'], 1))

    def test_reasoning_prose_then_call_then_end_of_turn(self):
        # The h03 shape: the model writes the call in its reasoning and ends its turn there.
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(serve([PROSE, CALL, IM_END], stream), ("tool_calls", ['{"path":"a.py"}'], 1))

    def test_invoke_prose_control(self):
        invoke = '<invoke name="read">\n<parameter name="path">a.py</parameter>\n</invoke>'
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(serve(["r </think>\n\n", "Use <invoke> here.\n", invoke, IM_END], stream),
                                 ("tool_calls", ['{"path":"a.py"}'], 1))


if __name__ == "__main__":
    unittest.main()

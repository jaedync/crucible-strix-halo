"""Plain and stream replies agree for the audit 1118 A4 F1, F2 and F3 shapes: the same calls (name and arguments),
the same finish reason and the same number of engine jobs. Also the F3 case that the ID rule cannot fix: the model
writes the THINK_END token itself while it quotes the tag. Synthetic text, one token for each text piece; the Hy4
cases use the real Hy4-flash tokenizer (HY4_CHECKPOINT, default ~/.cache/hy4-server/hf) and skip without it."""
import json
import os
import unittest
from pathlib import Path

from server import hy4_format as hy4
from server.tests.serve_fixtures import chunks, invoke, joined_calls
from server.tests.test_end_of_turn_guard import GuardTokenizer
from server.tests.test_think_budget import ANSWER, END, IM_END, SequenceBackend
from server.tests.test_tools import TOOLS

CHECKPOINT = Path(os.environ.get("HY4_CHECKPOINT", Path.home() / ".cache/hy4-server/hf"))


class TextTokenizer(GuardTokenizer):
    """One token for each text piece. END is the "</think>" token; the same text as other pieces is a quote."""
    think_end_id = None

    def __init__(self):
        self.pieces, self.ids = dict(GuardTokenizer.pieces), {}

    def id(self, text):
        if text not in self.ids:
            self.ids[text] = 3000 + len(self.ids)
            self.pieces[self.ids[text]] = text
        return self.ids[text]


class IdTokenizer(TextTokenizer):
    """A tokenizer with the THINK_END ID, as ModelTokenizer has: only END ends the reasoning."""
    think_end_id = END


def call(path):
    return "<tool_call>\n<function=read>\n<parameter=path>\n%s\n</parameter>\n</function>\n</tool_call>" % path


QUOTE = ["</", "think", ">"]  # "</think>" as plain pieces
PROSE = "I will make a <tool_call> now.\n"
INVOKE = '<invoke name="read">\n<parameter name="path">a.py</parameter>\n</invoke>'

# name: (tokenizer class, parts, request fields, service options); a part is a token ID or a text piece.
SHAPES = {
    # F3: a quoted end tag in plain pieces stays reasoning.
    "F3 quote then answer": (IdTokenizer, ["r ", *QUOTE, " r", END, "\n\n", "ok", IM_END], {}, {}),
    "F3 quote, example call, real call": (
        IdTokenizer, ["It ends with ", *QUOTE, " then ", call("ex.py"), ". Read a.py.", END, "\n\n", call("a.py"),
                      IM_END], dict(tools=TOOLS), {}),
    "F3 open case, no call": (IdTokenizer, ["r ", END, " r", END, "\n\n", "ok", IM_END], {}, {}),
    # F2: prose that names <tool_call> before a real call.
    "F2 answer prose then call": (TextTokenizer, ["r </think>\n\n", PROSE, call("a.py"), IM_END], dict(tools=TOOLS), {}),
    "F2 reasoning prose then call": (TextTokenizer, [PROSE, call("a.py"), IM_END], dict(tools=TOOLS), {}),
    "F2 backticks": (TextTokenizer, ["r </think>\n\n", "I emit a `<tool_call>` block:\n", call("a.py"), IM_END],
                     dict(tools=TOOLS), {}),
    "F2 invoke control": (TextTokenizer, ["r </think>\n\n", "Use <invoke> here.\n", INVOKE, IM_END],
                          dict(tools=TOOLS), {}),
    # F1: a call in the reasoning, </think>, an answer of whitespace only, the end of turn.
    "F1 empty answer": (TextTokenizer, ["r \n\n", call("a.py"), "\n", END, "\n\n", IM_END], dict(tools=TOOLS), {}),
    "F1 space answer": (TextTokenizer, ["r \n\n", call("a.py"), "\n", END, "\n\n", " ", "\n\n", IM_END],
                        dict(tools=TOOLS), {}),
    "F1 answer with text": (TextTokenizer, ["r \n\n", call("a.py"), "\n", END, "\n\n", "Done.", IM_END],
                            dict(tools=TOOLS), {}),
    "F1 guard off": (TextTokenizer, ["r \n\n", call("a.py"), "\n", END, "\n\n", IM_END], dict(tools=TOOLS),
                     dict(end_of_turn_guard=False)),
    "F1 with F3 quote": (IdTokenizer, ["r ", *QUOTE, " r\n\n", call("a.py"), "\n", END, "\n\n", IM_END],
                         dict(tools=TOOLS), {}),
}

# The finish and calls of each shape (the same in plain and stream mode).
EXPECTED = {
    "F3 quote then answer": ("stop", []),
    "F3 quote, example call, real call": ("tool_calls", [("read", '{"path":"a.py"}')]),
    "F3 open case, no call": ("stop", []),
    "F2 answer prose then call": ("tool_calls", [("read", '{"path":"a.py"}')]),
    "F2 reasoning prose then call": ("tool_calls", [("read", '{"path":"a.py"}')]),
    "F2 backticks": ("tool_calls", [("read", '{"path":"a.py"}')]),
    "F2 invoke control": ("tool_calls", [("read", '{"path":"a.py"}')]),
    "F1 empty answer": ("tool_calls", [("read", '{"path":"a.py"}')]),
    "F1 space answer": ("tool_calls", [("read", '{"path":"a.py"}')]),
    "F1 answer with text": ("stop", []),
    "F1 guard off": ("stop", []),
    "F1 with F3 quote": ("tool_calls", [("read", '{"path":"a.py"}')]),
}


def serve(tokenizer, parts, stream, fields=None, service=None, max_tokens=4096):
    """(finish, [(name, arguments)], reasoning, content, engine jobs) of a reply whose output is parts."""
    ids = [part if isinstance(part, int) else tokenizer.id(part) for part in parts]
    backend = SequenceBackend((ids, "stop"), *[([IM_END], "stop")] * 17)
    body = dict(model="crucible", messages=[dict(role="user", content="Hi")], enable_thinking=True,
                max_tokens=max_tokens, stream=stream, **(fields or {}))
    response = invoke(backend, tokenizer, body, service_options=service or None)
    return reply_parts(response, stream) + (len(backend.submissions),)


def reply_parts(response, stream):
    if stream:
        choices = [choice for event in chunks(response) for choice in event.get("choices") or ()]
        text = lambda field: "".join(choice["delta"].get(field) or "" for choice in choices)
        calls = joined_calls(c for choice in choices for c in choice["delta"].get("tool_calls") or ())
        finish, reasoning, content = choices[-1]["finish_reason"], text("reasoning_content"), text("content")
    else:
        choice = json.loads(response.body)["choices"][0]
        finish, calls = choice["finish_reason"], choice["message"].get("tool_calls") or []
        reasoning, content = choice["message"].get("reasoning_content") or "", choice["message"]["content"] or ""
    return finish, [(c["function"]["name"], c["function"]["arguments"]) for c in calls], reasoning.strip(), content


class ParityTest(unittest.TestCase):
    def test_plain_and_stream_give_the_same_calls_and_finish(self):
        for name, (tokenizer, parts, fields, service) in SHAPES.items():
            with self.subTest(name):
                plain = serve(tokenizer(), parts, False, fields, service)
                stream = serve(tokenizer(), parts, True, fields, service)
                self.assertEqual(plain[:2], EXPECTED[name])
                self.assertEqual(stream[:2], plain[:2])
                self.assertEqual(stream[2], plain[2])  # reasoning text
                self.assertEqual(stream[4], plain[4])  # engine jobs
                if plain[1]:
                    self.assertEqual(plain[4], 1)  # the call needs no guard continuation

    def test_a_quote_stays_reasoning_in_both_modes(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                _, _, reasoning, content, _ = serve(IdTokenizer(), SHAPES["F3 quote then answer"][1], stream)
                self.assertEqual((reasoning, content), ("r </think> r", "ok"))


class OpenCaseTest(unittest.TestCase):
    """The model writes the THINK_END token itself while it quotes the tag. The server and the engine grammar
    (engine/runtime/constraint.h kConstraintThinkEnd) both take that token as the close, and no server rule can tell
    it from a real close. So the reasoning ends at the first THINK_END token, and the rest of the quoted reasoning is
    the answer. This pins that behaviour (V-A4 F3, the case that the ID fix does not cover)."""

    def test_the_first_end_token_ends_the_reasoning(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                _, _, reasoning, content, jobs = serve(IdTokenizer(), SHAPES["F3 open case, no call"][1], stream)
                self.assertEqual((reasoning, content, jobs), ("r", " r</think>\n\nok", 1))

    def test_a_quoted_end_token_before_two_calls_makes_no_call(self):
        # The answer then holds the example call, text, and the real call: it does not parse as calls only. Plain
        # gives the text as content with finish "stop". Stream already sent the example call's deltas, so it ends
        # with "length" and clients do not run the call (main, Oct 7; audit A4 F4, LOW). The real call is lost in both.
        parts = ["It ends with ", END, " then ", call("ex.py"), ". Read a.py.", END, "\n\n", call("a.py"), IM_END]
        plain = serve(IdTokenizer(), parts, False, dict(tools=TOOLS))
        self.assertEqual(plain[:3], ("stop", [], "It ends with"))
        self.assertIn(call("a.py"), plain[3])
        stream = serve(IdTokenizer(), parts, True, dict(tools=TOOLS))
        self.assertEqual(stream[:3], ("length", [("read", '{"path":"ex.py"}')], "It ends with"))
        self.assertEqual((plain[4], stream[4]), (1, 1))


class ReadyBackend(SequenceBackend):
    constraint_ready = True  # the engine names the constraint key in its ready event: the server arms grammars


class ArmedGrammarTest(unittest.TestCase):
    """F2 in the reasoning with a grammar armed (review of a00f6a512, MEDIUM-1): a strict chat tool, and /v1/responses
    with its default tools (strict, as OpenAI). The grammar starts after </think>, so prose that names <tool_call> can
    occur in the reasoning: the reasoning parser reads it with no grammar. The answer keeps its grammar."""
    PARAMS = dict(type="object", properties=dict(path=dict(type="string")), required=["path"])

    def serve(self, path, body, stream):
        tokenizer = IdTokenizer()
        ids = [tokenizer.id(PROSE), tokenizer.id(call("a.py")), IM_END]
        backend = ReadyBackend((ids, "stop"), *[([IM_END], "stop")] * 17)
        response = invoke(backend, tokenizer, dict(body, stream=stream), path=path)
        self.assertIsNotNone(backend.submissions[0][1].constraint)  # the grammar is armed
        return response, backend

    def test_chat_strict_tool(self):
        tool = dict(type="function", function=dict(name="read", strict=True, parameters=self.PARAMS))
        body = dict(messages=[dict(role="user", content="Hi")], enable_thinking=True, max_tokens=4096, tools=[tool])
        for stream in (False, True):
            with self.subTest(stream=stream):
                response, backend = self.serve("/v1/chat/completions", body, stream)
                finish, calls, _, _ = reply_parts(response, stream)
                self.assertEqual((finish, calls, len(backend.submissions)),
                                 ("tool_calls", [("read", '{"path":"a.py"}')], 1))

    def test_responses_default_tool(self):
        tool = dict(type="function", name="read", description="Read.", parameters=self.PARAMS)
        body = dict(input="Hi", max_output_tokens=4096, reasoning=dict(effort="high"), tools=[tool])
        for stream in (False, True):
            with self.subTest(stream=stream):
                response, backend = self.serve("/v1/responses", body, stream)
                if stream:
                    events = [json.loads(line[6:]) for line in response.body.decode().splitlines()
                              if line.startswith("data: {")]
                    done = [event for event in events if event.get("type") == "response.completed"]
                    output = done[-1]["response"]["output"]
                else:
                    output = json.loads(response.body)["output"]
                calls = [(item["name"], json.loads(item["arguments"])) for item in output
                         if item["type"] == "function_call"]
                self.assertEqual(calls, [("read", dict(path="a.py"))])
                self.assertEqual(len(backend.submissions), 1)

    def test_the_answer_keeps_its_grammar(self):
        # The answer parser still has the request's grammar: its first <tool_call> is the call start (prose_start off).
        from server.tool_output import ToolOutput
        from server.tests.test_tool_call_prose import request
        answer = ToolOutput(request(constraint=dict(kind="chat", spec="{}")))
        self.assertFalse(answer.prose_start("<tool_call> now."))
        self.assertTrue(ToolOutput(request()).prose_start("<tool_call> now."))


class QwenTokenizerTest(unittest.TestCase):
    """The same shapes through ModelTokenizer: the synthetic checkpoint (the real added IDs), and the real checkpoint
    when CRUCIBLE_TEST_CKPT names one. The quote is "</think>" as plain pieces; the close is the THINK_END ID."""

    def tokenizers(self):
        import tempfile
        from server.tests.test_content_tokens import synthetic_checkpoint
        from server.tokenization import ModelTokenizer
        roots = [("synthetic", synthetic_checkpoint(Path(self.enterContext(tempfile.TemporaryDirectory()))))]
        if os.environ.get("CRUCIBLE_TEST_CKPT"):
            roots.append(("checkpoint", Path(os.environ["CRUCIBLE_TEST_CKPT"])))
        return [(label, ModelTokenizer(root)) for label, root in roots]

    def test_plain_and_stream_agree(self):
        made = ("tool_calls", [("read", '{"path":"a.py"}')])
        for label, tokenizer in self.tokenizers():
            encode = lambda text: tokenizer.tokenizer.encode(text, add_special_tokens=False).ids
            quote = [i for piece in QUOTE for i in encode(piece)]
            end, im_end = (tokenizer.tokenizer.token_to_id(tag) for tag in ("</think>", "<|im_end|>"))
            self.assertNotIn(end, quote)
            shapes = {
                "F3": (encode("It ends with ") + quote + encode(" then " + call("ex.py") + ". Read a.py.") + [end]
                       + encode("\n\n" + call("a.py")) + [im_end]),
                "F2 reasoning": encode(PROSE + call("a.py")) + [im_end],
                "F2 answer": encode("r") + [end] + encode("\n\n" + PROSE + call("a.py")) + [im_end],
                "F1": encode("Let me read it.\n\n" + call("a.py") + "\n") + [end] + encode("\n\n") + [im_end],
                "F1 with F3 quote": (encode("See ") + quote + encode(".\n\n" + call("a.py") + "\n") + [end]
                                     + encode("\n\n") + [im_end]),
            }
            for name, ids in shapes.items():
                for stream in (False, True):
                    with self.subTest(tokenizer=label, shape=name, stream=stream):
                        backend = SequenceBackend((ids, "stop"), *[([im_end], "stop")] * 17)
                        body = dict(messages=[dict(role="user", content="Hi")], enable_thinking=True,
                                    max_tokens=4096, stream=stream, tools=TOOLS)
                        finish, calls, _, _ = reply_parts(invoke(backend, tokenizer, body), stream)
                        self.assertEqual(((finish, calls), len(backend.submissions)), (made, 1))


@unittest.skipUnless((CHECKPOINT / "tokenizer.json").exists(), "no Hy4-flash tokenizer files (HY4_CHECKPOINT)")
class Hy4StreamTest(unittest.TestCase):
    """A4 F1 on Hy4-flash in stream mode: the same calls and finish as the plain reply."""
    CALL = (hy4.CALLS + hy4.CALL + "read" + hy4.ARG_KEY + "path" + hy4.ARG_KEY_END + hy4.ARG_VALUE + "a.py"
            + hy4.ARG_VALUE_END + hy4.CALL_END + hy4.CALLS_END)
    TOOL = dict(type="function", function=dict(name="read", description="Read a file.", parameters=dict(
        type="object", properties=dict(path=dict(type="string")), required=["path"])))

    @classmethod
    def setUpClass(cls):
        from server.tokenization import ModelTokenizer
        cls.tokenizer = ModelTokenizer(CHECKPOINT)

    def reply(self, reasoning, stream):
        stop = [sorted(hy4.STOP_IDS)[0]]
        ids = self.tokenizer.encode_prompt(reasoning) + stop
        backend = SequenceBackend((ids, "stop"), *[(stop, "stop")] * 17)
        body = dict(messages=[dict(role="user", content="Read a.py.")], tools=[self.TOOL], max_tokens=4096,
                    reasoning_effort="high", stream=stream)
        response = invoke(backend, self.tokenizer, body, service_options=dict(end_of_turn_guard=True))
        return reply_parts(response, stream)[:2] + (len(backend.submissions),)

    def test_plain_and_stream_agree(self):
        made = ("tool_calls", [("read", '{"path":"a.py"}')], 1)
        for answer, expected in (("\n\n", made), ("", made), ("\n\nDone.", ("stop", [], 1))):
            with self.subTest(answer=answer):
                text = "I need the file.\n" + self.CALL + hy4.THINK_END + answer
                self.assertEqual(self.reply(text, False), expected)
                self.assertEqual(self.reply(text, True), expected)


if __name__ == "__main__":
    unittest.main()

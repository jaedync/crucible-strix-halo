"""The THINK_END token ID ends the reasoning (audit 1118 A4 F3). A "</think>" that the model quotes as plain pieces
(the RA-8 prompt encodes a client "</think>" so) stays reasoning, as in the engine grammar and the forced close."""
import json
import unittest

from server.tests.serve_fixtures import chunks, invoke, joined_calls
from server.tests.test_end_of_turn_guard import CALL, CLOSE_CALL, VALUE, GuardTokenizer
from server.tests.test_think_budget import (ANSWER, BREAK, CLOSE, END, IM_END, PROMPT, REASON, SequenceBackend,
                                            chat)
from server.tests.test_tools import TOOLS
from server.thinking import ThinkSplitter

QUOTE = (90, 91, 92)  # "</think>" as plain pieces, not the END token
EXAMPLE, READ = 93, 94


class IdTokenizer(GuardTokenizer):
    pieces = GuardTokenizer.pieces | {90: "</", 91: "think", 92: ">", EXAMPLE: "ex.py", READ: ". Read a."}
    think_end_id = END


def run(tokens, stream, **fields):
    backend = SequenceBackend((tokens, "stop" if tokens[-1] == IM_END else "length"), ([ANSWER, IM_END], "stop"))
    response = invoke(backend, IdTokenizer(), chat(stream=stream, **fields))
    return backend, chunks(response) if stream else json.loads(response.body)


def streamed(events):
    deltas = [choice["delta"] for event in events for choice in event.get("choices") or ()]
    text = lambda field: "".join(delta.get(field) or "" for delta in deltas)
    calls = joined_calls(call for delta in deltas for call in delta.get("tool_calls") or ())
    finish = [choice["finish_reason"] for event in events for choice in event.get("choices") or ()][-1]
    return text("reasoning_content"), text("content"), calls, finish


class SplitterTest(unittest.TestCase):
    def test_only_the_end_token_ends_the_reasoning(self):
        splitter = ThinkSplitter(True, end_id=7)
        self.assertEqual(splitter.feed("a </", 1), ("a </", ""))
        self.assertEqual(splitter.feed("think>", 2), ("think>", ""))
        self.assertEqual(splitter.feed(" b</think>", 3), (" b</think>", ""))
        self.assertTrue(splitter.thinking)
        self.assertEqual(splitter.feed("x</think>", 7), ("x", ""))
        self.assertFalse(splitter.thinking)
        self.assertEqual(splitter.feed("\n\nok", 8), ("", "ok"))
        self.assertEqual(splitter.reasoning, "a </think> b</think>x")

    def test_a_tokenizer_without_the_id_ends_the_reasoning_on_the_text(self):
        splitter = ThinkSplitter(True)
        self.assertEqual(splitter.feed("a </", 1), ("a ", ""))
        self.assertEqual(splitter.feed("think>\n\nok", 2), ("", "ok"))
        self.assertFalse(splitter.thinking)


class ServeTest(unittest.TestCase):
    def test_a_quoted_end_tag_stays_in_the_reasoning(self):
        tokens = [REASON, *QUOTE, REASON, END, BREAK, ANSWER, IM_END]
        backend, body = run(tokens, False, max_tokens=2048)
        message = body["choices"][0]["message"]
        self.assertEqual((message["reasoning_content"], message["content"]), ("r </think>r", "ok"))
        self.assertEqual(body["usage"]["completion_tokens_details"], dict(reasoning_tokens=6))
        self.assertEqual(len(backend.submissions), 1)
        _, events = run(tokens, True, max_tokens=2048)
        self.assertEqual(streamed(events), ("r </think>r ", "ok", [], "stop"))

    def test_a_quoted_end_tag_and_call_in_the_reasoning_keep_the_real_call(self):
        tokens = [REASON, *QUOTE, REASON, CALL, EXAMPLE, CLOSE_CALL, READ, END, BREAK, CALL, VALUE, CLOSE_CALL, IM_END]
        for stream in (False, True):
            with self.subTest(stream=stream):
                backend, out = run(tokens, stream, max_tokens=4096, tools=TOOLS)
                if stream:
                    reasoning, content, calls, finish = streamed(out)
                else:
                    choice = out["choices"][0]
                    reasoning, content = choice["message"]["reasoning_content"], choice["message"]["content"]
                    calls, finish = choice["message"].get("tool_calls") or [], choice["finish_reason"]
                self.assertEqual(finish, "tool_calls")
                self.assertEqual([json.loads(call["function"]["arguments"]) for call in calls], [dict(path="a")])
                self.assertIn("</think>r <tool_call>", reasoning)
                self.assertIn("ex.py", reasoning)
                self.assertNotIn("ex.py", content or "")
                self.assertEqual(len(backend.submissions), 1)

    def test_a_quoted_end_tag_then_a_call_and_an_empty_answer_makes_the_call(self):
        # A4 F1 with F3: the empty-answer rule reads the answer after the END token, not after the first end-tag text.
        tokens = [REASON, *QUOTE, REASON, CALL, VALUE, CLOSE_CALL, END, BREAK, IM_END]
        for stream in (False, True):
            with self.subTest(stream=stream):
                backend, out = run(tokens, stream, max_tokens=4096, tools=TOOLS)
                if stream:
                    reasoning, content, calls, finish = streamed(out)
                else:
                    choice = out["choices"][0]
                    reasoning, content = choice["message"]["reasoning_content"], choice["message"]["content"]
                    calls, finish = choice["message"].get("tool_calls") or [], choice["finish_reason"]
                self.assertEqual(finish, "tool_calls")
                self.assertEqual([json.loads(call["function"]["arguments"]) for call in calls], [dict(path="a")])
                self.assertIn("</think>r <tool_call>", reasoning)
                self.assertFalse((content or "").strip())
                self.assertEqual(len(backend.submissions), 1)

    def test_the_cap_still_closes_after_a_quoted_end_tag(self):
        backend, body = run([*QUOTE] + [REASON] * 1500, False, max_tokens=2048)
        self.assertEqual(len(backend.submissions), 2)
        self.assertEqual(backend.submissions[1][0], PROMPT + list(QUOTE) + [REASON] * 1021 + list(CLOSE))
        self.assertEqual(backend.jobs[0].think_cap, 1024)
        message = body["choices"][0]["message"]
        self.assertEqual(message["content"], "ok")
        self.assertEqual(message["reasoning_content"], ("</think>" + "r " * 1021 + "\n\nTime is up.").strip())
        self.assertEqual(body["usage"]["completion_tokens_details"],
                         dict(reasoning_tokens=1024 + 2, reasoning_closed_at=1024, reasoning_closed_by="answer_room"))

"""Regression tests for </think> tokens appearing inside tool call arguments.

After a <tool_call> token starts inside reasoning, a </think> token closes reasoning rather than silently stripping
tokens from emitted call arguments: the truncated call is not emitted with altered arguments.
"""
import unittest

from server.tests.serve_fixtures import joined_calls
from server.tests.test_think_budget import REASON, SequenceBackend
from server.tests.test_toolcall_think import (BLANK, CLOSE, IM_END, OPEN, THINK_END, TOOL_END, TOOL_START, VALUE,
                                              call_chat, reply)

# The call's path value is "a.py</think>": the model wrote the end-tag token inside the argument.
CALL_WITH_TAG = [TOOL_START, OPEN, VALUE, THINK_END, CLOSE, TOOL_END]


class EndTagInsideACallTest(unittest.TestCase):
    def test_an_end_tag_token_inside_a_call_argument_is_kept(self):
        backend = SequenceBackend(([REASON, BLANK] + CALL_WITH_TAG + [IM_END], "stop"))
        _, body = reply(backend, call_chat())
        calls = body["choices"][0]["message"].get("tool_calls") or []
        self.assertNotIn('{"path":"a.py"}', [call["function"]["arguments"] for call in calls])
        self.assertEqual(calls, [])
        self.assertTrue(body["choices"][0]["message"]["reasoning_content"].endswith("a.py"))

    def test_an_end_tag_token_inside_a_call_argument_is_kept_in_the_stream(self):
        backend = SequenceBackend(([REASON, BLANK] + CALL_WITH_TAG + [IM_END], "stop"))
        _, events = reply(backend, call_chat(stream=True))
        deltas = [event["choices"][0]["delta"] for event in events if event.get("choices")]
        calls = joined_calls(call for delta in deltas for call in delta.get("tool_calls") or ())
        self.assertNotIn('{"path":"a.py"}', [call["function"]["arguments"] for call in calls])
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()

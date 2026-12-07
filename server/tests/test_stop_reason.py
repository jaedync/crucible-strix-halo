"""stop_reason: the client stop string that ended a reply, reported alongside token_ids.

When a request sends stop ["[/ANSWER]"] with return_token_ids, the server cuts the text at the stop string and keeps
every engine token in token_ids. Clients reading finish_reason "stop" use stop_reason to locate the exact stop string
boundary instead of trimming only the final token ID.

The three replies below use public CRUXEval items (output_prediction 0 and 1, input_prediction 2) with recorded
Qwen3.8 token pieces (23, 99 and 81 tokens). The client rule is to decode token_ids, cut at stop_reason, and obtain
the returned content.
"""
import json
import re

import pytest

from server.tests.serve_fixtures import PiecesTokenizer, ScriptBackend, chat, chunks, invoke

STOP = "[/ANSWER]"
END_OF_TURN = 248046  # <|im_end|>, a stop ID that the engine ends on (serve_fixtures.token_events)
REPLIES = ("[ANSWER]\nassert f('   OOP   ') == 'POO'\n[/ANSWER]",
           "[ANSWER]\nassert f([1, 2, 3, 7, 7, 6, 8, 4, 1, 2, 3, 5, 1, 3, 21, 1, 3], 3, 1) == "
           "[2, 7, 7, 6, 8, 4, 2, 5, 21]\n[/ANSWER]",
           "[ANSWER]\nassert f([1, 2, 7, 7, 6, 8, 4, 2, 5, 21, 3], 1, 3) == [2, 7, 7, 6, 8, 4, 2, 5, 21]\n[/ANSWER]")
COUNTS = (23, 99, 81)
# The Qwen3.8 pieces of these replies: one digit a token, "[/" and "ANS" "WER" "]" for the markers, a space before
# a word or an operator. The pieces of reply 0 are the real decode of its 23 engine IDs.
PIECE = re.compile(r"\[/|\[|ANS|WER|\],|\]|\(\[|\d|,| ==| \[|\)| (?=\d)| \w+|\w+|\s")
PIECES_0 = ["[", "ANS", "WER", "]", "\n", "assert", " f", "('", "  ", " O", "OP", "  ", " ')", " ==", " '", "PO", "O",
            "'", "\n", "[/", "ANS", "WER", "]"]


def pieces(index):
    if index == 0:
        return list(PIECES_0)
    found = PIECE.findall(REPLIES[index])
    assert "".join(found) == REPLIES[index]
    return found


def events(parts, stop_token=False, finish="length"):
    ids = list(range(20, 20 + len(parts))) + ([END_OF_TURN] if stop_token else [])
    return [{"event": "token", "id": token} for token in ids] + [
        {"event": "done", "prompt_tokens": 1, "completion_tokens": len(ids), "finish_reason": finish}]


def request(**options):
    return chat(**dict(max_tokens=100, temperature=0.0, stop=[STOP], enable_thinking=False, return_token_ids=True)
                | options)


@pytest.mark.parametrize("index", range(3))
def test_evidence_reply_names_its_stop_string_and_keeps_engine_tokens(index):
    parts = pieces(index)
    assert len(parts) == COUNTS[index]
    tokenizer = PiecesTokenizer(parts)
    backend = ScriptBackend(events(parts))
    response = invoke(backend, tokenizer, request())
    assert response.statuses == [200]
    body = json.loads(response.body)
    choice = body["choices"][0]
    content = REPLIES[index][:REPLIES[index].index(STOP)]
    assert choice["message"]["content"] == content
    assert choice["finish_reason"] == "stop"
    assert choice["stop_reason"] == STOP
    # The engine tokens stay as they are: every generated ID, including the stop string's IDs.
    assert choice["token_ids"] == list(range(20, 20 + COUNTS[index]))
    assert body["usage"]["completion_tokens"] == COUNTS[index]
    # Client decoding rule: decode the token IDs and cut at stop_reason.
    decoded = tokenizer.decode(choice["token_ids"])
    assert decoded[:decoded.find(choice["stop_reason"])] == content


def test_streamed_reply_names_its_stop_string_on_the_finish_chunk():
    parts = pieces(0)
    response = invoke(ScriptBackend(events(parts)), PiecesTokenizer(parts), request(stream=True))
    assert response.statuses == [200]
    choices = [choice for event in chunks(response) for choice in event["choices"]]
    assert "".join(choice["delta"].get("content", "") for choice in choices) == REPLIES[0][:-len(STOP)]
    last = choices[-1]
    assert last["finish_reason"] == "stop" and last["stop_reason"] == STOP
    assert all("stop_reason" not in choice for choice in choices[:-1])


def test_text_completion_names_its_stop_string():
    parts = pieces(0)
    body = dict(prompt="[PYTHON]\n[/PYTHON]\n[ANSWER]\n", max_tokens=100, stop=[STOP], return_token_ids=True)
    response = invoke(ScriptBackend(events(parts)), PiecesTokenizer(parts), body, path="/v1/completions")
    choice = json.loads(response.body)["choices"][0]
    assert choice["text"] == REPLIES[0][:-len(STOP)]
    assert choice["finish_reason"] == "stop" and choice["stop_reason"] == STOP


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", ["end_of_turn", "length"])
def test_a_reply_that_no_stop_string_ended_has_a_null_stop_reason(stream, ending):
    # An end-of-turn token ends the reply (stop_reason null), or max_tokens does.
    parts = ["assert", " f", "({", "})", " ==", " {}"]  # input_prediction 18 of the run without its wrapper
    script = events(parts, stop_token=True, finish="stop") if ending == "end_of_turn" else events(parts)
    response = invoke(ScriptBackend(script), PiecesTokenizer(parts),
                      request(stream=stream, max_tokens=len(parts) + 1 if ending == "end_of_turn" else len(parts)))
    assert response.statuses == [200]
    if stream:
        choice = [choice for event in chunks(response) for choice in event["choices"]][-1]
    else:
        choice = json.loads(response.body)["choices"][0]
        assert choice["message"]["content"] == "assert f({}) == {}"
    assert choice["finish_reason"] == ("stop" if ending == "end_of_turn" else "length")
    assert "stop_reason" in choice and choice["stop_reason"] is None

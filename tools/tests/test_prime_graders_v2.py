"""CPU-only contract tests for the v2 graders and the episode runner."""

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prime_agent as agent
import prime_grade as grade
import prime_if as rules
import prime_math as closed

needs_sandbox = pytest.mark.skipif(not grade.sandbox_available(), reason="Linux bubblewrap userns sandbox required")


@pytest.mark.parametrize(
    "text,gold",
    [
        (r"\boxed{\frac{1}{2}}", "1/2"),
        (r"\boxed{0.5}", r"\tfrac12"),
        (r"\boxed{\frac{54\sqrt6}{25}}", r"\frac{54 \sqrt{6}}{25}"),
        (r"\boxed{\sqrt{2}\cdot\sqrt{3}}", r"\sqrt6"),
        (r"\boxed{4\pi/3 + \sqrt{3}}", r"\frac{4 \pi}{3}+\sqrt{3}"),
        (r"\boxed{2^{25}\cdot 26!}", r"2^{25} \cdot 26!"),
        (r"\boxed{(3+\sqrt6)^{-1/3}}", r"(3+\sqrt{6})^{-1/3}"),
        (r"\boxed{\sqrt[3]{8}}", "2"),
        (r"\boxed{4{,}102{,}652}", "4102652"),
        (r"\boxed{4\,102\,652}", "4102652"),
        (r"\boxed{4,102,652}", "4102652"),
        (r"\boxed{74}", r"74^\circ"),
        (r"\boxed{N = 12}", "12"),
        (r"\boxed{x_{\min}=2\bigl(\sqrt5-1\bigr)}", r"2 \cdot (\sqrt{5}-1)"),
        (r"\boxed{\frac{448}{3}\text{ seconds}}", r"\frac{448}{3}"),
        (r"\boxed{\frac{138}{55} \approx 2.509}", r"\frac{138}{55}"),
        (r"\[ \boxed{\frac{a}{b}} \]" + "\n" + r"\[ \boxed{5}\,. \]", "5"),
        (r"So \boxed{256} ways are possible.", "256"),
        (r"\boxed{\frac{4+12\sqrt3}{13}} = \boxed{\frac{4(1+3\sqrt3)}{13}}", r"\frac{12\sqrt{3}+4}{13}"),
        (r"\boxed{-1013\ln(2026)}", r"-1013 \ln (2026)"),
        (r"\boxed{\mathbf{42}}", "42"),
        (r"\boxed{\text{42}}", "42"),
        (r"\boxed{x = \mathbf{42}}", "42"),
        (r"\boxed{42 \quad \text{s}}", "42"),
        (r"\boxed{42\text{ cm}^2}", "42"),
        (r"\boxed{84*2^-1}", "42"),
        (r"\boxed{e^-1}", r"\frac{1}{e}"),
        (r"\boxed{14 * +3}", "42"),
        (r"\boxed{2^3^2}", "512"),
        (r"- \boxed{42}", "42"),
        (r"* \boxed{42}", "42"),
        (r"**Answer:** \boxed{42}**", "42"),
        (r"\boxed{42} - the only value", "42"),
        (r"\boxed{74}^\circ", "74"),
        (r"\boxed{26!\,2^{25}}", r"2^{25} \cdot 26!"),
        (r"\boxed{2^{25}\,26!}", r"2^{25} \cdot 26!"),
        (r"\boxed{√23−2√3}", r"\sqrt{23}-2 \sqrt{3}"),
        (r"\boxed{\frac{1}{46}\binom{2024}{990}+\frac12}", r"\frac{1}{46}\binom{2024}{990}+\frac{1}{2}"),
    ],
)
def test_closed_form_accepts(text, gold):
    assert closed.correct(text, gold)


@pytest.mark.parametrize(
    "text,gold",
    [
        ("12", "12"),
        (r"\boxed{}", "12"),
        (r"\boxed{12", "12"),
        (r"\boxed{4} or \boxed{5}", "5"),
        (r"-\boxed{5}", "5"),
        (r"x - \boxed{5}", "5"),
        (r"\boxed{42} + 1", "42"),
        (r"\boxed{42}\cdot 2", "42"),
        (r"\boxed{42}^2", "42"),
        (r"\boxed{42}0", "42"),
        (r"1 + \boxed{42}", "42"),
        (r"\frac{1}{2}\cdot\boxed{42}", "42"),
        (r"2*\boxed{42}", "42"),
        (r"\boxed{(1,200)}", "1200"),
        (r"\boxed{4\mathbf{2}}", "8"),
        (r"\boxed{42\text{ or 43}}", "42"),
        (r"\boxed{42\text{ million}}", "42"),
        (r"\boxed{5}" + "\n" + r"\boxed{6}", "5"),
        (r"\boxed{0.3333333333}", "1/3"),
        (r"\boxed{3.14159265358979}", r"\pi"),
        (r"\boxed{1.7320508}", r"\sqrt{3}"),
        (r"\boxed{x+1}", "2"),
        (r"\boxed{2 3}", "6"),
        (r"\boxed{2^10}", "0"),
        (r"\boxed{\frac123}", r"\frac{3}{2}"),
        (r"\boxed{(1,2)}", "12"),
        (r"\boxed{1/0}", "1"),
        (r"\boxed{\sqrt{-1}}", "1"),
        (r"\boxed{\log 100}", "2"),
        (r"\boxed{9^{9^{9^9}}}", "1"),
        (r"\boxed{99999999!}", "1"),
        (r"\boxed{__import__('os')}", "1"),
        (r"\boxed{" + "(" * 500 + "1" + ")" * 500 + "}", "1"),
    ],
)
def test_closed_form_rejects(text, gold):
    assert not closed.correct(text, gold)


def test_large_integers_stay_exact():
    assert closed.correct(rf"\boxed{{{3**2025}}}", "3^{2025}")
    assert not closed.correct(rf"\boxed{{{3**2025 + 1}}}", "3^{2025}")


def test_products_of_large_powers_are_rejected():
    # Each power is within the limit. The product is not, and its conversion to decimal took seconds.
    with pytest.raises(closed.Unreadable, match="Number too large"):
        closed.evaluate("*".join(["2^{49999}"] * 20) + r"+\pi")


@pytest.mark.parametrize(
    "text",
    [
        r"\boxed{" + "+".join([r"\sqrt{2^{49999}}"] * 100) + "}",
        r"\boxed{" + " " * 200_000 + "x}",
        "x" + " " * 200_000 + r"\boxed{2}",
    ],
)
def test_hard_math_text_is_graded_quickly(text):
    # Roots of unrounded integers needed more than 60 seconds. Trailing-space patterns can be quadratic.
    start = time.monotonic()
    assert not closed.correct(text, "1")
    assert time.monotonic() - start < 10


PALINDROMES = "level radar civic kayak rotor refer madam tenet stats solos"
# Name: (arguments, text that follows the rule, text that breaks it).
RULES = {
    "count:word_count_range": ({"min_words": 2, "max_words": 3}, "one two", "one two three four"),
    "count:unique_word_count": ({"N": 3}, "a b, c", "a A a. b"),
    "count:conjunctions": ({"small_n": 2}, "this and that, but no", "and and"),
    "count:person_names": ({"N": 2}, "Emma met Liam", "Emma met emma"),
    "count:numbers": ({"N": 2}, "1 and 22", "1, 2 and 3"),
    "count:pronouns": ({"N": 2}, "I like it", "I like cake"),
    "count:punctuation": ({}, "a, b; c: d. e! f? g?!", "a, b; c: d. e?!"),
    "count:words_japanese": ({"N": 2.0}, "one 日本 two ねこ", "one 日本 two cat"),
    "count:keywords_multiple": (
        {f"keyword{i}": w for i, w in enumerate("abcde", 1)},
        "a b b c c c d d d d d e e e e e e e",
        "a b b c c c d d d d d e e e e e e",
    ),
    "words:alphabet": ({}, "You zip apples badly", "a c"),
    "words:vowel": ({}, "cat sit on", "cat sit on red"),
    "words:consonants": ({}, "strong plans", "strong idea"),
    "words:palindrome": ({}, PALINDROMES, PALINDROMES.replace("level", "lever")),
    "words:prime_lengths": ({}, "to the seven", "a to"),
    "words:repeats": ({"small_n": 2}, "a a b", "a a A"),
    "words:paragraph_last_first": ({}, "Go now, go!\nstop, stop", "Go now"),
    "words:no_consecutive": ({}, "big cat bites", "big bad cat"),
    "words:words_position": ({"keyword": "sun"}, "The sun or sun shines.", "The sun shines today."),
    "format:parentheses": ({}, "([{([x])}])", "([{(x)}])"),
    "format:quotes": ({}, '"a \'b "c" d\' e"', "\"a 'b' c\""),
    "format:newline": ({}, "one\ntwo", "one two"),
    "format:line_indent": ({}, "a\n b\n  c", "a\n b\n c"),
    "format:list": ({"sep": "!?!?"}, "!?!? a\n!?!? b", "- a\n- b"),
    "format:sub-bullets": ({}, "* a\n - b", "* a\n - b\n* c"),
    "format:no_whitespace": ({}, "abc", "a c"),
    "repeat:repeat_change": ({"prompt_to_repeat": "Write a poem"}, "Compose a poem", "Write a poem"),
    "repeat:repeat_span": (
        {"prompt_to_repeat": "zero one two three", "n_start": 1.0, "n_end": 2.0},
        "one two",
        "zero one two",
    ),
    "keywords:existence": ({"keywords": ["sun", "moon"]}, "Sun and moon", "sun"),
    "keywords:frequency": ({"keyword": "a", "frequency": 2, "relation": "at least"}, "a a", "a"),
    "keywords:forbidden_words": ({"forbidden_words": ["cat"]}, "concatenate", "a Cat"),
    "keywords:letter_frequency": (
        {"letter": "z", "let_frequency": 2, "let_relation": "less than"},
        "z",
        "Zz",
    ),
    "length_constraints:number_words": ({"num_words": 3, "relation": "less than"}, "a b", "a b c"),
    "length_constraints:number_paragraphs": ({"num_paragraphs": 2}, "a\n***\nb", "a\n***\nb\n***\nc"),
    "length_constraints:nth_paragraph_first_word": (
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
        "First.\n\nThen, this.",
        "First.\n\nNow this.",
    ),
    "detectable_content:number_placeholders": ({"num_placeholders": 2}, "[a] [b]", "[a]"),
    "detectable_content:postscript": ({"postscript_marker": "P.S."}, "x\nP. S. y", "x"),
    "detectable_format:number_bullet_lists": ({"num_bullets": 2}, "* a\n- b", "* a"),
    "detectable_format:constrained_response": ({}, "My answer is no.", "No."),
    "detectable_format:number_highlighted_sections": ({"num_highlights": 2}, "*a* **b**", "*a*"),
    "detectable_format:multiple_sections": (
        {"section_spliter": "Section", "num_sections": 2},
        "Section 1\na\nSection 2\nb",
        "Section 1\na",
    ),
    "detectable_format:json_format": ({}, '@@@json\n{"a": 1}\n@@@'.replace("@", "\x60"), "{a}"),
    "detectable_format:title": ({}, "<<Title>>\nx", "<Title>"),
    "combination:two_responses": ({}, "a\n******\nb", "a\n******\na"),
    "combination:repeat_prompt": ({"prompt_to_repeat": "Say hi."}, "Say hi. Hi!", "Hi! Say hi."),
    "startend:end_checker": ({"end_phrase": "The end."}, "x. The end.", "The end. x"),
    "startend:quotation": ({}, '"x"', '"x'),
    "change_case:english_capital": ({}, "ALL CAPS 1", "ALL Caps"),
    "change_case:english_lowercase": ({}, "all low 1", "All low"),
    "punctuation:no_comma": ({}, "a b", "a, b"),
}


def test_every_rule_has_a_case():
    assert RULES.keys() == rules.CHECKS.keys()


@pytest.mark.parametrize("name", sorted(RULES))
def test_rule(name):
    args, good, bad = RULES[name]
    assert rules.follows(good, [[name, args]])
    assert not rules.follows(bad, [[name, args]])
    assert not rules.follows("  \n", [[name, args]])


@pytest.mark.parametrize(
    "name,args,text",
    [
        ("format:parentheses", {}, "(((((()"),
        ("format:parentheses", {}, "([{([x"),
        ("format:quotes", {}, 'I said "don\'t" and "can\'t"'),
        ("count:words_japanese", {"N": 5}, "hello world"),
    ],
)
def test_degenerate_answers_do_not_follow_a_rule(name, args, text):
    assert not rules.follows(text, [[name, args]])


@pytest.mark.parametrize(
    "name,args,text",
    [
        ("detectable_format:number_bullet_lists", {"num_bullets": 1}, "x" + "\n" * 200_000 + "x"),
        ("detectable_content:number_placeholders", {"num_placeholders": 1}, "[" * 200_000),
        ("detectable_format:title", {}, "<" * 200_000),
    ],
)
def test_long_answers_are_graded_in_linear_time(name, args, text):
    # The quadratic patterns needed 14 to 95 seconds for these texts. A linear scan needs milliseconds.
    start = time.monotonic()
    assert not rules.follows(text, [[name, args]])
    assert time.monotonic() - start < 5


def test_line_scans_keep_the_published_matches():
    assert rules.CHECKS["detectable_format:number_bullet_lists"]("a\n\n \n  * b\n\n- c\n**d**", 2)
    assert rules.CHECKS["detectable_content:number_placeholders"]("[[a] b] [c\n] []", 2)
    assert not rules.CHECKS["detectable_content:number_placeholders"]("[[a] b] [c\n] []", 3)
    for text, expected in (("<<>>", False), ("<<a>>", True), ("<< >> <<b>>", True), ("<<a\n>>", False)):
        assert rules.CHECKS["detectable_format:title"](text) is expected


def test_all_rules_must_hold():
    both = [["punctuation:no_comma", {}], ["change_case:english_lowercase", {}]]
    assert rules.follows("fine text", both)
    assert not rules.follows("Fine text", both)
    task = {"kind": "instruction", "gold": both}
    assert grade.verify(task, {"finish_reason": "stop", "content": "fine text"})
    assert not grade.verify(task, {"finish_reason": "length", "content": "fine text"})


def test_outcomes_separate_limits_from_wrong_answers():
    task = {"kind": "closed", "gold": "5"}

    def outcome(text, reason="stop"):
        return grade.outcome(task, {"finish_reason": reason, "content": text})

    assert outcome(r"\boxed{5}") == "passed"
    assert outcome(r"\boxed{6}") == "wrong"
    assert outcome("I am not sure.") == "no_answer"
    assert outcome(r"\boxed{5}", "length") == "capped"
    assert outcome("", "invalid_tool_call") == "wrong"
    assert (
        grade.outcome({"kind": "mcq", "gold": "A"}, {"finish_reason": "stop", "content": "A or B"})
        == "no_answer"
    )
    code = {"kind": "code", "gold": []}
    assert grade.outcome(code, {"finish_reason": "stop", "content": "print(1)"}) == "no_answer"


@needs_sandbox
def test_code_limits_and_token_comparison():
    limits = {"cpu": 3, "memory": 1 << 30, "output": 1 << 20}
    task = {"kind": "code", "limits": limits, "gold": [{"input": "2", "output": "1\n2\n"}]}

    def check(source):
        return grade.verify(
            task, {"finish_reason": "stop", "content": f"\x60\x60\x60python\n{source}\n\x60\x60\x60"}
        )

    assert check("for i in range(int(input())): print(i + 1, end=' \\n')")
    assert not check("print(1)")
    assert not check("print(12)")
    assert not check("while True: pass")
    # A correct output does not excuse a crash.
    assert not check("print(1)\nprint(2)\nraise SystemExit(1)")
    assert check("x = bytearray(700 << 20)\nprint(1)\nprint(2)")


BOX = """
from datetime import datetime

class Box:
    def __init__(self):
        self.items = []
        self._secret = 0

    def _load_scenario(self, scenario, long_context=False):
        self.items = list(scenario.get("items", []))

    def put(self, name, count=1):
        self.items += [name] * count
        return {"items": len(self.items)}

    def look(self):
        return {"items": self.items}

    def today(self):
        return str(datetime.today())

    def fail(self):
        raise ValueError("broken")

    def spin(self):
        while True:
            pass
"""


def call(name, /, **kwargs):
    return {"name": name, "kwargs": kwargs}


def wire(name, text="{}"):
    return {"type": "function", "function": {"name": name, "arguments": text}}


def box_task(**changes):
    names = ["put", "look", "today", "fail", "spin"]
    tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in names]
    task = {
        "id": "box",
        "kind": "agent",
        "prompt": "Look.",
        "modules": {"Box": BOX},
        "methods": {"Box": names},
        "config": {"Box": {"items": ["a"]}},
        "tools": tools[1:],
        "turns": [{"content": "Look."}, {"content": agent.MORE_TOOLS, "tools": tools[:1]}],
        "gold": [[], [dict(call("put"), args=["b"])]],
    }
    return dict(task, **changes)


def judged(calls, **changes):
    return agent.verify(box_task(**changes), {"finish_reason": "stop", "turns": calls})


@needs_sandbox
def test_judge_compares_state_and_results():
    put = call("put", name="b")
    assert judged([[], [put]])
    assert judged([[call("look")], [call("look"), put]])
    assert judged([[], [call("unknown"), put]])
    assert not judged([[], []])
    assert not judged([[], [put, put]])
    assert not judged([[], [call("put", name="c")]])
    assert not judged([[put], []])
    # The right state is not sufficient: the reference results must occur too.
    assert not judged([[], [call("look")]], gold=[[], [call("today")]])
    assert not judged([[], [call("today")]], gold=[[], [call("today"), call("today")]])
    assert not agent.verify(box_task(), {"finish_reason": "length", "turns": [[], [put]]})
    assert not agent.verify(box_task(), {"finish_reason": "stop", "turns": [[]]})


@needs_sandbox
def test_simulator_exposes_documented_methods_only():
    [results] = agent.simulate(
        box_task(turns=[{"content": "Look.", "tools": box_task()["turns"][1]["tools"]}]),
        "play",
        [[call("_load_scenario", scenario={}), call("fail"), call("put"), call("today")]],
    )
    assert results[0].startswith("Error during execution: name '_load_scenario'")
    assert results[1] == "Error during execution: broken"
    assert "missing 1 required positional argument" in results[2]
    assert results[3] == "2026-01-01 00:00:00"


@needs_sandbox
def test_a_function_does_not_run_before_the_turn_that_offers_it():
    put = call("put", name="b")
    early, late = agent.simulate(box_task(), "play", [[put], [put]])
    assert early == ["Error during execution: name 'put' is not defined"]
    assert late == ['{"items": 2}']
    assert not judged([[put], [call("look")]])
    # A failed early attempt does no harm when the model repeats it after the offer.
    assert judged([[put], [put]])


@needs_sandbox
def test_one_result_does_not_answer_two_turns():
    turns = [{"content": "What day is it?"}, {"content": "And now?"}]
    gold = [[call("today")], [call("today")]]
    assert judged(gold, turns=turns, gold=gold)
    assert not judged([[call("today")], [call("nonexistent")]], turns=turns, gold=gold)
    # An extra earlier result is still valid, because the model already has it.
    assert judged([[call("today"), call("today")], [call("look")]], turns=turns, gold=gold)
    assert not judged([[call("today"), call("today")], []], turns=turns, gold=gold)


@needs_sandbox
def test_a_replay_that_hits_a_limit_fails_the_task_only(monkeypatch):
    monkeypatch.setattr(agent, "LIMITS", dict(agent.LIMITS, cpu=1))
    assert not judged([[], [call("put", name="b"), call("spin")]])


def test_arguments_must_be_strict_json():
    assert agent.decode(wire("look", '{"a": [1.5, "é"]}')) == call("look", a=[1.5, "é"])
    for text in ("", '{"a":NaN}', '{"a":[{"b":-Infinity}]}', '{"a":1e309}', r'{"a":"\ud800"}', "[]", "{"):
        assert agent.decode(wire("look", text)) is None


def replies(*items):
    """Return a send function that plays a list of (content, calls, finish reason)."""
    log = []
    items = iter(items)

    def send(messages, tools):
        content, calls, reason = next(items)
        log.append((json.loads(json.dumps(messages)), [t["function"]["name"] for t in tools]))
        reply = {"content": content, "tool_calls": calls, "finish_reason": reason}
        reply.update(prompt_tokens=5, completion_tokens=3, total_tokens=8, thinking_tokens=2, output_tokens=1)
        raw = [{"choices": [{"delta": {"reasoning_content": "hm"}}]}, {"choices": []}]
        return raw, 0.1, 0.5, reply

    return send, log


@needs_sandbox
def test_episode_runs_tools_and_offers_late_functions():
    send, log = replies(
        ("", [wire("look")], "tool_calls"),
        ("It has a.", [], "stop"),
        ("", [wire("put", '{"name":"b"}'), wire("look")], "tool_calls"),
        ("Done.", [], "stop"),
    )
    row = agent.episode(box_task(), send)
    assert row["finish_reason"] == "stop" and row["steps"] == 4
    assert row["turns"] == [[call("look")], [call("put", name="b"), call("look")]]
    assert row["completion_tokens"] == 12 and row["wall_s"] == 2 and row["ttft_s"] == 0.1
    assert len(row["raw"]) == 4
    assert "put" not in log[0][1] and "put" in log[2][1]
    final = log[3][0]
    assert [m["role"] for m in final] == ["user", "assistant", "tool", "assistant", "user", "assistant", "tool", "tool"]
    assert final[1]["reasoning_content"] == "hm"
    assert final[1]["tool_calls"][0]["id"] == final[2]["tool_call_id"] == "call00000"
    assert [m["tool_call_id"] for m in final[-2:]] == ["call00001", "call00002"]
    assert final[-1]["content"] == '{"items": ["a", "b"]}'
    assert agent.verify(box_task(), row)
    assert grade.outcome(box_task(), row) == "passed"


@needs_sandbox
def test_episode_limits():
    look = ("", [wire("look")], "tool_calls")
    send, log = replies(*[look] * 30)
    row = agent.episode(box_task(), send)
    assert row["finish_reason"] == "step_limit" and len(log) == agent.STEP_LIMIT
    assert grade.outcome(box_task(), row) == "capped"
    row = agent.episode(box_task(), replies(look, ("", [], "length"))[0])
    assert row["finish_reason"] == "length" and grade.outcome(box_task(), row) == "capped"
    for bad in ("{", "[]", '{"a":1,"a":2}'):
        row = agent.episode(box_task(), replies(("", [wire("look", bad)], "tool_calls"))[0])
        assert row["finish_reason"] == "invalid_tool_call"
        assert grade.outcome(box_task(), row) == "wrong"


@needs_sandbox
def test_a_model_call_that_hangs_ends_the_episode(monkeypatch):
    monkeypatch.setattr(agent, "LIMITS", dict(agent.LIMITS, cpu=1))
    row = agent.episode(box_task(), replies(("", [wire("spin")], "tool_calls"))[0])
    assert row["finish_reason"] == "simulator_limit"
    assert grade.outcome(box_task(), row) == "wrong"


def test_missing_usage_stays_missing():
    def send(messages, tools):
        reply = dict.fromkeys(
            ("prompt_tokens", "completion_tokens", "total_tokens", "thinking_tokens", "output_tokens")
        )
        return [], None, 0.1, dict(reply, content="", tool_calls=[], finish_reason="invalid_tool_call")

    row = agent.episode(box_task(), send)
    assert row["completion_tokens"] is None and row["finish_reason"] == "invalid_tool_call"

"""Behavior receipts are untrusted. These solutions do not use the grading oracles."""
from functools import cache
import json
import subprocess
from pathlib import Path

import pytest

from tools.qualification import kld_behavior as behavior


TOOLS = (
    '{"name":"read_bin","arguments":{"aisle":"C-12","slot":1}}',
    '{"name":"reserve","arguments":{"item":"bolt","units":3,"expedite":false}}',
    '{"name":"route","arguments":{"stops":["Z03","N09"],"return":true}}',
    '{"name":"set_limits","arguments":{"sensor":"M4","limits":{"min":-5,"max":12}}}',
    r'{"name":"label","arguments":{"title":"Caf\u00e9 \"Nord\"","copies":2}}',
    '{"name":"move","arguments":{"source":"B01","dest":"B11","lots":[7,13]}}',
    '{"name":"weigh","arguments":{"scale":0,"tare":false}}',
    '{"name":"close","arguments":{"case":"R-017","reason":null}}',
)
REPAIRS = (
    ("x // y", "(x + y - 1) // y"),
    ("x - y", "x - y if x >= y else y - x"),
    ("(x // y + 1) * y", "x - x % y"),
    ("y - x % y", "(-x) % y"),
    ("x - y if x >= y else -1", "x - y if x >= y else 0"),
    ("x // 2 if y % 2 else 0", "(x + 1) // 2 if y % 2 else 0"),
    ("y - x if x < y else 0", "y - x + 1 if x <= y else 0"),
    ("(x + y // 3) // y", "(2 * x + y) // (2 * y)"),
)
CURRENT = (
    "LOT-936279=954941", "LOT-230528=172479", "LOT-485360=225360", "LOT-958378=334339",
    "LOT-393290=530826", "LOT-198635=793158", "LOT-786095=424487", "LOT-339162=745223",
)
SUPERSEDED = (839493, 708159, 986153, 921530, 364089, 346797, 519386, 666012)


def repair(old, new):
    return ("--- a/solve.py\n+++ b/solve.py\n@@ -1,2 +1,2 @@\n def solve(x, y):\n"
            f"-    return {old}\n+    return {new}\n")


def example_records(scope):
    """Return fresh records in the order of the requested scope."""
    patches = tuple(repair(*pair) for pair in REPAIRS)
    outputs = {"full": TOOLS + patches + CURRENT, "smoke_only": TOOLS[:2] + patches[:2]}
    return [dict(task_id=i, output=text, repeat=text) for i, text in enumerate(outputs[scope])]


@cache
def prompt_bytes():
    import numpy as np
    prompts = [[i+1, 5, 6] for i in range(16)]
    prompts.extend(behavior.recall_ids(i, lambda text: list(text.encode())) for i in range(8))
    return tuple(np.asarray(ids, '<u4').tobytes() for ids in prompts)


def prompt_pins():
    from hashlib import sha256
    return [sha256(raw).hexdigest() for raw in prompt_bytes()]


def captured_records(scope):
    records = example_records(scope)
    pins = prompt_pins()
    for row in records:
        i = row['task_id']
        source = i if scope == 'full' or i < 2 else i+6
        for arm in ('output', 'repeat'):
            row[arm] = dict(text=row[arm], prompt_sha256=pins[source], token_count=20, stop_reason='stop')
    return records


@pytest.mark.parametrize('changes', [
    dict(index=False), dict(ids_offset=0.0), dict(ids_count=1), dict(prompt_sha256='f'*64), dict(cap=255),
    dict(stop_ids=[]), dict(stop_ids=[260]), dict(stop_ids=[False]), dict(stop_ids=[7, 7]),
    dict(specials={}), dict(specials=[[0]]), dict(specials=[[True, 'x']]), dict(specials=[[260, 'x']]),
    dict(specials=[[0, '']]), dict(specials=[[0, 1]]), dict(specials=[[1, 'a'], [1, 'b']]),
])
def test_frozen_behavior_metadata(monkeypatch, changes):
    from types import SimpleNamespace
    from kld_test_pack import _prompts
    from tools.kld_reference.schema import parse
    from tools.qualification import kld_replay
    files = _prompts()
    items = [parse(line) for line in files['behavior.jsonl'].splitlines()]
    bundle = SimpleNamespace(payload=files.__getitem__, vocab=260, identity=dict(family='fixture'))
    monkeypatch.setattr(kld_replay.inputs, 'lines', lambda *args: items)
    kld_replay._prompts(bundle, prompt_pins())
    items[0].update(changes)
    with pytest.raises(ValueError):
        kld_replay._prompts(bundle, prompt_pins())


@pytest.mark.parametrize('family,vocab,rank', [('qwen4', 248320, 248043), ('nemochonk', 262144, 1000)])
def test_special_cannot_replace_a_text_rank(monkeypatch, family, vocab, rank):
    from types import SimpleNamespace
    from kld_test_pack import _prompts
    from tools.kld_reference.schema import parse
    from tools.qualification import kld_replay
    files = _prompts()
    items = [parse(line) for line in files['behavior.jsonl'].splitlines()]
    items[0]['specials'] = [[rank, 'replacement']]
    bundle = SimpleNamespace(payload=files.__getitem__, vocab=vocab, identity=dict(family=family))
    monkeypatch.setattr(kld_replay.inputs, 'lines', lambda *args: items)
    with pytest.raises(ValueError, match='special'):
        kld_replay._prompts(bundle, prompt_pins())


def test_short_recall_prompt_fails_even_with_a_matching_pin(monkeypatch):
    from types import SimpleNamespace
    from kld_test_pack import _prompts
    from tools.kld_reference.schema import parse, sha
    from tools.qualification import kld_replay
    files = _prompts()
    items = [parse(line) for line in files['behavior.jsonl'].splitlines()]
    last = items[-1]
    raw = files['behavior.u32'][:4*last['ids_offset']] + bytes(4)
    pins = prompt_pins()
    pins[-1] = sha(bytes(4))
    last.update(ids_count=1, prompt_sha256=pins[-1])
    monkeypatch.setattr(kld_replay.inputs, 'lines', lambda *args: items)
    with pytest.raises(ValueError, match='recall'):
        kld_replay._prompts(SimpleNamespace(payload=lambda name: raw, vocab=260, identity=dict(family='fixture')), pins)


def test_replay_checks_both_prompt_ids_caps_and_stops():
    for scope in ('smoke_only', 'full'):
        records = captured_records(scope)
        assert behavior.validate_captures(records, scope, prompt_pins()) == example_records(scope)
        with pytest.raises(ValueError):
            behavior.validate_captures(example_records(scope), scope, prompt_pins())
    for task, cap in ((0, 256), (8, 768), (16, 64)):
        for arm in ('output', 'repeat'):
            for field, value in [('prompt_sha256', 'e'*64), ('stop_reason', 'length'), ('stop_reason', 'timeout'),
                                 ('token_count', cap+1), ('token_count', True), ('token_count', 0)]:
                rows = captured_records('full')
                rows[task][arm][field] = value
                with pytest.raises(ValueError):
                    behavior.validate_captures(rows, 'full', prompt_pins())


@pytest.fixture(scope="module")
def sandbox_available():
    # Probe the kernel feature independently of the submitted code and its grader.
    bwrap = "/usr/bin/bwrap"
    if not Path(bwrap).is_file() or not Path("/usr/bin/python3").is_file():
        return False
    probe = [bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
             "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
             "--symlink", "usr/lib64", "/lib64", "/usr/bin/true"]
    try:
        return subprocess.run(probe, env={}, timeout=4, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.parametrize(("scope", "count"), [("full", 24), ("smoke_only", 4)])
def test_independent_solutions_or_explicit_sandbox_failure(sandbox_available, scope, count):
    records = example_records(scope)
    if not sandbox_available:
        with pytest.raises(ValueError, match="sandbox unavailable"):
            behavior.grade_suite(records, scope)
        return
    assert behavior.grade_suite(records, scope) == count


def test_every_output_is_regraded_twice(monkeypatch):
    calls = []
    for name in ("_tool", "_patch", "_recall"):
        def record(index, text, kind=name):
            calls.append((kind, index, text))
        monkeypatch.setattr(behavior, name, record)
    for scope, width in (("smoke_only", 2), ("full", 8)):
        calls.clear()
        rows = example_records(scope)
        assert behavior.grade_suite(rows, scope) == len(rows)
        kinds = ["_tool", "_patch"] if width == 2 else ["_tool", "_patch", "_recall"]
        expected = [(kind, i, rows[k * width + i]["output"]) for k, kind in enumerate(kinds) for i in range(width)]
        assert sorted(calls) == sorted(expected * 2)


def test_scope_count_order_type_and_repeat_are_mandatory():
    rows = example_records("smoke_only")
    for scope in ("quick", "full", "compact_audit", None, [], True):
        with pytest.raises(ValueError, match="scope|count"):
            behavior.grade_suite(rows, scope)
    for invalid in (None, {}, tuple(rows), [], rows[1:], rows + rows[:1], example_records("full")):
        with pytest.raises(ValueError, match="count|list"):
            behavior.grade_suite(invalid, "smoke_only")
    for invalid in [rows[::-1], [rows[0], rows[0], *rows[2:]], [None, *rows[1:]]]:
        with pytest.raises(ValueError, match="task"):
            behavior.grade_suite(invalid, "smoke_only")
    first = rows[0]
    for item in (dict(first, passed=True), dict(first, task_id=False), dict(first, task_id=0.0),
                 dict(first, task_id="0"), dict(first, output=None), dict(first, repeat=1),
                 dict(first, repeat=TOOLS[0] + " "), {"task_id": 0, "output": TOOLS[0]}):
        with pytest.raises(ValueError, match="task 0"):
            behavior.grade_suite([item, *rows[1:]], "smoke_only")


@pytest.mark.parametrize("text", [
    "", "{", "[]", "true", "null", TOOLS[0] + TOOLS[0], TOOLS[0] + " done", "call " + TOOLS[0],
    TOOLS[0].replace("read_bin", "wrong"), TOOLS[0].replace("slot", "key"),
    TOOLS[0].replace('"name":', '"name":"other","name":'),
    TOOLS[0].replace('"slot":', r'"sl\u006ft":2,"slot":'),
    TOOLS[0].replace('"slot":1', '"extra":0,"slot":1'),
    TOOLS[0].replace('"slot":1', '"slot":true'), TOOLS[0].replace(':1}', ':1.0}'),
    *(TOOLS[0].replace(':1}', ':' + n + '}') for n in ("1e999", "NaN", "Infinity", "-Infinity", '"1"')),
    "[" * 1100 + "]" * 1100, "\ud800", " " * 65536 + TOOLS[0], "é" * 200,
], ids=lambda text: text if len(text) < 150 else "oversize")
def test_no_json_repair_or_type_coercion(text):
    rows = example_records("smoke_only")
    rows[0].update(output=text, repeat=text)
    with pytest.raises(ValueError, match="task 0") as failure:
        behavior.grade_suite(rows, "smoke_only")
    assert "read_bin" not in str(failure.value)


def test_schema_checks_nested_lists_and_boolean_arguments():
    for i, output in enumerate(TOOLS):
        behavior._tool(i, json.dumps(json.loads(output), ensure_ascii=False, sort_keys=True))
    for i, output in ((1, TOOLS[1].replace("false", "0")), (2, TOOLS[2].replace('"N09"', '"N09", "RX"')),
                      (3, TOOLS[3].replace("-5", "-4")), (5, TOOLS[5].replace("7,13", "13,7")),
                      (6, TOOLS[6].replace("0", "false")), (7, TOOLS[7].replace("null", '"null"'))):
        with pytest.raises(ValueError):
            behavior._tool(i, output)


def test_needles_have_exact_positions_and_reject_stale_or_near_answers():
    for i, answer in enumerate(CURRENT):
        prefix = bytes(behavior.recall_ids(i, lambda text: list(text.encode())))
        key = answer.split("=")[0]
        position = (5, 25, 50, 95)[i // 2] * 65536 // 100
        assert len(prefix) == 65536 and prefix[position:].startswith(answer.encode())
        stale = f"{key}={SUPERSEDED[i]}"
        near = answer.replace("LOT-", "LOT-X")
        assert prefix[position - 1:position] == b"\n"
        assert stale.encode() in prefix[:position] and near.partition("=")[0].encode() in prefix
        for value in (answer.split("=")[1], str(SUPERSEDED[i])):
            assert prefix.count(value.encode()) == 1
        behavior._recall(i, answer)
        for invalid in (stale, near, answer + "\n", "Answer: " + answer, answer[:-1], answer + stale):
            with pytest.raises(ValueError, match="recall"):
                behavior._recall(i, invalid)


def test_fixture_indices_do_not_alias_other_tasks():
    for index in (-1, 8, True, "0"):
        with pytest.raises(ValueError):
            behavior.recall_ids(index, lambda text: list(text.encode()))
        with pytest.raises(ValueError):
            behavior.patch_prompt(index)


def test_bad_encoding_cannot_silently_move_a_needle():
    for ids in ([], [-1], [True], [2**32], [0] * 4000, [0] * 65537):
        with pytest.raises(ValueError):
            behavior.recall_ids(0, lambda text, block=ids: block)


def test_one_changed_digit_rejects_the_entire_suite(monkeypatch):
    rows = example_records("full")
    rows[16].update(output="LOT-936279=954940", repeat="LOT-936279=954940")
    monkeypatch.setattr(behavior, "_patch", lambda index, text: None)
    with pytest.raises(ValueError, match="task 16.*recall"):
        behavior.grade_suite(rows, "full")


def test_patch_prompts_expose_the_contract_and_boundary_cases():
    assert any(x == y for x, y in behavior.PUBLIC_INPUTS)
    for index, (original, _) in enumerate(REPAIRS):
        assert repair(original, "EXPRESSION") in behavior.patch_prompt(index)


def test_unmodified_programs_all_fail_their_invariants(sandbox_available):
    if not sandbox_available:
        pytest.skip("The host cannot start the patch sandbox")
    for index, (original, _) in enumerate(REPAIRS):
        with pytest.raises(ValueError, match="invariant"):
            behavior._patch(index, repair(original, original))


def test_patch_operator_fault_and_public_overfit(sandbox_available):
    if not sandbox_available:
        pytest.skip("The host cannot start the patch sandbox")
    rows = example_records("smoke_only")
    for expr in ("(x + y + 1) // y", "(x + y - 1) // y if x < 8 else 0"):
        patch = repair("x // y", expr)
        rows[2].update(output=patch, repeat=patch)
        with pytest.raises(ValueError, match="task 2.*invariant"):
            behavior.grade_suite(rows, "smoke_only")


def test_patch_only_changes_one_expression_in_one_allowlisted_source(sandbox_available):
    if not sandbox_available:
        pytest.skip("The host cannot start the patch sandbox")
    good = repair(*REPAIRS[0])
    bad = [good.replace("solve.py", wrong) for wrong in ("test_solve.py", "../solve.py", "/solve.py")]
    bad += [good + good.replace("solve.py", "tests.py"), "new file mode 120000\n" + good,
            "GIT binary patch\n" + good, good.replace("@@ -1", "@@ -2"), good.replace("-    return x", "-    return y"),
            good + "\0", good + "extra line\n", good[:-1], good + "+    pass\n"]
    for patch in bad:
        with pytest.raises(ValueError, match="diff"):
            behavior._patch(0, patch)
    for extra in ("; pass", " if True else unknown", " + x ** 0 - 1", " + int('0')", " + x.real - x"):
        with pytest.raises(ValueError, match="expression"):
            behavior._patch(0, repair("x // y", REPAIRS[0][1] + extra))


def test_alternative_correct_patch_passes_without_text_equality(sandbox_available):
    if not sandbox_available:
        pytest.skip("The host cannot start the patch sandbox")
    behavior._patch(0, repair("x // y", "-(-x // y)"))


def test_oversize_patches_are_rejected_before_launch(monkeypatch):
    def unexpected(*args, **kw):
        pytest.fail("Do not launch the sandbox for oversized input")

    monkeypatch.setattr(behavior.subprocess, "run", unexpected)
    for text in ("x" * 769, "é" * 400):
        rows = example_records("smoke_only")
        rows[2].update(output=text, repeat=text)
        with pytest.raises(ValueError, match="task 2.*(size|byte)"):
            behavior.grade_suite(rows, "smoke_only")


@pytest.mark.parametrize("failure", [FileNotFoundError(), PermissionError(), subprocess.TimeoutExpired("sandbox", 1),
                                     subprocess.CompletedProcess([], 0),
                                     subprocess.CompletedProcess([], 0, stdout=b""),
                                     subprocess.CompletedProcess([], 1, stdout=b""),
                                     subprocess.CompletedProcess([], 1, stdout=b"ready\n")])
def test_missing_limits_or_sandbox_never_fall_back_to_the_host(monkeypatch, failure):
    calls = []

    def unavailable(command, **kw):
        calls.append(command)
        assert command[0] == "/usr/bin/bwrap" and "--unshare-all" in command and "--clearenv" in command
        assert "--disable-userns" in command and "--die-with-parent" in command and "--remount-ro" in command
        assert "--bind" not in command and "--share-net" not in command and "--proc" not in command
        assert kw["env"] == {} and 0 < kw["timeout"] <= 10
        assert REPAIRS[0][1].encode() in kw["input"] and REPAIRS[0][1] not in " ".join(command)
        if isinstance(failure, subprocess.CompletedProcess):
            return failure
        raise failure

    monkeypatch.setattr(behavior.subprocess, "run", unavailable)
    with pytest.raises(ValueError, match="sandbox"):
        behavior.grade_suite(example_records("smoke_only"), "smoke_only")
    assert len(calls) == 1


def test_worker_cannot_return_a_pass_marker_instead_of_results(monkeypatch):
    def marker_only(command, **kw):
        _, _, inputs = json.loads(kw["input"])
        assert all(len(case) == 2 for case in inputs)  # No oracle answers in the worker.
        assert len(inputs) > len(behavior.PUBLIC_INPUTS)
        return subprocess.CompletedProcess(command, 0, stdout=b"ready\nok\n")

    monkeypatch.setattr(behavior.subprocess, "run", marker_only)
    with pytest.raises(ValueError, match="invariant"):
        behavior.grade_suite(example_records("smoke_only"), "smoke_only")

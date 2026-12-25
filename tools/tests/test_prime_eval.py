"""CPU-only contract tests for the prime evaluation CLI."""

import base64
import json
import pickle
import random
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prime_data as data
import prime_eval as cli
import prime_grade as grade


def test_stratification():
    rows = [{"id": str(i), "group": str(i % 5), "prompt": str(i)} for i in range(200)]
    split = data.split(rows)
    assert all(len(items) == 100 for items in split.values())
    dev, held = split["dev"], split["heldout"]
    assert not {x["id"] for x in dev} & {x["id"] for x in held}
    for k in range(5):
        assert sum(x["group"] == str(k) for x in dev) == 20
    for seed in range(20):
        random.Random(seed).shuffle(rows)
        assert data.split(rows) == split
    with pytest.raises(ValueError):
        data.split(rows + [rows[0]])
    with pytest.raises(ValueError):
        data.split(rows + [dict(rows[0], id="new")])


def test_data_only_decoder():
    def pack(x):
        return base64.b64encode(zlib.compress(pickle.dumps(x, protocol=4)))

    cases = [{"testtype": "stdin", "input": "2", "output": "4"}]
    assert data.decode_cases(pack(json.dumps(cases))) == cases
    with pytest.raises(ValueError):
        data.decode_cases(pack(str))


def test_pin_mismatch(tmp_path):
    (tmp_path / "source").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA"):
        data.fetch(tmp_path, "source", "test/data", "1" * 40, "a", "2" * 64)


@pytest.mark.parametrize(
    "text,expected",
    [
        (r"\boxed{007}", "007"),
        ("000", "000"),
        ("Final answer: 9.", "009"),
        ("there are 6\n" + r"$\boxed{ 42 }$", "042"),
        ("999", "999"),
        ("-2", None),
        ("-000", None),
        ("+5", None),
        ("1000", None),
        ("03.0", None),
        (r"\boxed{}", None),
        (r"\boxed{-4}", None),
        (r"\boxed{4} or \boxed{5}", None),
        ("A 2", None),
        ("2 or 3", None),
        ("02\n03", None),
        (r"\boxed{3} junk", None),
        ("Answer: 3\nAnswer: 4", None),
        (r"-\boxed{002}", None),
        (r"\boxed{5", None),
        ("２", None),
        (r"\boxed{1} + 2", None),
    ],
)
def test_math(text, expected):
    assert grade.answer(text, "math") == expected


def test_labeled_finals():
    assert grade.answer(r"Therefore, the answer is \boxed{042}", "math") == "042"
    assert grade.answer("Thus, Answer: D", "mcq") == "D"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A", "A"),
        ("(b)", "B"),
        ("Final answer: C.", "C"),
        (r"\boxed{D}", "D"),
        ("B or C", None),
        ("Answer: A\n" + r"\boxed{B}", None),
        (r"A or \boxed{C}", None),
        ("ABC", None),
        ("A. apple", None),
        ("A\nD", None),
        ("The answer could be B", None),
        ("Answer: B or C", None),
        ("E", None),
    ],
)
def test_mcq(text, expected):
    assert grade.answer(text, "mcq") == expected


def call(name, args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


def test_parallel_exact_non_greedy():
    gold = [{"f": {"a": [1, 2], "b": ["", True]}}, {"f": {"a": [1]}}]
    one, two = call("f", '{"a":1}'), call("f", '{"a":2,"b":true}')
    assert grade.parallel([one, two], gold)
    assert grade.parallel([two, one], gold)
    for bad in [[], [two], [two, two], [one, two, two], [one, call("g", '{"a":2}')]]:
        assert not grade.parallel(bad, gold)
    for bad in [
        '{"a":true}',
        '{"a":1,"a":2}',
        '{"a":2,"c":0}',
        '{"a":2,"b":1}',
        '{"a":"2"}',
        "[]",
        "NaN",
        "{",
        '{"a":2,"b":""}',
    ]:
        assert not grade.parallel([one, call("f", bad)], gold)


def test_verdict():
    t = {"kind": "math", "gold": "003"}
    assert grade.verify(t, {"finish_reason": "stop", "content": "3"})
    assert not grade.verify(t, {"finish_reason": "length", "content": "3"})
    assert not grade.verify(t, {"finish_reason": "stop", "content": "", "reasoning_content": "3"})
    assert not grade.verify({"kind": "tool", "gold": []}, {"finish_reason": "stop", "content": "[]"})


@pytest.mark.skipif(not grade.sandbox_available(), reason="Linux bubblewrap userns sandbox required")
def test_code_sandbox():
    t = {"kind": "code", "gold": [{"input": "2", "output": "4"}, {"input": "5", "output": "10"}]}

    def check(source):
        return grade.verify(t, {"finish_reason": "stop", "content": "```python\n" + source + "\n```"})

    assert check("print(int(input()) * 2)")
    assert not check("print(4)")
    assert not check("print('04')")
    assert not check("print('x'*1000000)")
    assert not check("x=bytearray(1024**3);print(int(input())*2)")
    assert not check("import socket;socket.socket();print(int(input())*2)")
    assert not check("import os;os.fork();print(int(input())*2)")
    assert not check("open('/etc/passwd');print(int(input())*2)")
    assert not grade.case("while True: pass", "", "", timeout=0.2)


def test_usage_and_broken_stream():
    with pytest.raises(ValueError):
        cli.parse([{"choices": []}])
    with pytest.raises(ValueError):
        cli.usage_counts(
            {
                "prompt_tokens": 3,
                "completion_tokens": 1,
                "total_tokens": 4,
                "completion_tokens_details": {"reasoning_tokens": 2},
            }
        )
    assert (
        cli.usage_counts({"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3})["thinking_tokens"]
        is None
    )

    class Broken(list):
        status = 200

        def getheader(self, *args):
            return "text/event-stream"

    with pytest.raises(ValueError, match="Incomplete"):
        cli.receive(Broken([b'data: {"choices": []}\n']), 0)


def test_statistics():
    assert cli.mcnemar(0, 0) == 1
    assert cli.mcnemar(0, 6) == 1 / 32
    assert cli.mcnemar(1, 5) == cli.mcnemar(5, 1) == 14 / 64
    pairs = [(0, 100, 1, 50)] * 12
    ci = cli.bootstrap(pairs)
    assert ci["pass_delta"] == [1, 1]
    assert ci["solves_per_mtok_delta"] == [20000, 20000]
    assert ci["token_savings"] == [0.5, 0.5]
    # Identical but heterogeneous arms must share every resampled index.
    pairs = [(0, 500, 0, 500), (1, 10, 1, 10)]
    assert cli.bootstrap(pairs)["solves_per_mtok_delta"] == [0, 0]
    assert cli.bootstrap([(1, 50, 0, 50), (0, 50, 1, 50)])["pass_delta"] == [-1, 1]


def test_cli_resume_score_and_confirm(tmp_path, monkeypatch):
    requests = []

    class Mock(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(frame):
                self.wfile.write(("data: " + json.dumps(frame) + "\n\n").encode())

            def delta(value, finish=None):
                send({"choices": [{"delta": value, "finish_reason": finish, "index": 0}]})

            delta({"role": "assistant"})
            delta({"reasoning_content": "reason"})
            candidate = body.get("think_moe_top_k") == 12
            if "tools" in body:
                delta({"tool_calls": [dict(index=0, **call("add", '{"x":'))]})
                delta({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]})
                delta({}, "tool_calls")
            else:
                delta({"content": "3" if candidate else "4"}, "stop")
            n = 5 if candidate else 10
            send(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": n,
                        "total_tokens": 4 + n,
                        "completion_tokens_details": {"reasoning_tokens": 2},
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")

    def panel(root, stage):
        return "manifest", [
            {"id": stage + "a", "kind": "math", "prompt": "math", "gold": "003"},
            {
                "id": stage + "b",
                "kind": "tool",
                "tools": [{}],
                "prompt": "tools",
                "gold": [{"add": {"x": [1]}}],
            },
        ]

    monkeypatch.setattr(data, "load", panel)
    path = tmp_path / "dev.jsonl"
    summary = tmp_path / "screen"
    with ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            common = [
                "run",
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                "--model",
                "mock",
                "--cache",
                str(tmp_path),
                "--concurrency",
                "2",
                "--spec",
                "3",
                "--output-sampling",
                '{"temperature":0.2}',
                "--tool-sampling",
                '{"top_k":9}',
            ]
            dev = common + ["--receipts", str(path), "--k", "10", "12"]
            with pytest.raises((SystemExit, ValueError)):
                cli.main(dev + ["--reasoning-effort", "off"])
            cli.main(dev)
            rows = data.jsonl(path)
            assert all(x["enable_thinking"] for x in requests)
            assert len(rows) == len(requests) == 6
            assert all(x["stream"] and x["stream_options"]["include_usage"] for x in requests)
            assert all(x["spec"] == 3 and x["tool_sampling"]["top_k"] == 9 for x in requests)
            assert {x.get("think_moe_top_k") for x in requests} == {None, 10, 12}
            assert all(not x.get("think_moe_alpha_norm") for x in requests)
            assert all(
                x["thinking_tokens"] == 2 and x["output_tokens"] + 2 == x["completion_tokens"] for x in rows
            )
            assert all(x["raw"] and 0 <= x["ttft_s"] <= x["wall_s"] for x in rows)
            score = ["score", "--cache", str(tmp_path), "--receipts", str(path), "--out", str(summary)]
            path.write_bytes(b"\n".join(map(data.encode, rows[:4])) + b'\n{"torn":')
            with pytest.raises(ValueError):
                cli.main(score)
            cli.main(dev)
            cli.main(dev)
            assert len(requests) == 8
            with pytest.raises(ValueError):
                cli.main(dev + ["--seed", "99"])
            cli.main(score)
            report = json.loads(summary.with_suffix(".json").read_bytes())
            original = path.read_bytes()
            path.with_suffix(".json").write_bytes(original)
            with pytest.raises(ValueError):
                cli.main(
                    score + ["--out", str(path.with_suffix("")), "--receipts", str(path.with_suffix(".json"))]
                )
            assert path.with_suffix(".json").read_bytes() == original
            assert report["winner"] == "k12"
            assert report["arms"]["stock"]["pass_rate"] == 0.5
            assert report["arms"]["k12"]["solves_per_mtok"] == 200000
            assert report["arms"]["k12"]["rescued_fraction"] == 1
            assert report["arms"]["k12"]["token_savings"] == 0.5
            assert "solves/Mtok" in summary.with_suffix(".md").read_text()
            held = common + ["--split", "heldout", "--receipts", str(tmp_path / "held.jsonl")]
            with pytest.raises(ValueError):
                cli.main(held)
            with pytest.raises(ValueError):
                cli.main(held + ["--confirm", str(summary.with_suffix(".json")), "--k", "10", "12"])
            confirmed = held + ["--confirm", str(summary.with_suffix(".json"))]
            forged = dict(report, config=json.loads(json.dumps(report["config"])))
            forged["config"]["arms"]["k12"]["think_moe_top_k"] = 17
            data.save(tmp_path / "forged.json", forged)
            with pytest.raises(ValueError):
                cli.main(held + ["--confirm", str(tmp_path / "forged.json")])
            cli.main(confirmed)
            cli.main(confirmed)
            with pytest.raises(ValueError):
                cli.main(confirmed + ["--receipts", str(tmp_path / "reroll.jsonl")])
            cli.main(
                [
                    "score",
                    "--cache",
                    str(tmp_path),
                    "--receipts",
                    str(tmp_path / "held.jsonl"),
                    "--out",
                    str(tmp_path / "final"),
                ]
            )
            assert json.loads((tmp_path / "final.json").read_bytes())["winner"] is None
            assert len(requests) == 12
            assert {x.get("think_moe_top_k") for x in requests[8:]} == {None, 12}
            with path.open("ab") as stream:
                stream.write(data.encode(rows[0]) + b"\n")
            with pytest.raises(ValueError, match="Duplicate"):
                cli.main(score)
        finally:
            server.shutdown()
            thread.join()


def test_fetch_and_prepare(tmp_path, monkeypatch):
    import hashlib
    import io

    blob = b"pinned source"
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *args, **kw: io.BytesIO(blob))
    sha = hashlib.sha256(blob).hexdigest()
    assert data.fetch(tmp_path, "source", "repo", "revision", "file", sha).read_bytes() == blob
    with pytest.raises(ValueError, match="SHA"):
        data.fetch(tmp_path, "other", "repo", "revision", "file", "0" * 64)

    # Isolate the optional Parquet dependency from the offline CPU suite.
    def math_rows(path, year):
        for i in range(98):
            yield {
                "kind": "math",
                "group": str(year),
                "id": f"{year}-{i}",
                "prompt": f"{year} {i}",
                "gold": "003",
            }

    monkeypatch.setattr(data, "math_rows", math_rows)
    monkeypatch.setattr(data, "PINS", {})
    monkeypatch.setattr(data, "BFCL", {"parallel": [0, 1]})
    monkeypatch.setattr(data, "ATCODER", set())
    (tmp_path / "test6.jsonl").write_text("")
    (tmp_path / "gpqa_diamond.csv").write_text(
        "Record ID,High-level domain,Expert Validator Accuracy,Extra Revised Question,Question,Correct Answer,"
        "Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n1,Physics,1.0,,foo,red,blue,green,pink\n"
        "2,Physics,1.0,,bar,yes,no,maybe,sometimes\n3,Physics,0.5,,skip,y,n,b,c\n"
    )
    with (
        (tmp_path / "parallel.json").open("w") as questions,
        (tmp_path / "parallel.gold.json").open("w") as keys,
    ):
        for i in range(2):
            fn = {"name": "f.g", "parameters": {"type": "dict", "properties": {"x": {"type": "float"}}}}
            print(
                json.dumps(
                    {"id": str(i), "function": [fn], "question": [[{"content": f"Use f.g for question {i}"}]]}
                ),
                file=questions,
            )
            print(json.dumps({"id": str(i), "ground_truth": [{"f.g": {"x": [1.5]}}]}), file=keys)
    cli.main(["prepare", "--cache", str(tmp_path)])
    _, rows = data.load(tmp_path, "dev")
    assert len(rows) == 100
    task = next(t for t in rows if t["kind"] == "tool")
    assert task["tools"][0]["function"]["name"] == "f_g"
    assert "Use f_g" in task["prompt"]
    assert grade.parallel([call("f_g", '{"x":1.5}')], task["gold"])
    (tmp_path / "dev.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="Benchmark changed"):
        data.load(tmp_path, "dev")


def test_schedule_and_selection():
    arms = ["stock", "k10", "k12"]
    panel = [{"id": i} for i in range(9)]
    order = list(cli.schedule(panel, arms))
    for i in range(len(panel)):
        assert sorted(a for t, a in order if t["id"] == i) == sorted(arms)
    for pos in range(3):
        assert all([a for t, a in order[pos::3]].count(arm) == 3 for arm in arms)

    def result(p, rate):
        return {"pass_rate": p, "solves_per_mtok": rate}

    summary = {"stock": result(0.5, 100), "k10": result(0.4, 200), "k12": result(0.5, 99)}
    assert cli.choose(summary) is None
    summary.update(k14=result(0.51, 110), k16=result(0.6, 110))
    assert cli.choose(summary) == "k16"
    summary["k10"] = result(0.75, 300)
    assert cli.choose(summary, native_k=10) == "k16"


@pytest.mark.parametrize(
    "message",
    [
        "NemoChonk returned an incomplete or invalid tool call.",
        "NemoChonk returned an unrequested tool call.",
        "Malformed model tool call: invalid argument",
    ],
)
def test_malformed_native_call(message):
    packet = {"error": {"message": message}}
    failed = cli.parse([packet])
    assert failed["finish_reason"] == "invalid_tool_call" and failed["completion_tokens"] is None
    task = {"kind": "tool", "id": "a", "gold": [{"f": {}}]}
    assert not grade.verify(task, failed)
    rows = {
        ("a", "stock"): {"passed": True, "completion_tokens": 1, "total_tokens": 2, "wall_s": 1},
        ("a", "k12"): dict(**failed, passed=False, wall_s=1),
    }
    stats = cli.summarize([task], rows, "k12")
    assert stats["solves_per_mtok"] is None and stats["pass_rate"] == 0
    assert stats["ci95"] == {"pass_delta": [-1, -1]}
    with pytest.raises(ValueError):
        cli.parse([{"error": {"message": "Worker stopped"}}])


def test_raw_stream_invariants():
    packet = {
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    with pytest.raises(ValueError):
        cli.parse([packet, packet])
    with pytest.raises(ValueError):
        cli.parse([dict(packet, seed=4)], seed=3)
    with pytest.raises(ValueError):
        cli.parse([dict(packet, error=True)])


def test_interruption_sequences(tmp_path):
    stream = tmp_path / "partial.jsonl"
    rows = [{"id": i, "raw": [{}]} for i in range(10)]
    lines = [data.encode(dict(row, sha256=data.digest(row))) + b"\n" for row in rows]
    rng = random.Random(2)
    for _ in range(24):
        i = rng.randrange(len(rows))
        j = rng.randrange(len(lines[i]))
        prefix = b"".join(lines[:i])
        stream.write_bytes(prefix + lines[i][:j])
        with stream.open("a+b") as f:
            f.seek(0)
            assert [r["id"] for r in cli.read_rows(f, repair=True)] == list(range(i))
        assert stream.read_bytes() == prefix


def test_review_regressions_latex_fences_null_type_and_alpha_norm(tmp_path):
    # M1: multiline display LaTeX and trailing period inside delimiter.
    assert grade.answer("$$\n\\boxed{042}\n$$", "math") == "042"
    assert grade.answer("\\[\n\\boxed{42}\n\\]", "math") == "042"
    assert grade.answer("$$\n\\boxed{D}\n$$", "mcq") == "D"
    assert grade.answer("$$\\boxed{042}.$$", "math") == "042"
    # L2: hyphenated 'non-answer:' must not count as a second Answer: label.
    assert grade.answer("Here is a non-answer: skip.\nAnswer: B", "mcq") == "B"
    # M2: non-Python fenced block before Python block must not desynchronize fence matching.
    task = {"kind": "code", "gold": [{"input": "2\n", "output": "4\n"}]}
    mixed = "Example:\n```text\n2\n```\nSolution:\n```python\nprint(int(input()) * 2)\n```\n"
    assert not grade.verify(task, {"finish_reason": "stop", "content": mixed, "tool_calls": []})
    # L1: continuation tool-call delta with type=None must keep initial type='function'.
    parsed = cli.parse(
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "type": "function", "function": {"name": "f", "arguments": '{"a":'}}
                            ]
                        },
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "type": None, "function": {"arguments": "1}"}}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        ]
    )
    assert parsed["tool_calls"][0]["type"] == "function"
    # L3: explicit --no-alpha-norm on heldout must be rejected.
    import types

    args = types.SimpleNamespace(
        endpoint="http://localhost:9000/v1/chat/completions",
        model="test-model",
        split="heldout",
        confirm=tmp_path / "dev.json",
        cache=tmp_path,
        k=None,
        alpha_norm=False,
        native_k=10,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        seed=1729,
        max_tokens=16384,
        concurrency=1,
        timeout=60,
        output_sampling=None,
        tool_sampling=None,
        spec=None,
        reasoning_effort="high",
        return_token_ids=None,
    )
    with pytest.raises(ValueError, match="routing flags"):
        cli.profile(args, "manifest-sha")
    for suffix in ("-prime", "-canon"):
        bad = types.SimpleNamespace(**{**vars(args), "model": f"test-model{suffix}", "split": "dev", "confirm": None})
        with pytest.raises(ValueError, match="Prime overrides"):
            cli.profile(bad, "manifest-sha")

"""Independent SQL solutions, a tool-calling loopback client and clustered rate checks."""
import json
import random

import pytest
from repro_mock import local_server, packets

from tools.repro import bench_power as power
from tools.repro import coding_task_eval as coding
from tools.repro import coding_tasks as suite

# The verifier uses Python oracles. These independent SQL solutions cover all combinations.
PREDICATES = ("1", "cents > 0", "cents < 0", "day >= 3")
QUERIES = (
    "select account,sum(cents) from events where {} group by account order by account",
    "select day,count(*) from events where {} group by day order by day",
    "select account,max(cents) from events where {} group by account order by account",
    "select day,sum(cents) from events where {} group by day order by day",
    "select account,count(distinct day) from events where {} group by account order by account",
    "select id,cents from events where {} order by abs(cents) desc,id limit 3",
    "select account,sum(cents) from events where {} group by account having count(*)>=2 order by account",
    "select day,min(cents),max(cents) from events where {} group by day order by day",
    "select id,sum(cents) over (order by id) from events where {} order by id",
    "select account,max(id) from events where {} group by account order by account",
)


def test_every_task_has_a_solution_and_a_failing_mutant(tmp_path):
    tasks = suite.tasks()
    assert len(tasks) == len({task.key for task in tasks}) == 40
    for i, task in enumerate(tasks):
        work = tmp_path / task.key
        work.mkdir()
        task.setup(work)
        assert not task.grade(work)
        condition = PREDICATES[i // 10]
        report = work / "report.sql"
        report.write_text(QUERIES[i % 10].format(condition))
        if "audit.sql" in task.paths:
            assert not task.grade(work)
            query = f"select count(*),coalesce(sum(cents),0) from events where not ({condition})"
            (work / "audit.sql").write_text(query)
        assert task.grade(work) and task.grade(work, public=True)
        report.write_text(QUERIES[i % 10].format("id=1"))
        assert not task.grade(work)


def test_hidden_cases_are_separate_and_reject_public_overfit(tmp_path):
    task = suite.tasks()[0]
    task.setup(tmp_path)
    sql = QUERIES[0].format("id < 10")
    (tmp_path / "report.sql").write_text(sql)
    assert task.grade(tmp_path, public=True)
    assert not task.grade(tmp_path)
    assert not task.call(tmp_path, "write", {"path": "../report.sql", "content": sql})[0]
    assert not task.call(tmp_path, "read", {"path": "hidden.sql"})[0]
    assert not task.call(tmp_path, "write", {"path": "report.sql", "content": "x" * 20000})[0]
    for bad in ("select 1; select 2", "drop table events", "select random()", "select 1 from sqlite_master",
                "select count(*) from events a,events b,events c,events d,events e,events f,events g"):
        with pytest.raises(ValueError):
            suite.query(bad, suite.PUBLIC)


def data(task, seed, mode, passed, duration):
    return {"task": task, "seed": seed, "mode": mode, "passed": passed, "elapsed_s": duration}


def test_bootstrap_counts_failures_and_keeps_all_seeds_of_a_task_together():
    rows = [data(t, s, m, s == 1, t if m == "greedy" else t/2)
            for t in [1, 2] for s in [1, 2] for m in ["greedy", "sampled"]]
    result = coding.paired_bootstrap(rows, draws=2000)
    assert result["greedy"]["tasks_per_hour"] == 1200
    assert result["sampled"]["tasks_per_hour"] == 2400
    assert result["greedy"]["ci95"] == [900, 1800]
    assert result["ratio_ci95"] == [2, 2]
    assert result["difference_ci95"] == [900, 1800]
    assert result["tasks"] == 2 and result["pairs"] == 4
    random.Random(123).shuffle(rows)
    assert coding.paired_bootstrap(rows, draws=2000) == result
    for invalid in (rows[1:], rows + rows[:1], [], [dict(rows[0], elapsed_s=0), *rows[1:]],
                    [dict(rows[0], elapsed_s=float("nan")), *rows[1:]]):
        with pytest.raises(ValueError):
            coding.paired_bootstrap(invalid)


def test_zero_passes_do_not_create_a_finite_invented_speedup():
    rows = [data("file", 42, "greedy", False, 3), data("file", 42, "sampled", True, 6)]
    result = coding.paired_bootstrap(rows, draws=100)
    assert result["ratio"] is None and result["ratio_ci95"] is None
    assert result["sampled_only"] == 1 and result["greedy_only"] == 0
    assert result["difference_ci95"] == [600, 600]


def call(name, args, **kw):
    raw = json.dumps(args)
    calls = [{"index": 0, "id": "call_test", "function": {"name": name, "arguments": raw[:4]}},
             {"index": 0, "function": {"arguments": raw[4:]}}]
    return packets([1, 2, 3], calls=calls, finish="tool_calls", **kw)


def args(server):
    return [*server.args, "--tasks", "1", "--seeds", "42", "43", "--draws", "100"]


def test_loopback_files_retries_tool_latency_and_weighted_reuse(tmp_path, monkeypatch):
    def respond(body):
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        path = {"path": "report.sql"}
        if turn == 0:
            return call("read", path, prompt=10)
        if turn == 1:
            return call("write", dict(path, content="select 0"), prompt=20, cached=10)
        if turn == 2:
            return call("test", {}, prompt=30, cached=20)
        if turn == 3:
            assert "fail" in body["messages"][-1]["content"].lower()
            sql = QUERIES[0].format("id < 10" if body["temperature"] == 0 else "1")
            return call("write", dict(path, content=sql), prompt=40, cached=30)
        return packets([4, 5], prompt=50, cached=40, finish="stop")

    with local_server(tmp_path, monkeypatch, respond) as server:
        assert coding.main(args(server)) == 0
    assert len(server.calls) == 20
    for request in server.calls:
        assert request["cache_control"] == ("refresh" if len(request["messages"]) == 2 else "auto")
    out = tmp_path / "run"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sampled"]["passed"] == 2 and summary["greedy"]["passed"] == 0
    rows = [json.loads(s) for s in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["mode"] for r in rows] == ["greedy", "sampled", "sampled", "greedy"]
    for row in rows:
        assert row["prompt_reuse_rate"] == pytest.approx(100 / 150)
        assert row["retries"] == 1 and row["turns"] == 5 and row["valid_calls"] == 4
        assert 0 < row["first_valid_tool_call_s"] < row["elapsed_s"]
        assert 0 < row["longest_inter_token_gap_s"] < row["elapsed_s"]
        assert row["power"]["power_regime"] == "120w_sustained"
    total = sum(r["elapsed_s"] for r in rows if r["mode"] == "sampled")
    assert summary["sampled"]["tasks_per_hour"] == pytest.approx(7200 / total)
    assert "select " not in (out / "rows.jsonl").read_text().lower()
    assert not list(out.rglob("*.sql"))


def test_grade_the_final_edit_at_the_turn_limit(tmp_path, monkeypatch):
    def last(body):
        valid = body["temperature"] == 0
        path = "report.sql" if valid else "../other.sql"
        return call("write", {"path": path, "content": QUERIES[0].format("1")})

    with local_server(tmp_path, monkeypatch, last) as server:
        assert coding.main([*args(server), "--turns", "1"]) == 0
    rows = [json.loads(s) for s in (tmp_path / "run/rows.jsonl").read_text().splitlines()]
    assert all(r["passed"] == (r["mode"] == "greedy") for r in rows)
    assert all(r["first_valid_tool_call_s"] is None for r in rows if not r["passed"])
    assert not list(tmp_path.rglob("other.sql"))


def test_rescoring_cannot_pool_burst_and_sustained(tmp_path, monkeypatch):
    with local_server(tmp_path, monkeypatch) as server:
        _, a = power.Meter().measure(lambda: None)
        server.ppt.write_text("140000000")
        _, b = power.Meter("burst").measure(lambda: None)
    left = dict(data("edit", 42, "greedy", True, 2), power=a)
    right = data("edit", 42, "sampled", True, 1)
    for invalid in (right, dict(right, power=b), dict(right, power=dict(a, test_sysfs=False))):
        with pytest.raises(power.PowerError):
            coding.paired_bootstrap([left, invalid], draws=100)
    assert coding.paired_bootstrap([left, dict(right, power=a)], draws=100)["ratio"] == 2


def test_transition_invalidates_the_whole_match(tmp_path, monkeypatch):
    def reply(_body):
        server.ppt.write_text("140000000")
        return packets([1, 2], finish="stop")

    with local_server(tmp_path, monkeypatch, reply) as server, pytest.raises(power.PowerError):
        coding.main(args(server))
    assert not (tmp_path / "run/summary.json").exists()
    assert "mixed_power_invalid" in (tmp_path / "run/rows.jsonl").read_text()

"""The same chat template, token IDs and seeds on both sides of every pair."""
import json
import random
import threading
from statistics import median

import pytest
from repro_mock import fixture, local_server, packets, wire

from tools.repro import bench_http as http
from tools.repro import bench_parity as bench
from tools.repro import bench_power as power
from tools.repro import readme_rows


@pytest.mark.parametrize("family,thinking,expected", [
    ("qwen4", True, (1, .95, 20, 0)), ("qwen4", False, (.7, .8, 20, 1.5)),
    ("glm5", False, (1, .95, 0, 0)), ("flash-next", False, (.7, .8, 20, 1.5)),
])
def test_matrix(family, thinking, expected):
    fields = ("temperature", "top_p", "top_k", "presence_penalty")
    for mode, settings in [("greedy", (0, 1, 0, 0)), ("sampled", expected)]:
        policy = http.sampling(family, thinking, mode)
        assert tuple(policy[k] for k in fields) == settings
        assert policy["enable_thinking"] == thinking
        assert policy["min_p"] == policy["frequency_penalty"] == 0
        assert policy["repetition_penalty"] == 1


def test_offline_plan_covers_all_cells_and_reverses_arms(capsys):
    assert bench.main(["--reps", "2"]) == 0
    plan = json.loads(capsys.readouterr().out)
    rows = plan["arms"]
    assert len(rows) == 2 * 2 * 5 * 2 * 2
    assert {r["clients"] for r in rows} == {1, 4, 8, 12, 16}
    assert {r["mode"] for r in rows} == {"greedy", "sampled"}
    assert all(r["max_tokens"] >= 1280 for r in rows if r["thinking"])
    for i in range(0, len(rows), 4):
        assert [row["spec"] for row in rows[i:i+4]] == [0, 7, 7, 0]
        assert rows[i]["rep"] == rows[i+1]["rep"] != rows[i+2]["rep"]
    assert readme_rows.main(["matrix", "--family", "glm5"]) == 0
    assert {r["spec"] for r in json.loads(capsys.readouterr().out)["arms"]} == {0, 3}
    with pytest.raises(SystemExit):
        bench.main(["--clients", "1", "1"])


def test_common_window_uses_ids_not_bytes_or_sum_of_rates():
    rows = [{"start": 0, "events": [1, 2, 4, 5, 6], "end": 7},
            {"start": 1, "events": [3, 4, 5, 7, 8], "end": 9}]
    stats = bench.score(rows)
    assert stats["steady_tok_s"] == 5 / 3 and stats["steady_s"] == 3
    assert stats["decode_tok_s"] == 8 / 7
    assert stats["wall_tok_s"] == 10 / 9
    assert stats["ttft_p50_s"] == 1.5 and stats["ttft_p95_s"] == 2
    for bad in ([6, 7], [5, 7], [4, 3], [2]):
        with pytest.raises(ValueError):
            bench.score([rows[0], dict(rows[1], events=bad)])


def test_permutations_and_clock_offsets_preserve_the_window():
    rng = random.Random(120)
    for _ in range(100):
        clients = rng.choice((1, 4, 8, 12, 16))
        offset = rng.randrange(10000)
        rows = [{"start": offset, "events": [offset+i, offset+18, offset+20, offset+25+i],
                 "end": offset+60} for i in range(1, clients+1)]
        rng.shuffle(rows)
        stats = bench.score(rows)
        assert stats["steady_tok_s"] == (2 * clients + 1) / (26 - clients)
        assert stats["ttft_p50_s"] == median(range(1, clients+1))


def test_strict_stream_uses_ids_and_rejects_truncation():
    valid = packets([7, 8, 9])
    valid[1]["choices"][0]["delta"]["content"] = ""
    reply = http.receive(wire(valid), start=0, thinking=False)
    assert len(reply["events"]) == 3 and reply["token_digest"] == http.digest([7, 8, 9])
    for bad in [wire(valid)[:-1], wire(valid[:-1]), wire(valid[:2]+valid[3:]), wire([*valid, {"error": {}}]),
                wire(packets([True, 2])), wire(packets([1], cached=9)), wire(packets([1], cached=None)),
                wire(packets([1], finish="error")), wire([*valid, valid[-1]])]:
        with pytest.raises(ValueError):
            http.receive(bad, start=0, thinking=False)
    with pytest.raises(ValueError, match="thinking"):
        http.receive(wire(valid), start=0, thinking=True)


def test_concurrent_loopback_wave(tmp_path, monkeypatch):
    first = threading.Barrier(4)
    observe = http._observe

    def sync_after_first(choice, now, ids, events, tools):
        observe(choice, now, ids, events, tools)
        if choice.get("token_id") == 0:
            first.wait(timeout=5)

    monkeypatch.setattr(http, "_observe", sync_after_first)
    monkeypatch.setattr(bench, "MIN_WINDOW_S", 0)
    with local_server(tmp_path, monkeypatch) as server:
        assert bench.main([*server.args, "--family", "glm5", "--clients", "4", "--max-tokens", "8", "--reps", "1"]) == 0
    assert len(server.calls) == 16
    assert {b["spec"] for b in server.calls} == {0, 3}
    assert {b["temperature"] for b in server.calls} == {0, 1}
    assert all(b["enable_thinking"] is False for b in server.calls)


@pytest.mark.parametrize("health,identity,takes", [
    ({"sessions": 4}, None, True), ({"sessions": 3}, None, False), ({"sessions": 0}, {"kv_pool": True}, False),
    ({}, {"kv_pool": True}, True), ({"sessions": None}, {"kv_pool": True}, True),
    ({}, {"kv_pool": False}, False), ({}, {}, False),
])
def test_only_a_paged_server_can_omit_its_session_count(health, identity, takes):
    class Server:
        def json(self, path):
            assert path == "/v1/identity" and health.get("sessions") is None
            return {"model": identity}

    assert http.takes_streams(Server(), health, 4) is takes


def test_live_run_accepts_a_paged_server(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "MIN_WINDOW_S", 0)
    with local_server(tmp_path, monkeypatch) as server:
        server.sessions, server.kv_pool = None, False
        with pytest.raises(ValueError, match="too few slots"):
            bench.main(run_args(server))
        server.kv_pool = True
        assert bench.main(run_args(server)) == 0


def test_real_thinking_and_natural_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "MIN_WINDOW_S", 0)
    with pytest.raises(SystemExit):
        bench.main(["--thinking", "on", "--max-tokens", "1279"])
    with local_server(tmp_path, monkeypatch, lambda _: packets([1, 2, 3], finish="stop", thinking=True)) as server:
        assert bench.main([*server.args, "--clients", "1", "--reps", "1", "--thinking", "on", "--natural-stop"]) == 0
    assert all(b["enable_thinking"] and b["max_tokens"] == 2048 for b in server.calls)
    assert "natural stop" in (tmp_path / "run/tables.md").read_text()


def run_args(server):
    return [*server.args, "--clients", "1", "--reps", "2", "--max-tokens", "8", "--thinking", "off"]


def test_http_matrix_and_exact_digests(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "MIN_WINDOW_S", 0)
    with local_server(tmp_path, monkeypatch, watts=140) as server:
        assert bench.main([*run_args(server), "--power-regime", "burst"]) == 0
    assert [b["spec"] for b in server.calls] == [0, 7, 7, 0] * 2
    assert all(b["cache_control"] == "bypass" and b["return_token_ids"] for b in server.calls)
    assert [b["temperature"] for b in server.calls] == [0] * 4 + [.7] * 4
    for a, b in zip(server.calls[:4], server.calls[4:]):
        assert (a["messages"], a["seed"]) == (b["messages"], b["seed"])
    out = tmp_path / "run"
    assert "140w_burst" in (out / "tables.md").read_text()
    rows = [json.loads(s) for s in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and all(r["power"]["ppt_mean_w"] == 140 for r in rows)
    assert all(r["requests"][0]["token_digest"] == http.digest(list(range(8))) for r in rows)
    assert "messages" not in (out / "rows.jsonl").read_text()
    assert len(bench.summarize(rows, "140w_burst")) == 4
    with pytest.raises(power.PowerError):
        bench.summarize(rows, "120w_sustained")
    with pytest.raises(ValueError):
        bench.summarize(rows[:-1], "140w_burst")
    rows[1]["requests"][0]["finish"] = "stop"
    with pytest.raises(ValueError):
        bench.summarize(rows, "140w_burst")


@pytest.mark.parametrize("fault", ["cache", "eos", "different_id", "power", "wrong_prompt"])
def test_failed_wave_never_writes_a_table(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(bench, "MIN_WINDOW_S", 0)

    def reply(body):
        if fault == "cache":
            return packets(range(8), cached=1)
        if fault == "eos":
            return packets(range(6), finish="stop")
        if fault == "wrong_prompt":
            return packets(range(8), prompt=4)
        if fault == "power":
            server.ppt.write_text("140000000")
        if fault == "different_id" and body["spec"]:
            return packets([0, 1, 2, 3, 4, 5, 6, 42])
        return fixture(body)

    with local_server(tmp_path, monkeypatch, reply) as server, pytest.raises(ValueError):
        bench.main(run_args(server))
    assert not (tmp_path / "run/tables.md").exists()
    if fault == "power":
        assert "mixed_power_invalid" in (tmp_path / "run/rows.jsonl").read_text()

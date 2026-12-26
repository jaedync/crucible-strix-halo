"""CPU-only contract tests for the v2 panel, the multi-seed runs and their statistics."""

import itertools
import json
import random
import re
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prime_data as data
import prime_data_v2 as v2
import prime_eval as cli
import prime_grade as grade
from test_prime_graders_v2 import box_task

needs_sandbox = pytest.mark.skipif(not grade.sandbox_available(), reason="Linux bubblewrap userns sandbox required")
needs_panel = pytest.mark.skipif(
    not (data.CACHE / "manifest-v2.json").exists(), reason="Run prime_eval.py prepare --panel v2"
)


def brute_force(values):
    """Enumerate every sign pattern of the signed-rank test."""
    values = [v for v in values if v]
    if not values:
        return 1
    sizes = sorted(map(abs, values))
    ranks = [sum(i for i, s in enumerate(sizes, 1) if s == abs(v)) / sizes.count(abs(v)) for v in values]
    up = sum(r for r, v in zip(ranks, values) if v > 0)
    low = min(up, sum(ranks) - up)
    hits = sum(
        sum(r for r, s in zip(ranks, signs) if s) <= low + 1e-9
        for signs in itertools.product((0, 1), repeat=len(ranks))
    )
    return min(1, 2 * hits / 2 ** len(ranks))


def test_wilcoxon_matches_enumeration():
    rng = random.Random(3)
    for _ in range(150):
        values = [rng.randint(-3, 3) for _ in range(rng.randrange(0, 11))]
        assert cli.wilcoxon(values) == pytest.approx(brute_force(values))
        assert cli.wilcoxon(values) == cli.wilcoxon([-v for v in values])


def test_wilcoxon_equals_mcnemar_for_one_seed():
    for wins, losses in [(0, 0), (0, 6), (1, 5), (30, 12), (180, 130)]:
        assert cli.wilcoxon([1] * wins + [-1] * losses + [0] * 9) == pytest.approx(cli.mcnemar(wins, losses))


def test_bootstrap_keeps_the_seeds_of_a_task_together():
    # Three identical seeds add no information, so the interval must not become narrower.
    rng = random.Random(4)
    single = [(rng.random() < 0.5, 100, rng.random() < 0.6, 90) for _ in range(40)]
    triple = [tuple(3 * x for x in pair) for pair in single]
    assert cli.bootstrap(triple, 3)["pass_delta"] == pytest.approx(cli.bootstrap(single)["pass_delta"])


def test_detectable_change():
    assert cli.detectable([1]) is None
    assert cli.detectable([0, 0, 0]) == 0
    assert cli.detectable([1, -1] * 50) == pytest.approx(2.8 * 0.1005, abs=1e-3)


def test_trials_rotate_arms_across_tasks_and_seeds():
    config = {"arms": {"stock": {}, "k12": {}, "k14": {}}, "seeds": [5, 6, 7]}
    panel = [{"id": i} for i in range(4)]
    order = list(cli.trials(config, panel))
    assert len(order) == len({(t["id"], a, s) for t, a, s in order}) == 36
    assert [s for *_, s in order] == [5] * 12 + [6] * 12 + [7] * 12
    for task in range(4):
        first = [next(a for t, a, s in order if (t["id"], s) == (task, seed)) for seed in (5, 6, 7)]
        assert sorted(first) == sorted(config["arms"])
    # One seed keeps the v1 order and the v1 keys.
    del config["seeds"]
    assert [(t, a) for t, a, _ in cli.trials(config, panel)] == list(cli.schedule(panel, config["arms"]))
    assert cli.pair_key("a", "stock", None) == ("a", "stock")


def options(tmp_path, **changes):
    values = {
        "endpoint": "http://localhost:9000/v1/chat/completions",
        "model": "test-model",
        "split": "dev",
        "confirm": None,
        "cache": tmp_path,
        "k": [12],
        "alpha_norm": None,
        "native_k": 10,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": 1729,
        "max_tokens": 16384,
        "concurrency": 1,
        "timeout": 60,
        "output_sampling": None,
        "tool_sampling": None,
        "spec": None,
        "reasoning_effort": "high",
        "return_token_ids": None,
    }
    return types.SimpleNamespace(**{**values, **changes})


def test_default_configuration_is_the_v1_configuration(tmp_path):
    old = cli.profile(options(tmp_path), "m")
    assert old.keys() == {
        "version",
        "native_k",
        "manifest",
        "endpoint_sha256",
        "model",
        "sampling",
        "concurrency",
        "split",
        "arms",
    }
    assert old == cli.profile(options(tmp_path, seeds=[1729], panel="v1"), "m")
    assert old["sampling"]["seed"] == 1729
    many = cli.profile(options(tmp_path, seeds=[1, 2], panel="v2"), "m")
    assert many["seeds"] == [1, 2] and many["panel"] == "v2" and "seed" not in many["sampling"]
    for seeds in ([1, 1], [-1, 2], [1, 2**64]):
        with pytest.raises(ValueError, match="distinct seeds"):
            cli.profile(options(tmp_path, seeds=seeds), "m")


def test_confirmation_rejects_an_unknown_dev_setting(tmp_path):
    dev = dict(cli.profile(options(tmp_path), "m"), later_option=1)
    report = {"config": dev, "arms": {}, "winner": "k12"}
    path = tmp_path / "dev.json"
    path.write_bytes(data.encode(report))
    (tmp_path / f"screen-{data.digest(report)}.json").write_bytes(data.encode(dev))
    with pytest.raises(ValueError, match="original dev settings"):
        cli.profile(options(tmp_path, split="heldout", confirm=path, k=None, alpha_norm=None), "m")


def row(passed, tokens=10, outcome=None):
    outcome = outcome or ("passed" if passed else "wrong")
    return {"passed": passed, "completion_tokens": tokens, "total_tokens": tokens + 1, "wall_s": 1, "outcome": outcome}


def test_summary_counts_task_and_seed_pairs():
    panel = [{"id": "a", "kind": "closed"}, {"id": "b", "kind": "code"}]
    rows = {
        ("a", "stock", 1): row(False, outcome="capped"),
        ("a", "stock", 2): row(False),
        ("b", "stock", 1): row(True),
        ("b", "stock", 2): row(False, outcome="no_answer"),
        ("a", "k12", 1): row(True),
        ("a", "k12", 2): row(True),
        ("b", "k12", 1): row(False),
        ("b", "k12", 2): row(False, outcome="capped"),
    }
    stats = cli.summarize(panel, rows, "k12", [1, 2])
    assert stats["n"] == 4 and stats["passed"] == 2 and stats["pass_delta"] == 0.25
    assert stats["rescued"] == 2 and stats["lost"] == 1 and stats["mcnemar_p"] == 1
    assert stats["wilcoxon_p"] == cli.wilcoxon([2, -1])
    assert stats["outcomes"] == {"passed": 2, "capped": 1, "no_answer": 0, "wrong": 1}
    assert stats["capped_rate"] == 0.25 and stats["capped_delta"] == 0 and stats["wrong_rate"] == 0.25
    assert stats["pass_rate_uncapped"] == pytest.approx(2 / 3)
    assert stats["ci95"]["pass_delta"] == [-0.5, 1]
    assert stats["detectable_delta"] == cli.detectable([1, -0.5])
    assert stats["suites"]["closed"] == {
        "n": 2,
        "passed": 2,
        "rescued": 2,
        "lost": 0,
        "capped": 0,
        "stock_capped": 1,
    }


def test_a_group_that_nobody_passes_is_reported():
    # A group at zero for every arm looks like a hard group, but it can be a task or grader fault.
    config = {"arms": {"stock": {}, "k12": {}}}
    panel = [
        {"id": f"{g}{i}", "group": g, "kind": "tool"} for g in ("edit", "easy", "mixed") for i in range(5)
    ]
    rows = {
        (t["id"], a): {"passed": t["group"] == "easy" or t["id"] == "mixed3"}
        for t in panel
        for a in config["arms"]
    }
    assert cli.extremes(panel, rows, config) == {"floor": ["edit"], "ceiling": ["easy"]}
    # A small group gives too little evidence.
    assert cli.extremes(panel[:4], rows, config) == {"floor": [], "ceiling": []}


class Mock(BaseHTTPRequestHandler):
    """Answer closed tasks, instruction tasks and tool episodes. A wider k gives better answers."""

    requests: ClassVar[list] = []
    active = peak = 0
    lock = threading.Lock()
    gate = None

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with Mock.lock:
            Mock.requests.append(body)
            Mock.active += 1
            Mock.peak = max(Mock.peak, Mock.active)
        if Mock.gate:
            Mock.gate.wait(timeout=20)
        wide = body.get("think_moe_top_k") == 12
        finish, delta = "stop", {}
        if "tools" in body:
            last = body["messages"][-1]
            if last["role"] == "user" and any(t["function"]["name"] == "put" for t in body["tools"]):
                name = "b" if wide else "c"
                call = {"name": "put", "arguments": json.dumps({"name": name})}
                delta = {"tool_calls": [{"index": 0, "type": "function", "function": call}]}
                finish = "tool_calls"
            else:
                delta = {"content": "Done."}
        elif body["messages"][0]["content"] == "math":
            delta = {"content": r"\boxed{1/2}"}
            if not wide and body["seed"] == 7:
                finish = "length"
        else:
            delta = {"content": "fine"}
        frames = [
            {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "seed": body["seed"]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9}},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for frame in frames:
            self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        with Mock.lock:
            Mock.active -= 1


class Server(ThreadingHTTPServer):
    # The default queue of 5 can reset some of the 16 parallel connections on a loaded machine.
    request_queue_size = 64


@pytest.fixture
def server(monkeypatch):
    Mock.requests, Mock.active, Mock.peak, Mock.gate = [], 0, 0, None
    with Server(("127.0.0.1", 0), Mock) as http:
        http.daemon_threads = True
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        yield f"http://127.0.0.1:{http.server_port}/v1/chat/completions"
        http.shutdown()
        thread.join()


def small_panel(root, stage):
    return "manifest-v2", [
        {"id": stage + "math", "kind": "closed", "prompt": "math", "gold": "0.5"},
        {
            "id": stage + "text",
            "kind": "instruction",
            "prompt": "text",
            "gold": [["punctuation:no_comma", {}]],
        },
        box_task(id=stage + "box"),
    ]


@needs_sandbox
def test_multi_seed_run_resume_score_and_confirm(tmp_path, monkeypatch, server):
    monkeypatch.setattr(v2, "load", small_panel)
    path, summary = tmp_path / "dev.jsonl", tmp_path / "screen"
    common = ["run", "--endpoint", server, "--model", "mock", "--cache", str(tmp_path), "--panel", "v2"]
    common += ["--seeds", "5", "6", "7", "--concurrency", "16"]
    dev = [*common, "--receipts", str(path), "--k", "12"]
    cli.main(dev)
    rows = data.jsonl(path)
    assert len(rows) == 18 and {r["seed"] for r in rows} == {5, 6, 7}
    assert {r["seed"] for r in Mock.requests} == {5, 6, 7}
    assert all(r["config"]["panel"] == "v2" and "seed" not in r["config"]["sampling"] for r in rows)
    episodes = [r for r in rows if r["id"] == "devbox"]
    assert all(r["steps"] == 3 and r["completion_tokens"] == 15 for r in episodes)

    # Resume from every prefix length of one torn file. The final set of pairs must not change.
    lines = path.read_bytes().splitlines(keepends=True)
    keys = {(r["id"], r["arm"], r["seed"]) for r in rows}
    for kept in (0, 7, 17):
        path.write_bytes(b"".join(lines[:kept]) + lines[kept][:40])
        cli.main(dev)
        again = data.jsonl(path)
        assert len(again) == 18 and {(r["id"], r["arm"], r["seed"]) for r in again} == keys
        assert path.read_bytes().startswith(b"".join(lines[:kept]))
    for changed in (["--seeds", "5", "6"], ["--seeds", "5", "7", "6"], ["--seeds", "5"]):
        with pytest.raises(ValueError, match="Mismatched"):
            cli.main([*dev, *changed])

    cli.main(
        ["score", "--cache", str(tmp_path), "--receipts", str(path), "--out", str(summary), "--jobs", "4"]
    )
    report = json.loads(summary.with_suffix(".json").read_bytes())
    stock, wide = report["arms"]["stock"], report["arms"]["k12"]
    assert (stock["n"], stock["passed"], wide["passed"]) == (9, 5, 9)
    assert stock["outcomes"] == {"passed": 5, "capped": 1, "no_answer": 0, "wrong": 3}
    assert wide["rescued"] == 4 and wide["lost"] == 0 and wide["capped_delta"] == -1 / 9
    assert wide["mcnemar_p"] == 0.125 and wide["wilcoxon_p"] == 0.5
    assert report["results"]["devmath"] == {"stock": [True, True, False], "k12": [True, True, True]}
    assert report["winner"] == "k12"
    text = summary.with_suffix(".md").read_text()
    assert "Reached a limit" in text and "3 seeds" in text

    held = [*common, "--split", "heldout", "--confirm", str(summary.with_suffix(".json"))]
    with pytest.raises(ValueError, match="original dev settings"):
        cli.main([*held, "--receipts", str(tmp_path / "x.jsonl"), "--seeds", "5"])
    cli.main([*held, "--receipts", str(tmp_path / "held.jsonl")])
    with pytest.raises(ValueError, match="locked"):
        cli.main([*held, "--receipts", str(tmp_path / "reroll.jsonl")])
    # The v2 lock leaves the v1 confirmation of the same model free.
    assert not (tmp_path / f"confirmation-{data.digest('mock')}.json").exists()
    assert (tmp_path / f"confirmation-{data.digest(['mock', 'v2'])}.json").exists()


def test_sixteen_requests_run_together(tmp_path, monkeypatch, server):
    panel = [{"id": str(i), "kind": "closed", "prompt": "math", "gold": "0.5"} for i in range(8)]
    monkeypatch.setattr(data, "load", lambda root, stage: ("m", panel))
    Mock.gate = threading.Barrier(16)
    run = ["run", "--endpoint", server, "--model", "mock", "--cache", str(tmp_path), "--k", "12"]
    cli.main([*run, "--receipts", str(tmp_path / "a.jsonl"), "--concurrency", "16"])
    assert Mock.peak == 16 and len(data.jsonl(tmp_path / "a.jsonl")) == 16
    for bad in (
        ["--concurrency", "17"],
        ["--concurrency", "0"],
        ["--seed", "1", "--seeds", "2", "3"],
        ["--panel", "v3"],
    ):
        with pytest.raises(SystemExit):
            cli.main([*run, "--receipts", str(tmp_path / "b.jsonl"), *bad])


def test_split_respects_fixed_sides():
    rows = [{"id": str(i), "group": "g", "prompt": f"task {i}"} for i in range(41)]
    fixed = {str(i): "heldout" for i in range(9)} | {"9": "dev"}
    panels = data.split(rows, "prime-v2", fixed)
    sides = {r["id"]: k for k, panel in panels.items() for r in panel}
    assert len(sides) == 41 and all(sides[k] == side for k, side in fixed.items())
    assert abs(len(panels["dev"]) - len(panels["heldout"])) <= 1
    random.Random(1).shuffle(rows)
    assert data.split(rows, "prime-v2", fixed) == panels


def test_close_copies_across_panels_are_rejected():
    text = (
        "Let ABC be a triangle with sides 13, 14 and 15. Find the radius of the circle through its vertices."
    )
    other = "How many ways are there to place eight rooks on a chessboard so that no two attack each other?"
    panels = {"dev": [{"id": "a", "prompt": text}], "heldout": [{"id": "b", "prompt": other}]}
    v2.separate(panels)
    panels["heldout"].append({"id": "c", "prompt": text.replace("Find", "Compute").upper()})
    with pytest.raises(ValueError, match="Similar tasks in both panels: a, c"):
        v2.separate(panels)


def test_prepare_rejects_a_panel_that_differs_from_the_pins(tmp_path, monkeypatch):
    monkeypatch.setattr(v2.v1, "fetch", lambda *a: None)
    task = {"id": "a", "kind": "mcq", "prompt": "Which?", "gold": "B"}
    monkeypatch.setattr(v2, "build", lambda root: {"dev": [task]})
    with pytest.raises(ValueError, match="Unexpected dev panel"):
        v2.prepare(tmp_path)
    assert not (tmp_path / "manifest-v2.json").exists()
    digest = data.checksum(tmp_path / "dev-v2.json")
    monkeypatch.setattr(v2, "PANELS", {"dev": digest})
    with pytest.raises(ValueError, match="Unexpected dev panel"):
        v2.prepare(tmp_path)
    monkeypatch.setattr(v2, "SIZES", {"dev": 1})
    assert v2.prepare(tmp_path)["splits"]["dev"] == {"n": 1, "sha256": digest, "kinds": {"mcq": 1}}


def test_a_changed_simulator_is_rejected(tmp_path):
    (tmp_path / "v2-math_api.py").write_text("class MathAPI: pass")
    task = {"id": "a", "kind": "agent", "classes": ["MathAPI"]}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        list(v2.modules(tmp_path, [task]))


def test_references_are_read_as_data():
    assert v2.reference("mv('a', destination=['b', 1.5])") == {
        "name": "mv",
        "args": ["a"],
        "kwargs": {"destination": ["b", 1.5]},
    }
    for bad in ("mv(a)", "x.mv('a')", "mv(open('a'))", "1", "mv('a'); mv('b')"):
        with pytest.raises((ValueError, SyntaxError)):
            v2.reference(bad)


def test_schema_types():
    old = {
        "type": "dict",
        "properties": {"type": {"type": "float"}, "x": {"type": "array", "items": {"type": "dict"}}},
    }
    new = {
        "type": "object",
        "properties": {"type": {"type": "number"}, "x": {"type": "array", "items": {"type": "object"}}},
    }
    assert v2.schema(old) == new


def test_pins_are_complete():
    for name, (repo, revision, path, sha) in v2.PINS.items():
        assert re.fullmatch("[0-9a-f]{40}", revision) and re.fullmatch("[0-9a-f]{64}", sha), name
        assert path and "/" in repo
    assert v2.PINS["test6.jsonl"] == data.PINS["test6.jsonl"]
    assert all(re.fullmatch("[0-9a-f]{64}", sha) for sha in v2.PANELS.values())
    assert min(v2.SIZES.values()) >= 200


def test_github_pin(tmp_path, monkeypatch):
    import hashlib
    import io

    links = []

    def urlopen(req, **kwargs):
        links.append(req.full_url)
        return io.BytesIO(b"source")

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    sha = hashlib.sha256(b"source").hexdigest()
    data.fetch(tmp_path, "a.py", "github:owner/repo", "1" * 40, "dir/a.py", sha)
    assert links == ["https://raw.githubusercontent.com/owner/repo/" + "1" * 40 + "/dir/a.py"]
    with pytest.raises(ValueError, match="SHA"):
        data.fetch(tmp_path, "b.py", "github:owner/repo", "1" * 40, "dir/a.py", "0" * 64)


@needs_sandbox
def test_validation_rejects_faulty_tasks():
    v2.validate(box_task())
    v2.validate({"id": "m", "kind": "closed", "prompt": "p", "gold": r"\frac{1}{2}"})
    faults = [
        # The reference fails its own grader, or an empty reply passes.
        box_task(gold=[[], [{"name": "missing", "args": [], "kwargs": {}}, {"name": "spin", "kwargs": {}}]]),
        box_task(gold=[[], []]),
        box_task(gold=[[]]),
        {"id": "m", "kind": "closed", "prompt": "p", "gold": "n+1"},
        {"id": "m", "kind": "closed", "prompt": " ", "gold": "1"},
        {"id": "i", "kind": "instruction", "prompt": "p", "gold": [["count:numbers", {"M": 1}]]},
        {"id": "c", "kind": "code", "prompt": "p", "difficulty": "hard", "types": ["stdin"], "gold": []},
    ]
    for task in faults:
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            v2.validate(task)


@needs_panel
def test_real_panel_is_pinned_disjoint_and_hard():
    panels = {stage: v2.load(data.CACHE, stage)[1] for stage in ("dev", "heldout")}
    ids = {k: {t["id"] for t in panel} for k, panel in panels.items()}
    assert {k: len(v) for k, v in ids.items()} == v2.SIZES
    assert not ids["dev"] & ids["heldout"]
    v2.separate(panels)
    everything = [t for panel in panels.values() for t in panel]
    assert sum(t["kind"] == "mcq" for t in everything) == 198
    assert all(t["difficulty"] == "hard" for t in everything if t["kind"] == "code")
    scenarios = [t["id"].rsplit("_", 1)[1] for t in everything if t["kind"] == "agent"]
    assert len(scenarios) == len(set(scenarios)) == 120
    for kind in ("mcq", "code", "closed", "instruction", "agent"):
        counts = [sum(t["kind"] == kind for t in panel) for panel in panels.values()]
        assert min(counts) >= 40 and abs(counts[0] - counts[1]) <= 2


@needs_panel
def test_changed_panel_is_rejected(tmp_path):
    manifest = json.loads((data.CACHE / "manifest-v2.json").read_bytes())
    data.save(tmp_path / "manifest-v2.json", manifest)
    (tmp_path / "dev-v2.json").write_bytes(b"[]\n")
    with pytest.raises(ValueError, match="Benchmark changed"):
        v2.load(tmp_path, "dev")
    with pytest.raises(ValueError, match="prepare --panel v2"):
        v2.load(tmp_path / "missing", "dev")

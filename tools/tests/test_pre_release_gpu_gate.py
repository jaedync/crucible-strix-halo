"""CPU checks for pinned Nano corpora and release command execution."""
import hashlib
import json
import struct
import subprocess

import pytest

from tools import build_nano_kld_corpora as corpora
from tools import pre_release_gpu_gate as gate


def make_corpora(tmp_path, name="corpora", *, overlap=False):
    sources = []
    for i, text in enumerate(["wt2", "code", "math", "reasoning", "calibration"]):
        path = tmp_path / f"source{i}.txt"
        path.write_text(text)
        sources.append(path)

    def encode(text):
        first = (1 + ["wt2", "code", "math", "reasoning", "calibration"].index(text)) * 10000
        if overlap and text == "calibration":
            first = 30017
        return list(range(first, first+5000))

    dest = tmp_path / name
    corpora.build(encode, sources[0], sources[1:4], sources[4:], dest)
    return dest


def test_pinned_corpora(tmp_path):
    first = make_corpora(tmp_path)
    second = make_corpora(tmp_path, "again")
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()
    manifest = corpora.verify(first)
    for name, size in [("wt2_4k", 4096), ("ood_8k", 8192)]:
        raw = (first / f"{name}.i32").read_bytes()
        assert len(raw) == size*4
        assert manifest["corpora"][name]["sha256"] == hashlib.sha256(raw).hexdigest()
    ids = struct.unpack("<8192i", raw)
    assert {i//10000 for i in ids} == {2,3,4}
    (first / "ood_8k.i32").write_bytes(raw[:-4] + bytes(4))
    with pytest.raises(ValueError, match="ood_8k"):
        corpora.verify(first)


def test_calibration_overlap_is_fatal(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        make_corpora(tmp_path, overlap=True)
    assert not (tmp_path / "corpora").exists()


def test_plan_is_offline_and_complete(monkeypatch, capsys):
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **kw: pytest.fail("plan executed"))
    assert gate.main(["--plan", "--dual-oracle", "--churn-soak"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["models"]) == 5 and plan["verdict"] == "PLAN"
    commands = {step["name"]: step["argv"] for step in plan["steps"]}
    assert "check-spills" in commands["spills"]
    for name in plan["models"]:
        assert "--parity-only" in commands[f"parity:{name}"]
        assert "--baseline" in commands[f"perf:{name}"]
        assert "--concurrency" in commands[f"perf:{name}"] and "8" in commands[f"perf:{name}"]
        assert "4096" in commands[f"perf:{name}"] and "262144" in commands[f"perf:{name}"]
        assert f"kld:{name}" in commands
    assert "--dual-oracle" in commands["kld:nemochonk"]
    assert "--max-kl" in commands["kld:qwen4"]
    assert "churn" in commands


def live_args(tmp_path):
    (tmp_path / "base.json").write_text("{}")
    directory = make_corpora(tmp_path)
    pin = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    build = tmp_path / "build"
    lib = build / "lib"
    lib.mkdir(parents=True)
    for family in ("nemochonk", "qwen4", "qwen4_host", "inkling2"):
        (lib / f"libcrucible_{family}.so").touch()
    return ["--models", "nemochonk", "--port", "nemochonk=8080", "--hardware", "test profile",
            "--build-dir", str(build), "--out-dir", str(tmp_path / "run"), "--baseline", str(tmp_path / "base.json"),
            "--nano-checkpoint", "path with spaces", "--corpora-dir", str(directory),
            "--nano-manifest-sha256", pin,
            "--nano-max-kl", "0.017", "--vs-bf16"]


@pytest.mark.parametrize("failure", [None, "parity", "kld", "missing"])
def test_unified_receipt_and_fail_fast(tmp_path, monkeypatch, failure):
    args = live_args(tmp_path)
    calls = []

    def run(argv, **kwargs):
        assert not kwargs.get("shell")
        calls.append(argv)
        if failure == "missing":
            raise FileNotFoundError("tool not installed")
        fail = (failure == "parity" and "--parity-only" in argv or failure == "kld" and "--corpus" in argv)
        return subprocess.CompletedProcess(argv, int(fail), "probe result", "token 39" if fail else "")

    monkeypatch.setattr(gate.subprocess, "run", run)
    assert gate.main(args) == int(bool(failure))
    report = json.loads((tmp_path / "run/summary.json").read_text())
    md = (tmp_path / "run/summary.md").read_text()
    assert report["verdict"] == ("FAIL" if failure else "PASS")
    assert [s["argv"] for s in report["steps"] if s["verdict"] != "SKIP"] == calls
    assert len([p for p in calls[0] if p.endswith(".so")]) == 3
    assert not any(p.endswith("_host.so") for p in calls[0])
    assert len(calls) == {None: 4, "missing": 1, "parity": 2, "kld": 3}[failure]
    assert "check-spills" in md and report["verdict"] in md
    if failure in ("parity", "kld"):
        assert "token 39" in md
    if not failure:
        assert calls[2][1] == "path with spaces" and calls[2].count("--corpus") == 2
        assert "--dual-oracle" in calls[2] and "0.017" in calls[2]
        assert "--baseline" in calls[3]


def test_refuses_unpinned_corpus_before_launch(tmp_path, monkeypatch):
    args = live_args(tmp_path)
    (tmp_path / "corpora/wt2_4k.i32").write_bytes(b"bad")
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **kw: pytest.fail("bad inputs executed"))
    assert gate.main(args) != 0


@pytest.mark.parametrize("options", [["--models", "other"], ["--models", "qwen4", "qwen4"],
                                    ["--nano-max-kl", "nan"], ["--qwen-max-kl", "-1"],
                                    ["--port", "qwen4=0"], ["--kld-hook", "qwen4=other"]])
def test_reject_bad_plan(options):
    with pytest.raises(SystemExit):
        gate.main(["--plan", *options])


@pytest.mark.parametrize("change,expected", [(0, 0), (1, 1), (float("nan"), 1)])
def test_qwen_threshold(tmp_path, monkeypatch, change, expected):
    np = pytest.importorskip("numpy")
    from tools import eval_qwen4_kld as qwen

    def dump(binary, ckpt, ids, length, steps, output):
        assert length == 4096
        logits = np.zeros((steps, 6), dtype=np.float32)
        if ckpt == "candidate":
            logits[:, 0] = change
        logits.tofile(output)
        return [0] * steps

    monkeypatch.setattr(qwen, "dump_logits", dump)
    monkeypatch.setattr(qwen, "VOCAB", 6)
    ids = tmp_path / "prompt.ids"
    ids.write_text(",".join(["2"]*4096))
    assert qwen.main(["--bin", "fake", "--ref", "reference", "--cand", "candidate", "--ids-file", str(ids),
                      "--steps", "2", "--max-kl", "0.001"]) == expected


def test_qwen_long_schedule_and_context(monkeypatch):
    qwen = pytest.importorskip("tools.eval_qwen4_kld")

    def run(cmd, **kwargs):
        schedule = list(map(int, cmd[cmd.index("--debug-schedule") + 1].split(",")))
        assert max(schedule) <= 4096 and sum(schedule) == 32769
        assert int(cmd[cmd.index("--ctx") + 1]) >= 32769 + 64
        return subprocess.CompletedProcess(cmd, 0, "ids: 1 2")

    monkeypatch.setattr(qwen.subprocess, "run", run)
    assert qwen.dump_logits("engine", "ref", "in", 32769, 64, "out") == [1, 2]


def test_short_qwen_comparison_cannot_pass(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    from tools import eval_qwen4_kld as qwen

    def dump(binary, ckpt, ids, length, steps, output):
        token = int(ckpt == "candidate")
        logits = np.zeros((steps, 2), dtype=np.float32)
        logits[:, token] = 0.001
        logits.tofile(output)
        return [token] * steps

    monkeypatch.setattr(qwen, "dump_logits", dump)
    monkeypatch.setattr(qwen, "VOCAB", 2)
    ids = tmp_path / "prompt.ids"
    ids.write_text("1,0,1")
    assert qwen.main(["--bin", "fake", "--ref", "ref", "--cand", "candidate", "--ids-file", str(ids),
                      "--max-kl", "0.001"]) == 1


def test_overlapping_corpora_and_replaced_manifest(tmp_path):
    dest = make_corpora(tmp_path)
    path = dest / "manifest.json"
    manifest = json.loads(path.read_text())
    pin = corpora.digest(path.read_bytes())
    for name, size in corpora.SIZES.items():
        data = bytes(4*size)
        (dest / f"{name}.i32").write_bytes(data)
        manifest["corpora"][name]["sha256"] = corpora.digest(data)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlap"):
        corpora.verify(dest)
    with pytest.raises(ValueError, match="manifest"):
        corpora.verify(dest, pin)


def test_optional_kld_hook_and_churn(tmp_path, monkeypatch):
    args = live_args(tmp_path)
    args[1] = "qwen4,flashnext"
    args[3] = "qwen4=8080"
    args += ["--qwen-ref", "original", "--qwen-cand", "candidate", "--qwen-ids", "q.ids", "--qwen-max-kl", "0.1"]
    (tmp_path / "build/lib/libcrucible_flashnext.so").touch()
    args += ["--port", "flashnext=8081", "--kld-hook", "flashnext=probe 'path with spaces'", "--churn-soak"]
    (tmp_path / "kv_churn_soak.py").touch()
    monkeypatch.setattr(gate, "TOOLS", tmp_path)
    monkeypatch.setattr(gate.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    assert gate.main(args) == 0
    steps = json.loads((tmp_path / "run/summary.json").read_text())["steps"]
    commands = {s["name"]: s["argv"] for s in steps}
    assert commands["kld:flashnext"] == ["probe", "path with spaces"]
    assert "--min-prompt" in commands["kld:qwen4"]
    assert "--expect-commit" in commands["perf:qwen4"] and "--expect-commit" in commands["parity:flashnext"]
    assert steps[-1]["name"] == "churn" and steps[-1]["verdict"] == "PASS"


def test_reject_wrong_tekken_before_import(tmp_path, capsys):
    path = tmp_path / "tekken.json"
    path.write_text("{}")
    with pytest.raises(SystemExit):
        corpora.main(["--tekken", str(path), "--wt2", "wiki", "--ood", "code", "--calibration", "train",
                      "--out-dir", str(tmp_path / "corpora")])
    assert "Tekken v15" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [b"x", bytes(4*31), struct.pack("<32i", *([-1]*32)),
                                struct.pack("<32i", *([262144]*32))])
def test_malformed_calibration(tmp_path, bad):
    path = tmp_path / "calibration.i32"
    path.write_bytes(bad)
    source = tmp_path / "text"
    source.write_text("test")
    ids = iter([list(range(4096)), list(range(5000, 5000+8192))])
    with pytest.raises(ValueError, match="Tekken IDs"):
        corpora.build(lambda _: next(ids), source, [source], [path], tmp_path / "out")


def test_missing_kld_hook_cannot_pass(tmp_path):
    args = live_args(tmp_path)
    args[1], args[3] = "flashnext", "flashnext=9000"
    (tmp_path / "build/lib/libcrucible_flashnext.so").touch()
    assert gate.main(args) == 1
    report = json.loads((tmp_path / "run/summary.json").read_text())
    assert report["verdict"] == "FAIL" and "--kld-hook" in report["error"]
    assert gate.main(args) == 2  # Preserve the first receipt.


def test_missing_churn_tool_stops_before_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "TOOLS", tmp_path)
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **kw: pytest.fail("missing churn tool"))
    assert gate.main(live_args(tmp_path) + ["--churn-soak"]) == 1
    report = json.loads((tmp_path / "run/summary.json").read_text())
    assert "kv_churn_soak.py" in report["error"] and report["verdict"] == "FAIL"

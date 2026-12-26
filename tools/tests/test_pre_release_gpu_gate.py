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
    monkeypatch.setattr(gate.subprocess, "Popen", lambda *a, **kw: pytest.fail("plan executed"))
    assert gate.main(["--plan", "--dual-oracle", "--churn-soak"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "cwd" not in plan
    assert len(plan["models"]) == 5 and plan["verdict"] == "PLAN"
    commands = {step["name"]: step["argv"] for step in plan["steps"]}
    assert "check-spills" in commands["spills"]
    for name in plan["models"]:
        assert "--parity-only" in commands[f"parity:{name}"]
        assert "--baseline" in commands[f"perf:{name}"]
        assert "--concurrency" in commands[f"perf:{name}"] and "8" in commands[f"perf:{name}"]
        assert "4096" in commands[f"perf:{name}"] and "262144" in commands[f"perf:{name}"]
        assert f"kld:{name}" in commands
    # Shipping Nano parity still caps speculative arms at C=4 until a GPU A/B/B/A confirms C=6..8 MTP degrade.
    assert "--parity-spec-max-concurrency" in commands["parity:nemochonk"]
    assert "4" in commands["parity:nemochonk"]
    assert "--dual-oracle" in commands["kld:nemochonk"]
    assert "--max-kl" in commands["kld:qwen4"]
    assert "churn" in commands
    # Plan JSON must trigger zero public hygiene rules (no /home/<user>, private IPs, etc.).
    from tools.ci import hygiene_scan
    plan_text = json.dumps(plan)
    for rule in hygiene_scan.RULES:
        assert not rule.pattern.search(plan_text), f"plan leaked {rule.name}"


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


class FakePopen:
    def __init__(self, argv, rc=0, stdout="", stderr="", *, timeout_exc=False):
        self.argv = argv
        self.pid = 999999
        self.returncode = rc
        self._stdout = stdout
        self._stderr = stderr
        self._timeout_exc = timeout_exc

    def communicate(self, timeout=None):
        if self._timeout_exc:
            raise subprocess.TimeoutExpired(self.argv, timeout, output=self._stdout, stderr=self._stderr)
        return self._stdout, self._stderr

    def wait(self, timeout=None):
        return self.returncode


@pytest.mark.parametrize("failure", [None, "parity", "kld", "missing"])
def test_unified_receipt_and_fail_fast(tmp_path, monkeypatch, failure):
    args = live_args(tmp_path)
    calls = []

    def popen(argv, **kwargs):
        assert not kwargs.get("shell")
        assert kwargs.get("start_new_session") is True
        calls.append(argv)
        if failure == "missing":
            raise FileNotFoundError("tool not installed")
        fail = (failure == "parity" and "--parity-only" in argv or failure == "kld" and "--corpus" in argv)
        return FakePopen(argv, int(fail), "probe result", "token 39" if fail else "")

    monkeypatch.setattr(gate.subprocess, "Popen", popen)
    assert gate.main(args) == int(bool(failure))
    report = json.loads((tmp_path / "run/summary.json").read_text())
    md = (tmp_path / "run/summary.md").read_text()
    assert "cwd" not in report
    assert report["verdict"] == ("FAIL" if failure else "PASS")
    assert len(calls) == {None: 4, "missing": 1, "parity": 2, "kld": 3}[failure]
    assert len([p for p in calls[0] if p.endswith(".so")]) == 3
    assert not any(p.endswith("_host.so") for p in calls[0])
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
    monkeypatch.setattr(gate.subprocess, "Popen", lambda *a, **kw: pytest.fail("bad inputs executed"))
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

    def dump(binary, ckpt, ids, length, steps, output, timeout=1800.0):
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

    def popen(cmd, **kwargs):
        assert kwargs.get("start_new_session") is True
        schedule = list(map(int, cmd[cmd.index("--debug-schedule") + 1].split(",")))
        assert max(schedule) <= 4096 and sum(schedule) == 32769
        assert int(cmd[cmd.index("--ctx") + 1]) >= 32769 + 64
        return FakePopen(cmd, 0, "ids: 1 2", "")

    monkeypatch.setattr(qwen.subprocess, "Popen", popen)
    assert qwen.dump_logits("engine", "ref", "in", 32769, 64, "out") == [1, 2]


def test_short_qwen_comparison_cannot_pass(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    from tools import eval_qwen4_kld as qwen

    def dump(binary, ckpt, ids, length, steps, output, timeout=1800.0):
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
    monkeypatch.setattr(gate.subprocess, "Popen", lambda argv, **kw: FakePopen(argv, 0, "", ""))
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
    monkeypatch.setattr(gate.subprocess, "Popen", lambda *a, **kw: pytest.fail("missing churn tool"))
    assert gate.main(live_args(tmp_path) + ["--churn-soak"]) == 1
    report = json.loads((tmp_path / "run/summary.json").read_text())
    assert "kv_churn_soak.py" in report["error"] and report["verdict"] == "FAIL"


def test_parity_port_adds_exact_step_and_rejects_duplicate_port(tmp_path, monkeypatch):
    args = live_args(tmp_path) + ["--parity-port", "nemochonk=8089"]
    monkeypatch.setattr(gate.subprocess, "Popen", lambda argv, **kw: FakePopen(argv, 0, "", ""))
    assert gate.main(args) == 0
    steps = {s["name"]: s["argv"] for s in json.loads((tmp_path / "run/summary.json").read_text())["steps"]}
    assert "--parity-spec-max-concurrency" in steps["parity:nemochonk"]
    assert "parity-exact:nemochonk" in steps
    assert "--parity-spec-max-concurrency" not in steps["parity-exact:nemochonk"]
    assert "nemochonk=8089" in steps["parity-exact:nemochonk"]
    with pytest.raises(SystemExit):
        gate.main(["--plan", "--models", "nemochonk", "--port", "nemochonk=8080", "--parity-port", "nemochonk=8080"])


def test_summary_sanitizes_private_paths_ips_and_tokens(tmp_path, monkeypatch):
    from tools.ci import hygiene_scan

    fake_home = "/" + "home" + "/alice"
    fake_ip = ".".join(map(str, (10, 0, 1, 5)))
    fake_host = "box" + ".local"
    fake_upper_host = "BOX" + ".LOCAL"
    fake_ts = "node.tail1234" + ".ts.net"
    fake_email = "user" + "@" + "example.org"
    fake_tok = "ghp_" + "1234567890abcdef"
    args = live_args(tmp_path)
    args[args.index("path with spaces")] = f"{fake_home}/models/Nano"

    def popen(argv, **kw):
        fail = "--parity-only" in argv
        leak = (f"REF {fake_home}/secret host={fake_host} upper={fake_upper_host} ts={fake_ts} ip={fake_ip} "
                f"email={fake_email} Bearer abcdef1234567890 token={fake_tok}")
        return FakePopen(argv, int(fail), leak, leak if fail else "")

    monkeypatch.setattr(gate.subprocess, "Popen", popen)
    assert gate.main(args) == 1
    for name in ("summary.json", "summary.md"):
        text = (tmp_path / "run" / name).read_text()
        assert fake_home not in text
        assert fake_ip not in text
        assert fake_host not in text
        assert fake_upper_host not in text
        assert fake_ts not in text
        assert fake_email not in text
        assert fake_tok not in text
        assert "abcdef1234567890" not in text
        for rule in hygiene_scan.RULES:
            assert not rule.pattern.search(text), f"{name} triggered {rule.name}"


def test_step_timeout_kills_process_group_and_persists_summary(tmp_path):
    import sys

    args = live_args(tmp_path)
    args[1], args[3] = "flashnext", "flashnext=8080"
    (tmp_path / "build/lib/libcrucible_flashnext.so").touch()
    # Replace step 0 (spills) via a slow --kld-hook after stubbing spills & parity cleanly.
    args = [
        "--models", "flashnext", "--port", "flashnext=8080", "--hardware", "test",
        "--build-dir", str(tmp_path / "build"), "--out-dir", str(tmp_path / "run-timeout"),
        "--baseline", str(tmp_path / "base.json"),
        "--kld-hook", f"flashnext={sys.executable} -c 'import time; time.sleep(30)'",
        "--step-timeout", "0.2",
    ]
    orig_execute = gate.execute

    def only_timeout_kld(step, raw, timeout):
        if step["name"] != "kld:flashnext":
            step["verdict"] = "PASS"
            return True
        return orig_execute(step, raw, timeout)

    gate_orig = gate.execute
    gate.execute = only_timeout_kld
    try:
        rc = gate.main(args)
    finally:
        gate.execute = gate_orig
    assert rc == 1
    report = json.loads((tmp_path / "run-timeout/summary.json").read_text())
    assert report["verdict"] == "FAIL"
    kld_step = next(s for s in report["steps"] if s["name"] == "kld:flashnext")
    assert kld_step["verdict"] == "FAIL" and kld_step.get("timed_out") is True
    assert "timed out" in kld_step["stderr"]
    assert (tmp_path / "run-timeout/summary.md").is_file()


def test_builtin_fixture_and_pairwise_ood_overlap_rejected(tmp_path):
    # Duplicate / overlapping OOD inputs must fail build().
    wt = tmp_path / "wt.txt"
    ood_a = tmp_path / "a.txt"
    ood_b = tmp_path / "b.txt"
    cal = tmp_path / "cal.txt"
    for p, content in ((wt, "wt"), (ood_a, "ood_same"), (ood_b, "ood_same"), (cal, "cal")):
        p.write_text(content)
    table = {
        "wt": list(range(10000, 15000)),
        "ood_same": list(range(20000, 25000)),
        "cal": list(range(90000, 95000)),
    }
    with pytest.raises(ValueError, match="OOD overlap"):
        corpora.build(lambda s: table[s], wt, [ood_a, ood_b], [cal], tmp_path / "dup-ood")

    # Overlap with built-in heldout fixture must fail build().
    builtin_span = next(iter(corpora.builtin_windows()))
    builtin_ids = list(struct.unpack(f"<{corpora.WINDOW}I", builtin_span))
    ood_leak = tmp_path / "leak.txt"
    ood_leak.write_text("leak")
    table["leak"] = builtin_ids + list(range(40000, 49000))
    with pytest.raises(ValueError, match="builtin fixture overlap"):
        corpora.build(lambda s: table[s], wt, [ood_leak], [cal], tmp_path / "builtin-leak")

    # verify() must also reject pairwise OOD overlap across distinct source digests and builtin fixture overlap.
    dest = make_corpora(tmp_path, "verify-ood")
    mpath = dest / "manifest.json"
    manifest = json.loads(mpath.read_text())
    ood_raw = bytearray((dest / "ood_8k.i32").read_bytes())
    # Copy first 32 tokens from OOD slice 0 into OOD slice 1 (3 slices: 2731, 2731, 2730).
    ood_raw[2731 * 4:2731 * 4 + corpora.WINDOW * 4] = ood_raw[0:corpora.WINDOW * 4]
    (dest / "ood_8k.i32").write_bytes(ood_raw)
    manifest["corpora"]["ood_8k"]["sha256"] = corpora.digest(bytes(ood_raw))
    mpath.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="OOD overlap"):
        corpora.verify(dest)

    dest2 = make_corpora(tmp_path, "verify-builtin")
    mpath2 = dest2 / "manifest.json"
    manifest2 = json.loads(mpath2.read_text())
    wt_raw = bytearray((dest2 / "wt2_4k.i32").read_bytes())
    wt_raw[0:corpora.WINDOW * 4] = builtin_span
    (dest2 / "wt2_4k.i32").write_bytes(wt_raw)
    manifest2["corpora"]["wt2_4k"]["sha256"] = corpora.digest(bytes(wt_raw))
    mpath2.write_text(json.dumps(manifest2))
    with pytest.raises(ValueError, match="builtin fixture overlap"):
        corpora.verify(dest2)


def test_eval_qwen4_kld_sigterm_kills_session_grandchild(tmp_path):
    import os
    import sys
    import time

    pytest.importorskip("numpy")
    pid_file = tmp_path / "grandchild.pid"
    fake_bin = tmp_path / "fake_qwen.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        f"import os, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        f"time.sleep(30)\n"
    )
    fake_bin.chmod(0o755)
    ids = tmp_path / "prompt.ids"
    ids.write_text("1,2,3")
    step = {"name": "kld:qwen4", "argv": ["eval_qwen4_kld"], "verdict": "SKIP"}
    raw = [sys.executable, str(gate.TOOLS / "eval_qwen4_kld.py"),
           "--bin", str(fake_bin), "--ref", "ref", "--cand", "cand",
           "--ids-file", str(ids), "--steps", "2", "--timeout", "30"]
    assert gate.execute(step, raw, timeout=1.0) is False
    assert step.get("timed_out") is True
    assert pid_file.is_file()
    gpid = int(pid_file.read_text().strip())
    # Wait briefly for SIGTERM cleanup of grandchild process group.
    dead = False
    for _ in range(30):
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            dead = True
            break
        time.sleep(0.05)
    assert dead, f"orphaned grandchild pid {gpid} survived gate timeout"


def test_qwen_kld_ref_prints_basename_only(tmp_path, monkeypatch, capsys):
    np = pytest.importorskip("numpy")
    from tools import eval_qwen4_kld as qwen

    def dump(binary, ckpt, ids, length, steps, output, timeout=1800.0):
        logits = np.zeros((steps, 6), dtype=np.float32)
        logits.tofile(output)
        return [0] * steps

    monkeypatch.setattr(qwen, "dump_logits", dump)
    monkeypatch.setattr(qwen, "VOCAB", 6)
    ids = tmp_path / "prompt.ids"
    ids.write_text("1,2,3")
    fake_home = "/" + "home" + "/alice"
    assert qwen.main(["--bin", "fake", "--ref", f"{fake_home}/models/Qwen4-FP8",
                      "--cand", f"{fake_home}/models/Qwen4-EXL3", "--ids-file", str(ids),
                      "--steps", "2", "--max-kl", "0.01"]) == 0
    out = capsys.readouterr().out
    assert fake_home not in out and "REF  Qwen4-FP8:" in out

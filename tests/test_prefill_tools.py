"""CPU checks for fail-closed prefill gate tools. No engine or GPU is used."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

MKDIR_RACE = '''#!/usr/bin/env python3
import os
import subprocess
import sys
import time
from pathlib import Path

def synchronize():
    root = Path(os.environ["GATE_BARRIER"])
    (root / str(os.getppid())).touch()
    for _ in range(1000):
        if len(list(root.iterdir())) >= 2:
            break
        time.sleep(0.01)
    else:
        raise SystemExit(98)

if sys.argv[1:] == ["-p", "results"]:
    synchronize()
if len(sys.argv) == 2 and sys.argv[1] == os.environ["GATE_RESERVATION"]:
    synchronize()
    result = subprocess.call([os.environ["GATE_REAL_MKDIR"], *sys.argv[1:]])
    if result == 0 or Path(sys.argv[1]).is_dir():
        raise SystemExit(0)
    raise SystemExit(result)
os.execv(os.environ["GATE_REAL_MKDIR"], ["mkdir", *sys.argv[1:]])
'''


class PrefillGateToolsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "tools").mkdir()
        (self.root / "fakebin").mkdir()
        gates = Path(os.environ.get("CRUCIBLE_TEST_PL_GATES_SOURCE", ROOT / "tools/pl_gates.sh"))
        shutil.copyfile(gates, self.root / "tools/pl_gates.sh")
        shutil.copyfile(ROOT / "tools/work_paths.sh", self.root / "tools/work_paths.sh")
        self.stub = self.root / "fakebin/flock"
        self.stub.write_text('#!/bin/sh\nrc=${FAKE_GPU_RC:-0}\n[ "$rc" = 0 ] || exit "$rc"\n'
                             'mkdir -p "$FAKE_OUT"\ncp -a "$FAKE_SEED/." "$FAKE_OUT/"\n')
        self.stub.chmod(0o755)
        self.out = self.root / "seed"
        self.output = self.root / "results/test"
        self.env = dict(os.environ, GPU_RUN=str(self.stub), HOME=str(self.root), WORK_DIR=str(self.root / "work"),
                        FAKE_SEED=str(self.out), FAKE_OUT=str(self.output),
                        PATH=str(self.stub.parent) + os.pathsep + os.environ["PATH"])
        prompt = self.root / "work/refenv/out/fibonacci/ids.txt"
        prompt.parent.mkdir(parents=True)
        prompt.write_text(",".join(str(i) for i in range(24)))
        for name in ("p24", "c1", "c8"):
            (self.out / name).mkdir(parents=True)
        for i in range(49):
            for name in ("c1", "c8"):
                with (self.out / name / f"h_{i:02d}.f32").open("wb") as stream:
                    stream.truncate(24 * 10240 * 4)
        self.ids = "ids: " + " ".join(str(i) for i in range(160))
        for name in ("spec0.txt", "spec2.txt"):
            (self.out / name).write_text(self.ids + "\nprefill 1024 tok in 1 s (1024 tok/s)\n")

    def gates(self, tag="test"):
        return subprocess.run(["bash", "tools/pl_gates.sh", tag, "unused"], cwd=self.root,
                              env=self.env, capture_output=True, text=True)

    def test_complete_gate_artifacts_pass(self):
        self.assertEqual(self.gates().returncode, 0)

    def test_reused_tag_fails(self):
        self.output.mkdir(parents=True)
        result = self.gates()
        self.assertEqual(result.returncode, 2)
        self.assertIn("use a new gate tag", result.stderr)

    def test_same_tag_admission_is_atomic(self):
        mkdir = self.stub.parent / "mkdir"
        real_mkdir = shutil.which("mkdir")
        barrier = self.root / "barrier"
        barrier.mkdir()
        # Force both processes past the initial check and emulate uutils'
        # race by reporting success when the other process created the tag.
        mkdir.write_text(MKDIR_RACE)
        mkdir.chmod(0o755)
        env = dict(self.env, GATE_BARRIER=str(barrier), GATE_REAL_MKDIR=real_mkdir,
                   GATE_RESERVATION="results/test")
        commands = [["bash", "tools/pl_gates.sh", "test", "unused"]] * 2
        processes = [subprocess.Popen(command, cwd=self.root, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for command in commands]
        results = [process.communicate(timeout=30) for process in processes]
        self.assertEqual(sorted(process.returncode for process in processes), [0, 2])
        self.assertEqual(len(list(barrier.iterdir())), 2)
        losing_stderr = next(stderr for process, (_, stderr) in zip(processes, results)
                             if process.returncode == 2)
        self.assertIn("gate tag already exists: results/test", losing_stderr)
        self.assertNotIn("Traceback", losing_stderr)

    def test_reservation_oserror_is_concise(self):
        result = self.gates("x" * 300)
        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot reserve gate tag", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_python_is_a_runtime_error(self):
        no_python = self.root / "no-python"
        no_python.mkdir()
        for name in ("dirname", "mkdir"):
            (no_python / name).symlink_to(shutil.which(name))
        env = dict(self.env, PATH=str(no_python))
        result = subprocess.run([shutil.which("bash"), "tools/pl_gates.sh", "test", "unused"],
                                cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("python3 is required to reserve gate tags", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_empty_captures_fail(self):
        for name in ("c1", "c8"):
            for file in (self.out / name).glob("h_*.f32"):
                file.write_bytes(b"")
        self.assertNotEqual(self.gates().returncode, 0)

    def test_noncanonical_captures_fail(self):
        for name in ("c1", "c8"):
            (self.out / name / "h_00.f32").rename(self.out / name / "h_99.f32")
        self.assertNotEqual(self.gates().returncode, 0)

    def test_partial_residual_rows_fail(self):
        for name in ("c1", "c8"):
            (self.out / name / "h_00.f32").write_bytes(b"partial")
        self.assertNotEqual(self.gates().returncode, 0)

    def test_missing_prompt_rows_fail(self):
        for name in ("c1", "c8"):
            with (self.out / name / "h_00.f32").open("wb") as stream:
                stream.truncate(23 * 10240 * 4)
        self.assertNotEqual(self.gates().returncode, 0)

    def test_short_row_set_fails(self):
        (self.out / "c1/h_48.f32").unlink()
        self.assertNotEqual(self.gates().returncode, 0)

    def test_extra_row_set_fails(self):
        (self.out / "c8/h_49.f32").write_bytes(b"extra")
        self.assertNotEqual(self.gates().returncode, 0)

    def test_row_mismatch_fails(self):
        (self.out / "c8/h_01.f32").write_bytes(b"different")
        self.assertNotEqual(self.gates().returncode, 0)

    def test_short_id_sequence_fails(self):
        text = "ids: " + " ".join(str(i) for i in range(159)) + "\n1024 tok/s\n"
        for name in ("spec0.txt", "spec2.txt"):
            (self.out / name).write_text(text)
        self.assertNotEqual(self.gates().returncode, 0)

    def test_id_mismatch_fails(self):
        (self.out / "spec2.txt").write_text(self.ids.replace("159", "160") + "\n1024 tok/s\n")
        self.assertNotEqual(self.gates().returncode, 0)

    def test_empty_id_sequence_fails(self):
        for name in ("spec0.txt", "spec2.txt"):
            (self.out / name).write_text("1024 tok/s\n")
        self.assertNotEqual(self.gates().returncode, 0)

    def test_queue_failure_propagates(self):
        self.env["FAKE_GPU_RC"] = "75"
        self.assertEqual(self.gates().returncode, 75)


class PrefillOracleToolTest(unittest.TestCase):
    def oracle(self, values):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            baseline, log = root / "base.txt", root / "oracle.txt"
            baseline.write_text("".join(f"{l} 0.0001 0.0001 0.0001\n" for l in range(48)))
            log.write_text("".join(f"layer {l} pos {p}: relL2 vs fp64 {v}\n"
                                   for (l, p), v in values.items()))
            return subprocess.run(["python3", str(ROOT / "tools/pl_gate1.py"), str(log), str(baseline)],
                                  capture_output=True, text=True)

    @staticmethod
    def values(value=0.0001):
        return {(l, p): value for l in range(48) for p in (0, 14, 23)}

    def test_valid_oracle_passes(self):
        self.assertEqual(self.oracle(self.values()).returncode, 0)

    def test_missing_oracle_point_fails(self):
        values = self.values()
        del values[(0, 0)]
        self.assertNotEqual(self.oracle(values).returncode, 0)

    def test_mean_error_fails(self):
        self.assertNotEqual(self.oracle(self.values(0.000112)).returncode, 0)

    def test_single_point_error_fails(self):
        values = self.values()
        values[(0, 0)] = 0.00021
        self.assertNotEqual(self.oracle(values).returncode, 0)

    def test_negative_error_fails(self):
        values = self.values()
        values[(0, 0)] = -0.0001
        self.assertNotEqual(self.oracle(values).returncode, 0)


if __name__ == "__main__":
    unittest.main()

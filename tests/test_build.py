"""Check the public build interface without ROCm or a checkpoint."""
import importlib.util
import os
import pathlib
import re
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
GENERATED_CPU_FIXTURES = ("tests/gen_cli_cpu_test.cpp", "tests/gen_jobs_cpu_test.cpp")
# Built by tools/split2048_probe.py --build. Its generated header is not in git.
# tests/modular_link_smoke.cc links modular CMake/Ninja host + kernel static libraries (CMakeLists.txt).
TOOL_BUILT_PROBES = (
    "bench/split2048.hip",
    "tests/modular_link_smoke.cc",
)
PINNED_REFERENCE_PROBES = (
    "bench/isa_hc_regs.hip", "bench/isa_hc_pitch.hip", "bench/isa_hc_bounds.hip",
)


SPEC_DIGEST_VARIABLE = "CRUCIBLE_BATCH_SPEC_SOURCE_SHA"


def gates_source_digest():
    # The digest that tools/build_batch_gates.py records for this tree.
    spec = importlib.util.spec_from_file_location("build_batch_gates", ROOT / "tools" / "build_batch_gates.py")
    gates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gates)
    return gates.source_digest(gates.source_hashes(ROOT))


class BuildTests(unittest.TestCase):
    def make_dry_run(self, target, env=None, extra=()):
        return subprocess.run(
            ["make", "-n", "-B", "--no-print-directory", target, *extra], cwd=ROOT, text=True, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )

    def dry_run(self, target, env=None):
        result = self.make_dry_run(target, env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_ci_actions_use_complete_commit_ids(self):
        workflow = (ROOT / ".github/workflows/cpu.yml").read_text()
        references = re.findall(r"uses:\s+(\S+)", workflow)
        self.assertTrue(references)
        for reference in references:
            self.assertRegex(reference, r"^[^@]+@[0-9a-f]{40}$")

    def test_default_engine(self):
        commands = self.dry_run("all")
        self.assertIn("engine/engine.hip", commands)
        self.assertIn("--offload-arch=gfx1151", commands)
        self.assertIn("build/engine/crucible", commands)

    def test_cpu_target_never_builds_or_runs_hip(self):
        commands = self.dry_run("test-cpu")
        self.assertNotIn("hipcc", commands)
        self.assertNotIn("engine/engine.hip", commands)
        self.assertRegex(commands, r"CXX=.*pytest.*tests\b")
        self.assertIn("discover -s bench/suite", commands)
        # Rust server suite replaces retired Python server/tests.
        self.assertIn("rust/test_sanitized.sh", commands)
        self.assertIn("tests/data/draft/blocks65536.txt", commands)

    def test_every_binary_has_a_build_target(self):
        commands = self.dry_run("binaries")
        for directory in ("engine", "bench", "bench/suite", "tests"):
            for source in (ROOT / directory).iterdir():
                if source.suffix in (".hip", ".cpp", ".cc"):
                    relative = str(source.relative_to(ROOT))
                    if relative in GENERATED_CPU_FIXTURES or relative in TOOL_BUILT_PROBES:
                        self.assertNotIn(relative, commands)
                    elif relative in PINNED_REFERENCE_PROBES:
                        self.assertFalse(relative in commands, f"pinned probe selected by default: {relative}")
                        target = "build/" + str(pathlib.Path(relative).with_suffix(""))
                        self.assertIn(relative, self.dry_run(target))
                    else:
                        self.assertIn(relative, commands)

    def test_every_hip_program_has_a_main(self):
        # make binaries links each selected bench/tests .hip file as a program; a file with no main breaks the link.
        commands = self.dry_run("binaries")
        for directory in ("bench", "bench/suite", "tests"):
            for source in sorted((ROOT / directory).glob("*.hip")):
                relative = str(source.relative_to(ROOT))
                if relative not in commands:
                    continue
                text = source.read_text()
                for name in re.findall(r'#include "([^"]+\.hip)"', text):
                    text += (source.parent / name).read_text()
                has_main = re.search(r"\bint\s+main\s*\(", text) is not None
                self.assertTrue(has_main, f"{relative} has no main; filter it out of HIP_SOURCES in the Makefile")

    def test_generated_driver_runs_through_python_only(self):
        commands = self.dry_run("cpu-tests")
        self.assertNotIn("tests/gen_cli_cpu_test.cpp", commands)
        self.assertRegex(self.dry_run("test-cpu"), r"CXX=.*pytest.*tests\b")

    def test_cpu_assertions_stay_enabled(self):
        commands = self.dry_run("cpu-tests")
        self.assertIn("-UNDEBUG", commands)

    def test_spec_probe_gets_the_gates_source_digest(self):
        env = {key: value for key, value in os.environ.items() if key != SPEC_DIGEST_VARIABLE}
        commands = self.dry_run("build/bench/batch_spec_probe", env)
        self.assertIn(f"-D{SPEC_DIGEST_VARIABLE}='\"{gates_source_digest()}\"'", commands)

    def test_spec_probe_digest_comes_from_the_caller_when_set(self):
        pinned = "ab" * 32
        commands = self.dry_run("build/bench/batch_spec_probe", dict(os.environ, **{SPEC_DIGEST_VARIABLE: pinned}))
        self.assertIn(f"-D{SPEC_DIGEST_VARIABLE}='\"{pinned}\"'", commands)
        self.assertNotIn(gates_source_digest(), commands)

    def test_spec_probe_digest_is_derived_when_caller_sets_it_empty(self):
        commands = self.dry_run("build/bench/batch_spec_probe", dict(os.environ, **{SPEC_DIGEST_VARIABLE: ""}))
        self.assertIn(f"-D{SPEC_DIGEST_VARIABLE}='\"{gates_source_digest()}\"'", commands)

    def test_spec_probe_stops_when_the_derived_digest_is_missing(self):
        env = {key: value for key, value in os.environ.items() if key != SPEC_DIGEST_VARIABLE}
        result = self.make_dry_run("build/bench/batch_spec_probe", env, ("PYTHON=/nonexistent",))
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("64 lowercase hex", result.stderr)
        self.assertNotIn("hipcc", result.stdout)

    def test_spec_probe_stops_when_the_caller_digest_is_malformed(self):
        result = self.make_dry_run("build/bench/batch_spec_probe", dict(os.environ, **{SPEC_DIGEST_VARIABLE: "abc"}))
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("64 lowercase hex", result.stderr)
        self.assertNotIn("hipcc", result.stdout)

    def test_test_cpu_runs_pytest_on_tests_not_unittest_discover(self):
        commands = self.dry_run("test-cpu")
        self.assertNotIn("discover -s tests", commands)
        self.assertRegex(commands, r"CXX=.*pytest.*tests\b")

    def test_isa_check_skips_tautological_comparison_on_clang24_and_split0(self):
        import tempfile
        res_split0 = subprocess.run(
            ["make", "--no-print-directory", "isa-check", "SPLIT=0"],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        self.assertEqual(res_split0.returncode, 0, res_split0.stderr)
        self.assertIn("SKIP", res_split0.stdout)
        self.assertNotIn("SAME ISA", res_split0.stdout)
        with tempfile.TemporaryDirectory() as td:
            fake_hipcc = pathlib.Path(td) / "hipcc"
            fake_hipcc.write_text("#!/bin/sh\necho 'AMD clang version 24.0.0'\n")
            fake_hipcc.chmod(0o755)
            res_c24 = subprocess.run(
                ["make", "--no-print-directory", "isa-check", f"HIPCC={fake_hipcc}"],
                cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            )
            self.assertEqual(res_c24.returncode, 0, res_c24.stderr)
            self.assertIn("SKIP", res_c24.stdout)
            self.assertNotIn("SAME ISA", res_c24.stdout)

    def test_cmake_builds_the_glm_parity_and_qualification_programs(self):
        from tools.qualification.synthetic import PROGRAMS
        cmake = re.sub(r"#.*", "", (ROOT / "CMakeLists.txt").read_text())
        for name in ("test_glm5next_gpu_parity", PROGRAMS["glm5next"]):
            with self.subTest(name=name):
                self.assertTrue((ROOT / f"tests/glm5next/{name}.hip").is_file())
                self.assertIn(name, re.findall(r"\w+", cmake))

    def test_sanitized_script_serializes_every_dlopen_rust_test(self):
        # GCC 14.2.0 libasan8 shares GetGlobalLowLevelAllocator() unlocked between
        # __asan::GetAsanThreadContext (pthread_create) and __asan_register_globals (dlopen).
        # Every Rust integration test binary that dlopens a sanitized host plugin must run
        # with --test-threads=1 inside rust/test_sanitized.sh.
        import fnmatch
        script = (ROOT / "rust/test_sanitized.sh").read_text()
        match = re.search(r'^\s*([^\n#]+)\)\s*extra=\(--test-threads=1\)\s*;;', script, re.M)
        self.assertIsNotNone(match, "rust/test_sanitized.sh must serialize dlopen test binaries with --test-threads=1")
        patterns = [p.strip() for p in match.group(1).split("|") if p.strip()]
        loader_re = re.compile(r"\b(?:EnginePlugin::load(?:_resident)?|PluginServeLineLink::start|libc::dlopen)\s*\(")
        stems = set()
        for crate_tests in sorted((ROOT / "rust").glob("*/tests")):
            for rs in crate_tests.rglob("*.rs"):
                if loader_re.search(rs.read_text()):
                    rel = rs.relative_to(crate_tests)
                    stem = rel.parts[0] if len(rel.parts) > 1 else rs.stem
                    stems.add(stem)
        self.assertTrue(stems, "expected at least one Rust integration test that dlopens a plugin")
        missing = sorted(s for s in stems if not any(fnmatch.fnmatch(f"{s}-deadbeef", pat) for pat in patterns))
        self.assertEqual(missing, [], f"dlopen Rust tests missing from rust/test_sanitized.sh --test-threads=1: {missing}")


if __name__ == "__main__":
    unittest.main()

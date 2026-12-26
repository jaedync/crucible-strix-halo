"""Exercise the local build driver without a real toolchain or a global lock."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tree(tmp_path):
    for name in ("tools", "rust", "bin"):
        (tmp_path / name).mkdir()
    shutil.copy(ROOT / "tools/cpu_build.py", tmp_path / "tools")
    for name in ("make", "g++", "c++", "cargo"):
        stub(tmp_path / "bin" / name)
    return tmp_path


def stub(path):
    path.write_text(f"#!{sys.executable}\n" + r'''
import fcntl, json, os, pathlib, sys
if sys.argv[1:] == ['--version']:
    sys.exit(0)
with open('queue', 'a') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        locked = True
    else:
        locked = False
with open('calls', 'a') as log:
    print(json.dumps([pathlib.Path(sys.argv[0]).name, sys.argv[1:], locked, dict(os.environ)]), file=log)
sys.exit(int(os.environ.get('FAIL', '0')))
''')
    path.chmod(0o755)


def run(tree, *args, **extra):
    env = {"PATH": str(tree / "bin"), "HOME": str(tree), "CARGO_TARGET_DIR": "/shared",
           "CARGO_BUILD_BUILD_DIR": "/shared", **extra}
    return subprocess.run([sys.executable, "tools/cpu_build.py", "-j", "3", *args], cwd=tree,
                          env=env, capture_output=True, text=True, timeout=10)


def calls(tree):
    return [json.loads(line) for line in (tree / "calls").read_text().splitlines()]


def test_stock_build_uses_local_outputs_and_releases_lock(tree):
    result = run(tree, "--lock", "queue")
    assert result.returncode == 0, result.stderr
    cpp, cli = calls(tree)
    assert cpp[:3] == ["make", ["-j3", "cpu-tests"], True]
    assert cli[:3] == ["make", ["build/crucible"], True]
    assert "RUSTC_WRAPPER" not in cli[3] and "CXX" not in cpp[3]
    assert cli[3]["CARGO_BUILD_JOBS"] == "3"
    for key in ("CARGO_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"):
        assert cli[3][key] == str(tree / "rust/target")
    with (tree / "queue").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_caches_stay_out_of_compiler_name_for_cargo(tree):
    for name in ("ccache", "sccache"):
        stub(tree / "bin" / name)
    result = run(tree)
    assert result.returncode == 0, result.stderr
    cpp, cli = calls(tree)
    assert not cpp[2] and not cli[2]
    assert cpp[3]["CPU_CXX_LAUNCHER"] == "ccache" and "CXX" not in cpp[3]
    assert "-fdebug-prefix-map=" in cpp[3]["CXXFLAGS"]
    assert "CPU_CXX_LAUNCHER" not in cli[3]
    assert cli[3]["RUSTC_WRAPPER"] == "sccache"


def test_rustup_path_and_compiler_cache_for_ffi(tree):
    bindir = tree / ".cargo/bin"
    bindir.mkdir(parents=True)
    (tree / "bin/cargo").rename(bindir / "cargo")
    stub(bindir / "sccache")
    result = run(tree, "rust")
    assert result.returncode == 0, result.stderr
    (cargo,) = calls(tree)
    assert cargo[0] == "cargo" and "--no-run" in cargo[1] and "--locked" in cargo[1]
    assert cargo[3]["RUSTC_WRAPPER"] == cargo[3]["CRUCIBLE_CXX_LAUNCHER"] == "sccache"


def test_explicit_settings_and_no_cache(tree):
    stub(tree / "bin/sccache")
    result = run(tree, "--no-cache", CXXFLAGS="-O0", CXX="g++", RUSTC_WRAPPER="wrapper")
    assert result.returncode == 0, result.stderr
    cpp, cli = calls(tree)
    assert cpp[3]["CXXFLAGS"] == "-O0" and cpp[3]["CXX"] == "g++"
    assert cli[3]["RUSTC_WRAPPER"] == "wrapper"


def test_preflight_before_queue_and_failure_propagation(tree):
    (tree / "bin/cargo").rename(tree / "cargo-off")
    result = run(tree, "--lock", "queue")
    assert result.returncode and "cargo" in result.stderr
    assert not (tree / "queue").exists() and not (tree / "calls").exists()
    result = run(tree, "cpp", FAIL="7")
    assert result.returncode == 7 and len(calls(tree)) == 1


def test_sccache_without_ccache_and_custom_compiler(tree):
    stub(tree / "bin/sccache")
    result = run(tree, "cpp", CXXFLAGS="-O0")
    assert result.returncode == 0, result.stderr
    (cpp,) = calls(tree)
    assert cpp[3]["CPU_CXX_LAUNCHER"] == "sccache"
    assert cpp[3]["CXXFLAGS"] == "-O0 -fno-working-directory"
    result = run(tree, "cpp", CXX="g++")
    assert result.returncode == 0, result.stderr
    assert "CPU_CXX_LAUNCHER" not in calls(tree)[1][3]


def test_make_caches_compiles_but_not_links_or_embedded_helper():
    cmd = ["make", "-nB", "cpu-tests", "CPU_CXX_LAUNCHER=cache-probe"]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    lines = result.stdout.splitlines()
    wrapped = [line for line in lines if line.startswith("cache-probe ")]
    assert any("tests/batch_session_test.cpp" in line for line in wrapped)
    assert any("third_party/xgrammar/" in line for line in wrapped)
    assert all(" -c " in line and "constraint_helper_image.S" not in line for line in wrapped)
    assert any("constraint_helper_image.S" in line for line in lines)


def test_runs_existing_fast_suite_without_a_second_build():
    cmd = ["make", "-nB", "run-fast"]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "cargo build" not in result.stdout and " -c " not in result.stdout
    for text in ("tools/run_cpu_tests.sh", "blocks65536.txt", "-m pytest", "build/crucible"):
        assert text in result.stdout


@pytest.mark.parametrize("target", ["run-fast", "test-cpu"])
def test_pytest_limits_nested_blas_threads_unless_overridden(target):
    env = os.environ.copy()
    env.pop("OPENBLAS_NUM_THREADS", None)
    for threads in ("1", "3"):
        result = subprocess.run(["make", "-n", target], env=env, cwd=ROOT,
                                capture_output=True, text=True, check=True)
        line = next(s for s in result.stdout.splitlines() if "-m pytest" in s and "-n " in s)
        assert f'OPENBLAS_NUM_THREADS="{threads}"' in line
        assert "--dist=worksteal" in line
        env["OPENBLAS_NUM_THREADS"] = "3"


def test_stop_driver_reaches_build_before_unlock(tree):
    (tree / "bin/make").write_text(f"#!{sys.executable}\n" + r'''
import fcntl, os, signal, sys

def stopped(*_):
    with open('queue') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('stopped under lock')
    sys.exit(1)

signal.signal(signal.SIGTERM, stopped)
signal.alarm(5)
os.kill(os.getppid(), signal.SIGTERM)
signal.pause()
''')
    result = run(tree, "cpp", "--lock", "queue")
    assert result.returncode != 0
    assert "stopped under lock" in result.stdout


def test_unusable_cache_falls_back_to_plain_tools(tree):
    for name in ("sccache", "ccache"):
        bad = tree / "bin" / name
        bad.write_text("#!/bin/sh\nexit 2\n")
        bad.chmod(0o755)
    result = run(tree)
    assert result.returncode == 0, result.stderr
    cpp, cli = calls(tree)
    assert "CPU_CXX_LAUNCHER" not in cpp[3]
    assert "RUSTC_WRAPPER" not in cli[3] and "CRUCIBLE_CXX_LAUNCHER" not in cli[3]


def test_shared_target_symlink_is_rejected(tree):
    (tree / "rust/target").symlink_to(tree.parent, target_is_directory=True)
    result = run(tree, "cli")
    assert result.returncode and "target" in result.stderr
    assert not (tree / "calls").exists()

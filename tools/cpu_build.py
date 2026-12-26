#!/usr/bin/env python3
"""Build local CPU checks. Share compiler caches, not Cargo output directories."""
import argparse
from contextlib import nullcontext
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def available(cache, env):
    if not shutil.which(cache, path=env["PATH"]):
        return False
    try:
        probe = subprocess.run([cache, "--version"], env=env, capture_output=True, timeout=5)
        if probe.returncode == 0:
            return True
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Cannot start {cache}: {error}", file=sys.stderr)
    print(f"Skipping unusable {cache}.", file=sys.stderr)
    return False


def build_environment(args):
    env = os.environ.copy()
    # Non-login shells often lack the directory that rustup adds to PATH.
    cargo_home = Path(env.get("CARGO_HOME", Path.home() / ".cargo"))
    env["PATH"] = os.pathsep.join([*os.get_exec_path(env), str(cargo_home / "bin")])
    required = {"cpp": ["make"], "rust": ["cargo"]}.get(args.mode, ["cargo", "make"])
    if "CXX" not in env:
        required.append("g++" if args.mode in ("cpp", "fast") else "c++")
    for tool in required:
        if not shutil.which(tool, path=env["PATH"]):
            raise SystemExit(f"Install {tool} or add it to PATH before you build.")
    if args.mode != "cpp":
        target = ROOT / "rust/target"
        if target.resolve() != target:
            raise SystemExit(f"Use a worktree-local directory, not a symlink: {target}")
        # Cargo can put fingerprints and build-script outputs outside target-dir.
        env.update(CARGO_TARGET_DIR=str(target), CARGO_BUILD_BUILD_DIR=str(target),
                   CARGO_BUILD_JOBS=str(args.jobs))
    caches = set() if args.no_cache else {name for name in ("ccache", "sccache") if available(name, env)}
    if "sccache" in caches:
        env.setdefault("RUSTC_WRAPPER", "sccache")
        env.setdefault("CRUCIBLE_CXX_LAUNCHER", "sccache")
    elif "ccache" in caches:
        env.setdefault("CRUCIBLE_CXX_LAUNCHER", "ccache")
    return env, caches


def cpp_environment(env, caches):
    # Do not double-wrap a compiler command supplied by the caller.
    if "CXX" in env or "CPU_CXX_LAUNCHER" in env:
        return env
    if "ccache" in caches:
        cache, flags = "ccache", "-fdebug-prefix-map=$(CURDIR)=."
    elif "sccache" in caches:
        cache, flags = "sccache", "-fno-working-directory"
    else:
        return env
    return {**env, "CPU_CXX_LAUNCHER": cache, "CXXFLAGS": env.get("CXXFLAGS", "-O2 -g1") + " " + flags}


def interrupt(signum, _frame):
    raise SystemExit(128 + signum)


def run(command, env):
    # A scheduler can signal only the driver. Stop the build before releasing its lock.
    with subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True) as child:
        try:
            status = child.wait()
        except (KeyboardInterrupt, SystemExit):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            raise
    if status:
        raise SystemExit(status if status > 0 else 128 - status)


def build(args, env, caches):
    if args.mode in ("fast", "cpp"):
        run(["make", f"-j{args.jobs}", "cpu-tests"], cpp_environment(env, caches))
    if args.mode in ("fast", "cli"):
        run(["make", "build/crucible"], env)
    if args.mode == "rust":
        run(["cargo", "test", "--manifest-path", "rust/Cargo.toml", "--locked", "--no-run"], env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fast", "cpp", "cli", "rust"), nargs="?", default="fast",
                        help="Build C++ tests and the CLI (fast), either one, or Rust test binaries.")
    parser.add_argument("-j", "--jobs", type=int, default=4)
    parser.add_argument("--no-cache", action="store_true", help="Disable automatic cache selection.")
    parser.add_argument("--lock", type=Path, help="Serialize only compilation and linking on this file.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one build job.")
    env, caches = build_environment(args)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        with args.lock.open("a") if args.lock else nullcontext() as lock:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            build(args, env, caches)
    except OSError as error:
        print(f"CPU build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

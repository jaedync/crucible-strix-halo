#!/usr/bin/env python3
"""Fail-closed domain-aware PR planner for .github/workflows/cpu.yml.

Non-PR events (push to main, merge_group, workflow_dispatch) ALWAYS select the full CI suite.
For pull_request events, this script checks global triggers via .ci/lib/triggers.mjs (DEFAULT_TRIGGERS
plus .ci/full-run.txt), then classifies every changed file into independent CI domains:
  - run_cpp:          cpp-constraint + 8 C++ shards
  - run_rust:         rust-clippy + rust-test + rust-asan
  - run_rust_build:   rust-build (also enabled when Rust runs or parity tests need build/crucible)
  - run_pytest:       'full' (6 pytest shards), 'affected' (targeted affected job), or 'none'
  - run_misc:         misc-and-reference (tools/tests, tools/ngram16, bench/suite, ref)
  - run_affected_cxx: true when affected Python tests invoke a C++ compiler ($CXX / g++)

Any deleted file, quoted path, non-UTF-8 path, git error, trigger match, or unclassified path
fails closed to full CI.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import functools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CI_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(CI_DIR))
import select_py  # noqa: E402

DOC_TOP_FILES = frozenset({
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "LICENSE",
    "NOTICE",
})

# Core doc/hygiene checks run for any docs-only PR so affected_tests is never empty.
CORE_DOC_TESTS = (
    "tests/test_hygiene_ci.py",
    "tests/test_readme_results.py",
    "tests/test_runtime_readme_claims.py",
    "tests/test_linux_onboarding.py",
    "tests/test_bench_freshness.py",
)

# Paths under tools/ or tests/ invoked via subprocess or shared across many Python tests.
SUBPROCESS_OR_SHARED_PY_PATTERNS = (
    "crucible",
    "tools/crucible_cli/*",
    "tools/crucible_cli/**",
    "tools/release_*.py",
    "tools/fetch_qwen4_mtp_bf16.py",
    "tools/lease_runner.py",
    "tools/devsplit*",
    "tools/*.sh",
    "tools/*.tsv",
    "tools/ci/*",
    "tools/readme/*",
    "tools/repro/*",
    "tests/*fakes*.py",
    "tests/fake_*.py",
)

RUST_PARITY_TESTS = frozenset({
    "tests/test_api_key_command.py",
    "tests/test_cli_policy_unification.py",
    "tests/test_crucible_cli.py",
})
RUST_PARITY_EXTRA_PATHS = frozenset({"crucible"}) | RUST_PARITY_TESTS
LIVE_CRUCIBLE_BIN_PATHS = frozenset({
    "build/crucible",
    "rust/target/debug/crucible",
    "rust/target/release/crucible",
})

CPP_TEST_SUFFIXES = (".cpp", ".cc", ".c", ".h", ".hpp", ".hip", ".cuh", ".inc")

RUST_INCLUDE_RE = re.compile(
    r'include_(?:str|bytes)!\(\s*(?:concat!\(\s*env!\("CARGO_MANIFEST_DIR"\)\s*,\s*)?"([^"]+)"'
)
RUST_REPO_JOIN_RE = re.compile(r'(?:repo|repo_root)\(\)\.join\(\s*"([^"]+)"\s*\)')
RUST_MANIFEST_JOIN_RE = re.compile(r'env!\("CARGO_MANIFEST_DIR"\)[^;\n]*\.join\(\s*"([^"]+)"\s*\)')
PY_CXX_RE = re.compile(r'os\.environ\.get\(\s*["\']CXX["\']|-std=c\+\+20')


def full_plan(reason: str) -> dict:
    return {
        "mode": "full",
        "run_cpp": True,
        "run_rust": True,
        "run_rust_build": True,
        "run_pytest": "full",
        "run_misc": True,
        "run_affected_cxx": False,
        "affected_tests": [],
        "reason": reason,
    }


def _match_any(rel: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        if pat.endswith("/**"):
            prefix = pat[:-3]
            if rel == prefix or rel.startswith(prefix + "/"):
                return True
        elif fnmatch.fnmatch(rel, pat):
            return True
    return False


def check_global_triggers(root: Path, entries: list[dict[str, str]]) -> tuple[bool, str]:
    """Use .ci/lib/triggers.mjs directly so trigger semantics have one source of truth."""
    triggers_file = root / ".ci/full-run.txt"
    script = (
        'import { readFileSync } from "node:fs";'
        'import { DEFAULT_TRIGGERS, decide, parseTriggerFile } from "./.ci/lib/triggers.mjs";'
        'const payload = JSON.parse(readFileSync(0, "utf8"));'
        'const parsed = parseTriggerFile(readFileSync(payload.triggers, "utf8"));'
        'const globs = [...(parsed.defaults ? DEFAULT_TRIGGERS : []), ...parsed.globs];'
        'console.log(JSON.stringify(decide(payload.entries, globs)));'
    )
    payload = json.dumps({"triggers": str(triggers_file), "entries": entries})
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=payload,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return True, f"triggers check failed: {res.stderr.strip()}"
    decision = json.loads(res.stdout)
    if decision.get("mode") != "affected":
        reasons = decision.get("reasons") or []
        summary = ", ".join(f"{r.get('file')} ({r.get('glob')})" for r in reasons[:5])
        return True, f"global trigger: {summary}"
    return False, ""


def git_changed_entries(root: Path, base: str) -> list[dict[str, str]] | None:
    res = subprocess.run(
        ["git", "-C", str(root), "-c", "core.quotePath=false",
         "diff", "-z", "--name-status", "--no-renames", "--end-of-options", f"{base}...HEAD"],
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    try:
        fields = [f.decode("utf-8") for f in res.stdout.split(b"\0") if f]
    except UnicodeDecodeError:
        return None
    entries = []
    for i in range(0, len(fields) - 1, 2):
        entries.append({"status": fields[i], "path": fields[i + 1]})
    return entries


@functools.lru_cache(maxsize=4)
def _cached_reverse_graph(root: Path) -> tuple[set[str], dict[str, set[str]]]:
    return select_py.build_reverse_graph(root)


@functools.lru_cache(maxsize=4)
def rust_external_file_refs(root: Path) -> frozenset[str]:
    """Return repo-relative paths outside rust/ referenced by rust/ via include_str!/include_bytes!/repo join."""
    rust_dir = root / "rust"
    if not rust_dir.is_dir():
        return frozenset()
    resolved_root = root.resolve()
    refs = set()
    for rs in sorted(rust_dir.rglob("*.rs")):
        text = rs.read_text(encoding="utf-8", errors="replace")
        crate_dir = rs
        while crate_dir != root and not (crate_dir / "Cargo.toml").is_file():
            crate_dir = crate_dir.parent
        for m in RUST_INCLUDE_RE.finditer(text):
            raw = m.group(1)
            target = (crate_dir / raw.lstrip("/")).resolve() if raw.startswith("/") else (rs.parent / raw).resolve()
            try:
                rel = target.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            if not rel.startswith("rust/"):
                refs.add(rel)
        for m in RUST_REPO_JOIN_RE.finditer(text):
            target = (resolved_root / m.group(1)).resolve()
            try:
                rel = target.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            if not rel.startswith("rust/"):
                refs.add(rel)
        for m in RUST_MANIFEST_JOIN_RE.finditer(text):
            target = (crate_dir / m.group(1)).resolve()
            try:
                rel = target.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            if not rel.startswith("rust/"):
                refs.add(rel)
    return frozenset(refs)


def _references_live_crucible_binary(path: Path) -> bool:
    """Return True when a test module constructs ROOT / 'build/crucible' (or rust/target crucible)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if (
                isinstance(node.left, ast.Name)
                and node.left.id == "ROOT"
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, str)
                and node.right.value in LIVE_CRUCIBLE_BIN_PATHS
            ):
                return True
            if (
                isinstance(node.left, ast.BinOp)
                and isinstance(node.left.op, ast.Div)
                and isinstance(node.left.left, ast.Name)
                and node.left.left.id == "ROOT"
                and isinstance(node.left.right, ast.Constant)
                and node.left.right.value == "build"
                and isinstance(node.right, ast.Constant)
                and node.right.value == "crucible"
            ):
                return True
    return False


@functools.lru_cache(maxsize=4)
def rust_parity_tests(root: Path) -> frozenset[str]:
    """Return every Python test under tests/ that executes the compiled build/crucible binary."""
    tests = set(RUST_PARITY_TESTS)
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for path in sorted(tests_dir.rglob("test_*.py")):
            if "__pycache__" in path.parts:
                continue
            if _references_live_crucible_binary(path):
                tests.add(path.relative_to(root).as_posix())
    return frozenset(tests)


def _needs_cxx_compiler(root: Path, test_files: set[str]) -> bool:
    for rel in test_files:
        p = root / rel
        if p.is_file() and PY_CXX_RE.search(p.read_text(encoding="utf-8", errors="replace")):
            return True
    return False


def _is_doc_path(rel: str) -> bool:
    return rel in DOC_TOP_FILES or rel.startswith("docs/")


def _is_cpp_test_or_bench_path(rel: str) -> bool:
    if not rel.endswith(CPP_TEST_SUFFIXES):
        return False
    return rel.startswith("tests/") or rel.startswith("bench/")


def plan_pr(root: Path, event: str, entries: list[dict[str, str]] | None) -> dict:
    if event != "pull_request":
        return full_plan(f"event={event}")
    if entries is None:
        return full_plan("git diff failed or non-UTF-8 path")
    if not entries:
        return full_plan("no changed files")

    is_full, trigger_reason = check_global_triggers(root, entries)
    if is_full:
        return full_plan(trigger_reason)

    changed_paths = [e["path"] for e in entries]
    rust_refs = rust_external_file_refs(root)
    parity_tests = rust_parity_tests(root)
    parity_extra_paths = RUST_PARITY_EXTRA_PATHS | parity_tests
    graph_cache: list[tuple[set[str], dict[str, set[str]]]] = []

    def get_graph() -> tuple[set[str], dict[str, set[str]]]:
        if not graph_cache:
            graph_cache.append(_cached_reverse_graph(root))
        return graph_cache[0]

    run_cpp = False
    run_rust = False
    run_rust_build = False
    run_misc = False
    pytest_mode = "none"  # "none" < "affected" < "full"
    affected_tests: set[str] = set()
    reasons: list[str] = []

    def add_pytest_full(why: str) -> None:
        nonlocal pytest_mode
        pytest_mode = "full"
        reasons.append(why)

    def add_affected(tests: set[str], why: str) -> None:
        nonlocal pytest_mode
        if tests:
            affected_tests.update(tests)
            if pytest_mode == "none":
                pytest_mode = "affected"
        reasons.append(why)

    def reaches_rust_parity(rel: str) -> bool:
        if rel in parity_extra_paths:
            return True
        if not rel.endswith(".py"):
            return False
        known, rev = get_graph()
        if rel not in known:
            return False
        return bool(parity_tests & select_py.reachable_tests_from((rel,), rev))

    for rel in changed_paths:
        if rel in rust_refs:
            run_rust = True
            run_rust_build = True
            reasons.append(f"rust-ref:{rel}")

        if rel == "install.sh":
            _, rev_graph = get_graph()
            inst_tests = {t for t in select_py.tests_referencing_tokens(root, ("install.sh",), rev_graph, scan_dirs=("tests",))
                          if t.startswith("tests/")}
            if not inst_tests:
                return full_plan("no tests found for install.sh")
            add_affected(inst_tests, "installer:install.sh")
            continue

        if _is_doc_path(rel):
            _, rev_graph = get_graph()
            tokens = (rel, Path(rel).name)
            doc_tests = {t for t in select_py.tests_referencing_tokens(root, tokens, rev_graph, scan_dirs=("tests",))
                         if t.startswith("tests/")}
            for core in CORE_DOC_TESTS:
                if (root / core).is_file():
                    doc_tests.add(core)
            add_affected(doc_tests, f"docs:{rel}")
            continue

        if rel.startswith("rust/"):
            run_rust = True
            run_rust_build = True
            add_pytest_full(f"rust:{rel}")
            continue

        if _is_cpp_test_or_bench_path(rel):
            run_cpp = True
            add_pytest_full(f"cpp-test:{rel}")
            if rel.startswith("bench/"):
                run_misc = True
            continue

        if reaches_rust_parity(rel):
            run_rust_build = True

        if _match_any(rel, SUBPROCESS_OR_SHARED_PY_PATTERNS):
            add_pytest_full(f"cli-or-tool:{rel}")
            if rel.startswith("tools/") and not rel.startswith("tools/crucible_cli/"):
                run_misc = True
            continue

        if rel.startswith("ref/") or rel.startswith("bench/suite/"):
            run_misc = True
            known_py, rev_graph = get_graph()
            if rel.endswith(".py") and rel in known_py:
                mode, reached, why = select_py.select_tests_with_graph(
                    root, [rel], known_py, rev_graph, include_token_refs=True
                )
                if mode == "affected":
                    py_tests = {t for t in reached if t.startswith("tests/")}
                    add_affected(py_tests, f"ref-or-bench:{rel}")
                elif "syntax error" in why or "dynamic import" in why:
                    return full_plan(why)
                else:
                    add_pytest_full(f"ref-or-bench:{rel}")
            else:
                # Non-.py fixtures under bench/suite/ or ref/ (e.g. bench/suite/kl/manifest.json,
                # code-1024.ids) may be read by tests/ Python tests via constructed paths.
                add_pytest_full(f"ref-or-bench-fixture:{rel}")
            continue

        if rel.endswith(".py"):
            known_py, rev_graph = get_graph()
            if rel in known_py:
                mode, reached, why = select_py.select_tests_with_graph(
                    root, [rel], known_py, rev_graph, include_token_refs=True
                )
                if mode != "affected":
                    if "syntax error" in why or "dynamic import" in why:
                        return full_plan(why)
                    add_pytest_full(f"unreferenced-py:{rel}")
                    if rel.startswith("tools/"):
                        run_misc = True
                    continue
                py_tests = {t for t in reached if t.startswith("tests/")}
                misc_tests = {t for t in reached if not t.startswith("tests/")}
                if parity_tests & py_tests:
                    run_rust_build = True
                if py_tests:
                    add_affected(py_tests, f"py:{rel}")
                if misc_tests:
                    run_misc = True
                    reasons.append(f"misc-py:{rel}")
                continue

        # Unknown or unclassified path: fail closed to full CI.
        return full_plan(f"unclassified path: {rel}")

    if run_rust:
        run_rust_build = True

    # Never allow an empty plan where nothing runs.
    if not (run_cpp or run_rust or run_rust_build or run_misc or pytest_mode != "none"):
        return full_plan("no domain selected")

    if pytest_mode == "affected" and not affected_tests:
        return full_plan("affected pytest mode with empty test list")

    is_all = run_cpp and run_rust and run_rust_build and run_misc and pytest_mode == "full"
    run_affected_cxx = (pytest_mode == "affected") and _needs_cxx_compiler(root, affected_tests)
    return {
        "mode": "full" if is_all else "scoped",
        "run_cpp": run_cpp,
        "run_rust": run_rust,
        "run_rust_build": run_rust_build,
        "run_pytest": pytest_mode,
        "run_misc": run_misc,
        "run_affected_cxx": run_affected_cxx,
        "affected_tests": sorted(affected_tests) if pytest_mode == "affected" else [],
        "reason": "; ".join(reasons[:8]),
    }


def write_github_output(plan: dict, path: str) -> None:
    lines = [
        f"mode={plan['mode']}",
        f"run_cpp={'true' if plan['run_cpp'] else 'false'}",
        f"run_rust={'true' if plan['run_rust'] else 'false'}",
        f"run_rust_build={'true' if plan['run_rust_build'] else 'false'}",
        f"run_pytest={plan['run_pytest']}",
        f"run_misc={'true' if plan['run_misc'] else 'false'}",
        f"run_affected_cxx={'true' if plan['run_affected_cxx'] else 'false'}",
        f"affected_tests={json.dumps(plan['affected_tests'])}",
    ]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", "pull_request"))
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--changed", nargs="*", default=None)
    ap.add_argument("--deleted", nargs="*", default=None)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--github-output", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.changed is not None or args.deleted is not None:
        entries = [{"status": "M", "path": p} for p in (args.changed or ())]
        entries.extend({"status": "D", "path": p} for p in (args.deleted or ()))
    elif args.event != "pull_request":
        entries = []
    else:
        entries = git_changed_entries(args.root, args.base)

    plan = plan_pr(args.root, args.event, entries)
    print(
        f"plan_pr: mode={plan['mode']} cpp={plan['run_cpp']} rust={plan['run_rust']} "
        f"rust_build={plan['run_rust_build']} pytest={plan['run_pytest']}({len(plan['affected_tests'])}) "
        f"misc={plan['run_misc']} affected_cxx={plan['run_affected_cxx']} ({plan['reason']})",
        file=sys.stderr,
    )
    if args.github_output:
        out = os.environ.get("GITHUB_OUTPUT")
        if not out:
            print("plan_pr: --github-output needs GITHUB_OUTPUT", file=sys.stderr)
            return 2
        write_github_output(plan, out)
    if args.json:
        print(json.dumps(plan, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

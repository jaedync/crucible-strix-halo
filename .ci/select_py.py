#!/usr/bin/env python3
"""Static AST import-graph selector for pure-Python PR diffs.

Reads changed files against --base (or --changed FILE...), walks Python imports across tests/, tools/,
ref/, and bench/suite/, and prints the exact pytest test files reachable from the changed Python modules.
Fails closed by printing FULL when any changed file is outside the Python graph, has no reachable tests,
or cannot be parsed safely.
"""
import argparse
import ast
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("tests", "tools", "ref", "bench/suite")
TEST_ROOTS = ("tests", "tools/tests", "tools/bf16", "tools/ngram16", "ref", "bench/suite")


def is_test_file(rel):
    p = Path(rel)
    if p.suffix != ".py":
        return False
    name = p.name
    if not name.startswith("test_"):
        return False
    return any(rel == d or rel.startswith(d + "/") for d in TEST_ROOTS)


def module_name_for(rel):
    p = Path(rel)
    if p.suffix != ".py":
        return None
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def discover_python_files(root):
    files = []
    for sub in SCAN_DIRS:
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            files.append(p.relative_to(root).as_posix())
    return files


def resolve_relative(cur_mod, level, target_mod, is_pkg):
    parts = cur_mod.split(".") if cur_mod else []
    base = parts if is_pkg else parts[:-1]
    up = level - 1
    if up > len(base):
        return None
    prefix = base[:len(base) - up] if up else base
    if target_mod:
        return ".".join([*prefix, target_mod]) if prefix else target_mod
    return ".".join(prefix)


def extract_imports(path, rel):
    """Return (imported_module_candidates, has_dynamic_import)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=rel)
    cur_mod = module_name_for(rel) or ""
    is_pkg = Path(rel).name == "__init__.py"
    imports = set()
    dynamic = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                base = resolve_relative(cur_mod, node.level, node.module, is_pkg)
                if base:
                    imports.add(base)
                    for alias in node.names:
                        if alias.name != "*":
                            imports.add(f"{base}.{alias.name}")
            elif node.module:
                imports.add(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        imports.add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    imports.add(node.args[0].value)
                else:
                    dynamic = True
    return imports, dynamic


def build_reverse_graph(root):
    files = discover_python_files(root)
    mod_to_file = {}
    short_to_files = defaultdict(set)
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    for rel in files:
        mod = module_name_for(rel)
        if mod:
            mod_to_file[mod] = rel
            parts = mod.split(".")
            if len(parts) >= 2 and parts[0] in ("tests", "tools"):
                short = ".".join(parts[1:])
                if parts[1] not in stdlib:
                    short_to_files[short].add(rel)

    rev = defaultdict(set)
    for rel in files:
        try:
            imports, _ = extract_imports(root / rel, rel)
        except SyntaxError:
            continue
        for imp in imports:
            candidates = set()
            cur = imp
            while cur:
                if cur in mod_to_file:
                    candidates.add(mod_to_file[cur])
                if cur in short_to_files:
                    candidates.update(short_to_files[cur])
                if "." not in cur:
                    break
                cur = cur.rsplit(".", 1)[0]
            for target in candidates:
                if target != rel:
                    rev[target].add(rel)
    return set(files), rev


def reachable_tests_from(seeds, rev):
    """Walk reverse import edges from SEEDS and return all reachable test files."""
    reached = set()
    seen = set(seeds)
    q = deque(seeds)
    while q:
        cur = q.popleft()
        if is_test_file(cur):
            reached.add(cur)
        for dep in rev.get(cur, ()):
            if dep not in seen:
                seen.add(dep)
                q.append(dep)
    return reached


def tests_referencing_tokens(root, tokens, rev, *, scan_dirs=SCAN_DIRS):
    """Find all test files referencing any token directly or through an imported helper."""
    seeds = set()
    for sub in scan_dirs:
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            text = p.read_text(encoding="utf-8", errors="replace")
            if any(tok in text for tok in tokens):
                seeds.add(rel)
    return reachable_tests_from(seeds, rev)


def select_tests_with_graph(root, changed, known, rev, *, include_token_refs=False):
    """Return (mode, tests_list, reason) using a prebuilt (known, rev) graph.

    When include_token_refs is True, also union tests referencing a changed path or its filename
    so importlib.util.spec_from_file_location and subprocess-invoked tools reach their tests.
    """
    if not changed:
        return "full", [], "no changed files"
    for rel in changed:
        if not rel.endswith(".py") or rel not in known:
            return "full", [], f"changed file outside Python graph: {rel}"
        try:
            _, dynamic = extract_imports(root / rel, rel)
        except SyntaxError:
            return "full", [], f"syntax error while parsing {rel}"
        if dynamic:
            return "full", [], f"dynamic import in {rel}"

    selected = set()
    for start in changed:
        reached_tests = reachable_tests_from((start,), rev)
        if include_token_refs:
            reached_tests.update(tests_referencing_tokens(root, (start, Path(start).name), rev))
        if not reached_tests:
            return "full", [], f"no test files import {start}"
        selected.update(reached_tests)
    return "affected", sorted(selected), ""


def select_tests(root, changed):
    """Return (mode, tests_list, reason). mode is 'full' or 'affected'."""
    if not changed:
        return "full", [], "no changed files"
    known, rev = build_reverse_graph(root)
    return select_tests_with_graph(root, changed, known, rev, include_token_refs=False)


def git_changed(root, base):
    res = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", f"{base}...HEAD"],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        return None
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--changed", nargs="*", default=None)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    changed = args.changed if args.changed is not None else git_changed(args.root, args.base)
    if changed is None:
        print("FULL")
        print("select_py: git diff failed; falling back to full suite", file=sys.stderr)
        return 0
    mode, tests, reason = select_tests(args.root, changed)
    if mode != "affected":
        print("FULL")
        print(f"select_py: full suite ({reason})", file=sys.stderr)
        return 0
    for t in tests:
        print(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())

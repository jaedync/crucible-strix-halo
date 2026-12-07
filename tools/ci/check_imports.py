#!/usr/bin/env python3
"""Verify every Python file compiles cleanly and has no broken internal repository imports.

Checks every tracked Python file (and Python-shebang script) in the repository:
1. Parses each file with ast.parse (syntax check).
2. Verifies non-optional imports rooted in repository packages (`server`, `tools`, `tests`, `bench`,
   `ref`, `training`) resolve to an existing tracked module or package in this repository.

Usage:
    python3 tools/ci/check_imports.py [--root DIR]
"""

from __future__ import annotations

import argparse
import ast
import posixpath
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_PACKAGES = frozenset({"server", "tools", "tests", "bench", "ref", "training"})
OPTIONAL_ERRORS = frozenset({"ImportError", "ModuleNotFoundError"})
TRY_NODES = tuple(t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None)


def tracked_files(root: Path) -> list[str]:
    proc = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=False)
    if proc.returncode == 0 and proc.stdout:
        return sorted(p for p in proc.stdout.decode("utf-8", "surrogateescape").split("\x00") if p)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)


def is_python(path: str, data: bytes) -> bool:
    if path.endswith(".py"):
        return True
    first = data.split(b"\n", 1)[0]
    return first.startswith(b"#!") and b"python" in first


def guarded_spans(tree: ast.AST) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, TRY_NODES):
            for handler in node.handlers:
                kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
                if any(isinstance(k, ast.Name) and k.id in OPTIONAL_ERRORS for k in kinds):
                    spans.append((node.body[0].lineno, node.body[-1].end_lineno or node.body[-1].lineno))
                    break
        elif isinstance(node, ast.If):
            test = node.test
            if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            ):
                spans.append((node.body[0].lineno, node.body[-1].end_lineno or node.body[-1].lineno))
    return spans


def resolves(parts: tuple[str, ...], bases: tuple[str, ...], files: set[str], dirs: set[str]) -> bool:
    for base in bases:
        stem = posixpath.normpath(posixpath.join(base, *parts)) if base else posixpath.normpath("/".join(parts))
        if stem.startswith(".."):
            continue
        if f"{stem}.py" in files or f"{stem}/__init__.py" in files or stem in dirs:
            return True
    return False


def check_imports(root: Path) -> tuple[list[dict], list[dict]]:
    all_files = tracked_files(root)
    file_set = set(all_files)
    dir_set: set[str] = set()
    for p in all_files:
        if p.endswith(".py"):
            parts = p.split("/")
            dir_set.update("/".join(parts[:i]) for i in range(1, len(parts)))

    syntax_errors: list[dict] = []
    missing_imports: list[dict] = []

    for rel in all_files:
        if rel.startswith("third_party/"):
            continue
        fp = root / rel
        if not fp.is_file():
            continue
        data = fp.read_bytes()
        if not is_python(rel, data):
            continue
        try:
            tree = ast.parse(data, rel)
        except (SyntaxError, ValueError) as exc:
            syntax_errors.append({"path": rel, "line": getattr(exc, "lineno", 0) or 0, "error": str(exc)})
            continue

        spans = guarded_spans(tree)
        here = posixpath.dirname(rel)
        here_parts = here.split("/") if here else []
        above = tuple("/".join(here_parts[:i]) for i in range(len(here_parts), -1, -1))
        abs_bases = tuple(dict.fromkeys((*above, "", "tools")))

        def is_optional(line: int) -> bool:
            return any(a <= line <= b for a, b in spans)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if is_optional(node.lineno):
                    continue
                for alias in node.names:
                    parts = tuple(alias.name.split("."))
                    if parts[0] in REPO_PACKAGES and not resolves(parts, abs_bases, file_set, dir_set):
                        missing_imports.append({"path": rel, "line": node.lineno, "module": alias.name})
            elif isinstance(node, ast.ImportFrom):
                if is_optional(node.lineno):
                    continue
                parts = tuple(node.module.split(".")) if node.module else ()
                if node.level == 0:
                    if not parts or parts[0] not in REPO_PACKAGES:
                        continue
                    if not resolves(parts, abs_bases, file_set, dir_set):
                        missing_imports.append({"path": rel, "line": node.lineno, "module": node.module})
                else:
                    base = posixpath.normpath(posixpath.join(here, *[".."] * (node.level - 1))) if here else ""
                    if base == ".":
                        base = ""
                    if base.startswith(".."):
                        continue
                    if parts and not resolves(parts, (base,), file_set, dir_set):
                        missing_imports.append({"path": rel, "line": node.lineno, "module": "." * node.level + (node.module or "")})
                    elif not parts:
                        init_file = posixpath.join(base, "__init__.py") if base else "__init__.py"
                        if init_file not in file_set:
                            for alias in node.names:
                                if alias.name != "*" and not resolves((alias.name,), (base,), file_set, dir_set):
                                    missing_imports.append({"path": rel, "line": node.lineno, "module": "." * node.level + alias.name})
    return syntax_errors, missing_imports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root directory")
    args = parser.parse_args(argv)
    syntax_errors, missing_imports = check_imports(args.root.resolve())
    if syntax_errors or missing_imports:
        print(f"IMPORTS FAIL ({len(syntax_errors)} syntax, {len(missing_imports)} missing):")
        for item in syntax_errors:
            print(f"  SYNTAX {item['path']}:{item['line']}: {item['error']}")
        for item in missing_imports:
            print(f"  IMPORT {item['path']}:{item['line']}: missing {item['module']}")
        return 1
    print("IMPORTS PASS (0 syntax errors, 0 missing repo imports)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

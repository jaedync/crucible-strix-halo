#!/usr/bin/env python3
"""Verify all relative markdown links and HTML image targets resolve inside the repository.

Usage:
    python3 tools/ci/check_links.py [--root DIR]
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

LINK_PATTERN = re.compile(r"\[([^\]\n]*)\]\(([^)\s]+)\)")
HTML_IMAGE_PATTERN = re.compile(r'\b(src|srcset)="([^"\s]+)"')
FENCE_PATTERN = re.compile(r"^\s*(```|~~~)")
LINK_TARGET = re.compile(
    r"^[A-Za-z0-9._/-]+\."
    r"(md|json|toml|txt|py|sh|cpp|h|hip|cc|hh|mjs|ini|cfg|env|jinja|tsv|log|gz|bin)$"
)
IMAGE_TARGET = re.compile(r"^[A-Za-z0-9._/-]+\.(png|jpg|jpeg|gif|svg|webp)$")


def tracked_files(root: Path) -> list[str]:
    proc = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=False)
    if proc.returncode == 0 and proc.stdout:
        return sorted(p for p in proc.stdout.decode("utf-8", "surrogateescape").split("\x00") if p)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)


def resolve_link(source: str, target: str) -> str:
    clean = target.split("#")[0].strip()
    if not clean or "://" in clean or clean.startswith(("mailto:", "/", "#")):
        return ""
    return os.path.normpath(os.path.join(os.path.dirname(source), clean)).replace(os.sep, "/")


def check_links(root: Path) -> list[dict]:
    files = tracked_files(root)
    kept = set(files)
    dirs: set[str] = set()
    for name in files:
        parts = Path(name).parts[:-1]
        for i in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:i]))
    broken: list[dict] = []
    for name in files:
        if not name.endswith(".md"):
            continue
        text = (root / name).read_text(encoding="utf-8", errors="replace")
        fenced = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if FENCE_PATTERN.match(line):
                fenced = not fenced
                continue
            if fenced:
                continue
            matches = [*LINK_PATTERN.finditer(line), *HTML_IMAGE_PATTERN.finditer(line)]
            for match in sorted(matches, key=lambda m: m.start()):
                target = match.group(2)
                clean = target.split("#")[0].strip()
                if not (LINK_TARGET.match(clean) or IMAGE_TARGET.match(clean)):
                    continue
                resolved = resolve_link(name, target)
                if not resolved:
                    continue
                if resolved not in kept and resolved not in dirs:
                    broken.append({"path": name, "line": lineno, "link": target, "resolved": resolved})
    return broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root directory")
    args = parser.parse_args(argv)
    broken = check_links(args.root.resolve())
    if broken:
        print(f"LINKS FAIL ({len(broken)} broken):")
        for item in broken:
            print(f"  {item['path']}:{item['line']} -> {item['link']} (resolved {item['resolved']})")
        return 1
    print("LINKS PASS (0 broken links)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

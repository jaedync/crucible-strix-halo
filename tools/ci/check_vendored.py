#!/usr/bin/env python3
"""Verify pinned vendored upstream files and Apache-2.0 LICENSE integrity.

Verifies:
1. Every pinned file in tools/ci/vendored_pins.json hashes to both its pinned SHA-256 and the exact git
   blob ID in the hashed upstream tree chain.
2. LICENSE exists and matches the pinned Apache-2.0 SHA-256.

Usage:
    python3 tools/ci/check_vendored.py [--root DIR] [--pins FILE]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_PINS = HERE / "vendored_pins.json"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"

VENDOR_TREE = "third_party/"
_GIT_ID = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_VENDOR_ROOT = re.compile(r"third_party/[a-z0-9][a-z0-9_-]{0,63}\Z")
_VENDOR_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+-]{0,127}\Z")
_TREE_KIND = {"40000": "tree", "100644": "blob", "100755": "blob", "120000": "link", "160000": "commit"}
FIELDS = ("name", "upstream", "version", "revision", "root", "files")


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@dataclass(frozen=True)
class Pins:
    files: dict[str, tuple[str, str]] = field(default_factory=dict)
    problems: tuple[str, ...] = ()

    def verified(self, rel: str, data: bytes) -> bool:
        entry = self.files.get(rel) if rel.startswith(VENDOR_TREE) else None
        if entry is None:
            return False
        return hashlib.sha256(data).hexdigest() == entry[0] and blob_id(data) == entry[1]


def _trees(doc: dict, problems: list[str]) -> dict[str, dict[str, tuple[str, str]]]:
    trees: dict[str, dict[str, tuple[str, str]]] = {}
    for tree, rows in doc["trees"].items():
        if not _GIT_ID.match(tree) or not isinstance(rows, list):
            problems.append(f"tree {tree[:12]!r} is not a git id with a list of entries")
            continue
        body, entries = bytearray(), {}
        for row in rows:
            if not (
                isinstance(row, list)
                and len(row) == 3
                and all(isinstance(item, str) for item in row)
                and row[0] in _TREE_KIND
                and row[1]
                and not set(row[1]) & {"/", "\0"}
                and _GIT_ID.match(row[2])
                and row[1] not in entries
            ):
                problems.append(f"tree {tree[:12]} has an invalid entry")
                break
            body += row[0].encode() + b" " + row[1].encode("utf-8", "surrogateescape") + b"\0" + bytes.fromhex(row[2])
            entries[row[1]] = (row[0], row[2])
        else:
            if hashlib.sha1(b"tree %d\0" % len(body) + bytes(body)).hexdigest() != tree:
                problems.append(f"tree {tree[:12]} does not hash to its id")
            else:
                trees[tree] = entries
    return trees


def rows(doc: object) -> tuple[dict[str, tuple[str, str]], list[str]]:
    if not isinstance(doc, dict):
        return {}, ["the registry is not an object"]
    problems: list[str] = []
    if doc.get("schema") != 1:
        problems.append(f"schema is {doc.get('schema')!r}, not 1")
    if set(doc) != {"schema", "projects", "commits", "trees"}:
        return {}, problems + ["the keys are not schema, projects, commits and trees"]
    commits, projects = doc["commits"], doc["projects"]
    if not isinstance(commits, dict) or not isinstance(doc["trees"], dict) or not isinstance(projects, list):
        return {}, problems + ["commits and trees are not objects, or projects is not a list"]
    if not all(_GIT_ID.match(c) and isinstance(t, str) and _GIT_ID.match(t) for c, t in commits.items()):
        return {}, problems + ["commits is not a map of git ids to root tree ids"]
    trees = _trees(doc, problems)
    used_trees: set[str] = set()
    used_commits: set[str] = set()
    files: dict[str, tuple[str, str]] = {}
    roots: set[str] = set()
    for number, project in enumerate(projects):
        where = f"project {number}"
        if not isinstance(project, dict) or set(project) != set(FIELDS):
            problems.append(f"{where} does not have exactly the fields {', '.join(FIELDS)}")
            continue
        if not all(isinstance(project[key], str) and project[key] for key in FIELDS[:5]):
            problems.append(f"{where} has a field that is not a string")
            continue
        root, revision, pins = project["root"], project["revision"], project["files"]
        if not _VENDOR_ROOT.match(root) or root in roots:
            problems.append(f"{where}: invalid root {root!r}")
            continue
        roots.add(root)
        if revision not in commits:
            problems.append(f"{where}: revision not in commits")
            continue
        used_commits.add(revision)
        if not isinstance(pins, list) or not pins:
            problems.append(f"{where}: files is not a non-empty list")
            continue
        paths = [row.get("path") if isinstance(row, dict) else None for row in pins]
        if not all(isinstance(path, str) for path in paths) or paths != sorted(set(paths)):
            problems.append(f"{where}: file paths must be sorted unique strings")
            continue
        for row in pins:
            path = row["path"]
            if set(row) != {"path", "sha256"} or not isinstance(row["sha256"], str) or not _HEX64.match(row["sha256"]):
                problems.append(f"{where}: invalid pin entry for {path!r}")
                continue
            parts = path.split("/")
            if not all(_VENDOR_PART.match(part) for part in parts):
                problems.append(f"{where}: {path!r} is not a plain relative path")
                continue
            tree, blob = commits[revision], None
            for i, part in enumerate(parts):
                if tree not in trees:
                    break
                used_trees.add(tree)
                mode, oid = trees[tree].get(part, (None, None))
                kind = _TREE_KIND.get(mode or "")
                if i == len(parts) - 1:
                    blob = oid if kind == "blob" else None
                elif kind == "tree":
                    tree = oid
                elif kind == "commit" and oid in commits:
                    used_commits.add(oid)
                    tree = commits[oid]
                else:
                    break
            if blob is None:
                problems.append(f"{where}: upstream {revision[:12]} holds no file {path!r} in registry trees")
                continue
            files[f"{root}/{path}"] = (row["sha256"], blob)
    if (spare := set(trees) - used_trees) or (spare := set(commits) - used_commits):
        problems.append(f"{len(spare)} unused trees or commits in registry")
    folded = collections.Counter(path.casefold() for path in files)
    if any(count > 1 for count in folded.values()):
        problems.append("two pinned paths differ only in case")
    return (files, []) if not problems else ({}, problems)


def load(raw: bytes | None) -> Pins:
    if raw is None:
        return Pins()
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        return Pins({}, (f"cannot read registry ({type(exc).__name__})",))
    files, problems = rows(doc)
    return Pins(files, tuple(problems))


def check_repo(root: Path, pins_path: Path = DEFAULT_PINS) -> list[str]:
    problems: list[str] = []
    license_file = root / "LICENSE"
    if not license_file.is_file():
        problems.append("LICENSE is missing")
    else:
        data = license_file.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != LICENSE_SHA256:
            problems.append(f"LICENSE sha256 {digest} differs from pinned Apache-2.0 {LICENSE_SHA256}")
        text = data.decode("utf-8", errors="replace")
        for phrase in ("Apache License", "Version 2.0, January 2004", "END OF TERMS AND CONDITIONS"):
            if phrase not in text:
                problems.append(f"LICENSE is missing {phrase!r}")

    if not pins_path.is_file():
        problems.append(f"vendored pin registry missing: {pins_path}")
        return problems
    pins = load(pins_path.read_bytes())
    problems.extend(pins.problems)
    for rel in sorted(pins.files):
        fp = root / rel
        if not fp.is_file():
            problems.append(f"pinned vendored file missing: {rel}")
        elif not pins.verified(rel, fp.read_bytes()):
            problems.append(f"pinned vendored file hash mismatch: {rel}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root directory")
    parser.add_argument("--pins", type=Path, default=DEFAULT_PINS, help="vendored pins JSON file")
    args = parser.parse_args(argv)
    problems = check_repo(args.root.resolve(), args.pins)
    if problems:
        print(f"VENDORED FAIL ({len(problems)} problems):")
        for line in problems:
            print(f"  {line}")
        return 1
    pins = load(args.pins.read_bytes())
    print(f"VENDORED PASS (LICENSE ok, {len(pins.files)} pinned upstream files verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

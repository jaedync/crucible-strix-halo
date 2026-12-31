#!/usr/bin/env python3
"""Public-first repository hygiene scanner: structural leak checks, path denylist, and ancestry guard.

Enforces repository hygiene directly in the public repo without storing private hostnames or secrets:
1. Generic structural leak checks across tracked text files (personal home paths, RFC 1918 / RFC 6598
   private IPv4 addresses, mDNS .local hostnames, email addresses, internal agent tracker IDs, and
   unallowlisted copyleft or proprietary repository references), skipping verified vendored files.
2. Forbidden private path denylist (ops/, report/, results/, docs/findings/, non-public deploy/, private
   ops/night-runner script patterns).
3. Git root-commit ancestry guard: HEAD must descend from the public root commit and must never contain
   the archived private monorepo root commit.

Usage:
    python3 tools/ci/hygiene_scan.py [--root DIR] [--allow FILE] [--check-ancestry] [--json]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_ALLOW = HERE / "hygiene_allow.toml"
DEFAULT_VENDORED = HERE / "vendored_pins.json"

PUBLIC_ROOT_COMMIT = "ff7f655110ad322bdcc632b22f55fc63a6b0502a"
FORBIDDEN_PRIVATE_ROOT_COMMIT = "31ea94a90fa7cfd8094b2303490758291e1d8b00"

TEXT_LIMIT = 4_000_000
BINARY_PROBE = 8192

# Directories and filename patterns reserved for private operational repositories.
FORBIDDEN_PATH_GLOBS: tuple[str, ...] = (
    "ops/*",
    "ops/**",
    "report/*",
    "report/**",
    "results/*",
    "results/**",
    "docs/findings/*",
    "docs/findings/**",
    "docs/FLEET.md",
    "docs/PUBLICATION.md",
    "docs/LICENSE_OPTIONS.md",
    "tools/train/**",
    "tools/fleet_paths.*",
    "tools/gpu_feed.*",
    "tools/fastgate*.py",
    "tools/dailyswitch/**",
    "tools/nightrun/**",
    "tools/nightunit/**",
    "bench/abliterate/**",
    "server/tests/test_think_budget_gateway.py",
    "server/tests/test_turn_stats.py",
)

# Public paths allowed under deploy/. Every other path under deploy/ is forbidden in the public repo.
PUBLIC_DEPLOY_GLOBS: tuple[str, ...] = (
    "deploy/README.md",
    "deploy/user-systemd/*",
    "deploy/user-systemd/**",
)


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    message: str


RULES: tuple[Rule, ...] = (
    Rule(
        "home-path",
        re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+(?:/|(?![A-Za-z0-9._-]))"),
        "personal home directory path",
    ),
    Rule(
        "private-ipv4",
        re.compile(
            r"(?<![\d.])(?:"
            r"10\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"|172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"|192\.168\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r")(?![\d.])"
        ),
        "private RFC 1918 or RFC 6598 IPv4 address",
    ),
    Rule(
        "private-ipv6",
        re.compile(
            r"(?<![0-9a-f:])f[cd][0-9a-f]{2}:(?:[0-9a-f:]*[0-9a-f]|(?:[0-9a-f]{1,4}:)*:)(?:/\d{1,3})?(?![0-9a-f:])",
            re.IGNORECASE,
        ),
        "private RFC 4193 IPv6 ULA address",
    ),
    Rule(
        "ts-net",
        re.compile(r"\b[a-z0-9][a-z0-9.-]*\.ts\.net\b", re.IGNORECASE),
        "Tailscale MagicDNS hostname",
    ),
    Rule(
        "mdns-name",
        re.compile(r"\b[a-z0-9][a-z0-9-]{0,62}\.local\b", re.IGNORECASE),
        "mDNS .local hostname",
    ),
    Rule(
        "email-address",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?!"
            r"example\.(?:com|org|net)(?![A-Za-z0-9-]|\.[A-Za-z0-9-])"
            r"|users\.noreply\.github\.com(?![A-Za-z0-9-]|\.[A-Za-z0-9-])"
            r")[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
        "non-example email address",
    ),
    Rule(
        "internal-tracker-id",
        re.compile(r"(?<![A-Za-z0-9])(?:W(?:0[1-9]|[1-9]\d{0,2})-\d{1,3}[a-z]?|(?i:abs-\d+)|Abs\d+)(?![A-Za-z0-9])"),
        "internal agent tracker ID",
    ),
    Rule(
        "copyleft-or-proprietary-ref",
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            r"Cheblan/faf(?:[-_]archive)?"
            r"|Cheblan"
            r"|faf[-_]archive"
            r"|peonist[-_]ai(?:/halogen[-_][A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?"
            r"|halogen[-_]flash[-_]server"
            r")(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "unallowlisted copyleft or proprietary repository reference",
    ),
)

# Files that define scanner rules themselves are excluded from self-matching their regex literals.
SELF_SKIP: frozenset[str] = frozenset({
    "tools/ci/hygiene_scan.py",
    "tools/ci/hygiene_allow.toml",
})


def is_text(data: bytes) -> bool:
    if len(data) > TEXT_LIMIT:
        return False
    return b"\x00" not in data[:BINARY_PROBE]


def tracked_files(root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout:
        return sorted(p for p in proc.stdout.decode("utf-8", "surrogateescape").split("\x00") if p)
    found: list[str] = []
    for path in root.rglob("*"):
        if path.is_file() and ".git" not in path.parts:
            found.append(path.relative_to(root).as_posix())
    return sorted(found)


def load_allow(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    entries: list[dict] = []
    for row in doc.get("allow", []):
        if not row.get("reason"):
            raise ValueError(f"{path}: allow entry for {row.get('rule')!r} requires a reason")
        if not row.get("match"):
            raise ValueError(f"{path}: allow entry for {row.get('rule')!r} requires a per-match 'match' regex")
        entries.append({
            "rule": row["rule"],
            "globs": list(row["globs"]),
            "match": re.compile(row["match"]),
            "line": re.compile(row["line"]) if row.get("line") else None,
        })
    return entries


def load_vendored_paths(root: Path, pins_path: Path | None) -> set[str]:
    if pins_path is None or not pins_path.is_file():
        return set()
    sys.path.insert(0, str(HERE))
    try:
        import check_vendored
        pins = check_vendored.load(pins_path.read_bytes())
    finally:
        if str(HERE) in sys.path:
            sys.path.remove(str(HERE))
    if pins.problems:
        return set()
    verified: set[str] = set()
    for rel in pins.files:
        fp = root / rel
        if fp.is_file() and pins.verified(rel, fp.read_bytes()):
            verified.add(rel)
    return verified


def is_forbidden_path(rel: str) -> bool:
    if rel.startswith("deploy/"):
        return not any(fnmatch.fnmatch(rel, g) for g in PUBLIC_DEPLOY_GLOBS)
    return any(fnmatch.fnmatch(rel, g) for g in FORBIDDEN_PATH_GLOBS)


def is_allowed(rule: str, rel: str, token: str, line: str, allows: list[dict]) -> bool:
    for entry in allows:
        if entry["rule"] != rule:
            continue
        if not any(fnmatch.fnmatch(rel, g) for g in entry["globs"]):
            continue
        if not entry["match"].fullmatch(token):
            continue
        if entry["line"] is not None and not entry["line"].search(line):
            continue
        return True
    return False


def check_ancestry(root: Path) -> list[dict]:
    """Require HEAD to descend from PUBLIC_ROOT_COMMIT and forbid FORBIDDEN_PRIVATE_ROOT_COMMIT."""
    problems: list[dict] = []
    shallow_proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-shallow-repository"],
        capture_output=True,
        text=True,
        check=False,
    )
    if shallow_proc.returncode == 0 and shallow_proc.stdout.strip() == "true":
        return [{
            "rule": "ancestry",
            "path": ".git",
            "line": 0,
            "detail": "repository is a shallow clone; fetch full history (fetch-depth: 0) to verify ancestry",
        }]
    roots_proc = subprocess.run(
        ["git", "-C", str(root), "rev-list", "--max-parents=0", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if roots_proc.returncode != 0:
        return [{"rule": "ancestry", "path": ".git", "line": 0, "detail": "git rev-list --max-parents=0 HEAD failed"}]
    roots = {line.strip() for line in roots_proc.stdout.splitlines() if line.strip()}
    if FORBIDDEN_PRIVATE_ROOT_COMMIT in roots:
        problems.append({
            "rule": "ancestry",
            "path": ".git",
            "line": 0,
            "detail": f"HEAD contains forbidden private root commit {FORBIDDEN_PRIVATE_ROOT_COMMIT}",
        })
    if PUBLIC_ROOT_COMMIT not in roots:
        problems.append({
            "rule": "ancestry",
            "path": ".git",
            "line": 0,
            "detail": f"HEAD does not descend from public root commit {PUBLIC_ROOT_COMMIT} (found {sorted(roots)})",
        })
    return problems


def scan_repo(
    root: Path,
    *,
    allow_path: Path | None = DEFAULT_ALLOW,
    vendored_path: Path | None = DEFAULT_VENDORED,
    ancestry: bool = False,
) -> dict:
    allows = load_allow(allow_path)
    vendored = load_vendored_paths(root, vendored_path)
    files = tracked_files(root)
    findings: list[dict] = []
    allowed_count = 0

    if ancestry:
        findings.extend(check_ancestry(root))

    for rel in files:
        if is_forbidden_path(rel):
            findings.append({
                "rule": "forbidden-path",
                "path": rel,
                "line": 0,
                "detail": "path is reserved for private operational repositories",
            })
            continue
        if rel in SELF_SKIP or rel in vendored:
            continue
        fp = root / rel
        if not fp.is_file():
            continue
        data = fp.read_bytes()
        if not is_text(data):
            continue
        text = data.decode("utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for rule in RULES:
                for match in rule.pattern.finditer(line):
                    if is_allowed(rule.name, rel, match.group(0), line, allows):
                        allowed_count += 1
                        continue
                    findings.append({
                        "rule": rule.name,
                        "path": rel,
                        "line": lineno,
                        "detail": rule.message,
                    })

    return {
        "files_scanned": len(files),
        "vendored_skipped": len(vendored),
        "allowed_hits": allowed_count,
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root directory")
    parser.add_argument("--allow", type=Path, default=DEFAULT_ALLOW, help="TOML allowlist path")
    parser.add_argument("--vendored", type=Path, default=DEFAULT_VENDORED, help="vendored pins JSON path")
    parser.add_argument("--check-ancestry", action="store_true", help="enforce public/private git root commit check")
    parser.add_argument("--json", action="store_true", help="print JSON output")
    args = parser.parse_args(argv)

    result = scan_repo(
        args.root.resolve(),
        allow_path=args.allow,
        vendored_path=args.vendored,
        ancestry=args.check_ancestry,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        findings = result["findings"]
        print(
            f"hygiene_scan: {result['files_scanned']} files, {result['vendored_skipped']} vendored skipped, "
            f"{result['allowed_hits']} allowlisted, {len(findings)} findings"
        )
        for item in findings[:40]:
            loc = f"{item['path']}:{item['line']}" if item["line"] else item["path"]
            print(f"  FAIL [{item['rule']}] {loc}: {item['detail']}")
        if len(findings) > 40:
            print(f"  ... {len(findings) - 40} more findings")
        print("HYGIENE PASS" if not findings else "HYGIENE FAIL")
    return 0 if not result["findings"] else 1


if __name__ == "__main__":
    sys.exit(main())

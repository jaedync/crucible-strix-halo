#!/usr/bin/env python3
"""Zero-regression ast-grep code-slop ratchet for Crucible.

Runs rule unit tests (`ast-grep test`), scans Python, Rust, C++/HIP, and shell
sources with `tools/ci/slop_rules/sgconfig.yml`, verifies rule/config integrity
hashes, and compares per-rule site counts against `tools/ci/slop_rules/baseline.json`.

Exit codes:
  0: all rule tests pass, hashes match, and no rule count increased.
  1: rule test failure, rule/config hash drift, or site count regression.
  2: scanner missing, scanner error, or invalid output (fail closed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_DIR = ROOT / "tools/ci/slop_rules"
EXCLUDED_PREFIXES = (
    "third_party/",
    "vendor/",
    "build/",
    "rust/target/",
    "rust/target-asan/",
    "tools/ci/slop_rules/",
    ".git/",
)


@dataclass(frozen=True)
class RuleMeta:
    rule_id: str
    language: str
    family: str
    sha256: str
    path: Path


@dataclass(frozen=True)
class Site:
    path: str
    line: int
    snippet: str


@dataclass(frozen=True)
class ScanData:
    counts: dict[str, int]
    files: dict[str, dict[str, int]]
    sites: dict[str, list[Site]]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_rule_meta(path: Path) -> RuleMeta:
    text = path.read_text(encoding="utf-8")
    rid = re.search(r"^id:\s*(\S+)", text, re.M)
    lang = re.search(r"^language:\s*(\S+)", text, re.M)
    fam = re.search(r"^\s+family:\s*(\S+)", text, re.M)
    if not rid or not lang:
        raise ValueError(f"invalid rule file missing id or language: {path}")
    return RuleMeta(
        rule_id=rid.group(1).strip("'\" "),
        language=lang.group(1).strip("'\" "),
        family=fam.group(1).strip("'\" ") if fam else "other",
        sha256=sha256_file(path),
        path=path,
    )


def load_rules(rules_dir: Path) -> tuple[str, dict[str, RuleMeta]]:
    sgconfig = rules_dir / "sgconfig.yml"
    if not sgconfig.is_file():
        raise FileNotFoundError(f"missing sgconfig.yml at {sgconfig}")
    rules_subdir = rules_dir / "rules"
    if not rules_subdir.is_dir():
        raise FileNotFoundError(f"missing rules directory at {rules_subdir}")
    rules: dict[str, RuleMeta] = {}
    for yml in sorted(rules_subdir.glob("*.yml")):
        meta = parse_rule_meta(yml)
        if meta.rule_id in rules:
            raise ValueError(f"duplicate rule id {meta.rule_id!r} in {yml}")
        rules[meta.rule_id] = meta
    if not rules:
        raise ValueError(f"no rule files found under {rules_subdir}")
    return sha256_file(sgconfig), rules


def _probe_ast_grep_binary(cand: str) -> tuple[str, str] | None:
    if not os.path.isfile(cand) or not os.access(cand, os.X_OK):
        return None
    proc = subprocess.run(
        [cand, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout or proc.stderr).strip()
    if proc.returncode == 0 and "ast-grep" in out.lower():
        version = out.split()[-1] if out.split() else "unknown"
        return cand, version
    return None


def find_ast_grep() -> tuple[str, str] | None:
    env_bin = os.environ.get("AST_GREP_BIN", "").strip()
    if env_bin:
        resolved = env_bin if os.sep in env_bin else (shutil.which(env_bin) or "")
        probed = _probe_ast_grep_binary(resolved) if resolved else None
        if probed is None:
            raise RuntimeError(f"AST_GREP_BIN={env_bin!r} is not a working ast-grep binary")
        return probed

    candidates: list[str] = []
    for name in ("ast-grep", "sg"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    local_bin = Path.home() / ".local" / "bin" / "ast-grep"
    if local_bin.is_file():
        candidates.append(str(local_bin))

    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        probed = _probe_ast_grep_binary(cand)
        if probed is not None:
            return probed
    return None


def tracked_files(root: Path) -> frozenset[str] | None:
    if not (root / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {proc.stderr.strip()}")
    return frozenset(p for p in proc.stdout.split("\0") if p)


def _is_excluded(rel: str) -> bool:
    if any(rel.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return True
    first = rel.split("/", 1)[0]
    return first.startswith(".venv")


def run_rule_tests(sg_bin: str, sgconfig: Path) -> tuple[bool, str]:
    proc = subprocess.run(
        [sg_bin, "test", "-c", str(sgconfig), "--skip-snapshot-tests"],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output


def scan_repository(
    sg_bin: str,
    sgconfig: Path,
    root: Path,
    rule_ids: set[str],
    tracked_only: bool = True,
) -> ScanData:
    resolved_root = root.resolve()
    tracked = tracked_files(resolved_root) if tracked_only else None
    proc = subprocess.run(
        [
            sg_bin,
            "scan",
            "-c",
            str(sgconfig.resolve()),
            "--no-ignore",
            "hidden",
            "--globs",
            "!.git/**",
            "--globs",
            "!.venv*/**",
            "--json=stream",
            ".",
        ],
        cwd=resolved_root,
        capture_output=True,
        text=True,
        check=False,
    )
    raw_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    # ast-grep scan exits 0 when no error-severity rule matched, and 1 when an error-severity rule matched.
    if proc.returncode not in (0, 1) or (proc.returncode == 1 and not raw_lines):
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"ast-grep scan failed (exit {proc.returncode}): {detail}")

    counts: dict[str, int] = {rid: 0 for rid in sorted(rule_ids)}
    files: dict[str, dict[str, int]] = {rid: {} for rid in sorted(rule_ids)}
    sites: dict[str, list[Site]] = {rid: [] for rid in sorted(rule_ids)}

    for line in raw_lines:
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"non-JSON output from ast-grep scan: {line[:120]}") from exc

        rid = item.get("ruleId")
        file_raw = item.get("file")
        if rid not in counts or not isinstance(file_raw, str):
            continue
        rel = _normalize_rel_path(file_raw, resolved_root)
        if _is_excluded(rel):
            continue
        if tracked is not None and rel not in tracked:
            continue

        start_line = int(item.get("range", {}).get("start", {}).get("line", 0)) + 1
        snippet = " ".join(str(item.get("text", "")).split())[:100]
        counts[rid] += 1
        files[rid][rel] = files[rid].get(rel, 0) + 1
        sites[rid].append(Site(path=rel, line=start_line, snippet=snippet))

    for rid in counts:
        files[rid] = dict(sorted(files[rid].items()))
        sites[rid].sort(key=lambda s: (s.path, s.line))
    return ScanData(counts=counts, files=files, sites=sites)


def _normalize_rel_path(file_raw: str, resolved_root: Path) -> str:
    p = Path(file_raw)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(resolved_root).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix().removeprefix("./")


def check_integrity(
    config_hash: str,
    rules: dict[str, RuleMeta],
    baseline: dict,
) -> list[str]:
    problems: list[str] = []
    if baseline.get("config_sha256") != config_hash:
        problems.append("sgconfig.yml hash changed since baseline was recorded")

    recorded_hashes = baseline.get("rule_hashes", {})
    recorded_rules = baseline.get("rules", {})
    for rid in sorted(set(recorded_hashes) | set(rules)):
        if rid not in rules:
            problems.append(f"rule {rid!r} was removed since baseline was recorded")
        elif rid not in recorded_hashes or rid not in recorded_rules:
            problems.append(f"rule {rid!r} has no recorded baseline entry")
        elif recorded_hashes[rid] != rules[rid].sha256:
            problems.append(f"rule {rid!r} definition changed since baseline was recorded")
    return problems


def check_counts(
    scan: ScanData,
    baseline: dict,
) -> tuple[list[str], list[str]]:
    regressions: list[str] = []
    improvements: list[str] = []
    recorded_rules = baseline.get("rules", {})
    for rid in sorted(scan.counts):
        if rid not in recorded_rules:
            continue
        base_entry = recorded_rules[rid]
        base_count = int(base_entry.get("count", 0))
        base_files = base_entry.get("files", {})
        cur_count = scan.counts[rid]
        cur_files = scan.files[rid]
        risen_files = [
            rel for rel, cnt in cur_files.items() if cnt > int(base_files.get(rel, 0))
        ]
        if cur_count > base_count or risen_files:
            regressions.append(_format_regression(rid, base_count, cur_count, base_entry, scan))
        elif cur_count < base_count:
            improvements.append(f"{rid}: {base_count} -> {cur_count} (-{base_count - cur_count})")
    return regressions, improvements


def _format_regression(
    rid: str,
    base_count: int,
    cur_count: int,
    base_entry: dict,
    scan: ScanData,
) -> str:
    base_files = base_entry.get("files", {})
    cur_files = scan.files[rid]
    lines = [f"{rid}: baseline {base_count} -> current {cur_count} (+{cur_count - base_count})"]
    risen = [
        (rel, int(base_files.get(rel, 0)), cnt)
        for rel, cnt in cur_files.items()
        if cnt > int(base_files.get(rel, 0))
    ]
    sites_by_file: dict[str, list[Site]] = {}
    for site in scan.sites[rid]:
        sites_by_file.setdefault(site.path, []).append(site)
    for rel, old_n, new_n in risen:
        lines.append(f"  {rel}: {old_n} -> {new_n}")
        for site in sites_by_file.get(rel, [])[:5]:
            lines.append(f"    {site.path}:{site.line}: {site.snippet}")
    return "\n".join(lines)


def build_baseline_payload(
    ast_grep_version: str,
    config_hash: str,
    rules: dict[str, RuleMeta],
    scan: ScanData,
) -> dict:
    return {
        "version": 1,
        "ast_grep_version": ast_grep_version,
        "config_sha256": config_hash,
        "rule_hashes": {rid: rules[rid].sha256 for rid in sorted(rules)},
        "rules": {
            rid: {
                "count": scan.counts[rid],
                "files": scan.files[rid],
            }
            for rid in sorted(rules)
        },
    }


def validate_update_allowed(
    config_hash: str,
    rules: dict[str, RuleMeta],
    scan: ScanData,
    existing: dict | None,
    allow_increase: bool,
) -> list[str]:
    if existing is None or allow_increase:
        return []
    blocks: list[str] = []
    if existing.get("config_sha256") != config_hash:
        blocks.append("sgconfig.yml changed (pass --allow-increase to record intentional config change)")
    old_hashes = existing.get("rule_hashes", {})
    old_rules = existing.get("rules", {})
    for rid, old_hash in sorted(old_hashes.items()):
        if rid not in rules:
            blocks.append(f"rule {rid!r} removed (pass --allow-increase to record removal)")
        elif rules[rid].sha256 != old_hash:
            blocks.append(f"rule {rid!r} changed (pass --allow-increase to record rule edit)")
    for rid, cur_count in sorted(scan.counts.items()):
        if rid in old_rules:
            old_count = int(old_rules[rid].get("count", 0))
            old_files = old_rules[rid].get("files", {})
            risen = [
                f"{rel} ({int(old_files.get(rel, 0))}->{cnt})"
                for rel, cnt in scan.files[rid].items()
                if cnt > int(old_files.get(rel, 0))
            ]
            if cur_count > old_count or risen:
                detail = ", ".join(risen[:5]) if risen else f"{old_count}->{cur_count}"
                blocks.append(
                    f"rule {rid!r} increased ({old_count} -> {cur_count}; files: {detail}) "
                    "(fix the new sites or pass --allow-increase with a reason)"
                )
        elif cur_count > 0:
            blocks.append(
                f"new rule {rid!r} introduces {cur_count} nonzero baseline sites "
                "(pass --allow-increase to record the initial count)"
            )
    return blocks


def format_report(
    rules: dict[str, RuleMeta],
    scan: ScanData,
    baseline: dict | None,
) -> str:
    header = f"{'Rule':<26} {'Lang':<8} {'Base':>5} {'Now':>5} {'Delta':>6}  Top files"
    lines = [header, "-" * len(header)]
    base_rules = (baseline or {}).get("rules", {})
    for rid in sorted(rules):
        meta = rules[rid]
        cur = scan.counts[rid]
        base = base_rules.get(rid, {}).get("count")
        base_str = str(base) if base is not None else "-"
        delta_str = f"{cur - base:+d}" if base is not None else "new"
        top = sorted(scan.files[rid].items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        top_str = ", ".join(f"{p} ({n})" for p, n in top) if top else "-"
        lines.append(f"{rid:<26} {meta.language:<8} {base_str:>5} {cur:>5} {delta_str:>6}  {top_str}")
    return "\n".join(lines)


def _require_or_skip_missing(allow_missing: bool) -> int:
    require = os.environ.get("CRUCIBLE_REQUIRE_AST_GREP", "").strip() == "1"
    msg = (
        "ast-grep not found in $AST_GREP_BIN, PATH, or ~/.local/bin/ast-grep. "
        "Install with: pip install ast-grep-cli==0.51.1"
    )
    if allow_missing and not require:
        print(f"SKIP slop_ratchet: {msg}")
        return 0
    print(f"ERROR slop_ratchet: {msg}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crucible ast-grep code-slop ratchet")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify rule tests, hashes, and baseline counts (default)")
    mode.add_argument("--update", action="store_true", help="Write updated baseline.json")
    mode.add_argument("--report", action="store_true", help="Print rule counts and top files")
    parser.add_argument("--allow-increase", action="store_true", help="Permit count increases or rule edits on --update")
    parser.add_argument("--allow-missing", action="store_true", help="Exit 0 with SKIP if ast-grep is unavailable")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to scan")
    parser.add_argument("--rules-dir", type=Path, default=None, help="Directory holding sgconfig.yml and rules/")
    parser.add_argument("--baseline", type=Path, default=None, help="Path to baseline.json")
    parser.add_argument("--no-tracked-filter", action="store_true", help="Scan untracked files even in a git repo")
    args = parser.parse_args(argv)

    rules_dir = args.rules_dir or (args.root / "tools/ci/slop_rules")
    baseline_path = args.baseline or (rules_dir / "baseline.json")

    try:
        found = find_ast_grep()
    except RuntimeError as exc:
        print(f"ERROR slop_ratchet: {exc}", file=sys.stderr)
        return 2
    if found is None:
        return _require_or_skip_missing(args.allow_missing)
    sg_bin, sg_version = found

    try:
        config_hash, rules = load_rules(rules_dir)
    except (OSError, ValueError) as exc:
        print(f"ERROR slop_ratchet: {exc}", file=sys.stderr)
        return 2

    sgconfig = rules_dir / "sgconfig.yml"
    tests_ok, test_output = run_rule_tests(sg_bin, sgconfig)
    if not tests_ok:
        print("FAIL slop_ratchet: ast-grep rule unit tests failed:", file=sys.stderr)
        print(test_output, file=sys.stderr)
        return 1

    try:
        scan = scan_repository(
            sg_bin,
            sgconfig,
            args.root,
            set(rules),
            tracked_only=not args.no_tracked_filter,
        )
    except RuntimeError as exc:
        print(f"ERROR slop_ratchet: {exc}", file=sys.stderr)
        return 2

    existing = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else None

    if args.report:
        print(format_report(rules, scan, existing))
        return 0

    if args.update:
        blocks = validate_update_allowed(config_hash, rules, scan, existing, args.allow_increase)
        if blocks:
            print("FAIL slop_ratchet --update refused:", file=sys.stderr)
            for item in blocks:
                print(f"  - {item}", file=sys.stderr)
            return 1
        payload = build_baseline_payload(sg_version, config_hash, rules, scan)
        baseline_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"UPDATED {baseline_path} ({len(rules)} rules, {sum(scan.counts.values())} total sites)")
        return 0

    if existing is None:
        print(f"FAIL slop_ratchet: missing baseline file {baseline_path}", file=sys.stderr)
        return 1

    integrity_errors = check_integrity(config_hash, rules, existing)
    regressions, improvements = check_counts(scan, existing)
    if integrity_errors or regressions:
        print("FAIL slop_ratchet:", file=sys.stderr)
        for err in integrity_errors:
            print(f"  [integrity] {err}", file=sys.stderr)
        for reg in regressions:
            print(f"  [regression] {reg}", file=sys.stderr)
        return 1

    total = sum(scan.counts.values())
    print(f"PASS slop_ratchet ({len(rules)} rules, {total} total sites, ast-grep {sg_version})")
    if improvements:
        print("Improvements ready to lock with `python3 tools/ci/slop_ratchet.py --update`:")
        for imp in improvements:
            print(f"  - {imp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

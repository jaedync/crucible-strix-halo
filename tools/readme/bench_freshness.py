#!/usr/bin/env python3
"""Check benchmark freshness for docs/results.json without blocking releases.

Flags a model family as stale when any of these conditions holds:
  1. At least one perf commit touched that family's engine paths or shared hot paths
     since its measured commit.
  2. Current VERSION is at least MAX_TRAIN_GAP minor/train releases ahead of the
     family's measured release.
  3. The family's measured date is older than MAX_AGE_DAYS and at least one engine
     or scheduler commit touched its paths since its measured commit.

Exit code is 0 by default (advisory, never blocks releases or PR CI). Pass
--fail-on-stale for periodic idle-hardware refresh checks.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable, Iterable, Sequence

CANONICAL_FAMILIES: tuple[str, ...] = (
    "nemochonk",
    "qwen4",
    "flashnext",
    "glm5",
    "deepseekv41",
)

SHARED_ENGINE_PATHS: tuple[str, ...] = (
    "engine/exl3/",
    "engine/runtime/",
    "rust/crucible-server/src/sched/",
)

FAMILY_PATHS: dict[str, tuple[str, ...]] = {
    "nemochonk": ("engine/model/nemochonk/",) + SHARED_ENGINE_PATHS,
    "qwen4": ("engine/model/qwen4/", "engine/layers/") + SHARED_ENGINE_PATHS,
    "flashnext": ("engine/model/flashnext/", "engine/layers/") + SHARED_ENGINE_PATHS,
    "glm5": ("engine/model/glm5next/", "engine/layers/") + SHARED_ENGINE_PATHS,
    "deepseekv41": ("engine/model/deepseekv41/", "engine/layers/") + SHARED_ENGINE_PATHS,
}

DEFAULT_MAX_TRAIN_GAP = 2
DEFAULT_MAX_AGE_DAYS = 14

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_PERF_SUBJECT_RE = re.compile(r"^perf(?:\([^)]+\))?:")


def parse_version(text: str) -> tuple[int, int, int]:
    """Parse a release tag or VERSION string like 'v0.53.0' or '0.53.0'."""
    match = _SEMVER_RE.match(text.strip())
    if not match:
        raise ValueError(f"invalid semantic version: {text!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def parse_iso_date(text: str) -> date:
    """Parse an ISO calendar date 'YYYY-MM-DD'."""
    return date.fromisoformat(text.strip())


def train_gap(measured_release: str, current_version: str) -> int:
    """Return minor/train bump count between measured_release and current_version."""
    m_maj, m_min, _ = parse_version(measured_release)
    c_maj, c_min, _ = parse_version(current_version)
    if c_maj != m_maj:
        return abs(c_maj - m_maj) * 100 + (c_min - m_min)
    return max(0, c_min - m_min)


def git_commits_touching(
    root: Path,
    since_commit: str,
    paths: Sequence[str],
) -> list[tuple[str, str]]:
    """Return [(short_sha, subject)] for commits in since_commit..HEAD touching paths."""
    if not since_commit:
        return []
    verify = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{since_commit}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        return []
    cmd = [
        "git",
        "-C",
        str(root),
        "log",
        "--format=%h\t%s",
        f"{since_commit}..HEAD",
        "--",
        *paths,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    out: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        if "\t" not in line:
            continue
        sha, subject = line.split("\t", 1)
        out.append((sha.strip(), subject.strip()))
    return out


def _is_perf_subject(subject: str) -> bool:
    return bool(_PERF_SUBJECT_RE.match(subject.strip()))


def evaluate_freshness(
    sweep: dict,
    current_version: str,
    today: date,
    commits_fn: Callable[[str, Sequence[str]], Iterable[tuple[str, str]]],
    max_train_gap: int = DEFAULT_MAX_TRAIN_GAP,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
) -> dict:
    """Evaluate per-family staleness for a loaded docs/results.json document."""
    top_release = str(sweep.get("release", ""))
    top_commit = str(sweep.get("commit", ""))
    top_date = str(sweep.get("date", ""))

    family_reports: list[dict] = []
    stale_families: list[str] = []
    fresh_families: list[str] = []

    for fam in sweep.get("families", []):
        fid = str(fam.get("id", ""))
        m_release = str(fam.get("measured_release") or top_release)
        m_commit = str(fam.get("measured_commit") or top_commit)
        m_date_str = str(fam.get("measured_date") or top_date)
        m_date = parse_iso_date(m_date_str)
        age = max(0, (today - m_date).days)
        gap = train_gap(m_release, current_version)
        paths = FAMILY_PATHS.get(fid, SHARED_ENGINE_PATHS)
        commits = list(commits_fn(m_commit, paths))
        perf_commits = [f"{sha} {subj}" for sha, subj in commits if _is_perf_subject(subj)]

        reasons: list[str] = []
        if perf_commits:
            reasons.append("perf_commit")
        if gap >= max_train_gap:
            reasons.append("release_gap")
        if age > max_age_days and commits:
            reasons.append("age_days")

        stale = bool(reasons)
        if stale:
            stale_families.append(fid)
        else:
            fresh_families.append(fid)

        family_reports.append(
            {
                "id": fid,
                "measured_release": m_release,
                "measured_commit": m_commit,
                "measured_date": m_date_str,
                "train_gap": gap,
                "age_days": age,
                "engine_commits": len(commits),
                "perf_commits": perf_commits,
                "reasons": reasons,
                "stale": stale,
            }
        )

    return {
        "status": "stale" if stale_families else "fresh",
        "current_version": f"v{current_version.lstrip('v')}",
        "today": today.isoformat(),
        "rules": {
            "max_train_gap": max_train_gap,
            "max_age_days": max_age_days,
            "perf_commit_trigger": 1,
        },
        "stale_families": stale_families,
        "fresh_families": fresh_families,
        "families": family_reports,
    }


def format_report(report: dict) -> str:
    """Render a compact human-readable freshness report."""
    lines = [
        f"Benchmark freshness at {report['current_version']} ({report['today']}): "
        f"{report['status'].upper()} "
        f"({len(report['fresh_families'])} fresh, {len(report['stale_families'])} stale)"
    ]
    for fam in report["families"]:
        state = "STALE" if fam["stale"] else "FRESH"
        reasons = ",".join(fam["reasons"]) if fam["reasons"] else "ok"
        lines.append(
            f"  {state:5s}  {fam['id']:12s}  {fam['measured_release']:8s}  "
            f"{fam['measured_date']}  gap={fam['train_gap']}  age={fam['age_days']}d  "
            f"perf={len(fam['perf_commits'])}  reasons={reasons}"
        )
    if report["stale_families"]:
        fams = " ".join(report["stale_families"])
        lines.append(
            f"Idle refresh targets (--filler, non-blocking for releases): {fams}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--sweep", type=Path, default=None)
    ap.add_argument("--today", type=str, default=None, help="ISO date YYYY-MM-DD (default: today)")
    ap.add_argument("--max-train-gap", type=int, default=DEFAULT_MAX_TRAIN_GAP)
    ap.add_argument("--max-age-days", type=int, default=DEFAULT_MAX_AGE_DAYS)
    ap.add_argument("--no-git", action="store_true", help="skip git log inspection")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--fail-on-stale", action="store_true")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    sweep_path = args.sweep if args.sweep is not None else (root / "docs/results.json")
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    today = parse_iso_date(args.today) if args.today else date.today()

    if args.no_git:
        commits_fn = lambda _since, _paths: []
    else:
        commits_fn = lambda since, paths: git_commits_touching(root, since, paths)

    report = evaluate_freshness(
        sweep=sweep,
        current_version=version,
        today=today,
        commits_fn=commits_fn,
        max_train_gap=args.max_train_gap,
        max_age_days=args.max_age_days,
    )

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))

    if args.fail_on_stale and report["stale_families"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

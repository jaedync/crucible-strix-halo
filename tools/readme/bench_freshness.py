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
    "engine/gfx1151/",
    "engine/runtime/",
    "rust/crucible-server/src/sched/",
)

_QWEN_SHARED_PATHS: tuple[str, ...] = (
    "engine/engine.hip",
    "engine/model/flashnext/",
    "engine/layers/",
    "engine/serve/",
    "engine/ffi/engine_ffi.hip",
)

FAMILY_PATHS: dict[str, tuple[str, ...]] = {
    "nemochonk": (
        "engine/model/nemochonk/",
        "engine/ffi/nemochonk_backend.cc",
        "engine/ffi/nemochonk_backend.h",
        "engine/ffi/nemochonk_cache.h",
        "engine/ffi/nemochonk_serve.cc",
    ) + SHARED_ENGINE_PATHS,
    "qwen4": _QWEN_SHARED_PATHS + SHARED_ENGINE_PATHS,
    "flashnext": _QWEN_SHARED_PATHS + SHARED_ENGINE_PATHS,
    "glm5": (
        "engine/model/glm5next/",
        "engine/ffi/glm5next_backend.cc",
        "engine/ffi/glm5next_backend.h",
        "engine/ffi/glm5next_drafting.h",
        "engine/ffi/glm5next_ffi.hip",
        "engine/ffi/glm5next_paged_kv.h",
    ) + SHARED_ENGINE_PATHS,
    "deepseekv41": (
        "engine/model/deepseekv41/",
        "engine/ffi/deepseekv41_backend.cc",
        "engine/ffi/deepseekv41_backend.h",
        "engine/ffi/deepseekv41_decode_ckpt.h",
        "engine/ffi/deepseekv41_ffi.hip",
        "engine/ffi/deepseekv41_gpu_paged_storage.h",
        "engine/ffi/deepseekv41_paged_kv.h",
    ) + SHARED_ENGINE_PATHS,
}

DEFAULT_MAX_TRAIN_GAP = 2
DEFAULT_MAX_AGE_DAYS = 14

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_PERF_SUBJECT_RE = re.compile(r"^perf(?:\([^)]+\))?!?:")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{4,40}$")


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
    """Return minor/train bump count between measured_release and current_version.

    Returns 0 when current_version is at or behind measured_release. Any forward
    major version jump returns at least 1000 so major bumps always trigger a refresh.
    """
    m_maj, m_min, _ = parse_version(measured_release)
    c_maj, c_min, _ = parse_version(current_version)
    if (c_maj, c_min) <= (m_maj, m_min):
        return 0
    if c_maj > m_maj:
        return (c_maj - m_maj) * 1000 + c_min
    return c_min - m_min


def git_commits_touching(
    root: Path,
    since_commit: str,
    paths: Sequence[str],
) -> tuple[list[tuple[str, str]], bool]:
    """Return ([(short_sha, subject)], history_available) for since_commit..HEAD."""
    sha = since_commit.strip()
    if not _COMMIT_SHA_RE.match(sha):
        return [], False
    verify = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        return [], False
    cmd = [
        "git",
        "-C",
        str(root),
        "log",
        "--format=%h\t%s",
        f"{sha}..HEAD",
        "--",
        *paths,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return [], False
    out: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        if "\t" not in line:
            continue
        c_sha, subject = line.split("\t", 1)
        out.append((c_sha.strip(), subject.strip()))
    return out, True


def _is_perf_subject(subject: str) -> bool:
    return bool(_PERF_SUBJECT_RE.match(subject.strip()))


def _positive_int(name: str, minimum: int) -> Callable[[str], int]:
    def _parse(raw: str) -> int:
        try:
            val = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} must be an integer") from exc
        if val < minimum:
            raise argparse.ArgumentTypeError(f"{name} must be >= {minimum}, got {val}")
        return val

    return _parse


def evaluate_freshness(
    sweep: dict,
    current_version: str,
    today: date,
    commits_fn: Callable[[str, Sequence[str]], tuple[Iterable[tuple[str, str]], bool] | Iterable[tuple[str, str]]],
    max_train_gap: int = DEFAULT_MAX_TRAIN_GAP,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
) -> dict:
    """Evaluate per-family staleness for a loaded docs/results.json document."""
    if max_train_gap < 1:
        raise ValueError(f"max_train_gap must be >= 1, got {max_train_gap}")
    if max_age_days < 0:
        raise ValueError(f"max_age_days must be >= 0, got {max_age_days}")

    top_release = str(sweep.get("release", "")).strip()
    top_commit = str(sweep.get("commit", "")).strip()
    top_date = str(sweep.get("date", "")).strip()

    family_reports: list[dict] = []
    stale_families: list[str] = []
    fresh_families: list[str] = []
    warnings: list[str] = []

    for fam in sweep.get("families", []):
        fid = str(fam.get("id", "")).strip()
        m_release = str(fam.get("measured_release") or top_release).strip()
        m_commit = str(fam.get("measured_commit") or top_commit).strip()
        m_date_str = str(fam.get("measured_date") or top_date).strip()
        m_date = parse_iso_date(m_date_str)
        age = max(0, (today - m_date).days)
        gap = train_gap(m_release, current_version)
        paths = FAMILY_PATHS.get(fid, SHARED_ENGINE_PATHS)

        raw = commits_fn(m_commit, paths)
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], bool):
            commits = list(raw[0])
            history_ok = raw[1]
        else:
            commits = list(raw)
            history_ok = True

        if not history_ok:
            warnings.append(
                f"{fid}: commit {m_commit or '<empty>'} unavailable in git history; "
                "perf_commit and age_days commit checks skipped"
            )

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
                "git_history_available": history_ok,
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
        "warnings": warnings,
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
    for warn in report.get("warnings", []):
        lines.append(f"  WARN   {warn}")
    if report["stale_families"]:
        fams = " ".join(report["stale_families"])
        lines.append(
            f"Idle refresh targets (low-priority queue, non-blocking for releases): {fams}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--sweep", type=Path, default=None)
    ap.add_argument("--today", type=str, default=None, help="ISO date YYYY-MM-DD (default: today)")
    ap.add_argument(
        "--max-train-gap",
        type=_positive_int("--max-train-gap", 1),
        default=DEFAULT_MAX_TRAIN_GAP,
    )
    ap.add_argument(
        "--max-age-days",
        type=_positive_int("--max-age-days", 0),
        default=DEFAULT_MAX_AGE_DAYS,
    )
    ap.add_argument("--no-git", action="store_true", help="skip git log inspection")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--fail-on-stale", action="store_true")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    sweep_path = args.sweep if args.sweep is not None else (root / "docs/results.json")
    try:
        version = (root / "VERSION").read_text(encoding="utf-8").strip()
        sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        today = parse_iso_date(args.today) if args.today else date.today()
        if args.no_git:
            commits_fn = lambda _since, _paths: ([], True)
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
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"bench_freshness error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))

    if args.fail_on_stale and report["stale_families"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

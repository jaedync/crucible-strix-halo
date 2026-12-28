# SPDX-License-Identifier: Apache-2.0
"""Freeze public parent-to-child changes. Never diff the caller's working files."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from difflib import unified_diff
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PIN = "70c6798aa03fe5ba7343ada909db8322d5f5c3b6"
RELEASE = 24
PILOT = 6
# Keep transient patches bounded while reading the cold object database.
HISTORY_BATCH = 16
GIT_TIMEOUT = 60
# SHA-256 over the exact concatenation, in first-parent order. Include the
# release prefix in the second pin so that pilot selection cannot drift.
PINS = {
    RELEASE: "1f1cf1b9db9e6ff3eb1d4dad58d9eb0e4e1c12b634502c4d682748f1e376ae7a",
    RELEASE + PILOT: "f5c09aceaa344a3de82bc8dfe325a24e83548d115e006544ccc31a2a9532e6c9",
}
TASKS = {
    "invariant": "State the invariant after this change.",
    "failing_input": "Give a concrete input that tests the change.",
    "repair": "Explain how to repair the old version.",
}
# Each fixed review begins at a symbol in its own hunk. The aggregate pins
# above protect both the content and the association with these answers.
REVIEWS = (
    "in_channels must be widened before multiplication by temporal_patch_size to avoid signed overflow.",
    "DEAD_END_TEXT on a request with an implicit grammar must trigger a replay without that grammar.",
    "RunDsv41VisionAttentionTu must return a workspace view that survives until the output projection.",
    "LaunchExl3Wmma128Routed receives sorted slots only on the projection that is not down.",
    "MuseGlimmer as the selected vision template must invoke its own image formatter.",
    "FAMILIES must supply the hook set. Reject a bundle that lacks a matching canary ID.",
    "VisionGeometry combines four patches per language row and two temporal planes per patch.",
    "ARG_VALUE_END split between two chunks must not cause an early call while buffering.",
    "ParsePsiAvg10 must select the requested line prefix before it reads the average.",
    "FindNode returns the invalid index if the key is absent or its node is dead.",
    "held_call after one malformed call and one completed call must report index two in ToolJson.",
    "kC1 should use the measured first three steps and keep the calibrated marginal costs for deeper drafts.",
    "logged_id supplies the request identifier in the error event when an append fails.",
    "implicit set to 2 must fail because the constraint flag permits only 0 or 1.",
    "Hy4StagePrefill should guard the staged kernel for the two supported widths, six and eight.",
    "reserve_request_id on the wrapper must return the same optional ID as its backend.",
    "WaitForAdmissionSpills with a stalled write must bound the whole admission by one deadline.",
    "Hy4UniformExpertK should return zero for a mixed bank so dispatch still checks each expert.",
    "InterleaveRowsScope restores the interleaved row count to zero when the scope ends.",
    "VerifyHostDraftRows with two drafts and active penalties must update the history after each accepted token.",
    "DraftLimit should shorten greedy chains for more than two slots outside exact mode.",
    "thinking_tool_markers is now advertised alongside constraint support in the capability record.",
    "kDsaFrontBytes matters for a wide context with packed keys and a live tail in the scratch buffer.",
    "parse_other_form must retain the trailing prose after the last call in an array.",
    "init_muse_accounting passes the decode function to the shared backend in both implementations.",
    "GreedySpan must consider a draft that completes a repeated sequence in the penalty history.",
    "ReserveFp16Tile should allocate the tile before execution using the active numerics setting.",
    "hipHostMalloc failure must leave a usable transfer path through pageable memory.",
    "probe should check a program that emits the correct value with the wrong output format.",
    "kRetainedKeysF16 should cover eleven panel windows within the existing retained storage.",
)


def _git(repo: Path, *args: str, data: bytes = b"") -> bytes:
    # A partial clone must not connect to a remote to retrieve missing objects.
    env = {"PATH": os.environ.get("PATH", os.defpath), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_NO_REPLACE_OBJECTS": "1"}
    return subprocess.run(["git", "-C", str(repo), *args], input=data, env=env,
                          capture_output=True, timeout=GIT_TIMEOUT, check=True).stdout


def _changes(repo: Path, lines: list[bytes]):
    # diff-tree --stdin uses the same parent, child and diff options as the
    # per-file command. NULs delimit commits, not lines in the unified diff.
    for start in range(0, len(lines), HISTORY_BATCH):
        batch = [s for s in lines[start:start + HISTORY_BATCH] if b" " in s]
        parents = dict(s.split() for s in batch)
        raw = _git(repo, "diff-tree", "--stdin", "--pretty=tformat:%x00%H%x00", "-r", "-p",
                   "--diff-filter=M", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames",
                   "--diff-algorithm=myers", "--no-indent-heuristic", "--full-index", "-U3",
                   "--src-prefix=a/", "--dst-prefix=b/", "--", "engine", "rust", "tools",
                   data=b"".join(line + b"\n" for line in batch))
        fields = raw.split(b"\0")
        for commit, body in zip(fields[1::2], fields[2::2], strict=True):
            yield commit.decode(), parents[commit].decode(), body


def _eligible(body: bytes, used: set[str]):
    candidates = []
    for raw in re.split(rb"(?m)(?=^diff --git )", body):
        if not 500 <= len(raw) <= 3000 or b"\n@@ " not in raw:
            continue
        match = re.match(rb"diff --git a/(.+) b/\1\n", raw)
        if not match:
            continue
        path = match[1].decode()
        if path not in used and "test" not in path and path.endswith((".rs", ".py", ".h", ".hip", ".cc")):
            candidates.append((path, raw))
    return sorted(candidates)


@lru_cache(maxsize=4)
def _history(repo: Path, count: int):
    pin = _git(repo, "cat-file", "--batch-check", data=f"{PIN}\n".encode())
    if pin.strip() == f"{PIN} missing".encode():
        return ()
    lines = _git(repo, "rev-list", "--first-parent", "--no-merges", "--parents", "-n", "200", PIN)
    records, used = [], set()
    digest = sha256()
    for commit, parent, body in _changes(repo, lines.splitlines()):
        for path, raw in _eligible(body, used):
            used.add(path)
            digest.update(raw)
            records.append((commit, parent, path, raw.decode()))
            break
        if len(records) == count:
            if digest.hexdigest() != PINS[count]:
                raise ValueError("pinned diff bytes changed")
            return tuple(records)
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        return ()
    raise ValueError("incomplete pinned diff history")


def _synthetic(index: int, seed: int):
    """An explicit stand-in for a checkout without the pinned objects."""
    limit = 10 + int(sha256(f"{seed}:{index}".encode()).hexdigest()[:6], 16) % 10000
    # Eight different corrections, each asked three ways. Hold out two rules
    # for the pilot. Each example separates the old and new expressions.
    rules = (
        ("admit", "units < limit", "units <= limit", limit, "accept a batch at the limit"),
        ("boxes", "units // limit", "-(-units // limit)", limit + 1, "count a partial final box"),
        ("cap", "max(units, limit)", "min(units, limit)", limit + 1, "cap the shipment at capacity"),
        ("balance", "units - limit", "limit - units", 1, "subtract the usage from the initial stock"),
        ("overflow", "units >= limit", "units > limit", limit, "flag only loads above capacity"),
        ("groups", "units / limit", "units // limit", 1, "count only complete groups"),
        ("items", "units + limit", "units * limit", 1, "multiply the packet count by its size"),
        ("loose", "units // limit", "units % limit", 1, "count the loose items after packing"),
        ("available", "limit - units", "max(0, limit - units)", limit + 1, "report no negative stock"),
        ("multiple", "units % limit == 1", "units % limit == 0", limit, "recognize a full load"),
    )
    rule = index % 8 if index < RELEASE else 8 + index % 2
    operation, before, after, example, purpose = rules[rule]
    symbol = f"{operation}_{index:02d}"
    path = f"inventory/{symbol}.py"
    old = (f"def {symbol}(units):\n"
           f"    limit = {limit}\n"
           "    if units < 0:\n"
           "        raise ValueError('negative count')\n"
           f"    return {before}\n")
    new = old.replace(f"return {before}", f"return {after}")
    patch = "".join(unified_diff(old.splitlines(True), new.splitlines(True), f"a/{path}", f"b/{path}"))
    review = (f"{symbol} must {purpose}. The limit is {limit}.",
              f"{symbol}({example}) is a counterexample because the function must {purpose}.",
              f"{symbol} must use `{after}` to {purpose}.")[index % 3]
    return None, None, path, patch, review


def extract_diffs(repo: Path | None = REPO, *, pilot: bool = False, seed: int = 20261227) -> list[dict]:
    """Take one change per path and per commit. Return synthetic sources if history is absent."""
    start, end = (RELEASE, RELEASE + PILOT) if pilot else (0, RELEASE)
    history = ()
    if repo is not None and (repo / ".git").exists() and shutil.which("git"):
        history = _history(repo.resolve(), end)
    selected = []
    for i in range(start, end):
        if history:
            (commit, parent, path, patch), review = history[i], REVIEWS[i]
        else:
            commit, parent, path, patch, review = _synthetic(i, seed)
        symbol = review.split()[0].split("(")[0]
        if symbol not in patch:
            raise ValueError("review does not match the pinned hunk")
        digest = sha256(patch.encode()).hexdigest()
        selected.append(dict(origin="git" if history else "synthetic", commit=commit, parent=parent,
                             path=path, patch=patch, sha256=digest, asset=f"diffs/{digest}.diff",
                             kind=tuple(TASKS)[i % len(TASKS)], symbol=symbol, review=review))
    return selected

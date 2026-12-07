#!/usr/bin/env python3
"""Fill the README first table of a release from a standing eval unit. Standard library only.

  stand_fill.py --unit-out DIR --commit SHA --engine-sha SHA --release vX.Y.Z [--write] [--table-only]
  stand_fill.py --blocks --unit-out DIR --commit SHA --engine-sha SHA --release vX.Y.Z [--write]
  stand_fill.py --slots --release vX.Y.Z          print the table with the named slots of the 12 cells

DIR is the `out` folder of a standing eval unit. The tool
reads the files of its judges: table/cells.json, table/verdict.txt and table/table.md
and stand-load/verdict.json. It refuses, and writes nothing, when:
  - the table verdict is not PASS, or the files name another commit, engine sha256 or release;
  - one of the 12 slots (6 rows x 2 packs) is missing, twice there, not usable, or has no value over 0;
  - the load verdict is not PASS (`--table-only` skips this check and prints that it did);
  - docs/results.tsv has rows of the release already.
Then it adds 12 rows to docs/results.tsv (source `stand-eval:<commit>:table/cells.json`) and makes the README blocks, the
charts and docs/HISTORY.md again with readme_results.py --version <release>. Without --write it prints the rows only.
The values are the gate cells of the unit, rounded as its table.md rounds them.

--blocks fills the other results blocks (all blocks at each engine release): the
by-context charts, the cold 32K prefill point of each pack and the `long` table. It reads the block steps of the unit:
DIR/blocks/verdict.txt, DIR/blocks/summary.json
and DIR/blocks/rows.tsv (written only on a PASS). It
refuses, and writes nothing, when the verdict is not PASS, a file names another commit, engine or release, a row is
missing or extra, or docs/results.tsv has block rows of the release already. The load verdict is not part of it.
"""
import argparse
import csv
import io
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readme_results as rr  # noqa: E402

PACKS = rr.PACKS
# stand_table.py row key -> docs/results.tsv metric (README_TABLE order)
METRIC = {"cold32_ttft_s": "cold32_ttft", "cold130_ttft_s": "cold130_ttft", "resend32_ttft_s": "resend32",
          "dec32_code_tok_s": "dec32_code", "dec32_prose_tok_s": "dec32_prose", "dec4_total_tok_s": "dec4"}
DECODE = {"dec32_code_tok_s", "dec32_prose_tok_s"}
SLOTS = [f"{pack}/{key}" for key in METRIC for pack in PACKS]
MEASURED = re.compile(r"measured ([A-Z][a-z]{2}) (\d{1,2}), (\d{4})")


def slots_table(release):
    """The README first table with the named slot of each cell in place of its value."""
    lines = [f"| {release} | 4.05 pack | 3.05 pack |", "|---|---:|---:|"]
    for key, metric in METRIC.items():
        lines.append(f"| {rr.METRICS[metric][1]} | {{{PACKS[0]}/{key}}} | {{{PACKS[1]}/{key}}} |")
    return "\n".join(lines) + "\n"


def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def same_sha(have, want):
    return isinstance(have, str) and have.lower() == want.lower()


def positive(x):
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def table_files(out):
    table = Path(out) / "table"
    summary = read_json(table / "cells.json")
    try:
        verdict = (table / "verdict.txt").read_text().strip().splitlines()[0]
        table_md = (table / "table.md").read_text()
    except (OSError, IndexError):
        return summary, None, None
    return summary, verdict, table_md


def header_problems(summary, verdict, commit, engine, release):
    if summary is None or verdict is None:
        return ["table: cells.json, verdict.txt or table.md is missing or not readable"]
    found = []
    if not verdict.startswith("VERDICT PASS ") or str(summary.get("verdict", "")).splitlines()[:1] != [verdict]:
        found.append(f"table: the verdict is not PASS: {verdict[:160]}")
    if not same_sha(summary.get("commit"), commit) or f"commit {commit[:12]}" not in verdict:
        found.append(f"table: commit {summary.get('commit')!s:.40} is not {commit}")
    if not same_sha(summary.get("engine_sha"), engine):
        found.append(f"table: engine sha256 {summary.get('engine_sha')!s:.64} is not {engine}")
    if summary.get("release") != release:
        found.append(f"table: release {summary.get('release')} is not {release}")
    return found


def cell_problems(summary):
    cells = summary.get("cells") if isinstance(summary, dict) else None
    if not isinstance(cells, list):
        return ["table: cells.json has no cell list"], {}
    found, by = [], {}
    for c in cells:
        if isinstance(c, dict) and f"{c.get('pack')}/{c.get('row')}" in SLOTS:
            by.setdefault(f"{c['pack']}/{c['row']}", []).append(c)
    for slot in SLOTS:
        got = by.get(slot, [])
        name = slot.replace("/", " ")
        if len(got) != 1:
            found.append(f"{name}: {len(got)} cells (one is needed)")
        elif got[0].get("usable") is not True:
            found.append(f"{name}: not usable: {got[0].get('reason') or 'no reason given'}")
        elif not positive(got[0].get("value")) or type(got[0].get("decimals")) is not int:
            found.append(f"{name}: no value over 0 or no decimals")
    return found, {k: v[0] for k, v in by.items() if len(v) == 1}


def load_problems(out):
    v = read_json(Path(out) / "stand-load/verdict.json")
    if v is None:
        return ["load: stand-load/verdict.json is missing or not readable"]
    return [] if v.get("verdict") == "PASS" else [f"load: the verdict is {v.get('verdict')}, not PASS"]


def problems(out, commit, engine, release, table_only=False):
    """Every reason why the unit output DIR may not fill the README. An empty list is a pass."""
    summary, verdict, _ = table_files(out)
    found = header_problems(summary, verdict, commit, engine, release)
    if summary is not None:
        found = cell_problems(summary)[0] + found
    if not table_only:
        found += load_problems(out)
    return found


# --blocks: the rows that the block steps must give, as (metric, pack, config, context_k).
CTX_K = ("32", "64", "128", "192", "250")
LONG_K = ("250", "490")
BLOCK_KEYS = ({(m, p, "default", k) for m in ("ctx_prefill", "ctx_decode") for p in PACKS for k in CTX_K}
              | {("cold32_prefill", p, "default", "") for p in PACKS}
              | {(m, "4.05", "long", k) for m in ("cold_ttft", "cold_prefill", "dec_code", "dec_tool") for k in LONG_K})
BLOCK_VERDICT = re.compile(r"VERDICT PASS blocks (v\d+\.\d+\.\d+) commit ([0-9a-f]{12}) engine ([0-9a-f]{12})\b")


def key(r):
    return r["metric"], r["pack"], r["config"], r["context_k"]


def block_rows_file(out):
    """The rows of DIR/blocks/rows.tsv (no header, the columns of docs/results.tsv), or None."""
    try:
        text = (Path(out) / "blocks/rows.tsv").read_text()
    except OSError:
        return None
    return list(csv.DictReader(io.StringIO(text), fieldnames=rr.COLUMNS, delimiter="\t", restkey="extra"))


def block_problems(out, commit, engine, release):
    """(every reason why the block steps of the unit output DIR may not fill the README, the rows). An empty list is a pass."""
    b = Path(out) / "blocks"
    summary = read_json(b / "summary.json")
    try:
        verdict = (b / "verdict.txt").read_text().strip().splitlines()[0]
    except (OSError, IndexError):
        verdict = None
    if summary is None or verdict is None:
        return ["blocks: verdict.txt or summary.json is missing or not readable"], []
    found = []
    m = BLOCK_VERDICT.match(verdict)
    if not m:
        found.append(f"blocks: the verdict is not PASS: {verdict[:160]}")
    elif m.groups() != (release, commit[:12], engine[:12]):
        found.append(f"blocks: the verdict names {' '.join(m.groups())}, not {release} {commit[:12]} {engine[:12]}")
    if str(summary.get("verdict", "")).splitlines()[:1] != [verdict]:
        found.append("blocks: the verdict of summary.json is not line 1 of verdict.txt")
    if summary.get("kind") != "blocks":
        found.append(f"blocks: summary.json kind is {summary.get('kind')!r}, not 'blocks'")
    if not same_sha(summary.get("commit"), commit):
        found.append(f"blocks: commit {summary.get('commit')!s:.40} is not {commit}")
    if not same_sha(summary.get("engine_sha"), engine):
        found.append(f"blocks: engine sha256 {summary.get('engine_sha')!s:.64} is not {engine}")
    if summary.get("release") != release:
        found.append(f"blocks: release {summary.get('release')} is not {release}")
    new = block_rows_file(out)
    if new is None:
        return found + ["blocks: rows.tsv is missing (the unit writes it only on a PASS)"], []
    have = [key(r) for r in new]
    for k in sorted(BLOCK_KEYS - set(have)):
        found.append(f"blocks: rows.tsv has no row {' '.join(x for x in k if x)}")
    for k in sorted({k for k in have if k not in BLOCK_KEYS or have.count(k) > 1}):
        found.append(f"blocks: rows.tsv has an extra or double row {' '.join(x for x in k if x)}")
    for r in new:
        name = " ".join(x for x in key(r) if x)
        if r.get("extra") or None in r.values():
            found.append(f"blocks: rows.tsv row {name} does not have the {len(rr.COLUMNS)} columns")
            continue
        part = r["source"].split(":")
        if r["release"] != release or len(part) < 3 or part[0] != "stand-eval" or len(part[1]) < 12 \
                or not commit.startswith(part[1]) or not part[2].startswith("blocks/"):
            found.append(f"blocks: rows.tsv row {name} is not a row of {release} from stand-eval:{commit[:12]}:blocks/")
    return found, new


def measured_date(table_md):
    m = MEASURED.search(table_md or "")
    if not m:
        raise rr.DataError("table.md has no 'measured Mon D, YYYY' date")
    return datetime.strptime(" ".join(m.groups()), "%b %d %Y").date().isoformat()


def rows(cells, commit, release, date):
    """The 12 docs/results.tsv rows of the unit's cells, in README_TABLE order, 4.05 first."""
    out = []
    for key, metric in METRIC.items():
        for pack in PACKS:
            c = cells[f"{pack}/{key}"]
            runs = c.get("repeats") if key in DECODE else c.get("runs")
            texts = c.get("texts") if key in DECODE else 6
            note = "" if key in DECODE or runs == texts else f"{runs} of {texts} texts gave a value"
            out.append(dict(metric=metric, pack=pack, config="default", context_k="", value=f"{c['value']:.{c['decimals']}f}",
                            unit=rr.METRICS[metric][0], release=release, date=date, profile="balanced", runs=str(runs),
                            note=note, source=f"stand-eval:{commit[:12]}:table/cells.json"))
    return out


def tsv(new):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rr.COLUMNS, delimiter="\t", lineterminator="\n")
    for r in new:
        w.writerow(r)
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit-out", help="the out folder of the standing eval unit")
    ap.add_argument("--commit", help="the 40-hex commit that the unit measured")
    ap.add_argument("--engine-sha", help="the 64-hex sha256 of the engine that the unit measured")
    ap.add_argument("--release", required=True, help="vX.Y.Z")
    ap.add_argument("--write", action="store_true", help="write docs/results.tsv and the README view")
    ap.add_argument("--table-only", action="store_true", help="do not check the load verdict")
    ap.add_argument("--slots", action="store_true", help="print the table with the named slots and stop")
    ap.add_argument("--blocks", action="store_true",
                    help="fill the charts, the release point and the long table from DIR/blocks (VISION row 1011)")
    for name, default in (("data", "docs/results.tsv"), ("readme", "README.md"), ("history", "docs/HISTORY.md"), ("img", "docs/img")):
        ap.add_argument(f"--{name}", default=str(rr.ROOT / default))
    args = ap.parse_args(argv)
    if not rr.RELEASE.fullmatch(args.release):
        ap.error("--release needs vX.Y.Z")
    if args.slots:
        print(slots_table(args.release), end="")
        return 0
    if not (args.unit_out and args.commit and re.fullmatch(r"[0-9a-f]{40}", args.commit)
            and args.engine_sha and re.fullmatch(r"[0-9a-f]{64}", args.engine_sha)):
        ap.error("--unit-out, a 40-hex --commit and a 64-hex --engine-sha are needed")
    if args.blocks:
        return fill_blocks(args)
    found = problems(args.unit_out, args.commit, args.engine_sha, args.release, args.table_only)
    try:
        data = rr.load(args.data)
        if any(r["release"] == args.release for r in data):
            found.append(f"data: {args.data} has rows of {args.release} already")
        summary, _, table_md = table_files(args.unit_out)
        new = [] if found else rows(cell_problems(summary)[1], args.commit, args.release, measured_date(table_md))
    except rr.DataError as e:
        found.append(f"data: {e}")
    if found:
        for p in found:
            print(f"REFUSED {p}", file=sys.stderr)
        print(f"STAND FILL REFUSED {args.release}: {len(found)} problem(s); nothing written", file=sys.stderr)
        return 1
    if args.table_only:
        print("NOTE the load verdict was not checked (--table-only)")
    print(tsv(new), end="")
    if not args.write:
        print(f"STAND FILL DRY {args.release}: 12 rows; add --write to write them")
        return 0
    text = Path(args.data).read_text()
    Path(args.data).write_text(text + ("" if text.endswith("\n") else "\n") + tsv(new))
    code = rr.main(["--data", args.data, "--readme", args.readme, "--history", args.history, "--img", args.img,
                    "--version", args.release])
    if code != 0:
        Path(args.data).write_text(text)   # the view was not made: keep the data file as it was
    print(f"STAND FILL {'DONE' if code == 0 else 'FAILED'} {args.release}: 12 rows from commit {args.commit[:12]}")
    return 0 if code == 0 else 2


def fill_blocks(args):
    found, new = block_problems(args.unit_out, args.commit, args.engine_sha, args.release)
    try:
        data = rr.load(args.data)
        old = {key(r) for r in data if r["release"] == args.release} & BLOCK_KEYS
        if old:
            found.append(f"data: {args.data} has {len(old)} block rows of {args.release} already")
    except rr.DataError as e:
        found.append(f"data: {e}")
    if found:
        for p in found:
            print(f"REFUSED {p}", file=sys.stderr)
        print(f"STAND FILL REFUSED {args.release} blocks: {len(found)} problem(s); nothing written", file=sys.stderr)
        return 1
    # The source names the commit with 12 hex, as the table rows do (review LOW 3: the unit's rows.tsv has all 40).
    new = [dict(r, source=":".join(["stand-eval", args.commit[:12], *r["source"].split(":")[2:]])) for r in new]
    print(tsv(new), end="")
    if not args.write:
        print(f"STAND FILL DRY {args.release} blocks: {len(new)} rows; add --write to write them")
        return 0
    text = Path(args.data).read_text()
    Path(args.data).write_text(text + ("" if text.endswith("\n") else "\n") + tsv(new))
    code = 2
    try:
        rr.load(args.data)
        code = rr.main(["--data", args.data, "--readme", args.readme, "--history", args.history, "--img", args.img,
                        "--version", args.release])
    except rr.DataError as e:
        print(f"REFUSED data: {e}", file=sys.stderr)
    finally:
        if code != 0:
            Path(args.data).write_text(text)   # the view was not made: keep the data file as it was
    print(f"STAND FILL {'DONE' if code == 0 else 'FAILED'} {args.release} blocks: {len(new)} rows from commit {args.commit[:12]}")
    return 0 if code == 0 else 2


if __name__ == "__main__":
    sys.exit(main())

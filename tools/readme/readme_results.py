#!/usr/bin/env python3
"""The results blocks of the README, made from docs/results.tsv. Standard library only.

The README is a view of the data file. This tool writes the text between each pair of markers

    <!-- results:start NAME -->  ...  <!-- results:end NAME -->

and tools/readme/readme_charts.py writes the SVG files. Do not edit a block or a chart by hand: `--check` fails when a
committed block or chart differs from the data (a stale number, a hand edit, a new VERSION with an old caption).

The files live in the repository: README.md, docs/LONG_CONTEXT.md, docs/results.tsv,
docs/HISTORY.md, and docs/img/. This script regenerates them from docs/results.tsv and VERSION,
and `--check` verifies that no committed block, chart, history entry, or README budget is stale.

Use:  python3 tools/readme/readme_results.py --version 0.37.0          write the blocks, charts, docs/LONG_CONTEXT.md and docs/HISTORY.md
      python3 tools/readme/readme_results.py --check                   write nothing; exit 1 when one of them is stale
With no --version and no --version-file, the version is the tag of the README clone block.

One row of docs/results.tsv is one measured value:
  metric     row id; the ladder ids are the ones of tools/repro/readme_rows.py
  pack       4.05 or 3.05
  config     default, long or two-long (the names of ./crucible setup --layout)
  context_k  prompt length in thousands of tokens, when the metric has one line per length
  value      the number as measured (empty when the run gave none; the note says why)
  unit       tok/s or s
  release    vX.Y.Z of the engine that ran
  date       YYYY-MM-DD, or YYYY-MM-DD..YYYY-MM-DD for a run series
  profile    balanced or performance (the platform power profile)
  runs       runs in the median
  note       what a reader must know about this one value
  source     the record that holds the value
"""
import argparse
import csv
import re
import sys
from datetime import date as Date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
COLUMNS = ["metric", "pack", "config", "context_k", "value", "unit", "release", "date", "profile", "runs", "note", "source"]
PACKS = ("4.05", "3.05")
CONFIGS = ("default", "long", "two-long")
METRICS = {  # id: (unit, label). The first block is tools/repro/readme_rows.py ROWS.
    "cold32_ttft": ("s", "Cold 32K prompt: first token"),
    "cold32_prefill": ("tok/s", "Cold 32K prompt: prefill"),
    "cold130_ttft": ("s", "Cold 130K prompt: first token"),
    "cold130_prefill": ("tok/s", "Cold 130K prompt: prefill"),
    "resend32": ("s", "Same 32K prompt again: first token"),
    "dec32_code": ("tok/s", "Decode at 32K, 1 session, code"),
    "dec32_prose": ("tok/s", "Decode at 32K, 1 session, prose"),
    "dec4": ("tok/s", "Decode, 4 sessions, total"),
    "d3": ("tok/s", "Serial decode, no speculation"),
    "ctx_prefill": ("tok/s", "Cold prefill by context length"),
    "ctx_decode": ("tok/s", "Decode by context length"),
    "cold_ttft": ("s", "Cold prompt: first token"),
    "cold_prefill": ("tok/s", "Cold prompt: prefill"),
    "dec_code": ("tok/s", "Decode, code"),
    "dec_tool": ("tok/s", "Decode, tool call"),
}
LADDER = ["cold32_ttft", "cold32_prefill", "cold130_ttft", "cold130_prefill", "resend32", "dec32_code", "dec32_prose", "dec4", "d3"]
README_TABLE = ["cold32_ttft", "cold130_ttft", "resend32", "dec32_code", "dec32_prose", "dec4"]
LONG_TABLE = ["cold_ttft", "cold_prefill", "dec_code"]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
RELEASE = re.compile(r"v\d+\.\d+\.\d+")
DAY = r"\d{4}-\d{2}-\d{2}"
# The chart by release shows the newest 8 releases: at 15 px a label is about 41 px, and 9 points give 36 px a point.
CHART_RELEASES = 8
IMG_WIDTH = 412  # two charts side by side in the 838 px of the GitHub page; one below the other on a phone


class DataError(Exception):
    pass


def load(path):
    """The rows of the data file, checked. A bad row stops the tool: a README cannot be made from it."""
    with open(path, newline="") as f:
        lines = [line for line in f if not line.startswith("#")]
    reader = csv.DictReader(lines, delimiter="\t")
    if reader.fieldnames != COLUMNS:
        raise DataError(f"{path}: the columns must be {COLUMNS}")
    rows, seen = [], set()
    for n, r in enumerate(reader, 2):
        def bad(why):
            raise DataError(f"{path}: data row {n - 1} ({r['metric']} {r['pack']} {r['release']}): {why}")
        if r["metric"] not in METRICS:
            bad("unknown metric")
        if r["unit"] != METRICS[r["metric"]][0]:
            bad("the unit is not the unit of the metric")
        if r["pack"] not in PACKS or r["config"] not in CONFIGS or r["profile"] not in ("balanced", "performance"):
            bad("unknown pack, config or profile")
        if not RELEASE.fullmatch(r["release"]) or not re.fullmatch(rf"{DAY}(\.\.{DAY})?", r["date"]):
            bad("bad release or date")
        if r["value"]:
            try:
                float(r["value"])
            except ValueError:
                bad("the value is not a number")
        elif not r["note"]:
            bad("an empty value needs a note")
        if r["runs"] and not r["runs"].isdigit():
            bad("runs is not a number")
        if r["context_k"] and not r["context_k"].isdigit():
            bad("context_k is not a number")
        if not r["source"]:
            bad("no source")
        key = (r["metric"], r["pack"], r["config"], r["context_k"], r["release"])
        if key in seen:
            bad("the same value is there twice")
        seen.add(key)
        rows.append(r)
    return rows


def vkey(release):
    return tuple(int(x) for x in release.lstrip("v").split("."))


def day(text):
    y, m, d = (int(x) for x in text.split("-"))
    return Date(y, m, d)


def span(rows):
    """(first day, last day) of the rows."""
    days = [day(p) for r in rows for p in r["date"].split("..")]
    return min(days), max(days)


def date_words(rows):
    a, b = span(rows)
    if a == b:
        return f"{MONTHS[a.month - 1]} {a.day}, {a.year}"
    if a.year == b.year and a.month == b.month:
        return f"{MONTHS[a.month - 1]} {a.day} to {b.day}, {a.year}"
    return f"{MONTHS[a.month - 1]} {a.day} to {MONTHS[b.month - 1]} {b.day}, {b.year}"


def show(value):
    """The number as measured, with a comma for the thousands."""
    whole, _, frac = value.partition(".")
    return f"{int(whole):,}" + (f".{frac}" if frac else "")


def cell(r):
    return f"{show(r['value'])} {r['unit']}" if r["value"] else "no value"


def pick(rows, **want):
    return [r for r in rows if all(r[k] == v for k, v in want.items())]


def newest(rows):
    """The rows of the newest release in the list (a block shows one release)."""
    top = max((r["release"] for r in rows), key=vkey)
    return top, [r for r in rows if r["release"] == top]


def newest_whole(rows, metrics):
    """(release, rows) of the newest release that has every metric of a table for both packs.
    A release with a part of the rows does not replace a whole table: its rows show in docs/HISTORY.md only."""
    need = {(m, p) for m in metrics for p in PACKS}
    for release in sorted({r["release"] for r in rows}, key=vkey, reverse=True):
        sel = [r for r in rows if r["release"] == release and r["metric"] in metrics]
        if {(r["metric"], r["pack"]) for r in sel} == need:
            return release, sel
    raise DataError(f"no release has all of {metrics} for both packs")


def newest_lines(rows):
    """(release, rows, lengths) of the newest release in which both packs have a value at the same context lengths."""
    for release in sorted({r["release"] for r in rows}, key=vkey, reverse=True):
        sel = [r for r in rows if r["release"] == release and r["value"]]
        lengths = [sorted(int(r["context_k"]) for r in sel if r["pack"] == pack) for pack in PACKS]
        if lengths[0] and lengths[0] == lengths[1]:
            return release, sel, lengths[0]
    raise DataError("no release has a line for both packs at the same context lengths")


def one(rows, what):
    values = {r[what] for r in rows}
    if len(values) != 1:
        raise DataError(f"one block mixes {what}: {sorted(values)}")
    return values.pop()


def fresh(release, version):
    """Positive provenance policy: captions state the measured release directly without negative-status churn."""
    return ""


def runs_words(rows):
    n = one(rows, "runs")
    return "1 run" if n == "1" else f"median of {n} runs"


STAND = "stand-eval:"   # the source of the rows that tools/readme/stand_fill.py writes from the standing eval unit
DECODE_ROWS = ("dec32_code", "dec32_prose")


def method_words(rows):
    """How the cells of the table were made. Rows of the standing eval unit use the median of the
    texts, and for decode the mean of the texts, each the mean of its runs."""
    if not any(r["source"].startswith(STAND) for r in rows):
        return runs_words(rows)
    if not all(r["source"].startswith(STAND) for r in rows):
        raise DataError("one table mixes rows of the standing eval unit with other rows")
    texts = max(int(r["runs"]) for r in rows if r["metric"] not in DECODE_ROWS)
    repeats = min(int(r["runs"]) for r in rows if r["metric"] in DECODE_ROWS)
    return f"median of {texts} texts (decode: mean, {repeats} runs a text)"


def chart_specs(rows, version):
    specs = []
    for metric, name, title, digits in (("ctx_prefill", "prefill-by-context", "Cold prefill by context length", 0),
                                        ("ctx_decode", "decode-by-context", "Decode by context length", 1)):
        release, sel, xs = newest_lines(pick(rows, metric=metric, config="default"))
        series = [(f"{pack} bpw", [float(r["value"]) for r in sorted(pick(sel, pack=pack), key=lambda r: int(r["context_k"]))])
                  for pack in PACKS]
        sub = f"{release} · {date_words(sel)} · {'median of ' if metric == 'ctx_prefill' else ''}{one(sel, 'runs')} runs"
        specs.append({"file": name, "title": title, "subtitle": sub, "unit": "tok/s", "x_title": "context length (tokens)",
                      "xs": xs, "x_labels": [f"{x}K" for x in xs], "series": series, "digits": digits,
                      "release": release, "rows": sel,
                      "alt": alt_text(title, series, [f"{x}K" for x in xs], digits, f"{release}, {date_words(sel)}")})
    sel = pick(rows, metric="cold32_prefill", config="default")
    both = set.intersection(*({r["release"] for r in sel if r["pack"] == pack and r["value"]} for pack in PACKS))
    releases = sorted(both, key=vkey)   # a release with one pack only shows in docs/HISTORY.md, not in the chart
    releases = releases[-CHART_RELEASES:]   # the older releases show in docs/HISTORY.md only
    sel = [r for r in sel if r["release"] in releases]
    series = [(f"{pack} bpw", [float(pick(sel, pack=pack, release=x)[0]["value"]) for x in releases]) for pack in PACKS]
    minor = [x.rsplit(".", 1)[0] for x in releases]
    labels = [m if minor.count(m) == 1 else x for m, x in zip(minor, releases)]   # vX.Y, or vX.Y.Z when two share vX.Y
    title = "Cold prefill of a 32K prompt, by release"
    specs.append({"file": "prefill-by-release", "title": title, "subtitle": f"{date_words(sel)} · {runs_words(sel)}",
                  "unit": "tok/s", "x_title": "release", "xs": list(range(len(releases))), "x_labels": labels,
                  "series": series, "digits": 0, "release": releases[-1], "rows": sel,
                  "alt": alt_text(title, series, releases, 0, date_words(sel))})
    return specs


def alt_text(title, series, labels, digits, when):
    parts = [f"{name} from {vals[0]:,.{digits}f} at {labels[0]} to {vals[-1]:,.{digits}f} at {labels[-1]}" for name, vals in series]
    return f"Line chart: {title}, in tokens per second: " + "; ".join(parts) + f". {when}."


def picture(spec, img_prefix="docs/img"):
    base = f"{img_prefix}/{spec['file']}"
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="{base}-dark.svg">'
            f'<img src="{base}-light.svg" width="{IMG_WIDTH}" alt="{spec["alt"]}"></picture>')


def sweep_block(sweep_path):
    """Rendered README sweep charts block from docs/results.json."""
    import readme_charts
    sweep = readme_charts.load_sweep(sweep_path)
    specs = {s["file"]: s for s in readme_charts.sweep_specs(sweep)}
    rel = sweep["release"]
    when = readme_charts._sweep_date_words(sweep["date"])
    c1 = specs["sweep-decode-c1"]
    batch = specs["sweep-decode-batch"]
    pf = specs["sweep-prefill-16k"]
    return "\n".join([
        "<p>", picture(c1), picture(batch), "</p>", "",
        "<p>", picture(pf), "</p>", "",
        f"<sub>As of {rel} ({when}): Radeon 8060S, ROCm {sweep['rocm_runtime']}, {sweep['platform_profile']} profile.</sub>",
    ])


def blocks(rows, version, sweep_path=None):
    """{block name: text} for the README and docs/LONG_CONTEXT.md."""
    specs = {s["file"]: s for s in chart_specs(rows, version)}
    out = {}
    a, b = specs["prefill-by-context"], specs["decode-by-context"]
    both = a["rows"] + b["rows"]
    release = one(both, "release")
    out["charts"] = "\n".join([
        "<p>", picture(a), picture(b), "</p>", "",
        f"<sub>As of {release} ({date_words(both)}): 1 session, {one(both, 'config')}, {one(both, 'profile')}.</sub>"])

    release, sel = newest_whole(pick(rows, config="default"), README_TABLE)
    lines = [f"| {release} | 4.05 pack | 3.05 pack |", "|---|---:|---:|"]
    noted = []   # a cell with a note (for example 5 of 6 texts gave a value) is not what the caption says: mark it
    for metric in README_TABLE:
        picked = [pick(sel, metric=metric, pack=p)[0] for p in PACKS]
        noted += [r for r in picked if r["note"]]
        cells = [cell(r) + (" ¹" if r["note"] else "") for r in picked]
        lines.append(f"| {METRICS[metric][1]} | {cells[0]} | {cells[1]} |")
    lines += ["", f"<sub>As of {release} ({date_words(sel)}): {method_words(sel)}, {one(sel, 'profile')}.</sub>"]
    if noted:
        lines += ["", "<sub>¹ " + "; ".join(f"{r['pack']} pack, {METRICS[r['metric']][1]}: {r['note']}" for r in noted)
                  + ".</sub>"]
    out["table"] = "\n".join(lines)

    c = specs["prefill-by-release"]
    out["releases"] = "\n".join([
        "<p>", picture(c), "</p>", "",
        f"<sub>Through {c['release']} ({date_words(c['rows'])}): each release at its own settings, {one(c['rows'], 'profile')}.</sub>"])

    release, sel = newest(pick(rows, config="long"))
    sel = [r for r in sel if r["metric"] in LONG_TABLE]
    lengths = sorted({int(r["context_k"]) for r in sel})
    pack = one(sel, "pack")
    head = [f"{k},000 tokens" + (" (YaRN)" if k * 1000 > 262144 else "") for k in lengths]
    lines = [f"| `long`, {pack} pack | " + " | ".join(head) + " |", "|---|" + "---:|" * len(lengths)]
    for metric in LONG_TABLE:
        cells = [cell(pick(sel, metric=metric, context_k=str(k))[0]) for k in lengths]
        lines.append(f"| {METRICS[metric][1]} | " + " | ".join(cells) + " |")
    lines += ["", f"<sub>As of {release} ({date_words(sel)}): {runs_words(sel)}, {one(sel, 'profile')} power profile.</sub>"]
    out["long"] = "\n".join(lines)

    out["clone"] = "\n".join(["```sh", f"git clone --branch v{version} https://github.com/jaedync/crucible-strix-halo.git",
                              "cd crucible-strix-halo", "./crucible setup", "```"])
    if sweep_path is not None and Path(sweep_path).is_file():
        out["sweep"] = sweep_block(sweep_path)
    return out


CLONE = re.compile(r"git clone --branch v(\d+\.\d+\.\d+) ")


def clone_version(readme_text):
    m = CLONE.search(readme_text)
    if not m:
        raise DataError("the README has no clone block with a tag; give --version")
    return m.group(1)


# A false rule that no public page may state, in any words: that a speed change merges
# only when its tokens are bit-equal. Some speed changes are not bitwise equal and are on by default
# (docs/how-it-got-fast.md); a lossy change passes the KL, top-1 and long-context checks instead.
BIT_EQUAL = re.compile(r"\b(?:bitwise|byte-identical|bit-identical|bit-equal|bitwise-equal|identical tokens|same bits)\b", re.I)
MERGE = re.compile(r"\bmerges?\b", re.I)
SENTENCE = re.compile(r"(?<=[.!?:])\s+")


def claim_problems(text, name):
    """Every sentence of TEXT (a Markdown page called NAME) that says a change merges only on bit-equal tokens."""
    flat = " ".join(text.split())
    return [f"claim: {name}: a change does not need bit-equal tokens to merge: {line[:160]}"
            for line in SENTENCE.split(flat) if MERGE.search(line) and BIT_EQUAL.search(line)]


HISTORY_ONLY_BLOCKS = ("charts", "releases", "table")


def render_targets(readme, long_doc, rows, version, sweep_path=None):
    """Map of {path: rendered_text} for README.md and (when `long` moved out of README) docs/LONG_CONTEXT.md.
    Historical Flash-Next blocks (charts, releases, table) render into README.md only when their markers remain there;
    otherwise docs/HISTORY.md holds them."""
    if sweep_path is None:
        candidate = Path(readme).resolve().parent / "docs/results.json"
        if candidate.is_file():
            sweep_path = candidate
    made = blocks(rows, version, sweep_path=sweep_path)
    readme_text = readme.read_text()
    readme_blocks = {"clone": made["clone"]}
    if "sweep" in made and "<!-- results:start sweep -->" in readme_text:
        readme_blocks["sweep"] = made["sweep"]
    for name in HISTORY_ONLY_BLOCKS:
        if f"<!-- results:start {name} -->" in readme_text:
            readme_blocks[name] = made[name]
    if "<!-- results:start long -->" in readme_text:
        readme_blocks["long"] = made["long"]
        return {readme: render(readme_text, readme_blocks, target=readme.name)}
    out = {readme: render(readme_text, readme_blocks, target=readme.name)}
    if long_doc is None or not long_doc.exists():
        raise DataError("the README has no 'long' marker and docs/LONG_CONTEXT.md is missing")
    long_target = f"{long_doc.parent.name}/{long_doc.name}" if long_doc.parent.name == "docs" else long_doc.name
    out[long_doc] = render(long_doc.read_text(), {"long": made["long"]}, target=long_target)
    return out


def view_problems(root, version):
    """Every reason why the README view of the tree ROOT is not the one that docs/results.tsv and VERSION give.
    The export calls this on the public tree. An empty list is a pass."""
    import readme_budget
    import readme_charts
    root = Path(root)
    readme = root / "README.md"
    sweep_path = root / "docs/results.json"
    try:
        rows = load(root / "docs/results.tsv")
        text = readme.read_text()
        want = render_targets(readme, root / "docs/LONG_CONTEXT.md", rows, version, sweep_path=sweep_path)
        want[root / "docs/HISTORY.md"] = history(rows, version)
        for name, svg in readme_charts.files(rows, version, sweep_path=sweep_path).items():
            want[root / "docs/img" / name] = svg
    except (DataError, OSError) as e:
        return [f"the view cannot be made: {e}"]
    problems = [f"stale: {p.relative_to(root)} differs from docs/results.tsv and VERSION {version} "
                f"(run tools/readme/readme_results.py --version {version})"
                for p, t in want.items() if not p.exists() or p.read_text() != t]
    problems += [f"budget: {p}" for p in readme_budget.measure(text)["problems"]]
    problems += [f"budget: {p}" for p in readme_budget.ratchet(text)]
    for page in [readme] + sorted((root / "docs").rglob("*.md")):
        problems += claim_problems(page.read_text(), str(page.relative_to(root)))
    return problems


# --- every results block shows the newest engine change --------------------------------------------------------------
#
# docs/releases.tsv has one row for each public release: release, date, engine_tree (the engine identity below) and kind
# (`release`, or `fix` for a release that fixes a public issue). release.py writes the row of a tag at the cut.
# The engine identity is the sha256 of the sorted (path, git blob) list of the files under engine/, without
# engine/cli/version.h and without the *.md files. A release with a new engine identity must refresh every block.

RELEASE_COLUMNS = ["release", "date", "engine_tree", "kind"]
KINDS = ("release", "fix")
RESULT_BLOCKS = ("table", "charts", "releases", "long")   # the blocks that show a measured release (not `clone`)
VERSION_FILE = "engine/cli/version.h"


def load_releases(path):
    """The rows of docs/releases.tsv in release order, checked. A bad row stops the check."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            lines = [line for line in f if not line.startswith("#")]
    except UnicodeDecodeError as e:
        raise DataError(f"{path}: the file is not UTF-8 text (byte {e.start}: {e.reason})") from e
    reader = csv.DictReader(lines, delimiter="\t")
    if reader.fieldnames != RELEASE_COLUMNS:
        raise DataError(f"{path}: the columns must be {RELEASE_COLUMNS}")
    rows, seen = [], set()
    for n, r in enumerate(reader, 1):
        def bad(why):
            raise DataError(f"{path}: data row {n} ({r.get('release')}): {why}")
        if not RELEASE.fullmatch(r["release"] or "") or not re.fullmatch(DAY, r["date"] or ""):
            bad("bad release or date")
        if not re.fullmatch(r"[0-9a-f]{64}", r["engine_tree"] or ""):
            bad("engine_tree is not a 64-hex sha256")
        if r["kind"] not in KINDS:
            bad(f"kind must be one of {KINDS}")
        if r["release"] in seen:
            bad("the release is there twice")
        seen.add(r["release"])
        rows.append({c: r[c] for c in RELEASE_COLUMNS})
    return sorted(rows, key=lambda r: vkey(r["release"]))


def tree_digest(pairs):
    """The engine identity of a list of (path, git blob sha1) pairs."""
    import hashlib
    text = "".join(f"{path}\t{blob}\n" for path, blob in sorted(pairs))
    return hashlib.sha256(text.encode()).hexdigest()


def is_engine_file(rel):
    """True for a path that the engine identity counts: under engine/, not the version file, not a note. Every other file
    counts as `git ls-tree -r` lists it, including any Python cache file."""
    return rel.startswith("engine/") and rel != VERSION_FILE and not rel.endswith(".md")


def blob_sha1(data):
    """The git blob sha1 of the bytes DATA."""
    import hashlib
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def engine_tree_of(files):
    """The engine identity of a {path: bytes} map (for example the files that an export writes)."""
    return tree_digest([(rel, blob_sha1(data)) for rel, data in files.items() if is_engine_file(rel)])


def engine_files(root):
    """[(path, git blob sha1)] of the engine source files under ROOT/engine (the version file and notes left out), as
    `git ls-tree -r` of the same files gives them: a symlink (also one to a folder) is one blob of its target text and
    is not followed. A Python cache file (`*.pyc`, `__pycache__/`) is refused with DataError: git can track one, and a
    folder cannot tell a tracked one from one that a run left behind, so the two identities could differ."""
    import os
    root = Path(root)
    out = []
    for dirpath, dirnames, filenames in os.walk(root / "engine"):
        links = [d for d in dirnames if (Path(dirpath) / d).is_symlink()]
        dirnames[:] = [d for d in dirnames if d not in links]
        for name in filenames + links:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            if name.endswith(".pyc") or "/__pycache__/" in rel:   # an empty cache folder is no file: git has none
                raise DataError(f"{rel}: a Python cache file under engine/; the engine identity of this folder and of git "
                                "can differ: delete it (or the folder) and run the check again")
            if not is_engine_file(rel):
                continue
            data = os.readlink(p).encode() if p.is_symlink() else p.read_bytes()
            out.append((rel, blob_sha1(data)))
    return out


def engine_tree(root):
    """The engine identity of the tree ROOT: equal to tree_digest of `git ls-tree -r <ref> -- engine` of that tree."""
    return tree_digest(engine_files(root))


def block_releases(rows, version):
    """{block name: the release that the block shows}, by the same rules as blocks()."""
    specs = {s["file"]: s for s in chart_specs(rows, version)}
    charts = specs["prefill-by-context"]["rows"] + specs["decode-by-context"]["rows"]
    return {"table": newest_whole(pick(rows, config="default"), README_TABLE)[0],
            "charts": one(charts, "release"),
            "releases": specs["prefill-by-release"]["release"],
            "long": newest(pick(rows, config="long"))[0]}


def engine_floor(releases, tree, version):
    """The oldest release that a block of VERSION (engine identity TREE) may show.
    That is the first release of the last unbroken run of releases with this engine identity (the release itself when
    its engine is new). For a release of kind `fix` (its row in RELEASES) the floor goes one engine change further back."""
    v = "v" + version.strip().removeprefix("v")
    own = next((r for r in releases if r["release"] == v), None)
    chain = [(v, tree)] + [(r["release"], r["engine_tree"])
                           for r in sorted(releases, key=lambda r: vkey(r["release"]), reverse=True)
                           if vkey(r["release"]) < vkey(v)]
    runs = []   # each run: the releases of one engine identity, newest first
    for name, t in chain:
        if runs and runs[-1][1] == t:
            runs[-1][0].append(name)
        else:
            runs.append(([name], t))
    back = 1 if own is not None and own["kind"] == "fix" and len(runs) > 1 else 0
    return runs[back][0][-1]


def freshness_problems(rows, version, floor):
    """One problem for each results block that shows a release older than FLOOR. An empty list is a pass."""
    return [f"blocks: README block {name} shows {shown}; the newest engine change is {floor}"
            for name, shown in block_releases(rows, version).items() if vkey(shown) < vkey(floor)]


def blocks_report(root, version):
    """The block check of the tree ROOT (docs/results.tsv, docs/releases.tsv, engine/). `problems` is empty on a pass.
    `kinds` holds one word for each problem, in the same order: no_check (the check cannot run), identity (the
    releases.tsv row of the release names another engine tree), or behind (a block older than the newest engine change)."""
    root = Path(root)
    version = version.strip().removeprefix("v")
    report = {"version": version, "engine_tree": None, "kind": None, "floor": None, "blocks": {}, "problems": [], "kinds": []}
    try:
        rows = load(root / "docs/results.tsv")
        releases = load_releases(root / "docs/releases.tsv")
        tree = engine_tree(root)
        own = next((r for r in releases if r["release"] == f"v{version}"), None)
        floor = engine_floor(releases, tree, version)
        report.update(engine_tree=tree, kind=own["kind"] if own else "release", floor=floor,
                      blocks=block_releases(rows, version))
    except (DataError, OSError, ValueError) as e:   # ValueError: a data file that is not UTF-8 text
        report.update(problems=[f"blocks: the check cannot run: {e}"], kinds=["no_check"])
        return report
    if own is not None and own["engine_tree"] != tree:
        report["problems"].append(f"blocks: docs/releases.tsv row v{version} names engine_tree {own['engine_tree'][:16]}; "
                                  f"this tree has {tree[:16]} (run tools/readme/readme_results.py --engine-tree <tree>)")
        report["kinds"].append("identity")
    behind = freshness_problems(rows, version, floor)
    report["problems"] += behind
    report["kinds"] += ["behind"] * len(behind)
    return report


MARK = re.compile(r"(<!-- results:start (\S+) -->\n)(.*?)(<!-- results:end \2 -->)", re.S)


def render(text, made, target="README.md"):
    """Render TARGET text with every block made again. A marker with no block, or a block with no marker, is an error."""
    used = set()

    def swap(m):
        name = m.group(2)
        if name not in made:
            raise DataError(f"{target} has a block that this tool does not make: {name}")
        used.add(name)
        return m.group(1) + made[name] + "\n" + m.group(4)

    new = MARK.sub(swap, text)
    if used != set(made):
        raise DataError(f"{target} has no markers for: {sorted(set(made) - used)}")
    return new


def history(rows, version=None):
    """docs/HISTORY.md: every value of the data file, by pack and release, plus historical Flash-Next charts."""
    specs = {s["file"]: s for s in chart_specs(rows, version or "0.0.0")}
    a, b, c = specs["prefill-by-context"], specs["decode-by-context"], specs["prefill-by-release"]
    both = a["rows"] + b["rows"]
    out = ["# Results history", "",
           "Made from [results.tsv](results.tsv) by the release tooling. Do not edit it by hand.",
           "Method and caveats: [Results](RESULTS.md). Each release ran with the settings of its own time.",
           "[Results](RESULTS.md#release-ladder) has every ladder run of each build. Where a release ran more than once, this",
           "page holds the run of the date in its row.", "",
           "## Qwen3.8-Flash-Next charts", "",
           "<p>", picture(a, img_prefix="img"), picture(b, img_prefix="img"), "</p>", "",
           f"<sub>As of {one(both, 'release')} ({date_words(both)}): 1 session, {one(both, 'config')}, {one(both, 'profile')}.</sub>", "",
           "<p>", picture(c, img_prefix="img"), "</p>", "",
           f"<sub>Through {c['release']} ({date_words(c['rows'])}): each release at its own settings, {one(c['rows'], 'profile')}.</sub>", ""]
    ladder = [r for r in rows if r["metric"] in LADDER and r["config"] == "default"]
    for pack in PACKS:
        out += [f"## Release ladder, {pack} bpw pack", "",
                "| Release | Measured | " + " | ".join(f"{METRICS[m][1]} ({METRICS[m][0]})" for m in LADDER) + " |",
                "|---|---|" + "---:|" * len(LADDER)]
        for release in sorted({r["release"] for r in ladder if r["pack"] == pack}, key=vkey, reverse=True):
            sel = pick(ladder, pack=pack, release=release)
            cells = []
            for m in LADDER:
                r = pick(sel, metric=m)
                cells.append("" if not r else (show(r[0]["value"]) if r[0]["value"] else "no value") + (" ¹" if r[0]["note"] else ""))
            out.append(f"| {release} | {date_words(sel)} | " + " | ".join(cells) + " |")
        out.append("")
    for metric in ("ctx_prefill", "ctx_decode"):
        sel = pick(rows, metric=metric, config="default")
        xs = sorted({int(r["context_k"]) for r in sel})
        out += [f"## {METRICS[metric][1]} (tok/s)", "",
                "| Pack | Release | Measured | " + " | ".join(f"{x}K" for x in xs) + " |", "|---|---|---|" + "---:|" * len(xs)]
        for pack in PACKS:
            for release in sorted({r["release"] for r in sel if r["pack"] == pack}, key=vkey, reverse=True):
                line = pick(sel, pack=pack, release=release)
                by = {int(r["context_k"]): show(r["value"]) for r in line}
                out.append(f"| {pack} | {release} | {date_words(line)} | " + " | ".join(by.get(x, "") for x in xs) + " |")
        out.append("")
    sel = pick(rows, config="long")
    out += ["## Long context (configuration `long`)", "", "| Release | Pack | Measured | Row | Tokens | Value |", "|---|---|---|---|---:|---:|"]
    for r in sel:
        out.append(f"| {r['release']} | {r['pack']} | {date_words([r])} | {METRICS[r['metric']][1]} | {r['context_k']},000 | {cell(r)} |")
    notes = [r for r in rows if r["note"]]
    out += ["", "¹ Notes:", ""] + [f"- {r['release']}, {r['pack']} pack, {METRICS[r['metric']][1]}"
                                   + (f", {r['context_k']}K" if r["context_k"] else "") + f": {r['note']}" for r in notes]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(ROOT / "docs/results.tsv"))
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    ap.add_argument("--long-doc", default=None, help="path to docs/LONG_CONTEXT.md (default: next to --readme)")
    ap.add_argument("--history", default=str(ROOT / "docs/HISTORY.md"))
    ap.add_argument("--img", default=str(ROOT / "docs/img"))
    ap.add_argument("--version-file", help="a VERSION file (the public tree has one)")
    ap.add_argument("--version", help="the release, for example 0.37.0")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 when a block, a chart or the history is stale")
    ap.add_argument("--engine-tree", metavar="TREE", help="print the engine identity of the tree TREE (its engine/ folder) and stop")
    args = ap.parse_args(argv)
    if args.engine_tree:
        print(engine_tree(args.engine_tree))
        return 0
    import readme_charts
    try:
        rows = load(args.data)
        readme = Path(args.readme)
        long_doc = Path(args.long_doc) if args.long_doc else readme.parent / "docs/LONG_CONTEXT.md"
        version = args.version or (Path(args.version_file).read_text() if args.version_file else clone_version(readme.read_text()))
        version = version.strip().removeprefix("v")
        sweep_path = Path(args.data).resolve().parent / "results.json"
        want = render_targets(readme, long_doc, rows, version, sweep_path=sweep_path)
        want[Path(args.history)] = history(rows, version)
        for name, text in readme_charts.files(rows, version, sweep_path=sweep_path).items():
            want[Path(args.img) / name] = text
    except DataError as e:
        print(f"readme_results: {e}", file=sys.stderr)
        return 2
    stale = [p for p, text in want.items() if not p.exists() or p.read_text() != text]
    if args.check:
        for p in stale:
            print(f"stale: {p} differs from {args.data} (run tools/readme/readme_results.py --version X)", file=sys.stderr)
        return 1 if stale else 0
    for p in stale:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(want[p])
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Check numbers.tsv: every number of the README has a row, and the public line of each row holds that number.

Use:  python3 tools/readme/check_numbers.py README.md tools/readme/numbers.tsv docs/results.tsv .
          [--tree TAG=DIR]... [--evidence FILE]...
PUBLIC_TREE is a checkout of the tag that the source column names (for example v0.37.0). `--tree TAG=DIR` gives the checkout
of one more tag: a source of that tag reads DIR, and a source of a tag with no `--tree` reads PUBLIC_TREE. Standard library only.
A token is a date, or a word with a digit in it, outside comments, link addresses and tag attributes (alt text counts).

Sources:
- A tag source `vX.Y.Z:FILE:LINE` names a line of PUBLIC_TREE. That line must hold the value (or the needle).
- A unit source (any other source, for example `stand-eval:<commit>:table/cells.json` or `chart-0380:unit-out/sum/g38.json`)
  names the files of a measurement unit. It has no public line. It is valid when an evidence FILE names it:
  - a report names it when its text holds the full source;
  - a status file `<unit>[-<commit>]-unit.status` names it when its unit is the unit of the source, and, when the source has a
    commit part (a hex word of 7 or more digits after the unit), the commit of the file name and of each `COMMIT: <sha>`,
    `COMMIT: tree <sha>` and `COMMIT: subject <sha>` line start the same as that commit part (`COMMIT: tools` is the
    commit of the unit tools, so it does not count).
  A numbers.tsv row with a unit source and kind "measured" or "chart point" must also show the value of a results.tsv row with
  that source. The tool does not read the unit files: the fill tools (stand_fill.py, chart_fill_rows.py) checked the values.
"""
import csv
import re
import sys
from pathlib import Path

DATE = re.compile(r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2}(?: to (?:[A-Z][a-z]{2} )?\d{1,2})?, \d{4}")
STRIP = ".,;:()[]{}'\"*`|\\<>!?"
TAG = re.compile(r"v\d+\.\d+\.\d+")
HEX = re.compile(r"[0-9a-f]{7,40}")
STATUS = re.compile(r"(?P<unit>.+?)(?:-(?P<commit>[0-9a-f]{7,40}))?-unit\.status")


def tokens(text):
    """The number tokens of README text, in order, without repeats."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r'alt="([^"]*)"', r"> \1 <", text)
    text = re.sub(r"\]\([^)]*\)", "] ", text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    out = DATE.findall(text)
    text = DATE.sub(" ", text)
    for word in text.split():
        word = word.strip(STRIP)
        if re.search(r"\d", word):
            out.append(word)
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def is_tag(source):
    return bool(TAG.fullmatch(source.split(":", 1)[0]))


def shown(value):
    """A results.tsv value as the README and the public tables show it (1888 -> 1,888)."""
    whole, _, frac = value.partition(".")
    return f"{int(whole):,}" + (f".{frac}" if frac else "")


def names(path, text, source):
    """True when the evidence file (a unit report or a unit status file) names the unit source."""
    if source in text:
        return True
    m = STATUS.fullmatch(path.name)
    if not m:
        return False
    unit, _, rest = source.partition(":")
    if m["unit"] != unit:
        return False
    part = rest.split(":", 1)[0]
    if not (":" in rest and HEX.fullmatch(part)):
        return m["commit"] is None
    commits = [m["commit"]] if m["commit"] else []
    for line in text.splitlines():
        words = line.split()
        if words[:1] == ["COMMIT:"] and (len(words) == 2 or words[1:2] in (["tree"], ["subject"])):
            commits.append(words[-1])
    return bool(commits) and all(c[:len(part)] == part[:len(c)] for c in commits)


def parse(argv):
    paths, evidence, trees = [], [], {}
    it = iter(argv)
    for a in it:
        if a == "--evidence":
            evidence.append(Path(next(it)))
        elif a == "--tree":
            tag, _, d = next(it).partition("=")
            trees[tag] = Path(d)
        else:
            paths.append(Path(a))
    if len(paths) != 4:
        raise SystemExit("use: check_numbers.py README NUMBERS DATA PUBLIC_TREE [--tree TAG=DIR]... [--evidence FILE]...")
    return paths, evidence, trees


def main(argv):
    (readme, numbers, data, tree), evidence, trees = parse(argv)
    texts = [(e, e.read_text()) for e in evidence]
    bad = []
    with open(numbers, newline="") as f:
        rows = list(csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t"))
    have = {r["token"] for r in rows}
    want = tokens(readme.read_text())
    for t in want:
        if t not in have:
            bad.append(f"README number with no row in {numbers.name}: {t}")
    for t in sorted(have - set(want)):
        if not any(r["token"] == t and r["kind"] == "chart point" for r in rows):
            bad.append(f"row for a number that the README does not hold: {t}")
    cache = {}

    def line_of(source):
        tag, name, n = source.split(":")
        path = trees.get(tag, tree) / name
        if path not in cache:
            cache[path] = path.read_text().splitlines()
        return cache[path][int(n) - 1] if 0 < int(n) <= len(cache[path]) else ""

    named = {}

    def unit_ok(source):
        if source not in named:
            named[source] = any(names(p, text, source) for p, text in texts)
            if not named[source]:
                bad.append(f"no evidence file names the unit source {source}")
        return named[source]

    with open(data, newline="") as f:
        data_rows = [r for r in csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t")
                     if r["value"]]
    values = {}
    for r in data_rows:
        values.setdefault(r["source"], set()).add(shown(r["value"]))
    for r in rows:
        needle = r["needle"] or r["token"]
        if is_tag(r["source"]):
            if needle not in line_of(r["source"]):
                bad.append(f"{r['source']} does not hold '{needle}' (token {r['token']})")
        elif unit_ok(r["source"]) and r["kind"] in ("measured", "chart point"):
            if needle not in values.get(r["source"], ()):
                bad.append(f"no row of {data.name} with source {r['source']} has the value {needle} (token {r['token']})")
    for r in data_rows:
        if not is_tag(r["source"]):
            unit_ok(r["source"])
            continue
        if shown(r["value"]) not in line_of(r["source"]):
            bad.append(f"{r['source']} does not hold {shown(r['value'])} ({r['metric']} {r['pack']} {r['release']})")
    for b in bad:
        print("FAIL: " + b)
    print(f"{len(want)} number tokens in the README, {len(rows)} rows in {numbers.name}, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

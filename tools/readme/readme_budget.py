#!/usr/bin/env python3
"""The size budgets of the README. Standard library only. Exit 1 when the README is over a budget.

Use:  python3 tools/readme/readme_budget.py [README.md] [--json] [--tighten]

With no file name it checks README.md, and against tools/readme/readme_budget.tsv too: the ratchet of the sections.

What counts as prose: every word outside code fences, tables, headings, HTML tags and comments. Link text counts,
link addresses do not. A caption (a <sub> line) counts as prose and has its own limit.
A fix for an over-budget README is a deletion or a move to a topic page, never a higher limit.
"""
import json
import re
import sys
from pathlib import Path

LIMITS = {
    "words": 600,            # prose words in the whole README
    "section_words": 120,    # prose words in one section (the text before the first ## is a section)
    "sentence_words": 30,
    "caption_words": 20,     # one <sub> caption line
    "tables": 2,
    "table_columns": 6,
    "code_lines": 3,         # lines in one code block
    "sections": 6,           # ## headings; the ratchet: it can go down, not up
}
WORD = re.compile(r"[A-Za-z0-9]")
BANNED = {"\u2014": "em dash", "\u2013": "en dash"}
RELEASE_TICKER = re.compile(
    r"(?<![A-Za-z0-9])(?:in|new\s+in|version|release|since)\s+v?\d+\.\d+(?:\.\d+)?(?![A-Za-z0-9])",
    re.I,
)
RELEASE_TAG = re.compile(r"(?<![A-Za-z0-9])(?:v\d+|V0)\.\d+(?:\.\d+)?(?![A-Za-z0-9])")


def clean(line):
    line = re.sub(r"<!--.*?-->", "", line)
    line = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", line)
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
    line = re.sub(r"<[^>]+>", "", line)
    return line.replace("**", "").replace("`", "")


def words(text):
    return [w for w in text.split() if WORD.search(w)]


def measure(text):
    sections, tables, code_blocks, captions, sentences, problems = [], [], [], [], [], []
    name, buf, fence, table, seen_top_table = "(top)", [], None, None, False
    for ch, what in BANNED.items():
        if ch in text:
            problems.append(f"{what} in the text ({text.count(ch)} times)")

    def close():
        nonlocal buf
        prose = " ".join(buf)
        sections.append({"section": name, "words": len(words(prose))})
        for item in re.split(r"(?<=[.!?:])\s+(?=[A-Z`\[(*])|\n", "\n".join(buf)):
            if words(item):
                sentences.append({"section": name, "words": len(words(item)), "text": " ".join(item.split())})
        buf = []

    for raw in text.splitlines():
        if fence is not None:
            if raw.startswith("```"):
                code_blocks.append({"section": name, "lines": fence})
                fence = None
            else:
                fence += 1
            continue
        if raw.startswith("```"):
            fence = 0
            continue
        if raw.startswith("|"):
            if name == "(top)":
                seen_top_table = True
            cells = [c for c in raw.strip().strip("|").split("|")]
            if table is None:
                table = {"section": name, "columns": len(cells), "rows": 0}
                tables.append(table)
            elif not set(raw) <= set("|-: "):
                table["rows"] += 1
            continue
        table = None
        if raw.startswith("## "):
            close()
            name = raw[3:].strip()
            continue
        if raw.startswith("#"):
            continue
        line = clean(raw)
        stripped = raw.strip()
        is_caption = stripped.startswith("<sub>") and stripped.endswith("</sub>") and stripped.count("</sub>") == 1
        if raw.startswith("<sub>"):
            captions.append({"section": name, "words": len(words(line)), "text": line.strip()})
        if name == "(top)":
            ticker = RELEASE_TICKER.search(line)
            if ticker:
                problems.append(
                    f"release-ticker announcement '{ticker.group(0)}' in '(top)' prose (keep release notes in CHANGELOG.md)"
                )
            elif not (is_caption and seen_top_table):
                tag = RELEASE_TAG.search(line)
                if tag:
                    problems.append(
                        f"release tag '{tag.group(0)}' in '(top)' prose (keep release notes in CHANGELOG.md)"
                    )
        buf.append(re.sub(r"^\s*[-*] ", "", line))
    close()
    total = sum(s["words"] for s in sections)
    charts = len(re.findall(r"<picture>", text))
    dark = len(re.findall(r'<source media="\(prefers-color-scheme: dark\)"', text))
    m = {"words": total, "sections": sections, "section_count": len(sections) - 1, "tables": tables, "code_blocks": code_blocks,
         "captions": captions, "charts": charts, "charts_with_dark": dark,
         "longest_sentence": max(sentences, key=lambda s: s["words"]) if sentences else None}
    if total > LIMITS["words"]:
        problems.append(f"{total} prose words, limit {LIMITS['words']}")
    for s in sections:
        if s["words"] > LIMITS["section_words"]:
            problems.append(f"section '{s['section']}': {s['words']} words, limit {LIMITS['section_words']}")
    for s in sentences:
        if s["words"] > LIMITS["sentence_words"]:
            problems.append(f"sentence of {s['words']} words in '{s['section']}': {s['text'][:70]}...")
    for c in captions:
        if c["words"] > LIMITS["caption_words"]:
            problems.append(f"caption of {c['words']} words in '{c['section']}', limit {LIMITS['caption_words']}")
    if len(tables) > LIMITS["tables"]:
        problems.append(f"{len(tables)} tables, limit {LIMITS['tables']}")
    for t in tables:
        if t["columns"] > LIMITS["table_columns"]:
            problems.append(f"table in '{t['section']}' has {t['columns']} columns, limit {LIMITS['table_columns']}")
    for c in code_blocks:
        if c["lines"] > LIMITS["code_lines"]:
            problems.append(f"code block of {c['lines']} lines in '{c['section']}', limit {LIMITS['code_lines']}")
    if m["section_count"] > LIMITS["sections"]:
        problems.append(f"{m['section_count']} sections, limit {LIMITS['sections']}")
    if charts != dark:
        problems.append("a chart has no dark variant")
    if "```mermaid" in text:
        problems.append("a mermaid chart (use the generated SVG charts)")
    m["problems"] = problems
    return m


RATCHET = Path(__file__).resolve().parent / "readme_budget.tsv"


GENERATED = re.compile(r"<!-- results:start (\S+) -->.*?<!-- results:end \1 -->", re.S)


def ratchet(text, path=RATCHET, tighten=False):
    """The committed count of hand-written words in each section is its limit (the generated blocks do not count:
    their captions change with the release). --tighten lowers the file; only a hand edit raises it, and that edit
    shows in the review."""
    m = measure(GENERATED.sub("", text))
    rows = [line.rstrip("\n").split("\t") for line in path.read_text().splitlines() if line and not line.startswith("#")]
    limit = {name: int(words) for name, words in rows}
    problems = []
    for s in m["sections"]:
        if s["section"] not in limit:
            problems.append(f"new section '{s['section']}': move it to a topic page, or add it to {path.name} in a reviewed commit")
        elif s["words"] > limit[s["section"]]:
            problems.append(f"section '{s['section']}' grew from {limit[s['section']]} to {s['words']} words: cut, or move text to its topic page")
    if tighten:
        now = {s["section"]: s["words"] for s in m["sections"]}
        head = [line for line in path.read_text().splitlines() if line.startswith("#")]
        path.write_text("\n".join(head + [f"{n}\t{min(w, now[n])}" for n, w in limit.items() if n in now]) + "\n")
    return problems


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    path = Path(args[0]) if args else Path(__file__).resolve().parents[2] / "README.md"
    m = measure(path.read_text())
    if not args and RATCHET.exists():
        m["problems"] += ratchet(path.read_text(), tighten="--tighten" in argv)
    if "--json" in argv:
        print(json.dumps(m, indent=1))
    else:
        print(f"prose words: {m['words']} of {LIMITS['words']}")
        for s in m["sections"]:
            print(f"  {s['words']:4d} of {LIMITS['section_words']}  {s['section']}")
        ls = m["longest_sentence"]
        print(f"longest sentence: {ls['words']} of {LIMITS['sentence_words']} words ({ls['section']})")
        print(f"sections: {m['section_count']} of {LIMITS['sections']}")
        print("tables: %d of %d, columns %s of %d" % (len(m["tables"]), LIMITS["tables"], [t["columns"] for t in m["tables"]], LIMITS["table_columns"]))
        print(f"captions: {[c['words'] for c in m['captions']]} words, limit {LIMITS['caption_words']}")
        print(f"code blocks: {[c['lines'] for c in m['code_blocks']]} lines, limit {LIMITS['code_lines']}")
        print(f"charts: {m['charts']} ({m['charts_with_dark']} with a dark variant)")
        for p in m["problems"]:
            print("OVER: " + p)
    return 1 if m["problems"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

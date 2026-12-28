#!/usr/bin/env python3
"""Keep the documentation a guide: links, anchors, reachability, family coverage, folder guides, prose and code references.

Usage:
    python3 -I tools/ci/check_docs_guide.py                    check against the committed baseline (exit 1 on a new finding)
    python3 -I tools/ci/check_docs_guide.py --no-baseline      show every finding
    python3 -I tools/ci/check_docs_guide.py --tighten          lower the baseline to the current findings (never raises it)
    python3 -I tools/ci/check_docs_guide.py --strict           fail on a stale baseline row too
    python3 -I tools/ci/check_docs_guide.py --graph FILE       write the link graph of all Markdown files as JSON

Standard library only. The truth comes from the tree: bundle.py (families), cli_options_help.txt and the setup options
(flags), the Makefile (targets) and the tracked files (paths, CRUCIBLE_* names). It reads no network and runs no build.

The baseline (docs_guide_baseline.tsv) is a ratchet: rule, file, detail, count. A count can go down, never up. HARD rules
take no row: fix the finding. A row above the current count is stale. It is a note by default, so that parallel pull
requests do not all edit the baseline file, and a failure with --strict.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import html
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "docs_guide_baseline.tsv"
MAX_HOPS = 3
OWN_REPO = re.compile(r"^https://(?:www\.)?github\.com/jaedync/crucible-strix-halo/(?:blob|tree)/main/([^?#]*)(?:\?[^#]*)?(#.*)?$", re.I)

# Files with no reader path by design: issue templates, frozen result archives.
REACH_ALLOW = (".github/ISSUE_TEMPLATE/*", "bench/suite/results/*")
# Folders whose README is data provenance or a frozen record, not a guide.
GUIDE_EXEMPT = (*REACH_ALLOW, "tests/data/*")
# Dated records: release names and old numbers are their content.
DATED = ("CHANGELOG.md", "docs/HISTORY.md", "docs/RESULTS.md", "docs/RIVALS.md", "bench/suite/results/*")
# The page of the current sweep: its headings may name only the release of docs/results.json. Older sweeps go to docs/RESULTS.md.
CURRENT_RESULTS = "docs/BENCHMARKS.md"
# Pages that quote measured speeds: each release name on them is the one of docs/results.json (or VERSION).
MEASURED_PAGES = ("README.md", "docs/models/*.md")
# Folders that must hold a README.md. "+" means: only when the folder has a Cargo.toml.
GUIDE_DIRS = ("*", "engine/*", "engine/model/*", "rust/*+", "tests/formal", "tests/formal/*")
NO_GUIDE_DIRS = ("docs/img", ".github", ".ci")
# Folder guides that must name each folder directly below them, so that a reader can go down one level from any guide.
INDEX_GUIDES = ("bench", "deploy", "engine", "rust", "tests", "tools", "tests/formal")
# One row for each family of bundle.py. A new family with no row fails, so nobody can add a model without its guide.
FAMILY_NAMES = {
    "deepseekv41": r"deepseek", "flashnext": r"flash[- ]?next", "glm5next": r"glm[- ]?5", "hy4flash": r"hy4",
    "inkling2": r"inkling", "muse_glimmer": r"muse", "nemochonk": r"nemochonk", "qwen4": r"qwen[- ]?4",
}
# User guides that must name every family (a reader of any model must find the model there).
FAMILY_GUIDES = ("README.md", "docs/README.md", "docs/QUICKSTART.md", "docs/SERVER.md", "docs/OPENAI_CLIENTS.md",
                 "docs/CONVERSATION_CACHE.md", "docs/QUALIFICATION.md", "docs/ARCHITECTURE.md", "docs/THIRD_PARTY.md",
                 "rust/README.md", "engine/README.md", "CONTRIBUTING.md")
SLANG = ("benchmaxx", "benchmaxxed", "blazing", "insane", "insanely", "screaming", "scream", "beast", "god mode", "killer",
         "awesome", "game-changer", "game changer", "game-changing", "lightning-fast", "crazy", "yolo", "nuke", "juice", "turbo")
TURBO_OK = re.compile(r"[\w@/-]*turbo(?:derp)[\w./@-]*", re.I)
# Prose words: a folder guide, a user page, any other document (a formal model's README is its proof record, so "reference"). A file over its budget is in the baseline with its excess.
BUDGET = {"guide": 700, "user": 1800, "reference": 4000}
USER_PAGES = ("docs/README.md", "docs/QUICKSTART.md", "docs/BUILD.md", "docs/DOCKER.md", "docs/UPDATES.md", "docs/REMOTE_ACCESS.md",
              "docs/OPENAI_CLIENTS.md", "docs/WHY_CRUCIBLE.md", "docs/how-it-got-fast.md", "docs/PRIME.md", "docs/models/*.md",
              "CONTRIBUTING.md", "SECURITY.md")
HARD = {"link-target", "link-anchor", "family-page", "family-engine", "family-index", "family-row", "family-count", "guide-missing",
        "prose-dash", "prose-slang", "ref-make"}
CODE_SUFFIX = {".py", ".rs", ".sh", ".h", ".cc", ".cpp", ".hip", ".c", ".toml", ".yml", ".service", ".timer", ".S", ".cmake"}
NUMBER = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")
ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
INLINE_LINK = re.compile(r"\]\(\s*<?([^)\s<>]+)>?(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)")
REF_DEF = re.compile(r"^ {0,3}\[([^\]]+)\]:\s*<?(\S+?)>?(?:\s+[\"'(].*)?$", re.M)
HTML_LINK = re.compile(r"\b(?:href|src|srcset)=\"([^\"\s]+)\"")
HTML_ID = re.compile(r"<a\s[^>]*?\b(?:id|name)=\"([^\"]+)\"", re.I)
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:|^//")
CODE_SPAN = re.compile(r"(?<!\x60)(\x60+)(?!\x60)(.+?)(?<!\x60)\1(?!\x60)", re.S)
COMMENT = re.compile(r"<!--.*?-->", re.S)
VERSION = r"\x60?v0\.\d+(?:\.\d+)?\x60?"
TICKER = re.compile(rf"(?:^|(?<=[.!?:] )|(?<=\*\*))(?:In|Since|From|As of|New in|Starting with|Starting in|With|Before|Until) {VERSION}[ ,:(]")
TICKER_ANY = re.compile(rf"\b(?:[Ii]n|[Ss]ince|[Ff]rom|[Aa]s of|[Nn]ew in|[Ss]tarting with) {VERSION}|{VERSION} (?:adds|brings|can|fixes|introduces|ships|supports)\b")
WORD = re.compile(r"[A-Za-z0-9]")


@dataclass(frozen=True)
class Finding:
    rule: str
    path: str
    line: int
    detail: str
    message: str
    count: int = 1


@dataclass
class Doc:
    path: str
    raw: str
    text: str = ""       # fences, comments and code spans blanked, offsets kept
    prose: str = ""      # fences and comments blanked, code spans kept
    fences: list = field(default_factory=list)      # (line, info, body lines)
    headings: list = field(default_factory=list)    # (line, level, title, slug)
    anchors: set = field(default_factory=set)
    links: list = field(default_factory=list)       # (line, target)
    spans: list = field(default_factory=list)       # (line, code span text)

    def line_at(self, offset):
        return self.raw.count("\n", 0, offset) + 1


def match_any(path, patterns):
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def blank(text):
    return re.sub(r"[^\n]", " ", text)


def heading_text(source):
    """The text of a heading as GitHub renders it: links and code keep their text, images and markers go."""
    kept = []

    def hold(m):
        kept.append(re.sub(r"\s+", " ", m.group(2).strip() if m.group(2).strip() else m.group(2)))
        return f"\x00{len(kept) - 1}\x00"

    t = CODE_SPAN.sub(hold, source)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"\[([^\]]*)\]\[[^\]]*\]", r"\1", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"\\([!-/:-@\[-\x60{-~])", r"\1", t)
    t = re.sub(r"(\*{1,3}|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", t)
    t = re.sub(r"(?<![\w])(_{1,3})(?=\S)(.+?)(?<=\S)\1(?![\w])", r"\2", t)
    t = html.unescape(t)
    return re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], t).strip()


def slugify(title, seen):
    """The anchor that github.com gives a heading: lower case, letters, digits, '_', '-' and spaces as '-', then -1, -2 for repeats."""
    base = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
    n = seen[base]
    seen[base] += 1
    return f"{base}-{n}" if n else base


def parse(path, raw):
    doc = Doc(path, raw)
    out, fence, body, start, info = [], None, [], 0, ""
    front = re.match(r"---\n.*?\n---[ \t]*(?=\n|$)", raw, re.S)     # YAML front matter: github.com shows it as a table
    for lineno, line in enumerate(raw.split("\n"), 1):
        m = FENCE.match(line)
        if front and lineno <= front.group().count("\n") + 1:
            out.append(blank(line))
        elif fence is None and m and not (m.group(1)[0] == "\x60" and "\x60" in line[m.end():]):
            fence, body, start, info = m.group(1), [], lineno, line[m.end():].strip()
            out.append(blank(line))
        elif fence is not None:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not line[m.end():].strip():
                doc.fences.append((start, info, body))
                fence = None
            else:
                body.append(line)
            out.append(blank(line))
        else:
            out.append(line)
    doc.prose = COMMENT.sub(lambda m: blank(m.group()), "\n".join(out))

    def span(m):
        # A code span cannot cross a blank line.
        if re.search(r"\n\s*\n", m.group()):
            return m.group()
        doc.spans.append((doc.line_at(m.start()), re.sub(r"\s+", " ", m.group(2)).strip()))
        return blank(m.group())

    doc.text = CODE_SPAN.sub(span, doc.prose)
    seen = Counter()
    lines = doc.prose.split("\n")
    for i, line in enumerate(lines):
        m = ATX.match(line)
        title, level = (heading_text(m.group(2)), len(m.group(1))) if m else (None, 0)
        if not m and i and re.match(r"^ {0,3}(=+|-{2,})\s*$", line) and lines[i - 1].strip() and not re.match(r"^\s*([-*>|#]|\d+\.)", lines[i - 1]):
            title, level = heading_text(lines[i - 1].strip()), 1 if "=" in line else 2
        if title is not None:
            slug = slugify(title, seen)
            doc.headings.append((i + 1, level, title, slug))
            doc.anchors.add(slug)
    doc.anchors.update(HTML_ID.findall(doc.text))
    for pattern, group in ((INLINE_LINK, 1), (REF_DEF, 2), (HTML_LINK, 1)):
        for m in pattern.finditer(doc.text):
            for target in (m.group(group).split(",") if "srcset" in m.group() else [m.group(group)]):
                doc.links.append((doc.line_at(m.start(group)), target.strip().split(" ")[0]))
    doc.links.sort()
    return doc


def paragraphs(doc):
    """(line, text) of each prose paragraph and list item: no headings, tables, fences, comments or HTML-only lines."""
    buf, start = [], 0
    for lineno, line in enumerate(doc.prose.split("\n") + [""], 1):
        plain = re.sub(r"<[^>]+>", "", line).strip()
        block = not plain or plain.startswith(("|", "#"))
        item = re.match(r"^\s*([-*+]|\d+\.)\s+", line)
        if (block or item) and buf:
            yield start, " ".join(buf)
            buf = []
        if not block:
            start = start if buf else lineno
            buf.append(re.sub(r"^\s*([-*+]|\d+\.)\s+", "", re.sub(r"<[^>]+>", "", line)).strip())


def word_count(doc):
    text = " ".join(re.sub(r"\]\([^)]*\)", "]", p) for _, p in paragraphs(doc))
    return sum(1 for w in text.split() if WORD.search(w))


class Repo:
    def __init__(self, root):
        self.root = root
        proc = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=False)
        names = proc.stdout.decode("utf-8", "surrogateescape").split("\x00") if proc.returncode == 0 else []
        self.files = {n for n in names if n and (root / n).is_file()} or {
            p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts}
        self.dirs = {"/".join(n.split("/")[:i]) for n in self.files for i in range(1, n.count("/") + 1)}
        self.docs = {n: parse(n, self.read(n)) for n in sorted(self.files) if n.endswith(".md") and not self.vendored(n)}
        self.families = self._families()
        results = json.loads(self.read("docs/results.json")) if "docs/results.json" in self.files else {}
        self.measured = {results.get("release"), *(f.get("measured_release") for f in results.get("families", []))} - {None}
        # The families of the current sweep. A page of another family names the release of its own last measurement.
        self.swept = {fam for fam, name in FAMILY_NAMES.items() for f in results.get("families", []) if re.search(name, f.get("name", ""), re.I)}
        self.version = "v" + self.read("VERSION").strip() if "VERSION" in self.files else ""
        self._code = None

    @staticmethod
    def vendored(name):
        return name.startswith("third_party/") and name.count("/") > 1

    def read(self, name):
        return (self.root / name).read_text(encoding="utf-8", errors="replace")

    def _families(self):
        for node in ast.parse(self.read("tools/crucible_cli/bundle.py")).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "FAMILIES":
                return ast.literal_eval(node.value)
        raise SystemExit("check_docs_guide: FAMILIES is missing from tools/crucible_cli/bundle.py")

    def ignored(self, path):
        """A rule such as "target/" matches a path that does not exist only when the path ends with a slash: ask for both."""
        ask = ["git", "-C", str(self.root), "check-ignore", path.rstrip("/"), path.rstrip("/") + "/"]
        return subprocess.run(ask, capture_output=True, check=False).returncode == 0

    @property
    def code(self):
        """All tracked text that is not Markdown, as one string: the source of the flag, target and CRUCIBLE_* names."""
        if self._code is None:
            names = [n for n in sorted(self.files) if not n.startswith("third_party/")
                     and (Path(n).suffix in CODE_SUFFIX or Path(n).name in ("Makefile", "crucible", "Dockerfile", "Dockerfile.ghcr"))
                     or n.startswith("tests/data/setup_options/")]
            self._code = "\n".join(self.read(n) for n in names)
        return self._code

    def resolve(self, source, target):
        """(repository path or None for an outside link, fragment)."""
        own = OWN_REPO.match(target)
        if own:
            return html.unescape(own.group(1)).rstrip("/") or ".", (own.group(2) or "")[1:]
        if SCHEME.match(target):
            return None, ""
        path, _, fragment = html.unescape(target).partition("#")
        path = path.partition("?")[0]
        if not path:
            return source, fragment
        base = "" if path.startswith("/") else os.path.dirname(source)
        return os.path.normpath(os.path.join(base, path.lstrip("/"))).replace(os.sep, "/"), fragment

    def as_doc(self, path):
        """The Markdown file that github.com shows for a path: the file, or the README.md of a folder."""
        if path in self.docs:
            return path
        readme = "README.md" if path == "." else f"{path}/README.md"
        return readme if readme in self.docs else None

    def edges(self):
        result = []
        for doc in self.docs.values():
            for line, target in doc.links:
                path, fragment = self.resolve(doc.path, target)
                if path is not None:
                    result.append({"from": doc.path, "line": line, "target": target, "path": path, "fragment": fragment,
                                   "exists": path in self.files or path in self.dirs or path == ".", "to": self.as_doc(path)})
        return result


def distances(edges, start):
    graph = defaultdict(set)
    for e in edges:
        if e["to"]:
            graph[e["from"]].add(e["to"])
    dist, queue = {start: 0}, deque([start])
    while queue:
        here = queue.popleft()
        for there in sorted(graph[here]):
            if there not in dist:
                dist[there] = dist[here] + 1
                queue.append(there)
    return dist


# --- the rules -------------------------------------------------------------------------------------------------------

def check_links(repo, edges):
    for e in edges:
        if not e["exists"]:
            yield Finding("link-target", e["from"], e["line"], e["target"], f"no tracked file or folder {e['path']}")
        elif e["fragment"] and e["to"] and not re.fullmatch(r"L\d+(C\d+)?(-L\d+(C\d+)?)?", e["fragment"]):
            if e["fragment"].removeprefix("user-content-") not in repo.docs[e["to"]].anchors:
                yield Finding("link-anchor", e["from"], e["line"], e["target"], f"{e['to']} has no heading with the anchor #{e['fragment']}")


def guides_above(repo, path):
    """The guides of the folders above a document, nearest first. README.md has a word budget, so docs/README.md may
    stand in for it as the index of the top folders."""
    folder, above = os.path.dirname(os.path.dirname(path) if path.endswith("README.md") else path), []
    while folder:
        if f"{folder}/README.md" in repo.docs:
            above.append(f"{folder}/README.md")
        folder = os.path.dirname(folder)
    return above or ["docs/README.md", "README.md"]


def check_navigation(repo, edges):
    dist = distances(edges, "README.md")
    out = defaultdict(set)
    for e in edges:
        if e["to"] and e["to"] != e["from"]:
            out[e["from"]].add(e["to"])
    for path, doc in repo.docs.items():
        if match_any(path, REACH_ALLOW):
            continue
        if path not in dist:
            yield Finding("reach-orphan", path, 1, "", "no link path from README.md reaches this file")
        elif dist[path] > MAX_HOPS:
            yield Finding("reach-far", path, 1, "", f"{dist[path]} clicks from README.md, limit {MAX_HOPS}")
        if match_any(path, GUIDE_EXEMPT) or path in ("README.md", "CHANGELOG.md"):
            continue
        above = guides_above(repo, path)
        is_guide = path.endswith("README.md")
        if not out[path] and not is_guide:
            yield Finding("nav-dead-end", path, 1, "", "links to no other document")
        if is_guide and not out[path] & set(above) and path != "docs/README.md":
            yield Finding("nav-no-parent", path, 1, "", f"links no guide above it (nearest: {above[0]})")
        if (is_guide or path.count("/") == 1) and not any(path in out[p] for p in above) and path.startswith(("docs/", "engine/", "rust/", "tools/", "tests/", "bench/", "deploy/")):
            yield Finding("nav-not-indexed", path, 1, "", f"no guide above it links it (nearest: {above[0]})")


def check_mentions(repo, edges):
    linked = defaultdict(set)
    for e in edges:
        if e["to"]:
            linked[e["from"]].add(e["to"])
    for path, doc in repo.docs.items():
        if match_any(path, (*DATED, *GUIDE_EXEMPT)):
            continue
        plain = [(doc.line_at(m.start()), m.group()) for m in re.finditer(r"(?<![\w/(\[.-])(?:[\w.-]+/)*[\w.-]+\.md\b", doc.text)]
        for line, token in [*doc.spans, *plain]:
            if not re.fullmatch(r"[\w./-]+\.md", token) or token.startswith("http"):
                continue
            target = token if token in repo.docs else repo.resolve(path, token)[0]
            if target in repo.docs and target != path and target not in linked[path]:
                yield Finding("nav-unlinked", path, line, target, f"names {token} as plain text and never links it")


def family_page(repo, family):
    key = re.sub(r"[^a-z0-9]", "", family)
    pages = [p for p in repo.docs if p.startswith("docs/models/") and key.startswith(re.sub(r"[^a-z0-9]", "", Path(p).stem.lower()))]
    return max(pages, key=len) if pages else None


def check_families(repo, edges):
    hub = {e["to"] for e in edges if e["from"] == "docs/README.md"}
    for family in repo.families:
        page = family_page(repo, family)
        if family not in FAMILY_NAMES:
            yield Finding("family-row", "tools/ci/check_docs_guide.py", 1, family, "add the family to FAMILY_NAMES")
            continue
        if page is None:
            yield Finding("family-page", "docs/README.md", 1, family, f"no model guide docs/models/*.md for {family}")
        elif page not in hub:
            yield Finding("family-index", "docs/README.md", 1, family, f"docs/README.md does not link {page}")
        if f"engine/model/{family}/README.md" not in repo.docs:
            yield Finding("family-engine", "engine/README.md", 1, family, f"no engine/model/{family}/README.md")
        for guide in FAMILY_GUIDES:
            if guide in repo.docs and not re.search(FAMILY_NAMES[family], repo.docs[guide].raw, re.I):
                yield Finding("family-guide", guide, 1, family, f"never names {family}")
    total = len(repo.families)
    words = "|".join(NUMBER)
    count = re.compile(rf"\b(all|other|crucible's) ({words})(?: (?!of\b)[\w-]+)? (plugins|model families|bundled families)\b|\b(bundled) ({words}|\d+)-plugin\b", re.I)
    for path, doc in repo.docs.items():
        if match_any(path, (*DATED, "docs/BENCHMARKS.md")):
            continue
        for start, text in paragraphs(doc):
            named = {f for f in repo.families if re.search(rf"libcrucible_{f}\.so", text)}
            if 3 <= len(named) < total:
                missing = ",".join(sorted(set(repo.families) - named))
                yield Finding("family-list", path, start, missing, f"lists {len(named)} of {total} plugins, not {missing}")
            for m in count.finditer(text):
                kind, number = (m.group(1) or m.group(4)).lower(), (m.group(2) or m.group(5)).lower()
                if (int(number) if number.isdigit() else NUMBER[number]) != total - (kind == "other"):
                    yield Finding("family-count", path, start, m.group(), f"'{m.group()}': bundle.py ships {total} plugins")


def check_guides(repo):
    for guide in INDEX_GUIDES:
        doc = repo.docs.get(f"{guide}/README.md")
        for folder in sorted(d for d in repo.dirs if doc and os.path.dirname(d) == guide):
            if not re.search(rf"(?<![\w-]){re.escape(folder.split('/')[-1])}/", doc.raw):
                yield Finding("guide-folder", doc.path, 1, folder, f"does not name its folder {folder}/")
    for folder in sorted(repo.dirs):
        if match_any(folder, NO_GUIDE_DIRS) or folder.startswith("."):
            continue
        for pattern in GUIDE_DIRS:
            need_cargo, glob = pattern.endswith("+"), pattern.rstrip("+")
            if folder.count("/") == glob.count("/") and fnmatch.fnmatch(folder, glob) and (not need_cargo or f"{folder}/Cargo.toml" in repo.files):
                if f"{folder}/README.md" not in repo.docs and folder not in ("engine/model",):
                    yield Finding("guide-missing", f"{folder}/README.md", 1, "", "this folder needs a guide")
                break
    for path, doc in repo.docs.items():
        if not path.endswith("README.md") or path == "README.md" or match_any(path, GUIDE_EXEMPT):
            continue
        sections = sum(1 for h in doc.headings if h[1] == 2)
        if not doc.headings or doc.headings[0][1] != 1 or sections < 2:
            yield Finding("guide-shape", path, 1, "", f"a guide has one title and at least 2 sections; this has {sections}")


def check_prose(repo):
    slang = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, SLANG)) + r")(?![\w])", re.I)
    for path, doc in repo.docs.items():
        dated = match_any(path, DATED)
        lines = COMMENT.sub(lambda m: blank(m.group()), doc.raw).split("\n")
        if path != "CHANGELOG.md":
            for n, line in enumerate(lines, 1):
                for ch, name in (("\u2014", "em dash"), ("\u2013", "en dash")):
                    if ch in line:
                        yield Finding("prose-dash", path, n, name, f"{name}: {line.strip()[:60]}", line.count(ch))
        if not dated:
            for n, line in enumerate(doc.text.split("\n"), 1):
                for m in slang.finditer(TURBO_OK.sub(lambda t: " " * len(t.group()), re.sub(r"\]\([^)]*\)", "]", line))):
                    yield Finding("prose-slang", path, n, m.group().lower(), f"slang: {line.strip()[:70]}")
            yield from check_ticker(repo, path, doc)
        if match_any(path, MEASURED_PAGES):
            title = doc.headings[0][2] if doc.headings and path != "README.md" else ""
            for n, line in enumerate(lines, 1):
                named = {fam for fam, name in FAMILY_NAMES.items() if re.search(name, title or line, re.I)}
                if named and not named & repo.swept:
                    continue
                for name in re.findall(r"\bv0\.\d+\.\d+\b", line):
                    if name not in repo.measured and name != repo.version:
                        yield Finding("stale-measure", path, n, name, f"quotes {name}; docs/results.json has {', '.join(sorted(repo.measured))}")
        cls = "guide" if path.endswith("README.md") and path != "docs/README.md" and not path.startswith("tests/formal/") else "user" if match_any(path, USER_PAGES) else "reference"
        words = word_count(doc)
        if not dated and path != "README.md" and words > BUDGET[cls]:
            yield Finding("size-budget", path, 1, cls, f"{words} prose words, budget {BUDGET[cls]}", words - BUDGET[cls])


def check_ticker(repo, path, doc):
    first_h2 = next((h[0] for h in doc.headings if h[1] == 2), 1 << 30)
    for line, _, title, _ in doc.headings:
        names = set(re.findall(r"v0\.\d+(?:\.\d+)?", title))
        if names and not (path == CURRENT_RESULTS and names <= repo.measured):
            yield Finding("ticker-heading", path, line, "", f"a past release in a heading, move the history to docs/RESULTS.md: {title[:60]}")
    if path == CURRENT_RESULTS:
        return
    for line, text in paragraphs(doc):
        if doc.raw.split("\n")[line - 1].lstrip().startswith("<sub>"):     # the dated caption of a chart or a table
            continue
        if line < first_h2 and TICKER_ANY.search(text):
            yield Finding("ticker-lede", path, line, "", f"release news in the first section: {text[:80]}")
        elif TICKER.search(text):
            m = TICKER.search(text)
            yield Finding("ticker-body", path, line, "", f"release news in place of a timeless statement: {text[m.start():m.start() + 80]}")


def check_duplicates(repo):
    """A paragraph of 20 words or more that repeats an earlier file: 75% of the 4-word shingles of the shorter one are in both."""
    items, index = [], defaultdict(set)
    for path, doc in repo.docs.items():
        if match_any(path, DATED):
            continue
        for line, text in paragraphs(doc):
            words = re.findall(r"[a-z0-9_.-]+", re.sub(r"\]\([^)]*\)", "]", text).lower())
            if len(words) >= 20:
                shingles = {tuple(words[i:i + 4]) for i in range(len(words) - 3)}
                for s in shingles:
                    index[s].add(len(items))
                items.append((path, line, shingles, text))
    pairs = Counter()
    for owners in index.values():
        if 1 < len(owners) <= 40:
            for a in owners:
                for b in owners:
                    if a < b and items[a][0] != items[b][0]:
                        pairs[a, b] += 1
    done = set()
    for (a, b), shared in sorted(pairs.items()):
        if b not in done and shared / min(len(items[a][2]), len(items[b][2])) >= 0.75:
            done.add(b)
            yield Finding("dup-paragraph", items[b][0], items[b][1], items[a][0], f"repeats {items[a][0]}:{items[a][1]}: {items[b][3][:60]}")


# References to a source that the reader cannot open: private notes, retired plans and stage names.
PRIVATE = re.compile(r"development notes \(not public\)|structure (?:advice|rules)|\ban earlier change\b|ranked table item|\bPillar \d", re.I)
SHELL = ("sh", "bash", "console", "shell", "")
# Options of other programs that the documents name in a code span with no command.
OTHER_PROGRAMS = {"--network", "--spec-type", "--cache-ram-bytes", "--features"}
PATH_TOKEN = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.*{},+-]+)+/?$")


def commands(doc):
    """(line, command) of each shell line in the fences (joined at a trailing backslash) and each code span."""
    for start, info, body in doc.fences:
        if (info.split() or [""])[0].lower() not in SHELL:
            continue
        pending, first = "", 0
        for n, line in enumerate(body, start + 1):
            pending, first = (pending + " " + line.strip(), first) if pending else (line.strip(), n)
            if pending.endswith("\\"):
                pending = pending[:-1]
                continue
            yield first, re.sub(r"(^|\s)#.*$", "", pending)
            pending = ""
    yield from doc.spans


def server_flags(repo):
    text = repo.read("rust/crucible-server/tests/data/cli_options_help.txt")
    return set(re.findall(r"--[a-z0-9][a-z0-9-]*", text))


def check_references(repo):
    """Flags, make targets, CRUCIBLE_* names and paths in the documents must exist in the tree."""
    serve = server_flags(repo)
    known = set(re.findall(r"--[a-z0-9][a-z0-9_-]*", repo.code)) | OTHER_PROGRAMS
    # A tool can build an option from a name: "a100-trace" or serial_ceiling.
    known |= {"--" + n.replace("_", "-") for n in re.findall(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)+", repo.code)}
    env = set(re.findall(r"CRUCIBLE_[A-Z0-9_]+", repo.code)) | {"CRUCIBLE_" + n for n in re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", repo.code)}
    makefile = repo.read("Makefile") if "Makefile" in repo.files else ""
    targets = {t for m in re.finditer(r"^([^\t#=:]+?)\s*:(?!=)", makefile, re.M) for t in m.group(1).split()} | set(
        t for m in re.finditer(r"^\.PHONY:(.*)$", makefile, re.M) for t in m.group(1).split())
    tops = {n.split("/")[0] for n in repo.dirs if "/" not in n}
    for path, doc in repo.docs.items():
        if match_any(path, DATED):
            continue
        for line, text in enumerate(doc.prose.split("\n"), 1):
            for m in PRIVATE.finditer(text):
                yield Finding("ref-private", path, line, m.group().lower(), f"cites a source that is not in this repository: {m.group()}")
        for line, cmd in commands(doc):
            serving = re.search(r"\bcrucible serve\b(.*)$", cmd)
            for flag in sorted(set(re.findall(r"(?<![\w-])--[a-z0-9][a-z0-9_-]*", cmd))):
                if serving and flag in serving.group(1) and "|" not in serving.group(1):
                    if flag not in serve and flag not in known:
                        yield Finding("ref-flag", path, line, flag, "crucible serve has no such option")
                elif flag not in known and flag not in serve and own_command(cmd):
                    yield Finding("ref-flag", path, line, flag, f"no tracked code has this option: {cmd[:60]}")
            m = re.match(r"^(?:[A-Z_]+=\S+ )*make((?: +\S+)*)$", cmd)
            for word in (m.group(1).split() if m else []):
                if re.fullmatch(r"[a-z][\w-]*", word) and word not in targets:
                    yield Finding("ref-make", path, line, word, "the Makefile has no such target")
        for line, name in {(doc.line_at(m.start()), m.group()) for m in re.finditer(r"\bCRUCIBLE_[A-Z0-9_]*[A-Z0-9]\b(?![*<])", doc.raw)}:
            if name not in env:
                yield Finding("ref-env", path, line, name, "no tracked code reads this name")
        for line, token in doc.spans:
            token = re.sub(r"(:\d+(-\d+)?|#L?\d*)$", "", token)
            if not PATH_TOKEN.match(token) or token.split("/")[0] not in tops or missing_path(repo, token) is None:
                continue
            below = os.path.dirname(path)
            if any(n.endswith("/" + token.rstrip("/")) and n.startswith(below) for n in repo.files | repo.dirs) or repo.ignored(token):
                continue
            yield Finding("ref-path", path, line, token, f"no tracked file or folder {token}")


SWITCH_ROW = re.compile(r'\{"CRUCIBLE_([A-Z0-9_]+)", K::k(\w+), "[^"]*", "([\w/]+)"')
SWITCH_KIND = {"ExactSpeed": "Exact-speed", "Build": "Build macro"}


def check_switches(repo):
    """The switch list of an engine charter must equal the rows of its module in engine/switches.h (names without the prefix)."""
    text = repo.read("engine/switches.h") if "engine/switches.h" in repo.files else ""
    rows = {name: (SWITCH_KIND.get(kind, kind), module) for name, kind, module in SWITCH_ROW.findall(text)}
    for path, doc in repo.docs.items():
        module, listed = path.split("/")[1] if path.startswith("engine/") else "", set()
        whole = path == f"engine/{module}/README.md" and module != "model" and module in {owner for _, owner in rows.values()}
        if not rows or not whole and not (module and "is the truth" in doc.raw and path != "engine/README.md"):
            continue
        for m in re.finditer(r"^- ([A-Z][a-z]+(?:[- ][a-z]+)?):((?:.*\n?)(?:  +.*\n?)*)", doc.raw, re.M):
            for name in re.findall(r"`([A-Z][A-Z0-9_]+)`", m.group(2)):
                listed.add(name)
                kind, owner = rows.get(name, ("", ""))
                if (kind, owner) != (m.group(1), module):
                    says = f"the registry says {kind}, module {owner}" if owner else "the registry has no such switch"
                    yield Finding("ref-switch", path, doc.line_at(m.start()), name, f"{name}: {says}")
        for name, (kind, owner) in sorted(rows.items()):   # several folders share the module "model"
            if whole and owner == module and name not in listed:
                yield Finding("ref-switch", path, 1, name, f"{name} ({kind}) of module {module} is not in the list")


def check_ports(repo):
    """An example address must use the default port of the server, or the port that the same document passes to --port."""
    source = "rust/crucible-server/src/cli/options/network.rs"
    default = re.search(r'"--port".*?default: Arg::Int\((\d+)\)', repo.read(source), re.S) if source in repo.files else None
    for path, doc in repo.docs.items():
        if not default or match_any(path, DATED):
            continue
        passed = {default.group(1), *re.findall(r"--port[ =](\d+)", doc.raw)}
        for m in re.finditer(r"(?:127\.0\.0\.1|localhost):(\d+)/v1", doc.raw):
            if m.group(1) not in passed:
                yield Finding("ref-port", path, doc.line_at(m.start()), m.group(1), f"port {m.group(1)}: the server default is {default.group(1)}")


def own_command(cmd):
    return bool(re.search(r"(^|[\s/])(crucible|install\.sh|tools/\S+|bench/\S+|tests/\S+)(\s|$)|^--[a-z]", cmd)) and not re.search(
        r"\b(docker|podman|hf|curl|cargo|git|systemctl|journalctl|loginctl|pip|uv|cmake|gh|npm|npx|codex|opencode|claude)\b", cmd)


def missing_path(repo, token):
    clean = token.rstrip("/")
    options = [clean]
    m = re.search(r"\{([^{}]*)\}", clean)
    if m:
        options = [clean[:m.start()] + part + clean[m.end():] for part in m.group(1).split(",")]
    for option in options:
        if option in repo.files or option in repo.dirs:
            continue
        if "*" in option and any(fnmatch.fnmatch(n, option) for n in (*repo.files, *repo.dirs)):
            continue
        if any(n.startswith(option + ".") or n.startswith(option + "_") for n in repo.files):   # "tests/foo_test" names a program
            continue
        return option
    return None


def all_findings(repo, edges):
    found = [*check_links(repo, edges), *check_navigation(repo, edges), *check_mentions(repo, edges), *check_families(repo, edges),
             *check_guides(repo), *check_prose(repo), *check_duplicates(repo), *check_references(repo),
             *check_switches(repo), *check_ports(repo)]
    return sorted(found, key=lambda f: (f.rule, f.path, f.line, f.detail))


# --- the ratchet, the graph and the command line ----------------------------------------------------------------------

def totals(findings):
    count = Counter()
    for f in findings:
        count[f.rule, f.path, f.detail] += f.count
    return count


def read_baseline(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if line and not line.startswith("#"):
            rule, name, detail, count = line.split("\t")
            rows[rule, name, detail] = int(count)
    return rows


def write_baseline(path, rows):
    head = "# The ratchet of tools/ci/check_docs_guide.py: rule, file, detail, count. Lower it with --tighten. A raise is a reviewed hand edit.\n"
    path.write_text(head + "".join(f"{r}\t{p}\t{d}\t{n}\n" for (r, p, d), n in sorted(rows.items())), encoding="utf-8")


def compare(findings, baseline):
    """(problems, stale rows)."""
    now, problems, stale = totals(findings), [], []
    first = {}
    for f in findings:
        first.setdefault((f.rule, f.path, f.detail), f)
    for key, n in sorted(now.items()):
        limit = 0 if key[0] in HARD else baseline.get(key, 0)
        if n > limit:
            f = first[key]
            problems.append(f"{f.path}:{f.line}: [{f.rule}] {f.message}" + (f" ({n}, baseline {limit})" if limit else ""))
    for key, limit in sorted(baseline.items()):
        if key[0] in HARD:
            problems.append(f"baseline: [{key[0]}] is a hard rule and takes no row ({key[1]})")
        elif now.get(key, 0) < limit:
            stale.append(f"baseline: stale row [{key[0]}] {key[1]} {key[2]}: {now.get(key, 0)} now, {limit} in the file (run --tighten)")
    return problems, stale


def graph(repo, edges, findings):
    root, hub = distances(edges, "README.md"), distances(edges, "docs/README.md")
    inbound = defaultdict(set)
    for e in edges:
        if e["to"] and e["to"] != e["from"]:
            inbound[e["to"]].add(e["from"])
    outbound = defaultdict(set)
    for to, sources in inbound.items():
        for source in sources:
            outbound[source].add(to)
    nodes = [{"path": p, "title": d.headings[0][2] if d.headings else "", "prose_words": word_count(d), "lines": d.raw.count("\n"),
              "clicks_from_root_readme": root.get(p), "clicks_from_docs_readme": hub.get(p), "inbound": sorted(inbound[p]),
              "outbound": sorted(outbound[p]), "allowlisted": match_any(p, REACH_ALLOW),
              "headings": [{"line": h[0], "level": h[1], "title": h[2], "anchor": h[3]} for h in d.headings]} for p, d in repo.docs.items()]
    matrix = {f: {"model_guide": family_page(repo, f), "engine_guide": f"engine/model/{f}/README.md" in repo.docs,
                  "names_in": {g: len(re.findall(FAMILY_NAMES.get(f, f), repo.docs[g].raw, re.I)) for g in FAMILY_GUIDES if g in repo.docs}}
              for f in repo.families}
    return {"summary": {"documents": len(nodes), "edges": len(edges), "document_edges": sum(1 for e in edges if e["to"]),
                        "orphans_from_root_readme": [p for p in repo.docs if p not in root],
                        "orphans_from_docs_readme": [p for p in repo.docs if p not in hub],
                        "clicks_histogram": dict(sorted(Counter(str(root.get(p, "unreachable")) for p in repo.docs).items())),
                        "findings_by_rule": dict(sorted(Counter(f.rule for f in findings).items()))},
            "families": matrix, "nodes": nodes, "edges": edges, "findings": [f.__dict__ for f in findings]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=HERE.parents[1] if len(HERE.parents) > 1 else HERE)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="show every finding and exit 1 if there is one")
    parser.add_argument("--tighten", action="store_true", help="lower the baseline to the current findings")
    parser.add_argument("--strict", action="store_true", help="a stale baseline row is a failure")
    parser.add_argument("--init-baseline", action="store_true", help="write the first baseline (refused when the file exists)")
    parser.add_argument("--graph", type=Path, help="write the link graph and all findings as JSON")
    parser.add_argument("--rule", action="append", help="show only this rule (repeat for more)")
    args = parser.parse_args(argv)
    repo = Repo(args.root.resolve())
    edges = repo.edges()
    findings = all_findings(repo, edges)
    if args.graph:
        args.graph.write_text(json.dumps(graph(repo, edges, findings), indent=1) + "\n", encoding="utf-8")
    if args.init_baseline:
        if args.baseline.exists():
            parser.error(f"{args.baseline} exists: use --tighten")
        write_baseline(args.baseline, {k: n for k, n in totals(findings).items() if k[0] not in HARD})
    if args.tighten:
        now = totals(findings)
        write_baseline(args.baseline, {k: min(n, now[k]) for k, n in read_baseline(args.baseline).items() if now.get(k) and k[0] not in HARD})
    if args.no_baseline:
        shown = [f for f in findings if not args.rule or f.rule in args.rule]
        problems = [f"{f.path}:{f.line}: [{f.rule}] {f.message}" for f in shown]
    else:
        problems, stale = compare(findings, read_baseline(args.baseline))
        if args.strict:
            problems += stale
        elif stale:
            print(f"note: {len(stale)} baseline rows are stale: run --tighten")
        problems = [p for p in problems if not args.rule or any(f"[{r}]" in p for r in args.rule)]
    for p in problems:
        print(p)
    by_rule = Counter(re.search(r"\[([\w-]+)\]", p).group(1) for p in problems)
    print(f"DOCS GUIDE {'FAIL' if problems else 'PASS'} ({len(problems)} problems in {len(repo.docs)} documents)"
          + "".join(f"\n  {n:4d}  {rule}{'  (hard)' if rule in HARD else ''}" for rule, n in sorted(by_rule.items())))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

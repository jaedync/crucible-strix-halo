"""A seeded differential test of the engine form of a pattern (server/pattern_grammar.py).

Each case is a random pattern of the served subset over a small alphabet: groups (plain, (?:, (?<n> and (?P<n>) with
branches, characters, classes and escapes, each with a quantifier (? * + {m} {m,} {m,n}, lazy or not), anchors at the
ends of the top branches, and sometimes a leading (?i). Its strings: all strings over "abc" up to 3 characters,
samples of the pattern, one-character edits of the samples, and random strings. Each string goes through the real
engine grammar (the server's spec, build/tests/constraint_text_check) twice: with the pattern as the client wrote it
(the old form: engine_pattern off) and with its engine form. Python's re.fullmatch is the reference.

- The engine form gives the reference verdict on every string (zero tolerance).
- The old form takes strings that the pattern refuses: so the generator reaches the xgrammar bugs. When a fixed
  xgrammar makes this count 0, the rewrite can go.

PATTERN_FUZZ_CASES sets the number of patterns: 400 by default (make test-server); PATTERN_FUZZ_SEED sets the seed. The
full run:
PATTERN_FUZZ_CASES=10000 python3 -m pytest -q -s -p no:cacheprovider server/tests/test_pattern_fuzz.py
"""
import itertools
import json
import os
import random
import re
import signal
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
from server import format_grammar, pattern_grammar
from server.tests.test_structured_exact import answer_request
from server.tests.test_structured_strict import CHECK

SEED = int(os.environ.get("PATTERN_FUZZ_SEED", "20261118"))
CASES = int(os.environ.get("PATTERN_FUZZ_CASES", "400"))
LETTERS = "abc"
ALPHABET = "abcA-"
SHORT = [""] + ["".join(chars) for size in (1, 2, 3) for chars in itertools.product(LETTERS, repeat=size)]
# Each class or escape with the characters of ALPHABET that it holds.
CLASSES = {"[ab]": "ab", "[^a]": "bcA-", "[a-c]": "abc", "[bc]": "bc", "\\w": "abcA", "\\W": "-", "\\d": "",
           ".": ALPHABET, "[-a]": "-a", "\\-": "-"}
OPENERS = ("(", "(", "(", "(?:", "(?<g{}>", "(?P<g{}>")
# Quantifiers: (text, low, high); high None is open. A group gets ? and {m,} more often: they hold the bugs.
LEAF_QUANTIFIERS = ((None, 1, 1),) * 5 + (("?", 0, 1), ("*", 0, None), ("+", 1, None), ("{2}", 2, 2),
                                          ("{1,}", 1, None), ("{2,}", 2, None), ("{0,2}", 0, 2), ("{1,3}", 1, 3))
GROUP_QUANTIFIERS = ((None, 1, 1),) * 3 + (("?", 0, 1),) * 3 + (
    ("*", 0, None), ("+", 1, None), ("{2}", 2, 2), ("{0,}", 0, None), ("{1,}", 1, None), ("{2,}", 2, None),
    ("{3,}", 3, None), ("{0,1}", 0, 1), ("{1,2}", 1, 2))
MAX_DEPTH = 3
MAX_OPEN = 2           # open quantifiers on one path from the top to a leaf
MAX_ATOMS = 7          # characters, classes and groups of one pattern: Python's re backtracks on more
MAX_REPEAT_SAMPLE = 2
MAX_SAMPLE = 12        # characters of a sample
CHUNKS = 4
REFERENCE_S = 0.25     # Python time for the strings of one pattern
MAX_SLOW = 0.05        # the share of patterns that the reference may drop (1.5 to 2.5% on a loaded CPU)


class Generator:
    """Random patterns of the served subset, as trees: ("char", c), ("class", text, members), ("group", opener,
    branches), ("quantified", node, text, low, high)."""

    def __init__(self, rng):
        self.rng, self.names, self.budget = rng, 0, 0

    def pattern(self):
        self.budget = self.rng.randint(2, MAX_ATOMS)
        flags = "(?i)" if self.rng.random() < 0.06 else ""
        branches = [self.sequence(0) for _ in range(1 if self.rng.random() < 0.8 else 2)]
        texts = []
        for branch in branches:
            head = "^" if self.rng.random() < 0.15 else ""
            tail = "$" if self.rng.random() < 0.15 else ""
            texts.append(head + "".join(render(node) for node in branch) + tail)
        return flags + "|".join(texts), branches, bool(flags)

    def sequence(self, depth, height=0):
        if depth and self.rng.random() < 0.08:
            return []
        items = []
        for _ in range(self.rng.randint(1, 3)):
            if items and self.budget <= 0:
                break
            items.append(self.item(depth, height))
        return items

    def item(self, depth, height):
        """height: the open quantifiers (* + {m,}) around the item. Python's re backtracks for an exponential time
        on 3 nested ones (c(((b*|a{1,}){1,}){2}){2,} on 11 characters), so an item gets an open one at height 1 at
        most."""
        rng = self.rng
        self.budget -= 1
        group = depth < MAX_DEPTH and self.budget >= 1 and rng.random() < 0.5
        text, low, high = rng.choice(GROUP_QUANTIFIERS if group else LEAF_QUANTIFIERS)
        while high is None and height >= MAX_OPEN:
            text, low, high = rng.choice(GROUP_QUANTIFIERS if group else LEAF_QUANTIFIERS)
        if group:
            self.names += 1
            opener = rng.choice(OPENERS).format(self.names)
            inner = height + (high is None)
            node = ("group", opener, [self.sequence(depth + 1, inner) for _ in range(rng.choice((1, 1, 2, 3)))])
        else:
            leaf = ("char", rng.choice(LETTERS)) if rng.random() < 0.65 else None
            node = leaf or ("class", *rng.choice(list(CLASSES.items())))
        if text is None:
            return node
        return ("quantified", node, text + ("?" if rng.random() < 0.15 else ""), low, high)


def render(node):
    kind = node[0]
    if kind == "char":
        return node[1]
    if kind == "class":
        return node[1]
    if kind == "group":
        return node[1] + "|".join("".join(render(item) for item in branch) for branch in node[2]) + ")"
    return render(node[1]) + node[2]


def sample(node, rng):
    """A string that the node likely takes (the reference decides)."""
    kind = node[0]
    if kind == "char":
        return node[1]
    if kind == "class":
        return rng.choice(node[2]) if node[2] else "1"
    if kind == "group":
        return "".join(sample(item, rng) for item in rng.choice(node[2]))
    _, inner, _, low, high = node
    count = rng.randint(low, low + MAX_REPEAT_SAMPLE if high is None else high)
    return "".join(sample(inner, rng) for _ in range(count))


def edits(text, rng):
    """One-character edits: a delete, an insert and a change at random places."""
    out = []
    if text:
        at = rng.randrange(len(text))
        out.append(text[:at] + text[at + 1:])
        out.append(text[:at] + rng.choice(ALPHABET) + text[at + 1:])
    at = rng.randint(0, len(text))
    out.append(text[:at] + rng.choice(ALPHABET) + text[at:])
    return out


def strings(branches, caseless, rng):
    values = list(SHORT)
    for _ in range(8):
        text = "".join(sample(node, rng) for node in rng.choice(branches))[:MAX_SAMPLE]
        if caseless:
            text = "".join(char.upper() if rng.random() < 0.3 else char for char in text)
        values.append(text)
        values.extend(edits(text, rng))
    values.extend("".join(rng.choice(ALPHABET) for _ in range(rng.randint(4, 8))) for _ in range(6))
    return list(dict.fromkeys(values))


def python_form(pattern):
    """Python's re writes a named group (?P<name>...)."""
    return re.sub(r"\(\?<(g\d+)>", r"(?P<\1>", pattern)


class _Slow(Exception):
    pass


def _alarm(*_):
    raise _Slow


def reference(pattern, values):
    """re.fullmatch of each value, or None when Python's re takes more than REFERENCE_S for the pattern: its
    backtracking is exponential on some nested loops ((|x){3,}){1,} on 11 characters). sre checks signals."""
    compiled = re.compile(python_form(pattern))
    previous = signal.signal(signal.SIGALRM, _alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, REFERENCE_S)
        return [compiled.fullmatch(value) is not None for value in values]
    except _Slow:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def run(pairs):
    """Engine verdicts of (constraint, JSON text) pairs, in up to CHUNKS processes."""
    size = max(1, -(-len(pairs) // CHUNKS))
    chunks = ["".join(f"{c['kind']}\t{c['spec']}\t{text.encode().hex()}\n" for c, text in pairs[at:at + size])
              for at in range(0, len(pairs), size)]
    with ThreadPoolExecutor(max(1, len(chunks))) as pool:
        return [verdict for result in pool.map(check_lines, chunks) for verdict in result]


def check_lines(lines):
    result = subprocess.run([str(CHECK)], input=lines, text=True, capture_output=True, timeout=3000)
    assert result.returncode == 0, result.stderr[-500:]
    return result.stdout.splitlines()


@unittest.skipUnless(CHECK.exists(), "needs build/tests/constraint_text_check")
class PatternFuzzTests(unittest.TestCase):
    def test_the_engine_form_gives_the_reference_verdict(self):
        rng = random.Random(SEED)
        generator = Generator(rng)
        cases, refused, slow, reference_of = [], [], [], []
        for _ in range(CASES):
            pattern, branches, caseless = generator.pattern()
            if pattern_grammar.refusal(pattern) is not None:
                refused.append(pattern)
                continue
            values = strings(branches, caseless, rng)
            verdicts = reference(pattern, values)
            if verdicts is None:
                slow.append(pattern)
                continue
            cases.append((pattern, values))
            reference_of.append(verdicts)
        self.assertEqual(refused, [], "the generator writes the served subset only")
        self.assertLessEqual(len(slow), MAX_SLOW * CASES, slow[:5])
        new, old, rewritten = [], [], 0
        for pattern, values in cases:
            new.append(answer_request({"type": "string", "pattern": pattern}).constraint)
            with mock.patch.object(format_grammar, "engine_pattern", lambda text: text):
                old.append(answer_request({"type": "string", "pattern": pattern}).constraint)
            rewritten += new[-1]["spec"] != old[-1]["spec"]
        pairs = [(constraint, json.dumps(value)) for constraint, (_, values) in zip(new, cases) for value in values]
        changed = [index for index, (a, b) in enumerate(zip(new, old)) if a["spec"] != b["spec"]]
        old_pairs = [(old[index], json.dumps(value)) for index in changed for value in cases[index][1]]
        verdicts = run(pairs + old_pairs)
        self.assertEqual(sorted(set(verdicts) - {"accept", "reject", "prefix"}), [], "an engine fault or a refusal")
        at, wrong = 0, []
        for index, (pattern, values) in enumerate(cases):
            for value, want in zip(values, reference_of[index]):
                if (verdicts[at] == "accept") != want:
                    wrong.append((pattern, value, verdicts[at]))
                at += 1
        # The old form: a pattern without a rewrite has the same spec, so only the rewritten ones can differ.
        looser = stricter = 0
        bad_patterns = set()
        for index in changed:
            pattern, values = cases[index]
            for value, want in zip(values, reference_of[index]):
                taken = verdicts[at] == "accept"
                looser += taken and not want
                stricter += want and not taken
                if taken != want:
                    bad_patterns.add(pattern)
                at += 1
        print(f"\npattern fuzz seed {SEED}: {len(cases)} patterns ({len(slow)} more dropped: slow in re), {len(pairs)} "
              f"strings, {rewritten} rewritten "
              f"({len(old_pairs)} strings); engine form: {len(wrong)} differences; old form: {looser} looser and "
              f"{stricter} stricter strings in {len(bad_patterns)} patterns")
        self.assertEqual(wrong[:10], [], f"{len(wrong)} differences on the engine form")
        self.assertGreater(looser, 0, "the old form shows no xgrammar bug: the generator is too weak, or xgrammar "
                                      "is fixed and the rewrite can go")

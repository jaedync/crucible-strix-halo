"""A client `pattern` reaches the engine in a form that the engine reads as the pattern means
(server/pattern_grammar.py).

xgrammar 0.2.9's regex automaton takes strings that the pattern refuses: `^[A-Z]{2}(-[0-9]+)?$` took "AB1",
`(ab+|c){1,}` took "ccb", and `a{1,2}|a` took "aaa". The server writes the pattern in a form without the faulty steps
(engine_pattern), and refuses
the parts of the dialect that the engine reads in another way (refusal: a 400 constraint_keyword). The random test is
server/tests/test_pattern_fuzz.py."""
import json
import unittest
from server import format_grammar, pattern_grammar
from server.api import ApiError
from server.grammar_limits import MAX_PATTERN_BYTES
from server.structured import compact
from server.tests.test_structured_exact import answer_request, tool_request, wrap
from server.tests.test_structured_strict import CHECK, call, engine

# Each pattern holds a part that the engine reads in another way than Python's re (the reference): the word that
# the reason must hold.
REFUSED = {
    "a(?=b)b": "lookahead", "a(?!c)b": "lookahead", "(?<=a)b": "lookbehind", "(?<!a)b": "lookbehind",
    "(?>a)b": "atomic", "a(?i)b": "(?i)", "(?i:a)b": "modifier", "(?#x)a": "modifier", "(?P=n)a": "modifier",
    "(?": "modifier",
    "a++": "quantifier after a quantifier", "a*+": "quantifier after a quantifier",
    "a?+": "quantifier after a quantifier", "a{2}+": "quantifier after a quantifier",
    "a+??": "quantifier after a quantifier", "a{2}{3}": "quantifier after a quantifier",
    "a**": "quantifier after a quantifier", "(xb)?+c": "quantifier after a quantifier",
    "a+?*": "quantifier after a quantifier",
    "a{b": "repetition", "a{,3}": "repetition", "a{ 2}": "repetition", "a{2 }": "repetition", "a{2,1}": "repetition",
    "a{": "repetition", "a{1234567890}": "repetition", "a{-1}": "repetition", "{2}": "nothing to repeat",
    "*a": "nothing to repeat", "a|*": "nothing to repeat", "(*)": "nothing to repeat", "(?:+a)": "nothing to repeat",
    "(?i)*a": "nothing to repeat", "^*a": "anchor", "a$?": "anchor",
    "a^b": "anchor", "a$b": "anchor", "a|b^": "anchor", "$a": "anchor", "a^": "anchor", "^a|b$c": "anchor",
    # An anchor inside a group (the review of 2fe608fa): a quantifier on its group, or an item that reads a character
    # before ^ or after $ at some level. Trunk served the first five, and the engine took "aa", "aa", "aab", "ca", "ac".
    "(^a|b)+": "anchor", "(a$)+": "anchor", "(^a)*b": "anchor", "c(^a)": "anchor", "(a$)c": "anchor",
    "(^a)?": "anchor", "((^a))+": "anchor", "(^a){2}": "anchor", "(^a){0}": "anchor", "(?:a$)??": "anchor",
    "((^a)(^b))": "anchor", "(a|(b$))c": "anchor", "x(?:(^a))": "anchor", "(a(^b))": "anchor", "((a$)b)": "anchor",
    "(a": "unclosed", "((a)": "unclosed", "a)": "unmatched", "[a": "unclosed", "[]a]": "empty",
    "[^]a]": "empty", "a\\": "backslash",
}
# The served subset: the engine reads each one as Python's re does.
SERVED = ("", "^[A-Z]{2}(-[0-9]+)?$", "(?i)^ab$", "^a|^b$", "^^a$$", "^$", "^|a", "a+?", "a*?", "a??", "(a){2}?",
          "(a){2,}?", "(a){1,3}?", "(?:a)", "(?<n>a)b", "(?P<n>a)b", "\\{", "a}", "}", "[a-]", "[-a]", "[a\\]]",
          "[[]", "\\d+(\\.\\d+)?", "a{0}", "a{2,}", "a{0,0}", "(a|)", "()", "(|)", "a|", "\\^a\\$", "[\\^$]",
          "[(]{1,128}", "\\(" * 100 + "x", "(?i)", "a{01}", "(ab+|c){2,}", "[^\"]",
          # An anchor inside a group, with only anchors of its kind before ^ (after $) at each level and no quantifier
          # on a group around it: exact on trunk (the review of 2fe608fa, all strings over "abc" up to 4 characters).
          "(^\\d{5}$)|(^\\d{5}-\\d{4}$)", "(^a|b)c", "(^(^a))b", "((^a)|b)c", "a(b|c$)", "^(^a$)$", "(^a)(b$)",
          "(?:^a|^b)$", "(^a|b)|c", "(^\\w{2}$)|(^a-\\w$)", "(^a)", "(a$)", "(a|^b)", "(?<n>^a)b", "(?i)(^a)",
          # A ] outside a class is a literal in Python, in ECMAScript without the u flag and in the engine.
          "a]", "]", "]{2}", "(])+", "a]b|]")
# (client pattern, engine pattern): each `(G)?` becomes `(G|)` and each `(G){n,}` a form without the repeat {n,}.
REWRITTEN = (
    ("^[A-Z]{2}(-[0-9]+)?$", "^[A-Z]{2}(-[0-9]+|)$"),
    ("^[0-9]{2}(\\.[0-9]+)?$", "^[0-9]{2}(\\.[0-9]+|)$"),
    ("(ab+)?", "(ab+|)"),
    ("(ab+)??", "(ab+|)"),
    ("a(?:xb+)?c", "a(?:xb+|)c"),
    ("(?<n>xb+)?c", "(?<n>xb+|)c"),
    ("(?P<n>xb+)?c", "(?P<n>xb+|)c"),
    ("(?i)(ab)?", "(?i)(ab|)"),
    ("(ab+|c){0,}", "(ab+|c)*"),
    ("(ab+|c){0,}?", "(ab+|c)*"),
    ("(ab+|c){1,}", "(ab+|c)+"),
    ("(ab+|c){2,}", "(ab+|c){1}(ab+|c)+"),
    ("(ab+|c){3,}?", "(ab+|c){2}(ab+|c)+"),
    ("(ab+|c){128,}", "(ab+|c){127}(ab+|c)+"),
    ("((ab+)?c){2,}", "((ab+|)c){1}((ab+|)c)+"),
    ("(x(b)?)?c", "(x(b|)|)c"),
    ("[(]((a)?)?\\)", "[(]((a|)|)\\)"),
    # Two or more end states without edges out: the pattern P also becomes (?:P)(), without its end anchors.
    ("(a|b)?", "(?:(a|b|))()"),
    ("()?", "(?:(|))()"),
    ("^a(xb+)?c|(d)?$", "(?:a(xb+|)c|(d|))()"),
)
# Patterns with at most one end state without edges out and no group to rewrite: the same text object comes back.
KEPT = ("", "a?", "[ab]?", "\\d?", ".?", "\\(?", "a{2,}", "\\d{3,}", "[a-z]{0,}", "(ab)+", "(ab)*", "(ab){2}",
        "(ab){0,3}", "(ab)+?", "(ab){0,1}", "a(b)c", "(?:a|b)*", "[\\^$]", "\\^a\\$", "^[a-z]+\\.\\d{2}$", "^^a$$",
        "^$", "(?i)^ab$", ".{1,128}", "a|", "(a|)", "(a|b)c", "(ab+|c)+", "a(b|cd*)*", "(^a|b)c", "^(^a$)$",
        "a]", "]{2}")
# Patterns with two or more such end states (MergeEquivalentStates could chain): only the end group is added.
WRAPPED = (("a{1,2}|a", "(?:a{1,2}|a)()"), ("ab{0,2}|a", "(?:ab{0,2}|a)()"), ("^a|^b$", "(?:a|b)()"),
           ("(a|c*){1,2}|a", "(?:(a|c*){1,2}|a)()"), ("x(a|b)", "(?:x(a|b))()"), ("(?i)^a|b$", "(?i)(?:a|b)()"),
           ("a(|)", "(?:a(|))()"), ("a()*", "(?:a()*)()"),
           # The anchors inside a group stay in the text (the engine ignores them); only the top anchors go.
           ("(^\\d{5}$)|(^\\d{5}-\\d{4}$)", "(?:(^\\d{5}$)|(^\\d{5}-\\d{4}$))()"),
           ("a(b|c$)", "(?:a(b|c$))()"), ("^(^a)|(b$)$", "(?:(^a)|(b$))()"), ("(^)|a", "(?:(^)|a)()"))
# Patterns over grammar_limits.MAX_PATTERN_BYTES: the same text object comes back (the limits refuse them).
OVER_LIMIT = ("(" * 40000 + "a" + ")" * 40000, "(" * 2000 + "a" + ")?" * 2000)


def nested_repeats(levels):
    pattern = "a"
    for _ in range(levels):
        pattern = f"({pattern}){{2,}}"
    return pattern


class RefusalTests(unittest.TestCase):
    def test_each_part_that_the_engine_reads_in_another_way_is_refused(self):
        for pattern, word in REFUSED.items():
            with self.subTest(pattern=pattern):
                reason = pattern_grammar.refusal(pattern)
                self.assertIsNotNone(reason)
                self.assertIn(word, reason)

    def test_the_subset_is_served(self):
        for pattern in SERVED:
            with self.subTest(pattern=pattern):
                self.assertIsNone(pattern_grammar.refusal(pattern))

    def test_each_exact_format_regex_is_in_the_subset_and_kept(self):
        # The format regexes of format_grammar.EXACT write each optional group as (X|) and have no repeat {n,}: the
        # engine form is the regex, or the regex with the end group (the formats with several ends of fixed length).
        wrapped = {"date", "time", "date-time", "ipv4", "ipv6"}
        for fmt, regex in format_grammar.EXACT.items():
            with self.subTest(fmt=fmt):
                self.assertIsNone(pattern_grammar.refusal(regex, max_bytes=None))
                self.assertEqual(format_grammar.EXACT_ENGINE[fmt], f"(?:{regex})()" if fmt in wrapped else regex)

    def test_a_pattern_over_the_byte_limit_is_left_to_the_grammar_limits(self):
        # grammar_limits refuses it (400 constraint_limit, test_structured_guard.py) before the engine sees it.
        long = "a(?=b)" + "a" * MAX_PATTERN_BYTES
        self.assertIsNone(pattern_grammar.refusal(long))
        self.assertIs(pattern_grammar.engine_pattern(long), long)

    def test_nested_repeats_whose_engine_form_is_too_long_are_refused(self):
        # Each (G){n,} writes G twice. 11 levels are within the grammar limits (2^11 = MAX_PATTERN_EXPANSION) and are
        # served; 12 are refused, and 150 levels end at once (no exponential text).
        self.assertIsNone(pattern_grammar.refusal(nested_repeats(11)))
        self.assertIn("engine form", pattern_grammar.refusal(nested_repeats(12)))
        self.assertIn("engine form", pattern_grammar.refusal(nested_repeats(150)))


class RewriteTests(unittest.TestCase):
    def test_each_optional_group_and_open_repeat_is_rewritten(self):
        for pattern, expected in REWRITTEN:
            with self.subTest(pattern=pattern):
                self.assertEqual(pattern_grammar.engine_pattern(pattern), expected)

    def test_other_patterns_come_back_unchanged(self):
        for pattern in KEPT:
            with self.subTest(pattern=pattern):
                self.assertIs(pattern_grammar.engine_pattern(pattern), pattern)

    def test_a_pattern_with_two_ends_without_edges_out_gets_the_end_group(self):
        for pattern, expected in WRAPPED:
            with self.subTest(pattern=pattern):
                self.assertEqual(pattern_grammar.engine_pattern(pattern), expected)

    def test_a_pattern_over_the_byte_limit_comes_back_as_it_is(self):
        for pattern in OVER_LIMIT:
            with self.subTest(pattern=pattern[:40]):
                self.assertIs(pattern_grammar.engine_pattern(pattern), pattern)


class ServerTests(unittest.TestCase):
    def test_a_refused_pattern_is_a_400_on_both_paths(self):
        for pattern in ("a(?=b)b", "a++", "a{b", "a^b"):
            for build in (answer_request, tool_request):
                with self.subTest(pattern=pattern, build=build.__name__):
                    with self.assertRaises(ApiError) as caught:
                        build(wrap({"type": "string", "pattern": pattern}))
                    self.assertEqual((caught.exception.status, caught.exception.code), (400, "constraint_keyword"))
                    self.assertIn("pattern", str(caught.exception))
                    self.assertIn("#/properties/x", str(caught.exception))

    def test_an_anchor_at_the_edge_of_a_group_is_served_on_both_paths(self):
        # Trunk served this ZIP code pattern, and the engine took exactly its strings; 2fe608fa gave a 400.
        pattern = "(^\\d{5}$)|(^\\d{5}-\\d{4}$)"
        engine_form = "(?:(^\\d{5}$)|(^\\d{5}-\\d{4}$))()"
        answer = json.loads(answer_request({"type": "string", "pattern": pattern}).constraint["spec"])
        self.assertEqual(answer["pattern"], engine_form)
        tool = tool_request(wrap({"type": "object", "properties": {"v": {"type": "string", "pattern": pattern}},
                                  "required": ["v"]})).constraint
        self.assertIn(json.dumps(engine_form), tool["spec"])

    def test_the_spec_holds_the_engine_pattern(self):
        x = {"type": "string", "pattern": "^[A-Z]{2}(-[0-9]+)?$", "title": "t"}
        spec = json.loads(answer_request(wrap(x)).constraint["spec"])
        self.assertEqual(spec["properties"]["x"], {"type": "string", "pattern": "^[A-Z]{2}(-[0-9]+|)$", "title": "t"})
        self.assertEqual(x["pattern"], "^[A-Z]{2}(-[0-9]+)?$")  # the client's schema is not changed
        # A pattern that the engine reads as it is gives the same spec bytes.
        kept = wrap({"type": "string", "pattern": "^[a-z]+(-[0-9])*$"})
        self.assertEqual(answer_request(kept).constraint["spec"], compact(kept))


@unittest.skipUnless(CHECK.exists(), "needs build/tests/constraint_text_check")
class EngineTests(unittest.TestCase):
    """The review repros of HIGH 2 through the engine grammar, on the answer and the strict tool path."""
    CASES = (
        ("^[A-Z]{2}(-[0-9]+)?$", ["AB", "AB-1", "AB-123"], ["AB1", "AB12", "AB-", "A-1"]),
        ("^[0-9]{2}(\\.[0-9]+)?$", ["08", "08.05"], ["0805", "08.", "085"]),
        ("a(xb+)?c", ["ac", "axbc", "axbbc"], ["abc", "abbc", "axc"]),
        ("(ab+)?", ["", "ab", "abb"], ["b", "bb", "a"]),
        ("(ab+|c){1,}", ["c", "ab", "abcab", "cc"], ["ccb", "abcb", ""]),
        ("(ab+|c){2,}", ["cc", "abc", "cabb"], ["ccbc", "c", "ab"]),
        # MergeEquivalentStates: an end state with edges out took the predecessors of the other end states.
        ("a{1,2}|a", ["a", "aa"], ["aaa", "aaaa", ""]),
        ("ab{0,2}|a", ["a", "ab", "abb"], ["abbb", "b"]),
        ("(a|c*){1,2}|a", ["", "a", "aa", "cc", "ac"], ["aaa", "aac", "cac"]),
        # An anchor at the edge of a group (Fix 2 of the review of 2fe608fa) and a ] outside a class (Fix 3).
        ("(^\\d{5}$)|(^\\d{5}-\\d{4}$)", ["12345", "12345-6789"],
         ["1234", "123456", "12345-678", "12345-67890", "12345-", ""]),
        ("(^a|b)c", ["ac", "bc"], ["c", "abc", "a", "acc"]),
        ("a(b|c$)", ["ab", "ac"], ["a", "abc", "acc"]),
        ("(^a)(b$)", ["ab"], ["a", "b", "aab", "abb"]),
        ("^(^a$)$", ["a"], ["", "aa"]),
        ("a]", ["a]"], ["a", "]", "a]]"]),
        ("]{2}", ["]]"], ["]", "]]]"]),
    )

    def test_the_engine_takes_what_the_pattern_takes(self):
        for pattern, allowed, forbidden in self.CASES:
            texts = [json.dumps(value) for value in allowed + forbidden]
            answer = answer_request({"type": "string", "pattern": pattern}).constraint
            tool = tool_request(wrap({"type": "object", "properties": {"v": {"type": "string", "pattern": pattern}},
                                      "required": ["v"]})).constraint
            tool_texts = [call(x=f'{{"v":{text}}}') for text in texts]
            for constraint, cases in ((answer, texts), (tool, tool_texts)):
                with self.subTest(pattern=pattern, kind=constraint["kind"]):
                    results = engine(constraint, cases)
                    self.assertEqual(results[:len(allowed)], ["accept"] * len(allowed))
                    self.assertTrue(all(result in ("reject", "prefix") for result in results[len(allowed):]), results)

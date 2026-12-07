"""The format grammars are never looser than the JSON Schema format specification.

VERDICTS holds fixed reference verdicts: python-jsonschema 4.26.0, Draft 2020-12 FORMAT_CHECKER, with the format
extras rfc3339-validator 0.1.4, fqdn 1.6.0, isoduration 20.11.0, jsonpointer 3.12, rfc3986-validator 0.1.1 and
uri-template 1.3.0 (structbench's pinned validator checks date, date-time, time, email, ipv4, ipv6 and uuid; its
verdicts are the same). A value that the reference refuses must be refused by the engine grammar. A value that it
takes must be taken, except the values of GRAMMAR_STRICTER (schema_exact.STRICTER, the format policy).
"""
import calendar
import ipaddress
import json
import re
import unittest
from server import format_grammar
from server.schema_exact import BUILTIN_FORMATS
from server.structured import compact
from server.tests.test_structured_exact import answer_request, tool_request, wrap
from server.tests.test_structured_strict import CHECK, call, engine

VALID, INVALID = True, False
VERDICTS = {
    "date": {"2027-03-14": VALID, "2024-02-29": VALID, "2000-02-29": VALID, "0001-01-01": VALID,
             "9999-12-31": VALID, "2027-02-30": INVALID, "2026-04-31": INVALID, "2025-02-29": INVALID,
             "1900-02-29": INVALID, "0000-01-01": INVALID, "2026-13-01": INVALID, "2026-00-10": INVALID,
             "2026-01-00": INVALID, "2026-1-01": INVALID},
    "time": {"10:30:00Z": VALID, "23:59:59.123+01:00": VALID, "00:00:00-23:59": VALID, "23:59:60Z": INVALID,
             "10:30:00": INVALID, "24:00:00Z": INVALID, "10:30:00+24:00": INVALID, "10:60:00Z": INVALID,
             "10:30:00z": VALID, "23:21:08.5Z": VALID, "23:21:080Z": INVALID, "23:21:0805Z": INVALID,
             "23:21:08.Z": INVALID},
    "date-time": {"2026-11-18T01:02:03Z": VALID, "2024-02-29T23:59:59.5+01:00": VALID,
                  "2026-02-30T01:02:03Z": INVALID, "2026-11-18T23:59:60Z": INVALID,
                  "0000-01-01T00:00:00Z": INVALID, "2026-11-18 01:02:03Z": INVALID, "2026-11-18t01:02:03z": VALID,
                  "2000-02-29T21:42:599Z": INVALID, "2000-02-29T21:42:59.9Z": VALID},
    "ipv4": {"198.51.100.17": VALID, "255.255.255.255": VALID, "0.0.0.0": VALID, "010.0.4.17": INVALID,
             "1.2.3.04": INVALID, "00.0.0.0": INVALID, "256.1.1.1": INVALID, "1.2.3": INVALID},
    "ipv6": {"fe80::1": VALID, "::": VALID, "1:2:3:4:5:6:7:8": VALID, "::ffff:1.2.3.4": VALID,
             "1:2:3:4:5:6:1.2.3.4": VALID, "1:2:3:4:5:6:7::": VALID, "::01.2.3.4": INVALID, "1::2::3": INVALID,
             "12345::1": INVALID, "1:2:3:4:5:6:7:8:9": INVALID, "fe80::1%eth0": INVALID,
             "1:2:3:4:5:6:7::8": INVALID},
    "email": {"a@b.co": VALID, "a.b@example.org": VALID, "no-at-sign": INVALID, "a@-b.org": VALID, "@": VALID},
    "uuid": {"123e4567-e89b-12d3-a456-426614174000": VALID, "123E4567-E89B-12D3-A456-426614174000": VALID,
             "123e4567": INVALID, "123e4567-e89b-12d3-a456-42661417400g": INVALID,
             "123e4567-e89b-12d3-a456-4266-1417-4000": VALID},
    "duration": {"P1D": VALID, "PT1H30M": VALID, "P1Y2M3DT4H5M6S": VALID, "P2W": VALID, "P": INVALID,
                 "PT": INVALID, "P1H": INVALID, "1D": INVALID, "P1.5D": VALID, "P1Y1D": VALID},
    "hostname": {"example.com": VALID, "a": VALID, "a-b.c": VALID, "-a.com": INVALID, "a" * 64: INVALID,
                 "a..b": INVALID, "a_b.com": INVALID, "A.COM": VALID, "a.b.c.d.e.f.g.h.i": VALID, "d" * 31: VALID,
                 ("b" * 63 + ".") * 3 + "b" * 62: INVALID, ("c" * 50 + ".") * 5 + "c": INVALID,
                 "example.com.": VALID},
    "uri": {"https://example.com/a?b#c": VALID, "urn:isbn:0451450523": VALID, "mailto:a@b.co": VALID,
            "example.com": INVALID, "http://a b": INVALID, "://x": INVALID, "h2://x": VALID,
            "http://[::1]/": VALID},
    "uri-reference": {"/a/b": VALID, "a/b?c": VALID, "#f": VALID, "": VALID, "a b": INVALID, "%zz": INVALID,
                      "http://example.com": VALID},
    "uri-template": {"/a/{b}": VALID, "{?x,y}": VALID, "{+path:10}": VALID, "{!x}": INVALID, "{x:1000}": INVALID,
                     "{x": INVALID, "}": INVALID, "a b": VALID, "{a..b}": VALID, "{%41}": INVALID},
    "json-pointer": {"": VALID, "/a/b": VALID, "/a~0b": VALID, "/~1": VALID, "a": INVALID, "/~2": INVALID,
                     "/~": INVALID, '/a"b': VALID},
    "relative-json-pointer": {"0": VALID, "1/a": VALID, "10#": VALID, "0/a~1b": VALID, "01": INVALID,
                              "100": INVALID, "-1": INVALID, "/a": INVALID, "0~": INVALID, '0/a"b': VALID},
}
# Values that the reference takes and the grammar refuses: the grammar takes a part of the format only.
GRAMMAR_STRICTER = {
    "time": {"10:30:00z"},                      # a lowercase z (RFC 3339 allows it; xgrammar writes Z)
    "date-time": {"2026-11-18t01:02:03z"},
    "email": {"a@-b.org", "@"},                 # the reference needs an @ only
    "uuid": {"123e4567-e89b-12d3-a456-4266-1417-4000"},
    "duration": {"P1.5D", "P1Y1D"},             # the RFC 3339 appendix A form only
    "hostname": {"A.COM", "a.b.c.d.e.f.g.h.i", "example.com.", "d" * 31},  # lowercase, 8 labels of 30, no root dot
    "uri": {"h2://x", "http://[::1]/"},
    "uri-reference": {"http://example.com"},    # xgrammar's uri-reference holds the relative form only
    "uri-template": {"a b", "{a..b}"},          # RFC 6570 literals and variable names
    "relative-json-pointer": {'0/a"b'},         # the pattern grammar writes no JSON escape
}


def body(value):
    return json.dumps(value, ensure_ascii=False)


class VerdictTableTests(unittest.TestCase):
    def test_every_builtin_format_has_a_table(self):
        self.assertEqual(set(VERDICTS), set(BUILTIN_FORMATS))
        for fmt, values in GRAMMAR_STRICTER.items():
            self.assertTrue(all(VERDICTS[fmt][value] is VALID for value in values), fmt)


class SpecTests(unittest.TestCase):
    """The spec that goes to the engine: an EXACT format becomes its pattern; nothing else changes."""

    def test_an_exact_format_becomes_its_pattern(self):
        for fmt, regex in format_grammar.EXACT_ENGINE.items():
            schema = {"type": "object", "properties": {"v": {"type": "string", "format": fmt, "title": "t"}},
                      "required": ["v"], "additionalProperties": False}
            spec = json.loads(answer_request(schema).constraint["spec"])
            self.assertEqual(spec["properties"]["v"], {"type": "string", "pattern": regex, "title": "t"}, fmt)

    def test_a_schema_without_an_exact_format_keeps_its_bytes(self):
        for schema in ({"type": "string", "format": "uuid"}, {"type": "string", "pattern": "a+"},
                       {"type": "object", "properties": {"format": {"const": "date"}}},
                       {"type": "string", "enum": ["2027-01-01"]}):
            with self.subTest(schema=schema):
                self.assertEqual(answer_request(schema).constraint["spec"], compact(schema))

    def test_values_and_property_names_are_not_schemas(self):
        schema = {"type": "object", "properties": {"format": {"type": "string", "format": "date"}},
                  "required": ["format"], "additionalProperties": False, "default": {"format": "date"},
                  "examples": [{"type": "string", "format": "ipv4"}]}
        spec = json.loads(answer_request(schema).constraint["spec"])
        date = format_grammar.EXACT_ENGINE["date"]
        self.assertEqual(spec["properties"]["format"], {"type": "string", "pattern": date})
        self.assertEqual((spec["default"], spec["examples"]), (schema["default"], schema["examples"]))

    def test_every_schema_place_is_rewritten(self):
        date = {"type": "string", "format": "date"}
        schema = {"type": "object", "$defs": {"D": date},
                  "properties": {"a": {"$ref": "#/$defs/D"}, "b": {"anyOf": [date, {"type": "null"}]},
                                 "c": {"type": "array", "prefixItems": [date], "items": date},
                                 "d": {"type": "object", "additionalProperties": date}},
                  "required": ["a"], "additionalProperties": False}
        spec = answer_request(schema).constraint["spec"]
        self.assertNotIn('"format"', spec)
        self.assertEqual(spec.count('"pattern"'), 5)
        self.assertEqual(schema["$defs"]["D"], date)  # the client's schema is not changed

    def test_the_tool_and_structural_paths(self):
        parameters = wrap({"type": "object", "properties": {"d": {"type": "string", "format": "date"}},
                           "required": ["d"], "additionalProperties": False})
        spec = tool_request(parameters).constraint["spec"]
        self.assertNotIn('"format":"date"', spec)
        self.assertIn(json.dumps(format_grammar.EXACT_ENGINE["date"], ensure_ascii=False), spec)


class RegexModelTests(unittest.TestCase):
    """The regexes as Python reads them, against the standard library (exhaustive where the set is small)."""

    @staticmethod
    def match(fmt, value):
        return re.fullmatch(format_grammar.python_regex(format_grammar.EXACT[fmt]), value, re.ASCII) is not None

    def test_date_every_day_of_sample_years(self):
        for year in (0, 1, 4, 100, 400, 1900, 1999, 2000, 2023, 2024, 2100, 2400, 9996, 9999):
            for month in range(0, 14):
                for day in range(0, 33):
                    text = f"{year:04d}-{month:02d}-{day:02d}"
                    ok = 1 <= year and 1 <= month <= 12 and 1 <= day <= calendar.monthrange(year, month)[1]
                    self.assertEqual(self.match("date", text), ok, text)

    def test_february_29_of_every_year(self):
        for year in range(0, 10000):
            text = f"{year:04d}-02-29"
            self.assertEqual(self.match("date", text), year > 0 and calendar.isleap(year), text)

    def test_time_every_second_of_a_day(self):
        for hour in range(25):
            for minute in range(61):
                for second in range(62):
                    text = f"{hour:02d}:{minute:02d}:{second:02d}Z"
                    ok = hour < 24 and minute < 60 and second < 60
                    self.assertEqual(self.match("time", text), ok, text)

    def test_ipv4_and_ipv6_octets(self):
        octets = {str(i) for i in range(1000)} | {f"{i:02d}" for i in range(100)} | {f"{i:03d}" for i in range(1000)}
        for octet in sorted(octets):
            for text, kind, parse in ((f"1.{octet}.3.4", "ipv4", ipaddress.IPv4Address),
                                      (f"::ffff:1.2.3.{octet}", "ipv6", ipaddress.IPv6Address),
                                      (f"1:2:3:4:5:6:{octet}.0.0.1", "ipv6", ipaddress.IPv6Address)):
                try:
                    ok = bool(parse(text))
                except ValueError:
                    ok = False
                self.assertEqual(self.match(kind, text), ok, text)

    def test_hostname_length_bound(self):
        # The longest name that the grammar takes fits in 253 characters; one more label or character is refused.
        most, labels = format_grammar.HOSTNAME_LABEL, format_grammar.HOSTNAME_LABELS
        longest = ".".join(["a" * most] * labels)
        self.assertTrue(self.match("hostname", longest))
        self.assertLessEqual(len(longest), 253)
        self.assertFalse(self.match("hostname", longest + ".a"))
        self.assertFalse(self.match("hostname", "a" + longest))
        for text in ("a", "a-b", "a1.b2", "0.0"):
            self.assertTrue(self.match("hostname", text), text)
        for text in ("-a", "a-", "a..b", "a.-b", "A", "a_b", ""):
            self.assertFalse(self.match("hostname", text), text)


@unittest.skipUnless(CHECK.exists(), "needs build/tests/constraint_text_check")
class EngineFormatTests(unittest.TestCase):
    """Each table value through the engine grammar of {"type": "string", "format": F}."""

    def test_no_format_grammar_is_looser_than_the_reference(self):
        for fmt, table in VERDICTS.items():
            values = list(table)
            results = engine(answer_request({"type": "string", "format": fmt}).constraint, map(body, values))
            for value, result in zip(values, results):
                with self.subTest(format=fmt, value=value):
                    if table[value] is VALID and value not in GRAMMAR_STRICTER.get(fmt, ()):
                        self.assertEqual(result, "accept")
                    else:
                        self.assertIn(result, ("reject", "prefix"))

    def test_the_engine_reads_each_regex_as_python_does(self):
        # The xgrammar regex dialect and Python re agree on the EXACT regexes (sample values of each format).
        samples = {
            "date": [f"{y}-{m:02d}-{d:02d}" for y in ("1900", "2000", "2023", "2024", "0000")
                     for m in range(0, 14) for d in (0, 1, 28, 29, 30, 31, 32)],
            "time": [f"{h:02d}:{m:02d}:{s:02d}{z}" for h in (0, 9, 23, 24) for m in (0, 59, 60)
                     for s in (0, 59, 60) for z in ("Z", "+01:30", ".25-23:59", "", "0Z", "5+01:30", ".Z", ".5Z")],
            "ipv4": [f"{o}.1.2.{p}" for o in ("0", "00", "9", "09", "99", "100", "199", "249", "255", "256", "300")
                     for p in ("0", "01", "255")],
            "ipv6": ["::", "::1", "1::", "1:2:3:4:5:6:7:8", "1:2:3:4:5:6:7::", "1:2:3:4:5:6:7::8", "::ffff:1.2.3.4",
                     "::ffff:1.2.3.04", "1:2:3:4:5:6:1.2.3.4", "1:2:3:4:5:6:7:1.2.3.4", "::1.2.3.4", "a::b:1.2.3.4",
                     "abcd::", "abcde::", "1:2:3:4:5::1.2.3.4", "1:2:3:4:5:6::1.2.3.4"],
            "hostname": [".".join(["d" * n] * k) for n in (1, 2, 30, 31, 35, 36, 41, 42, 49, 50, 62, 63, 64)
                         for k in range(1, 10)] + ["a-", "-a", "a-b", "a--b", "a.-b"],
            "relative-json-pointer": [f"{i}{rest}" for i in (0, 1, 9, 10, 11, 19, 20, 99, 100, 101, 110, 1000)
                                      for rest in ("", "#", "/a", "/~0", "/~2", "x")]
                                     + ["00", "01", "-1", "0/é", "0/\U0001F600", "0/a~", "0/\x7f", '0/a"b'],
            "uri-template": ["{x}", "{+x}", "{#x,y}", "{.x*}", "{/x:1}", "{;x:999}", "{?x:1000}", "{&a.b}",
                             "{a..b}", "{=x}", "{,x}", "{!x}", "{@x}", "{|x}", "{%41}", "{x:0}", "a%20b", "a%2"],
        }
        samples["date-time"] = [d + "T" + t for d in samples["date"][::7] for t in ("00:00:00Z", "23:59:60Z")]
        self.assertEqual(set(samples), set(format_grammar.EXACT))
        for fmt, values in samples.items():
            results = engine(answer_request({"type": "string", "format": fmt}).constraint, map(body, values))
            for value, result in zip(values, results):
                with self.subTest(format=fmt, value=value):
                    regex = format_grammar.python_regex(format_grammar.EXACT[fmt])
                    self.assertEqual(result == "accept", re.fullmatch(regex, value, re.ASCII) is not None, result)

    def test_no_digit_after_the_seconds_without_a_dot(self):
        # review 9ea2c935 HIGH 1: xgrammar's Optional (fsm.cc:1064) let `(\.\d+)?` skip the dot, so 23:21:080Z passed.
        for fmt, head in (("time", ""), ("date-time", "2000-02-29T")):
            values = [f"{head}23:21:{s:02d}{d}{z}" for s in (0, 8, 59) for d in ("0", "5", "9", "00", "123", ".", ".5")
                      for z in ("Z", "+01:30")]
            results = engine(answer_request({"type": "string", "format": fmt}).constraint, map(body, values))
            for value, result in zip(values, results):
                with self.subTest(format=fmt, value=value):
                    self.assertEqual(result == "accept", re.search(r":\d\d\.\d", value) is not None, result)

    def test_a_strict_tool_value_gets_the_same_grammar(self):
        parameters = wrap({"type": "object", "properties": {"d": {"type": "string", "format": "date"}},
                           "required": ["d"], "additionalProperties": False})
        results = engine(tool_request(parameters).constraint, [call(x='{"d":"2024-02-29"}'),
                                                               call(x='{"d":"2027-02-30"}')])
        self.assertEqual(results[0], "accept")
        self.assertIn(results[1], ("reject", "prefix"))


if __name__ == "__main__":
    unittest.main()

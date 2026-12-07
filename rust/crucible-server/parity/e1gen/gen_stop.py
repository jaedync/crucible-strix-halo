"""tests/e1_stop.rs: the Python unit tests of server/stop_sequences.py."""
import random
from gen import RustFile, rs_str, jlit, ApiError
from server.stop_sequences import StopSequences, validate_stop

F = RustFile("e1_stop", """
E1 mirror tests of server/stop_sequences.py (rust/crucible-server/src/stop.rs): validate_stop and StopSequences.
Each test names its Python original in server/tests/test_stop_sequences.py. Expected values are the Python outputs
(e1gen/gen_stop.py).
""", uses=["crucible_server::stop::{validate_stop, StopSequences}", "crucible_server::Value"], helpers="""
/// StopSequenceTests.collect: feed every chunk, then flush.
fn collect(stops: &[&str], chunks: &[&str]) -> (String, bool) {
    let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
    let mut matcher = StopSequences::new(&stops);
    let mut result: String = chunks.iter().map(|c| matcher.feed(c)).collect();
    result.push_str(&matcher.flush());
    (result, matcher.stopped)
}
""")
T = "server/tests/test_stop_sequences.py::StopSequenceTests::"


def collect(stops, chunks):
    matcher = StopSequences(stops)
    result = "".join(matcher.feed(chunk) for chunk in chunks) + matcher.flush()
    return result, matcher.stopped


def rs_tuple(stops, chunks):
    expected = collect(stops, chunks)
    return (f"(&[{', '.join(rs_str(s) for s in stops)}], &[{', '.join(rs_str(c) for c in chunks)}], "
            f"{rs_str(expected[0])}, {'true' if expected[1] else 'false'})")


t = F.test("stop_all_splits_and_unicode", T + "test_all_splits_and_unicode")
raw = "Before 雪 STOP hidden"
rows = []
for split in range(len(raw) + 1):
    assert collect(("STOP",), [raw[:split], raw[split:]]) == ("Before 雪 ", True)
    rows.append(rs_tuple(("STOP",), [raw[:split], raw[split:]]))
t.raw("let cases: &[(&[&str], &[&str], &str, bool)] = &[\n" + "".join(f"    {r},\n" for r in rows) + "];")
t.raw("for (stops, chunks, text, stopped) in cases {\n    assert_eq!(collect(stops, chunks), (text.to_string(), *stopped), \"{chunks:?}\");\n}")

t = F.test("stop_overlap_uses_first_completed_stop", T + "test_overlap_uses_first_completed_stop")
rows = [rs_tuple(("abc", "b"), ["abc"[:split], "abc"[split:]]) for split in range(4)] + [rs_tuple(("abc", "bc"), ["abc"])]
t.raw("let cases: &[(&[&str], &[&str], &str, bool)] = &[\n" + "".join(f"    {r},\n" for r in rows) + "];")
t.raw("for (stops, chunks, text, stopped) in cases {\n    assert_eq!(collect(stops, chunks), (text.to_string(), *stopped), \"{stops:?} {chunks:?}\");\n}")

t = F.test("stop_repeated_prefix_is_bounded", T + "test_repeated_prefix_is_bounded")
t.raw("""
let stop = "a".repeat(4095) + "b";
let mut matcher = StopSequences::new(&[stop]);
let output = matcher.feed(&"a".repeat(100_000));
// matcher.pending is private in Rust: flush() on a clone returns it.
assert_eq!(matcher.clone().flush().chars().count(), 4095);
assert_eq!(output.chars().count(), 100_000 - 4095);
assert_eq!(matcher.feed("bhidden"), "");
assert!(matcher.stopped);
""")

t = F.test("stop_random_chunking_matches_character_reference", T + "test_random_chunking_matches_character_reference")
rng = random.Random(97)
rows = []
for _ in range(200):
    stops = tuple("".join(rng.choices("ab雪", k=rng.randrange(1, 8))) for _ in range(4))
    raw = "".join(rng.choices("ab雪", k=80))
    expected = (raw, False)
    for index in range(1, len(raw) + 1):
        matches = [index - len(stop) for stop in stops if raw[:index].endswith(stop)]
        if matches:
            expected = (raw[:min(matches)], True)
            break
    split = rng.randrange(len(raw) + 1)
    assert collect(stops, [raw[:split], raw[split:]]) == expected
    rows.append(rs_tuple(stops, [raw[:split], raw[split:]]))
t.raw("// The 200 cases of random.Random(97), as the Python test draws them; the expected value is its character reference.")
t.raw("let cases: &[(&[&str], &[&str], &str, bool)] = &[\n" + "".join(f"    {r},\n" for r in rows) + "];")
t.raw("for (stops, chunks, text, stopped) in cases {\n    assert_eq!(collect(stops, chunks), (text.to_string(), *stopped), \"{stops:?} {chunks:?}\");\n}")

t = F.test("stop_validation_bounds", T + "test_validation_bounds")
for value in ("", [""], 1, [False], ["x"] * 5, "雪" * 1366):
    try:
        validate_stop(value)
        raise AssertionError(value)
    except ApiError as e:
        t.raw(f"expect_err(validate_stop(Some(&j({jlit(value)}))), {rs_str(str(e))}, Some(\"stop\"), {e.status});")
t.raw("""
assert_eq!(validate_stop(None).unwrap(), Vec::<String>::new());
assert_eq!(validate_stop(Some(&Value::Null)).unwrap(), Vec::<String>::new());
assert_eq!(validate_stop(Some(&j("[]"))).unwrap(), Vec::<String>::new());
assert_eq!(validate_stop(Some(&j(r#""END""#))).unwrap(), vec!["END".to_string()]);
""")

t = F.test("stop_validation_bounds_lone_surrogate", T + "test_validation_bounds (the \"\\ud800\" case, through the request body)",
           ignore="a lone surrogate escape in a JSON body: Python reads it and refuses the stop text, Rust refuses the body")
try:
    validate_stop("\ud800")
except ApiError as e:
    surrogate = e
t.raw(f"""
// A Rust str cannot hold "\\ud800". The HTTP body is the only way such a value reaches validate_stop: Python's json.loads
// keeps the lone surrogate, and validate_stop then refuses it.
let body = crucible_server::api::parse_body(br#"{{"prompt": "x", "stop": "\\ud800"}}"#);
let body = body.unwrap_or_else(|e| panic!("parse_body: {{}}", e.message));
let o = opts("crucible");
expect_err(crucible_server::api::validate_request(&body, "completion", &o), {rs_str(str(surrogate))}, Some("stop"), 400);
""")

F.write()

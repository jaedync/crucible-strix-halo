//! E1 mirror tests of server/stop_sequences.py (rust/crucible-server/src/stop.rs): validate_stop and StopSequences.
//! Each test names its Python original in server/tests/test_stop_sequences.py.
mod e1_common;
use crucible_server::stop::{validate_stop, StopSequences};
use crucible_server::Value;
use e1_common::*;

/// StopSequenceTests.collect: feed every chunk, then flush.
fn collect(stops: &[String], chunks: &[&str]) -> (String, bool) {
    let mut matcher = StopSequences::new(stops);
    let mut result: String = chunks.iter().map(|c| matcher.feed(c)).collect();
    result.push_str(&matcher.flush());
    (result, matcher.stopped)
}

/// server/tests/test_stop_sequences.py::StopSequenceTests::test_all_splits_and_unicode
#[test]
fn stop_all_splits_and_unicode() {
    let raw = "Before \u{96ea} STOP hidden";
    let chars: Vec<char> = raw.chars().collect();
    let stops = vec!["STOP".to_string()];
    for split in 0..=chars.len() {
        let left: String = chars[..split].iter().collect();
        let right: String = chars[split..].iter().collect();
        assert_eq!(collect(&stops, &[&left, &right]), ("Before \u{96ea} ".to_string(), true), "split={split}");
    }
}

/// server/tests/test_stop_sequences.py::StopSequenceTests::test_overlap_uses_first_completed_stop
#[test]
fn stop_overlap_uses_first_completed_stop() {
    let stops = vec!["abc".to_string(), "b".to_string()];
    for split in 0..4 {
        assert_eq!(collect(&stops, &[&"abc"[..split], &"abc"[split..]]), ("a".to_string(), true));
    }
    let stops2 = vec!["abc".to_string(), "bc".to_string()];
    assert_eq!(collect(&stops2, &["abc"]), (String::new(), true));
}

/// server/tests/test_stop_sequences.py::StopSequenceTests::test_repeated_prefix_is_bounded
#[test]
fn stop_repeated_prefix_is_bounded() {
    let stop = "a".repeat(4095) + "b";
    let mut matcher = StopSequences::new(&[stop]);
    let output = matcher.feed(&"a".repeat(100_000));
    // matcher.pending is private in Rust: flush() on a clone returns it.
    assert_eq!(matcher.clone().flush().chars().count(), 4095);
    assert_eq!(output.chars().count(), 100_000 - 4095);
    assert_eq!(matcher.feed("bhidden"), "");
    assert!(matcher.stopped);
}

/// server/tests/test_stop_sequences.py::StopSequenceTests::test_random_chunking_matches_character_reference
#[test]
fn stop_random_chunking_matches_character_reference() {
    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *state
    }
    let alphabet = ['a', 'b', '\u{96ea}'];
    let mut state: u64 = 97;
    let draw = |state: &mut u64, len: usize| -> String {
        (0..len).map(|_| alphabet[(next_u64(state) >> 33) as usize % alphabet.len()]).collect()
    };
    for _ in 0..200 {
        let stops: Vec<String> = (0..4)
            .map(|_| {
                let len = 1 + ((next_u64(&mut state) >> 33) as usize % 7);
                draw(&mut state, len)
            })
            .collect();
        let raw = draw(&mut state, 80);
        let chars: Vec<char> = raw.chars().collect();
        let mut expected = (raw.clone(), false);
        for index in 1..=chars.len() {
            let prefix: String = chars[..index].iter().collect();
            let earliest = stops
                .iter()
                .filter(|stop| prefix.ends_with(stop.as_str()))
                .map(|stop| index - stop.chars().count())
                .min();
            if let Some(cut) = earliest {
                expected = (chars[..cut].iter().collect(), true);
                break;
            }
        }
        let split = (next_u64(&mut state) >> 33) as usize % (chars.len() + 1);
        let left: String = chars[..split].iter().collect();
        let right: String = chars[split..].iter().collect();
        assert_eq!(collect(&stops, &[&left, &right]), expected);
    }
}

/// server/tests/test_stop_sequences.py::StopSequenceTests::test_validation_bounds
#[test]
fn stop_validation_bounds() {
    expect_err(validate_stop(Some(&j(r#""""#))), "Each stop sequence must be nonempty text.", Some("stop"), 400);
    expect_err(validate_stop(Some(&j(r#"[""]"#))), "Each stop sequence must be nonempty text.", Some("stop"), 400);
    expect_err(
        validate_stop(Some(&j(r#"1"#))),
        "stop must be text or a list of at most four strings.",
        Some("stop"),
        400,
    );
    expect_err(validate_stop(Some(&j(r#"[false]"#))), "Each stop sequence must be nonempty text.", Some("stop"), 400);
    expect_err(
        validate_stop(Some(&j(r#"["x", "x", "x", "x", "x"]"#))),
        "stop must be text or a list of at most four strings.",
        Some("stop"),
        400,
    );
    expect_err(
        validate_stop(Some(&j(&format!(r#""{}""#, r"\u96ea".repeat(1366))))),
        "Each stop sequence must fit 4096 UTF-8 bytes.",
        Some("stop"),
        400,
    );
    assert_eq!(validate_stop(None).unwrap(), Vec::<String>::new());
    assert_eq!(validate_stop(Some(&Value::Null)).unwrap(), Vec::<String>::new());
    assert_eq!(validate_stop(Some(&j("[]"))).unwrap(), Vec::<String>::new());
    assert_eq!(validate_stop(Some(&j(r#""END""#))).unwrap(), vec!["END".to_string()]);
}

/// server/tests/test_stop_sequences.py::StopSequenceTests::test_validation_bounds (the "\ud800" case, through the request body)
#[test]
fn stop_validation_bounds_lone_surrogate() {
    // A Rust str cannot hold "\ud800". The HTTP body is the only way such a value reaches validate_stop: Python's json.loads
    // keeps the lone surrogate, and validate_stop then refuses it.
    let body = crucible_server::api::parse_body(br#"{"prompt": "x", "stop": "\ud800"}"#);
    let body = body.unwrap_or_else(|e| panic!("parse_body: {}", e.message));
    let o = opts("crucible");
    expect_err(
        crucible_server::api::validate_request(&body, "completion", &o),
        "Each stop sequence must contain valid UTF-8 text.",
        Some("stop"),
        400,
    );
}

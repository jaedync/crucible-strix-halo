//! The metrics-level cases of server/tests/test_turn_stats.py, test_live_drafts.py and test_sched_l2.py that test the
//! line builders of sched::lines (metrics.py request_line, turn_line, decode_line, note_token, emit_turn,
//! final_decode_line, prefill_line). Each test names its Python test.
use super::lines::*;
use super::testkit::*;
use crucible_chat::thinking::ThinkCap;
use crucible_chat::{Dict, Value};

const ENGINE: &str = r#""draft_proposed": 40, "draft_accepted": 22, "spec_steps": 11"#;

fn turn_of(id: i64, fields: &str) -> Dict {
    let mut turn = new_turn_at(Value::Int(id), 1.0);
    turn.extend(d(fields));
    turn
}

fn body(line: &str) -> Value {
    v(line.split_once(' ').expect("a line").1)
}

fn room(tokens: i64) -> ThinkCap {
    ThinkCap { tokens, by: "answer_room" }
}

fn ints(f: &Value, keys: &[&str]) -> Vec<Option<i64>> {
    keys.iter().map(|k| int_of(f.get(k))).collect()
}

// ---- test_turn_stats.py

#[test]
fn test_a_line_without_counts_stays_as_before() {
    let turn = turn_of(3, "{}");
    let event = d(r#"{"completion_tokens": 4}"#);
    let f = body(&turn_line(finalize(&turn, &event).as_ref(), &event, None, None));
    assert!(["spec_rounds", "draft_accepted", "generated_tokens", "forced_tokens"].iter().all(|k| f.get(k).is_none()));
}

#[test]
fn test_count_token_seqs_tracks_multi_token_dsml_delimiters() {
    let mut turn = turn_of(9, r#"{"think_open": true}"#);
    let mut matched = 0usize;
    let start = [10, 11, 10, 12];
    let end = [10, 13, 11];
    // Thinking (3 tokens, includes false tool start + think_end=5):
    for tok in [10, 11, 5] {
        count_token_seqs(&mut turn, tok, 5, &start, &end, &mut matched);
    }
    // Answer with overlapping false prefix [10, 11, 10, 11, 10] (5) + final matching 12 (1 tool token):
    for tok in [10, 11, 10, 11, 10, 12] {
        count_token_seqs(&mut turn, tok, 5, &start, &end, &mut matched);
    }
    // Inside ToolCall: payload (2) + close [10, 13, 11] (3) -> 5 more tool tokens (total 6 tool tokens):
    for tok in [99, 98, 10, 13, 11] {
        count_token_seqs(&mut turn, tok, 5, &start, &end, &mut matched);
    }
    // Back to Answer (2 tokens):
    for tok in [77, 78] {
        count_token_seqs(&mut turn, tok, 5, &start, &end, &mut matched);
    }
    assert_eq!(int_of(turn.get("think_tokens")), Some(3));
    assert_eq!(int_of(turn.get("answer_tokens")), Some(7));
    assert_eq!(int_of(turn.get("tool_tokens")), Some(6));
    assert_eq!(matched, 0);
}

#[test]
fn test_engine_counts_win_over_server_counts() {
    let turn = turn_of(4, r#"{"spec_rounds": 12, "round_tokens": 30}"#);
    let event = d(&format!(r#"{{"completion_tokens": 34, {ENGINE}}}"#));
    let draft = draft_fields(&[(Some(&turn), Some(&event))]);
    let f = body(&turn_line(finalize(&turn, &event).as_ref(), &event, draft.as_ref(), None));
    assert_eq!(ints(&f, &["draft_proposed", "draft_accepted", "spec_rounds"]), vec![Some(40), Some(22), Some(11)]);
}

#[test]
fn test_closed_turn_uses_engine_counts_when_the_first_job_did_not_decode() {
    let first = turn_of(1, r#"{"t_first_token": 10.0, "spec_rounds": 0, "round_tokens": 0}"#);
    let cont = turn_of(2, r#"{"t_first_token": 10.5, "t_done": 11.0, "spec_rounds": 12, "round_tokens": 36}"#);
    let line = request_line(
        &first,
        &d(r#"{"prompt_tokens": 100, "completion_tokens": 62, "finish_reason": "stop"}"#),
        Some(&room(1)),
        Some(&cont),
        Some(&d(&format!(r#"{{"prompt_tokens": 126, "cached_tokens": 100, "completion_tokens": 36, {ENGINE}}}"#))),
    );
    assert_eq!(
        ints(&body(&line), &["draft_proposed", "draft_accepted", "spec_rounds"]),
        vec![Some(40), Some(22), Some(11)]
    );
}

#[test]
fn test_closed_turn_falls_back_to_server_counts_when_the_first_job_decoded() {
    // The first job is cancelled at the cap, before its done event: the engine never reports its drafts.
    let first = turn_of(1, r#"{"t_first_token": 10.0, "spec_rounds": 50, "round_tokens": 150}"#);
    let cont = turn_of(2, r#"{"t_first_token": 20.5, "t_done": 21.0, "spec_rounds": 12, "round_tokens": 36}"#);
    let line = request_line(
        &first,
        &d(r#"{"prompt_tokens": 100, "completion_tokens": 212, "finish_reason": "stop"}"#),
        Some(&room(151)),
        Some(&cont),
        Some(&d(&format!(r#"{{"prompt_tokens": 276, "cached_tokens": 100, "completion_tokens": 36, {ENGINE}}}"#))),
    );
    let f = body(&line);
    assert_eq!(ints(&f, &["spec_rounds", "draft_accepted"]), vec![Some(62), Some(124)]);
    assert!(f.get("draft_proposed").is_none());
}

// ---- test_sched_l2.py ThinkCapPrefillRowsTest

#[test]
fn test_the_line_keeps_the_cache_totals_of_the_continuation() {
    let (first, cont) = (turn_of(1, "{}"), turn_of(2, "{}"));
    let line = request_line(
        &first,
        &d(r#"{"prompt_tokens": 100, "completion_tokens": 20, "finish_reason": "stop"}"#),
        Some(&room(1)),
        Some(&cont),
        Some(&d(
            r#"{"prompt_tokens": 103, "cached_tokens": 100, "completion_tokens": 19, "cache_tail_tokens": 121, "cache_entries": 7, "cache_bytes": 2147483648, "cache_evictions": 3, "host_free_mib": 6616, "cache_save_refused": "host"}"#,
        )),
    );
    let f = body(&line);
    assert_eq!(
        ints(&f, &["cache_tail_tokens", "cache_entries", "cache_bytes", "cache_evictions", "host_free_mib"]),
        vec![Some(121), Some(7), Some(2 << 30), Some(3), Some(6616)]
    );
    assert!(same(f.get("cache_save_refused"), r#""host""#));
    assert!(same(f.get("cached_tokens"), "null"));
}

// ---- test_live_drafts.py (the line builders)

const KEYS: [&str; 6] =
    ["request_id", "completion_tokens", "spec_rounds", "draft_proposed", "draft_accepted", "elapsed_s"];

fn live_turn(fields: &str) -> Dict {
    let mut turn = new_turn_at(Value::Int(7), 1.0);
    turn.insert("speculative".into(), Value::Bool(true));
    turn.insert("t_first_token".into(), Value::Float(100.0));
    turn.extend(d(fields));
    turn
}

fn line_at(turn: &mut Dict, t: f64) -> Option<String> {
    decode_line(turn, None, None, t, DECODE_LINE_SECONDS)
}

#[test]
fn test_line_format_names_cumulative_counts_and_no_ids() {
    let mut turn = live_turn(
        r#"{"spec_rounds": 4, "round_tokens": 11, "decode_tokens": 12, "draft_live": {"draft_proposed": 14, "draft_accepted": 7, "spec_steps": 4}}"#,
    );
    let line = line_at(&mut turn, 102.5).expect("a line");
    assert!(line.starts_with("crucible_decode "));
    let f = body(&line);
    let keys: Vec<String> = f.as_dict().expect("dict").keys().cloned().collect();
    assert_eq!(keys, KEYS.to_vec());
    assert!(same(
        Some(&f),
        r#"{"request_id": 7, "completion_tokens": 12, "spec_rounds": 4, "draft_proposed": 14, "draft_accepted": 7, "elapsed_s": 2.5}"#
    ));
}

#[test]
fn test_note_token_keeps_only_well_formed_step_counters() {
    let mut turn = new_turn_at(Value::Int(1), 1.0);
    for event in [
        r#"{"event": "token", "id": 5, "draft_proposed": 3, "draft_accepted": 2, "spec_steps": 1}"#,
        r#"{"event": "token", "id": 6}"#,
        r#"{"event": "token", "id": 7, "draft_proposed": -1, "draft_accepted": 2, "spec_steps": 1}"#,
        r#"{"event": "token", "id": 8, "draft_proposed": true, "draft_accepted": 2, "spec_steps": 1}"#,
    ] {
        note_token(&mut turn, &d(event));
    }
    assert!(same(turn.get("decode_tokens"), "4"));
    assert!(same(turn.get("draft_live"), r#"{"draft_proposed": 3, "draft_accepted": 2, "spec_steps": 1}"#));
}

#[test]
fn test_rate_limit_is_one_line_a_second_from_the_first_token() {
    let mut turn = live_turn(
        r#"{"spec_rounds": 1, "round_tokens": 3, "decode_tokens": 4, "draft_live": {"draft_proposed": 3, "draft_accepted": 2, "spec_steps": 1}}"#,
    );
    let times = [100.4, 100.99, 101.0, 101.5, 101.99, 102.0, 102.3, 103.7];
    let written: Vec<f64> = times.into_iter().filter(|t| line_at(&mut turn, *t).is_some()).collect();
    assert_eq!(written, vec![101.0, 102.0, 103.7]);
}

#[test]
fn test_no_line_without_speculation_or_before_a_round() {
    let mut plain = live_turn(r#"{"spec_rounds": 5, "round_tokens": 5, "decode_tokens": 6}"#);
    plain.insert("speculative".into(), Value::Bool(false));
    assert!(line_at(&mut plain, 105.0).is_none());
    assert!(line_at(&mut live_turn(r#"{"decode_tokens": 1}"#), 105.0).is_none());
    let off = d(r#"{"speculative": false}"#);
    assert!(final_decode_line(r#"crucible_turn {"request_id": 1, "spec_rounds": 4, "decode_s": 1.0}"#, &off).is_none());
    let on = d(r#"{"speculative": true}"#);
    assert!(final_decode_line(r#"crucible_turn {"request_id": 1, "spec_rounds": 0, "decode_s": 1.0}"#, &on).is_none());
}

#[test]
fn test_no_line_without_draft_proposed() {
    // A log parser needs draft_proposed: an engine without step counters writes no line (review-ld LOW-1).
    assert!(line_at(&mut live_turn(r#"{"spec_rounds": 3, "round_tokens": 9, "decode_tokens": 10}"#), 101.0).is_none());
    let text = r#"crucible_turn {"request_id": 1, "spec_rounds": 3, "draft_accepted": 6, "completion_tokens": 10, "decode_s": 1.0}"#;
    assert!(final_decode_line(text, &d(r#"{"speculative": true}"#)).is_none());
}

#[test]
fn test_no_live_line_after_the_final_line() {
    // A stop string with a think cap ends the client before its job is cancelled (review-ld LOW-2).
    let mut turn = live_turn(
        r#"{"spec_rounds": 3, "round_tokens": 9, "decode_tokens": 10, "draft_live": {"draft_proposed": 9, "draft_accepted": 6, "spec_steps": 3}}"#,
    );
    let mut lines = vec![];
    let text = r#"crucible_turn {"request_id": 7, "completion_tokens": 10, "spec_rounds": 3, "draft_proposed": 9, "draft_accepted": 6, "decode_s": 1.0}"#;
    emit_turn(text, &mut turn, &mut |line| lines.push(line.split(' ').next().unwrap_or("").to_string()));
    assert_eq!(lines, vec!["crucible_decode", "crucible_turn"]);
    assert!(line_at(&mut turn, 105.0).is_none());
}

#[test]
fn test_malformed_turns_write_no_line() {
    // The Python turn=None case has no Rust analogue (the turn is a typed Dict).
    let mut text_rounds = live_turn(r#"{"spec_rounds": "3", "decode_tokens": 4}"#);
    assert!(line_at(&mut text_rounds, 105.0).is_none());
    let mut no_tokens = live_turn(
        r#"{"spec_rounds": 3, "decode_tokens": null, "draft_live": {"draft_proposed": 9, "draft_accepted": 6, "spec_steps": 3}}"#,
    );
    assert!(line_at(&mut no_tokens, 105.0).is_none());
    let mut broken = live_turn(r#"{"spec_rounds": 3, "decode_tokens": 4, "draft_live": "x"}"#);
    broken.insert("t_first_token".into(), Value::Str("late".into()));
    assert!(line_at(&mut broken, 105.0).is_none());
}

#[test]
fn test_unloggable_crucible_turn_writes_no_final_line() {
    let summary = d(r#"{"request_id": 7}"#);
    let mut event = Dict::new();
    event.insert("completion_tokens".into(), Value::Float(f64::NAN));
    let draft = d(r#"{"spec_rounds": 3, "draft_proposed": 9, "draft_accepted": 6}"#);
    let unloggable = turn_line(Some(&summary), &event, Some(&draft), None);
    assert!(unloggable.contains("unloggable metrics"));
    let on = d(r#"{"speculative": true}"#);
    assert!(final_decode_line(&unloggable, &on).is_none());
    for text in ["crucible_turn {not json", "crucible_turn [1]", "crucible_prefill {}"] {
        assert!(final_decode_line(text, &on).is_none(), "{text}");
    }
}

#[test]
fn test_prefill_line_names_the_turn_only_for_a_continuation() {
    let turn = d(r#"{"request_id": 9, "t_first_gpu": 10.0}"#);
    let plain = body(&prefill_line(&turn, 4, 8, 11.0, None));
    let mut keys: Vec<String> = plain.as_dict().expect("dict").keys().cloned().collect();
    keys.sort();
    assert_eq!(keys, vec!["done", "elapsed_s", "request_id", "total"]);
    let cont = body(&prefill_line(&turn, 4, 8, 11.0, Some(&Value::Int(3))));
    let mut cont = cont.as_dict().expect("dict").clone();
    assert!(same(cont.shift_remove("turn_request_id").as_ref(), "3"));
    assert_eq!(cont.keys().collect::<Vec<_>>(), plain.as_dict().expect("dict").keys().collect::<Vec<_>>());
}

//! The backend cases of server/tests/test_turn_stats.py (spec_rounds and draft counts on the crucible_turn line) and
//! server/tests/test_live_drafts.py (the crucible_decode lines). Each test names its Python test.
use super::backend::SubmitOptions;
use super::lines::{emit_turn, int_of, request_line};
use super::testkit::*;
use crate::request::Request;
use crucible_chat::thinking::ThinkCap;
use crucible_chat::{Dict, Value};

fn none() -> SubmitOptions {
    SubmitOptions::new()
}

fn req(max_tokens: i64, spec: i64) -> Request {
    request_kind(&format!(r#"{{"prompt": "x", "max_tokens": {max_tokens}, "spec": {spec}}}"#), "completion")
}

fn backend(
    streams: i64,
    env: &[(&str, &str)],
    change: impl FnOnce(&mut super::batch_backend::BatchOptions),
) -> Started {
    let mut options = fake_options(env);
    options.streams = streams;
    options.output_timeout = 30.0;
    change(&mut options);
    start(options)
}

fn parsed(lines: &[String], kind: &str) -> Vec<Value> {
    let prefix = format!("{kind} ");
    lines.iter().filter_map(|l| l.strip_prefix(&prefix)).map(v).collect()
}

fn i(line: &Value, key: &str) -> i64 {
    int_of(line.get(key)).unwrap_or_else(|| panic!("{key}: {line:?}"))
}

fn id_of(job: &super::job::SchedJob) -> Value {
    job.turn_get("request_id").expect("request_id")
}

// ---- test_turn_stats.py

const SLOTS: (&str, &str) = ("FAKE_SLOT_CONTEXTS", "128,128");

#[test]
fn test_solo_spec_turn_counts_rounds_and_accepted_drafts() {
    let b = backend(2, &[SLOTS], |_| {});
    assert_eq!(collect(&b.submit_job(&[1, 2, 3], &req(10, 7), &none()).expect("submit")).len(), 10);
    let turns = parsed(&b.sink.lines(), "crucible_turn");
    assert_eq!(turns.len(), 1);
    // Token 1 comes from the prompt; three solo steps of three tokens each give the other nine.
    assert_eq!((i(&turns[0], "spec_rounds"), i(&turns[0], "draft_accepted")), (3, 6));
}

#[test]
fn test_plain_turn_accepts_no_drafts() {
    let b = backend(2, &[SLOTS], |_| {});
    collect(&b.submit_job(&[1, 2, 3], &req(5, 0), &none()).expect("submit"));
    let turns = parsed(&b.sink.lines(), "crucible_turn");
    assert_eq!(turns.len(), 1);
    assert_eq!((i(&turns[0], "spec_rounds"), i(&turns[0], "draft_accepted")), (4, 0));
}

#[test]
fn test_packed_verify_passes_count_for_every_decoder() {
    let b = backend(2, &[SLOTS, ("FAKE_DELAY", ".002")], |_| {});
    let jobs: Vec<_> =
        [[1, 2, 3], [4, 5, 6]].iter().map(|ids| b.submit_job(ids, &req(9, 7), &none()).expect("submit")).collect();
    for job in &jobs {
        collect(job);
    }
    let mut ids: Vec<i64> = jobs.iter().map(|j| int_of(Some(&id_of(j))).expect("id")).collect();
    ids.sort();
    assert!(trace_ops(&b, 0.0).into_iter().any(|(op, mut r)| {
        r.sort();
        op == "verify_step" && r == ids
    }));
    for turn in parsed(&b.sink.lines(), "crucible_turn") {
        // Every token after the first came from a counted round: one correction per round, the rest accepted.
        let accepted = i(&turn, "draft_accepted");
        assert!(accepted == i(&turn, "completion_tokens") - 1 - i(&turn, "spec_rounds") && accepted > 0, "{turn:?}");
    }
}

#[test]
fn test_decode_passes_inside_a_prompt_chunk_count() {
    let b = backend(2, &[SLOTS, ("FAKE_PREFILL_ROWS", "16")], |o| {
        o.prefill_interleave = 8;
        o.interleave_min_rows = 0;
    });
    let decoder = b.submit_job(&[1], &req(30, 0), &none()).expect("submit");
    assert_eq!(
        decoder.events.get_timeout(3.0).as_ref().and_then(|e| e.get("event")).and_then(Value::as_str),
        Some("token")
    );
    let long = b.submit_job(&(0..40).collect::<Vec<_>>(), &req(2, 0), &none()).expect("submit");
    while decoder.events.get_timeout(5.0).as_ref().and_then(|e| e.get("event")).and_then(Value::as_str) != Some("done")
    {
    }
    collect(&long);
    let entries = b.shared.trace.since(0.0);
    let (long_id, decoder_id) = (id_of(&long), id_of(&decoder));
    let same_id = |a: &Value, b: &Value| crucible_chat::value::py_eq(a, b);
    let chunks: Vec<_> = entries
        .iter()
        .filter(|e| e.op == "prefill" && e.request_ids.len() == 1 && same_id(&e.request_ids[0], &long_id))
        .collect();
    let inside = entries.iter().any(|e| {
        e.op == "verify_step"
            && e.request_ids.iter().any(|r| same_id(r, &decoder_id))
            && chunks.iter().any(|c| c.t_start <= e.t_start && e.t_end <= c.t_end)
    });
    assert!(inside);
    let turn = parsed(&b.sink.lines(), "crucible_turn")
        .into_iter()
        .find(|t| t.get("request_id").is_some_and(|r| same_id(r, &decoder_id)))
        .expect("the decoder's line");
    assert_eq!((i(&turn, "spec_rounds"), i(&turn, "draft_accepted")), (29, 0));
}

#[test]
fn test_engine_draft_counters_reach_the_turn_line() {
    let b = backend(2, &[SLOTS, ("FAKE_DRAFT_STATS", "1")], |_| {});
    collect(&b.submit_job(&[1, 2, 3], &req(10, 7), &none()).expect("submit"));
    collect(&b.submit_job(&[1, 2, 3], &req(4, 0), &none()).expect("submit"));
    let turns = parsed(&b.sink.lines(), "crucible_turn");
    assert_eq!(turns.len(), 2);
    let (spec, plain) = (&turns[0], &turns[1]);
    assert_eq!((i(spec, "draft_proposed"), i(spec, "draft_accepted"), i(spec, "spec_rounds")), (40, 22, 11));
    // An engine without counters for this job (spec 0): the worker's counts, and no draft_proposed.
    assert_eq!((i(plain, "spec_rounds"), i(plain, "draft_accepted")), (3, 0));
    assert!(plain.get("draft_proposed").is_none());
}

#[test]
fn test_position_counters_reach_the_turn_line_and_detail_only_with_the_flag() {
    let b = backend(2, &[SLOTS, ("FAKE_DRAFT_STATS", "1")], |_| {});
    let job = b.submit_job(&[1, 2, 3], &req(10, 7), &none()).expect("submit");
    collect(&job);
    b.shared.config_mut().draft_detail = true;
    let flagged = b.submit_job(&[1, 2, 3], &req(10, 7), &none()).expect("submit");
    collect(&flagged);
    let plain = b.submit_job(&[1, 2, 3], &req(4, 0), &none()).expect("submit");
    collect(&plain);
    let turns = parsed(&b.sink.lines(), "crucible_turn");
    assert_eq!(turns.len(), 3);
    let (first, second, third) = (&turns[0], &turns[1], &turns[2]);
    assert!(same(first.get("draft_pos_proposed"), "[11, 9, 7, 5, 4, 2, 2]"));
    assert!(same(first.get("draft_len_hist"), "[0, 2, 2, 2, 1, 2, 0, 2]"));
    assert!(same(first.get("draft_passes"), "14") && same(first.get("draft_ms"), "21.5"));
    // The per-token lists never reach the turn line.
    assert!(second.get("draft_tally").is_none() && second.get("draft_miss").is_none());
    assert!(job.turn_get("draft_event").is_none());
    assert!(same(flagged.turn_get("draft_event").as_ref().and_then(|e| e.get("draft_miss")), "[[71, 2, 99, 2]]"));
    assert!(third.get("draft_pos_proposed").is_none() && plain.turn_get("draft_event").is_none());
    // spec 0
}

// ---- test_live_drafts.py

const KEYS: [&str; 6] =
    ["request_id", "completion_tokens", "spec_rounds", "draft_proposed", "draft_accepted", "elapsed_s"];
const LIVE: [(&str, &str); 2] = [("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_LIVE_DRAFTS", "1")];

/// decode_values: the KEYS of a turn line, with elapsed_s from decode_s
fn decode_values(fields: &Value) -> Value {
    let mut out = Dict::new();
    for key in KEYS {
        if let Some(value) = fields.get(key) {
            out.insert(key.into(), value.clone());
        }
    }
    let elapsed = fields.get("elapsed_s").or_else(|| fields.get("decode_s")).cloned().unwrap_or(Value::Null);
    out.insert("elapsed_s".into(), elapsed);
    Value::Dict(out)
}

fn equal(a: &Value, b: &Value) -> bool {
    crucible_chat::value::py_eq(a, b)
}

/// The cumulative KEYS of a line never go down.
fn non_decreasing(lines: &[&Value]) {
    for pair in lines.windows(2) {
        for key in &KEYS[1..] {
            let (a, b) = (num(pair[0].get(key)), num(pair[1].get(key)));
            assert!(a.is_none() || b >= a, "{key}: {:?} {:?}", pair[0], pair[1]);
        }
    }
}

#[test]
fn test_solo_spec_turn_writes_live_lines_and_a_final_line_equal_to_crucible_turn() {
    let b = backend(2, &LIVE, |_| {});
    b.with_state(|s| s.decode_line_seconds = 0.0);
    assert_eq!(collect(&b.submit_job(&[1, 2, 3], &req(10, 7), &none()).expect("submit")).len(), 10);
    let lines = b.sink.lines();
    let (decode, turns) = (parsed(&lines, "crucible_decode"), parsed(&lines, "crucible_turn"));
    assert_eq!(turns.len(), 1);
    let turn = &turns[0];
    // Three solo steps of three tokens: a line after each of the first two, then the final line.
    assert_eq!(decode.iter().map(|l| i(l, "completion_tokens")).collect::<Vec<_>>(), vec![4, 7, 10]);
    assert_eq!(decode.iter().map(|l| i(l, "draft_proposed")).collect::<Vec<_>>(), vec![3, 6, 9]);
    assert!(equal(decode.last().expect("a line"), &decode_values(turn)), "{decode:?} {turn:?}");
    assert_eq!((i(turn, "spec_rounds"), i(turn, "draft_proposed"), i(turn, "draft_accepted")), (3, 9, 6));
    assert_eq!(lines.iter().position(|l| l.starts_with("crucible_turn ")), Some(lines.len() - 1));
    assert!(decode
        .iter()
        .all(|l| equal(l.get("request_id").unwrap_or(&Value::Null), turn.get("request_id").unwrap_or(&Value::Null))));
}

#[test]
fn test_packed_turns_write_lines_for_speculative_requests_only() {
    let b = backend(
        4,
        &[("FAKE_SLOT_CONTEXTS", "128,128,128,128"), ("FAKE_LIVE_DRAFTS", "1"), ("FAKE_DELAY", ".002")],
        |_| {},
    );
    b.with_state(|s| s.decode_line_seconds = 0.0);
    let jobs: Vec<_> = (0..4)
        .map(|n| b.submit_job(&[1, 2, 3 + n], &req(24, if n % 2 == 1 { 7 } else { 0 }), &none()).expect("submit"))
        .collect();
    for job in &jobs {
        collect(job);
    }
    let lines = b.sink.lines();
    let turns = parsed(&lines, "crucible_turn");
    let speculative: Vec<Value> =
        jobs.iter().filter(|j| j.turn_get("speculative").is_some_and(|s| s.truthy())).map(|j| id_of(j)).collect();
    let decode = parsed(&lines, "crucible_decode");
    assert_eq!(speculative.len(), 2);
    let draft_lines: Vec<&Value> = decode.iter().filter(|l| l.get("draft_proposed").is_some()).collect();
    assert!(draft_lines
        .iter()
        .all(|l| speculative.iter().any(|id| equal(l.get("request_id").unwrap_or(&Value::Null), id))));
    for id in &speculative {
        let mine: Vec<&Value> =
            draft_lines.iter().copied().filter(|l| l.get("request_id").is_some_and(|r| equal(r, id))).collect();
        assert!(mine.len() >= 2);
        non_decreasing(&mine);
        let turn = turns.iter().find(|t| t.get("request_id").is_some_and(|r| equal(r, id))).expect("turn line");
        assert!(equal(mine[mine.len() - 1], &decode_values(turn)));
    }
    let plain: Vec<Value> =
        jobs.iter().filter(|j| !j.turn_get("speculative").is_some_and(|s| s.truthy())).map(|j| id_of(j)).collect();
    for id in &plain {
        let mine: Vec<&Value> = decode.iter().filter(|l| l.get("request_id").is_some_and(|r| equal(r, id))).collect();
        assert!(!mine.is_empty(), "plain decode writes progress lines");
        assert!(mine.iter().all(|l| l.get("tok_s").is_some() && l.get("draft_proposed").is_none()));
    }
}

#[test]
fn test_live_lines_keep_the_rate_limit_on_the_backend() {
    let b = backend(2, &[LIVE[0], LIVE[1], ("FAKE_DELAY", ".01")], |_| {});
    b.with_state(|s| s.decode_line_seconds = 0.05);
    collect(&b.submit_job(&[1, 2, 3], &req(60, 7), &none()).expect("submit"));
    let decode = parsed(&b.sink.lines(), "crucible_decode");
    let live: Vec<f64> =
        decode[..decode.len() - 1].iter().map(|l| num(l.get("elapsed_s")).expect("elapsed_s")).collect();
    assert!(live.len() >= 2);
    assert!(live[0] >= 0.05 - 1e-4 && live.windows(2).all(|w| w[1] - w[0] >= 0.05 - 2e-4), "{live:?}");
}

#[test]
fn test_plain_turn_writes_no_decode_line() {
    let b = backend(2, &LIVE, |_| {});
    b.with_state(|s| s.decode_line_seconds = 0.0);
    collect(&b.submit_job(&[1, 2, 3], &req(10, 0), &none()).expect("submit"));
    let lines = b.sink.lines();
    let decode = parsed(&lines, "crucible_decode");
    assert_eq!(parsed(&lines, "crucible_turn").len(), 1);
    assert!(!decode.is_empty(), "plain decode writes progress lines");
    assert!(decode.iter().all(|l| l.get("tok_s").is_some() && l.get("draft_proposed").is_none()));
    assert!(decode.iter().all(|l| i(l, "completion_tokens") > 0));
}

#[test]
fn test_old_engine_writes_no_decode_line() {
    let b = backend(2, &[SLOTS], |_| {});
    b.with_state(|s| s.decode_line_seconds = 0.0);
    collect(&b.submit_job(&[1, 2, 3], &req(10, 7), &none()).expect("submit"));
    let lines = b.sink.lines();
    let turns = parsed(&lines, "crucible_turn");
    assert_eq!(turns.len(), 1);
    assert!(turns[0].get("draft_proposed").is_none());
    let decode = parsed(&lines, "crucible_decode");
    assert!(!decode.is_empty(), "an engine without live draft counters still writes decode progress");
    assert!(decode.iter().all(|l| l.get("tok_s").is_some() && l.get("draft_proposed").is_none()));
}

#[test]
fn test_closed_think_turn_keeps_one_request_id_and_cumulative_counts() {
    // The two engine jobs of a closed think turn write their lines under the first job's request_id, with counts over
    // both jobs.
    let b = backend(2, &[LIVE[0], LIVE[1], ("FAKE_CHECKPOINTS", "1"), ("FAKE_DELAY", ".002")], |_| {});
    b.with_state(|s| s.decode_line_seconds = 0.0);
    let (cap, close) = (5, 3);
    let options = SubmitOptions { log_turn: false, think_cap: Some(cap), ..SubmitOptions::new() };
    let first = b.submit_job(&[1, 2, 3, 4], &req(40, 7), &options).expect("submit");
    let mut seen = 0;
    while seen < cap {
        let event = first.events.get_timeout(3.0).expect("an event");
        seen += i64::from(event.get("event").and_then(Value::as_str) == Some("token"));
    }
    // http.close_thinking: the cap tokens and the close text
    first.with_turn(|t| {
        t.insert("closed_count".into(), Value::Int(cap + close));
    });
    let follow = SubmitOptions { log_turn: false, ..SubmitOptions::new() };
    let cont = b.continue_with(&first, &[1, 2, 3, 4, 5, 6], &req(6, 7), &follow).expect("continue");
    let (ids, cont_event) = collect_done(&cont);
    let counts = d(&format!(
        r#"{{"prompt_tokens": 4, "completion_tokens": {}, "finish_reason": "length"}}"#,
        cap + close + ids.len() as i64
    ));
    let cont_turn = cont.with_turn(|t| t.clone());
    let cont_event = cont_event.as_dict().cloned().expect("a dict");
    let mut lines = b.sink.lines();
    first.with_turn(|turn| {
        let text = request_line(
            turn,
            &counts,
            Some(&ThinkCap { tokens: cap, by: "answer_room" }),
            Some(&cont_turn),
            Some(&cont_event),
        );
        emit_turn(&text, turn, &mut |line| lines.push(line.to_string()));
    });
    let decode = parsed(&lines, "crucible_decode");
    let turns = parsed(&lines, "crucible_turn");
    assert_eq!(turns.len(), 1);
    let turn = &turns[0];
    let (first_id, cont_id) = (id_of(&first), id_of(&cont));
    assert!(equal(turn.get("request_id").expect("id"), &first_id) && !equal(&first_id, &cont_id));
    assert!(equal(turn.get("cont_request_id").expect("cont id"), &cont_id));
    assert!(decode.iter().all(|l| equal(l.get("request_id").expect("id"), &first_id)));
    // The continuation's prefill lines carry its own id; turn_request_id names the turn for the gateway (train 23).
    let prefill = parsed(&lines, "crucible_prefill");
    let own: Vec<_> = prefill.iter().filter(|l| l.get("request_id").is_some_and(|r| equal(r, &cont_id))).collect();
    let base: Vec<_> = prefill.iter().filter(|l| l.get("request_id").is_some_and(|r| equal(r, &first_id))).collect();
    assert!(
        !own.is_empty() && own.iter().all(|l| l.get("turn_request_id").is_some_and(|r| equal(r, &first_id))),
        "{prefill:?}"
    );
    assert!(!base.is_empty() && base.iter().all(|l| l.get("turn_request_id").is_none()), "{prefill:?}");
    non_decreasing(&decode.iter().collect::<Vec<_>>());
    // The continuation's lines start from the client's count at the close.
    let cont_lines: Vec<_> = decode[..decode.len() - 1].iter().filter(|l| i(l, "completion_tokens") > cap).collect();
    assert!(!cont_lines.is_empty() && i(cont_lines[0], "completion_tokens") > cap + close);
    // The engine counters of both jobs: the first job's last step counters stand in for its done event.
    let live = first.turn_get("draft_live").expect("draft_live");
    let final_event = Value::Dict(cont_event);
    assert_eq!(i(turn, "draft_proposed"), i(&live, "draft_proposed") + i(&final_event, "draft_proposed"));
    assert_eq!(i(turn, "spec_rounds"), i(&live, "spec_steps") + i(&final_event, "spec_steps"));
    assert!(equal(decode.last().expect("a line"), &decode_values(turn)));
}

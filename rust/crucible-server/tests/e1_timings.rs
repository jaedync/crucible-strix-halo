//! E1 mirror tests of server/timings.py (rust/crucible-server/src/timings.rs). Python original:
//! server/tests/test_timings.py. The jobs are fakes whose turn() is the Python SimpleNamespace(turn=...).
use crucible_server::error::Res;
use crucible_server::timings::{draft_counters, timings};
use crucible_server::traits::{Job, JobRef};
use crucible_server::{Dict, Value};
use proptest::prelude::*;
use std::sync::Arc;

proptest! {
    #[test]
    fn rates_use_uncached_tokens_and_elapsed_seconds(
        prompt in 1i64..=1_000_000, cached in 0i64..=1_000_000, output in 0i64..1024, seconds in 0u32..120,
    ) {
        let elapsed = f64::from(seconds);
        let job = turn(Some(0.0), Some(elapsed), Some(2.0 * elapsed));
        let result = timings(&[job], prompt, output, Some(&Value::Int(cached)), None, None).unwrap();
        prop_assert!(finite(&result));
        let fresh = (prompt - cached).max(0);
        prop_assert_eq!(i(&result, "prompt_n"), fresh);
        for (name, count) in [("prompt", fresh), ("predicted", output)] {
            let per_second = f(&result, &format!("{name}_per_second"));
            let per_token = f(&result, &format!("{name}_per_token_ms"));
            if seconds == 0 || count == 0 {
                prop_assert_eq!((per_second, per_token), (0.0, 0.0));
            } else {
                prop_assert!(approx(per_second * elapsed, count as f64));
                prop_assert!(approx(per_second * per_token, 1000.0));
            }
        }
    }

    #[test]
    fn accepted_draft_count_is_monotone_in_visible_tokens(
        proposed in 1i64..1024, accepted in 0i64..1024, visible in 0i64..1024, extra in 0i64..1024,
    ) {
        let event = done_event(Some((proposed, accepted, 1)));
        let count = |n| k(&draft_counters(&[default_turn()], &event, n).unwrap(), "draft_n_accepted");
        let before = count(visible);
        let after = count(visible + extra);
        prop_assert_eq!(before, accepted.min(proposed).min(visible));
        prop_assert!((before..=before + extra).contains(&after));
        prop_assert_eq!(after, accepted.min(proposed).min(visible + extra));
    }
}

const FIELDS: [&str; 9] = [
    "cache_n",
    "prompt_n",
    "prompt_ms",
    "prompt_per_token_ms",
    "prompt_per_second",
    "predicted_n",
    "predicted_ms",
    "predicted_per_token_ms",
    "predicted_per_second",
];

struct TurnJob(Value);

impl Job for TurnJob {
    fn next_event(&self, _timeout: f64) -> Res<Option<Value>> {
        Ok(None)
    }
    fn cancel(&self) {}
    fn turn(&self) -> Value {
        self.0.clone()
    }
}

fn clock(v: Option<f64>) -> Value {
    v.map(Value::Float).unwrap_or(Value::Null)
}

/// turn(submit=100.0, first=100.5, done=102.5)
fn turn(submit: Option<f64>, first: Option<f64>, done: Option<f64>) -> JobRef {
    let mut d = Dict::new();
    d.insert("t_submit".into(), clock(submit));
    d.insert("t_first_token".into(), clock(first));
    d.insert("t_done".into(), clock(done));
    Arc::new(TurnJob(Value::Dict(d)))
}

fn default_turn() -> JobRef {
    turn(Some(100.0), Some(100.5), Some(102.5))
}

fn f(result: &Dict, name: &str) -> f64 {
    match result.get(name) {
        Some(Value::Float(x)) => *x,
        Some(Value::Int(i)) => *i as f64,
        other => panic!("{name}: {other:?}"),
    }
}

/// An int field (Python int, never a float).
fn i(result: &Dict, name: &str) -> i64 {
    match result.get(name) {
        Some(Value::Int(x)) => *x,
        other => panic!("{name}: {other:?}"),
    }
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * b.abs().max(1e-12)
}

fn finite(result: &Dict) -> bool {
    result.values().all(|v| !matches!(v, Value::Float(x) if !x.is_finite()))
}

#[test]
fn timings_keep_unrepresentable_intervals_and_rates_out_of_json() {
    for first in [f64::MAX, f64::MIN_POSITIVE, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let job = turn(Some(0.0), Some(first), Some(2.0));
        let result = timings(&[job], 1000, 1, None, None, None).unwrap();
        assert!(finite(&result), "{result:?}");
    }
}

/// server/tests/test_timings.py::test_llama_cpp_names_and_units
#[test]
fn timings_llama_cpp_names_and_units() {
    let result = timings(&[default_turn()], 1000, 81, Some(&Value::Int(200)), None, None).unwrap();
    assert_eq!(result.keys().map(String::as_str).collect::<Vec<_>>(), FIELDS);
    assert_eq!(i(&result, "cache_n"), 200);
    assert_eq!(i(&result, "prompt_n"), 800);
    assert!(approx(f(&result, "prompt_ms"), 500.0));
    assert!(approx(f(&result, "prompt_per_token_ms"), 500.0 / 800.0));
    assert!(approx(f(&result, "prompt_per_second"), 1600.0));
    assert_eq!(i(&result, "predicted_n"), 81);
    assert!(approx(f(&result, "predicted_ms"), 2000.0));
    assert!(approx(f(&result, "predicted_per_token_ms"), 2000.0 / 81.0));
    assert!(approx(f(&result, "predicted_per_second"), 40.5));
}

/// server/tests/test_timings.py::test_no_cache_count_means_the_whole_prompt
#[test]
fn timings_no_cache_count_means_the_whole_prompt() {
    let result = timings(&[default_turn()], 10, 2, None, None, None).unwrap();
    assert_eq!((i(&result, "cache_n"), i(&result, "prompt_n")), (0, 10));
}

/// server/tests/test_timings.py::test_a_continuation_ends_at_the_last_job
#[test]
fn timings_a_continuation_ends_at_the_last_job() {
    let jobs = [turn(Some(100.0), Some(100.5), Some(101.0)), turn(Some(101.0), Some(101.2), Some(103.5))];
    let result = timings(&jobs, 4, 10, None, None, None).unwrap();
    assert!(approx(f(&result, "prompt_ms"), 500.0));
    assert!(approx(f(&result, "predicted_ms"), 3000.0));
}

/// server/tests/test_timings.py::test_a_job_without_a_done_time_ends_now
#[test]
fn timings_a_job_without_a_done_time_ends_now() {
    let result = timings(&[turn(Some(100.0), Some(100.5), None)], 4, 3, None, Some(101.5), None).unwrap();
    assert!(approx(f(&result, "predicted_ms"), 1000.0));
}

/// server/tests/test_timings.py::test_zero_times_give_zero_rates_never_infinity
#[test]
fn timings_zero_times_give_zero_rates_never_infinity() {
    let result = timings(&[turn(Some(100.0), Some(100.0), Some(100.0))], 4, 1, None, None, None).unwrap();
    for name in ["prompt_per_second", "predicted_per_second", "prompt_per_token_ms", "predicted_per_token_ms"] {
        assert_eq!(f(&result, name), 0.0, "{name}");
    }
    assert!(finite(&result));
}

/// server/tests/test_timings.py::test_no_tokens_and_no_prompt_tokens
#[test]
fn timings_no_tokens_and_no_prompt_tokens() {
    let result = timings(&[turn(Some(100.0), None, Some(102.5))], 4, 0, Some(&Value::Int(4)), None, None).unwrap();
    assert_eq!((i(&result, "prompt_n"), i(&result, "predicted_n")), (0, 0));
    assert!(approx(f(&result, "prompt_ms"), 2500.0));
    assert_eq!(f(&result, "predicted_ms"), 0.0);
    assert!(finite(&result));
}

/// server/tests/test_timings.py::test_no_clock_no_timings[4 cases]
#[test]
fn timings_no_clock_no_timings() {
    let mut no_submit = Dict::new();
    no_submit.insert("t_submit".into(), Value::Null);
    // [], [SimpleNamespace()] (no turn attribute: getattr gives None), [SimpleNamespace(turn=None)], [turn(t_submit=None)]
    let cases: [Vec<JobRef>; 4] = [
        vec![],
        vec![Arc::new(TurnJob(Value::Null))],
        vec![Arc::new(TurnJob(Value::Null))],
        vec![Arc::new(TurnJob(Value::Dict(no_submit)))],
    ];
    for jobs in cases {
        assert!(timings(&jobs, 4, 1, None, None, None).is_none());
    }
}

// The draft counters of the timings object (draft_counters): native tests, the Python original has none.

/// turn(100.0, 100.5, 102.5) with extra fields on the turn record.
fn turn_with(extra: &[(&str, Value)]) -> JobRef {
    let mut d = Dict::new();
    d.insert("t_submit".into(), clock(Some(100.0)));
    d.insert("t_first_token".into(), clock(Some(100.5)));
    d.insert("t_done".into(), clock(Some(102.5)));
    for (k, v) in extra {
        d.insert((*k).into(), v.clone());
    }
    Arc::new(TurnJob(Value::Dict(d)))
}

/// The engine's step counters (note_token keeps the latest as the turn's draft_live).
fn draft_dict(proposed: i64, accepted: i64, steps: i64) -> Value {
    let mut d = Dict::new();
    d.insert("draft_proposed".into(), Value::Int(proposed));
    d.insert("draft_accepted".into(), Value::Int(accepted));
    d.insert("spec_steps".into(), Value::Int(steps));
    Value::Dict(d)
}

/// A done event, with the engine's draft counters when draft names them.
fn done_event(draft: Option<(i64, i64, i64)>) -> Dict {
    let mut d = Dict::new();
    d.insert("event".into(), Value::str("done"));
    if let Some((p, a, s)) = draft {
        d.insert("draft_proposed".into(), Value::Int(p));
        d.insert("draft_accepted".into(), Value::Int(a));
        d.insert("spec_steps".into(), Value::Int(s));
    }
    d
}

/// The event the API sends when a text stop ended the reply before the job's done event.
fn stopped_event() -> Dict {
    let mut d = Dict::new();
    d.insert("finish_reason".into(), Value::str("stop"));
    d
}

/// A draft counter of the wire object (an int, never a float).
fn k(result: &Dict, name: &str) -> i64 {
    match result.get(name) {
        Some(Value::Int(x)) => *x,
        other => panic!("{name}: {other:?}"),
    }
}

/// A speculative request's done event counters come through as the llama.cpp draft fields (llama-swap).
#[test]
fn draft_counters_take_the_done_event_counters() {
    let jobs = [turn_with(&[("speculative", Value::Bool(true))])];
    let d = draft_counters(&jobs, &done_event(Some((36, 15, 6))), 21).unwrap();
    assert_eq!((k(&d, "draft_n"), k(&d, "draft_n_accepted"), k(&d, "draft_rounds")), (36, 15, 6));
}

/// The three keys ride the timings object, after the nine llama.cpp fields.
#[test]
fn draft_keys_follow_the_nine_timings_fields() {
    let jobs = [turn_with(&[])];
    let d = draft_counters(&jobs, &done_event(Some((36, 15, 6))), 21).unwrap();
    let result = timings(&jobs, 23, 21, Some(&Value::Int(23)), None, Some(&d)).unwrap();
    let mut want: Vec<&str> = FIELDS.to_vec();
    want.extend_from_slice(&["draft_n", "draft_n_accepted", "draft_rounds"]);
    assert_eq!(result.keys().map(String::as_str).collect::<Vec<_>>(), want);
    assert_eq!(k(&result, "draft_n"), 36);
}

/// A turn that never drafted keeps the nine fields: the keys are omitted, so llama-swap stores -1 and not 0.0%.
#[test]
fn draft_counters_absent_when_drafting_never_ran() {
    // The worker's spec_rounds counts stand in for the missing engine counters, and they name no proposed count.
    let jobs = [turn_with(&[("spec_rounds", Value::Int(9)), ("round_tokens", Value::Int(9))])];
    assert!(draft_counters(&jobs, &done_event(None), 10).is_none());
    let result = timings(&jobs, 4, 10, None, None, None).unwrap();
    assert_eq!(result.keys().count(), 9);
}

/// A text stop cancels the job before its done event: its last step counters (draft_live) stand in.
#[test]
fn draft_counters_stand_in_from_draft_live_without_a_done_event() {
    let jobs = [turn_with(&[("draft_live", draft_dict(9, 6, 3))])];
    let d = draft_counters(&jobs, &stopped_event(), 10).unwrap();
    assert_eq!((k(&d, "draft_n"), k(&d, "draft_n_accepted"), k(&d, "draft_rounds")), (9, 6, 3));
}

/// A closed think turn counts both jobs: the cancelled first job's draft_live and the continuation's done event.
#[test]
fn draft_counters_sum_a_closed_think_continuation() {
    let first = turn_with(&[("speculative", Value::Bool(true)), ("draft_live", draft_dict(9, 6, 3))]);
    let cont = turn_with(&[("speculative", Value::Bool(true))]);
    let d = draft_counters(&[first, cont], &done_event(Some((6, 4, 2))), 16).unwrap();
    assert_eq!((k(&d, "draft_n"), k(&d, "draft_n_accepted"), k(&d, "draft_rounds")), (15, 10, 5));
}

/// The invariants: draft_n_accepted <= draft_n and draft_n_accepted <= predicted_n.
#[test]
fn draft_accepted_stays_within_draft_n_and_predicted_n() {
    let jobs = [turn_with(&[])];
    let d = draft_counters(&jobs, &done_event(Some((36, 40, 6))), 21).unwrap();
    assert_eq!((k(&d, "draft_n"), k(&d, "draft_n_accepted")), (36, 21));
}

/// A counter must never fail a request: a malformed draft_live omits the keys like metrics.py omits a malformed counter.
#[test]
fn draft_counters_omit_a_malformed_draft_live() {
    let jobs = [turn_with(&[("draft_live", Value::str("x"))])];
    assert!(draft_counters(&jobs, &done_event(None), 10).is_none());
}

/// The crucible_turn line omits the counters when a decoded job of the turn reported none: so does the wire.
#[test]
fn draft_counters_omit_when_a_decoded_job_reported_nothing() {
    let first = turn_with(&[("speculative", Value::Bool(true)), ("spec_rounds", Value::Int(3))]);
    let cont = turn_with(&[("speculative", Value::Bool(true)), ("spec_rounds", Value::Int(2))]);
    assert!(draft_counters(&[first, cont], &done_event(Some((6, 4, 2))), 10).is_none());
}

/// Speculation enabled without a verification round (max_tokens 1, an immediate EOS, a lookup-only turn) gets no
/// keys: the engine's zero counters must not become a 0.0% acceptance rate in the client.
#[test]
fn draft_counters_omit_a_turn_without_a_round() {
    let jobs = [turn_with(&[("speculative", Value::Bool(true))])];
    assert!(draft_counters(&jobs, &done_event(Some((0, 0, 0))), 1).is_none());
    assert!(draft_counters(&jobs, &done_event(Some((3, 0, 0))), 5).is_none());
}

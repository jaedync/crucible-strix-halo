//! E1 mirror tests of server/timings.py (rust/crucible-server/src/timings.rs). Python original:
//! server/tests/test_timings.py. The jobs are fakes whose turn() is the Python SimpleNamespace(turn=...).
use crucible_server::error::Res;
use crucible_server::timings::timings;
use crucible_server::traits::{Job, JobRef};
use crucible_server::{Dict, Value};
use std::sync::Arc;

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

/// server/tests/test_timings.py::test_llama_cpp_names_and_units
#[test]
fn timings_llama_cpp_names_and_units() {
    let result = timings(&[default_turn()], 1000, 81, Some(&Value::Int(200)), None).unwrap();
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
    let result = timings(&[default_turn()], 10, 2, None, None).unwrap();
    assert_eq!((i(&result, "cache_n"), i(&result, "prompt_n")), (0, 10));
}

/// server/tests/test_timings.py::test_a_continuation_ends_at_the_last_job
#[test]
fn timings_a_continuation_ends_at_the_last_job() {
    let jobs = [turn(Some(100.0), Some(100.5), Some(101.0)), turn(Some(101.0), Some(101.2), Some(103.5))];
    let result = timings(&jobs, 4, 10, None, None).unwrap();
    assert!(approx(f(&result, "prompt_ms"), 500.0));
    assert!(approx(f(&result, "predicted_ms"), 3000.0));
}

/// server/tests/test_timings.py::test_a_job_without_a_done_time_ends_now
#[test]
fn timings_a_job_without_a_done_time_ends_now() {
    let result = timings(&[turn(Some(100.0), Some(100.5), None)], 4, 3, None, Some(101.5)).unwrap();
    assert!(approx(f(&result, "predicted_ms"), 1000.0));
}

/// server/tests/test_timings.py::test_zero_times_give_zero_rates_never_infinity
#[test]
fn timings_zero_times_give_zero_rates_never_infinity() {
    let result = timings(&[turn(Some(100.0), Some(100.0), Some(100.0))], 4, 1, None, None).unwrap();
    for name in ["prompt_per_second", "predicted_per_second", "prompt_per_token_ms", "predicted_per_token_ms"] {
        assert_eq!(f(&result, name), 0.0, "{name}");
    }
    assert!(finite(&result));
}

/// server/tests/test_timings.py::test_no_tokens_and_no_prompt_tokens
#[test]
fn timings_no_tokens_and_no_prompt_tokens() {
    let result = timings(&[turn(Some(100.0), None, Some(102.5))], 4, 0, Some(&Value::Int(4)), None).unwrap();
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
        assert!(timings(&jobs, 4, 1, None, None).is_none());
    }
}

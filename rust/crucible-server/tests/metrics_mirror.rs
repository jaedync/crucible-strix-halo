//! The metrics.py calls of the Python test suite, replayed on the Rust port (server/metrics.py ->
//! crucible_server::metrics). tests/data/metrics_mirror.jsonl holds the arguments and the Python results of the
//! server.metrics calls that each Python test made (recorded with the Python server, v0.42.11). Each #[test] here
//! replays the calls of one Python test file and needs the same bytes (lines) or the same JSON (dicts).
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::thinking::ThinkCap;
use crucible_chat::{Dict, Value};
use crucible_server::metrics;
use std::collections::BTreeSet;

const DATA: &str = include_str!("data/metrics_mirror.jsonl");

fn dumps(v: &Value) -> String {
    pyjson::dumps_with(v, &DumpOptions::python(true)).expect("allow_nan")
}

fn dict_of(v: &Value) -> Option<Dict> {
    v.as_dict().cloned()
}

fn opt_dict(v: Option<&Value>) -> Option<Dict> {
    v.and_then(dict_of)
}

fn text(v: Option<&String>) -> Value {
    v.map_or(Value::Null, Value::str)
}

fn by(name: &str) -> &'static str {
    match name {
        "answer_room" => "answer_room",
        "max_thinking_tokens" => "max_thinking_tokens",
        other => Box::leak(other.to_string().into_boxed_str()),
    }
}

/// The Rust result of one recorded call: Some((rust, python)) to compare, None for a call that the Rust API does not
/// take (an argument type that only Python has).
fn replay(record: &Dict) -> Option<(String, String)> {
    let inp = record["inp"].as_dict().expect("inputs");
    let out = &record["out"];
    let post = record.get("post").unwrap_or(&Value::Null);
    let arg = |k: &str| inp.get(k).cloned().unwrap_or(Value::Null);
    let int = |k: &str| match inp.get(k) {
        Some(Value::Int(i)) => *i,
        Some(Value::Bool(b)) => i64::from(*b),
        other => panic!("{k}: {other:?}"),
    };
    let bool_of = |k: &str| inp.get(k).is_some_and(Value::truthy);
    let line = |s: Option<String>| s.map_or(Value::Null, Value::Str);
    let fn_name = record["fn"].as_str().expect("fn");
    let (rust, python): (Value, Value) = match fn_name {
        "turn_line" => {
            let event = dict_of(&arg("event"))?;
            let got = metrics::turn_line(
                opt_dict(inp.get("summary")).as_ref(),
                &event,
                opt_dict(inp.get("draft")).as_ref(),
                opt_dict(inp.get("load")).as_ref(),
            );
            (Value::Str(got), out.clone())
        }
        "finalize" => {
            let got = metrics::finalize(&dict_of(&arg("turn"))?, &dict_of(&arg("event"))?);
            (got.map_or(Value::Null, Value::Dict), out.clone())
        }
        "load_fields" => {
            let turns: Vec<Dict> = arg("turns").as_list()?.iter().map(dict_of).collect::<Option<_>>()?;
            let refs: Vec<&Dict> = turns.iter().collect();
            (Value::Dict(metrics::load_fields(&refs)), out.clone())
        }
        "draft_position_fields" => {
            let events: Vec<Dict> = arg("events").as_list()?.iter().map(dict_of).collect::<Option<_>>()?;
            let refs: Vec<&Dict> = events.iter().collect();
            (Value::Dict(metrics::draft_position_fields(&refs)), out.clone())
        }
        "draft_fields" => {
            let mut parts = Vec::new();
            for part in arg("parts").as_list()? {
                let pair = part.as_list()?;
                let side = |v: &Value| match v {
                    Value::Null => Some(None),
                    Value::Dict(d) => Some(Some(d.clone())),
                    _ => None,
                };
                parts.push((side(&pair[0])?, side(&pair[1])?));
            }
            let refs: Vec<(Option<&Dict>, Option<&Dict>)> =
                parts.iter().map(|(t, e)| (t.as_ref(), e.as_ref())).collect();
            let got = match metrics::draft_fields(&refs) {
                Ok(fields) => fields.map_or(Value::Null, Value::Dict),
                Err(_) => Value::str("raise"),
            };
            let want = if out.get("raise_").is_some() { Value::str("raise") } else { out.clone() };
            (got, want)
        }
        "request_line" => {
            let first = dict_of(&arg("first"))?;
            let event = dict_of(&arg("event"))?;
            let closed =
                arg("closed").as_list().map(|c| ThinkCap { tokens: int_of(&c[0]), by: by(c[1].as_str().expect("by")) });
            let cont = opt_dict(inp.get("cont"));
            let cont_event = opt_dict(inp.get("cont_event"));
            let got = metrics::request_line(&first, &event, closed.as_ref(), cont.as_ref(), cont_event.as_ref());
            (Value::Str(got), out.clone())
        }
        "decode_line" => {
            let mut owner = dict_of(&arg("owner"))?;
            let cont = opt_dict(inp.get("cont"));
            let cap = match arg("think_cap") {
                Value::Null => None,
                Value::Int(i) => Some(i),
                _ => return None,
            };
            let t = match arg("t") {
                Value::Float(f) => f,
                _ => return None,
            };
            let every = match arg("every") {
                Value::Float(f) => f,
                Value::Int(i) => i as f64,
                _ => return None,
            };
            let got = metrics::decode_line(&mut owner, cont.as_ref(), cap, t, every);
            (Value::List(vec![line(got), Value::Dict(owner)]), Value::List(vec![out.clone(), post.clone()]))
        }
        "final_decode_line" => {
            let got = metrics::final_decode_line(arg("text").as_str()?, &dict_of(&arg("owner"))?);
            (line(got), out.clone())
        }
        "note_token" => {
            let mut turn = dict_of(&arg("turn"))?;
            metrics::note_token(&mut turn, &dict_of(&arg("event"))?);
            (Value::Dict(turn), post.clone())
        }
        "count_token" => {
            let mut turn = dict_of(&arg("turn"))?;
            let m: Vec<i64> = arg("markers").as_list()?.iter().map(int_of).collect();
            metrics::count_token(&mut turn, int("token_id"), [m[0], m[1], m[2]]);
            (Value::Dict(turn), post.clone())
        }
        "count_pass" => {
            let mut turn = dict_of(&arg("turn"))?;
            metrics::count_pass(&mut turn, int("decoders"), int("rows"));
            (Value::Dict(turn), post.clone())
        }
        "add_chunk" => {
            let mut turn = dict_of(&arg("turn"))?;
            let (Value::Float(start), Value::Float(end)) = (arg("start"), arg("end")) else { return None };
            let rows = match arg("rows") {
                Value::Null => None,
                Value::Int(i) => Some(i),
                _ => return None,
            };
            let got = metrics::add_chunk(&mut turn, start, end, rows);
            assert!(got.is_ok());
            (Value::Dict(turn), post.clone())
        }
        "prefill_line" => {
            let end = match arg("end") {
                Value::Float(f) => f,
                _ => return None,
            };
            let id = inp.get("turn_request_id");
            let got = metrics::prefill_line(&dict_of(&arg("turn"))?, int("done"), int("total"), end, id);
            (Value::Str(got), out.clone())
        }
        "engine_error_line" => {
            let error = arg("error");
            let got = metrics::engine_error_line(
                &arg("request_id"),
                arg("op").as_str()?,
                error.as_str(),
                bool_of("recoverable"),
                bool_of("log_text"),
            );
            (Value::Str(got), out.clone())
        }
        "worker_error_line" => {
            let protocol = arg("protocol");
            let error = match protocol.as_str() {
                Some(p) => metrics::WorkerError::Protocol(p),
                None => metrics::WorkerError::Other {
                    type_name: inp.get("type_name")?.as_str()?,
                    at: inp.get("at")?.as_str()?,
                },
            };
            (Value::Str(metrics::worker_error_line(&error)), out.clone())
        }
        "engine_exit_line" => {
            let code = match arg("code") {
                Value::Null => None,
                Value::Int(i) => Some(i),
                _ => return None,
            };
            (Value::Str(metrics::engine_exit_line(code)), out.clone())
        }
        "cancel_line" => {
            let crid = arg("client_request_id");
            let got =
                metrics::cancel_line(&arg("request_id"), int("completion_tokens"), bool_of("streamed"), crid.as_str());
            (Value::Str(got), out.clone())
        }
        "end_of_turn_kept_line" => {
            let got = metrics::end_of_turn_kept_line(
                &arg("request_id"),
                arg("where").as_str()?,
                int("completion_tokens"),
                int("kept"),
            );
            (Value::Str(got), out.clone())
        }
        "tool_pass_line" => {
            let reasons: Vec<String> =
                arg("reasons").as_list()?.iter().map(|r| r.as_str().map(str::to_string)).collect::<Option<_>>()?;
            let refs: Vec<&str> = reasons.iter().map(String::as_str).collect();
            let got = metrics::tool_pass_line(&arg("request_id"), bool_of("streamed"), int("calls") as usize, &refs);
            (Value::Str(got), out.clone())
        }
        "fallback_line" => {
            let invalid = arg("invalid");
            let crid = arg("client_request_id");
            let got = metrics::fallback_line(
                &arg("request_id"),
                int("completion_tokens"),
                bool_of("streamed"),
                invalid.as_str(),
                crid.as_str(),
                bool_of("violation"),
            );
            (Value::Str(got), out.clone())
        }
        "error_line" => {
            let status = int("status") as u16;
            let crid = arg("client_request_id");
            let got = metrics::error_line(
                &arg("request_id"),
                status,
                arg("message").as_str()?,
                bool_of("streamed"),
                crid.as_str(),
            );
            (Value::Str(got), out.clone())
        }
        "client_request_id" => {
            let value = arg("value");
            let got = match &value {
                Value::Str(s) => metrics::client_request_id(Some(s)).map(str::to_string),
                _ => None,
            };
            (text(got.as_ref()), out.clone())
        }
        other => panic!("no replay for {other}"),
    };
    Some((dumps(&rust), dumps(&python)))
}

fn int_of(v: &Value) -> i64 {
    match v {
        Value::Int(i) => *i,
        other => panic!("not an int: {other:?}"),
    }
}

/// Replays the calls of one Python test file; returns (Python tests, calls).
fn mirror(file: &str) -> (usize, usize) {
    let mut tests = BTreeSet::new();
    let (mut calls, mut skipped) = (0, 0);
    let mut failures = Vec::new();
    for raw in DATA.lines().filter(|l| !l.is_empty()) {
        let Value::Dict(record) = pyjson::loads(raw).expect("record") else { panic!("record") };
        let test = record["test"].as_str().expect("test").to_string();
        if test.split("::").next() != Some(file) {
            continue;
        }
        match replay(&record) {
            Some((rust, python)) => {
                calls += 1;
                tests.insert(test.clone());
                if rust != python {
                    failures.push(format!(
                        "{test} {}\n  rust:   {rust}\n  python: {python}",
                        record["fn"].as_str().unwrap()
                    ));
                }
            }
            None => {
                println!(
                    "skipped (an argument type that only Python has): {test} {}",
                    record["fn"].as_str().unwrap_or("")
                );
                skipped += 1
            }
        }
    }
    assert!(failures.is_empty(), "{} of {calls} calls differ:\n{}", failures.len(), failures.join("\n"));
    assert!(calls > 0, "no calls for {file} ({skipped} skipped)");
    println!("{file}: {} Python tests, {calls} calls, {skipped} skipped", tests.len());
    (tests.len(), calls)
}

#[test]
fn mirrors_think_budget() {
    mirror("test_think_budget.py");
}

#[test]
fn mirrors_end_of_turn_guard() {
    mirror("test_end_of_turn_guard.py");
}

#[test]
fn mirrors_turn_log() {
    mirror("test_turn_log.py");
}

#[test]
fn mirrors_live_drafts() {
    mirror("test_live_drafts.py");
}

#[test]
fn mirrors_tool_invoke() {
    mirror("test_tool_invoke.py");
}

#[test]
fn mirrors_thinking() {
    mirror("test_thinking.py");
}

#[test]
fn mirrors_turn_fields() {
    mirror("test_turn_fields.py");
}

#[test]
fn mirrors_turn_fields_wide() {
    mirror("test_turn_fields_wide.py");
}

#[test]
fn mirrors_turn_stats() {
    mirror("test_turn_stats.py");
}

#[test]
fn mirrors_draft_stats() {
    mirror("test_draft_stats.py");
}

#[test]
fn mirrors_prefix_marks() {
    mirror("test_prefix_marks.py");
}

#[test]
fn mirrors_client_request_id() {
    mirror("test_client_request_id.py");
}

#[test]
fn mirrors_structured() {
    mirror("test_structured.py");
}

#[test]
fn mirrors_sched_l2() {
    mirror("test_sched_l2.py");
}

#[test]
fn mirrors_serve_regressions() {
    mirror("test_serve_regressions.py");
}

#[test]
fn mirrors_session_replay() {
    mirror("test_session_replay.py");
}

#[test]
fn mirrors_hy4_format() {
    mirror("test_hy4_format.py");
}

#[test]
fn mirrors_batch_backend() {
    mirror("test_batch_backend.py");
}

#[test]
fn mirrors_batch_scheduler() {
    mirror("test_batch_scheduler.py");
}

#[test]
fn mirrors_tool_pass() {
    mirror("test_tool_pass.py");
}

#[test]
fn mirrors_client_error_log() {
    mirror("test_client_error_log.py");
}

#[test]
fn mirrors_state_disk() {
    mirror("test_state_disk.py");
}

#[test]
fn mirrors_backend() {
    mirror("test_backend.py");
}

#[test]
fn mirrors_backend_paths() {
    mirror("test_backend_paths.py");
}

#[test]
fn mirrors_server_hardening() {
    mirror("test_server_hardening.py");
}

#[test]
fn load_fields_drops_over_limit_prefix_tool_hashes() {
    let hashes: Vec<Value> = (0..65).map(|_| Value::str("0123456789")).collect();
    let turn = crucible_server::dict! {
        "prefix_marks" => crucible_server::dict! { "prefix_tool_hashes" => Value::List(hashes) }
    };
    assert!(metrics::load_fields(&[&turn]).is_empty());
}

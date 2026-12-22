//! Scheduler bridge over `crate::metrics`: re-exports the canonical metrics functions and adds the scheduler's
//! `LineSink` abstraction, injected-clock `new_turn_at`, `worker_error_line(&SchedError)`, and `rope_done_lines`.
use super::error::SchedError;
use super::sync::lock;
use crate::metrics;
use crate::pyval::dumps_log;
use crucible_chat::pyjson;
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub use crate::metrics::{
    advance_seq_match, client_request_id as client_request_id_str, count_pass, count_token, count_token_seqs,
    decode_line, decode_line_due, draft_position_fields, emit_turn, engine_error_line, engine_exit_line, file_id,
    final_decode_line, final_decode_or_progress, finalize, has_live_drafts, load_fields, note_token, prefill_line,
    prefix_cache_line, progress_decode_line, request_line, restore_seconds_of, turn_line, Trace, TraceEntry,
    CHUNK_LIMIT, DECODE_LINE_SECONDS, MARKERS, STAGE_STATES, STAGE_WAIT_CAUSES, TRACE_LIMIT,
};
pub(crate) use crate::metrics_batch::prefill_line_with_rows;
pub use crate::metrics_load::ENGINE_ID_DIGITS;

/// metrics.py: LOG_ENGINE_TEXT (--log-engine-errors)
pub static LOG_ENGINE_TEXT: AtomicBool = AtomicBool::new(false);

/// Where emit() writes: stderr in the server, a list in tests.
pub trait LineSink: Send + Sync {
    fn emit(&self, line: &str);
}

/// metrics.py: emit (one write per line on stderr; a failed write never stops the worker).
pub struct StderrSink;

impl LineSink for StderrSink {
    fn emit(&self, line: &str) {
        use std::io::Write;
        let mut err = std::io::stderr().lock();
        // A log write must never stop the worker (Python: except (OSError, ValueError): pass).
        if err.write_all(format!("{line}\n").as_bytes()).is_ok() {
            let _flushed = err.flush();
        }
    }
}

/// A sink that keeps the lines (the capsys of the Python tests).
#[derive(Default)]
pub struct CaptureSink {
    pub lines: Mutex<Vec<String>>,
}

impl CaptureSink {
    pub fn lines(&self) -> Vec<String> {
        lock(&self.lines).clone()
    }

    /// The JSON bodies of the lines that start with "name ".
    pub fn bodies(&self, name: &str) -> Vec<Value> {
        let prefix = format!("{name} ");
        self.lines().iter().filter_map(|l| l.strip_prefix(&prefix).and_then(|body| pyjson::loads(body).ok())).collect()
    }
}

impl LineSink for CaptureSink {
    fn emit(&self, line: &str) {
        lock(&self.lines).push(line.to_string());
    }
}

/// type(v) is int
pub fn int_of(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(i)) => Some(*i),
        _ => None,
    }
}

/// metrics.py: CLIENT_REQUEST_ID and client_request_id: value when it is a valid gateway request id.
pub fn client_request_id(value: Option<&Value>) -> Option<&str> {
    metrics::client_request_id(value?.as_str())
}

/// metrics.py: new_turn(request_id) with t_submit = now (the injected clock's metrics.now).
pub fn new_turn_at(request_id: Value, now: f64) -> Dict {
    let mut turn = metrics::new_turn_for(request_id);
    turn.insert("t_submit".into(), Value::Float(now));
    turn
}

/// metrics.py: add_chunk (scheduler call sites ignore non-dict errors, matching Python's counter guard).
pub fn add_chunk(turn: &mut Dict, start: f64, end: f64, rows: Option<i64>) {
    let _ = metrics::add_chunk(turn, start, end, rows);
}

/// metrics.py: draft_fields (scheduler call sites treat counter errors as None).
pub fn draft_fields(parts: &[(Option<&Dict>, Option<&Dict>)]) -> Option<Dict> {
    metrics::draft_fields(parts).ok().flatten()
}

/// metrics.py: engine_error_line with the global LOG_ENGINE_TEXT.
pub fn engine_error_line_now(request_id: &Value, op: &str, error: Option<&Value>, recoverable: bool) -> String {
    metrics::engine_error_line(
        request_id,
        op,
        error.and_then(Value::as_str),
        recoverable,
        LOG_ENGINE_TEXT.load(Ordering::Relaxed),
    )
}

/// metrics.py: worker_error_line. A ProtocolError text is fixed; any other exception logs its type and place only.
pub fn worker_error_line(error: &SchedError) -> String {
    let worker_err = match error {
        SchedError::Protocol(text) => metrics::WorkerError::Protocol(text.as_str()),
        SchedError::Other { kind, at } => metrics::WorkerError::Other { type_name: kind.as_str(), at: at.as_str() },
        other => metrics::WorkerError::Other { type_name: other.type_name(), at: "" },
    };
    metrics::worker_error_line(&worker_err)
}

/// server/rope.py: RopeCounters.done_lines on crate::rope::COUNTERS (inner = clamps, cuts, crossings, plain_replies).
pub fn rope_done_lines(turn: &Dict, event: &Dict) -> Vec<String> {
    let count = |v: Option<&Value>| int_of(v).filter(|n| *n >= 0);
    let line = |d: Dict| format!("crucible_rope {}", dumps_log(&Value::Dict(d)));
    let mut lines = vec![];
    let request_id = turn.get("request_id").cloned().unwrap_or(Value::Null);
    if let Some(Value::List(clamp)) = turn.get("rope_clamp") {
        let numbers: Option<Vec<i64>> = clamp.iter().map(|v| count(Some(v))).collect();
        if let Some([prompt, max_tokens, plain]) = numbers.as_deref() {
            let mut c = lock(&crate::rope::COUNTERS.inner);
            c.0 += 1;
            let n = c.0;
            drop(c);
            lines.push(line(crate::dict! {"event" => "clamp", "request_id" => request_id.clone(),
            "prompt_tokens" => *prompt, "max_tokens" => *max_tokens, "plain_max_tokens" => *plain, "clamps" => n}));
        }
    }
    if let Some(cap) = count(turn.get("rope_cap")) {
        if event.get("finish_reason").and_then(Value::as_str) == Some("length")
            && event.get("completion_tokens").is_some_and(|c| py_eq(c, &Value::Int(cap)))
        {
            let mut c = lock(&crate::rope::COUNTERS.inner);
            c.1 += 1;
            let n = c.1;
            drop(c);
            lines.push(line(crate::dict! {"event" => "cut", "request_id" => request_id.clone(),
            "prompt_tokens" => count(event.get("prompt_tokens")), "completion_tokens" => cap, "cuts" => n}));
        }
    }
    let (prompt, done) = (count(event.get("prompt_tokens")), count(event.get("completion_tokens")));
    if turn.get("rope_mode").and_then(Value::as_str) == Some("plain") {
        if let (Some(p), Some(d)) = (prompt, done) {
            if p > crate::rope::PLAIN_REPLY_CONTEXT {
                let mut c = lock(&crate::rope::COUNTERS.inner);
                c.3 += 1;
                let n = c.3;
                drop(c);
                lines.push(line(crate::dict! {"event" => "plain_reply", "request_id" => request_id.clone(),
                "prompt_tokens" => p, "completion_tokens" => d, "plain_replies" => n}));
            }
        }
    }
    if let Some(crossings) = count(event.get("rope_crossings")) {
        let mut c = lock(&crate::rope::COUNTERS.inner);
        let new = crossings > c.2;
        c.2 = c.2.max(crossings);
        drop(c);
        if new {
            lines.push(line(crate::dict! {"event" => "crossing", "request_id" => request_id,
            "crossings" => crossings, "crossing_tokens" => count(event.get("rope_crossing_tokens"))}));
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_chat::thinking::ThinkCap;

    fn number_of(v: Option<&Value>) -> Option<f64> {
        match v {
            Some(Value::Int(i)) => Some(*i as f64),
            Some(Value::Float(f)) => Some(*f),
            _ => None,
        }
    }

    fn turn_of(id: i64, fields: &str) -> Dict {
        let mut turn = new_turn_at(Value::Int(id), 1.0);
        if let Ok(Value::Dict(more)) = pyjson::loads(fields) {
            turn.extend(more);
        }
        turn
    }

    fn dict_of(text: &str) -> Dict {
        match pyjson::loads(text) {
            Ok(Value::Dict(d)) => d,
            other => panic!("{other:?}"),
        }
    }

    fn body(line: &str) -> Dict {
        dict_of(line.strip_prefix("crucible_turn ").expect("a crucible_turn line"))
    }

    fn room(tokens: i64) -> ThinkCap {
        ThinkCap { tokens, by: "answer_room" }
    }

    #[test]
    fn test_closed_think_turn_sums_both_jobs() {
        let first = turn_of(
            1,
            r#"{"t_first_token": 10.0, "passes": 50, "pass_decoders": 50, "pass_rows": 50, "think_tokens": 151}"#,
        );
        let cont = turn_of(
            2,
            r#"{"t_first_token": 20.5, "t_done": 21.0, "passes": 12, "pass_decoders": 24, "pass_rows": 24, "tool_tokens": 4, "answer_tokens": 32}"#,
        );
        let line = request_line(
            &first,
            &dict_of(r#"{"prompt_tokens": 100, "completion_tokens": 212, "finish_reason": "stop"}"#),
            Some(&room(150)),
            Some(&cont),
            Some(&dict_of(r#"{"prompt_tokens": 276, "cached_tokens": 100, "completion_tokens": 36}"#)),
        );
        let f = body(&line);
        assert_eq!(int_of(f.get("passes")), Some(62));
        assert!((number_of(f.get("decoders_per_pass")).expect("dpp") - 74.0 / 62.0).abs() < 1e-4);
        let classes: Vec<Option<i64>> =
            ["think_tokens", "tool_tokens", "answer_tokens"].iter().map(|k| int_of(f.get(*k))).collect();
        assert_eq!(classes, vec![Some(176), Some(4), Some(32)]);
    }

    #[test]
    fn test_classes_are_left_out_when_they_do_not_add_up_to_the_completion_tokens() {
        let turn = turn_of(1, r#"{"think_tokens": 33}"#);
        for (tokens, expected) in [(3, false), (33, true)] {
            let event =
                dict_of(&format!(r#"{{"prompt_tokens": 5, "completion_tokens": {tokens}, "finish_reason": "stop"}}"#));
            assert_eq!(body(&request_line(&turn, &event, None, None, None)).contains_key("think_tokens"), expected);
        }
    }

    #[test]
    fn test_a_closed_turn_without_a_continuation_count_has_no_classes() {
        let first = turn_of(1, r#"{"think_tokens": 30}"#);
        let cont = turn_of(2, r#"{"answer_tokens": 40}"#);
        let line = request_line(
            &first,
            &dict_of(r#"{"prompt_tokens": 5, "completion_tokens": 9, "finish_reason": "stop"}"#),
            Some(&room(4)),
            Some(&cont),
            Some(&dict_of(r#"{"finish_reason": "stop"}"#)),
        );
        let f = body(&line);
        assert!(["think_tokens", "tool_tokens", "answer_tokens"].iter().all(|k| !f.contains_key(*k)), "{line}");
    }

    #[test]
    fn test_closed_think_turn_line_covers_both_jobs() {
        let first = turn_of(1, r#"{"t_first_token": 10.0, "spec_rounds": 0, "round_tokens": 0}"#);
        let cont = turn_of(2, r#"{"t_first_token": 10.5, "t_done": 11.0, "spec_rounds": 12, "round_tokens": 36}"#);
        let line = request_line(
            &first,
            &dict_of(r#"{"prompt_tokens": 100, "completion_tokens": 62, "finish_reason": "stop"}"#),
            Some(&room(1)),
            Some(&cont),
            Some(&dict_of(r#"{"prompt_tokens": 126, "cached_tokens": 100, "completion_tokens": 36}"#)),
        );
        let f = body(&line);
        assert_eq!(number_of(f.get("decode_s")), Some(1.0));
        assert_eq!((int_of(f.get("generated_tokens")), int_of(f.get("forced_tokens"))), (Some(37), Some(25)));
        assert_eq!((int_of(f.get("spec_rounds")), int_of(f.get("draft_accepted"))), (Some(12), Some(24)));
    }

    #[test]
    fn test_load_fields_of_a_cancelled_prefill() {
        let mut turn = new_turn_at(Value::Null, 1.0);
        turn.insert("cancel_prefill_tokens".into(), Value::Int(4096));
        assert_eq!(int_of(load_fields(&[&turn]).get("cancel_prefill_tokens")), Some(4096));
    }

    #[test]
    fn test_load_fields_keeps_only_valid_marks() {
        let good = pyjson::loads(r#"{"prefix_reasoning_hash": "0123456789", "prefix_tools_hash": "abcdefabcd", "prefix_tool_count": 2, "prefix_tool_hashes": ["0123456789", "abcdefabcd"], "prefix_tools_end_tokens": 40, "prefix_system_end_tokens": 90}"#).unwrap_or(Value::Null);
        let mut turn = new_turn_at(Value::Int(1), 0.0);
        turn.insert("prefix_marks".into(), good.clone());
        let fields = load_fields(&[&turn]);
        let got: Dict = fields.into_iter().filter(|(k, _)| k.starts_with("prefix_")).collect();
        assert!(py_eq(&Value::Dict(got), &good));
        let bad = pyjson::loads(r#"{"prefix_reasoning_hash": "read_file!", "prefix_tools_hash": "ABCDEFABCD", "prefix_tool_count": -1, "prefix_tool_hashes": ["0123456789", "bash"], "prefix_tools_end_tokens": "40", "prefix_system_end_tokens": true}"#).unwrap_or(Value::Null);
        turn.insert("prefix_marks".into(), bad);
        assert!(!load_fields(&[&turn]).keys().any(|k| k.starts_with("prefix_")));
        turn.insert(
            "prefix_marks".into(),
            Value::Dict(crate::dict! {"prefix_tool_hashes" => vec![Value::str("0123456789"); 65]}),
        );
        assert!(!load_fields(&[&turn]).contains_key("prefix_tool_hashes"));
        turn.insert("prefix_marks".into(), Value::str("not a dict"));
        assert!(!load_fields(&[&turn]).keys().any(|k| k.starts_with("prefix_")));
    }

    #[test]
    fn turn_line_rounds_and_orders() {
        let mut turn = new_turn_at(Value::Int(7), 1.0);
        turn.insert("t_first_gpu".into(), Value::Float(1.5));
        turn.insert("t_first_token".into(), Value::Float(2.0));
        turn.insert("t_done".into(), Value::Float(3.123456));
        let event = crate::dict! {"event" => "done", "prompt_tokens" => 3i64, "completion_tokens" => 2i64,
        "finish_reason" => "length", "cached_tokens" => 0i64};
        let summary = finalize(&turn, &event);
        let line = turn_line(summary.as_ref(), &event, None, None);
        assert_eq!(line, "crucible_turn {\"request_id\": 7, \"prompt_tokens\": 3, \"cached_tokens\": 0, \"prefill_tokens\": null, \"completion_tokens\": 2, \"queue_s\": 0.5, \"prefill_s\": null, \"decode_s\": 1.1235, \"ttft_s\": 1.0, \"finish\": \"length\", \"session_label\": \"miss\", \"replay_hit\": false}");
    }

    #[test]
    fn count_token_classes() {
        let mut turn = crate::dict! {"think_open" => true};
        for id in [1, MARKERS[0], 2, MARKERS[1], 3, MARKERS[2], 4] {
            count_token(&mut turn, id, MARKERS);
        }
        assert_eq!(
            (int_of(turn.get("think_tokens")), int_of(turn.get("tool_tokens")), int_of(turn.get("answer_tokens"))),
            (Some(2), Some(3), Some(2))
        );
    }

    #[test]
    fn engine_error_line_hides_unknown_text() {
        let line = engine_error_line(&Value::Int(3), "open", Some("token 5 is bad"), true, false);
        assert!(line.contains("\"error\": \"other\"") && line.contains("error_sha256") && !line.contains("token 5"));
        let worker = worker_error_line(&SchedError::Os { kind: "BrokenPipeError", text: "x".into() });
        assert!(worker.starts_with("crucible_worker_error {\"type\": \"BrokenPipeError\""));
        assert_eq!(engine_exit_line(Some(1)), "crucible_engine_exit {\"code\": 1, \"unsent\": \"stdin\"}");
    }
}

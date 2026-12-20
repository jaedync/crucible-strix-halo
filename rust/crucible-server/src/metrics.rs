//! server/metrics.py: the log lines of the server (crucible_error, crucible_cancel, crucible_turn, ...).
//!
//! This module has the request lines of the HTTP handler. The turn line is in metrics_turn, the draft and decode
//! lines in metrics_draft, the load fields in metrics_load, the batch worker's lines in metrics_batch; the names
//! below re-export them, so a caller finds every function of metrics.py here.
use crate::dict;
use crate::error::ApiError;
pub use crate::metrics_batch::{
    add_chunk, code_frames, engine_error_line, engine_exit_line, prefix_cache_line, prefill_line, restore_seconds_of,
    worker_error_line, Frame, Trace, TraceEntry, WorkerError, CHUNK_LIMIT, TRACE_LIMIT,
};
pub use crate::metrics_draft::{
    decode_line, draft_fields, draft_position_fields, emit_turn, note_token, DECODE_LINE_SECONDS,
};
pub use crate::metrics_load::{
    advance_seq_match, count_pass, count_token, count_token_seqs, file_id, load_fields, MARKERS, STAGE_STATES,
    STAGE_WAIT_CAUSES, THINK_END_ID, TOOL_END_ID, TOOL_START_ID,
};
pub use crate::metrics_turn::{cache_fields, finalize, struct_fields, turn_line};
use crate::pyval::{dumps_log, monotonic};
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::thinking::ThinkCap;
use crucible_chat::{Dict, Value};

/// client_request_id: the value when it is a valid gateway request id ([A-Za-z0-9_.:-]{1,64}).
pub fn client_request_id(value: Option<&str>) -> Option<&str> {
    let v = value?;
    let ok = (1..=64).contains(&v.len()) && v.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b));
    ok.then_some(v)
}

fn client(d: &mut Dict, value: Option<&str>) {
    if let Some(v) = client_request_id(value) {
        d.insert("client_request_id".into(), Value::str(v));
    }
}

/// _client(value) of any value: the client_request_id field when the value is a valid gateway request id.
pub(crate) fn client_value(d: &mut Dict, value: Option<&Value>) {
    client(d, value.and_then(Value::as_str));
}

/// emit(line): one write per line to the process stderr, so the line does not split against engine output.
pub fn emit(line: &str) {
    crate::conn::stderr_write(&format!("{line}\n"));
}

/// new_turn()
pub fn new_turn() -> Dict {
    new_turn_for(Value::Null)
}

/// new_turn(request_id)
pub fn new_turn_for(request_id: Value) -> Dict {
    dict! {
        "enabled" => false, "request_id" => request_id, "queued" => Value::Null, "t_submit" => monotonic(),
        "t_admit" => Value::Null, "t_first_gpu" => Value::Null, "t_prefill_end" => Value::Null,
        "t_first_token" => Value::Null, "t_done" => Value::Null, "prefill_chunks" => Vec::<Value>::new(),
        "chunk_count" => 0i64, "prefill_sum" => 0.0f64,
    }
}

/// Python str(message)[:300]
fn cut(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

/// error_line(request_id, status, message, streamed, client_request_id): a failed request, for log collectors.
/// A request_id that json.dumps(allow_nan=False) refuses (NaN) gives the short line with request_id null.
pub fn error_line(request_id: &Value, status: u16, message: &str, streamed: bool, crid: Option<&str>) -> String {
    let mut d = dict! {"request_id" => request_id.clone(), "status" => status as i64, "streamed" => streamed,
    "error" => cut(message, 300)};
    client(&mut d, crid);
    let options = DumpOptions { allow_nan: false, ..DumpOptions::python(true) };
    if let Ok(text) = pyjson::dumps_with(&Value::Dict(d), &options) {
        return format!("crucible_error {text}");
    }
    let mut d = dict! {"request_id" => Value::Null, "status" => status as i64, "streamed" => streamed};
    client(&mut d, crid);
    format!("crucible_error {}", dumps_log(&Value::Dict(d)))
}

pub const CLIENT_ERROR_REASONS: [&str; 11] = [
    "bad_request",
    "context_length",
    "invalid_tool_call_history",
    "line_too_large",
    "body_too_large",
    "length_required",
    "unsupported_media_type",
    "forbidden_host",
    "not_found",
    "too_many_requests",
    "auth",
];

fn status_reason(status: u16) -> &'static str {
    match status {
        401 => "auth",
        403 => "forbidden_host",
        404 => "not_found",
        411 => "length_required",
        413 => "body_too_large",
        415 => "unsupported_media_type",
        429 => "too_many_requests",
        _ => "bad_request",
    }
}

pub fn client_error_line(
    request_id: &Value,
    status: u16,
    error: &ApiError,
    streamed: bool,
    crid: Option<&str>,
) -> String {
    let reason = match error.code.as_deref() {
        Some(c) if CLIENT_ERROR_REASONS.contains(&c) => c.to_string(),
        _ => status_reason(status).to_string(),
    };
    let request_id = match request_id {
        Value::Int(_) => request_id.clone(),
        _ => Value::Null,
    };
    let mut d =
        dict! {"request_id" => request_id, "status" => status as i64, "streamed" => streamed, "reason" => reason};
    if let Some(Value::Dict(counts)) = &error.counts {
        for key in ["prompt_tokens", "max_tokens", "context"] {
            if let Some(v @ Value::Int(_)) = counts.get(key) {
                d.insert(key.into(), v.clone());
            }
        }
    }
    client(&mut d, crid);
    format!("crucible_error {}", dumps_log(&Value::Dict(d)))
}

pub fn cancel_line(request_id: &Value, completion_tokens: i64, streamed: bool, crid: Option<&str>) -> String {
    let mut d =
        dict! {"request_id" => request_id.clone(), "streamed" => streamed, "completion_tokens" => completion_tokens};
    client(&mut d, crid);
    format!("crucible_cancel {}", dumps_log(&Value::Dict(d)))
}

pub fn fallback_line(
    request_id: &Value,
    completion_tokens: i64,
    streamed: bool,
    invalid: Option<&str>,
    crid: Option<&str>,
    violation: bool,
) -> String {
    let mut d = dict! {"request_id" => request_id.clone(), "status" => 200i64, "streamed" => streamed,
    "error" => "tool_call_fallback", "completion_tokens" => completion_tokens};
    if let Some(i) = invalid.filter(|i| !i.is_empty()) {
        d.insert("invalid".into(), Value::str(i));
    }
    if violation {
        d.insert("constraint_violation".into(), Value::Int(1));
    }
    client(&mut d, crid);
    format!("crucible_error {}", dumps_log(&Value::Dict(d)))
}

pub fn tool_pass_line(request_id: &Value, streamed: bool, calls: usize, reasons: &[&str]) -> String {
    let mut r: Vec<&str> = reasons.to_vec();
    r.sort();
    r.dedup();
    let d = dict! {"request_id" => request_id.clone(), "streamed" => streamed, "calls" => calls,
    "reasons" => r.into_iter().map(Value::str).collect::<Vec<_>>()};
    format!("crucible_tool_pass {}", dumps_log(&Value::Dict(d)))
}

pub fn end_of_turn_kept_line(request_id: &Value, where_: &str, completion_tokens: i64, kept: i64) -> String {
    let d = dict! {"request_id" => request_id.clone(), "where" => where_, "completion_tokens" => completion_tokens,
    "kept" => kept};
    format!("crucible_end_of_turn_kept {}", dumps_log(&Value::Dict(d)))
}

/// request_line(first_turn, event, closed=None, cont_turn=None, cont_event=None): the crucible_turn line of a
/// request whose think block the server closed, or that the server logs itself (metrics_turn::request_line).
/// A continuation needs closed (Python reads closed.tokens); without it the line is the first job's.
pub fn request_line(
    first: &Dict,
    event: &Dict,
    closed: Option<&ThinkCap>,
    cont: Option<&Dict>,
    cont_event: Option<&Dict>,
) -> String {
    let empty = Dict::new();
    let cont = match (cont, closed) {
        (Some(turn), Some(closed)) => Some((turn, closed, cont_event.unwrap_or(&empty))),
        _ => None,
    };
    crate::metrics_turn::request_line(first, event, cont)
}

/// final_decode_line(turn_text, owner)
pub fn final_decode_line(turn_text: &str, owner: &Dict) -> Option<String> {
    crate::metrics_draft::final_decode_line(turn_text, owner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_line_survives_a_nan_request_id() {
        // Python: json.dumps(..., allow_nan=False) raises ValueError, and the line keeps status and streamed only.
        assert_eq!(
            error_line(&Value::Float(f64::NAN), 500, "boom", true, Some("abc")),
            r#"crucible_error {"request_id": null, "status": 500, "streamed": true, "client_request_id": "abc"}"#
        );
        assert_eq!(
            error_line(&Value::Int(2), 500, &"x".repeat(301), false, None),
            format!(
                r#"crucible_error {{"request_id": 2, "status": 500, "streamed": false, "error": "{}"}}"#,
                "x".repeat(300)
            )
        );
    }
}

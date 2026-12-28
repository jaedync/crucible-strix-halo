//! server/metrics.py: the lines and records that only the batch worker writes (add_chunk, Trace, prefill_line,
//! engine_error_line, engine_exit_line, worker_error_line, code_frames). The Rust batch scheduler calls them.
use crate::metrics::client_value;
use crate::metrics_py::{add, get, item, round4, round_float, span, sub, Py, PyErr};
use crate::pyval::dumps_log;
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::{Dict, Value};
use std::collections::VecDeque;
use std::sync::Mutex;

/// TRACE_LIMIT
pub const TRACE_LIMIT: usize = 10000;
/// CHUNK_LIMIT: the 8-row path can run 16K chunks for one 128K prompt; keep the response bounded.
pub const CHUNK_LIMIT: usize = 1024;

/// add_chunk(turn, start, end, rows): one prefill chunk of the turn. rows: None when the ready event names no
/// prefill_rows (then _chunk_rows gives None). A turn without the new_turn counters is a KeyError or TypeError in
/// Python; the fields before the failure keep their update, as there.
pub fn add_chunk(turn: &mut Dict, start: f64, end: f64, rows: Option<i64>) -> Py<()> {
    let count = add(item(turn, "chunk_count")?, &Value::Int(1))?;
    turn.insert("chunk_count".into(), count);
    let more = sub(&Value::Float(end), &Value::Float(start))?;
    let total = add(item(turn, "prefill_sum")?, &more)?;
    turn.insert("prefill_sum".into(), total);
    let chunk = Value::List(vec![Value::Float(start), Value::Float(end), rows.map_or(Value::Null, Value::Int)]);
    match turn.get_mut("prefill_chunks") {
        Some(Value::List(chunks)) => {
            if chunks.len() < CHUNK_LIMIT {
                chunks.push(chunk);
            }
            Ok(())
        }
        _ => Err(PyErr),
    }
}

/// One entry of [Trace]: one GPU command.
#[derive(Clone, Debug)]
pub struct TraceEntry {
    pub t_start: f64,
    pub t_end: f64,
    pub op: String,
    pub request_ids: Vec<Value>,
    pub rows: Option<i64>,
    pub engine_s: Option<f64>,
}

impl TraceEntry {
    /// The entry as the Python dict (the /trace route's JSON).
    pub fn to_dict(&self) -> Dict {
        let mut d = Dict::new();
        d.insert("t_start".into(), Value::Float(self.t_start));
        d.insert("t_end".into(), Value::Float(self.t_end));
        d.insert("op".into(), Value::str(&self.op));
        d.insert("request_ids".into(), Value::List(self.request_ids.clone()));
        d.insert("rows".into(), self.rows.map_or(Value::Null, Value::Int));
        d.insert("engine_s".into(), self.engine_s.map_or(Value::Null, Value::Float));
        d
    }
}

/// Trace: bounded scheduler log, one entry per GPU command (deque(maxlen=limit) under a lock).
#[derive(Debug)]
pub struct Trace {
    entries: Mutex<VecDeque<TraceEntry>>,
    limit: usize,
}

impl Default for Trace {
    fn default() -> Self {
        Trace::new(TRACE_LIMIT)
    }
}

impl Trace {
    pub fn new(limit: usize) -> Self {
        Trace { entries: Mutex::new(VecDeque::with_capacity(limit.min(TRACE_LIMIT))), limit }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<TraceEntry>> {
        // The lock guards plain pushes and copies, which do not panic: a poisoned lock still holds whole entries.
        self.entries.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// add(t_start, t_end, op, request_ids, rows, engine_s)
    pub fn add(&self, entry: TraceEntry) {
        let mut entries = self.lock();
        if self.limit == 0 {
            return;
        }
        if entries.len() == self.limit {
            entries.pop_front();
        }
        entries.push_back(entry);
    }

    /// since(t): the entries whose t_end is at or after t, oldest first.
    pub fn since(&self, t: f64) -> Vec<TraceEntry> {
        self.lock().iter().filter(|entry| entry.t_end >= t).cloned().collect()
    }
}

/// prefill_line(turn, done, total, end, turn_request_id): a crucible_prefill line. A closed think turn's
/// continuation job has its own request_id; turn_request_id (the first job's id) lets the gateway pair its prefill
/// lines with the turn. Other lines keep their keys.
pub fn prefill_line(turn: &Dict, done: i64, total: i64, end: f64, turn_request_id: Option<&Value>) -> String {
    prefill_line_with_rows(turn, done, total, end, turn_request_id, None)
}

pub(crate) fn prefill_line_with_rows(
    turn: &Dict,
    done: i64,
    total: i64,
    end: f64,
    turn_request_id: Option<&Value>,
    chunk_rows: Option<i64>,
) -> String {
    let crid = turn.get("client_request_id");
    let full = || -> Option<String> {
        let mut fields = Dict::new();
        fields.insert("request_id".into(), get(turn, "request_id"));
        fields.insert("done".into(), Value::Int(done));
        fields.insert("total".into(), Value::Int(total));
        if let Some(rows) = chunk_rows {
            fields.insert("chunk_rows".into(), Value::Int(rows));
        }
        fields.insert("elapsed_s".into(), round4(&span(Some(&Value::Float(end)), turn.get("t_first_gpu")).ok()?));
        if let Some(id) = turn_request_id.filter(|id| !id.is_null()) {
            fields.insert("turn_request_id".into(), id.clone());
        }
        client_value(&mut fields, crid);
        let options = DumpOptions { allow_nan: false, ..DumpOptions::python(true) };
        pyjson::dumps_with(&Value::Dict(fields), &options).ok()
    };
    if let Some(text) = full() {
        return format!("crucible_prefill {text}");
    }
    let mut fields = Dict::new();
    fields.insert("request_id".into(), crate::metrics::log_id(turn.get("request_id")));
    fields.insert("error".into(), Value::str("unloggable metrics"));
    client_value(&mut fields, crid);
    format!("crucible_prefill {}", dumps_log(&Value::Dict(fields)))
}

/// Extract a finite non-negative restore duration in seconds from an engine event (`restore_seconds` or `restore_s`).
pub fn restore_seconds_of(event: &Value) -> Option<f64> {
    let parse = |v: Option<&Value>| match v {
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => Some(*f),
        Some(Value::Int(i)) if *i >= 0 => Some(*i as f64),
        _ => None,
    };
    parse(event.get("restore_seconds")).or_else(|| parse(event.get("restore_s")))
}

/// One sanitized stderr telemetry line per opened/prefilled request for opt-in prefix-cache diagnosis
/// (`--log-prefix-cache` / `CRUCIBLE_LOG_PREFIX_CACHE=1`). Never logs prompt text or untrusted strings.
pub fn prefix_cache_line(
    request_id: &Value,
    client_request_id: Option<&Value>,
    prompt_tokens: i64,
    cached_tokens: i64,
    restore_s: Option<f64>,
    cache_control: Option<&str>,
) -> String {
    let req_id = match request_id {
        Value::Int(_) | Value::Big(_) => request_id.clone(),
        _ => Value::Null,
    };
    let prompt = prompt_tokens.max(0);
    let cached = cached_tokens.clamp(0, prompt);
    let prefill = prompt - cached;
    let hit_pct = if prompt > 0 { round_float((cached as f64) * 100.0 / (prompt as f64), 2) } else { 0.0 };
    let mode = match cache_control {
        Some("auto") | None => "auto",
        Some("bypass") => "bypass",
        Some("refresh") => "refresh",
        Some(_) => "unknown",
    };
    let mut fields = Dict::new();
    fields.insert("request_id".into(), req_id);
    client_value(&mut fields, client_request_id);
    fields.insert("prompt_tokens".into(), Value::Int(prompt));
    fields.insert("cached_tokens".into(), Value::Int(cached));
    fields.insert("hit_pct".into(), Value::Float(hit_pct));
    fields.insert("prefill_tokens".into(), Value::Int(prefill));
    if let Some(s) = restore_s.filter(|s| s.is_finite() && *s >= 0.0) {
        let ms = round_float(s * 1000.0, 2);
        if ms.is_finite() {
            fields.insert("restore_ms".into(), Value::Float(ms));
        }
    }
    fields.insert("cache_control".into(), Value::str(mode));
    let options = DumpOptions { allow_nan: false, ..DumpOptions::python(true) };
    let body = pyjson::dumps_with(&Value::Dict(fields), &options)
        .unwrap_or_else(|_| r#"{"error": "unloggable metrics"}"#.into());
    format!("crucible_prefix_cache {body}")
}

/// engine_error_line(request_id, op, error, recoverable): the engine's error for an engine command (server log only;
/// the client gets a fixed message). Only the engine's own fixed messages are logged (RA-14). Any other text is "other"
/// with its length and a sha256 prefix; log_text (LOG_ENGINE_TEXT, --log-engine-errors) adds the text itself.
/// error: None for a value that is not a str.
pub fn engine_error_line(
    request_id: &Value,
    op: &str,
    error: Option<&str>,
    recoverable: bool,
    log_text: bool,
) -> String {
    use sha2::{Digest, Sha256};
    let word = crate::sched::engine_messages::loggable(error);
    let mut fields = Dict::new();
    fields.insert("request_id".into(), crate::metrics::log_id(Some(request_id)));
    fields.insert("op".into(), Value::str(op));
    fields.insert("error".into(), Value::str(word));
    fields.insert("recoverable".into(), Value::Bool(recoverable));
    if let (Some(text), true) = (error, word == "other") {
        let digest: String = Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        fields.insert("error_bytes".into(), Value::Int(text.len() as i64));
        fields.insert("error_sha256".into(), Value::str(&digest[..16]));
        if log_text {
            fields.insert("text".into(), Value::Str(text.chars().take(2000).collect()));
        }
    }
    format!("crucible_engine_error {}", dumps_log(&Value::Dict(fields)))
}

/// One code location of [code_frames]: file path, line, function name.
#[derive(Clone, Debug)]
pub struct Frame<'a> {
    pub file: &'a str,
    pub line: u32,
    pub function: &'a str,
}

/// code_frames(error): the last three code locations (file basename, line, function): no text, no values.
pub fn code_frames(frames: &[Frame]) -> String {
    let start = frames.len().saturating_sub(3);
    frames[start..]
        .iter()
        .map(|f| format!("{}:{}:{}", f.file.rsplit('/').next().unwrap_or(f.file), f.line, f.function))
        .collect::<Vec<_>>()
        .join(" > ")
}

/// engine_exit_line(code): the engine exited before a command that the server wrote reached it; close() dropped
/// that command.
pub fn engine_exit_line(code: Option<i64>) -> String {
    let mut fields = Dict::new();
    fields.insert("code".into(), code.map_or(Value::Null, Value::Int));
    fields.insert("unsent".into(), Value::str("stdin"));
    format!("crucible_engine_exit {}", dumps_log(&Value::Dict(fields)))
}

/// Why a worker stopped, for [worker_error_line].
#[derive(Clone, Debug)]
pub enum WorkerError<'a> {
    /// engine_messages.ProtocolError: a server-written fixed text.
    Protocol(&'a str),
    /// Any other failure: its type name and code_frames(); its text could quote a payload value, so it is not logged.
    Other { type_name: &'a str, at: &'a str },
}

/// worker_error_line(error): why a worker stopped (RA-14).
pub fn worker_error_line(error: &WorkerError) -> String {
    let mut fields = Dict::new();
    match error {
        WorkerError::Protocol(text) => {
            fields.insert("type".into(), Value::str("ProtocolError"));
            fields.insert("error".into(), Value::Str(text.chars().take(500).collect()));
        }
        WorkerError::Other { type_name, at } => {
            fields.insert("type".into(), Value::str(*type_name));
            fields.insert("error".into(), Value::str("other"));
            fields.insert("at".into(), Value::str(*at));
        }
    }
    format!("crucible_worker_error {}", dumps_log(&Value::Dict(fields)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prefix_counts_conserve_prompt_tokens(
            prompt in any::<i64>(),
            cached in any::<i64>(),
            bits in any::<u64>(),
        ) {
            let elapsed = f64::from_bits(bits);
            let line = prefix_cache_line(&Value::Int(1), None, prompt, cached, Some(elapsed), None);
            let v =
                crate::api::parse_body(line.strip_prefix("crucible_prefix_cache ").unwrap().as_bytes()).unwrap();
            let n = |key| crate::pyval::as_int(v.get(key)).unwrap();
            prop_assert_eq!(n("prompt_tokens"), prompt.max(0));
            prop_assert_eq!(n("cached_tokens"), cached.max(0).min(prompt.max(0)));
            prop_assert_eq!(n("prefill_tokens") + n("cached_tokens"), n("prompt_tokens"));
            let pct = crate::pyval::as_f64(v.get("hit_pct")).unwrap();
            let expected = if prompt <= 0 { 0.0 } else { n("cached_tokens") as f64 / prompt as f64 * 100.0 };
            prop_assert!((pct - expected).abs() <= 0.005000001);
            prop_assert_eq!(v.get("restore_ms").is_some(), elapsed >= 0.0 && (elapsed * 1000.0).is_finite());
        }

        #[test]
        fn trace_matches_bounded_history(
            limit in 0usize..12,
            ends in prop::collection::vec(0u16..100, 0..30),
            threshold in 0u16..100,
        ) {
            let trace = Trace::new(limit);
            for &end in &ends {
                trace.add(entry(f64::from(end)));
            }
            let actual: Vec<_> = trace.since(f64::from(threshold)).iter().map(|e| e.t_end as u16).collect();
            let expected: Vec<_> =
                ends[ends.len().saturating_sub(limit)..].iter().copied().filter(|&n| n >= threshold).collect();
            prop_assert_eq!(actual, expected);
        }
    }

    fn entry(t_end: f64) -> TraceEntry {
        TraceEntry {
            t_start: t_end - 1.0,
            t_end,
            op: "step".into(),
            request_ids: vec![Value::Int(1)],
            rows: None,
            engine_s: None,
        }
    }

    #[test]
    fn trace_keeps_the_newest_entries_and_filters_by_end() {
        let trace = Trace::new(2);
        for t in [1.0, 2.0, 3.0] {
            trace.add(entry(t));
        }
        let ends: Vec<f64> = trace.since(0.0).iter().map(|e| e.t_end).collect();
        assert_eq!(ends, [2.0, 3.0]);
        assert_eq!(trace.since(3.0).len(), 1);
        let text = dumps_log(&Value::Dict(trace.since(3.0)[0].to_dict()));
        assert_eq!(
            text,
            r#"{"t_start": 2.0, "t_end": 3.0, "op": "step", "request_ids": [1], "rows": null, "engine_s": null}"#
        );
    }

    #[test]
    fn add_chunk_counts_every_chunk_but_keeps_chunk_limit_records() {
        let mut turn = crate::metrics::new_turn();
        for k in 0..(CHUNK_LIMIT + 2) {
            add_chunk(&mut turn, k as f64, k as f64 + 0.5, Some(4)).expect("new_turn counters");
        }
        assert!(matches!(turn["chunk_count"], Value::Int(n) if n == (CHUNK_LIMIT + 2) as i64));
        assert_eq!(turn["prefill_chunks"].as_list().map(<[Value]>::len), Some(CHUNK_LIMIT));
        assert_eq!(add_chunk(&mut Dict::new(), 0.0, 1.0, None), Err(PyErr));
    }

    #[test]
    fn prefill_line_falls_back_for_an_unloggable_value() {
        let mut turn = crate::metrics::new_turn_for(Value::Int(3));
        turn.insert("t_first_gpu".into(), Value::Float(10.0));
        assert_eq!(
            prefill_line(&turn, 4096, 12163, 12.5, None),
            r#"crucible_prefill {"request_id": 3, "done": 4096, "total": 12163, "elapsed_s": 2.5}"#
        );
        assert_eq!(
            prefill_line(&turn, 1, 2, 12.5, Some(&Value::Int(9))),
            r#"crucible_prefill {"request_id": 3, "done": 1, "total": 2, "elapsed_s": 2.5, "turn_request_id": 9}"#
        );
        turn.insert("t_first_gpu".into(), Value::str("x"));
        assert_eq!(
            prefill_line(&turn, 1, 2, 3.0, None),
            r#"crucible_prefill {"request_id": 3, "error": "unloggable metrics"}"#
        );
    }

    #[test]
    fn engine_error_line_hashes_an_unknown_text() {
        let line = engine_error_line(&Value::Int(4), "open", Some("token 248069 is bad"), true, false);
        // The Python line for the same call (server/metrics.py engine_error_line).
        assert_eq!(
            line,
            r#"crucible_engine_error {"request_id": 4, "op": "open", "error": "other", "recoverable": true, "error_bytes": 19, "error_sha256": "400695bf9d597b55"}"#
        );
        assert!(engine_error_line(&Value::Null, "open", Some("x"), false, true).ends_with(r#""text": "x"}"#));
        assert_eq!(
            engine_error_line(&Value::Null, "open", None, false, true),
            r#"crucible_engine_error {"request_id": null, "op": "open", "error": "other", "recoverable": false}"#
        );
    }

    #[test]
    fn engine_error_line_logs_newer_canonical_engine_errors_directly() {
        for msg in [
            "kv_pool_busy: unified KV pool active pages full",
            "append needs a held request",
            "fork_children must be 1 to 15",
            "output_sampling_unsupported: phase-dependent sampling needs the batch worker",
            "think_moe_top_k must be positive",
        ] {
            let line = engine_error_line(&Value::Int(4), "open", Some(msg), true, false);
            let record = crucible_chat::pyjson::loads(line.strip_prefix("crucible_engine_error ").unwrap()).unwrap();
            assert_eq!(record.get("error").and_then(Value::as_str), Some(msg), "line={line}");
            assert!(record.get("error_sha256").is_none(), "canonical error must not hash to other: {line}");
            assert!(record.get("error_bytes").is_none(), "canonical error must not emit error_bytes: {line}");
        }
    }

    #[test]
    fn worker_and_exit_lines() {
        let frames = [
            Frame { file: "/a/server/x.py", line: 1, function: "f" },
            Frame { file: "/a/server/y.py", line: 2, function: "g" },
            Frame { file: "/a/server/z.py", line: 3, function: "h" },
            Frame { file: "w.py", line: 4, function: "k" },
        ];
        assert_eq!(code_frames(&frames), "y.py:2:g > z.py:3:h > w.py:4:k");
        assert_eq!(
            worker_error_line(&WorkerError::Other { type_name: "KeyError", at: "y.py:2:g" }),
            r#"crucible_worker_error {"type": "KeyError", "error": "other", "at": "y.py:2:g"}"#
        );
        assert_eq!(
            worker_error_line(&WorkerError::Protocol("engine closed stdout")),
            r#"crucible_worker_error {"type": "ProtocolError", "error": "engine closed stdout"}"#
        );
        assert_eq!(engine_exit_line(Some(-9)), r#"crucible_engine_exit {"code": -9, "unsent": "stdin"}"#);
    }

    #[test]
    fn file_id_is_the_sha256_prefix_or_none() {
        let dir = std::env::temp_dir().join(format!("crucible-file-id-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("engine");
        std::fs::write(&path, b"abc").expect("write");
        assert_eq!(crate::metrics::file_id(&path).as_deref(), Some("ba7816bf8f01"));
        std::fs::remove_dir_all(&dir).expect("cleanup");
        assert_eq!(crate::metrics::file_id(&dir.join("missing")), None);
    }

    #[test]
    fn prefix_cache_line_formats_hit_miss_partial_and_zero_prompt() {
        let hit = prefix_cache_line(
            &Value::Int(7),
            Some(&Value::str("sess-a-12")),
            20480,
            20480,
            Some(0.0125),
            Some("auto"),
        );
        assert_eq!(
            hit,
            r#"crucible_prefix_cache {"request_id": 7, "client_request_id": "sess-a-12", "prompt_tokens": 20480, "cached_tokens": 20480, "hit_pct": 100.0, "prefill_tokens": 0, "restore_ms": 12.5, "cache_control": "auto"}"#
        );

        let partial = prefix_cache_line(&Value::Int(8), None, 20480, 18432, None, Some("refresh"));
        assert_eq!(
            partial,
            r#"crucible_prefix_cache {"request_id": 8, "prompt_tokens": 20480, "cached_tokens": 18432, "hit_pct": 90.0, "prefill_tokens": 2048, "cache_control": "refresh"}"#
        );

        let miss = prefix_cache_line(&Value::Int(9), None, 4096, 0, Some(0.0), Some("bypass"));
        assert_eq!(
            miss,
            r#"crucible_prefix_cache {"request_id": 9, "prompt_tokens": 4096, "cached_tokens": 0, "hit_pct": 0.0, "prefill_tokens": 4096, "restore_ms": 0.0, "cache_control": "bypass"}"#
        );

        let zero_prompt = prefix_cache_line(&Value::Int(10), None, 0, 0, None, None);
        assert_eq!(
            zero_prompt,
            r#"crucible_prefix_cache {"request_id": 10, "prompt_tokens": 0, "cached_tokens": 0, "hit_pct": 0.0, "prefill_tokens": 0, "cache_control": "auto"}"#
        );

        // Over-clamped, negative, and untrusted inputs are sanitized and never leak prompt text or NaN.
        let clamped = prefix_cache_line(
            &Value::str("secret prompt"),
            Some(&Value::str("bad id\nforged=1")),
            100,
            250,
            Some(f64::NAN),
            Some("secret-mode\n"),
        );
        assert_eq!(
            clamped,
            r#"crucible_prefix_cache {"request_id": null, "prompt_tokens": 100, "cached_tokens": 100, "hit_pct": 100.0, "prefill_tokens": 0, "cache_control": "unknown"}"#
        );

        let neg = prefix_cache_line(&Value::Int(11), None, -5, -2, Some(-0.5), Some("auto"));
        assert_eq!(
            neg,
            r#"crucible_prefix_cache {"request_id": 11, "prompt_tokens": 0, "cached_tokens": 0, "hit_pct": 0.0, "prefill_tokens": 0, "cache_control": "auto"}"#
        );

        // Huge restore_s that overflows f64 when multiplied by 1000 must omit restore_ms cleanly.
        let huge = prefix_cache_line(&Value::Int(12), None, 100, 50, Some(1e306), Some("auto"));
        assert!(!huge.contains("unloggable metrics"), "{huge}");
        assert_eq!(
            huge,
            r#"crucible_prefix_cache {"request_id": 12, "prompt_tokens": 100, "cached_tokens": 50, "hit_pct": 50.0, "prefill_tokens": 50, "cache_control": "auto"}"#
        );
    }

    #[test]
    fn restore_seconds_of_extracts_valid_non_negative_numbers() {
        let ev1 = Value::Dict(crate::dict! {"restore_seconds" => 0.025f64});
        assert_eq!(restore_seconds_of(&ev1), Some(0.025));
        let ev2 = Value::Dict(crate::dict! {"restore_s" => 2i64});
        assert_eq!(restore_seconds_of(&ev2), Some(2.0));
        let ev_bad = Value::Dict(crate::dict! {"restore_seconds" => -1.0f64, "restore_s" => f64::INFINITY});
        assert_eq!(restore_seconds_of(&ev_bad), None);
        let ev_str = Value::Dict(crate::dict! {"restore_seconds" => "0.1"});
        assert_eq!(restore_seconds_of(&ev_str), None);
    }
}

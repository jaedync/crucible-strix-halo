//! Prometheus / OpenMetrics text exposition of the server's in-memory telemetry.
//! Counts only. No prompt text, token IDs or credentials.
use crate::traits::{Backend, Load};
use crucible_chat::{Dict, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide counters updated when an engine job ends.
#[derive(Default)]
pub struct Counters {
    pub requests: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub prefill_milliseconds: AtomicU64,
    pub decode_milliseconds: AtomicU64,
    pub draft_proposed: AtomicU64,
    pub draft_accepted: AtomicU64,
    pub lookup_proposed: AtomicU64,
    pub lookup_accepted: AtomicU64,
}

impl Counters {
    pub fn note_done(&self, event: &Dict) {
        saturating_add(&self.requests, 1);
        add_u64(&self.prompt_tokens, event.get("prompt_tokens"));
        add_u64(&self.completion_tokens, event.get("completion_tokens"));
        add_millis(&self.prefill_milliseconds, event.get("prefill_seconds").or(event.get("prefill_s")));
        add_millis(&self.decode_milliseconds, event.get("decode_seconds").or(event.get("decode_s")));
        add_u64(&self.draft_proposed, event.get("draft_proposed"));
        add_u64(&self.draft_accepted, event.get("draft_accepted"));
        add_lookup(
            &self.lookup_proposed,
            event,
            "draft_lookup_pos_proposed",
            &["draft_lookup_proposed", "lookup_proposed"],
        );
        add_lookup(
            &self.lookup_accepted,
            event,
            "draft_lookup_pos_accepted",
            &["draft_lookup_accepted", "lookup_accepted"],
        );
    }

    pub fn snapshot(&self) -> CounterSnapshot {
        CounterSnapshot {
            requests: self.requests.load(Ordering::Relaxed),
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            completion_tokens: self.completion_tokens.load(Ordering::Relaxed),
            prefill_milliseconds: self.prefill_milliseconds.load(Ordering::Relaxed),
            decode_milliseconds: self.decode_milliseconds.load(Ordering::Relaxed),
            draft_proposed: self.draft_proposed.load(Ordering::Relaxed),
            draft_accepted: self.draft_accepted.load(Ordering::Relaxed),
            lookup_proposed: self.lookup_proposed.load(Ordering::Relaxed),
            lookup_accepted: self.lookup_accepted.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CounterSnapshot {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub prefill_milliseconds: u64,
    pub decode_milliseconds: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
    pub lookup_proposed: u64,
    pub lookup_accepted: u64,
}

fn saturating_add(slot: &AtomicU64, n: u64) {
    let mut cur = slot.load(Ordering::Relaxed);
    loop {
        match slot.compare_exchange_weak(cur, cur.saturating_add(n), Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(actual) => cur = actual,
        }
    }
}

fn add_u64(slot: &AtomicU64, value: Option<&Value>) {
    if let Some(n) = as_u64(value) {
        saturating_add(slot, n);
    }
}

fn add_millis(slot: &AtomicU64, value: Option<&Value>) {
    let seconds = match value {
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => *f,
        Some(Value::Int(i)) if *i >= 0 => *i as f64,
        _ => return,
    };
    let millis = seconds * 1000.0;
    if !millis.is_finite() {
        return;
    }
    saturating_add(slot, millis.round() as u64);
}

fn add_lookup(slot: &AtomicU64, event: &Dict, array_key: &str, scalar_keys: &[&str]) {
    if let Some(items) = event.get(array_key).and_then(Value::as_list) {
        let mut sum = 0u64;
        for item in items {
            if let Some(n) = as_u64(Some(item)) {
                sum = sum.saturating_add(n);
            }
        }
        saturating_add(slot, sum);
        return;
    }
    for key in scalar_keys {
        if event.get(*key).is_some() {
            add_u64(slot, event.get(*key));
            return;
        }
    }
}

fn as_u64(value: Option<&Value>) -> Option<u64> {
    match value {
        Some(Value::Int(n)) if *n >= 0 => Some(*n as u64),
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => Some(*f as u64),
        _ => None,
    }
}

fn as_i64(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Int(n)) => Some(*n),
        Some(Value::Float(f)) if f.is_finite() => Some(*f as i64),
        _ => None,
    }
}

fn format_seconds(ms: u64) -> String {
    format!("{}.{:03}", ms / 1000, ms % 1000)
}

fn escape_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}

fn metric(out: &mut String, name: &str, kind: &str, help: &str, value: impl std::fmt::Display) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push(' ');
    out.push_str(kind);
    out.push('\n');
    out.push_str(name);
    out.push(' ');
    out.push_str(&value.to_string());
    out.push('\n');
}

fn labeled(out: &mut String, name: &str, labels: &str, value: impl std::fmt::Display) {
    out.push_str(name);
    out.push('{');
    out.push_str(labels);
    out.push_str("} ");
    out.push_str(&value.to_string());
    out.push('\n');
}

/// Render the current snapshot as Prometheus text exposition (version 0.0.4).
pub fn render(backend: &dyn Backend) -> String {
    let load = backend.health_load();
    let counters = backend.prom_counters();
    let mut out = String::with_capacity(2048);
    metric(
        &mut out,
        "crucible_up",
        "gauge",
        "1 when the engine process is running.",
        i32::from(!backend.fatal().truthy()),
    );
    write_load(&mut out, &load, backend.context());
    metric(
        &mut out,
        "crucible_admission_pending_tokens",
        "gauge",
        "Tokens reserved by requests that wait for admission.",
        backend.pending_tokens(),
    );
    write_counters(&mut out, &counters);
    if let Some(pool) = backend.kv_pool_snapshot() {
        write_pool(&mut out, &pool);
    }
    out
}

fn write_load(out: &mut String, load: &Load, context: Value) {
    metric(out, "crucible_active_requests", "gauge", "Requests that occupy engine slots.", load.active);
    metric(
        out,
        "crucible_queued_requests",
        "gauge",
        "Requests that wait in the input queue or the scheduler.",
        load.queued,
    );
    if let Some(sessions) = load.sessions {
        metric(out, "crucible_sessions", "gauge", "Configured decode slots after memory fitting.", sessions);
    }
    if let Value::Int(n) = context {
        metric(out, "crucible_context_tokens", "gauge", "Context limit per slot in tokens.", n);
    }
}

fn write_counters(out: &mut String, c: &CounterSnapshot) {
    metric(out, "crucible_requests_total", "counter", "Completed engine jobs.", c.requests);
    metric(out, "crucible_prompt_tokens_total", "counter", "Prompt tokens of completed engine jobs.", c.prompt_tokens);
    metric(
        out,
        "crucible_completion_tokens_total",
        "counter",
        "Generated tokens of completed engine jobs.",
        c.completion_tokens,
    );
    metric(
        out,
        "crucible_prefill_seconds_total",
        "counter",
        "Prefill time of completed engine jobs in seconds.",
        format_seconds(c.prefill_milliseconds),
    );
    metric(
        out,
        "crucible_decode_seconds_total",
        "counter",
        "Decode time of completed engine jobs in seconds.",
        format_seconds(c.decode_milliseconds),
    );
    metric(
        out,
        "crucible_draft_proposed_total",
        "counter",
        "Draft tokens proposed by completed engine jobs.",
        c.draft_proposed,
    );
    metric(
        out,
        "crucible_draft_accepted_total",
        "counter",
        "Draft tokens accepted by completed engine jobs.",
        c.draft_accepted,
    );
    metric(
        out,
        "crucible_lookup_proposed_total",
        "counter",
        "Lookup tokens proposed by completed engine jobs.",
        c.lookup_proposed,
    );
    metric(
        out,
        "crucible_lookup_accepted_total",
        "counter",
        "Lookup tokens accepted by completed engine jobs.",
        c.lookup_accepted,
    );
}

fn pool_supported(pool: &Dict) -> bool {
    matches!(pool.get("supported"), Some(Value::Bool(true)))
}

fn write_pool(out: &mut String, pool: &Dict) {
    let supported = pool_supported(pool);
    metric(
        out,
        "crucible_kv_pool_supported",
        "gauge",
        "1 when the backend reports a paged KV pool.",
        i32::from(supported),
    );
    if !supported {
        return;
    }
    if let Some(pages) = pool.get("pages").and_then(Value::as_dict) {
        if let Some(n) = as_i64(pages.get("total_pages")) {
            metric(out, "crucible_kv_pool_pages", "gauge", "KV pool pages.", n);
        }
        if let Some(n) = as_i64(pages.get("page_tokens")) {
            metric(out, "crucible_kv_page_tokens", "gauge", "Tokens in one KV page.", n);
        }
    }
    if let Some(sessions) = pool.get("sessions").and_then(Value::as_dict) {
        if let Some(n) = as_i64(sessions.get("paused_count")) {
            metric(out, "crucible_kv_paused_sessions", "gauge", "Sessions paused by the KV pool.", n);
        }
        if let Some(n) = as_i64(sessions.get("fifo_queue_depth")) {
            metric(out, "crucible_kv_fifo_queue_depth", "gauge", "KV pool FIFO queue depth.", n);
        }
    }
    let Some(items) =
        pool.get("segments").and_then(Value::as_dict).and_then(|s| s.get("items")).and_then(Value::as_list)
    else {
        return;
    };
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    for item in items {
        let Some(seg) = item.as_dict() else { continue };
        let Some(id) = as_i64(seg.get("id")) else { continue };
        if !seen.insert(id) {
            continue;
        }
        rows.push((id, seg));
    }
    if rows.is_empty() {
        return;
    }
    out.push_str("# HELP crucible_kv_segment_pages KV pages of one pool segment.\n");
    out.push_str("# TYPE crucible_kv_segment_pages gauge\n");
    for (id, seg) in rows {
        let id_label = escape_label(&id.to_string());
        for (field, state) in [
            ("pages_active", "active"),
            ("pages_shared", "shared"),
            ("pages_free", "free"),
            ("pages_cold", "cold"),
            ("pages_spilling", "spilling"),
        ] {
            if let Some(n) = as_i64(seg.get(field)) {
                labeled(
                    out,
                    "crucible_kv_segment_pages",
                    &format!("segment=\"{id_label}\",state=\"{}\"", escape_label(state)),
                    n,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict;
    use crate::error::Res;
    use crate::request::Request;
    use crate::traits::JobRef;

    struct Fake {
        pool: Option<Dict>,
        counters: CounterSnapshot,
    }

    impl Backend for Fake {
        fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            unreachable!()
        }
        fn health_load(&self) -> Load {
            Load { active: 2, queued: 1, sessions: Some(8) }
        }
        fn context(&self) -> Value {
            Value::Int(4096)
        }
        fn pending_tokens(&self) -> i64 {
            128
        }
        fn kv_pool_snapshot(&self) -> Option<Dict> {
            self.pool.clone()
        }
        fn prom_counters(&self) -> CounterSnapshot {
            self.counters
        }
    }

    #[test]
    fn exposition_includes_load_counters_and_pool_pages() {
        let pool = dict! {
            "supported" => true,
            "pages" => dict! {"page_tokens" => 64i64, "total_pages" => 2048i64},
            "sessions" => dict! {"paused_count" => 1i64, "fifo_queue_depth" => 3i64},
            "segments" => dict! {
                "items" => Value::List(vec![Value::Dict(dict! {
                    "id" => 0i64, "pages_active" => 10i64, "pages_shared" => 2i64, "pages_free" => 20i64
                })])
            }
        };
        let text = render(&Fake {
            pool: Some(pool),
            counters: CounterSnapshot {
                requests: 4,
                draft_proposed: 9,
                draft_accepted: 6,
                lookup_proposed: 3,
                prefill_milliseconds: 1500,
                decode_milliseconds: 250,
                ..CounterSnapshot::default()
            },
        });
        assert!(text.contains("# TYPE crucible_active_requests gauge\ncrucible_active_requests 2\n"));
        assert!(text.contains("crucible_queued_requests 1\n"));
        assert!(text.contains("crucible_sessions 8\n"));
        assert!(text.contains("crucible_admission_pending_tokens 128\n"));
        assert!(text.contains("crucible_requests_total 4\n"));
        assert!(text.contains("crucible_draft_proposed_total 9\n"));
        assert!(text.contains("crucible_lookup_proposed_total 3\n"));
        assert!(text.contains("crucible_prefill_seconds_total 1.500\n"));
        assert!(text.contains("crucible_decode_seconds_total 0.250\n"));
        assert!(text.contains("crucible_kv_pool_supported 1\n"));
        assert!(text.contains("crucible_kv_pool_pages 2048\n"));
        assert!(!text.contains("crucible_kv_pages_total"));
        assert!(text.contains("crucible_kv_segment_pages{segment=\"0\",state=\"active\"} 10\n"));
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn unsupported_pool_emits_zero_and_skips_page_gauges() {
        let text = render(&Fake {
            pool: Some(dict! {"supported" => false, "pages" => dict! {"total_pages" => 2048i64}}),
            counters: CounterSnapshot::default(),
        });
        assert!(text.contains("crucible_kv_pool_supported 0\n"));
        assert!(!text.contains("crucible_kv_pool_pages"));
        assert!(!text.contains("crucible_kv_segment_pages"));
        let absent = render(&Fake {
            pool: Some(dict! {"pages" => dict! {"total_pages" => 8i64}}),
            counters: CounterSnapshot::default(),
        });
        assert!(absent.contains("crucible_kv_pool_supported 0\n"));
        assert!(!absent.contains("crucible_kv_pool_pages"));
    }

    #[test]
    fn counters_accumulate_done_events() {
        let counters = Counters::default();
        counters.note_done(&dict! {
            "prompt_tokens" => 10i64,
            "completion_tokens" => 4i64,
            "prefill_seconds" => 1.5f64,
            "decode_seconds" => 0.25f64,
            "draft_proposed" => 3i64,
            "draft_accepted" => 2i64
        });
        let snap = counters.snapshot();
        assert_eq!(snap.requests, 1);
        assert_eq!(snap.prompt_tokens, 10);
        assert_eq!(snap.completion_tokens, 4);
        assert_eq!(snap.prefill_milliseconds, 1500);
        assert_eq!(snap.decode_milliseconds, 250);
        assert_eq!(snap.draft_proposed, 3);
        assert_eq!(snap.draft_accepted, 2);
    }

    #[test]
    fn lookup_counters_sum_real_done_payload_arrays() {
        let counters = Counters::default();
        counters.note_done(&dict! {
            "prompt_tokens" => 8i64,
            "completion_tokens" => 6i64,
            "draft_proposed" => 4i64,
            "draft_accepted" => 2i64,
            "draft_lookup_rounds" => 2i64,
            "draft_lookup_pos_proposed" => Value::List(vec![
                Value::Int(1), Value::Int(2), Value::Int(0), Value::Int(-3), Value::Float(f64::NAN)
            ]),
            "draft_lookup_pos_accepted" => Value::List(vec![Value::Int(1), Value::Int(1), Value::Int(0)])
        });
        let snap = counters.snapshot();
        assert_eq!(snap.lookup_proposed, 3);
        assert_eq!(snap.lookup_accepted, 2);
        counters.note_done(&dict! {
            "draft_lookup_proposed" => 5i64,
            "lookup_accepted" => 4i64
        });
        let snap = counters.snapshot();
        assert_eq!(snap.lookup_proposed, 8);
        assert_eq!(snap.lookup_accepted, 6);
    }

    #[test]
    fn counters_ignore_nan_inf_and_saturate_large_floats() {
        let counters = Counters::default();
        counters.note_done(&dict! {
            "prompt_tokens" => 3i64,
            "completion_tokens" => Value::Float(f64::NAN),
            "prefill_seconds" => Value::Float(f64::INFINITY),
            "decode_seconds" => Value::Float(f64::NEG_INFINITY),
            "draft_proposed" => Value::Float(f64::NAN)
        });
        let snap = counters.snapshot();
        assert_eq!(snap.prompt_tokens, 3);
        assert_eq!(snap.completion_tokens, 0);
        assert_eq!(snap.prefill_milliseconds, 0);
        assert_eq!(snap.decode_milliseconds, 0);
        assert_eq!(snap.draft_proposed, 0);

        counters.note_done(&dict! {"prompt_tokens" => Value::Float(1e30)});
        let after_first = counters.snapshot().prompt_tokens;
        assert_eq!(after_first, u64::MAX);
        counters.note_done(&dict! {"prompt_tokens" => 1i64});
        assert_eq!(counters.snapshot().prompt_tokens, u64::MAX);
    }

    #[test]
    fn segment_series_skip_missing_or_duplicate_ids_and_escape_labels() {
        assert_eq!(escape_label("a\\b\"c\nd"), "a\\\\b\\\"c\\nd");
        let pool = dict! {
            "supported" => true,
            "segments" => dict! {
                "items" => Value::List(vec![
                    Value::Dict(dict! {"pages_active" => 1i64}),
                    Value::Dict(dict! {"id" => 0i64, "pages_active" => 10i64}),
                    Value::Dict(dict! {"id" => 0i64, "pages_active" => 99i64}),
                    Value::Dict(dict! {"id" => 1i64, "pages_free" => 4i64}),
                ])
            }
        };
        let text = render(&Fake { pool: Some(pool), counters: CounterSnapshot::default() });
        assert!(text.contains("# TYPE crucible_kv_segment_pages gauge\n"));
        assert!(text.contains("crucible_kv_segment_pages{segment=\"0\",state=\"active\"} 10\n"));
        assert!(!text.contains("} 99\n"));
        assert!(text.contains("crucible_kv_segment_pages{segment=\"1\",state=\"free\"} 4\n"));
        assert_eq!(text.matches("segment=\"0\"").count(), 1);

        let empty = render(&Fake {
            pool: Some(dict! {
                "supported" => true,
                "segments" => dict! { "items" => Value::List(vec![Value::Dict(dict! {"pages_active" => 1i64})]) }
            }),
            counters: CounterSnapshot::default(),
        });
        assert!(!empty.contains("crucible_kv_segment_pages"));
    }
}

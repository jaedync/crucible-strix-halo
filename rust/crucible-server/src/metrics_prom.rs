//! Prometheus / OpenMetrics text exposition of the server's in-memory telemetry.
//! Counts only. No prompt text, token IDs or credentials.
use crate::traits::{Backend, Load};
use crucible_chat::{Dict, Value};
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide counters updated when a turn ends.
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
        self.requests.fetch_add(1, Ordering::Relaxed);
        add_u64(&self.prompt_tokens, event.get("prompt_tokens"));
        add_u64(&self.completion_tokens, event.get("completion_tokens"));
        add_millis(&self.prefill_milliseconds, event.get("prefill_seconds").or(event.get("prefill_s")));
        add_millis(&self.decode_milliseconds, event.get("decode_seconds").or(event.get("decode_s")));
        add_u64(&self.draft_proposed, event.get("draft_proposed"));
        add_u64(&self.draft_accepted, event.get("draft_accepted"));
        add_u64(&self.lookup_proposed, event.get("draft_lookup_proposed").or(event.get("lookup_proposed")));
        add_u64(&self.lookup_accepted, event.get("draft_lookup_accepted").or(event.get("lookup_accepted")));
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

fn add_u64(slot: &AtomicU64, value: Option<&Value>) {
    if let Some(n) = as_u64(value) {
        slot.fetch_add(n, Ordering::Relaxed);
    }
}

fn add_millis(slot: &AtomicU64, value: Option<&Value>) {
    let seconds = match value {
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => *f,
        Some(Value::Int(i)) if *i >= 0 => *i as f64,
        _ => return,
    };
    slot.fetch_add((seconds * 1000.0).round() as u64, Ordering::Relaxed);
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
    metric(out, "crucible_requests_total", "counter", "Completed requests.", c.requests);
    metric(out, "crucible_prompt_tokens_total", "counter", "Prompt tokens of completed requests.", c.prompt_tokens);
    metric(
        out,
        "crucible_completion_tokens_total",
        "counter",
        "Generated tokens of completed requests.",
        c.completion_tokens,
    );
    metric(
        out,
        "crucible_prefill_seconds_total",
        "counter",
        "Prefill time of completed requests in seconds.",
        format!("{:.3}", c.prefill_milliseconds as f64 / 1000.0),
    );
    metric(
        out,
        "crucible_decode_seconds_total",
        "counter",
        "Decode time of completed requests in seconds.",
        format!("{:.3}", c.decode_milliseconds as f64 / 1000.0),
    );
    metric(
        out,
        "crucible_draft_proposed_total",
        "counter",
        "Draft tokens proposed by completed requests.",
        c.draft_proposed,
    );
    metric(
        out,
        "crucible_draft_accepted_total",
        "counter",
        "Draft tokens accepted by completed requests.",
        c.draft_accepted,
    );
    metric(
        out,
        "crucible_lookup_proposed_total",
        "counter",
        "Lookup tokens proposed by completed requests.",
        c.lookup_proposed,
    );
    metric(
        out,
        "crucible_lookup_accepted_total",
        "counter",
        "Lookup tokens accepted by completed requests.",
        c.lookup_accepted,
    );
}

fn write_pool(out: &mut String, pool: &Dict) {
    metric(out, "crucible_kv_pool_supported", "gauge", "1 when the backend reports a paged KV pool.", 1);
    if let Some(pages) = pool.get("pages").and_then(Value::as_dict) {
        if let Some(n) = as_i64(pages.get("total_pages")) {
            metric(out, "crucible_kv_pages_total", "gauge", "KV pool pages.", n);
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
    out.push_str("# HELP crucible_kv_segment_pages KV pages of one pool segment.\n");
    out.push_str("# TYPE crucible_kv_segment_pages gauge\n");
    for item in items {
        let Some(seg) = item.as_dict() else { continue };
        let id = as_i64(seg.get("id")).unwrap_or(0);
        for (field, state) in [
            ("pages_active", "active"),
            ("pages_shared", "shared"),
            ("pages_free", "free"),
            ("pages_cold", "cold"),
            ("pages_spilling", "spilling"),
        ] {
            if let Some(n) = as_i64(seg.get(field)) {
                labeled(out, "crucible_kv_segment_pages", &format!("segment=\"{id}\",state=\"{state}\""), n);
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
        assert!(text.contains("crucible_kv_pages_total 2048\n"));
        assert!(text.contains("crucible_kv_segment_pages{segment=\"0\",state=\"active\"} 10\n"));
        assert!(text.ends_with('\n'));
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
}

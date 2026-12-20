//! server/timings.py: the llama.cpp timings object of a finished reply.
use crate::dict;
use crate::metrics_draft::draft_fields;
use crate::traits::JobRef;
use crucible_chat::{Dict, Value};

fn elapsed_ms(start: f64, end: f64) -> f64 {
    let ms = (end - start) * 1000.0;
    if ms.is_finite() {
        ms.max(0.0)
    } else {
        0.0
    }
}

fn rate(count: i64, ms: f64) -> (f64, f64) {
    if count <= 0 || ms <= 0.0 {
        return (0.0, 0.0);
    }
    let per_second = count as f64 * 1000.0 / ms;
    (ms / count as f64, if per_second.is_finite() { per_second } else { 0.0 })
}

fn clock(jobs: &[JobRef], index: isize, name: &str) -> Option<f64> {
    let job = if index < 0 { jobs.last()? } else { jobs.get(index as usize)? };
    match job.turn() {
        Value::Dict(d) => match d.get(name) {
            Some(Value::Int(i)) => Some(*i as f64),
            Some(Value::Float(f)) => Some(*f),
            _ => None,
        },
        _ => None,
    }
}

pub fn timings(
    jobs: &[JobRef],
    prompt_count: i64,
    completion_count: i64,
    cached: Option<&Value>,
    now: Option<f64>,
    draft: Option<&Dict>,
) -> Option<Dict> {
    let submit = clock(jobs, 0, "t_submit")?;
    let done = clock(jobs, -1, "t_done").unwrap_or_else(|| now.unwrap_or_else(crate::pyval::monotonic));
    let first = clock(jobs, 0, "t_first_token");
    let cache_n = match cached {
        Some(Value::Int(c)) => *c,
        _ => 0,
    };
    let prompt_n = (prompt_count - cache_n).max(0);
    let prompt_ms = elapsed_ms(submit, first.unwrap_or(done));
    let predicted_ms = match first {
        Some(f) if completion_count != 0 => elapsed_ms(f, done),
        _ => 0.0,
    };
    let (ppt, pps) = rate(prompt_n, prompt_ms);
    let (dpt, dps) = rate(completion_count, predicted_ms);
    let mut out = dict! {
        "cache_n" => cache_n, "prompt_n" => prompt_n, "prompt_ms" => prompt_ms, "prompt_per_token_ms" => ppt,
        "prompt_per_second" => pps, "predicted_n" => completion_count, "predicted_ms" => predicted_ms,
        "predicted_per_token_ms" => dpt, "predicted_per_second" => dps,
    };
    if let Some(draft) = draft {
        for key in DRAFT_TIMING_KEYS {
            if let Some(v) = draft.get(key) {
                out.insert(key.into(), v.clone());
            }
        }
    }
    Some(out)
}

/// DRAFT_TIMING_KEYS: the draft counters a speculative request adds to its `timings` object (llama.cpp names,
/// as llama-swap parses them). They ride the `timings` object: a reply without it has no draft keys either.
pub const DRAFT_TIMING_KEYS: [&str; 3] = ["draft_n", "draft_n_accepted", "draft_rounds"];

/// draft_counters(jobs, event, completion_count): the llama.cpp draft counters of a request's finished turn, or
/// None when the engine did not report them (drafting off, no drafter, or a counter no backend can name). The
/// gateway's `crucible_turn` line reports the same figures through draft_fields: each job of the turn keeps its
/// step counters in draft_live (note_token), and the request's last job carries the engine's done event, so the
/// counts of every job of the request add up once. A turn that ran no verification round (draft_n or draft_rounds
/// zero) reports no keys, as final_decode_line does. A malformed draft_live omits them like metrics.py omits a
/// malformed counter: a counter must never fail a request. draft_n_accepted is clamped to draft_n and to the
/// tokens the client sees (docs invariant draft_n_accepted <= predicted_n).
pub fn draft_counters(jobs: &[JobRef], event: &Dict, completion_count: i64) -> Option<Dict> {
    if jobs.is_empty() {
        return None;
    }
    // A missing or empty turn stands in as an empty one, as handler.log_turn takes metrics.new_turn().
    let turns: Vec<Dict> = jobs
        .iter()
        .map(|job| match job.turn() {
            Value::Dict(d) if !d.is_empty() => d,
            _ => Dict::new(),
        })
        .collect();
    let is_done = event.get("event").and_then(Value::as_str) == Some("done");
    let last = turns.len() - 1;
    let mut parts: Vec<(Option<&Dict>, Option<&Dict>)> = Vec::with_capacity(turns.len());
    for (i, turn) in turns.iter().enumerate() {
        let live = match turn.get("draft_live") {
            Some(Value::Dict(l)) => Some(l),
            Some(other) if other.truthy() => return None, // metrics_draft::live raises its AttributeError here
            _ => None,
        };
        let part_event = if i == last && is_done { Some(event) } else { live };
        parts.push((Some(turn), part_event));
    }
    let fields = draft_fields(&parts).ok().flatten()?;
    let count = |key: &str| match fields.get(key) {
        Some(Value::Int(i)) if *i >= 0 => Some(*i),
        _ => None,
    };
    let draft_n = count("draft_proposed")?; // the engine's proposed count: absent on a turn that never drafted
    let mut draft_accepted = count("draft_accepted")?.min(draft_n);
    let draft_rounds = count("spec_rounds")?;
    if draft_n == 0 || draft_rounds == 0 {
        // Speculation enabled can end without a verification round (max_tokens 1, an immediate EOS, a lookup-only
        // turn): the engine names zeros for it (engine/serve/batch_session.h). Omit the keys as final_decode_line
        // (metrics_draft.rs) does, so llama-swap stores -1 rather than a 0.0% acceptance rate.
        return None;
    }
    if draft_accepted > completion_count {
        draft_accepted = completion_count.max(0);
    }
    let mut out = Dict::new();
    out.insert("draft_n".into(), Value::Int(draft_n));
    out.insert("draft_n_accepted".into(), Value::Int(draft_accepted));
    out.insert("draft_rounds".into(), Value::Int(draft_rounds));
    Some(out)
}

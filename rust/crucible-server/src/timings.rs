//! server/timings.py: the llama.cpp timings object of a finished reply.
use crate::dict;
use crate::traits::JobRef;
use crucible_chat::{Dict, Value};

fn rate(count: i64, ms: f64) -> (f64, f64) {
    if count <= 0 || ms <= 0.0 {
        return (0.0, 0.0);
    }
    (ms / count as f64, count as f64 * 1000.0 / ms)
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
) -> Option<Dict> {
    let submit = clock(jobs, 0, "t_submit")?;
    let done = clock(jobs, -1, "t_done").unwrap_or_else(|| now.unwrap_or_else(crate::pyval::monotonic));
    let first = clock(jobs, 0, "t_first_token");
    let cache_n = match cached {
        Some(Value::Int(c)) => *c,
        _ => 0,
    };
    let prompt_n = (prompt_count - cache_n).max(0);
    let prompt_ms = ((first.unwrap_or(done) - submit) * 1000.0).max(0.0);
    let predicted_ms = match first {
        Some(f) if completion_count != 0 => ((done - f) * 1000.0).max(0.0),
        _ => 0.0,
    };
    let (ppt, pps) = rate(prompt_n, prompt_ms);
    let (dpt, dps) = rate(completion_count, predicted_ms);
    Some(dict! {
        "cache_n" => cache_n, "prompt_n" => prompt_n, "prompt_ms" => prompt_ms, "prompt_per_token_ms" => ppt,
        "prompt_per_second" => pps, "predicted_n" => completion_count, "predicted_ms" => predicted_ms,
        "predicted_per_token_ms" => dpt, "predicted_per_second" => dps,
    })
}

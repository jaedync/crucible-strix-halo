//! Queue wait header calculation for non-streaming replies.
use crate::metrics_turn;
use crucible_chat::{Dict, Value};

/// Integer milliseconds of queue wait from a finalized turn summary, or None when queue_s is absent.
pub fn queue_wait_ms(turn: &Dict, event: &Dict) -> Option<u64> {
    let summary = metrics_turn::finalize(turn, event)?;
    queue_s_to_ms(summary.get("queue_s")?)
}

fn queue_s_to_ms(value: &Value) -> Option<u64> {
    let seconds = match value {
        Value::Int(i) => *i as f64,
        Value::Float(f) => *f,
        Value::Big(b) => b.parse::<f64>().ok()?,
        _ => return None,
    };
    if !seconds.is_finite() {
        return None;
    }
    if seconds < 0.0 {
        return Some(0);
    }
    let ms = (seconds * 1000.0).round();
    if !ms.is_finite() || ms >= 18_446_744_073_709_551_616.0 {
        return None;
    }
    Some(ms as u64)
}

/// The largest valid queue wait of a multi-choice reply.
pub fn max_queue_wait_ms(values: impl IntoIterator<Item = Option<u64>>) -> Option<u64> {
    values.into_iter().flatten().max()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics;

    fn turn(queue_s: Option<f64>) -> Dict {
        let mut turn = metrics::new_turn_for(Value::Int(7));
        turn.insert("t_submit".into(), Value::Float(10.0));
        let first_gpu = queue_s.map(|s| Value::Float(10.0 + s)).unwrap_or(Value::Null);
        turn.insert("t_first_gpu".into(), first_gpu);
        turn
    }

    #[test]
    fn queue_wait_ms_converts_and_rounds() {
        let event = Dict::new();
        assert_eq!(queue_wait_ms(&turn(Some(0.0)), &event), Some(0));
        assert_eq!(queue_wait_ms(&turn(Some(0.25)), &event), Some(250));
        assert_eq!(queue_wait_ms(&turn(Some(0.0015)), &event), Some(2));
    }

    #[test]
    fn queue_wait_ms_clamps_negative_and_omits_invalid() {
        let event = Dict::new();
        assert_eq!(queue_wait_ms(&turn(Some(-0.5)), &event), Some(0));
        assert_eq!(queue_wait_ms(&turn(Some(f64::NAN)), &event), None);
        assert_eq!(queue_wait_ms(&turn(Some(f64::INFINITY)), &event), None);
        assert_eq!(queue_wait_ms(&turn(None), &event), None);
        assert_eq!(queue_wait_ms(&turn(Some(f64::MAX)), &event), None);
        assert_eq!(queue_wait_ms(&turn(Some(1.0e17)), &event), None);
    }

    #[test]
    fn multi_choice_queue_wait_takes_max_valid() {
        assert_eq!(max_queue_wait_ms([Some(100), None, Some(250)]), Some(250));
        assert_eq!(max_queue_wait_ms([Some(250), None, Some(100)]), Some(250));
        assert_eq!(max_queue_wait_ms([None, None]), None);
        assert_eq!(max_queue_wait_ms(std::iter::empty()), None);
    }
}

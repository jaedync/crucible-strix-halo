//! Only the host can supply the engine ready event and a calibrated operating point.
use crate::error::ApiError;
use crate::request::Request;
use crate::service::Service;
use crate::{Dict, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Sampling {
    TopK,
    MinP,
}

// These are experimental routing profiles, not entries in the verified model catalogue.
const EXPERIMENTAL: &[(&str, Sampling)] = &[("qwen4_moe", Sampling::TopK), ("nemochonk", Sampling::MinP)];

impl Sampling {
    pub fn prime(self) -> (i64, bool) {
        match self {
            Self::TopK => (12, true),
            Self::MinP => (14, false),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Ready {
    fork_op: bool,
    confidence_op: bool,
    exact_mode: bool,
    high: f64,
}

impl Ready {
    pub fn from_engine(event: &Dict, high: f64, exact_mode: bool) -> Self {
        Self {
            // Ordinary fork support alone can silently re-prefill when sibling decode routes differ.
            fork_op: matches!(event.get("fork"), Some(Value::Bool(true)))
                && matches!(event.get("fork_route_jitter"), Some(Value::Bool(true))),
            confidence_op: matches!(event.get("confidence"), Some(Value::Int(1))),
            exact_mode,
            high,
        }
    }
}

struct Capabilities {
    slots: i64,
    append_op: bool,
    think_close_ids: bool,
    constraint_ready: bool,
    ready: Ready,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Recipe {
    pub sampling: Sampling,
    pub width: usize,
    pub high: f64,
}

fn unsupported() -> ApiError {
    ApiError::param("Use a model with a ready pro recipe and at least four streams.", "model")
}

fn select(arch: &str, caps: Capabilities, width: usize) -> Result<Recipe, ApiError> {
    let &(_, sampling) = EXPERIMENTAL.iter().find(|(key, _)| *key == arch).ok_or_else(unsupported)?;
    let ready = caps.ready;
    if caps.slots < 4
        || !ready.fork_op
        || !caps.append_op
        || !caps.think_close_ids
        || !caps.constraint_ready
        || !ready.confidence_op
        || ready.exact_mode
        || !ready.high.is_finite()
        || ready.high <= 0.0
    {
        return Err(unsupported());
    }
    Ok(Recipe { sampling, width: width.min(caps.slots as usize), high: ready.high })
}

fn effort(word: Option<&str>) -> usize {
    match word {
        Some("minimal" | "low") => 4,
        Some("xhigh" | "max") => 16,
        _ => 8,
    }
}

pub(crate) fn resolve(
    service: &Service,
    ready: Option<Ready>,
    request: &Request,
    n: usize,
) -> Result<Recipe, ApiError> {
    let backend = &service.backend;
    let model = backend.engine_identity().ok_or_else(unsupported)?;
    let mut ready = ready.ok_or_else(unsupported)?;
    let limits = backend.sampling_limits();
    if limits.arch.as_deref() != Some(&model.arch) || limits.think_moe_top_k_max < 16 {
        return Err(unsupported());
    }
    ready.exact_mode |= std::env::var("CRUCIBLE_EXACT").is_ok_and(|s| s.trim() == "1");
    let caps = Capabilities {
        // A pro wave can hold all its branches for append. Unlike ordinary choices,
        // the wave must fit one device pass or those holds can block its siblings.
        slots: if model.kv_pool_op { model.streams } else { backend.choice_slots() },
        append_op: model.append_op && backend.has_continue_job(),
        think_close_ids: service.tokenizer.has("think_close_ids")
            && service.tokenizer.think_close_ids().is_ok_and(|ids| !ids.is_empty()),
        constraint_ready: backend.constraint_ready() && model.constraint_ready,
        ready,
    };
    let width = if n == 0 { effort(request.effort_word.as_deref()) } else { n };
    select(&model.arch, caps, width)
}

pub(crate) fn validate(r: &Request, choices: i64) -> Result<(), ApiError> {
    if !r.is_chat() || r.loop_passes != 0 {
        return Err(ApiError::param("Use pro on a chat request without loop mode.", "model"));
    }
    if !r.enable_thinking {
        return Err(ApiError::param("Enable thinking for pro.", "enable_thinking"));
    }
    if choices != 1 {
        return Err(ApiError::param("Use n=1 with pro.", "n"));
    }
    if r.top_logprobs > 0 {
        return Err(ApiError::param("Omit top_logprobs with pro.", "top_logprobs"));
    }
    if r.cache_control != "auto" {
        return Err(ApiError::param("Use automatic prefix caching with pro.", "cache_control"));
    }
    if r.ignore_eos || !r.images.is_empty() || !r.tools.is_empty() {
        return Err(ApiError::param("Use text chat with the standard stop tokens for pro.", "model"));
    }
    let user = r.messages.iter().rev().find(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    if user.and_then(|m| m.get("content")).and_then(Value::as_str).is_none() {
        return Err(ApiError::param("Include a text question for pro.", "messages"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(mask: u8) -> Capabilities {
        Capabilities {
            slots: if mask & 1 != 0 { 16 } else { 3 },
            append_op: mask & 2 != 0,
            think_close_ids: mask & 4 != 0,
            constraint_ready: mask & 8 != 0,
            ready: Ready {
                fork_op: mask & 16 != 0,
                confidence_op: mask & 32 != 0,
                exact_mode: mask & 64 == 0,
                high: 3.5,
            },
        }
    }

    #[test]
    fn refuse_unsupported_shapes_before_any_branch_runs() {
        let mut r = Request::new("chat", "m-pro", 8192, 0);
        r.enable_thinking = true;
        r.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "question"}));
        assert!(validate(&r, 1).is_ok());
        assert_eq!(validate(&r, 2).unwrap_err().status, 400);
        for invalid in [
            Request { kind: "completion".into(), ..r.clone() },
            Request { cache_control: "bypass".into(), ..r.clone() },
            Request { top_logprobs: 1, ..r.clone() },
            Request { loop_passes: 2, ..r.clone() },
            Request { ignore_eos: true, ..r.clone() },
            Request { messages: vec![], ..r },
        ] {
            assert_eq!(validate(&invalid, 1).unwrap_err().status, 400);
        }
    }

    #[test]
    fn only_all_seven_gates_open() {
        for bits in 0..128 {
            for arch in ["qwen4_moe", "nemochonk"] {
                let result = select(arch, caps(bits), 16);
                assert_eq!(result.is_ok(), bits == 127);
                if let Err(err) = result {
                    assert_eq!(err.status, 400);
                }
            }
        }
        for arch in ["", "qwen4_exp", "Qwen4", "nemochonk-pro"] {
            assert!(select(arch, caps(127), 4).is_err());
        }
    }

    #[test]
    fn plain_fork_may_reopen_every_sibling_on_mixed_routes() {
        let mut c = caps(127);
        let event = crate::dict! {"fork" => true, "confidence" => 1i64};
        c.ready = Ready::from_engine(&event, 4.0, false);
        assert!(select("qwen4_moe", c, 4).is_err());
    }

    #[test]
    fn confidence_requires_an_engine_signal_and_a_calibration() {
        for value in [Value::Null, Value::Int(0), Value::str("1"), Value::Bool(true)] {
            let mut c = caps(127);
            c.ready = Ready::from_engine(
                &crate::dict! {"fork" => true, "fork_route_jitter" => true, "confidence" => value},
                2.0,
                false,
            );
            assert!(select("nemochonk", c, 4).is_err());
        }
        for threshold in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut c = caps(127);
            c.ready.high = threshold;
            assert!(select("qwen4_moe", c, 4).is_err());
        }
    }

    #[test]
    fn explicit_width_and_effort_use_the_stream_limit() {
        for (word, n) in [("low", 4), ("medium", 8), ("high", 8), ("xhigh", 16), ("max", 16)] {
            assert_eq!(effort(Some(word)), n);
            for slots in 4..=16 {
                let mut c = caps(127);
                c.slots = slots;
                let recipe = select("qwen4_moe", c, n).unwrap();
                assert_eq!(recipe.width, n.min(slots as usize));
            }
        }
    }
}

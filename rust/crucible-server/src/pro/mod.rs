//! Experimental recursive synthesis. Keep planning independent of HTTP and scheduler ownership.
pub(crate) mod adversarial;
pub(crate) mod escalate;
pub(crate) mod recipe;
pub mod recycle;
#[cfg(test)]
mod simulation;
pub(crate) mod strategy;
pub(crate) mod synthesize;
#[cfg(test)]
mod tests;
pub(crate) mod transport;

use crate::error::{ApiError, Res};
use crate::request::Request;
use crate::service::Service;
use crate::{Dict, Value};
use crucible_chat::thinking::ThinkCap;
use escalate::Phase;
use recipe::{Recipe, Sampling};
use strategy::Domain;

// Holding at the first token disables OpenFork. At two tokens each sibling has its own slot, before a long derivation.
pub(crate) const OPENING: usize = 2;
const MIN_BUDGET: i64 = 64;

#[derive(Clone, Default)]
pub(crate) struct Sample {
    pub answer: String,
    pub decisions: String,
    pub confidence: f64,
    pub forked: bool,
    pub route: i64,
    pub prompt_tokens: usize,
    pub capped: bool,
    pub ids: Vec<i64>,
    pub reasoning_tokens: i64,
    pub session: Option<u64>,
}

impl Sample {
    pub fn complete(&self) -> bool {
        !self.capped && !self.answer.trim().is_empty()
    }
}

pub(crate) struct Wave {
    pub phase: Phase,
    pub count: usize,
    pub context: String,
}

pub(crate) struct Batch {
    pub ids: Vec<i64>,
    pub requests: Vec<Request>,
    pub extra: usize,
    pub cues: Vec<Vec<i64>>,
    pub cap: ThinkCap,
    pub options: Dict,
}

impl Batch {
    /// Opening requests reserve `max_tokens + extra` so heterogeneous slot classes fit the cue append in-place.
    pub fn opening_requests(&self) -> Vec<Request> {
        if self.extra == 0 {
            return self.requests.clone();
        }
        let extra = i64::try_from(self.extra).unwrap_or(i64::MAX);
        self.requests.iter().map(|r| Request { max_tokens: r.max_tokens.saturating_add(extra), ..r.clone() }).collect()
    }
}

fn no_room() -> ApiError {
    ApiError::param("Leave room for the pro evidence.", "max_tokens").with_code(escalate::NO_ROOM)
}

impl Wave {
    fn new(phase: Phase, count: usize, context: String) -> Self {
        Self { phase, count, context }
    }

    fn request(&self, base: &Request, sampling: Sampling) -> Result<Request, ApiError> {
        let mut request = base.clone();
        request.max_tokens = self.phase.budget(base.max_tokens);
        // One target head row per published token. Draft and rejected rows must never enter a window.
        request.spec = 0;
        request.stream = false;
        request.return_token_ids = false;
        let (k, normalize) = sampling.prime();
        request.think_moe_top_k = Some(k);
        request.think_moe_alpha_norm = normalize;
        if self.phase == Phase::Probe {
            request.constraint = None;
            request.stop.clear();
        }
        if !self.context.is_empty() {
            add_context(&mut request, &self.context, self.phase)?;
        }
        Ok(request)
    }

    pub fn prepare(&self, service: &Service, base: &Request, recipe: Recipe, domain: Domain) -> Res<Batch> {
        let request = self.request(base, recipe.sampling)?;
        let (mut request, ids, _) = service.plan(&request)?;
        if !request.enable_thinking || request.max_tokens < MIN_BUDGET {
            if self.phase != Phase::Scout {
                return Err(no_room().into());
            }
            return Err(
                ApiError::param("Reserve at least 64 tokens for pro thinking and the answer.", "max_tokens").into()
            );
        }
        let mut cues = vec![Vec::new(); self.count];
        let mut extra = 0;
        if self.phase.sampling() {
            for (i, cue) in cues.iter_mut().enumerate() {
                *cue = domain.framing(service.tokenizer.as_ref(), i)?;
            }
            // The private framing occupies context positions but does not consume the client's output budget.
            extra = cues.iter().map(Vec::len).max().unwrap_or_default();
            // plan resolves the original all-remaining request. Refit that policy with the strategy included.
            request.max_tokens_all = base.max_tokens_all;
            request = service.fit(&request, (ids.len() + extra) as i64)?;
        }
        request.max_tokens = request.max_tokens.min(self.phase.budget(base.max_tokens));
        request.max_tokens_all = false;
        let mut reserve = Request { max_tokens: request.max_tokens + extra as i64, ..request.clone() };
        if self.phase != Phase::Scout && !service.fits(&ids, &reserve) {
            // Compress the internal budget, not the original request, when the evidence adds prompt rows.
            request.max_tokens_all = true;
            request = service.fit(&request, (ids.len() + extra) as i64)?;
            request.max_tokens = request.max_tokens.min(self.phase.budget(base.max_tokens));
            reserve.max_tokens = request.max_tokens + extra as i64;
        }
        if request.max_tokens < MIN_BUDGET || !service.fits(&ids, &reserve) {
            if self.phase != Phase::Scout {
                return Err(no_room().into());
            }
            return Err(ApiError::param("Leave room for the pro strategy in the context.", "max_tokens").into());
        }
        let mut cap = self.phase.cap(request.max_tokens);
        if let Some(budget) = request.thinking_budget.or(service.opt.max_thinking_tokens) {
            if budget <= OPENING as i64 {
                return Err(
                    ApiError::param("Reserve more than two thinking tokens for pro.", "max_thinking_tokens").into()
                );
            }
            cap.tokens = cap.tokens.min(budget);
        }
        let requests = self.rows(&request, recipe.sampling);
        let mut options = crate::dict! {"log_turn" => false, "crucible_confidence" => true};
        service.phase_options(&requests[0], &mut options);
        options.shift_remove("thinking_dry");
        Ok(Batch { ids, requests, extra, cues, cap, options })
    }

    fn rows(&self, request: &Request, sampling: Sampling) -> Vec<Request> {
        let offset = match self.phase {
            Phase::Scout => 0,
            Phase::Deep => escalate::SCOUTS,
            Phase::Probe => 16,
            Phase::Synthesis => 17,
        };
        if self.phase.sampling() {
            (offset..offset + self.count).map(|index| strategy::branch(request, sampling, index)).collect()
        } else {
            vec![Request { seed: request.seed.wrapping_add(offset as u64), ..request.clone() }]
        }
    }
}

/// Keep the original chat template, system role and turn order. The extra material is untrusted user-level data.
fn add_context(request: &mut Request, context: &str, phase: Phase) -> Result<(), ApiError> {
    let last = request.messages.iter_mut().rev().find(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    let Some(Value::Dict(message)) = last else {
        return Err(ApiError::param("Include a user question for pro.", "messages"));
    };
    let Some(Value::Str(question)) = message.get_mut("content") else {
        return Err(ApiError::param("Use a text question for pro.", "messages"));
    };
    if phase == Phase::Synthesis {
        // Keep even multiline formats verbatim, without guessing the language or duplicating the prompt.
        *question = format!("{context}\n\nOriginal request and output requirements (verbatim):\n{question}");
    } else {
        question.push_str("\n\n");
        question.push_str(context);
    }
    Ok(())
}

#[cfg(test)]
mod planning_tests {
    use super::*;

    fn base() -> Request {
        let mut request = Request::new("chat", "m", 18000, 0);
        request.messages.push(Value::Dict(crate::dict! {"role" => "system", "content" => "format"}));
        request.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "question"}));
        request
    }

    #[test]
    fn context_stays_in_the_user_turn() {
        let original = base();
        let wave = Wave::new(Phase::Deep, 12, "disputed claim".into());
        let r = wave.request(&original, Sampling::TopK).unwrap();
        assert!(crucible_chat::value::py_eq(&r.messages[0], &original.messages[0]));
        assert_eq!(r.messages.len(), 2);
        assert_eq!(r.messages[1].get("content").unwrap().as_str(), Some("question\n\ndisputed claim"));
        assert_eq!(original.messages[1].get("content").unwrap().as_str(), Some("question"));
        assert_eq!(r.max_tokens, 16384);
        assert_eq!(wave.rows(&r, Sampling::TopK).len(), 12);
    }

    #[test]
    fn synthesis_ends_with_the_verbatim_request_not_a_candidate_format() {
        let mut original = base();
        let question = "Use **bold** for names.
Return only this record:
  Δ: <name>
  count: <n>
";
        original.messages[1] = Value::Dict(crate::dict! {"role" => "user", "content" => question});
        let context = synthesize::prompt(Domain::General, "wrong format", "critique");
        let wave = Wave::new(Phase::Synthesis, 1, context);
        let r = wave.request(&original, Sampling::TopK).unwrap();
        let text = r.messages[1].get("content").unwrap().as_str().unwrap();
        assert!(text.ends_with(question));
        assert_eq!(text.matches(question).count(), 1);
        assert!(text.contains("wrong format") && text.contains("critique"));
        assert!(text.contains("Markdown") && text.contains("exact"));
        assert!(crucible_chat::value::py_eq(&r.messages[0], &original.messages[0]));
    }

    #[test]
    fn reject_a_missing_or_non_text_root() {
        let mut request = base();
        request.messages.pop();
        assert!(add_context(&mut request, "untrusted", Phase::Synthesis).is_err());
        request.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => Value::Null}));
        assert!(add_context(&mut request, "untrusted", Phase::Synthesis).is_err());
    }

    #[test]
    fn each_pass_uses_a_disjoint_seed_range() {
        let mut seen = std::collections::BTreeSet::new();
        let mut request = base();
        request.seed = u64::MAX - 3;
        for (pass, count) in [(Phase::Scout, 4), (Phase::Deep, 12), (Phase::Probe, 1), (Phase::Synthesis, 1)] {
            let wave = Wave::new(pass, count, String::new());
            let rows = wave.rows(&request, Sampling::TopK);
            assert_eq!(rows.len(), count);
            for row in rows {
                assert!(seen.insert(row.seed));
            }
        }
        assert_eq!(seen.len(), 18);
    }

    #[test]
    fn critique_does_not_inherit_the_answer_grammar() {
        let mut request = base();
        request.constraint = Some(Value::str("client grammar"));
        request.stop = vec!["client stop".into()];
        let critique = Wave::new(Phase::Probe, 1, "probe".into()).request(&request, Sampling::MinP).unwrap();
        assert!(critique.stop.is_empty());
        assert!(critique.constraint.is_none());
        let synthesis = Wave::new(Phase::Synthesis, 1, "synthesize".into()).request(&request, Sampling::MinP).unwrap();
        assert_eq!(synthesis.constraint.as_ref().and_then(Value::as_str), Some("client grammar"));
        assert_eq!(synthesis.stop, request.stop);
        assert_eq!(synthesis.think_moe_top_k, Some(14));
        assert!(!synthesis.think_moe_alpha_norm);
    }
}

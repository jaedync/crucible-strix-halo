//! All requests in a wave have identical prompt IDs. Only a held fork receives its private framing.
use super::recipe::Sampling;
use crate::error::{ApiError, Res};
use crate::request::Request;
use crate::traits::Tokenizer;
use crate::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Domain {
    Math,
    Code,
    Science,
    General,
}

impl Domain {
    pub fn detect(request: &Request) -> Self {
        let text = request
            .messages
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        let contains = |markers: &[&str]| markers.iter().any(|word| text.contains(word));
        if contains(&[
            "python",
            "code block",
            "algorithm",
            "stdin",
            "write code",
            "implement ",
            "programming",
            "rust fn",
        ]) {
            Self::Code
        } else if contains(&[
            "multiple choice",
            "a)",
            "a. ",
            "physics",
            "chemistry",
            "biology",
            "molecule",
            "experiment",
        ]) {
            Self::Science
        } else if contains(&["boxed", "equation", "prove", "integer", "solve", "calculate", "math", r"\frac"]) {
            Self::Math
        } else {
            Self::General
        }
    }

    fn cues(self) -> [&'static str; 4] {
        match self {
            Self::Math => [
                "Derive the result with algebra and check each transformation against the original domain of the variables.",
                "Build a counting argument from disjoint cases and check that each valid case occurs exactly once.",
                "Test small numerical examples to identify the pattern and prove it for the full range of inputs.",
                "Work backward from the desired result and verify that every step also holds in the forward direction.",
            ],
            Self::Code => [
                "State the loop invariant and use it to prove the algorithm before writing the final program.",
                "Compare a simple exhaustive solution on tiny inputs with an efficient algorithm for the largest inputs.",
                "Derive a recurrence from the input structure and check its time and memory costs at the limits.",
                "Try to break the proposed solution with ties and extreme values before giving the corrected implementation.",
            ],
            Self::Science => [
                "Derive the prediction from the underlying physical laws and check the units of each quantity.",
                "List the necessary conditions and eliminate each alternative that contradicts a stated observation or assumption.",
                "Trace the causal mechanism from initial conditions and check each link against the experimental evidence.",
                "Estimate the expected scale in a simple limiting case and test whether the proposed result is plausible.",
            ],
            Self::General => [
                "Break the task into independent requirements and verify the proposed answer against each requirement in turn.",
                "Build a concrete example first and then determine which parts apply to the full problem.",
                "Identify the strongest competing interpretation and resolve it with evidence from the original question.",
                "Work backward from a successful outcome and check the assumptions needed at each step of the solution.",
            ],
        }
    }

    pub fn framing(self, tokenizer: &dyn Tokenizer, index: usize) -> Res<Vec<i64>> {
        let cue = self.cues()[index % 4];
        let ids = encode(tokenizer, &format!("\n{cue}\n"))?;
        if !(15..=25).contains(&ids.len()) {
            return Err(ApiError::status("Check the pro strategy lengths for this tokenizer.", 503).into());
        }
        Ok(ids)
    }
}

pub(crate) fn encode(tokenizer: &dyn Tokenizer, text: &str) -> Res<Vec<i64>> {
    let mut raw = Request::new("completion", "", 1, 0);
    raw.prompt = Value::str(text);
    tokenizer.encode(&raw)
}

pub(crate) fn branch(base: &Request, sampling: Sampling, index: usize) -> Request {
    let mut r = base.clone();
    r.stream = false;
    r.return_token_ids = false;
    r.seed = base.seed.wrapping_add(index as u64);
    let row = index % 4;
    // Rotate the route for a repeated strategy rather than repeat the same correlated pair.
    let route = (row + index / 4) % 4;
    r.think_moe_top_k = Some([10, 12, 14, 16][route]);
    r.think_moe_alpha_norm = sampling == Sampling::TopK || route == 3;
    r.frequency_penalty = 0.0;
    r.repetition_penalty = 1.0;
    match sampling {
        Sampling::TopK => {
            r.temperature = [0.60, 0.80, 1.0, 1.15][row];
            r.top_k = [20, 32, 48, 64][row];
            r.min_p = 0.0;
            r.top_p = 0.95;
            r.presence_penalty = [0.0, 0.0, 0.15, 0.30][row];
        }
        Sampling::MinP => {
            r.temperature = [0.70, 0.85, 1.0, 1.15][row];
            r.min_p = [0.01, 0.005, 0.003, 0.002][row];
            r.top_p = 1.0;
            r.top_k = 0;
            r.presence_penalty = 0.0;
            r.output_sampling = None;
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn routes_rotate_across_repeated_framings() {
        let mut base = Request::new("chat", "base", 8192, 0);
        base.seed = u64::MAX;
        for sampling in [Sampling::TopK, Sampling::MinP] {
            let rows: Vec<_> = (0..16).map(|i| branch(&base, sampling, i)).collect();
            assert_eq!(rows.iter().map(|r| r.seed).collect::<BTreeSet<_>>().len(), 16);
            for wave in rows.chunks(4) {
                let ks: BTreeSet<_> = wave.iter().filter_map(|r| r.think_moe_top_k).collect();
                assert_eq!(ks, BTreeSet::from([10, 12, 14, 16]));
            }
            for strategy in 0..4 {
                let ks = rows.iter().skip(strategy).step_by(4).filter_map(|r| r.think_moe_top_k);
                assert_eq!(ks.collect::<BTreeSet<_>>().len(), 4);
            }
            assert!(rows.iter().all(|r| r.messages.is_empty() && r.model == base.model));
        }
    }

    #[test]
    fn qwen_uses_four_screen_compatible_rows() {
        let request = Request::new("chat", "m", 16384, 0);
        for (i, k) in [20, 32, 48, 64].into_iter().enumerate() {
            let row = branch(&request, Sampling::TopK, i);
            assert_eq!(row.top_k, k);
            assert!(row.think_moe_alpha_norm);
            assert!(row.presence_penalty <= 0.30);
            assert_eq!(row.repetition_penalty, 1.0);
            assert!(!row.stream);
        }
    }

    #[test]
    fn nemo_keeps_the_fast_sampling_path() {
        let mut base = Request::new("chat", "base", 8192, 0);
        base.presence_penalty = 2.0;
        base.repetition_penalty = 1.25;
        base.frequency_penalty = 0.9;
        for index in 0..16 {
            let r = branch(&base, Sampling::MinP, index);
            assert!(!r.penalized());
            assert!(r.min_p > 0.0);
            assert_eq!(r.top_p, 1.0);
        }
    }

    #[test]
    fn only_the_last_user_message_selects_the_domain() {
        for (text, expected) in [
            ("Solve the equation", Domain::Math),
            ("Write code in Python", Domain::Code),
            ("Describe this experiment", Domain::Science),
            ("Explain this", Domain::General),
        ] {
            let mut r = Request::new("chat", "base", 1, 0);
            r.messages = vec![
                Value::Dict(crate::dict! {"role" => "user", "content" => "python"}),
                Value::Dict(crate::dict! {"role" => "user", "content" => text}),
                Value::Dict(crate::dict! {"role" => "assistant", "content" => "physics"}),
            ];
            assert_eq!(Domain::detect(&r), expected);
            assert_eq!(expected.cues().into_iter().collect::<BTreeSet<_>>().len(), 4);
        }
    }
}

//! Keep the prompt in compact form between submission and the engine. A Value per ID
//! costs much more than the integer, especially when a stage poll copies a long request.
use super::backend::dumps_line;
use crucible_chat::{Dict, Value};
use std::fmt::Write;
use std::sync::OnceLock;

pub(super) struct Prompt {
    ids: Box<[i64]>,
    line: String,
    expanded: OnceLock<Dict>,
}

pub struct Payload {
    pub(super) fields: Dict,
    pub(super) prompt: Option<Prompt>,
}

impl Prompt {
    pub(super) fn line(&self) -> &str {
        &self.line
    }
    pub(super) fn ids(&self) -> &[i64] {
        &self.ids
    }
    #[cfg(test)]
    pub(super) fn is_expanded(&self) -> bool {
        self.expanded.get().is_some()
    }
    pub(super) fn len(&self) -> i64 {
        self.ids.len() as i64
    }
}

impl Payload {
    pub(super) fn with_shared_prefix(&self, cut: usize) -> Self {
        let mut fields = self.fields.clone();
        fields.insert("shared_prefix_tokens".into(), Value::Int(cut as i64));
        match &self.prompt {
            Some(prompt) => Self::prepare(fields, prompt.ids()).0,
            None => Self { fields, prompt: None },
        }
    }

    /// Build a resumed open payload whose `ids` concatenate the original prompt and already-emitted tokens,
    /// with `max_tokens` reduced to the remaining budget and `constraint_from` / `penalty_prompt` anchored.
    pub(super) fn with_resumed_tokens(
        &self,
        generated: &[i64],
        remaining_max_tokens: i64,
        original_prompt_len: i64,
    ) -> Self {
        let mut fields = self.fields.clone();
        fields.insert("max_tokens".into(), Value::Int(remaining_max_tokens));
        fields.shift_remove("ids");
        // Single-use PD tickets are already consumed on the initial open; resumed turns recover locally.
        fields.shift_remove("pd_ticket");
        fields.shift_remove("pd_full_logits");
        if fields.contains_key("constraint") && !fields.contains_key("constraint_from") {
            fields.insert("constraint_from".into(), Value::Int(original_prompt_len));
        }
        if !fields.contains_key("penalty_prompt") {
            fields.insert("penalty_prompt".into(), Value::Int(original_prompt_len));
        }
        if super::lines::int_of(fields.get("in_thinking")) == Some(1) {
            if let Some(end_id) = super::lines::int_of(fields.get("think_end_id")) {
                if let Some(idx) = generated.iter().position(|&tok| tok == end_id) {
                    fields.insert("in_thinking".into(), Value::Int(0));
                    if fields.contains_key("think_moe_top_k") {
                        fields.insert("think_moe_end".into(), Value::Int(original_prompt_len + idx as i64));
                    }
                }
            }
        }
        let mut combined: Vec<i64> = match &self.prompt {
            Some(prompt) => prompt.ids().to_vec(),
            None => self
                .fields
                .get("ids")
                .and_then(Value::as_list)
                .map(|l| l.iter().filter_map(|v| super::lines::int_of(Some(v))).collect())
                .unwrap_or_default(),
        };
        combined.extend_from_slice(generated);
        Self::prepare(fields, &combined).0
    }

    /// The size gate and the engine must see the same bytes. Only signed integers
    /// bypass pyjson; it still handles all strings, floats, constraints and schemas.
    pub(super) fn prepare(fields: Dict, ids: &[i64]) -> (Self, usize) {
        let value = Value::Dict(fields);
        let encoded = dumps_line(&value, false);
        let Value::Dict(mut fields) = value else { unreachable!() };
        let Some(encoded) = encoded else {
            // Preserve serial allow_nan and batch rejection for non-finite test inputs.
            fields.shift_insert(0, "ids".into(), crate::pyval::ints(ids));
            let size = dumps_line(&Value::Dict(fields.clone()), true).map_or(usize::MAX, |s| s.len());
            return (Self { fields, prompt: None }, size);
        };
        // A vocabulary ID normally takes at most six digits plus its separator.
        let mut line = String::with_capacity(encoded.len() + 10 + ids.len() * 7);
        line.push_str(r#"{"ids":["#);
        for (i, id) in ids.iter().enumerate() {
            if i != 0 {
                line.push(',');
            }
            write!(line, "{id}").expect("string write");
        }
        line.push(']');
        if !fields.is_empty() {
            line.push(',');
        }
        line.push_str(&encoded[1..]);
        let size = line.len();
        let prompt = Prompt { ids: ids.into(), line, expanded: OnceLock::new() };
        (Self { fields, prompt: Some(prompt) }, size)
    }
}

/// The dict view is for inspection and the scripted engine hooks. The worker reads
/// metadata from fields and sends the encoded line, so it never expands the IDs.
impl std::ops::Deref for Payload {
    type Target = Dict;
    fn deref(&self) -> &Dict {
        let Some(prompt) = &self.prompt else { return &self.fields };
        prompt.expanded.get_or_init(|| {
            let mut full = self.fields.clone();
            full.shift_insert(0, "ids".into(), crate::pyval::ints(&prompt.ids));
            full
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn with_resumed_tokens_transitions_thinking_phase_and_sets_think_moe_end() {
        let fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 1i64,
            "think_end_id" => 35i64,
            "think_moe_top_k" => 16i64,
            "think_moe_alpha_norm" => 1i64
        };
        let (payload, _) = Payload::prepare(fields, &[1, 34]);

        // Still inside thinking: phase and think_moe_end remain unchanged.
        let still_thinking = payload.with_resumed_tokens(&[9, 10], 18, 2);
        assert_eq!(super::super::lines::int_of(still_thinking.fields.get("in_thinking")), Some(1));
        assert!(!still_thinking.fields.contains_key("think_moe_end"));

        // Crossed think_end_id at generated[1] (global index 2 + 1 = 3): switch to output and set think_moe_end.
        let crossed = payload.with_resumed_tokens(&[9, 35, 100, 101], 16, 2);
        assert_eq!(super::super::lines::int_of(crossed.fields.get("in_thinking")), Some(0));
        assert_eq!(super::super::lines::int_of(crossed.fields.get("think_moe_end")), Some(3));
        assert_eq!(crossed.prompt.as_ref().unwrap().ids(), &[1, 34, 9, 35, 100, 101]);

        // Without think_moe_top_k, crossing think_end_id clears in_thinking without adding think_moe_end.
        let plain_fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 1i64,
            "think_end_id" => 35i64
        };
        let (plain_payload, _) = Payload::prepare(plain_fields, &[1, 34]);
        let plain_crossed = plain_payload.with_resumed_tokens(&[35, 100], 18, 2);
        assert_eq!(super::super::lines::int_of(plain_crossed.fields.get("in_thinking")), Some(0));
        assert!(!plain_crossed.fields.contains_key("think_moe_end"));

        // Already in output phase with an existing think_moe_end: keep both intact on re-pause.
        let cont_fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 0i64,
            "think_end_id" => 35i64,
            "think_moe_top_k" => 16i64,
            "think_moe_end" => 3i64
        };
        let (cont_payload, _) = Payload::prepare(cont_fields, &[1, 34, 9, 35, 100]);
        let cont_resumed = cont_payload.with_resumed_tokens(&[101, 35, 102], 17, 5);
        assert_eq!(super::super::lines::int_of(cont_resumed.fields.get("in_thinking")), Some(0));
        assert_eq!(super::super::lines::int_of(cont_resumed.fields.get("think_moe_end")), Some(3));
    }

    proptest! {
        #[test]
        fn compact_line_and_length_match_pyjson(ids in prop::collection::vec(any::<i64>(),0..512), spec in ".{0,128}") {
            let fields = crate::dict! {"seed" => u64::MAX,"spec" => spec,"temperature" => 0.125};
            let mut full = crate::dict! {"ids"=>crate::pyval::ints(&ids)};
            full.extend(fields.clone());
            let expected = dumps_line(&Value::Dict(full),false).unwrap();
            let (payload,size) = Payload::prepare(fields,&ids);
            let prompt = payload.prompt.as_ref().unwrap();
            prop_assert_eq!(size, expected.len());
            prop_assert_eq!(prompt.line(), expected.as_str());
            prop_assert!(prompt.expanded.get().is_none());
            prop_assert_eq!(dumps_line(&Value::Dict(payload.clone()),false).unwrap(),expected);
        }
    }
}

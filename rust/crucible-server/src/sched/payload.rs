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

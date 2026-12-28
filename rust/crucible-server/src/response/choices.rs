//! One reply with n > 1 choices. Each choice has its own CompletionResponse, and the reply has one ID and one usage.
use super::*;

/// The place of one choice in the reply.
pub(super) struct Place {
    pub(super) index: i64,
    /// The timings of the choice. They go into its last chunk, or into its object.
    pub(super) timings: Option<Dict>,
    pub(super) end: Option<ChoiceEnd>,
}

/// A complete choice.
pub(crate) struct ChoiceEnd {
    /// The choice object. Null in a stream: the client already has the choice.
    pub(super) choice: Value,
    pub(super) usage: Dict,
    /// Queue wait of this choice's turn, for the shared response header.
    pub(super) queue_wait_ms: Option<u64>,
}

/// The counters of completion_tokens_details. The other values of it describe one choice, so the first one stays.
const COUNTERS: [&str; 4] =
    ["reasoning_tokens", "tool_call_from_reasoning", "end_of_turn_kept", "tool_call_discarded_tokens"];

impl CompletionResponse {
    /// Make this reply the choice index of whole.
    pub(crate) fn join(&mut self, base: Dict, index: usize) {
        self.base = base;
        self.place = Some(Place { index: index as i64, timings: None, end: None });
    }

    pub(crate) fn is_choice(&self) -> bool {
        self.place.is_some()
    }

    pub(super) fn index(&self) -> i64 {
        self.place.as_ref().map_or(0, |place| place.index)
    }

    /// The fields that a reply with one choice has beside its choice.
    pub(super) fn own_fields(&self) -> Dict {
        let Some(place) = &self.place else { return Dict::new() };
        let mut own = dict! {"seed" => self.request.seed};
        own.extend(place.timings.clone().unwrap_or_default());
        own
    }

    pub(crate) fn take_end(&mut self) -> Option<ChoiceEnd> {
        self.place.as_mut()?.end.take()
    }

    /// Send what the choices share: the whole body, or the end of the stream.
    pub(crate) fn finish_choices(&mut self, wire: &mut Wire, ends: Vec<ChoiceEnd>) -> Res<()> {
        let mut choices = Vec::with_capacity(ends.len());
        let mut usages = Vec::with_capacity(ends.len());
        let mut waits = Vec::with_capacity(ends.len());
        for end in ends {
            choices.push(end.choice);
            usages.push(end.usage);
            waits.push(end.queue_wait_ms);
        }
        let usage = Value::Dict(merged_usage(self.prompt_count, &usages));
        let mut body = self.base.clone();
        if !self.request.stream {
            body.insert("object".into(), Value::str(self.whole_object()));
            body.insert("choices".into(), Value::List(choices));
            body.insert("usage".into(), usage);
            let queue_wait = crate::handler::queue_wait::max_queue_wait_ms(waits);
            return self.send_json(wire, Value::Dict(body), queue_wait);
        }
        if self.request.include_usage {
            body.insert("choices".into(), Value::List(vec![]));
            body.insert("usage".into(), usage);
            self.sse(wire, Value::Dict(body))?;
        }
        self.sse(wire, Value::str("[DONE]"))?;
        wire.close_connection = true;
        Ok(())
    }
}

/// The prompt counts one time. The choices add their completion tokens.
fn merged_usage(prompt: i64, usages: &[Dict]) -> Dict {
    let int = |v: Option<&Value>| match v {
        Some(Value::Int(i)) => *i,
        _ => 0,
    };
    let completion: i64 = usages.iter().map(|usage| int(usage.get("completion_tokens"))).sum();
    let mut whole =
        dict! {"prompt_tokens" => prompt, "completion_tokens" => completion, "total_tokens" => prompt + completion};
    let mut details = Dict::new();
    for (key, value) in usages.iter().filter_map(|u| u.get("completion_tokens_details")?.as_dict()).flatten() {
        if COUNTERS.contains(&key.as_str()) {
            let sum = int(details.get(key)) + int(Some(value));
            details.insert(key.clone(), Value::Int(sum));
        } else if !details.contains_key(key) {
            details.insert(key.clone(), value.clone());
        }
    }
    if !details.is_empty() {
        whole.insert("completion_tokens_details".into(), Value::Dict(details));
    }
    // The first choice opened the prompt. The others can show the shared prompt as a cache hit.
    if let Some(prompt) = usages.first().and_then(|usage| usage.get("prompt_tokens_details")) {
        whole.insert("prompt_tokens_details".into(), prompt.clone());
    }
    let each: Vec<Value> = usages.iter().filter_map(|usage| usage.get("crucible_metrics").cloned()).collect();
    if !each.is_empty() {
        whole.insert("crucible_metrics".into(), Value::List(each));
    }
    let failed = |usage: &&Dict| matches!(usage.get("tool_call_fallback"), Some(Value::Bool(true)));
    if let Some(usage) = usages.iter().find(failed) {
        whole.insert("tool_call_fallback".into(), Value::Bool(true));
        whole.insert("tool_call_invalid".into(), usage.get("tool_call_invalid").cloned().unwrap_or(Value::Null));
    }
    whole
}

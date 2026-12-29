//! The state that a tool-call retry needs: where the answer starts, and a second reply that goes on after the thought.
use super::*;
use crucible_chat::nemochonk::END_THINK;

/// The request can get a tool-call retry when its reply fails.
pub(super) fn allowed(service: &Service, request: &Request) -> bool {
    service.opt.tool_call_retry
        && request.kind == "chat"
        && !request.tools.is_empty()
        && request.tool_choice.as_str() != Some("none")
        // The token IDs and the scores of the failed call are part of the reply.
        && !request.return_token_ids
        && request.top_logprobs == 0
        && service.structured()
        // Inkling and Muse-Glimmer have no call grammar.
        && !service.tokenizer.flag("inkling2")
        && !service.tokenizer.flag("muse_glimmer")
}

impl CompletionResponse {
    /// Move the start of the answer past a token of the thought, its end tag, or blank text directly after it.
    /// thinking and raw: the state and the raw text length before the token.
    pub(super) fn mark_answer(&mut self, token: i64, thinking: bool, raw: usize) {
        let n = self.ids.len();
        let in_thought = self.thinking() && self.nemochonk.as_ref().is_none_or(|p| p.held_call().is_none());
        let closed = match &self.nemochonk {
            Some(parser) => token == i64::from(END_THINK) && parser.answering(),
            None => thinking,
        };
        let text = &self.raw_text[raw..];
        // Keep the complete native prefix, including dropped controls and partial whitespace scalars.
        let blank = match &self.nemochonk {
            Some(parser) => parser.answering() && !self.answered,
            None => !text.is_empty() && text.trim().is_empty(),
        };
        if in_thought || closed || (blank && self.answer_from + 1 == n) {
            self.answer_from = n;
        }
    }

    /// The output has a call that the reply cannot use.
    pub(crate) fn fell_back(&self) -> bool {
        self.native_invalid.is_some() || self.tools.as_ref().is_some_and(|tools| tools.fallback)
    }

    pub(crate) fn invalid(&self) -> Option<&str> {
        self.native_invalid.or(self.tools.as_ref().and_then(|tools| tools.invalid.as_deref()))
    }

    /// The reply can get a retry, the failed call is all of its answer, and nothing of the answer went out.
    pub(crate) fn only_a_failed_call(&self, end: &Conclusion) -> bool {
        if !self.retry || !self.fell_back() || self.answered || self.stopped() || end.calls() != 0 {
            return false;
        }
        // A filter or the reader can hold prose until the end. That prose did not go out, but it is part of the answer.
        match end.native_failed {
            // Without a stop string, the text ends with the complete group.
            Some(held) => {
                let before = end.full_text.len().checked_sub(held).and_then(|at| end.full_text.get(..at));
                before.is_some_and(|text| text.trim().is_empty())
            }
            None => self.tools.as_ref().is_some_and(ToolOutput::failed_first),
        }
    }

    /// The IDs that a retry keeps: the thought with its end. None when the thought has no clean end.
    pub(crate) fn kept_ids(&self, wire: &mut Wire, service: &Service, prompt_ids: &[i64]) -> Res<Option<Vec<i64>>> {
        let mut kept = self.ids[..self.answer_from].to_vec();
        let mut probe = Self::resumed(service, &self.request, prompt_ids, wire, &kept)?;
        if probe.nemochonk.is_some() {
            if probe.thinking() {
                // The failed call opened inside the thought.
                kept.push(i64::from(END_THINK));
                probe.token(wire, service, i64::from(END_THINK), Value::Null)?;
            }
        } else if probe.think.enabled && !probe.raw_text.trim_end().ends_with(&probe.think.end) {
            return Ok(None);
        }
        Ok((!probe.thinking() && !probe.answered).then_some(kept))
    }

    /// A new reply that read ids without a delta.
    pub(crate) fn resumed(
        service: &Service,
        request: &Request,
        prompt_ids: &[i64],
        wire: &mut Wire,
        ids: &[i64],
    ) -> Res<Self> {
        let mut output = Self::new(service, request, prompt_ids, None)?;
        output.muted = true;
        for id in ids {
            output.token(wire, service, *id, Value::Null)?;
        }
        output.muted = false;
        Ok(output)
    }

    /// A reply that read ids and never sends anything.
    pub(crate) fn quiet(
        service: &Service,
        request: &Request,
        prompt_ids: &[i64],
        wire: &mut Wire,
        ids: &[i64],
    ) -> Res<Self> {
        let request = Request { stream: false, ..request.clone() };
        let mut output = Self::resumed(service, &request, prompt_ids, wire, ids)?;
        output.muted = true;
        Ok(output)
    }

    /// Go on with the stream of old: its identity, its adapter and what it already sent.
    pub(crate) fn take_over(&mut self, old: Self) {
        self.base = old.base;
        self.sink = old.sink;
        self.configure_tool_stream();
        self.headers_sent = old.headers_sent;
        // Replaying the kept tokens was silent. The original stream already sent this many characters.
        self.displayed = old.displayed;
        self.adapted = old.adapted;
        self.place = old.place;
        self.closed = old.closed;
        self.end_of_turn_kept = old.end_of_turn_kept;
        self.retry = false;
    }
}

impl Conclusion {
    pub(crate) fn calls(&self) -> usize {
        self.message.get("tool_calls").and_then(Value::as_list).map_or(0, |calls| calls.len())
    }

    pub(crate) fn called(&self) -> bool {
        self.reason == "tool_calls" && self.calls() > 0
    }
}

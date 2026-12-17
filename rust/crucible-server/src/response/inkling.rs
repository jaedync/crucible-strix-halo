//! Inkling marks the channel of each message. It has no single Qwen think-end token.
use super::CompletionResponse;
use crate::error::Res;
use crate::wire::Wire;
use crucible_chat::inkling2::{Inkling2Finished, Inkling2StreamParser};
use crucible_chat::Value;

impl CompletionResponse {
    pub(super) fn inkling_token(&mut self, wire: &mut Wire, token: i64, raw: &str) -> Res<()> {
        let parser = self.inkling.as_mut().expect("Inkling response");
        let delta = parser.feed_token(u32::try_from(token).ok(), raw);
        let mut id = Some(token);
        if !delta.reasoning_content.is_empty() {
            self.think.enabled = true;
            self.reasoning_tokens += 1;
            self.reasoning(wire, &delta.reasoning_content, id.take())?;
        }
        let text = self.stop_filter.feed(&delta.content);
        self.text.push_str(&text);
        // Check all calls together at finish, before any tool delta can reach a client.
        self.content(wire, &text, id)
    }

    pub(super) fn inkling_message(
        &mut self,
        finished: Inkling2Finished,
        text: &str,
        reason: &str,
    ) -> Res<(Value, Vec<Value>, String)> {
        self.think.reasoning = finished.reasoning_content;
        self.think.enabled |= !self.think.reasoning.is_empty();
        let eos_seen = self.inkling.as_deref().is_some_and(Inkling2StreamParser::stopped);
        let calls = finished.malformed.is_empty().then_some(finished.tool_calls);
        self.native_calls_message("Inkling", calls, eos_seen, text, reason)
    }
}

pub(super) fn finish(
    parser: &mut Inkling2StreamParser,
    rest: &str,
    reason: &str,
) -> (String, String, Option<Inkling2Finished>) {
    let delta = parser.feed(rest);
    let end = parser.finish(reason);
    let reasoning = delta.reasoning_content + &end.tail_reasoning_content;
    let answer = delta.content + &end.tail_content;
    (reasoning, answer, Some(end))
}

//! Inkling marks the channel of each message. It has no single Qwen think-end token.
use super::{stop_strings, CompletionResponse, NativeCalls};
use crate::error::Res;
use crate::stop::StopSequences;
use crate::wire::Wire;
use crucible_chat::inkling2::{Inkling2StreamParser, END_MESSAGE, UNTERMINATED_CALL};

impl CompletionResponse {
    pub(super) fn inkling_token(&mut self, wire: &mut Wire, token: i64, raw: &str) -> Res<()> {
        let id = u32::try_from(token)
            .ok()
            .filter(|&id| !(self.request.ignore_eos && id == crucible_chat::inkling2::EOS_TOKEN_ID));
        let (reasoning, text) = self.inkling_feed(id, raw);
        let mut id = Some(token);
        if !reasoning.is_empty() {
            self.reasoning_tokens += 1;
            self.reasoning(wire, &reasoning, id.take())?;
        }
        // Check all calls together at finish, before any tool delta can reach a client.
        self.content(wire, &text, id)
    }

    /// The new reasoning and the new content that can go out now. One decoded piece can hold many blocks. Read them one
    /// at a time: a block after a stop string must not change the reply.
    pub(super) fn inkling_feed(&mut self, id: Option<u32>, raw: &str) -> (String, String) {
        let (mut reasoning, mut text) = (String::new(), String::new());
        let mut rest = raw;
        while !self.stopped() {
            let end = rest.find(END_MESSAGE).map_or(rest.len(), |at| at + END_MESSAGE.len());
            let (block, next) = rest.split_at(end);
            let parser = self.inkling.as_mut().expect("Inkling response");
            let delta = parser.feed_token(id.filter(|_| next.is_empty()), block);
            let (prose, later) = parser.split_at_group(&delta.content);
            // A stop string inside one run of the held prose cuts the reply for each group result, so the generation
            // can end now. Text of a failed group separates the runs.
            let (at, run) = parser.latest_run();
            if at != self.held_run {
                self.held_run = at;
                self.held_stop = StopSequences::new(&stop_strings(&self.request));
                self.held_prose.push(String::new());
            }
            self.held_stop.feed(&run[run.len().saturating_sub(later.len())..]);
            self.held_prose.last_mut().expect("one run or more").push_str(later);
            reasoning.push_str(&delta.reasoning_content);
            text.push_str(&self.stop_filter.feed(prose));
            if next.is_empty() {
                break;
            }
            rest = next;
        }
        self.think.enabled |= !reasoning.is_empty();
        self.think.reasoning.push_str(&reasoning);
        self.text.push_str(&text);
        (reasoning, text)
    }
}

/// The end of the output: the last reasoning and content that the parser held, and the call group.
pub(super) fn finish(parser: &mut Inkling2StreamParser, reason: &str) -> (String, String, NativeCalls) {
    let end = parser.finish(reason);
    let (answer, later) = parser.split_at_group(&end.tail_content);
    let calls = match end.malformed.first() {
        None => Ok(end.tool_calls),
        Some(fault) if fault == UNTERMINATED_CALL => Err("incomplete_call"),
        Some(_) => Err("invalid_json"),
    };
    let eos_seen = parser.stopped();
    let native = NativeCalls { calls, held: end.group_text, plain: vec![later.to_string()], eos_seen };
    (end.tail_reasoning_content, answer.to_string(), native)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_chat::inkling2::{CONTENT_TEXT, CONTENT_THINKING, EOS_TOKEN, MESSAGE_MODEL};
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn channel_boundaries_survive_delayed_decode(
            thought in "[ab水]{0,12}",
            answer in "[xy🍏]{0,12}",
            end in any::<bool>(),
            cut in any::<usize>(),
        ) {
            let eos = if end { EOS_TOKEN } else { "" };
            let text = format!(
                "{MESSAGE_MODEL}{CONTENT_THINKING}{thought}{END_MESSAGE}{MESSAGE_MODEL}{CONTENT_TEXT}{answer}{eos}"
            );
            let at = text.floor_char_boundary(cut % (text.len() + 1));
            let mut parser = Inkling2StreamParser::default();
            let delta = parser.feed(&text[..at]);
            let rest = parser.feed(&text[at..]);
            let (r, a, finished) = finish(&mut parser, "length");
            prop_assert_eq!(delta.reasoning_content + &rest.reasoning_content + &r, thought);
            prop_assert_eq!(delta.content + &rest.content + &a, answer);
            prop_assert_eq!(finished.eos_seen, end);
        }
    }
}

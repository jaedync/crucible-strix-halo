//! Inkling marks the channel of each message. It has no single Qwen think-end token.
use super::{stop_strings, CompletionResponse, NativeCalls};
use crate::error::Res;
use crate::stop::StopSequences;
use crate::wire::Wire;
use crucible_chat::inkling2::{Inkling2StreamParser, UNTERMINATED_CALL};

impl CompletionResponse {
    pub(super) fn inkling_token(&mut self, wire: &mut Wire, token: i64, raw: &str) -> Res<()> {
        let parser = self.inkling.as_mut().expect("Inkling response");
        let delta = parser.feed_token(u32::try_from(token).ok(), raw);
        let mut id = Some(token);
        if !delta.reasoning_content.is_empty() {
            self.think.enabled = true;
            self.think.reasoning.push_str(&delta.reasoning_content);
            self.reasoning_tokens += 1;
            self.reasoning(wire, &delta.reasoning_content, id.take())?;
        }
        let parser = self.inkling.as_ref().expect("Inkling response");
        let (prose, later) = parser.split_at_group(&delta.content);
        // A stop string inside one run of this prose cuts the reply for each group result, so the generation can end
        // now. Text of a failed group separates the runs.
        let (at, run) = parser.latest_run();
        if at != self.held_run {
            self.held_run = at;
            self.held_stop = StopSequences::new(&stop_strings(&self.request));
        }
        self.held_stop.feed(&run[run.len().saturating_sub(later.len())..]);
        self.held_prose.push_str(later);
        let text = self.stop_filter.feed(prose);
        self.text.push_str(&text);
        // Check all calls together at finish, before any tool delta can reach a client.
        self.content(wire, &text, id)
    }
}

pub(super) fn finish(
    parser: &mut Inkling2StreamParser,
    rest: &str,
    reason: &str,
) -> (String, String, NativeCalls) {
    let delta = parser.feed(rest);
    let end = parser.finish(reason);
    let reasoning = delta.reasoning_content + &end.tail_reasoning_content;
    let answer = delta.content + &end.tail_content;
    let (answer, later) = parser.split_at_group(&answer);
    let calls = match end.malformed.first() {
        None => Ok(end.tool_calls),
        Some(fault) if fault == UNTERMINATED_CALL => Err("incomplete_call"),
        Some(_) => Err("invalid_json"),
    };
    let eos_seen = parser.stopped();
    // Text can follow a call here, so a group that the token limit cuts is not the end of the content. It stays out.
    let held = if reason == "length" && !eos_seen { String::new() } else { end.group_text };
    (reasoning, answer.to_string(), NativeCalls { calls, held, plain: later.to_string(), eos_seen })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_chat::inkling2::{CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE, EOS_TOKEN, MESSAGE_MODEL};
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
            let (r, a, finished) = finish(&mut parser, &text[at..], "length");
            prop_assert_eq!(delta.reasoning_content + &r, thought);
            prop_assert_eq!(delta.content + &a, answer);
            prop_assert_eq!(finished.eos_seen, end);
        }
    }
}

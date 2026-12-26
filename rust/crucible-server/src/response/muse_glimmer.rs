//! Muse-Glimmer-1.5 channel and ATEM XML tool-call stream adapter for CompletionResponse.
use super::{stop_strings, CompletionResponse, NativeCalls};
use crate::error::Res;
use crate::stop::StopSequences;
use crate::wire::Wire;
use crucible_chat::muse_glimmer::{MuseGlimmerStreamParser, EOM_TOKEN, UNTERMINATED_CALL};

impl CompletionResponse {
    pub(super) fn muse_glimmer_token(&mut self, wire: &mut Wire, token: i64, raw: &str) -> Res<()> {
        let id = u32::try_from(token)
            .ok()
            .filter(|&id| !(self.request.ignore_eos && crucible_chat::muse_glimmer::STOP_TOKEN_IDS.contains(&id)));
        let (reasoning, text) = self.muse_glimmer_feed(id, raw);
        let mut id = Some(token);
        if !reasoning.is_empty() {
            self.reasoning_tokens += 1;
            self.reasoning(wire, &reasoning, id.take())?;
        }
        self.content(wire, &text, id)
    }

    pub(super) fn muse_glimmer_feed(&mut self, id: Option<u32>, raw: &str) -> (String, String) {
        let (mut reasoning, mut text) = (String::new(), String::new());
        let mut rest = raw;
        while !self.stopped() {
            let end = rest.find(EOM_TOKEN).map_or(rest.len(), |at| at + EOM_TOKEN.len());
            let (block, next) = rest.split_at(end);
            let parser = self.muse_glimmer.as_mut().expect("Muse-Glimmer response");
            let delta = parser.feed_token(id.filter(|_| next.is_empty()), block);
            let (prose, later) = parser.split_at_group(&delta.content);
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

pub(super) fn finish(parser: &mut MuseGlimmerStreamParser, reason: &str) -> (String, String, NativeCalls) {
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

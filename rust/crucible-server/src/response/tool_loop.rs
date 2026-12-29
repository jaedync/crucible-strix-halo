//! What the tool loop guard (crate::tool_loop) needs from a reply: the open call that the client cannot see, and the
//! reason code of a call that the guard ended.
use super::{CompletionResponse, Flavor};
use crate::tool_loop::HeldCall;

/// The usage and the log line name a looped call with this code.
pub(crate) const TOOL_CALL_LOOP: &str = "tool_call_loop";

impl CompletionResponse {
    /// The open tool call, when no part of it can go out now. A thought, answer text and an argument that goes out as it
    /// comes give None or a new value for each token, so the guard never counts them.
    pub(crate) fn held_call(&self) -> Option<HeldCall> {
        if self.stopped() {
            return None;
        }
        let call = if let Some(parser) = &self.nemochonk {
            parser.held_call()
        } else if self.thinking() {
            return None;
        } else if let Some(parser) = &self.inkling {
            parser.held_call()
        } else if let Some(parser) = &self.muse_glimmer {
            parser.held_call()
        } else {
            self.tools.as_ref().and_then(|tools| tools.held_call())
        };
        call.map(|call| (call, self.call_parts))
    }

    /// The end tags of a call for a reader that holds several calls as one. The other readers number their calls.
    fn call_ends(&self) -> &'static [&'static str] {
        if self.nemochonk.is_some() || self.inkling.is_some() {
            return &[];
        }
        if self.muse_glimmer.is_some() {
            return &["</atem:invoke>"];
        }
        let Some(tools) = &self.tools else { return &[] };
        match tools.flavor {
            Flavor::DeepseekV41 => &["invoke>"],
            Flavor::Hy4 => &["</tool_call:opensource>"],
            _ if tools.calls_text.is_none() => &[],
            Flavor::Checkpoint => &["</tool_call>", "</invoke>"],
            Flavor::Qwen4 | Flavor::Glm5Next => &["</tool_call>"],
        }
    }

    /// Count the end tag of a call in the raw text of one token (from the byte offset raw on).
    pub(super) fn mark_call_end(&mut self, raw: usize) {
        let ended = self.call_ends().iter().any(|tag| {
            let from = self.raw_text.floor_char_boundary((raw + 1).saturating_sub(tag.len()));
            self.raw_text[from..].contains(tag)
        });
        self.call_parts += usize::from(ended);
    }

    /// A looped reply fell back because of the loop, not because the call has no end. The loop cut it, unless a stop
    /// string in the held text comes first.
    pub(super) fn name_loop(&mut self, reason: &mut String) {
        if !self.looped || !self.fell_back() {
            return;
        }
        if !self.stop_filter.stopped {
            *reason = "length".into();
        }
        if self.native_invalid.is_some() {
            self.native_invalid = Some(TOOL_CALL_LOOP);
        } else if let Some(tools) = &mut self.tools {
            tools.invalid = Some(TOOL_CALL_LOOP.into());
        }
    }
}

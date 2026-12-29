//! What the content string of a returned reply does not show, for the next prompt with this reply.
use super::*;
use super::system_prompt::with_system_prompt;
use crucible_chat::reply_marks::reply_text;
use std::borrow::Cow;

#[cfg(test)]
mod tests;

/// A probe for a cache breakpoint adds the sentinel to a reply. The memory finds the reply without it.
pub(super) fn memory<T: Copy + PartialEq>() -> ReplyMemory<T> {
    ReplyMemory::new(BREAKPOINT_SENTINEL)
}

/// The optional calls of the NemoChonk tokenizer. v15 generates its own channel markers. History replays reasoning
/// verbatim in [THINK]...[/THINK], so a forced close re-encodes reasoning for next-turn replay via closed_think_ids.
pub(super) fn nemochonk_has(name: &str) -> bool {
    matches!(
        name,
        "render_prompt"
            | "closed_think_ids"
            | "think_close_ids"
            | "encode_images"
            | "cache_prefix_tokens"
            | "shared_prefix_tokens"
            | "cache_breakpoint_tokens"
            | "remember_output"
            | "think_end_id"
            | "tool_start_id"
            | "tool_end_id"
    )
}

/// Split on EOS so incomplete UTF-8 sequences flush identically to step() when ignore_eos keeps decoding.
pub(super) fn decode_nemochonk(tokenizer: &nemochonk::Tekken, ids: &[i64]) -> Res<String> {
    let mut out = String::new();
    let mut chunk = Vec::new();
    for &raw in ids {
        let Ok(id) = u32::try_from(raw) else { continue };
        if id == nemochonk::EOS {
            if !chunk.is_empty() {
                out.push_str(&tokenizer.decode(&chunk).map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?);
                chunk.clear();
            }
        } else {
            chunk.push(id);
        }
    }
    if !chunk.is_empty() {
        out.push_str(&tokenizer.decode(&chunk).map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?);
    }
    Ok(out)
}

impl NativeTokenizer {
    pub(super) fn nemochonk_prompt_segments(
        &self,
        replies: &ReplyMemory<u32>,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
    ) -> Res<Vec<nemochonk::Segment>> {
        self.nemochonk_prompt_segments_with(
            replies,
            request,
            add_generation_prompt,
            messages,
            self.system_prompt.as_deref(),
        )
    }

    pub(super) fn nemochonk_prompt_segments_with(
        &self,
        replies: &ReplyMemory<u32>,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Res<Vec<nemochonk::Segment>> {
        Self::nemochonk_segments(replies, request, add_generation_prompt, messages, system_prompt)
    }

    pub(super) fn nemochonk_segments(
        replies: &ReplyMemory<u32>,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Res<Vec<nemochonk::Segment>> {
        let replies = (request.cache_control != "bypass").then_some(replies);
        let tools = if request.tool_choice.as_str() == Some("none") { &[][..] } else { Self::tools_of(request) };
        let effort = request.effort_word.as_deref().or_else(|| {
            if !request.enable_thinking {
                Some("low")
            } else if request.reasoning_effort == "xhigh" {
                None
            } else {
                Some(request.reasoning_effort.as_str())
            }
        });
        let messages = with_system_prompt(messages.unwrap_or(&request.messages), system_prompt);
        let mut segments = nemochonk::prompt_with_replies(
            &messages,
            tools,
            effort,
            request.preserve_thinking.unwrap_or(true),
            replies,
        )
        .map_err(|e| map_chat_err(e, request))?;
        // Prefill an empty [THINK][/THINK] close pair when thinking is disabled so the model answers directly.
        if add_generation_prompt && !request.enable_thinking {
            nemochonk::append_empty_think(&mut segments);
        }
        Ok(segments)
    }

    /// The history as the model wrote it. Only Muse-Glimmer writes a reply as more than one message.
    pub(super) fn split_replies<'a>(&self, messages: &'a [Value], request: &Request) -> Cow<'a, [Value]> {
        match &self.kind {
            Kind::Hf { template, muse_replies, .. } if template.muse_glimmer && request.cache_control != "bypass" => {
                muse_glimmer::split_replies(messages, muse_replies)
            }
            _ => messages.into(),
        }
    }

    /// Remember what the content string of a reply does not show, for the next prompt with this reply.
    pub(super) fn remember_marks(&self, ids: &[u32], message: &Value, thinking_off_prefill: bool) {
        let Some(content) = reply_text(message).filter(|text| !text.is_empty()) else { return };
        match &self.kind {
            Kind::NemoChonk { tokenizer, replies } => {
                let mut marks = nemochonk::dropped_controls(ids, |run| tokenizer.decode(run).ok(), &content)
                    .unwrap_or_default();
                // Thinking-off prompts prefill [THINK][/THINK] into prompt_ids, which history omits for empty
                // reasoning. Remember that pair before the reply so next-turn history matches held KV (prefix
                // caching alone cuts off the last 2 prompt tokens).
                if thinking_off_prefill {
                    marks.insert(0, (0, nemochonk::END_THINK));
                    marks.insert(0, (0, nemochonk::THINK));
                }
                // A stop can leave the same visible reply as an earlier call. Without an exact match we cannot
                // distinguish the two histories, so invalidate any earlier control positions for this text.
                replies.remember(&content, marks);
            }
            Kind::Hf { tokenizer, template, muse_replies, .. } if template.muse_glimmer => {
                let marks = tokenizer.decode(ids, false).ok().and_then(|raw| muse_glimmer::reply_marks(&raw, &content));
                marks.into_iter().for_each(|marks| muse_replies.remember(&content, marks));
            }
            _ => {}
        }
    }
}

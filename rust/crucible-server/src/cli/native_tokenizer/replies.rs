//! What the content string of a returned reply does not show, for the next prompt with this reply.
use super::*;
use crucible_chat::reply_marks::{reply_text, Marks};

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

/// The v15 history has the end marker directly after the reasoning and the answer directly after the marker.
/// The encoder gives ordinary IDs only, so the sentence cannot hold a control.
pub(super) fn nemochonk_close_ids(encode: impl Fn(&str) -> crucible_chat::Result<Vec<u32>>) -> crucible_chat::Result<Vec<i64>> {
    crucible_chat::thinking::close_ids(encode, "[/THINK]", Some(nemochonk::END_THINK), "", "").map(to_i64)
}

/// Whether the held IDs are exactly one leading thought: `[THINK]` first, `[/THINK]` last, and no think control or
/// EOS in between. A thought that opens after answer text, or a second thought, keeps its raw sampled IDs, since
/// replacing them would erase already-streamed answer tokens (handler.rs keeps the longer continuation either way).
pub(super) fn is_single_leading_thought(ids: &[i64]) -> bool {
    let (think, end_think, eos) =
        (i64::from(nemochonk::THINK), i64::from(nemochonk::END_THINK), i64::from(nemochonk::EOS));
    ids.len() >= 2
        && ids.first() == Some(&think)
        && ids.last() == Some(&end_think)
        && ids[1..ids.len() - 1].iter().all(|&id| id != think && id != end_think && id != eos)
}

/// The marks to remember for a NemoChonk reply: the dropped call controls, plus the prefilled `[THINK][/THINK]`
/// pair when the prompt prefilled it. A reply that already carries a thought (in its IDs or its reasoning), or
/// whose IDs do not decode to the content, gets empty marks, which also clears any earlier marks for the text.
pub(super) fn nemo_remember_marks(
    dropped: Option<Marks<u32>>,
    ids: &[u32],
    has_reasoning: bool,
    thinking_off_prefill: bool,
) -> Marks<u32> {
    let Some(mut marks) = dropped else { return Marks::new() };
    if thinking_off_prefill {
        let thought = ids.contains(&nemochonk::THINK) || ids.contains(&nemochonk::END_THINK);
        if thought || has_reasoning {
            return Marks::new();
        }
        marks.insert(0, (0, nemochonk::END_THINK));
        marks.insert(0, (0, nemochonk::THINK));
    }
    marks
}

impl NativeTokenizer {
    pub(super) fn nemochonk_prompt_segments(
        &self,
        replies: &ReplyMemory<u32>,
        request: &Request,
        add_generation_prompt: bool,
        probe: Option<&ProbeChat<'_>>,
    ) -> Res<Vec<nemochonk::Segment>> {
        self.nemochonk_prompt_segments_with(
            replies,
            request,
            add_generation_prompt,
            probe,
            self.system_prompt.as_deref(),
        )
    }

    pub(super) fn nemochonk_prompt_segments_with(
        &self,
        replies: &ReplyMemory<u32>,
        request: &Request,
        add_generation_prompt: bool,
        probe: Option<&ProbeChat<'_>>,
        system_prompt: Option<&str>,
    ) -> Res<Vec<nemochonk::Segment>> {
        Self::nemochonk_segments(replies, request, add_generation_prompt, probe, system_prompt)
    }

    pub(super) fn nemochonk_segments(
        replies: &ReplyMemory<u32>,
        request: &Request,
        add_generation_prompt: bool,
        probe: Option<&ProbeChat<'_>>,
        system_prompt: Option<&str>,
    ) -> Res<Vec<nemochonk::Segment>> {
        let replies = (request.cache_control != "bypass").then_some(replies);
        let tools = advertised_tools(request, probe);
        let effort = request.effort_word.as_deref().or_else(|| {
            if !request.enable_thinking {
                Some("low")
            } else if request.reasoning_effort == "xhigh" {
                None
            } else {
                Some(request.reasoning_effort.as_str())
            }
        });
        let messages = chat_messages(request, probe, system_prompt);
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
    pub(super) fn split_replies<'a>(
        &self,
        messages: Vec<Cow<'a, Value>>,
        request: &Request,
    ) -> Vec<Cow<'a, Value>> {
        match &self.kind {
            Kind::Hf { template, muse_replies, .. } if template.muse_glimmer && request.cache_control != "bypass" => {
                let split = |message: Cow<'a, Value>| match muse_glimmer::split_reply(&message, muse_replies) {
                    Some(parts) => parts.into_iter().map(Cow::Owned).collect(),
                    None => vec![message],
                };
                messages.into_iter().flat_map(split).collect()
            }
            _ => messages,
        }
    }

    /// The canonical `[THINK]...[/THINK]` encoding of a forced-close thought for next-turn replay, but only when
    /// the held IDs are exactly one leading thought (see `is_single_leading_thought`).
    pub(super) fn nemochonk_closed_think_ids(&self, reasoning: &str, ids: &[i64]) -> Res<Option<Vec<i64>>> {
        let Kind::NemoChonk { tokenizer, .. } = &self.kind else { return Ok(None) };
        // prompt.rs emits no think block for empty reasoning, so leave held tokens unchanged.
        if reasoning.is_empty() || !is_single_leading_thought(ids) {
            return Ok(None);
        }
        // prompt.rs replays reasoning_content verbatim (no strip) as Control(THINK), Text(reasoning),
        // Control(END_THINK). With thinking enabled prompt_ids ends before THINK because the model samples THINK
        // itself, so the held tail after prompt_ids is this whole block (same encoding as PieceCache::encode_nemochonk).
        let segments = [
            nemochonk::Segment::Control(nemochonk::THINK),
            nemochonk::Segment::Text(reasoning.to_string()),
            nemochonk::Segment::Control(nemochonk::END_THINK),
        ];
        let out = tokenizer
            .encode_chat(&segments)
            .map(to_i64)
            .map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?;
        Ok(Some(out))
    }

    /// Remember what the content string of a reply does not show, for the next prompt with this reply.
    pub(super) fn remember_marks(&self, ids: &[u32], message: &Value, thinking_off_prefill: bool) {
        let Some(content) = reply_text(message).filter(|text| !text.is_empty()) else { return };
        match &self.kind {
            Kind::NemoChonk { tokenizer, replies } => {
                let has_reasoning = message
                    .get("reasoning_content")
                    .or_else(|| message.get("reasoning"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
                let dropped = nemochonk::dropped_controls(ids, |run| tokenizer.decode(run).ok(), &content);
                // Thinking-off prompts prefill [THINK][/THINK] into prompt_ids, which history omits for empty
                // reasoning. Remember that pair before the reply so next-turn history matches held KV (prefix
                // caching alone cuts off the last 2 prompt tokens), but never duplicate a thought the reply has.
                // A stop can leave the same visible reply as an earlier call. Without an exact match we cannot
                // distinguish the two histories, so invalidate any earlier control positions for this text.
                replies.remember(&content, nemo_remember_marks(dropped, ids, has_reasoning, thinking_off_prefill));
            }
            Kind::Hf { tokenizer, template, muse_replies, .. } if template.muse_glimmer => {
                let marks = tokenizer.decode(ids, false).ok().and_then(|raw| muse_glimmer::reply_marks(&raw, &content));
                marks.into_iter().for_each(|marks| muse_replies.remember(&content, marks));
            }
            _ => {}
        }
    }
}

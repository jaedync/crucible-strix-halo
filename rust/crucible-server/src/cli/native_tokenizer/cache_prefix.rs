//! cache_prefix_tokens: the part of a prompt that the next turn of its chat starts with.
use super::{to_i64, Kind, NativeTokenizer};
use crate::error::{Fail, Res};
use crate::request::Request;
use crate::vision::expand_pads;
use crucible_chat::content::restored_len;
use crucible_chat::qwen4::Qwen4ChatEncoder;
use crucible_chat::{deepseekv41, Value};

impl NativeTokenizer {
    /// The tokens of ids that the chat without a generation prompt also has. ids: the encoded prompt of request.
    pub(super) fn history_tokens(&self, request: &Request, ids: &[i64]) -> Res<i64> {
        if let Some(count) = self.before_generation_prompt(request, ids) {
            return Ok(count);
        }
        // The prompt already fits. A different history suffix or a busy tokenizer can only cost a cache hit.
        let mut prefix = match self.hf_history(request, ids) {
            Err(Fail::Api(e)) if matches!(e.status, 413 | 503) => return Ok(0),
            Err(e) => return Err(e),
            Ok(History::Tokens(count)) => return Ok(count),
            Ok(History::Ids(prefix)) => prefix,
        };
        if !request.images.is_empty() {
            prefix = expand_pads(&prefix, &request.images, &self.vision)?.0;
        }
        if ids.starts_with(&prefix) {
            return Ok(prefix.len() as i64);
        }
        // Some templates add an EOS only to non-generating history. Keep the complete
        // preceding turn, but never guess a cut inside a tag or a multibyte character.
        if let Some((last, history)) = prefix.split_last() {
            if self.stop_ids.contains(last) && ids.starts_with(history) {
                return Ok(history.len() as i64);
            }
        }
        match crate::traits::Tokenizer::shared_prefix_tokens(self, request, ids)? {
            Value::Int(count) => Ok(count),
            _ => Ok(0),
        }
    }

    /// Qwen4 and DeepSeek-V4.1 append a generation prompt that is encoded apart from the chat, so the chat needs no
    /// second rendering. None: ids do not end with it.
    pub(super) fn before_generation_prompt(&self, request: &Request, ids: &[i64]) -> Option<i64> {
        // With random merges, a second encoding of the chat rarely has the IDs of the first one.
        if !self.is_deterministic_tokenizer() {
            return None;
        }
        let suffixes = &self.token_ids.generation;
        let suffix = match &self.kind {
            // Qwen4's effort word changes the system line. Only thinking on or off changes the suffix.
            Kind::Qwen4 { segment, encoder } => suffixes[usize::from(request.enable_thinking)].get_or_init(|| {
                let segments = Qwen4ChatEncoder::generation_segments(Self::qwen4_effort(request));
                encoder.to_tokens(segment, &segments).ok().map(to_i64)
            }),
            Kind::DeepseekV41 { tokenizer } => {
                let thinking = request.enable_thinking && request.in_thinking != Some(false);
                suffixes[usize::from(thinking)].get_or_init(|| {
                    let ids = tokenizer.tokenize_segment(deepseekv41::generation_prefix(thinking), true).ok()?;
                    // Plain text could merge with the text before it. A control token never does.
                    ids.iter().all(|&id| tokenizer.id_to_control(id).is_some()).then(|| to_i64(ids))
                })
            }
            _ => return None,
        };
        ids.strip_suffix(suffix.as_deref()?).map(|history| history.len() as i64)
    }

    /// The chat of request without the generation prompt. A reply that another request records after the encoding of
    /// ids can change the rendering: a count from ids is then the count from before that reply.
    fn hf_history(&self, request: &Request, ids: &[i64]) -> Res<History> {
        let Kind::Hf { content: Some(content), .. } = &self.kind else {
            return self.encode_chat_ids(request, false, None).map(History::Ids);
        };
        // The piece cache already has the IDs of the prompt, so a lookup is cheaper than another rendering.
        if self.chat_cache(request).is_some() || !self.is_deterministic_tokenizer() {
            return self.encode_chat_ids(request, false, None).map(History::Ids);
        }
        let (history, restore) = self.render_prompt_parts(request, false, None)?;
        if let Ok((prompt, prompt_restore)) = self.render_prompt_parts(request, true, None) {
            let suffix = prompt.strip_prefix(history.as_str()).filter(|_| prompt_restore == restore);
            if let Some(suffix) = suffix.filter(|suffix| content.splits_between(&history, suffix)) {
                // An image that ends in the generation prompt is not complete in the history.
                let vision = [self.vision.start, self.vision.pad, self.vision.end];
                let _permit = self.admit_encoding(restored_len(suffix, &restore))?;
                let suffix = self.encode_pieces(suffix, &restore, None).ok();
                let suffix =
                    suffix.filter(|ids| request.images.is_empty() || !ids.iter().any(|id| vision.contains(id)));
                if let Some(history) = suffix.and_then(|suffix| ids.strip_suffix(suffix.as_slice())) {
                    return Ok(History::Tokens(history.len() as i64));
                }
            }
        }
        let _permit = self.admit_encoding(restored_len(&history, &restore))?;
        self.encode_pieces(&history, &restore, None).map(History::Ids).map_err(|_| super::tokenize_err(request))
    }
}

enum History {
    /// The IDs of the chat, before the image pads expand.
    Ids(Vec<i64>),
    /// The count of the leading tokens of the prompt.
    Tokens(i64),
}

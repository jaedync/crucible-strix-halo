//! Native tokenizer for `crucible-server serve`: ports `server/tokenization.py ModelTokenizer` over `crucible-chat`
//! (`SegmentTokenizer` + `Qwen4ChatEncoder` for Qwen4, `ChatTemplate` + `ContentEncoder` + HF `Tokenizer` for
//! Flash-Next), checking `has_surrogate` before tokenization and expanding image pads with `crate::vision::expand_pads`.
mod breakpoints;
mod head;
mod system_prompt;
pub(super) mod pieces;
mod replies;
use breakpoints::{
    first_later_result, probe_worker_count, run_parallel_tasks, splice_breakpoint_in_place,
    splice_sentinel_at_start, ProbePieceMemo, BREAKPOINT_SENTINEL,
};
use super::mtp_fetch::MAX_TOKENIZER_JSON_BYTES;
use super::native::NativeObj;
use super::startup::{Call, Raised, A, R};
use crate::error::{ApiError, Fail, Res};
use crate::request::{CacheBreakpoint, Request, MAX_CACHE_BREAKPOINTS};
use crate::sched::prefix_marks::PrefixMarks;
use crate::traits::{RenderedPrompt, StreamState, Tokenizer};
use crate::vision::{expand_pads, VisionFamily, VisionLayout, DEEPSEEKV41_VISION, NEMOCHONK_VISION, QWEN_VISION};
use crucible_chat::content::{ContentEncoder, Restore};
use crucible_chat::reply_marks::ReplyMemory;
use crucible_chat::{inkling2, muse_glimmer, nemochonk};
use crucible_chat::qwen4::{prepare_chat_inputs, template_effort, EncodeOptions, Qwen4ChatEncoder, Segment};
use crucible_chat::surrogates::has_surrogate;
use crucible_chat::template::{model_family, ChatTemplate, RenderOptions};
use crucible_chat::tokenizer::{Backend as SegBackend, SegmentTokenizer};
use crucible_chat::tokenizers::Tokenizer as HfTokenizer;
use crucible_chat::{Dict, Value};
use pieces::PieceCache;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

const SHARED_SENTINEL: &str = "\u{2063}crucible-shared-prefix\u{2063}";
const BREAKPOINT_TOOL_NAME: &str = "__crucible_bp_sentinel__";
const PREFILL_CHECKPOINT_GRID: usize = 64;
const FLASH_STOP_IDS: [i64; 2] = [248046, 248044];
const QWEN4_STOP_IDS: [i64; 2] = [248046, 248044];
const HY4_STOP_IDS: [i64; 1] = [120025];
const GLM5NEXT_STOP_IDS: [i64; 3] = [154820, 154827, 154829];
const QWEN4_THINK_CLOSE_ID: i64 = 248069;
const QWEN4_IM_START: &str = "<|im_start|>";
const HY4_TURN_START: &str = "<\u{ff5c}hy_start:opensource\u{ff5c}>";
const GLM5NEXT_TURN_START: &str = "<|user|>";
const THINK_END_TAG: &str = "</think>";
const HY4_THINK_END_TAG: &str = "</think:opensource>";

const FLASH_REQUIRED: [(&str, u32); 4] =
    [("<|im_end|>", 248046), ("<|endoftext|>", 248044), ("<tool_call>", 248058), ("</tool_call>", 248059)];

const HY4_REQUIRED: [(&str, u32); 13] = [
    ("<\u{ff5c}hy_start:opensource\u{ff5c}>", 120000),
    ("<\u{ff5c}hy_middle:opensource\u{ff5c}>", 120001),
    ("<\u{ff5c}hy_end:opensource\u{ff5c}>", 120025),
    ("<think:opensource>", 120029),
    ("</think:opensource>", 120030),
    ("<tool_call:opensource>", 120033),
    ("</tool_call:opensource>", 120034),
    ("<tool_calls:opensource>", 120035),
    ("</tool_calls:opensource>", 120036),
    ("<arg_key:opensource>", 120040),
    ("</arg_key:opensource>", 120041),
    ("<arg_value:opensource>", 120042),
    ("</arg_value:opensource>", 120043),
];

const GLM5NEXT_REQUIRED: [(&str, u32); 5] = [
    (crucible_chat::glm5next::ENDOFTEXT_TOKEN, crucible_chat::glm5next::PAD_TOKEN_ID),
    (crucible_chat::glm5next::USER_TOKEN, 154_827),
    (crucible_chat::glm5next::OBSERVATION_TOKEN, 154_829),
    (crucible_chat::glm5next::BEGIN_OF_IMAGE, crucible_chat::glm5next::IMAGE_START_TOKEN_ID),
    (crucible_chat::glm5next::END_OF_IMAGE, crucible_chat::glm5next::IMAGE_END_TOKEN_ID),
];

enum Kind {
    NemoChonk { tokenizer: Box<nemochonk::Tekken>, replies: ReplyMemory<u32> },
    Qwen4 {
        segment: Box<SegmentTokenizer>,
        encoder: Qwen4ChatEncoder,
    },
    DeepseekV41 {
        tokenizer: Box<crucible_chat::deepseekv41::DeepseekV41Tokenizer>,
    },
    Hf {
        tokenizer: Box<HfTokenizer>,
        template: Box<ChatTemplate>,
        content: Option<Box<ContentEncoder>>,
        plain_fallback: OnceLock<Box<HfTokenizer>>,
        tokenizer_json: String,
        muse_replies: ReplyMemory<muse_glimmer::Recipient>,
    },
}

struct HfStream {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl HfStream {
    fn new() -> HfStream {
        HfStream { ids: Vec::new(), prefix: String::new(), prefix_index: 0 }
    }

    /// Incremental UTF-8 safe decoding via `tokenizers::tokenizer::step_decode_stream` (skip_special_tokens = false).
    fn step(&mut self, tokenizer: &HfTokenizer, id: u32) -> String {
        match crucible_chat::tokenizers::tokenizer::step_decode_stream(
            tokenizer,
            vec![id],
            false,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        ) {
            Ok(Some(text)) => text,
            Ok(None) | Err(_) => String::new(),
        }
    }
}

mod byte_stream;

enum DecodeState {
    Hf(HfStream),
    ByteLevel(byte_stream::ByteStream),
    TiktokenBytes(Vec<u8>),
}

impl crucible_chat::content::EncodingCache for PieceCache {
    fn lookup(&self, text: &str, special: bool) -> Option<Arc<[u32]>> {
        self.get(text, special)
    }

    fn remember(&self, text: &str, special: bool, ids: &[u32]) {
        self.insert(text, special, ids);
    }
}

pub struct NativeTokenizer {
    kind: Kind,
    qwen4: bool,
    hy4_plugin: Option<&'static str>,
    glm5next: bool,
    deepseekv41: bool,
    stop_ids: Vec<i64>,
    think_end_id: Option<i64>,
    tool_ids: [Option<i64>; 2],
    tool_seqs: [Option<Vec<i64>>; 2],
    turn_start: &'static str,
    vision: VisionFamily,
    think_close: OnceLock<Result<Vec<i64>, String>>,
    end_of_turn_cache: Mutex<HashMap<i64, Vec<i64>>>,
    prefix_marks_state: PrefixMarks,
    pieces: Option<PieceCache>,
    system_prompt: Option<String>,
}

fn segments_have_surrogate(segs: &[Segment]) -> bool {
    segs.iter().any(|s| has_surrogate(&s.text))
}

fn restore_has_surrogate(restore: &Restore) -> bool {
    restore.values().any(|v| has_surrogate(v))
}

fn tokenize_err(request: &Request) -> Fail {
    let param = if request.kind == "chat" { "messages" } else { "prompt" };
    ApiError::param("The prompt could not be tokenized.", param).into()
}

fn map_chat_err(err: crucible_chat::Error, request: &Request) -> Fail {
    match err {
        crucible_chat::Error::Value(msg) => ApiError::param(msg, "messages").into(),
        crucible_chat::Error::Template(msg) => ApiError::param(msg, "messages").into(),
        _ => tokenize_err(request),
    }
}

fn to_i64(ids: Vec<u32>) -> Vec<i64> {
    ids.into_iter().map(i64::from).collect()
}

fn to_u32(ids: &[i64]) -> Vec<u32> {
    ids.iter().filter_map(|&id| u32::try_from(id).ok()).collect()
}

/// Flush complete UTF-8 prefix from `buf`, leaving incomplete trailing multi-byte sequence buffered.
fn drain_utf8(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&buf[..valid]).unwrap_or(""));
                    buf.drain(..valid);
                }
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{fffd}');
                        buf.drain(..bad);
                    }
                    None => break, // incomplete trailing UTF-8 sequence
                }
            }
        }
    }
    out
}

impl NativeTokenizer {
    pub fn load(checkpoint: &Path, content_special_tokens: &str) -> Result<NativeTokenizer, Raised> {
        if content_special_tokens != "text" && content_special_tokens != "parse" {
            return Err(Raised::native("ValueError", "content_special_tokens must be text or parse."));
        }
        let family = model_family(checkpoint);
        if family == "nemochonk" {
            let tokenizer = nemochonk::Tekken::load(checkpoint).map_err(|e| Raised::native("ValueError", e.to_string()))?;
            return Ok(NativeTokenizer {
                kind: Kind::NemoChonk { tokenizer: Box::new(tokenizer), replies: replies::memory() },
                qwen4: false,
                hy4_plugin: None,
                glm5next: false,
                deepseekv41: false,
                stop_ids: vec![nemochonk::EOS.into()],
                think_end_id: Some(nemochonk::END_THINK.into()),
                tool_ids: [nemochonk::TOOL_CALLS, nemochonk::EOS].map(|id| Some(i64::from(id))),
                tool_seqs: [None, None],
                turn_start: "[INST]",
                vision: NEMOCHONK_VISION,
                think_close: OnceLock::new(),
                end_of_turn_cache: Mutex::new(HashMap::new()),
                prefix_marks_state: PrefixMarks::new(),
                pieces: None,
                system_prompt: None,
            });
        }
        if family == "qwen4" {
            let segment =
                SegmentTokenizer::load(checkpoint, true).map_err(|e| Raised::native("ValueError", e.to_string()))?;
            let tool_ids = ["<tool_call>", "</tool_call>"].map(|s| segment.control_id(s).map(i64::from));
            return Ok(NativeTokenizer {
                kind: Kind::Qwen4 { segment: Box::new(segment), encoder: Qwen4ChatEncoder::default() },
                tool_ids,
                tool_seqs: [None, None],
                qwen4: true,
                hy4_plugin: None,
                glm5next: false,
                deepseekv41: false,
                stop_ids: QWEN4_STOP_IDS.to_vec(),
                think_end_id: Some(QWEN4_THINK_CLOSE_ID),
                turn_start: QWEN4_IM_START,
                vision: QWEN_VISION,
                think_close: OnceLock::new(),
                end_of_turn_cache: Mutex::new(HashMap::new()),
                prefix_marks_state: PrefixMarks::new(),
                pieces: None,
                system_prompt: None,
            });
        }
        if family == "deepseekv41" {
            let tokenizer = crucible_chat::deepseekv41::DeepseekV41Tokenizer::load(checkpoint)
                .map_err(|e| Raised::native("ValueError", e.to_string()))?;
            let dsv_cfg = crate::cli::formats::deepseekv41_config(checkpoint).ok();
            let stop_ids = match &dsv_cfg {
                Some(cfg) if !cfg.eos_token_ids.is_empty() => cfg.eos_token_ids.clone(),
                _ => {
                    let ids = to_i64(tokenizer.stop_ids());
                    if ids.is_empty() { vec![1] } else { ids }
                }
            };
            let mut vision = dsv_cfg.as_ref().map(|c| c.vision_family()).unwrap_or(DEEPSEEKV41_VISION);
            if let Some(tok_img_id) = tokenizer.image_token_id() {
                let id = i64::from(tok_img_id);
                vision.start = id;
                vision.pad = id;
                vision.end = id;
            }
            let think_end_id = tokenizer.think_end_id().map(i64::from);
            // The bare DSML token also occurs inside arguments and closing tags. It is not a delimiter.
            // Strip the trailing `>` for multi-token BPE boundaries so both `>` and BPE-merged `>\n` (`>Ċ`)
            // trigger Phase::ToolCall entry and exit without colliding with `<｜DSML｜ invoke>` or `parameter>`.
            use crucible_chat::deepseekv41::{CALLS_CLOSE, CALLS_OPEN};
            let tool_ids = [CALLS_OPEN, CALLS_CLOSE].map(|s| tokenizer.control_id(s).map(i64::from));
            let tool_seqs = if tool_ids[0].is_none() && tool_ids[1].is_none() {
                let open_prefix = CALLS_OPEN.strip_suffix('>').unwrap_or(CALLS_OPEN);
                let close_prefix = CALLS_CLOSE.strip_suffix('>').unwrap_or(CALLS_CLOSE);
                let open = tokenizer
                    .tokenize_segment(open_prefix, true)
                    .ok()
                    .filter(|ids| (2..=16).contains(&ids.len()))
                    .map(to_i64);
                let close = tokenizer
                    .tokenize_segment(close_prefix, true)
                    .ok()
                    .filter(|ids| (2..=16).contains(&ids.len()))
                    .map(to_i64);
                match (open, close) {
                    (Some(a), Some(b)) if a != b => [Some(a), Some(b)],
                    _ => [None, None],
                }
            } else {
                [None, None]
            };
            return Ok(NativeTokenizer {
                kind: Kind::DeepseekV41 { tokenizer: Box::new(tokenizer) },
                tool_ids,
                tool_seqs,
                qwen4: false,
                hy4_plugin: None,
                glm5next: false,
                deepseekv41: true,
                stop_ids,
                think_end_id,
                turn_start: crucible_chat::deepseekv41::USER,
                vision,
                think_close: OnceLock::new(),
                end_of_turn_cache: Mutex::new(HashMap::new()),
                prefix_marks_state: PrefixMarks::new(),
                pieces: None,
                system_prompt: None,
            });
        }
        let path = checkpoint.join("tokenizer.json");
        let tokenizer_json = crucible_chat::fs_bounded::read_regular_utf8_bounded(&path, MAX_TOKENIZER_JSON_BYTES)
            .map_err(|e| Raised::native("FileNotFoundError", format!("{}: {e}", path.display())))?;
        let tokenizer: HfTokenizer =
            tokenizer_json.parse().map_err(|e| Raised::native("ValueError", format!("tokenizer.json: {e}")))?;
        let template = ChatTemplate::load(checkpoint).map_err(|e| Raised::native("ValueError", e.to_string()))?;
        let inkling = family == "inkling2";
        let muse = family == "muse_glimmer";
        let hy4 = family == "hy4";
        let glm5next = family == "glm5next";
        let stop_ids = if inkling {
            inkling2::STOP_TOKEN_IDS.map(i64::from).to_vec()
        } else if muse {
            muse_glimmer::STOP_TOKEN_IDS.map(i64::from).to_vec()
        } else if hy4 {
            HY4_STOP_IDS.to_vec()
        } else if glm5next {
            GLM5NEXT_STOP_IDS.to_vec()
        } else {
            FLASH_STOP_IDS.to_vec()
        };
        let (think_end_tag, tool_tags) = if inkling {
            (inkling2::END_MESSAGE, [inkling2::CONTENT_INVOKE_TOOL_JSON, inkling2::END_MESSAGE])
        } else if muse {
            (muse_glimmer::EOM_TOKEN, [muse_glimmer::MESSAGE_TOKEN, muse_glimmer::EOM_TOKEN])
        } else if hy4 {
            (HY4_THINK_END_TAG, ["<tool_calls:opensource>", "</tool_calls:opensource>"])
        } else {
            (THINK_END_TAG, ["<tool_call>", "</tool_call>"])
        };
        let think_end_id = tokenizer.token_to_id(think_end_tag).map(i64::from);
        let tool_ids = tool_tags.map(|tag| {
            let id = tokenizer.token_to_id(tag)?;
            (tokenizer.encode(tag, false).ok()?.get_ids() == [id]).then_some(i64::from(id))
        });
        let content = if content_special_tokens == "text" {
            Some(Box::new(
                ContentEncoder::new(&tokenizer_json, &to_u32(&stop_ids))
                    .map_err(|e| Raised::native("ValueError", e.to_string()))?,
            ))
        } else {
            None
        };
        let required: &[(&str, u32)] = if inkling {
            &inkling2::SPECIAL_IDS
        } else if muse {
            &muse_glimmer::SPECIAL_IDS
        } else if hy4 {
            &HY4_REQUIRED
        } else if glm5next {
            &GLM5NEXT_REQUIRED
        } else {
            &FLASH_REQUIRED
        };
        for &(token, expected) in required {
            if tokenizer.token_to_id(token) != Some(expected) {
                return Err(Raised::native(
                    "ValueError",
                    format!("The checkpoint has an unexpected special-token ID for {token}."),
                ));
            }
        }
        if glm5next && tokenizer.id_to_token(crucible_chat::glm5next::IMAGE_TOKEN_ID).is_none() {
            return Err(Raised::native(
                "ValueError",
                format!(
                    "The checkpoint tokenizer is missing image token ID {}.",
                    crucible_chat::glm5next::IMAGE_TOKEN_ID
                ),
            ));
        }
        Ok(NativeTokenizer {
            kind: Kind::Hf {
                tokenizer: Box::new(tokenizer),
                template: Box::new(template),
                content,
                plain_fallback: OnceLock::new(),
                tokenizer_json,
                muse_replies: replies::memory(),
            },
            qwen4: false,
            hy4_plugin: hy4.then(|| super::family::detect_family(checkpoint).caps().plugin_name),
            glm5next,
            deepseekv41: false,
            stop_ids,
            think_end_id,
            tool_ids,
            tool_seqs: [None, None],
            turn_start: if inkling {
                inkling2::MESSAGE_USER
            } else if muse {
                "<|start|>user<|message|>"
            } else if hy4 {
                HY4_TURN_START
            } else if glm5next {
                GLM5NEXT_TURN_START
            } else {
                QWEN4_IM_START
            },
            vision: super::family::VisionTemplate::from_name(family).vision_family(),
            think_close: OnceLock::new(),
            end_of_turn_cache: Mutex::new(HashMap::new()),
            prefix_marks_state: PrefixMarks::new(),
            pieces: None,
            system_prompt: None,
        })
    }

    fn is_deterministic_tokenizer(&self) -> bool {
        use crucible_chat::tokenizers::ModelWrapper;
        // Never memoize a tokenizer that samples its merges.
        self.hf_tokenizer().is_none_or(
            |tok| matches!(tok.get_model(), ModelWrapper::BPE(bpe) if bpe.dropout.unwrap_or_default() == 0.0),
        )
    }

    fn enable_piece_cache(&mut self) {
        let deterministic = self.is_deterministic_tokenizer();
        // A content encoder splits the rendered text at the control tokens and encodes each piece on its own.
        let split = matches!(&self.kind, Kind::Hf { content: Some(_), .. } | Kind::NemoChonk { .. });
        self.pieces = (deterministic && (self.qwen4 || self.deepseekv41 || split)).then(PieceCache::default);
    }

    fn chat_cache(&self, request: &Request) -> Option<&PieceCache> {
        self.pieces.as_ref().filter(|_| request.cache_control == "auto" && request.images.is_empty())
    }

    fn qwen4_ids(&self, request: &Request, segs: &[Segment]) -> crucible_chat::Result<Vec<i64>> {
        let Kind::Qwen4 { segment, encoder } = &self.kind else { unreachable!() };
        let Some(cache) = self.chat_cache(request) else {
            return encoder.to_tokens(segment, segs).map(to_i64);
        };
        let mut ids = Vec::new();
        for s in segs {
            if let Some(hit) = cache.get(&s.text, s.allow_special) {
                ids.extend(hit.iter().copied().map(i64::from));
            } else {
                let piece = segment.tokenize_segment(&s.text, s.allow_special)?;
                cache.insert(&s.text, s.allow_special, &piece);
                ids.extend(piece.into_iter().map(i64::from));
            }
        }
        Ok(ids)
    }

    fn tools_of(request: &Request) -> &[Value] {
        request.render_tools.as_deref().unwrap_or(&request.tools)
    }

    fn qwen4_segments(
        &self,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
    ) -> Res<Vec<Segment>> {
        self.qwen4_segments_with(request, add_generation_prompt, messages, self.system_prompt.as_deref())
    }

    fn qwen4_segments_with(
        &self,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Res<Vec<Segment>> {
        let Kind::Qwen4 { encoder, .. } = &self.kind else {
            return Err(Fail::unexpected("RuntimeError", "not a qwen4 tokenizer"));
        };
        let msgs = system_prompt::with_system_prompt(messages.unwrap_or(&request.messages), system_prompt);
        let tools = Value::List(Self::tools_of(request).to_vec());
        let (prepared, available) =
            prepare_chat_inputs(&msgs, &tools, &request.tool_choice).map_err(|e| map_chat_err(e, request))?;
        let effort_word = request.effort_word.as_deref().map(Value::str).unwrap_or(Value::Null);
        let effort = template_effort(
            &Value::Bool(request.enable_thinking),
            &effort_word,
            &Value::str(&request.reasoning_effort),
        );
        let opts = EncodeOptions {
            add_generation_prompt,
            reasoning_effort: Value::str(effort),
            preserve_thinking: request.preserve_thinking.map(Value::Bool).unwrap_or(Value::Null),
            ..EncodeOptions::default()
        };
        encoder.encode(&prepared, &available, &opts).map_err(|e| map_chat_err(e, request))
    }

    fn deepseekv41_segments(
        &self,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
    ) -> Res<Vec<crucible_chat::deepseekv41::Segment>> {
        self.deepseekv41_segments_with(request, add_generation_prompt, messages, self.system_prompt.as_deref())
    }

    fn deepseekv41_segments_with(
        &self,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Res<Vec<crucible_chat::deepseekv41::Segment>> {
        let msgs = system_prompt::with_system_prompt(messages.unwrap_or(&request.messages), system_prompt);
        let tools = Value::List(Self::tools_of(request).to_vec());
        let (prepared, available) =
            prepare_chat_inputs(&msgs, &tools, &request.tool_choice).map_err(|e| map_chat_err(e, request))?;
        let avail_tools = match available {
            Value::List(list) => list,
            _ => Vec::new(),
        };
        let (thinking, budget) = crucible_chat::deepseekv41::resolve_thinking_controls(
            request.enable_thinking,
            request.effort_word.as_deref(),
            &request.reasoning_effort,
        )
        .map_err(|e| map_chat_err(e, request))?;
        let close_early = add_generation_prompt && thinking && request.in_thinking == Some(false);
        let opts = crucible_chat::deepseekv41::PromptOptions {
            tools: avail_tools,
            response_format: None,
            thinking,
            budget,
            add_generation_prompt: add_generation_prompt && !close_early,
            drop_thinking: true,
            preserve_thinking: request.preserve_thinking,
            escape_image_tokens: true,
            omit_empty_reasoning: true,
            image_placeholder: (!request.images.is_empty()).then(|| crucible_chat::deepseekv41::IMAGE.to_string()),
        };
        let mut segs = crucible_chat::deepseekv41::encode_segments(&prepared, &opts)
            .map_err(|e| map_chat_err(e, request))?;
        if close_early {
            let prefix = crucible_chat::deepseekv41::generation_prefix(false);
            if let Some(last) = segs.last_mut().filter(|s| s.allow_special) {
                last.text.push_str(prefix);
            } else {
                segs.push(crucible_chat::deepseekv41::Segment { text: prefix.to_string(), allow_special: true });
            }
        }
        Ok(segs)
    }

    fn deepseekv41_ids(
        &self,
        request: &Request,
        segs: &[crucible_chat::deepseekv41::Segment],
    ) -> crucible_chat::Result<Vec<i64>> {
        let Kind::DeepseekV41 { tokenizer } = &self.kind else { unreachable!() };
        let Some(cache) = self.chat_cache(request) else {
            return tokenizer.encode_segments(segs).map(to_i64);
        };
        let mut ids = Vec::new();
        for s in segs {
            if let Some(hit) = cache.get(&s.text, s.allow_special) {
                ids.extend(hit.iter().copied().map(i64::from));
            } else {
                let piece = tokenizer.tokenize_segment(&s.text, s.allow_special)?;
                cache.insert(&s.text, s.allow_special, &piece);
                ids.extend(piece.into_iter().map(i64::from));
            }
        }
        Ok(ids)
    }

    fn render_prompt_parts(
        &self,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
    ) -> Res<(String, Restore)> {
        self.render_prompt_parts_with(request, add_generation_prompt, messages, self.system_prompt.as_deref())
    }

    fn render_prompt_parts_with(
        &self,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Res<(String, Restore)> {
        if let Kind::NemoChonk { replies, .. } = &self.kind {
            let segments = self.nemochonk_prompt_segments_with(
                replies,
                request,
                add_generation_prompt,
                messages,
                system_prompt,
            )?;
            return Ok((nemochonk::render(&segments), BTreeMap::new()));
        }
        if self.qwen4 {
            let segs = self.qwen4_segments_with(request, add_generation_prompt, messages, system_prompt)?;
            let text: String = segs.iter().map(|s| s.text.as_str()).collect();
            return Ok((text, BTreeMap::new()));
        }
        if self.deepseekv41 {
            let segs = self.deepseekv41_segments_with(request, add_generation_prompt, messages, system_prompt)?;
            let text: String = segs.iter().map(|s| s.text.as_str()).collect();
            return Ok((text, BTreeMap::new()));
        }
        let Kind::Hf { template, content, .. } = &self.kind else { unreachable!() };
        // Before escape: the memory has the text that the client got.
        let msgs = system_prompt::with_system_prompt(messages.unwrap_or(&request.messages), system_prompt);
        let msgs = self.split_replies(&msgs, request);
        let tools = Self::tools_of(request);
        let (msgs_owned, tools_owned, restore) = match content {
            Some(c) => c.escape(&msgs, tools).map_err(|e| map_chat_err(e, request))?,
            None => (msgs.to_vec(), tools.to_vec(), BTreeMap::new()),
        };
        let opts = RenderOptions {
            enable_thinking: request.enable_thinking,
            reasoning_effort: request.reasoning_effort.clone(),
            tools: tools_owned,
            tool_choice: request.tool_choice.clone(),
            add_generation_prompt,
            preserve_thinking: request.preserve_thinking,
            effort_word: request.effort_word.clone(),
        };
        let mut text = template
            .render_with_vision(&msgs_owned, &opts, self.glm5next && !request.images.is_empty())
            .map_err(|e| map_chat_err(e, request))?;
        if self.glm5next && add_generation_prompt && request.in_thinking == Some(false) {
            text.push_str(THINK_END_TAG);
        }
        Ok((text, restore))
    }

    fn encode_prompt_text(&self, text: &str, restore: &Restore) -> Result<Vec<i64>, String> {
        self.encode_pieces(text, restore, None)
    }

    fn encode_pieces(&self, text: &str, restore: &Restore, cache: Option<&PieceCache>) -> Result<Vec<i64>, String> {
        self.encode_pieces_with(text, restore, cache.map(|c| c as &dyn crucible_chat::content::EncodingCache))
    }

    fn encode_pieces_with(
        &self,
        text: &str,
        restore: &Restore,
        cache: Option<&dyn crucible_chat::content::EncodingCache>,
    ) -> Result<Vec<i64>, String> {
        if has_surrogate(text) || restore_has_surrogate(restore) {
            return Err("lone surrogate in prompt".into());
        }
        match &self.kind {
            Kind::NemoChonk { tokenizer, .. } => tokenizer.encode(text).map(to_i64).map_err(|e| e.to_string()),
            Kind::Qwen4 { segment, .. } => segment.tokenize_segment(text, true).map(to_i64).map_err(|e| e.to_string()),
            Kind::DeepseekV41 { tokenizer } => {
                tokenizer.tokenize_segment(text, true).map(to_i64).map_err(|e| e.to_string())
            }
            Kind::Hf { tokenizer, content, .. } => match content {
                Some(c) => c.encode_with_cache(text, restore, cache).map(to_i64).map_err(|e| e.to_string()),
                None => tokenizer.encode(text, false).map(|e| to_i64(e.get_ids().to_vec())).map_err(|e| e.to_string()),
            },
        }
    }

    fn encode_chat_ids(
        &self,
        request: &Request,
        add_generation_prompt: bool,
        messages: Option<&[Value]>,
    ) -> Res<Vec<i64>> {
        if let Kind::NemoChonk { tokenizer, replies } = &self.kind {
            let segments = self.nemochonk_prompt_segments(replies, request, add_generation_prompt, messages)?;
            return PieceCache::encode_nemochonk(self.chat_cache(request), tokenizer, &segments, has_surrogate)
                .map_err(|e| map_chat_err(e, request));
        }
        if self.qwen4 {
            let segs = self.qwen4_segments(request, add_generation_prompt, messages)?;
            if segments_have_surrogate(&segs) {
                return Err(tokenize_err(request));
            }
            return self.qwen4_ids(request, &segs).map_err(|_| tokenize_err(request));
        }
        if self.deepseekv41 {
            let segs = self.deepseekv41_segments(request, add_generation_prompt, messages)?;
            if segs.iter().any(|s| has_surrogate(&s.text)) {
                return Err(tokenize_err(request));
            }
            return self.deepseekv41_ids(request, &segs).map_err(|_| tokenize_err(request));
        }
        let (text, restore) = self.render_prompt_parts(request, add_generation_prompt, messages)?;
        self.encode_pieces(&text, &restore, self.chat_cache(request)).map_err(|_| tokenize_err(request))
    }

    fn hf_tokenizer(&self) -> Option<&HfTokenizer> {
        match &self.kind {
            Kind::NemoChonk { .. } => None,
            Kind::Hf { tokenizer, .. } => Some(tokenizer.as_ref()),
            Kind::DeepseekV41 { tokenizer } => Some(tokenizer.hf_tokenizer()),
            Kind::Qwen4 { segment, .. } => match &segment.backend {
                SegBackend::Hf(pair) => Some(&pair.full),
                SegBackend::Tiktoken(_) => None,
            },
        }
    }

    fn expand_prefix_images(&self, request: &Request, prefix: Vec<i64>) -> Option<Vec<i64>> {
        if request.images.is_empty() {
            return Some(prefix);
        }
        let count = count_image_placeholders(&prefix, &self.vision);
        if count == 0 {
            return Some(prefix);
        }
        if count > request.images.len() {
            return None;
        }
        expand_pads(&prefix, &request.images[..count], &self.vision).ok().map(|(ids, _)| ids)
    }

    fn encode_nemochonk_probe(
        &self,
        req: &Request,
        tokenizer: &nemochonk::Tekken,
        segs: &[nemochonk::Segment],
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> crucible_chat::Result<Vec<i64>> {
        let Some(memo) = memo else {
            return PieceCache::encode_nemochonk(self.chat_cache(req), tokenizer, segs, has_surrogate);
        };
        let mut text_items: Vec<(&str, bool)> = Vec::new();
        let mut controls: Vec<(usize, i64)> = Vec::new();
        for seg in segs {
            match seg {
                nemochonk::Segment::Control(id) if nemochonk::is_control(*id) => {
                    controls.push((text_items.len(), i64::from(*id)));
                }
                nemochonk::Segment::Control(_) => {
                    return Err(crucible_chat::Error::Tokenizer("unknown prompt control".into()));
                }
                nemochonk::Segment::Text(text) => {
                    if has_surrogate(text) {
                        return Err(crucible_chat::Error::Value("Invalid Unicode in prompt.".into()));
                    }
                    for piece in pieces::nano_pieces(text) {
                        text_items.push((piece, false));
                    }
                }
            }
        }
        let mut ids = Vec::new();
        let mut ctrl_cursor = 0usize;
        memo.encode_segments_with(
            &text_items,
            |t, _| tokenizer.encode(t),
            crucible_chat::Error::Tokenizer,
            |piece_idx, part| {
                while let Some(&(pos, ctrl_id)) = controls.get(ctrl_cursor) {
                    if pos > piece_idx {
                        break;
                    }
                    ids.push(ctrl_id);
                    ctrl_cursor += 1;
                }
                ids.extend(part.iter().copied().map(i64::from));
            },
        )?;
        for &(_, ctrl_id) in &controls[ctrl_cursor..] {
            ids.push(ctrl_id);
        }
        Ok(ids)
    }

    fn encode_qwen4_probe(
        &self,
        req: &Request,
        segs: &[Segment],
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> crucible_chat::Result<Vec<i64>> {
        let Kind::Qwen4 { segment, .. } = &self.kind else { unreachable!() };
        let Some(memo) = memo else {
            return self.qwen4_ids(req, segs);
        };
        let items: Vec<(&str, bool)> = segs.iter().map(|s| (s.text.as_str(), s.allow_special)).collect();
        memo.encode_segments(&items, |t, sp| segment.tokenize_segment(t, sp), crucible_chat::Error::Tokenizer)
    }

    fn encode_deepseekv41_probe(
        &self,
        req: &Request,
        segs: &[crucible_chat::deepseekv41::Segment],
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> crucible_chat::Result<Vec<i64>> {
        let Kind::DeepseekV41 { tokenizer } = &self.kind else { unreachable!() };
        let Some(memo) = memo else {
            return self.deepseekv41_ids(req, segs);
        };
        let items: Vec<(&str, bool)> = segs.iter().map(|s| (s.text.as_str(), s.allow_special)).collect();
        memo.encode_segments(&items, |t, sp| tokenizer.tokenize_segment(t, sp), crucible_chat::Error::Tokenizer)
    }

    fn encode_probe_full(
        &self,
        request: &Request,
        probe_msgs: &[Value],
        probe_tools: Option<&[Value]>,
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> Option<Vec<i64>> {
        let owned;
        let req = match probe_tools {
            Some(tools) => {
                let mut r = request.clone();
                r.tools = tools.to_vec();
                r.render_tools = Some(tools.to_vec());
                owned = r;
                &owned
            }
            None => request,
        };
        let raw = match &self.kind {
            Kind::NemoChonk { tokenizer, replies } => {
                let segs = self.nemochonk_prompt_segments(replies, req, false, Some(probe_msgs)).ok()?;
                self.encode_nemochonk_probe(req, tokenizer, &segs, memo).ok()?
            }
            Kind::Qwen4 { .. } => {
                let segs = self.qwen4_segments(req, false, Some(probe_msgs)).ok()?;
                if segments_have_surrogate(&segs) {
                    return None;
                }
                self.encode_qwen4_probe(req, &segs, memo).ok()?
            }
            Kind::DeepseekV41 { .. } => {
                let segs = self.deepseekv41_segments(req, false, Some(probe_msgs)).ok()?;
                if segs.iter().any(|s| has_surrogate(&s.text)) {
                    return None;
                }
                self.encode_deepseekv41_probe(req, &segs, memo).ok()?
            }
            Kind::Hf { .. } => {
                let (text, restore) = self.render_prompt_parts(req, false, Some(probe_msgs)).ok()?;
                let cache = memo
                    .map(|m| m as &dyn crucible_chat::content::EncodingCache)
                    .or_else(|| self.chat_cache(req).map(|c| c as &dyn crucible_chat::content::EncodingCache));
                self.encode_pieces_with(&text, &restore, cache).ok()?
            }
        };
        self.expand_prefix_images(request, raw)
    }

    fn encode_prefix_before_sentinel(
        &self,
        request: &Request,
        probe_msgs: &[Value],
        probe_tools: Option<&[Value]>,
        sentinel: &str,
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> Option<Vec<i64>> {
        let owned;
        let req = match probe_tools {
            Some(tools) => {
                let mut r = request.clone();
                r.tools = tools.to_vec();
                r.render_tools = Some(tools.to_vec());
                owned = r;
                &owned
            }
            None => request,
        };
        let raw = match &self.kind {
            Kind::NemoChonk { tokenizer, replies } => {
                let segs = self.nemochonk_prompt_segments(replies, req, false, Some(probe_msgs)).ok()?;
                let mut found: Option<(usize, usize)> = None;
                for (i, s) in segs.iter().enumerate() {
                    if let nemochonk::Segment::Text(t) = s {
                        if let Some(pos) = t.find(sentinel) {
                            if found.is_some() || t[pos + sentinel.len()..].contains(sentinel) {
                                return None;
                            }
                            found = Some((i, pos));
                        }
                    }
                }
                let (idx, pos) = found?;
                let mut prefix_segs = Vec::with_capacity(idx + 1);
                for s in &segs[..idx] {
                    match s {
                        nemochonk::Segment::Control(id) => prefix_segs.push(nemochonk::Segment::Control(*id)),
                        nemochonk::Segment::Text(t) => prefix_segs.push(nemochonk::Segment::Text(t.clone())),
                    }
                }
                if let nemochonk::Segment::Text(t) = &segs[idx] {
                    if pos > 0 {
                        prefix_segs.push(nemochonk::Segment::Text(t[..pos].to_string()));
                    }
                }
                self.encode_nemochonk_probe(req, tokenizer, &prefix_segs, memo).ok()?
            }
            Kind::Qwen4 { .. } => {
                let segs = self.qwen4_segments(req, false, Some(probe_msgs)).ok()?;
                let mut found: Option<(usize, usize)> = None;
                for (i, s) in segs.iter().enumerate() {
                    if let Some(pos) = s.text.find(sentinel) {
                        if found.is_some() || s.text[pos + sentinel.len()..].contains(sentinel) {
                            return None;
                        }
                        found = Some((i, pos));
                    }
                }
                let (idx, pos) = found?;
                let mut prefix_segs = segs[..idx].to_vec();
                if pos > 0 {
                    prefix_segs.push(Segment {
                        text: segs[idx].text[..pos].to_string(),
                        ..segs[idx].clone()
                    });
                }
                if segments_have_surrogate(&prefix_segs) {
                    return None;
                }
                self.encode_qwen4_probe(req, &prefix_segs, memo).ok()?
            }
            Kind::DeepseekV41 { .. } => {
                let segs = self.deepseekv41_segments(req, false, Some(probe_msgs)).ok()?;
                let mut found: Option<(usize, usize)> = None;
                for (i, s) in segs.iter().enumerate() {
                    if let Some(pos) = s.text.find(sentinel) {
                        if found.is_some() || s.text[pos + sentinel.len()..].contains(sentinel) {
                            return None;
                        }
                        found = Some((i, pos));
                    }
                }
                let (idx, pos) = found?;
                let mut prefix_segs = segs[..idx].to_vec();
                if pos > 0 {
                    prefix_segs.push(crucible_chat::deepseekv41::Segment {
                        text: segs[idx].text[..pos].to_string(),
                        allow_special: segs[idx].allow_special,
                    });
                }
                if prefix_segs.iter().any(|s| has_surrogate(&s.text)) {
                    return None;
                }
                self.encode_deepseekv41_probe(req, &prefix_segs, memo).ok()?
            }
            Kind::Hf { .. } => {
                let (text, restore) = self.render_prompt_parts(req, false, Some(probe_msgs)).ok()?;
                let pos = text.find(sentinel)?;
                if text[pos + sentinel.len()..].contains(sentinel) {
                    return None;
                }
                let cache = memo
                    .map(|m| m as &dyn crucible_chat::content::EncodingCache)
                    .or_else(|| self.chat_cache(req).map(|c| c as &dyn crucible_chat::content::EncodingCache));
                self.encode_pieces_with(&text[..pos], &restore, cache).ok()?
            }
        };
        self.expand_prefix_images(request, raw)
    }

    fn verify_sentinel_probe(
        &self,
        request: &Request,
        ids: &[i64],
        probe: &[Value],
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> Option<usize> {
        let prefix = self.encode_prefix_before_sentinel(request, probe, None, BREAKPOINT_SENTINEL, memo)?;
        let common = prefix.iter().zip(ids.iter()).take_while(|(x, y)| x == y).count();
        (common >= prefix.len().saturating_sub(1)).then_some(common)
    }

    fn verify_in_place_breakpoint(
        &self,
        request: &Request,
        ids: &[i64],
        bp: &CacheBreakpoint,
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> Option<usize> {
        let messages = &request.messages;
        splice_breakpoint_in_place(messages, bp, false)
            .and_then(|probe| self.verify_sentinel_probe(request, ids, &probe, memo))
            .or_else(|| {
                splice_breakpoint_in_place(messages, bp, true)
                    .and_then(|probe| self.verify_sentinel_probe(request, ids, &probe, memo))
            })
    }

    /// Verified prefix length for a message or message-part breakpoint, falling back to trailing-whitespace
    /// trimming at message boundaries for templates that trim content (ANTHROPIC-02).
    #[cfg(test)]
    fn verified_breakpoint_common(&self, request: &Request, ids: &[i64], bp: &CacheBreakpoint) -> Option<usize> {
        let messages = &request.messages;
        let (CacheBreakpoint::Message(msg_idx) | CacheBreakpoint::MessagePart { msg_idx, .. }) = *bp else {
            return None;
        };
        let in_place = self.verify_in_place_breakpoint(request, ids, bp, None);
        let later = first_later_result(messages, msg_idx)
            .and_then(|at| splice_sentinel_at_start(messages, at))
            .and_then(|probe| self.verify_sentinel_probe(request, ids, &probe, None));
        [in_place, later].into_iter().flatten().min()
    }

    fn tool_probe_messages(&self, request: &Request) -> Vec<Value> {
        let mut probe_msgs = Vec::with_capacity(2);
        if let Some(first) = request.messages.first() {
            let role = first.get("role").and_then(Value::as_str);
            if role == Some("system") || (self.deepseekv41 && role == Some("developer")) {
                probe_msgs.push(first.clone());
            }
        }
        probe_msgs.push(Value::Dict(crate::dict! {"role" => "user", "content" => SHARED_SENTINEL}));
        probe_msgs
    }

    fn match_full_prefix_len(&self, ids: &[i64], prefix: &[i64]) -> Option<usize> {
        if ids.starts_with(prefix) {
            return Some(prefix.len());
        }
        if let Some((last, history)) = prefix.split_last() {
            if self.stop_ids.contains(last) && ids.starts_with(history) {
                return Some(history.len());
            }
        }
        None
    }

    fn resolve_cache_breakpoints_parallel(
        &self,
        request: &Request,
        ids: &[i64],
        image_spans: &[(usize, usize)],
    ) -> Vec<i64> {
        // Deduplicate identical breakpoints within the 16-entry cap while preserving original order.
        let mut unique_bps: Vec<CacheBreakpoint> = Vec::new();
        for bp in request.cache_breakpoints.iter().take(MAX_CACHE_BREAKPOINTS) {
            if !unique_bps.contains(bp) {
                unique_bps.push(bp.clone());
            }
        }

        enum ProbeTask {
            ToolBase { bp_slot: usize, tool_idx: usize },
            ToolProbe { bp_slot: usize, tool_idx: usize },
            LastMessage { bp_slot: usize },
            ToolCallMessage { bp_slot: usize, msg_idx: usize, later_slot: Option<usize> },
            InPlace { bp_slot: usize },
            Later { later_slot: usize, at: usize },
        }

        let tools = Self::tools_of(request);
        let tools_enabled = request.tool_choice.as_str() != Some("none");
        let mut tasks: Vec<ProbeTask> = Vec::new();
        let mut later_targets: Vec<usize> = Vec::new();
        let mut bp_later_slot: Vec<Option<usize>> = vec![None; unique_bps.len()];

        let register_later = |at: usize, later_targets: &mut Vec<usize>, tasks: &mut Vec<ProbeTask>| -> usize {
            if let Some(slot) = later_targets.iter().position(|&x| x == at) {
                return slot;
            }
            let slot = later_targets.len();
            later_targets.push(at);
            tasks.push(ProbeTask::Later { later_slot: slot, at });
            slot
        };

        for (bp_slot, bp) in unique_bps.iter().enumerate() {
            match *bp {
                CacheBreakpoint::Tool(tool_idx) => {
                    if tools_enabled && tool_idx < tools.len() {
                        tasks.push(ProbeTask::ToolBase { bp_slot, tool_idx });
                        tasks.push(ProbeTask::ToolProbe { bp_slot, tool_idx });
                    }
                }
                CacheBreakpoint::MessagePart { msg_idx, .. } => {
                    tasks.push(ProbeTask::InPlace { bp_slot });
                    if let Some(at) = first_later_result(&request.messages, msg_idx) {
                        bp_later_slot[bp_slot] = Some(register_later(at, &mut later_targets, &mut tasks));
                    }
                }
                CacheBreakpoint::Message(msg_idx) => {
                    if msg_idx >= request.messages.len() {
                        continue;
                    }
                    if msg_idx + 1 == request.messages.len() {
                        tasks.push(ProbeTask::LastMessage { bp_slot });
                        continue;
                    }
                    let has_tool_calls = request.messages[msg_idx]
                        .get("tool_calls")
                        .and_then(Value::as_list)
                        .is_some_and(|l| !l.is_empty());
                    if has_tool_calls {
                        let later_slot = first_later_result(&request.messages, msg_idx)
                            .map(|at| register_later(at, &mut later_targets, &mut tasks));
                        tasks.push(ProbeTask::ToolCallMessage { bp_slot, msg_idx, later_slot });
                    } else {
                        tasks.push(ProbeTask::InPlace { bp_slot });
                        if let Some(at) = first_later_result(&request.messages, msg_idx) {
                            bp_later_slot[bp_slot] = Some(register_later(at, &mut later_targets, &mut tasks));
                        }
                    }
                }
            }
        }

        if tasks.is_empty() {
            return Vec::new();
        }

        let outer_workers = probe_worker_count(tasks.len());
        let memo_storage =
            self.is_deterministic_tokenizer().then(|| ProbePieceMemo::new(self.chat_cache(request), outer_workers));
        let memo = memo_storage.as_ref();
        let tool_msgs = tasks
            .iter()
            .any(|t| matches!(t, ProbeTask::ToolBase { .. } | ProbeTask::ToolProbe { .. }))
            .then(|| self.tool_probe_messages(request));

        let tool_base_out: Vec<OnceLock<Option<Vec<i64>>>> = (0..unique_bps.len()).map(|_| OnceLock::new()).collect();
        let tool_probe_out: Vec<OnceLock<Option<Vec<i64>>>> = (0..unique_bps.len()).map(|_| OnceLock::new()).collect();
        let direct_pos_out: Vec<OnceLock<Option<usize>>> = (0..unique_bps.len()).map(|_| OnceLock::new()).collect();
        let in_place_out: Vec<OnceLock<Option<usize>>> = (0..unique_bps.len()).map(|_| OnceLock::new()).collect();
        let later_out: Vec<OnceLock<Option<usize>>> = (0..later_targets.len()).map(|_| OnceLock::new()).collect();

        let eval_later = |later_slot: usize, at: usize| -> Option<usize> {
            *later_out[later_slot].get_or_init(|| {
                splice_sentinel_at_start(&request.messages, at)
                    .and_then(|probe| self.verify_sentinel_probe(request, ids, &probe, memo))
            })
        };

        let exec_task = |task_idx: usize| match tasks[task_idx] {
            ProbeTask::ToolBase { bp_slot, tool_idx } => {
                let probe_msgs = tool_msgs.as_deref().expect("tool probe messages");
                let res = self.encode_probe_full(request, probe_msgs, Some(&tools[..=tool_idx]), memo);
                let _ = tool_base_out[bp_slot].set(res);
            }
            ProbeTask::ToolProbe { bp_slot, tool_idx } => {
                let probe_msgs = tool_msgs.as_deref().expect("tool probe messages");
                let mut probe_tools = tools[..=tool_idx].to_vec();
                probe_tools.push(Value::Dict(crate::dict! {
                    "type" => "function",
                    "function" => crate::dict! {
                        "name" => BREAKPOINT_TOOL_NAME,
                        "description" => "",
                        "parameters" => crate::dict! {"type" => "object", "properties" => Dict::new()},
                    }
                }));
                let res = self.encode_probe_full(request, probe_msgs, Some(&probe_tools), memo);
                let _ = tool_probe_out[bp_slot].set(res);
            }
            ProbeTask::LastMessage { bp_slot } => {
                let res = self
                    .encode_probe_full(request, &request.messages, None, memo)
                    .and_then(|prefix| self.match_full_prefix_len(ids, &prefix));
                let _ = direct_pos_out[bp_slot].set(res);
            }
            ProbeTask::ToolCallMessage { bp_slot, msg_idx, later_slot } => {
                let direct = self
                    .encode_probe_full(request, &request.messages[..=msg_idx], None, memo)
                    .and_then(|prefix| self.match_full_prefix_len(ids, &prefix));
                if direct.is_some() {
                    let _ = direct_pos_out[bp_slot].set(direct);
                } else {
                    let in_place = self.verify_in_place_breakpoint(request, ids, &unique_bps[bp_slot], memo);
                    let later = later_slot.and_then(|slot| eval_later(slot, later_targets[slot]));
                    let _ = direct_pos_out[bp_slot].set([in_place, later].into_iter().flatten().min());
                }
            }
            ProbeTask::InPlace { bp_slot } => {
                let res = self.verify_in_place_breakpoint(request, ids, &unique_bps[bp_slot], memo);
                let _ = in_place_out[bp_slot].set(res);
            }
            ProbeTask::Later { later_slot, at } => {
                let _ = eval_later(later_slot, at);
            }
        };

        // ContentEncoder (Kind::Hf) uses rayon encode_batch internally without cross-thread piece
        // claiming. When the global cache is inactive (cold or multimodal), prime ProbePieceMemo
        // with the longest probe once so remaining probes reuse its tokenized pieces in parallel.
        let prime_hf_idx = if matches!(self.kind, Kind::Hf { content: Some(_), .. })
            && memo.is_some()
            && self.chat_cache(request).is_none()
            && tasks.len() > 1
        {
            tasks
                .iter()
                .position(|t| matches!(t, ProbeTask::LastMessage { .. }))
                .or_else(|| tasks.iter().rposition(|t| matches!(t, ProbeTask::InPlace { .. })))
                .or(Some(0))
        } else {
            None
        };
        if let Some(prime) = prime_hf_idx {
            exec_task(prime);
            let rest: Vec<usize> = (0..tasks.len()).filter(|&i| i != prime).collect();
            run_parallel_tasks(rest.len(), &|pos| exec_task(rest[pos]));
        } else {
            run_parallel_tasks(tasks.len(), &exec_task);
        }

        let lcp = |a: &[i64], b: &[i64]| a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
        let mut out: Vec<i64> = Vec::with_capacity(unique_bps.len());
        for (bp_slot, bp) in unique_bps.iter().enumerate() {
            let resolved_pos = match *bp {
                CacheBreakpoint::Tool(_) => {
                    let base = tool_base_out[bp_slot].get().and_then(Option::as_deref);
                    let probe = tool_probe_out[bp_slot].get().and_then(Option::as_deref);
                    match (base, probe) {
                        (Some(base_ids), Some(probe_ids)) if base_ids != probe_ids => {
                            let tool_end = lcp(base_ids, probe_ids);
                            (tool_end > 0 && ids.starts_with(&base_ids[..tool_end])).then_some(tool_end)
                        }
                        _ => None,
                    }
                }
                CacheBreakpoint::Message(_) if direct_pos_out[bp_slot].get().is_some() => {
                    direct_pos_out[bp_slot].get().copied().flatten()
                }
                CacheBreakpoint::MessagePart { .. } | CacheBreakpoint::Message(_) => {
                    let in_place = in_place_out[bp_slot].get().copied().flatten();
                    let later = bp_later_slot[bp_slot].and_then(|slot| later_out[slot].get().copied().flatten());
                    [in_place, later].into_iter().flatten().min()
                }
            };
            if let Some(tok_pos) = resolved_pos.and_then(|pos| clamp_breakpoint_pos(pos, ids.len(), image_spans)) {
                out.push(tok_pos);
            }
        }
        out.sort_unstable();
        out.dedup();
        out.truncate(MAX_CACHE_BREAKPOINTS);
        out
    }
}

fn count_image_placeholders(ids: &[i64], vision: &VisionFamily) -> usize {
    if vision.bare_placeholder() {
        return ids.iter().filter(|&&id| id == vision.pad).count();
    }
    (1..ids.len().saturating_sub(1))
        .filter(|&i| ids[i] == vision.pad && ids[i - 1] == vision.start && ids[i + 1] == vision.end)
        .count()
}

fn find_image_spans(
    ids: &[i64],
    images: &[crate::vision::VisionImage],
    vision: &VisionFamily,
) -> Vec<(usize, usize)> {
    if images.is_empty() {
        return Vec::new();
    }
    let mut spans = Vec::with_capacity(images.len());
    let mut cursor = 0usize;
    match vision.layout {
        VisionLayout::NemoChonk => {
            let img_id = i64::from(crucible_chat::nemochonk::IMAGE);
            for img in images {
                let len = (img.height / crate::vision::NEMOCHONK_UNIT).max(1) as usize
                    * ((img.width / crate::vision::NEMOCHONK_UNIT).max(1) as usize + 1);
                let Some(rel) = ids[cursor..].iter().position(|&id| id == img_id) else {
                    break;
                };
                let start = cursor + rel;
                let end = (start + len).min(ids.len());
                spans.push((start, end));
                cursor = end;
            }
        }
        VisionLayout::DeepseekV41 => {
            for img in images {
                let len = img.tokens().max(0) as usize;
                let Some(rel) = ids[cursor..].iter().position(|&id| id == vision.pad) else {
                    break;
                };
                let start = cursor + rel;
                let end = (start + len).min(ids.len());
                spans.push((start, end));
                cursor = end;
            }
        }
        VisionLayout::Qwen | VisionLayout::Glm5Next | VisionLayout::MuseGlimmer => {
            for img in images {
                let len = img.tokens().max(0) as usize;
                let mut found = None;
                let mut i = cursor.max(1);
                while i + len < ids.len() {
                    if ids[i - 1] == vision.start && ids[i] == vision.pad && ids[i + len] == vision.end {
                        found = Some(i);
                        break;
                    }
                    i += 1;
                }
                let Some(start) = found else {
                    break;
                };
                let end = start + len;
                spans.push((start, end));
                cursor = end + 1;
            }
        }
    }
    spans
}

fn clamp_breakpoint_pos(pos: usize, prompt_len: usize, image_spans: &[(usize, usize)]) -> Option<i64> {
    if prompt_len <= PREFILL_CHECKPOINT_GRID || pos < PREFILL_CHECKPOINT_GRID {
        return None;
    }
    let max_pos = prompt_len - 1;
    let mut aligned = (pos.min(max_pos) / PREFILL_CHECKPOINT_GRID) * PREFILL_CHECKPOINT_GRID;
    let mut moved = true;
    while moved && aligned > 0 {
        moved = false;
        for &(start, end) in image_spans {
            if start < aligned && aligned < end {
                aligned = (start / PREFILL_CHECKPOINT_GRID) * PREFILL_CHECKPOINT_GRID;
                moved = true;
                break;
            }
        }
    }
    (aligned > 0 && aligned < prompt_len).then_some(aligned as i64)
}

fn restore_to_value(restore: &Restore) -> Value {
    let mut d = Dict::new();
    for (k, v) in restore {
        d.insert(k.to_string(), Value::str(v));
    }
    Value::Dict(d)
}

fn value_to_restore(v: &Value) -> Restore {
    let mut out = BTreeMap::new();
    if let Some(d) = v.as_dict() {
        for (k, val) in d {
            if let (Some(ch), Some(s)) = (k.chars().next(), val.as_str()) {
                out.insert(ch, s.to_string());
            }
        }
    }
    out
}

impl Tokenizer for NativeTokenizer {
    fn has(&self, name: &str) -> bool {
        if self.flag("nemochonk") {
            return replies::nemochonk_has(name);
        }
        // Inkling uses separate messages for reasoning and text. Injecting a Qwen
        // </think> continuation would put an ordinary string into its generation.
        if (self.flag("inkling2") || self.flag("muse_glimmer"))
            && matches!(name, "think_close_ids" | "closed_think_ids" | "end_of_turn_text_ids")
        {
            return false;
        }
        // The text fallback of a checkpoint with no end token has nothing that can close a thought.
        matches!(
            name,
            "render_prompt"
                | "closed_think_ids"
                | "prefix_marks"
                | "end_of_turn_text_ids"
                | "remember_output"
                | "encode_images"
                | "cache_prefix_tokens"
                | "shared_prefix_tokens"
                | "cache_breakpoint_tokens"
                | "think_end_id"
                | "tool_start_id"
                | "tool_end_id"
                | "tool_start_ids"
                | "tool_end_ids"
        ) || name == "think_close_ids" && self.think_end_id.is_some()
    }

    fn flag(&self, name: &str) -> bool {
        match name {
            "qwen4" => self.qwen4,
            "hy4" => self.hy4_plugin.is_some(),
            "glm5next" => self.glm5next,
            "deepseekv41" => self.deepseekv41,
            "nemochonk" => matches!(self.kind, Kind::NemoChonk { .. }),
            "inkling2" => matches!(&self.kind, Kind::Hf { template, .. } if template.inkling2),
            "muse_glimmer" => matches!(&self.kind, Kind::Hf { template, .. } if template.muse_glimmer),
            _ => self.hy4_plugin == Some(name),
        }
    }

    fn encode(&self, request: &Request) -> Res<Vec<i64>> {
        if request.kind == "chat" {
            return self.encode_chat_ids(request, true, None);
        }
        match &request.prompt {
            Value::List(items) => Ok(items
                .iter()
                .filter_map(|v| match v {
                    Value::Int(i) => Some(*i),
                    _ => None,
                })
                .collect()),
            Value::Str(text) => self.encode_prompt_text(text, &BTreeMap::new()).map_err(|_| tokenize_err(request)),
            _ => Ok(vec![]),
        }
    }

    fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        let ids = self.encode(request)?;
        Ok(expand_pads(&ids, &request.images, &self.vision)?)
    }

    fn render_chat(&self, request: &Request) -> Res<String> {
        self.render_prompt_parts(request, true, None).map(|(t, _)| t)
    }

    fn render_prompt(&self, request: &Request) -> Res<Option<RenderedPrompt>> {
        let (text, restore) = self.render_prompt_parts(request, true, None)?;
        let pairs: Vec<(String, String)> = restore.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        Ok(Some((text, pairs)))
    }

    fn stream(&self) -> Res<StreamState> {
        let state = match self.hf_tokenizer() {
            Some(hf)
                if matches!(
                    hf.get_decoder(),
                    Some(crucible_chat::tokenizers::decoders::DecoderWrapper::ByteLevel(_))
                ) =>
            {
                DecodeState::ByteLevel(byte_stream::ByteStream::default())
            }
            Some(_) => DecodeState::Hf(HfStream::new()),
            None => DecodeState::TiktokenBytes(Vec::new()),
        };
        Ok(StreamState::Custom(Arc::new(Mutex::new(state))))
    }

    fn step(&self, stream: &StreamState, token: i64) -> Res<String> {
        if self.stop_ids.contains(&token) && !self.flag("nemochonk") {
            return Ok(String::new());
        }
        let StreamState::Custom(any) = stream else {
            return Err(Fail::unexpected("TypeError", "native step: expected native stream"));
        };
        let Some(mutex) = any.downcast_ref::<Mutex<DecodeState>>() else {
            return Err(Fail::unexpected("TypeError", "native step: wrong stream state"));
        };
        let mut state = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(id) = u32::try_from(token) else { return Ok(String::new()) };
        match &mut *state {
            DecodeState::ByteLevel(ds) => {
                let Some(hf) = self.hf_tokenizer() else { return Ok(String::new()) };
                Ok(ds.step(hf, id))
            }
            DecodeState::Hf(ds) => {
                let Some(hf) = self.hf_tokenizer() else { return Ok(String::new()) };
                Ok(ds.step(hf, id))
            }
            DecodeState::TiktokenBytes(buf) => {
                if let Kind::NemoChonk { tokenizer, .. } = &self.kind {
                    if id == nemochonk::EOS {
                        return Ok(String::from_utf8_lossy(&std::mem::take(buf)).into_owned());
                    }
                    buf.extend(tokenizer.token_bytes(id).map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?);
                    return Ok(drain_utf8(buf));
                }
                if let Kind::Qwen4 { segment, .. } = &self.kind {
                    if let Some(ctrl) = segment.id_to_control(id) {
                        let mut out = drain_utf8(buf);
                        if !buf.is_empty() {
                            out.push('\u{fffd}');
                            buf.clear();
                        }
                        out.push_str(ctrl);
                        return Ok(out);
                    }
                    if let SegBackend::Tiktoken(enc) = &segment.backend {
                        if let Some(bytes) = enc.token_bytes(id) {
                            buf.extend_from_slice(&bytes);
                            return Ok(drain_utf8(buf));
                        }
                    }
                }
                Ok(String::new())
            }
        }
    }

    fn decode(&self, ids: &[i64]) -> Res<String> {
        let filtered = || {
            ids.iter().filter(|id| !self.stop_ids.contains(id)).filter_map(|&id| u32::try_from(id).ok()).collect::<Vec<_>>()
        };
        match &self.kind {
            Kind::NemoChonk { tokenizer, .. } => replies::decode_nemochonk(tokenizer, ids),
            Kind::Qwen4 { segment, .. } => {
                segment.decode(&filtered()).map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))
            }
            Kind::DeepseekV41 { tokenizer } => {
                tokenizer.decode(&filtered()).map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))
            }
            Kind::Hf { tokenizer, .. } => {
                tokenizer.decode(&filtered(), false).map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))
            }
        }
    }

    fn think_close_ids(&self) -> Res<Vec<i64>> {
        if self.glm5next {
            return self
                .think_end_id
                .map(|id| vec![id])
                .ok_or_else(|| Fail::unexpected("ValueError", "The tokenizer has no </think> token."));
        }
        let res = self.think_close.get_or_init(|| match &self.kind {
            Kind::NemoChonk { tokenizer, .. } => replies::nemochonk_close_ids(|s| tokenizer.encode(s)).map_err(|e| e.to_string()),
            Kind::Qwen4 { segment, .. } => crucible_chat::thinking::close_ids(
                |s| segment.tokenize_segment(s, false),
                THINK_END_TAG,
                Some(QWEN4_THINK_CLOSE_ID as u32),
                "",
                "",
            )
            .map(to_i64)
            .map_err(|e| e.to_string()),
            Kind::DeepseekV41 { tokenizer } => crucible_chat::thinking::close_ids(
                |s| tokenizer.tokenize_segment(s, false),
                THINK_END_TAG,
                tokenizer.think_end_id(),
                "",
                "",
            )
            .map(to_i64)
            .map_err(|e| e.to_string()),
            Kind::Hf { tokenizer, .. } => {
                let (end_tag, before, after) =
                    if self.hy4_plugin.is_some() { (HY4_THINK_END_TAG, "", "") } else { (THINK_END_TAG, "\n", "\n\n") };
                let end_id = tokenizer.token_to_id(end_tag);
                crucible_chat::thinking::close_ids(
                    |s| {
                        tokenizer
                            .encode(s, false)
                            .map(|e| e.get_ids().to_vec())
                            .map_err(|e| crucible_chat::Error::Tokenizer(e.to_string()))
                    },
                    end_tag,
                    end_id,
                    before,
                    after,
                )
                .map(to_i64)
                .map_err(|e| e.to_string())
            }
        });
        res.clone().map_err(|msg| Fail::unexpected("ValueError", &msg))
    }

    fn closed_think_ids(&self, reasoning: &str, ids: &[i64]) -> Res<Option<Vec<i64>>> {
        let trimmed = crucible_chat::pystr::strip(reasoning);
        match &self.kind {
            Kind::NemoChonk { .. } => self.nemochonk_closed_think_ids(reasoning, ids),
            Kind::Qwen4 { segment, .. } => {
                let mut out = segment
                    .tokenize_segment(trimmed, false)
                    .map(to_i64)
                    .map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?;
                out.push(QWEN4_THINK_CLOSE_ID);
                Ok(Some(out))
            }
            Kind::DeepseekV41 { tokenizer } => {
                let end_id = tokenizer
                    .think_end_id()
                    .ok_or_else(|| Fail::unexpected("ValueError", "The tokenizer has no </think> token."))?;
                let mut out = tokenizer
                    .tokenize_segment(trimmed, false)
                    .map(to_i64)
                    .map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?;
                out.push(i64::from(end_id));
                Ok(Some(out))
            }
            Kind::Hf { tokenizer, content, .. } => {
                let (end_tag, newline, after) = if self.hy4_plugin.is_some() {
                    (HY4_THINK_END_TAG, "", "")
                } else if self.glm5next {
                    (THINK_END_TAG, "", "")
                } else {
                    (THINK_END_TAG, "\n", "\n\n")
                };
                let with_nl = format!("{trimmed}{newline}");
                let body = match content {
                    Some(c) if c.has_special(trimmed) => {
                        let kept = if ids.is_empty() {
                            Default::default()
                        } else {
                            let dec = |slice: &[u32]| {
                                let filtered: Vec<u32> = slice
                                    .iter()
                                    .copied()
                                    .filter(|id| !self.stop_ids.contains(&i64::from(*id)))
                                    .collect();
                                tokenizer
                                    .decode(&filtered, false)
                                    .map_err(|e| crucible_chat::Error::Tokenizer(e.to_string()))
                            };
                            c.generated_strings(&dec, &to_u32(ids), trimmed).unwrap_or_default()
                        };
                        c.encode_text(&with_nl, &kept)
                            .map(to_i64)
                            .map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?
                    }
                    _ => tokenizer
                        .encode(with_nl.as_str(), false)
                        .map(|e| to_i64(e.get_ids().to_vec()))
                        .map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?,
                };
                let end_id = tokenizer
                    .token_to_id(end_tag)
                    .ok_or_else(|| Fail::unexpected("ValueError", &format!("The tokenizer has no {end_tag} token.")))?;
                let mut out = body;
                out.push(i64::from(end_id));
                if !after.is_empty() {
                    let tail = tokenizer
                        .encode(after, false)
                        .map(|e| to_i64(e.get_ids().to_vec()))
                        .map_err(|e| Fail::unexpected("RuntimeError", &e.to_string()))?;
                    out.extend(tail);
                }
                Ok(Some(out))
            }
        }
    }

    fn think_end_id(&self) -> Value {
        self.think_end_id.map(Value::Int).unwrap_or(Value::Null)
    }

    fn deepseek_dsml_id(&self) -> Option<u32> {
        match &self.kind {
            Kind::DeepseekV41 { tokenizer } => tokenizer.dsml_id(),
            _ => None,
        }
    }

    fn tool_start_id(&self) -> Value {
        self.tool_ids[0].map(Value::Int).unwrap_or(Value::Null)
    }

    fn tool_end_id(&self) -> Value {
        self.tool_ids[1].map(Value::Int).unwrap_or(Value::Null)
    }

    fn tool_start_ids(&self) -> Value {
        self.tool_seqs[0]
            .as_ref()
            .map(|ids| Value::List(ids.iter().copied().map(Value::Int).collect()))
            .unwrap_or(Value::Null)
    }

    fn tool_end_ids(&self) -> Value {
        self.tool_seqs[1]
            .as_ref()
            .map(|ids| Value::List(ids.iter().copied().map(Value::Int).collect()))
            .unwrap_or(Value::Null)
    }

    fn cache_prefix_tokens(&self, request: &Request, ids: &[i64]) -> Res<Value> {
        if request.kind != "chat" {
            return Ok(Value::Int(0));
        }
        if self.flag("nemochonk") {
            return Ok(Value::Int(nemochonk_cache_prefix_tokens(ids)));
        }
        let mut prefix = self.encode_chat_ids(request, false, None)?;
        if !request.images.is_empty() {
            prefix = expand_pads(&prefix, &request.images, &self.vision)?.0;
        }
        if ids.starts_with(&prefix) {
            return Ok(Value::Int(prefix.len() as i64));
        }
        // Some templates add an EOS only to non-generating history. Keep the complete
        // preceding turn, but never guess a cut inside a tag or a multibyte character.
        if let Some((last, history)) = prefix.split_last() {
            if self.stop_ids.contains(last) && ids.starts_with(history) {
                return Ok(Value::Int(history.len() as i64));
            }
        }
        self.shared_prefix_tokens(request, ids)
    }

    fn shared_prefix_tokens(&self, request: &Request, ids: &[i64]) -> Res<Value> {
        if request.kind != "chat" {
            return Ok(Value::Int(0));
        }
        if self.flag("nemochonk") {
            return Ok(Value::Int(nemochonk_shared_prefix_tokens(ids)));
        }
        let mut probe: Vec<Value> = Vec::new();
        if let Some(first) = request.messages.first() {
            let role = first.get("role").and_then(Value::as_str);
            if role == Some("system") || (self.deepseekv41 && role == Some("developer")) {
                probe.push(first.clone());
            }
        }
        probe.push(Value::Dict(crate::dict! {"role" => "user", "content" => SHARED_SENTINEL}));
        if self.deepseekv41 {
            let Ok(segs) = self.deepseekv41_segments(request, false, Some(&probe)) else {
                return Ok(Value::Int(0));
            };
            let Some(sentinel_idx) = segs.iter().rposition(|s| s.text.contains(SHARED_SENTINEL)) else {
                return Ok(Value::Int(0));
            };
            if sentinel_idx == 0 {
                return Ok(Value::Int(0));
            }
            let prev = &segs[sentinel_idx - 1];
            let Some(head) = prev.allow_special.then(|| prev.text.strip_suffix(crucible_chat::deepseekv41::USER)).flatten() else {
                return Ok(Value::Int(0));
            };
            let mut prefix_segs = segs[..sentinel_idx - 1].to_vec();
            if !head.is_empty() {
                prefix_segs.push(crucible_chat::deepseekv41::Segment { text: head.to_string(), allow_special: true });
            }
            if prefix_segs.is_empty() {
                return Ok(Value::Int(0));
            }
            let Ok(prefix) = self.deepseekv41_ids(request, &prefix_segs) else {
                return Ok(Value::Int(0));
            };
            let n =
                if ids.len() >= prefix.len() && ids[..prefix.len()] == prefix[..] { prefix.len() as i64 } else { 0 };
            return Ok(Value::Int(n));
        }
        if self.qwen4 {
            let Ok(segs) = self.qwen4_segments(request, false, Some(&probe)) else {
                return Ok(Value::Int(0));
            };
            let Some(sentinel_idx) = segs.iter().rposition(|s| s.text.contains(SHARED_SENTINEL)) else {
                return Ok(Value::Int(0));
            };
            if sentinel_idx == 0 {
                return Ok(Value::Int(0));
            }
            let mut cut = sentinel_idx - 1;
            while cut > 0 && !segs[cut].text.starts_with(QWEN4_IM_START) {
                cut -= 1;
            }
            if cut == 0 {
                return Ok(Value::Int(0));
            }
            let Ok(prefix) = self.qwen4_ids(request, &segs[..cut]) else {
                return Ok(Value::Int(0));
            };
            let n =
                if ids.len() >= prefix.len() && ids[..prefix.len()] == prefix[..] { prefix.len() as i64 } else { 0 };
            return Ok(Value::Int(n));
        }
        let Ok((text, restore)) = self.render_prompt_parts(request, false, Some(&probe)) else {
            return Ok(Value::Int(0));
        };
        let Some(pos) = text.rfind(SHARED_SENTINEL) else {
            return Ok(Value::Int(0));
        };
        let Some(end) = text[..pos].rfind(self.turn_start) else {
            return Ok(Value::Int(0));
        };
        if end == 0 {
            return Ok(Value::Int(0));
        }
        let Ok(prefix) = self.encode_pieces(&text[..end], &restore, self.chat_cache(request)) else {
            return Ok(Value::Int(0));
        };
        let n = if ids.len() >= prefix.len() && ids[..prefix.len()] == prefix[..] { prefix.len() as i64 } else { 0 };
        Ok(Value::Int(n))
    }

    fn cache_breakpoint_tokens(&self, request: &Request, ids: &[i64]) -> Res<Vec<i64>> {
        if request.kind != "chat"
            || request.cache_breakpoints.is_empty()
            || request.cache_control == "bypass"
            || ids.len() <= PREFILL_CHECKPOINT_GRID
        {
            return Ok(Vec::new());
        }
        let image_spans = find_image_spans(ids, &request.images, &self.vision);
        Ok(self.resolve_cache_breakpoints_parallel(request, ids, &image_spans))
    }

    fn prefix_marks(&self, request: &Request, ids: &[i64], shared: &Value) -> Res<Value> {
        let system_end = match shared {
            Value::Int(n) => *n,
            _ => 0,
        };
        Ok(Value::Dict(self.prefix_marks_state.marks(self, request, ids, system_end)))
    }

    fn end_of_turn_text_ids(&self, token: i64) -> Res<Option<Vec<i64>>> {
        if let Some(hit) = self.end_of_turn_cache.lock().unwrap_or_else(|e| e.into_inner()).get(&token) {
            return Ok(Some(hit.clone()));
        }
        let Ok(id) = u32::try_from(token) else { return Ok(Some(vec![])) };
        let encoded = match &self.kind {
            Kind::NemoChonk { .. } => return Ok(None),
            Kind::Qwen4 { segment, .. } => {
                let name = segment.id_to_control(id).unwrap_or("");
                segment.tokenize_segment(name, false).map(to_i64).unwrap_or_default()
            }
            Kind::DeepseekV41 { tokenizer } => {
                let name = tokenizer
                    .id_to_control(id)
                    .map(str::to_string)
                    .or_else(|| tokenizer.hf_tokenizer().id_to_token(id));
                match name {
                    Some(name) => tokenizer.tokenize_segment(&name, false).map(to_i64).unwrap_or_default(),
                    None => Vec::new(),
                }
            }
            Kind::Hf { tokenizer, content, plain_fallback, tokenizer_json, .. } => {
                let Some(name) = tokenizer.id_to_token(id) else {
                    return Ok(Some(vec![]));
                };
                let text_tok: &HfTokenizer = match content {
                    Some(c) => c.text_tokenizer(),
                    None => plain_fallback
                        .get_or_init(|| {
                            Box::new(
                                crucible_chat::tokenizer::HfPair::from_json(tokenizer_json)
                                    .map(|p| p.plain)
                                    .unwrap_or_else(|_| (**tokenizer).clone()),
                            )
                        })
                        .as_ref(),
                };
                text_tok.encode(name.as_str(), false).map(|e| to_i64(e.get_ids().to_vec())).unwrap_or_default()
            }
        };
        self.end_of_turn_cache.lock().unwrap_or_else(|e| e.into_inner()).insert(token, encoded.clone());
        Ok(Some(encoded))
    }

    fn is_stop(&self, token: i64) -> Res<bool> {
        Ok(self.stop_ids.contains(&token))
    }

    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(self.stop_ids.clone())
    }

    fn next_prompt_ids(&self, request: &Request) -> Res<Vec<i64>> {
        self.encode_chat_ids(request, false, None)
    }

    fn remember_output(&self, ids: &[i64], message: &Value, thinking_off_prefill: bool) -> Res<()> {
        let Some(map) = message.as_dict() else { return Ok(()) };
        let u32_ids = to_u32(ids);
        self.remember_marks(&u32_ids, message, thinking_off_prefill);
        let Kind::Hf { tokenizer, content: Some(c), .. } = &self.kind else {
            return Ok(());
        };
        for field in ["content", "reasoning_content"] {
            if let Some(text) = map.get(field).and_then(Value::as_str) {
                if c.has_special(text) {
                    let dec = |slice: &[u32]| {
                        let filtered: Vec<u32> =
                            slice.iter().copied().filter(|id| !self.stop_ids.contains(&i64::from(*id))).collect();
                        tokenizer.decode(&filtered, false).map_err(|e| crucible_chat::Error::Tokenizer(e.to_string()))
                    };
                    if let Ok(kept) = c.generated_strings(&dec, &u32_ids, text) {
                        c.remember(text, kept);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Construct a `NativeTokenizer` from `cli::run::serve`'s `Call<NativeObj>`.
pub fn build_native_tokenizer(call: &Call<NativeObj>) -> R<Arc<dyn Tokenizer>> {
    Ok(Arc::new(tokenizer_of(call)?))
}

fn tokenizer_of(call: &Call<NativeObj>) -> R<NativeTokenizer> {
    let checkpoint = match call.args.first() {
        Some(A::Path(p)) => p.as_str(),
        Some(A::V(Value::Str(s))) => s.as_str(),
        _ => return Err(Raised::native("TypeError", "missing checkpoint path")),
    };
    let mode = match call.get("content_special_tokens") {
        Some(A::V(Value::Str(s))) => s.as_str(),
        _ => "text",
    };
    let mut tok = NativeTokenizer::load(Path::new(checkpoint), mode)?;
    tok.system_prompt = system_prompt::from_call(call);
    if pieces::reuse_in(call) {
        tok.enable_piece_cache();
    }
    Ok(tok)
}

#[cfg(test)]
mod stream_properties;

fn nemochonk_shared_prefix_tokens(ids: &[i64]) -> i64 {
    // The first [INST] follows the system, tools and model settings. Text IDs start at 1000.
    ids.iter().position(|&id| id == 3).unwrap_or(0) as i64
}

fn nemochonk_cache_prefix_tokens(ids: &[i64]) -> i64 {
    // End of history: strip a trailing empty [THINK][/THINK] pair that history omits.
    let cut = if ids.len() >= 2
        && ids[ids.len() - 2] == i64::from(nemochonk::THINK)
        && ids[ids.len() - 1] == i64::from(nemochonk::END_THINK)
    {
        ids.len() - 2
    } else {
        ids.len()
    };
    cut as i64
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) mod vision;
    mod properties;
    mod forced_close;

    #[test]
    fn drain_utf8_buffers_incomplete_sequences() {
        let mut buf = vec![0xe9, 0x9b]; // first 2 bytes of '雪' (E9 9B AA)
        assert_eq!(drain_utf8(&mut buf), "");
        assert_eq!(buf, vec![0xe9, 0x9b]);
        buf.push(0xaa);
        assert_eq!(drain_utf8(&mut buf), "\u{96ea}");
        assert!(buf.is_empty());
    }

    #[test]
    fn the_nemochonk_close_is_the_sentence_and_one_control_id() {
        let ids = replies::nemochonk_close_ids(|s| Ok(s.bytes().map(|b| nemochonk::SPECIALS + u32::from(b)).collect())).unwrap();
        let (end, text) = ids.split_last().unwrap();
        assert_eq!(*end, i64::from(nemochonk::END_THINK));
        let text: String = text.iter().map(|id| char::from((id - i64::from(nemochonk::SPECIALS)) as u8)).collect();
        assert_eq!(text, format!("\n\n{}", crucible_chat::thinking::QWEN_BUDGET_SENTENCE));
    }

    #[test]
    fn surrogate_check_rejects_lone_surrogate_in_rendered_prompt() {
        let dir =
            make_temp_ckpt("surr-chk", r#"{"model_type":"qwen3_next"}"#, &synthetic_hf_tokenizer_json(&flash_added()));
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let _scope = crucible_chat::surrogates::Scope::request();
        crucible_chat::surrogates::set(Some(0xE000));
        let stand_in = crucible_chat::surrogates::stand_in(0xD800, 0xE000);
        let mut req = Request::new("completion", "crucible", 8, 0);
        req.prompt = Value::Str(format!("hi {stand_in}"));
        assert!(tok.encode(&req).is_err());
        let mut chat = Request::new("chat", "crucible", 8, 0);
        chat.messages = vec![Value::Dict(crate::dict! {"role" => "user", "content" => format!("x{stand_in}")})];
        assert!(tok.encode(&chat).is_err());
    }

    /// Keep the original ASCII IDs and cover all 256 bytes for Unicode round trips.
    pub(super) fn synthetic_hf_tokenizer_json(added: &[(&str, u32)]) -> String {
        let mut vocab = Dict::new();
        let mut id = 0i64;
        // GPT-2 ByteLevel mapping for ASCII bytes: '\n' -> U+010A ('Ċ'), ' ' -> U+0120 ('Ġ'), 0x21..=0x7E -> self.
        vocab.insert("\u{010a}".into(), Value::Int(id));
        id += 1;
        vocab.insert("\u{0120}".into(), Value::Int(id));
        id += 1;
        for b in 0x21u8..=0x7Eu8 {
            vocab.insert((b as char).to_string(), Value::Int(id));
            id += 1;
        }
        let mut alphabet: Vec<_> = crucible_chat::tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter().collect();
        alphabet.sort_unstable();
        for c in alphabet {
            if !vocab.contains_key(&c.to_string()) {
                vocab.insert(c.to_string(), Value::Int(id));
                id += 1;
            }
        }
        for &(tok, tid) in added {
            vocab.insert(tok.to_string(), Value::Int(i64::from(tid)));
        }
        let added_tokens: Vec<Value> = added
            .iter()
            .map(|(tok, tid)| {
                Value::Dict(crate::dict! {
                    "id" => Value::Int(i64::from(*tid)),
                    "content" => *tok,
                    "single_word" => false,
                    "lstrip" => false,
                    "rstrip" => false,
                    "normalized" => false,
                    "special" => true
                })
            })
            .collect();
        let byte_level = Value::Dict(crate::dict! {
            "type" => "ByteLevel",
            "add_prefix_space" => false,
            "trim_offsets" => true,
            "use_regex" => false
        });
        let root = Value::Dict(crate::dict! {
            "version" => "1.0",
            "truncation" => Value::Null,
            "padding" => Value::Null,
            "added_tokens" => Value::List(added_tokens),
            "normalizer" => Value::Null,
            "pre_tokenizer" => byte_level.clone(),
            "post_processor" => Value::Null,
            "decoder" => byte_level,
            "model" => Value::Dict(crate::dict! {
                "type" => "BPE",
                "dropout" => Value::Null,
                "unk_token" => Value::Null,
                "continuing_subword_prefix" => Value::Null,
                "end_of_word_suffix" => Value::Null,
                "fuse_unk" => false,
                "byte_fallback" => false,
                "vocab" => Value::Dict(vocab),
                "merges" => Value::List(vec![])
            })
        });
        crucible_chat::pyjson::dumps(&root)
    }

    pub(super) fn make_temp_ckpt(tag: &str, config_json: &str, tok_json: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("crucible-nat-tok-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config_json).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"}"#,
        )
        .unwrap();
        dir
    }

    #[test]
    fn warm_chat_reuses_only_complete_segments_of_auto_requests() {
        let json = synthetic_hf_tokenizer_json(&flash_added());
        let dir = make_temp_ckpt("warm-chat", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, &json);
        let mut tok = NativeTokenizer::load(&dir, "text").unwrap();
        let mut request = Request::new("chat", "qwen4", 4, 0);
        let message = "a <|im_end|> b".repeat(30);
        request.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => message.clone()}));
        let ids = tok.encode(&request).unwrap();
        let Value::Int(prefix) = tok.cache_prefix_tokens(&request, &ids).unwrap() else { panic!("missing prefix") };
        assert!(prefix > 0);
        assert!(tok.pieces.is_none());
        tok.enable_piece_cache();
        for mode in ["bypass", "refresh", "auto"] {
            request.cache_control = mode.into();
            assert_eq!(tok.encode(&request).unwrap(), ids);
            assert!(matches!(tok.cache_prefix_tokens(&request, &ids).unwrap(), Value::Int(n) if n == prefix));
            assert_eq!(tok.pieces.as_ref().unwrap().get(&message, false).is_some(), mode == "auto");
        }
        let cold = NativeTokenizer::load(&dir, "text").unwrap();
        for tail in ["a", "a ", "<|im_end|>", "\n"] {
            request.messages[0] = Value::Dict(crate::dict! {"role" => "user", "content" => format!("{message}{tail}")});
            assert_eq!(tok.encode(&request).unwrap(), cold.encode(&request).unwrap());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_paged_pool_or_host_snapshots_turn_the_piece_cache_on() {
        let json = synthetic_hf_tokenizer_json(&flash_added());
        let dir = make_temp_ckpt("pieces-on", r#"{"model_type":"qwen4_exp"}"#, &json);
        for (cache_mib, pool, on) in [(0, false, false), (0, true, true), (2048, false, true), (2048, true, true)] {
            let call = Call::new(vec![A::Path(dir.to_string_lossy().into_owned())])
                .kw("conversation_cache_mib", A::int(cache_mib))
                .kw("paged_kv_pool", A::bool(pool));
            assert_eq!(tokenizer_of(&call).unwrap().pieces.is_some(), on, "{cache_mib} {pool}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A content encoder splits the rendered text at the control tokens: the piece is the text of a whole turn.
    #[test]
    fn every_content_encoder_reuses_the_pieces_of_auto_requests() {
        let mut glm = GLM5NEXT_REQUIRED.to_vec();
        glm.extend([("<|image|>", 154854), ("</think>", 154842), ("<tool_call>", 154843), ("</tool_call>", 154844)]);
        for (model, added, open, close) in [
            ("qwen4_exp", flash_added(), "<|im_start|>", "<|im_end|>"),
            ("hy_v4_flash", hy4_added(), hy4_added()[0].0, hy4_added()[2].0),
            ("glm5_next", glm, "<|user|>", "<|observation|>"),
            ("inkling2_loop", inkling2::SPECIAL_IDS.to_vec(), inkling2::MESSAGE_USER, inkling2::END_MESSAGE),
            ("muse_glimmer", muse_glimmer::SPECIAL_IDS.to_vec(), "<|start|>", muse_glimmer::EOM_TOKEN),
        ] {
            let json = synthetic_hf_tokenizer_json(&added);
            let dir = make_temp_ckpt(&format!("warm-{model}"), &format!(r#"{{"model_type":"{model}"}}"#), &json);
            let turns = format!("{open}{{{{ m.role }}}}\n{{{{ m.content }}}}{close}\n");
            let template = format!("{{% for m in messages %}}{turns}{{% endfor %}}");
            std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
            let mut tok = NativeTokenizer::load(&dir, "text").unwrap();
            let cold = NativeTokenizer::load(&dir, "text").unwrap();
            tok.enable_piece_cache();
            let long = "one line of a tool result\n".repeat(20);
            let turn = |role: &str, content: &str| Value::Dict(crate::dict! {"role" => role, "content" => content});
            let mut request = Request::new("chat", "m", 4, 0);
            request.messages.push(turn("user", &long));
            for mode in ["bypass", "auto"] {
                request.cache_control = mode.into();
                assert_eq!(tok.encode(&request).unwrap(), cold.encode(&request).unwrap(), "{model}");
                let state = tok.pieces.as_ref().expect(model);
                assert_eq!(state.get(&format!("user\n{long}"), true).is_some(), mode == "auto", "{model} {mode}");
            }
            for tail in ["a", "a ", close, "\n", "\u{100000}"] {
                request.messages.push(turn("assistant", tail));
                request.messages.push(turn("user", &format!("{long}{tail}")));
                assert_eq!(tok.encode(&request).unwrap(), cold.encode(&request).unwrap(), "{model} {tail:?}");
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn cached_content_uses_restored_bytes_and_preserves_control_ids() {
        let content = ContentEncoder::new(&synthetic_hf_tokenizer_json(&flash_added()), &[]).unwrap();
        let cache = PieceCache::default();
        let special = "<|im_end|>";
        let start = "function test() { return 1; }\n".repeat(16);
        let text = format!("{start}{special}{special}{start}\u{100000}{special}end");
        for replacement in [special, "<think>", special] {
            let restore = Restore::from([('\u{100000}', replacement.to_string())]);
            let expected = content.encode(&text, &restore).unwrap();
            let actual = content.encode_with_cache(&text, &restore, Some(&cache)).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(actual.iter().filter(|&&id| id == 248046).count(), 3);
            assert!(cache.get(&format!("{start}{replacement}"), false).is_some());
        }
        let no_escape = start.clone() + special;
        let expected = content.encode(&no_escape, &Restore::new()).unwrap();
        assert_eq!(content.encode_with_cache(&no_escape, &Restore::new(), Some(&cache)).unwrap(), expected);
        assert!(cache.get(&start, true).is_some());
    }

    #[test]
    fn stochastic_merges_disable_reuse() {
        let mut json = crucible_chat::pyjson::loads(&synthetic_hf_tokenizer_json(&flash_added())).unwrap();
        let Value::Dict(ref mut root) = json else { unreachable!() };
        let Some(Value::Dict(model)) = root.get_mut("model") else { unreachable!() };
        model.insert("dropout".into(), Value::Float(0.2));
        let dir = make_temp_ckpt("dropout", r#"{"model_type":"qwen4"}"#, &crucible_chat::pyjson::dumps(&json));
        let mut tok = NativeTokenizer::load(&dir, "text").unwrap();
        tok.enable_piece_cache();
        assert!(tok.pieces.is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn inkling_uses_its_own_sampling_boundary_and_control_ids() {
        let dir = make_temp_ckpt(
            "inkling-sampling",
            r#"{"model_type":"inkling2_loop"}"#,
            &synthetic_hf_tokenizer_json(&inkling2::SPECIAL_IDS),
        );
        let tokenizer = NativeTokenizer::load(&dir, "text").unwrap();
        assert_eq!(tokenizer.stop_ids().unwrap(), vec![200006]);
        assert_eq!(tokenizer.turn_start, inkling2::MESSAGE_USER);
        assert_eq!(tokenizer.decode(&[200006]).unwrap(), "");
        assert!(!tokenizer.has("think_close_ids"));
        assert_eq!(crate::sched::backend::family_markers(&dir), [200010, 200049, 200010]);
        assert!(matches!(tokenizer.think_end_id(), Value::Int(200010)));
        assert!(tokenizer.has("tool_start_id") && tokenizer.has("tool_end_id"));
        assert!(matches!(tokenizer.tool_start_id(), Value::Int(200049)));
        assert!(matches!(tokenizer.tool_end_id(), Value::Int(200010)));
        let wrong = synthetic_hf_tokenizer_json(&flash_added());
        std::fs::write(dir.join("tokenizer.json"), wrong).unwrap();
        assert!(NativeTokenizer::load(&dir, "text").is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn flash_added() -> Vec<(&'static str, u32)> {
        vec![
            ("<|endoftext|>", 248044),
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<tool_call>", 248058),
            ("</tool_call>", 248059),
            ("<think>", 248068),
            ("</think>", 248069),
        ]
    }

    fn hy4_added() -> Vec<(&'static str, u32)> {
        vec![
            ("<\u{ff5c}hy_start:opensource\u{ff5c}>", 120000),
            ("<\u{ff5c}hy_middle:opensource\u{ff5c}>", 120001),
            ("<\u{ff5c}hy_end:opensource\u{ff5c}>", 120025),
            ("<think:opensource>", 120029),
            ("</think:opensource>", 120030),
            ("<tool_call:opensource>", 120033),
            ("</tool_call:opensource>", 120034),
            ("<tool_calls:opensource>", 120035),
            ("</tool_calls:opensource>", 120036),
            ("<arg_key:opensource>", 120040),
            ("</arg_key:opensource>", 120041),
            ("<arg_value:opensource>", 120042),
            ("</arg_value:opensource>", 120043),
        ]
    }

    /// Review R1 H1: HfStream must drain emitted token IDs instead of growing O(N) and decoding O(N^2).
    #[test]
    fn hf_stream_drains_buffer_on_complete_tokens() {
        let tok: HfTokenizer = synthetic_hf_tokenizer_json(&flash_added()).parse().unwrap();
        let a_id = tok.encode("a", false).unwrap().get_ids()[0];
        let mut stream = HfStream::new();
        let mut out = String::new();
        for _ in 0..64 {
            out.push_str(&stream.step(&tok, a_id));
        }
        assert_eq!(out.len(), 64);
        assert!(stream.ids.len() < 16, "HfStream leaked {} buffered IDs", stream.ids.len());
    }

    #[test]
    fn glm5next_uses_only_single_token_delimiters_from_the_loaded_tokenizer() {
        let mut added = GLM5NEXT_REQUIRED.to_vec();
        added.extend([
            ("<|image|>", 154_854),
            ("</think>", 154_842),
            ("<tool_call>", 154_843),
            ("</tool_call>", 154_844),
        ]);
        let dir = make_temp_ckpt("glm-tools", r#"{"model_type":"glm5_next"}"#, &synthetic_hf_tokenizer_json(&added));
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        assert!(matches!(tok.tool_start_id(), Value::Int(154843)));
        assert!(matches!(tok.tool_end_id(), Value::Int(154844)));
        added.pop();
        std::fs::write(dir.join("tokenizer.json"), synthetic_hf_tokenizer_json(&added)).unwrap();
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        assert!(tok.tool_end_id().is_null());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn glm5next_closes_in_one_token_even_for_a_short_budget() {
        let mut added = GLM5NEXT_REQUIRED.to_vec();
        added.extend([("<|image|>", 154_854), ("<think>", 154_841), ("</think>", 154_842)]);
        let dir = make_temp_ckpt("glm-close", r#"{"model_type":"glm5_next"}"#, &synthetic_hf_tokenizer_json(&added));
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let markers = crate::sched::backend::family_markers(&dir);
        std::fs::remove_dir_all(dir).unwrap();
        assert!(tok.flag("glm5next"));
        assert!(matches!(tok.think_end_id(), Value::Int(154_842)));
        assert_eq!(tok.think_close_ids().unwrap(), [154_842]);
        assert_eq!(markers, [154_842, 154_843, 154_844]);
        let closed = tok.closed_think_ids("plan", &[]).unwrap().unwrap();
        assert_eq!(tok.decode(&closed).unwrap(), "plan</think>");
    }

    /// Review R1 H2: think_close_ids must include QWEN_BUDGET_SENTENCE and exact family newlines/end-tag.
    #[test]
    fn think_close_ids_includes_budget_sentence_on_flash_and_qwen4() {
        let flash_dir =
            make_temp_ckpt("h2-flash", r#"{"model_type":"qwen3_next"}"#, &synthetic_hf_tokenizer_json(&flash_added()));
        let flash = NativeTokenizer::load(&flash_dir, "text").unwrap();
        let flash_ids = flash.think_close_ids().unwrap();
        let flash_text = flash.decode(&flash_ids).unwrap();
        let _ = std::fs::remove_dir_all(&flash_dir);
        assert!(
            flash_text.contains(crucible_chat::thinking::QWEN_BUDGET_SENTENCE),
            "flash think_close_ids missing budget sentence: {flash_text:?}"
        );
        assert!(flash_text.ends_with("\n</think>\n\n"), "flash think_close_ids tail: {flash_text:?}");

        let q4_dir = make_temp_ckpt(
            "h2-qwen4",
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        let q4 = NativeTokenizer::load(&q4_dir, "text").unwrap();
        for tok in [&q4, &flash] {
            assert!(matches!(tok.think_end_id(), Value::Int(248069)));
            assert!(matches!(tok.tool_start_id(), Value::Int(248058)));
            assert!(matches!(tok.tool_end_id(), Value::Int(248059)));
        }
        let q4_ids = q4.think_close_ids().unwrap();
        let q4_text = q4.decode(&q4_ids).unwrap();
        let _ = std::fs::remove_dir_all(&q4_dir);
        assert!(
            q4_text.contains(crucible_chat::thinking::QWEN_BUDGET_SENTENCE),
            "qwen4 think_close_ids missing budget sentence: {q4_text:?}"
        );
        assert!(q4_text.ends_with("</think>"), "qwen4 think_close_ids tail: {q4_text:?}");
        assert!(!q4_text.ends_with("\n</think>"), "qwen4 think_close_ids should not add before newline: {q4_text:?}");
    }

    /// Review R1 H3: remember_output must ignore stop_ids when checking generated_strings alignment.
    #[test]
    fn remember_output_keeps_generated_special_token_with_trailing_stop_id() {
        let dir =
            make_temp_ckpt("h3-rem", r#"{"model_type":"qwen3_next"}"#, &synthetic_hf_tokenizer_json(&flash_added()));
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let Kind::Hf { tokenizer, content: Some(c), .. } = &tok.kind else {
            panic!("expected Hf tokenizer with ContentEncoder");
        };
        // Model emits "ok " + control token <|im_start|> (248045) + stop token <|im_end|> (248046).
        let mut ids: Vec<i64> =
            tokenizer.encode("ok ", false).unwrap().get_ids().iter().map(|&x| i64::from(x)).collect();
        ids.push(248045);
        ids.push(248046);
        let content_str = "ok <|im_start|>";
        let msg = Value::Dict(crate::dict! {"role" => "assistant", "content" => content_str});
        tok.remember_output(&ids, &msg, false).unwrap();
        // When the same assistant message comes back in history, ContentEncoder::escape must NOT escape <|im_start|>,
        // whereas an unremembered message containing <|im_start|> IS escaped to a sentinel.
        let unremembered = Value::Dict(crate::dict! {"role" => "assistant", "content" => "no <|im_start|>"});
        let (escaped, _, _) = c.escape(&[msg, unremembered], &[]).unwrap();
        assert_eq!(escaped[0].get("content").and_then(Value::as_str), Some(content_str));
        assert_ne!(escaped[1].get("content").and_then(Value::as_str), Some("no <|im_start|>"));
    }

    #[test]
    fn hy4flash_reuses_chat_markers_but_allows_one_million_positions() {
        use super::super::family::{PositionLimit, RequestPolicy};
        let dir = make_temp_ckpt("hy41", include_str!("../../../../tests/hy4flash/config.json"),
            &synthetic_hf_tokenizer_json(&hy4_added()));
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let policy = RequestPolicy::from_tokenizer_flag(|name| tok.flag(name));
        assert!(tok.flag("hy4") && tok.flag("hy4flash"));
        assert_eq!(policy.call_form, Some("hy4"));
        assert_eq!(policy.position_limit, PositionLimit::MaxPositions);
        assert_eq!(tok.stop_ids().unwrap(), vec![120025]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Review R1 H4: NativeTokenizer::load must accept Hy4-flash checkpoints and use Hy4 tags/IDs.
    #[test]
    fn load_accepts_hy4_checkpoint_and_uses_hy4_tags() {
        let dir =
            make_temp_ckpt("h4-hy4", r#"{"model_type":"hy_v4_flash"}"#, &synthetic_hf_tokenizer_json(&hy4_added()));
        let tok = NativeTokenizer::load(&dir, "text").expect("load hy4 checkpoint");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(tok.flag("hy4"));
        assert!(!tok.flag("qwen4"));
        assert_eq!(tok.stop_ids().unwrap(), vec![120025]);
        assert!(matches!(tok.think_end_id(), Value::Int(120030)));
        let close = tok.think_close_ids().unwrap();
        assert_eq!(close.last().copied(), Some(120030));
        let close_text = tok.decode(&close).unwrap();
        assert!(close_text.contains(crucible_chat::thinking::QWEN_BUDGET_SENTENCE));
        assert!(close_text.ends_with("</think:opensource>"));
        let canonical = tok.closed_think_ids("plan", &[]).unwrap().unwrap();
        assert_eq!(canonical.last().copied(), Some(120030));
        assert_eq!(tok.decode(&canonical).unwrap(), "plan</think:opensource>");
    }

    /// Review R1 L1: surrogate in unused request.tools must not reject a request when tool_choice is "none".
    #[test]
    fn surrogate_in_unused_tools_ignored_when_tool_choice_none() {
        let dir = make_temp_ckpt(
            "l1-q4",
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let _scope = crucible_chat::surrogates::Scope::request();
        crucible_chat::surrogates::set(Some(0xE000));
        let stand_in = crucible_chat::surrogates::stand_in(0xD800, 0xE000);
        let mut req = Request::new("chat", "qwen4-35b-a3b", 16, 0);
        req.messages = vec![Value::Dict(crate::dict! {"role" => "user", "content" => "hello"})];
        req.tools = vec![Value::Dict(crate::dict! {
            "type" => "function",
            "function" => Value::Dict(crate::dict! {"name" => "f", "description" => format!("bad {stand_in}")})
        })];
        req.tool_choice = Value::str("none");
        let ids = tok.encode(&req).expect("unused tool surrogate should be ignored when tool_choice=none");
        assert!(!ids.is_empty());
    }

    /// Review R2 L1: closed_think_ids must use Python str.strip (stripping ASCII separators \x1c-\x1f).
    #[test]
    fn closed_think_ids_strips_python_ascii_separators() {
        let dir = make_temp_ckpt(
            "r2-l1-strip",
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let ids = tok.closed_think_ids("\x1cplan\x1f", &[]).unwrap().unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), "plan</think>");
    }

    #[test]
    fn nemochonk_prefix_boundaries_split_shared_and_history() {
        let think = i64::from(nemochonk::THINK);
        let end_think = i64::from(nemochonk::END_THINK);
        // Standard prompt ending with [/INST] (4): shared prefix ends at first [INST] (3),
        // cache prefix covers the full history.
        let standard = [1, 36, 1001, 37, 3, 21424, 4, 3, 21425, 4];
        assert_eq!(nemochonk_shared_prefix_tokens(&standard), 4);
        assert_eq!(nemochonk_cache_prefix_tokens(&standard), standard.len() as i64);

        // Non-thinking prompt with trailing empty [THINK][/THINK] strips that pair.
        let non_thinking = [1, 36, 1001, 37, 3, 21424, 4, think, end_think];
        assert_eq!(nemochonk_shared_prefix_tokens(&non_thinking), 4);
        assert_eq!(nemochonk_cache_prefix_tokens(&non_thinking), (non_thinking.len() - 2) as i64);

        // Edge cases: no [INST] marker, and prompt shorter than 2 tokens.
        assert_eq!(nemochonk_shared_prefix_tokens(&[1, 1001]), 0);
        assert_eq!(nemochonk_cache_prefix_tokens(&[think]), 1);
    }

    #[test]
    fn cache_breakpoint_tokens_maps_system_part_tools_clamps_images_and_caps_at_16() {
        let dir = make_temp_ckpt(
            "bp-q4",
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(tok.has("cache_breakpoint_tokens"));

        // Static system prefix (~150 tokens) + dynamic system suffix + 2 tools + user message.
        let static_sys = "alpha beta gamma delta ".repeat(35);
        let dynamic_sys = "dynamic timestamp 2026-12-23 ".repeat(12);
        let mut req = Request::new("chat", "qwen4-35b-a3b", 16, 0);
        req.messages = vec![
            Value::Dict(crate::dict! {"role" => "system", "content" => format!("{static_sys}{dynamic_sys}")}),
            Value::Dict(crate::dict! {"role" => "user", "content" => "please run tool zero and one ".repeat(10)}),
        ];
        req.tools = vec![
            Value::Dict(crate::dict! {
                "type" => "function",
                "function" => crate::dict! {"name" => "tool_a", "description" => "read file ".repeat(20), "parameters" => crate::dict! {"type" => "object", "properties" => Dict::new()}}
            }),
            Value::Dict(crate::dict! {
                "type" => "function",
                "function" => crate::dict! {"name" => "tool_b", "description" => "write file ".repeat(20), "parameters" => crate::dict! {"type" => "object", "properties" => Dict::new()}}
            }),
        ];
        req.cache_breakpoints = vec![
            CacheBreakpoint::MessagePart { msg_idx: 0, part_idx: 0, text_byte_end: Some(static_sys.len()) },
            CacheBreakpoint::Tool(0),
            CacheBreakpoint::Tool(1),
            CacheBreakpoint::Message(0),
        ];

        let ids = tok.encode(&req).unwrap();
        let bps = tok.cache_breakpoint_tokens(&req, &ids).unwrap();
        assert!(!bps.is_empty(), "expected non-empty breakpoints for ids.len()={}", ids.len());
        // Sorted, deduplicated, 64-token grid aligned, strictly inside prompt.
        for &bp in &bps {
            assert!(bp > 0 && (bp as usize) < ids.len());
            assert_eq!(bp % 64, 0);
        }
        for pair in bps.windows(2) {
            assert!(pair[0] < pair[1]);
        }

        // Changing dynamic_sys keeps the first (static system) breakpoint prefix byte-for-byte identical.
        let mut req2 = req.clone();
        req2.messages[0] = Value::Dict(
            crate::dict! {"role" => "system", "content" => format!("{static_sys}other dynamic suffix 99999")},
        );
        let ids2 = tok.encode(&req2).unwrap();
        let sys_bp = bps[0] as usize;
        assert_eq!(&ids[..sys_bp], &ids2[..sys_bp], "static system breakpoint must match across dynamic suffix");

        // Fail closed when ids do not match the prompt tokens.
        let mut corrupted = ids.clone();
        corrupted[0] ^= 1;
        assert!(tok.cache_breakpoint_tokens(&req, &corrupted).unwrap().is_empty());

        // Bypass skips all breakpoints.
        let mut byp = req.clone();
        byp.cache_control = "bypass".into();
        assert!(tok.cache_breakpoint_tokens(&byp, &ids).unwrap().is_empty());

        // Image span clamping: pos 260 inside [250, 270) clamps down to 192.
        assert_eq!(clamp_breakpoint_pos(260, 400, &[(250, 270)]), Some(192));
        assert_eq!(clamp_breakpoint_pos(400, 400, &[]), Some(384));
        assert_eq!(clamp_breakpoint_pos(63, 400, &[]), None);

        // Cap at 16 entries even if 20 distinct breakpoints are declared.
        let long_sys = "word ".repeat(2000);
        let mut many_req = Request::new("chat", "qwen4-35b-a3b", 16, 0);
        many_req.messages = vec![
            Value::Dict(crate::dict! {"role" => "system", "content" => long_sys.clone()}),
            Value::Dict(crate::dict! {"role" => "user", "content" => "go"}),
        ];
        many_req.cache_breakpoints = (1..=20)
            .map(|i| CacheBreakpoint::MessagePart { msg_idx: 0, part_idx: 0, text_byte_end: Some(i * 450) })
            .collect();
        let many_ids = tok.encode(&many_req).unwrap();
        let many_bps = tok.cache_breakpoint_tokens(&many_req, &many_ids).unwrap();
        assert_eq!(many_bps.len(), 16);
    }

    #[test]
    fn cache_breakpoint_in_place_preserves_nemochonk_parallel_tool_results() {
        // H3 part 1: NemoChonk rejects truncated parallel tool_result groups ("Incomplete tool results.").
        // In-place sentinel splicing keeps both parallel tool_results intact and matches full prompt prefix.
        let tools = vec![Value::Dict(crate::dict! {
            "type" => "function",
            "function" => crate::dict! {"name" => "read", "description" => "read file", "parameters" => crate::dict! {"type" => "object", "properties" => Dict::new()}}
        })];
        let messages = vec![
            Value::Dict(crate::dict! {"role" => "user", "content" => "read two files"}),
            Value::Dict(crate::dict! {
                "role" => "assistant",
                "content" => "checking both",
                "tool_calls" => vec![
                    Value::Dict(crate::dict! {"id" => "t1", "type" => "function", "function" => crate::dict! {"name" => "read", "arguments" => "{}"}}),
                    Value::Dict(crate::dict! {"id" => "t2", "type" => "function", "function" => crate::dict! {"name" => "read", "arguments" => "{}"}})
                ]
            }),
            Value::Dict(crate::dict! {"role" => "tool", "tool_call_id" => "t1", "content" => "result one ".repeat(30)}),
            Value::Dict(crate::dict! {"role" => "tool", "tool_call_id" => "t2", "content" => "result two ".repeat(30)}),
        ];
        // Truncated probe fails in nemochonk::prompt; full in-place probe must succeed.
        assert!(nemochonk::prompt(&messages[..=2], &tools, Some("high"), true).is_err());

        let full_segs = nemochonk::prompt(&messages, &tools, Some("high"), true).expect("full prompt");
        let probe_msgs =
            splice_sentinel_at_start(&messages, first_later_result(&messages, 2).unwrap()).expect("in-place splice");
        let probe_segs = nemochonk::prompt(&probe_msgs, &tools, Some("high"), true)
            .expect("in-place parallel tool_result probe must succeed");
        let mut found: Option<(usize, usize)> = None;
        for (i, seg) in probe_segs.iter().enumerate() {
            if let nemochonk::Segment::Text(t) = seg {
                if let Some(pos) = t.find(BREAKPOINT_SENTINEL) {
                    found = Some((i, pos));
                    break;
                }
            }
        }
        let (idx, pos) = found.expect("sentinel present in rendered NemoChonk segments");
        let mut prefix_segs: Vec<nemochonk::Segment> = Vec::with_capacity(idx + 1);
        for seg in &probe_segs[..idx] {
            match seg {
                nemochonk::Segment::Control(id) => prefix_segs.push(nemochonk::Segment::Control(*id)),
                nemochonk::Segment::Text(t) => prefix_segs.push(nemochonk::Segment::Text(t.clone())),
            }
        }
        if let nemochonk::Segment::Text(t) = &probe_segs[idx] {
            if pos > 0 {
                prefix_segs.push(nemochonk::Segment::Text(t[..pos].to_string()));
            }
        }
        assert_eq!(prefix_segs.as_slice(), &full_segs[..prefix_segs.len()]);
    }

    #[test]
    fn cache_breakpoint_tokens_preserves_active_tool_loop_thinking_on_qwen4_and_deepseek() {
        // H3 part 2: active tool loop with assistant thinking + text[ephemeral] + tool_use
        // followed by out-of-order parallel tool_results (preserve_thinking = false).
        let build_req = |model: &str| {
            let mut req = Request::new("chat", model, 16, 0);
            req.enable_thinking = true;
            req.tools = vec![Value::Dict(crate::dict! {
                "type" => "function",
                "function" => crate::dict! {"name" => "read", "description" => "read file ".repeat(15), "parameters" => crate::dict! {"type" => "object", "properties" => Dict::new()}}
            })];
            req.messages = vec![
                Value::Dict(crate::dict! {"role" => "user", "content" => "please inspect both files ".repeat(18)}),
                Value::Dict(crate::dict! {
                    "role" => "assistant",
                    "reasoning_content" => "careful reasoning step ".repeat(30),
                    "content" => "calling read now ".repeat(20),
                    "tool_calls" => vec![
                        Value::Dict(crate::dict! {"id" => "call_1", "type" => "function", "function" => crate::dict! {"name" => "read", "arguments" => "{}"}}),
                        Value::Dict(crate::dict! {"id" => "call_2", "type" => "function", "function" => crate::dict! {"name" => "read", "arguments" => "{}"}})
                    ]
                }),
                // Out-of-order parallel tool results (call_2 then call_1).
                Value::Dict(crate::dict! {"role" => "tool", "tool_call_id" => "call_2", "content" => "file two payload ".repeat(35)}),
                Value::Dict(crate::dict! {"role" => "tool", "tool_call_id" => "call_1", "content" => "file one payload ".repeat(35)}),
            ];
            let asst_text_len = "calling read now ".repeat(20).len();
            req.cache_breakpoints = vec![
                CacheBreakpoint::MessagePart { msg_idx: 1, part_idx: 0, text_byte_end: Some(asst_text_len) },
                CacheBreakpoint::Message(1),
                CacheBreakpoint::Message(2),
            ];
            req
        };

        // 1) Qwen4 (preserve_thinking defaults to false).
        let q_dir = make_temp_ckpt(
            "bp-h3-q4",
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        let q_tok = NativeTokenizer::load(&q_dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&q_dir);
        let q_req = build_req("qwen4-35b-a3b");
        let q_ids = q_tok.encode(&q_req).unwrap();
        let q_bps = q_tok.cache_breakpoint_tokens(&q_req, &q_ids).unwrap();
        assert!(q_bps.len() >= 2, "expected assistant text/tool_use + tool_result breakpoints on Qwen4, got {q_bps:?}");
        for &bp in &q_bps {
            assert!(bp > 0 && (bp as usize) < q_ids.len() && bp % 64 == 0);
        }

        // 2) DeepSeek-V4.1 (preserve_thinking defaults to false).
        let dsv_added: Vec<(&str, u32)> = crucible_chat::deepseekv41::REQUIRED_CONTROL_TOKENS
            .iter()
            .enumerate()
            .map(|(i, &tok)| (tok, 1000 + i as u32))
            .collect();
        let d_dir = make_temp_ckpt(
            "bp-h3-dsv41",
            r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#,
            &synthetic_hf_tokenizer_json(&dsv_added),
        );
        let d_tok = NativeTokenizer::load(&d_dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&d_dir);
        let d_req = build_req("deepseek-v4.1-flash");
        let d_ids = d_tok.encode(&d_req).unwrap();
        let d_bps = d_tok.cache_breakpoint_tokens(&d_req, &d_ids).unwrap();
        assert!(d_bps.len() >= 2, "expected assistant text/tool_use + tool_result breakpoints on DeepSeek-V4.1, got {d_bps:?}");
        for &bp in &d_bps {
            assert!(bp > 0 && (bp as usize) < d_ids.len() && bp % 64 == 0);
        }
    }

    /// Both prompts have the results in call order, so a mark on the calls has one place in any order of the results. The
    /// later user turn hides the thought, so the turn does not render as it does at the end of the history.
    #[test]
    fn a_mark_near_parallel_results_does_not_cover_a_result_sent_after_it() {
        let dsv_added: Vec<(&str, u32)> =
            crucible_chat::deepseekv41::REQUIRED_CONTROL_TOKENS.iter().zip(1000..).map(|(&tok, id)| (tok, id)).collect();
        for (tag, config, added) in [
            ("bp-order-q4", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, flash_added()),
            (
                "bp-order-dsv41",
                r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#,
                dsv_added,
            ),
        ] {
            let dir = make_temp_ckpt(tag, config, &synthetic_hf_tokenizer_json(&added));
            let tok = NativeTokenizer::load(&dir, "text").unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let marks = |order: [usize; 2], marked: usize| {
                let call = |id: &str| {
                    Value::Dict(crate::dict! {"id" => id, "type" => "function",
                    "function" => crate::dict! {"name" => "read", "arguments" => "{}"}})
                };
                let result = |n: usize| {
                    Value::Dict(crate::dict! {"role" => "tool", "tool_call_id" => format!("call_{n}"),
                    "content" => format!("payload of file {n} ").repeat(20)})
                };
                let mut req = Request::new("chat", tag, 16, 0);
                (req.enable_thinking, req.preserve_thinking) = (true, Some(false));
                req.messages = vec![
                    Value::Dict(crate::dict! {"role" => "user", "content" => "inspect both files ".repeat(8)}),
                    Value::Dict(crate::dict! {"role" => "assistant", "reasoning_content" => "think ".repeat(20),
                    "content" => "Reading.", "tool_calls" => vec![call("call_1"), call("call_2")]}),
                    result(order[0]),
                    result(order[1]),
                    Value::Dict(crate::dict! {"role" => "user", "content" => "Continue."}),
                ];
                req.cache_breakpoints = vec![CacheBreakpoint::Message(marked)];
                let ids = tok.encode(&req).unwrap();
                (tok.cache_breakpoint_tokens(&req, &ids).unwrap(), ids)
            };
            let (in_order, swapped) = (marks([1, 2], 1), marks([2, 1], 1));
            assert_eq!(in_order.1, swapped.1, "{tag}: one prompt");
            assert_eq!(in_order.0.len(), 1, "{tag}");
            assert_eq!(in_order.0, swapped.0, "{tag}");
            // The prompt has result 1 first, but the client sent it after the marked result 2.
            assert_eq!(in_order.0, marks([2, 1], 2).0, "{tag}");
        }
    }

    #[test]
    fn anthropic01_tool_breakpoint_does_not_overshoot_or_drop_long_wrapper() {
        let inkling_tpl = include_str!("../../../crucible-chat/tests/fixtures/inkling2_chat_template.jinja");
        let cases = [
            ("bp-a01-q4", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, flash_added(), None),
            ("bp-a01-inkling2", r#"{"model_type":"inkling2_loop"}"#, inkling2::SPECIAL_IDS.to_vec(), Some(inkling_tpl)),
        ];
        for (tag, config, added, tpl) in cases {
            let dir = make_temp_ckpt(tag, config, &synthetic_hf_tokenizer_json(&added));
            if let Some(tpl) = tpl {
                std::fs::write(dir.join("chat_template.jinja"), tpl).unwrap();
            }
            let tok = NativeTokenizer::load(&dir, "text").unwrap();
            let _ = std::fs::remove_dir_all(&dir);

            let tool_a = Value::Dict(crate::dict! {
                "type" => "function",
                "function" => crate::dict! {
                    "name" => "tool_a",
                    "description" => "read file ".repeat(14),
                    "parameters" => crate::dict! {"type" => "object", "properties" => Dict::new()},
                }
            });
            let tool_b = Value::Dict(crate::dict! {
                "type" => "function",
                "function" => crate::dict! {
                    "name" => "tool_b",
                    "description" => "write file ".repeat(14),
                    "parameters" => crate::dict! {"type" => "object", "properties" => Dict::new()},
                }
            });

            // 1) Last tool breakpoint must NOT drop even when sentinel wrapper exceeds 32 tokens.
            let mut req_last = Request::new("chat", tag, 16, 0);
            req_last.messages = vec![
                Value::Dict(crate::dict! {"role" => "system", "content" => "Be concise."}),
                Value::Dict(crate::dict! {"role" => "user", "content" => "run tool"}),
            ];
            req_last.tools = vec![tool_a.clone(), tool_b.clone()];
            req_last.cache_breakpoints = vec![CacheBreakpoint::Tool(1)];
            let ids_two = tok.encode(&req_last).unwrap();
            let bps_last = tok.cache_breakpoint_tokens(&req_last, &ids_two).unwrap();
            assert_eq!(bps_last.len(), 1, "{tag}: last tool breakpoint must not drop: {bps_last:?}");

            // 2) Non-last tool breakpoint Tool(0) must NOT overshoot into tool_b's wrapper.
            // Removing tool_b must keep ids[..bp] identical for every padded system length.
            for pad in [0usize, 16, 32, 48] {
                let mut req_two = Request::new("chat", tag, 16, 0);
                req_two.messages = vec![
                    Value::Dict(crate::dict! {"role" => "system", "content" => "x".repeat(pad)}),
                    Value::Dict(crate::dict! {"role" => "user", "content" => "run"}),
                ];
                req_two.tools = vec![tool_a.clone(), tool_b.clone()];
                req_two.cache_breakpoints = vec![CacheBreakpoint::Tool(0)];
                let ids2 = tok.encode(&req_two).unwrap();
                let bps0 = tok.cache_breakpoint_tokens(&req_two, &ids2).unwrap();
                assert_eq!(bps0.len(), 1, "{tag} pad={pad}: expected Tool(0) breakpoint");

                let mut req_one = req_two.clone();
                req_one.tools = vec![tool_a.clone()];
                let ids1 = tok.encode(&req_one).unwrap();
                let bp = bps0[0] as usize;
                assert_eq!(
                    &ids2[..bp],
                    &ids1[..bp],
                    "{tag} pad={pad}: Tool(0) breakpoint {bp} overshot past tool_a into tool_b"
                );
            }
        }
    }

    #[test]
    fn system_prompt_injection_covers_system_message_shapes() {
        use crate::dict;
        use std::borrow::Cow;
        let msg = |role: &str, content: Value| Value::Dict(dict! {"role" => role, "content" => content});
        let with_system_prompt = super::system_prompt::with_system_prompt;
        let user = || msg("user", Value::str("Hi"));
        let out = with_system_prompt(&[user()], Some("RULE")).into_owned();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].get("role").and_then(Value::as_str), Some("system"));
        assert_eq!(out[0].get("content").and_then(Value::as_str), Some("RULE"));

        let out = with_system_prompt(&[msg("system", Value::str("Be brief.")), user()], Some("RULE")).into_owned();
        assert_eq!(out[0].get("content").and_then(Value::as_str), Some("RULE\n\nBe brief."));

        let out = with_system_prompt(&[msg("system", Value::str("   \n")), user()], Some("RULE")).into_owned();
        assert_eq!(out[0].get("content").and_then(Value::as_str), Some("RULE"));

        let out = with_system_prompt(&[msg("system", Value::Null), user()], Some("RULE")).into_owned();
        assert_eq!(out[0].get("content").and_then(Value::as_str), Some("RULE"));

        let parts = Value::List(vec![Value::Dict(dict! {"type" => "text", "text" => "Be brief."})]);
        let out = with_system_prompt(&[msg("system", parts), user()], Some("RULE")).into_owned();
        let merged = out[0].get("content").and_then(Value::as_list).unwrap();
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].get("text").and_then(Value::as_str), Some("RULE\n\n"));
        assert_eq!(merged[1].get("text").and_then(Value::as_str), Some("Be brief."));

        let blank_parts = Value::List(vec![Value::Dict(dict! {"type" => "text", "text" => " \n"})]);
        let out = with_system_prompt(&[msg("system", blank_parts), user()], Some("RULE")).into_owned();
        assert_eq!(out[0].get("content").and_then(Value::as_str), Some("RULE"));

        let base = vec![user()];
        assert!(matches!(with_system_prompt(&base, None), Cow::Borrowed(_)));
    }

    #[test]
    fn system_prompt_file_is_rendered_for_hf_chats() {
        let json = synthetic_hf_tokenizer_json(&flash_added());
        let dir = make_temp_ckpt("sys-prompt-hf", r#"{"model_type":"qwen3_next"}"#, &json);
        let mut tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut req = Request::new("chat", "crucible", 16, 0);
        req.messages = vec![Value::Dict(crate::dict! {"role" => "user", "content" => "Hi"})];
        let stock = tok.render_chat(&req).unwrap();
        tok.system_prompt = Some("RULE".into());
        let rendered = tok.render_chat(&req).unwrap();
        assert_eq!(rendered, "system:RULE\nuser:Hi\n");
        assert_ne!(stock, rendered);
        assert_ne!(tok.encode(&req).unwrap().len(), 0);

        req.messages.insert(0, Value::Dict(crate::dict! {"role" => "system", "content" => "Be brief."}));
        assert_eq!(tok.render_chat(&req).unwrap(), "system:RULE\n\nBe brief.\nuser:Hi\n");
        req.messages[0] = Value::Dict(crate::dict! {"role" => "system", "content" => " \n "});
        assert_eq!(tok.render_chat(&req).unwrap(), "system:RULE\nuser:Hi\n");
    }

    #[test]
    fn head_tokenizer_probes_ignore_system_prompt_file() {
        use crate::sched::prefix_marks::HeadTokenizer;
        let json = synthetic_hf_tokenizer_json(&flash_added());
        let dir = make_temp_ckpt("sys-prompt-head", r#"{"model_type":"qwen3_next"}"#, &json);
        let mut tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let req = Request::new("chat", "crucible", 16, 0);
        let probe = vec![
            Value::Dict(crate::dict! {"role" => "system", "content" => "SYSTEM_SENTINEL"}),
            Value::Dict(crate::dict! {"role" => "user", "content" => "USER_SENTINEL"}),
        ];
        let template = <NativeTokenizer as HeadTokenizer>::render_template(&tok, &probe, &req).unwrap();
        let (prompt, restore) = <NativeTokenizer as HeadTokenizer>::render_prompt(&tok, &req, &probe).unwrap();
        tok.system_prompt = Some("RULE".into());
        assert_eq!(<NativeTokenizer as HeadTokenizer>::render_template(&tok, &probe, &req).unwrap(), template);
        let (patched, patched_restore) = <NativeTokenizer as HeadTokenizer>::render_prompt(&tok, &req, &probe).unwrap();
        assert_eq!(patched, prompt);
        assert_eq!(
            crucible_chat::pyjson::dumps(&patched_restore),
            crucible_chat::pyjson::dumps(&restore)
        );
        assert!(!template.contains("RULE") && !prompt.contains("RULE"));
    }

    #[test]
    fn anthropic02_trailing_whitespace_does_not_drop_breakpoint_on_trimming_templates() {
        let trim_tpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n{% endfor %}";
        for (tag, config, tpl) in [
            ("bp-a02-q4", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, None),
            ("bp-a02-flash", r#"{"model_type":"qwen3_next"}"#, Some(trim_tpl)),
        ] {
            let dir = make_temp_ckpt(tag, config, &synthetic_hf_tokenizer_json(&flash_added()));
            if let Some(tpl) = tpl {
                std::fs::write(dir.join("chat_template.jinja"), tpl).unwrap();
            }
            let tok = NativeTokenizer::load(&dir, "text").unwrap();
            let _ = std::fs::remove_dir_all(&dir);

            // Marked assistant message ending with >= 2 whitespace tokens ("\n\n" and "   \n\n\t")
            // hits Qwen4 pystr::rstrip and Flash-Next |trim directly.
            for suffix in ["\n\n", "   \n\n\t"] {
                let reply = format!("{}{suffix}", "assistant answer body ".repeat(10));
                let mut req = Request::new("chat", tag, 16, 0);
                req.messages = vec![
                    Value::Dict(crate::dict! {"role" => "user", "content" => "first question"}),
                    Value::Dict(crate::dict! {"role" => "assistant", "content" => reply.clone()}),
                    Value::Dict(crate::dict! {"role" => "user", "content" => "second question"}),
                ];
                req.cache_breakpoints = vec![CacheBreakpoint::Message(1)];
                let ids = tok.encode(&req).unwrap();
                let bps = tok.cache_breakpoint_tokens(&req, &ids).unwrap();
                assert_eq!(bps.len(), 1, "{tag} suffix={suffix:?}: breakpoint dropped on trailing whitespace");

                // Changing the next user message must keep ids[..bp] identical.
                let mut req2 = req.clone();
                req2.messages[2] = Value::Dict(crate::dict! {"role" => "user", "content" => "different followup"});
                let ids2 = tok.encode(&req2).unwrap();
                let bp = bps[0] as usize;
                assert_eq!(&ids[..bp], &ids2[..bp], "{tag} suffix={suffix:?}: prefix mismatch");

                // MessagePart at the trailing end of the assistant message must also survive trimming.
                let mut part_req = req.clone();
                part_req.cache_breakpoints = vec![CacheBreakpoint::MessagePart {
                    msg_idx: 1,
                    part_idx: 0,
                    text_byte_end: Some(reply.len()),
                }];
                let part_bps = tok.cache_breakpoint_tokens(&part_req, &ids).unwrap();
                assert_eq!(part_bps, bps, "{tag} suffix={suffix:?}: boundary MessagePart dropped");
            }
        }
    }

    #[test]
    fn sec03_cache_breakpoint_tokens_caps_input_before_resolution() {
        let dir = make_temp_ckpt(
            "sec03-bp-cap",
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut req = Request::new("chat", "qwen4", 16, 0);
        req.messages = vec![
            Value::Dict(crate::dict! {"role" => "user", "content" => "long prompt segment ".repeat(20)}),
            Value::Dict(crate::dict! {"role" => "assistant", "content" => "reply body ".repeat(15)}),
            Value::Dict(crate::dict! {"role" => "user", "content" => "follow up question"}),
        ];
        let ids = tok.encode(&req).unwrap();

        // 15 unresolvable markers + 1 valid marker (index 15, within cap of 16) resolves the valid marker.
        req.cache_breakpoints = (0..15).map(|i| CacheBreakpoint::Message(100 + i)).collect();
        req.cache_breakpoints.push(CacheBreakpoint::Message(0));
        let bps16 = tok.cache_breakpoint_tokens(&req, &ids).unwrap();
        assert_eq!(bps16.len(), 1, "16th marker should resolve: {bps16:?}");

        // 16 unresolvable markers + 1 valid marker (index 16, beyond cap of 16) must NOT resolve the 17th marker.
        req.cache_breakpoints = (0..16).map(|i| CacheBreakpoint::Message(100 + i)).collect();
        req.cache_breakpoints.push(CacheBreakpoint::Message(0));
        let bps17 = tok.cache_breakpoint_tokens(&req, &ids).unwrap();
        assert!(bps17.is_empty(), "17th marker must be ignored before resolution, got {bps17:?}");
    }

    #[test]
    fn vtf09_tokenizer_json_rejects_fifo_and_oversized_file() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("crucible-vtf09-tok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_next"}"#).unwrap();

        // 1. FIFO at tokenizer.json must fail immediately without blocking.
        let fifo = dir.join("tokenizer.json");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let dir_clone = dir.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = NativeTokenizer::load(&dir_clone, "text").map(|_| ());
            let _ = tx.send(res);
        });
        let fifo_res = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(res) => {
                let _ = handle.join();
                res
            }
            Err(_) => {
                drop(std::fs::OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("NativeTokenizer::load blocked on FIFO tokenizer.json");
            }
        };
        assert!(fifo_res.is_err(), "FIFO tokenizer.json must fail");
        std::fs::remove_file(&fifo).unwrap();

        // 2. Sparse > 64 MiB tokenizer.json must be rejected by size cap before reading/parsing.
        let big = std::fs::File::create(&fifo).unwrap();
        big.set_len((64 << 20) + 1).unwrap();
        drop(big);
        let err = match NativeTokenizer::load(&dir, "text") {
            Ok(_) => panic!("oversized tokenizer.json must fail"),
            Err(e) => e,
        };
        assert_eq!(err.kind, "FileNotFoundError", "expected bounded read I/O error before parse, got {err:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cru_m8_find_image_spans_does_not_collide_for_deepseek_id_10() {
        let img = crate::vision::VisionImage {
            height: 546,
            width: 546,
            rgb: Arc::from(vec![0u8; 546 * 546 * 3]),
            digest: "deadbeef".into(),
            unit: DEEPSEEKV41_VISION.unit,
            row_end: DEEPSEEKV41_VISION.row_end,
            downsample_ratio: DEEPSEEKV41_VISION.downsample_ratio,
        };
        let expected_len = img.tokens() as usize; // 184 (vs NemoChonk 19*(19+1) = 380)
        let dsv_10 = VisionFamily {
            start: NEMOCHONK_VISION.pad,
            pad: NEMOCHONK_VISION.pad,
            end: NEMOCHONK_VISION.pad,
            ..DEEPSEEKV41_VISION
        };
        let mut ids = vec![100, 101];
        ids.extend(std::iter::repeat_n(10i64, expected_len));
        ids.extend([200, 201, 202, 203]);
        let spans = find_image_spans(&ids, &[img], &dsv_10);
        assert_eq!(spans, vec![(2, 2 + expected_len)], "DeepSeek pad=10 must use DeepSeek token span, not NemoChonk");
    }

    #[test]
    fn cru_l2_shared_prefix_tokens_not_spoofed_by_sentinel_in_system_message() {
        let qwen_dir = make_temp_ckpt(
            "cru-l2-qwen4-sentinel",
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        let qwen_tok = NativeTokenizer::load(&qwen_dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&qwen_dir);

        let hf_dir = make_temp_ckpt(
            "cru-l2-hf-sentinel",
            r#"{"model_type":"qwen3_next"}"#,
            &synthetic_hf_tokenizer_json(&flash_added()),
        );
        std::fs::write(
            hf_dir.join("chat_template.jinja"),
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
        )
        .unwrap();
        let hf_tok = NativeTokenizer::load(&hf_dir, "text").unwrap();
        let _ = std::fs::remove_dir_all(&hf_dir);

        for (label, tok) in [("qwen4", &qwen_tok), ("hf", &hf_tok)] {
            let mut req = Request::new("chat", label, 16, 0);
            req.messages = vec![
                Value::Dict(crate::dict! {
                    "role" => "system",
                    "content" => format!("System instructions containing {SHARED_SENTINEL} literal.")
                }),
                Value::Dict(crate::dict! {"role" => "user", "content" => "hello"}),
            ];
            let ids = tok.encode(&req).unwrap();
            let Value::Int(shared) = tok.shared_prefix_tokens(&req, &ids).unwrap() else {
                panic!("{label}: expected int");
            };
            assert!(
                shared > 0,
                "{label}: system message containing SHARED_SENTINEL must not spoof shared_prefix_tokens to 0"
            );
            let decoded_prefix = tok.decode(&ids[..shared as usize]).unwrap();
            assert!(
                decoded_prefix.contains(SHARED_SENTINEL),
                "{label}: shared prefix must cover the full system message including literal sentinel, got {decoded_prefix:?}"
            );
            // A different user message with the same spoofed system message must share exact prefix.
            let mut req2 = req.clone();
            req2.messages[1] = Value::Dict(crate::dict! {"role" => "user", "content" => "different user"});
            let ids2 = tok.encode(&req2).unwrap();
            assert_eq!(&ids[..shared as usize], &ids2[..shared as usize], "{label}: shared prefix must match");
        }
    }
}

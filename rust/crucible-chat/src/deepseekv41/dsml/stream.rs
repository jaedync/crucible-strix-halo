//! The standalone incremental parser of a reply. Each chunk split of one text gives the same result.
use super::catalog::DsmlTools;
use super::markup::{
    block_tag, floor_char_boundary, next_structural_event_resume, param_close, partial_suffix, BlockEvent, Markers,
    ParamHead, PARAM_CLOSE_LOOKBACK,
};
use super::prose::{Boundary, DsmlProse, ProseMode};
use super::values::{lenient_param_value, write_arg_fragment};
use crate::deepseekv41::EOS;
use crate::tools::new_call_id;
use crate::tools::output::tool_calls_delta;
use crate::value::{Dict, Value};
use std::collections::HashSet;

// Covers the longest closing block tag plus one separating space, so a split tag is rescanned on the next chunk.
const CLOSE_LOOKBACK: usize = PARAM_CLOSE_LOOKBACK + 8;

/// Incremental deltas produced by one `feed` / `feed_bytes` call on [`DeepseekV41StreamParser`].
#[derive(Clone, Debug, Default)]
pub struct DeepseekV41Delta {
    pub reasoning_content: String,
    pub content: String,
    /// OpenAI streaming delta objects: `{"tool_calls": [{"index": i, ...}]}`.
    pub tool_calls: Vec<Value>,
}

/// Final accumulated result returned by [`DeepseekV41StreamParser::finish`].
#[derive(Clone, Debug)]
pub struct DeepseekV41Finished {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<Value>,
    pub tail_reasoning_content: String,
    pub tail_content: String,
    pub tail_tool_calls: Vec<Value>,
    pub finish_reason: String,
}

#[derive(Clone, Debug)]
struct ActiveInvoke {
    name: String,
    resolved: Option<String>,
    call_index: Option<usize>,
    seen: HashSet<String>,
    arg_count: usize,
    args_text: String,
    closed: bool,
    pending_param: Option<ParamHead>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamPhase {
    Thinking,
    Content,
    InCalls,
    /// Block closed with 0 usable calls: remaining text until EOS is emitted verbatim as content.
    PostFallbackContent,
    /// Block closed after usable calls: keep watching only for trailing EOS so `stopped()` stays split-invariant.
    AfterCalls,
    Done,
}

/// Chunk-split-invariant streaming parser for DeepSeek-V4.1 replies (thinking + content + spaced DSML tool calls).
///
/// Supports arbitrary UTF-8 string splits via [`feed`](Self::feed) as well as raw byte splits inside
/// multi-byte UTF-8 characters (including 3-byte `｜` `U+FF5C`) via [`feed_bytes`](Self::feed_bytes).
/// [`finish`](Self::finish) is idempotent.
#[derive(Clone, Debug)]
pub struct DeepseekV41StreamParser {
    tools: DsmlTools,
    tool_choice_none: bool,
    ignore_eos: bool,
    phase: StreamPhase,
    eos_seen: bool,
    finish_reason: Option<String>,
    utf8_buf: Vec<u8>,
    buf: String,
    prose: DsmlProse,
    /// Opening separator + `<｜DSML｜ calls>` tag kept until at least one usable call is emitted,
    /// enabling lossless content fallback if the block yields zero usable calls.
    block_prefix: String,
    scan_pos: usize,
    eos_scan_from: usize,
    param_close_scan: usize,
    reasoning_content: String,
    content: String,
    active: Option<ActiveInvoke>,
    skip_param_from: Option<usize>,
    calls: Vec<(String, String, String)>,
}

impl DeepseekV41StreamParser {
    pub fn new(thinking: bool, tools: DsmlTools) -> Self {
        DeepseekV41StreamParser {
            tools,
            tool_choice_none: false,
            ignore_eos: false,
            phase: if thinking { StreamPhase::Thinking } else { StreamPhase::Content },
            eos_seen: false,
            finish_reason: None,
            utf8_buf: Vec::new(),
            buf: String::new(),
            prose: DsmlProse::default(),
            block_prefix: String::new(),
            scan_pos: 0,
            eos_scan_from: 0,
            param_close_scan: 0,
            reasoning_content: String::new(),
            content: String::new(),
            active: None,
            skip_param_from: None,
            calls: Vec::new(),
        }
    }

    /// Disable tool-call extraction (e.g. `tool_choice: "none"`), routing any DSML markup to content.
    pub fn with_tool_choice_none(mut self, none: bool) -> Self {
        self.tool_choice_none = none;
        self
    }

    /// Keep the reply open after the end marker, which is then part of the output like any other text.
    pub fn with_ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.ignore_eos = ignore_eos;
        self.prose.set_ignore_eos(ignore_eos);
        self
    }

    pub fn stopped(&self) -> bool {
        self.eos_seen
    }

    fn tools_enabled(&self) -> bool {
        !self.tool_choice_none && self.tools.offered()
    }

    /// Feed raw UTF-8 bytes, holding incomplete multi-byte sequences (such as split `｜` `U+FF5C`)
    /// until the character completes.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> DeepseekV41Delta {
        if self.phase == StreamPhase::Done || bytes.is_empty() {
            return DeepseekV41Delta::default();
        }
        self.utf8_buf.extend_from_slice(bytes);
        let ready = drain_utf8_prefix(&mut self.utf8_buf);
        if ready.is_empty() {
            DeepseekV41Delta::default()
        } else {
            self.feed(&ready)
        }
    }

    /// Feed a UTF-8 text chunk and return incremental deltas.
    pub fn feed(&mut self, text: &str) -> DeepseekV41Delta {
        let mut delta = DeepseekV41Delta::default();
        if self.phase == StreamPhase::Done || text.is_empty() {
            return delta;
        }
        self.buf.push_str(text);
        self.pump(&mut delta, false);
        delta
    }

    /// Finalize the stream at EOF, flushing any held bytes/text and closing open calls.
    /// Idempotent: subsequent calls return the cached result with empty `tail_*` fields.
    pub fn finish(&mut self, upstream_reason: &str) -> DeepseekV41Finished {
        let mut delta = DeepseekV41Delta::default();
        if self.finish_reason.is_none() {
            if !self.utf8_buf.is_empty() {
                self.utf8_buf.clear();
                self.buf.push('\u{fffd}');
            }
            self.pump(&mut delta, true);
            if let Some(inv) = self.active.take() {
                self.close_active_invoke(inv, &mut delta);
            }
            self.buf.clear();
            self.block_prefix.clear();
            self.phase = StreamPhase::Done;
            let reason = if !self.calls.is_empty() && matches!(upstream_reason, "stop" | "eos" | "") {
                "tool_calls".to_string()
            } else if upstream_reason.is_empty() || upstream_reason == "eos" {
                "stop".to_string()
            } else {
                upstream_reason.to_string()
            };
            self.finish_reason = Some(reason);
        }
        let tool_calls = self
            .calls
            .iter()
            .map(|(id, name, args)| {
                let mut func = Dict::new();
                func.insert("name".into(), Value::Str(name.clone()));
                func.insert("arguments".into(), Value::Str(args.clone()));
                let mut entry = Dict::new();
                entry.insert("id".into(), Value::Str(id.clone()));
                entry.insert("type".into(), Value::str("function"));
                entry.insert("function".into(), Value::Dict(func));
                Value::Dict(entry)
            })
            .collect();
        DeepseekV41Finished {
            reasoning_content: self.reasoning_content.clone(),
            content: self.content.clone(),
            tool_calls,
            tail_reasoning_content: delta.reasoning_content,
            tail_content: delta.content,
            tail_tool_calls: delta.tool_calls,
            finish_reason: self.finish_reason.clone().unwrap_or_else(|| "stop".into()),
        }
    }

    /// The end marker in the pending text, unless the parser ignores it.
    fn find_eos(&self) -> Option<usize> {
        (!self.ignore_eos).then(|| self.buf.find(EOS)).flatten()
    }

    fn pump(&mut self, delta: &mut DeepseekV41Delta, finished: bool) {
        let offered = self.tools_enabled();
        loop {
            match self.phase {
                StreamPhase::Done => return,
                StreamPhase::Thinking | StreamPhase::Content => {
                    let thinking = self.phase == StreamPhase::Thinking;
                    let mode = if thinking { ProseMode::Thinking } else { ProseMode::Content };
                    let piece = self.prose.split(&self.buf, mode, offered, finished);
                    if thinking {
                        self.reasoning_content.push_str(&piece.ready);
                        delta.reasoning_content.push_str(&piece.ready);
                    } else {
                        self.content.push_str(&piece.ready);
                        delta.content.push_str(&piece.ready);
                    }
                    match piece.boundary {
                        Boundary::Text => {
                            self.buf.drain(..piece.cut);
                            return;
                        }
                        Boundary::Eos => {
                            self.buf.clear();
                            self.eos_seen = true;
                            self.phase = StreamPhase::Done;
                            return;
                        }
                        Boundary::ThinkEnd(after) => {
                            self.buf.drain(..after);
                            self.phase = StreamPhase::Content;
                        }
                        Boundary::Calls(after) => {
                            self.block_prefix = self.buf[piece.cut..after].to_string();
                            self.buf.drain(..after);
                            self.phase = StreamPhase::InCalls;
                        }
                    }
                }
                StreamPhase::InCalls => {
                    if !self.ignore_eos && !self.eos_seen {
                        let start = floor_char_boundary(&self.buf, self.eos_scan_from.saturating_sub(EOS.len()));
                        if let Some(rel) = self.buf[start..].find(EOS) {
                            self.buf.truncate(start + rel);
                            self.eos_seen = true;
                        }
                        self.eos_scan_from = self.buf.len();
                    }
                    let phase_changed = self.pump_calls(delta);
                    if phase_changed {
                        continue;
                    }
                    if self.eos_seen || finished {
                        if let Some(inv) = self.active.take() {
                            self.close_active_invoke(inv, delta);
                        }
                        if self.calls.is_empty() {
                            if !self.block_prefix.is_empty() {
                                self.content.push_str(&self.block_prefix);
                                delta.content.push_str(&self.block_prefix);
                                self.block_prefix.clear();
                            }
                            if !self.buf.is_empty() {
                                self.content.push_str(&self.buf);
                                delta.content.push_str(&self.buf);
                            }
                        }
                        self.buf.clear();
                        self.block_prefix.clear();
                        self.phase = StreamPhase::Done;
                    }
                    return;
                }
                StreamPhase::PostFallbackContent => {
                    if self.eos_seen {
                        if !self.buf.is_empty() {
                            self.content.push_str(&self.buf);
                            delta.content.push_str(&self.buf);
                            self.buf.clear();
                        }
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    if let Some(ep) = self.find_eos() {
                        if ep > 0 {
                            let piece = self.buf[..ep].to_string();
                            self.content.push_str(&piece);
                            delta.content.push_str(&piece);
                        }
                        self.buf.clear();
                        self.eos_seen = true;
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    let hold = if finished || self.ignore_eos { 0 } else { partial_suffix(&self.buf, EOS) };
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        let piece = self.buf[..emit].to_string();
                        self.content.push_str(&piece);
                        delta.content.push_str(&piece);
                        self.buf.drain(..emit);
                    }
                    if finished {
                        self.phase = StreamPhase::Done;
                    }
                    return;
                }
                StreamPhase::AfterCalls => {
                    if self.ignore_eos {
                        if !self.buf.is_empty() {
                            let piece = std::mem::take(&mut self.buf);
                            self.content.push_str(&piece);
                            delta.content.push_str(&piece);
                        }
                        if finished {
                            self.phase = StreamPhase::Done;
                        }
                        return;
                    }
                    if self.eos_seen || finished {
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    if self.find_eos().is_some() {
                        self.eos_seen = true;
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    let keep = partial_suffix(&self.buf, EOS);
                    let drop = self.buf.len() - keep;
                    if drop > 0 {
                        self.buf.drain(..drop);
                    }
                    return;
                }
            }
        }
    }

    /// Returns `true` when `self.phase` transitioned out of `InCalls` so `pump` should continue immediately.
    fn pump_calls(&mut self, delta: &mut DeepseekV41Delta) -> bool {
        loop {
            if let Some(from) = self.skip_param_from {
                let search_from = self.param_close_scan.max(from);
                match (
                    param_close(&self.buf, search_from),
                    block_tag(&self.buf, search_from, self.buf.len(), true),
                ) {
                    (Some(param), Some(block)) if block.start < param.start => {
                        self.skip_param_from = None;
                        self.scan_pos = block.start;
                        continue;
                    }
                    (Some(param), _) => {
                        self.skip_param_from = None;
                        self.param_close_scan = param.end;
                        self.scan_pos = param.end;
                        continue;
                    }
                    (None, Some(block)) => {
                        self.skip_param_from = None;
                        self.scan_pos = block.start;
                        continue;
                    }
                    (None, None) => {
                        self.param_close_scan =
                            floor_char_boundary(&self.buf, self.buf.len().saturating_sub(CLOSE_LOOKBACK)).max(from);
                        return false;
                    }
                }
            }
            if let Some(ref mut inv) = self.active {
                if let Some(param) = inv.pending_param.clone() {
                    let search_from = self.param_close_scan.max(param.end);
                    let Some(close) = param_close(&self.buf, search_from) else {
                        self.param_close_scan =
                            floor_char_boundary(&self.buf, self.buf.len().saturating_sub(PARAM_CLOSE_LOOKBACK))
                                .max(param.end);
                        return false;
                    };
                    let raw = &self.buf[param.end..close.start];
                    if inv.seen.insert(param.name.clone()) {
                        let lookup_name = inv.resolved.as_deref().unwrap_or(&inv.name);
                        let (prop, root) = self.tools.prop_with_root(lookup_name, &param.name);
                        let val = lenient_param_value(raw, param.is_string, prop, root);
                        let mut frag = String::new();
                        if write_arg_fragment(&mut frag, inv.arg_count == 0, &param.name, &val).is_ok() {
                            inv.arg_count += 1;
                            inv.args_text.push_str(&frag);
                            if let Some(idx) = inv.call_index {
                                self.calls[idx].2.push_str(&frag);
                                push_args_delta(&mut delta.tool_calls, idx, &frag);
                            }
                        }
                    }
                    inv.pending_param = None;
                    self.param_close_scan = close.end;
                    self.scan_pos = close.end;
                    continue;
                }
            }

            let (ev, resume_at) = next_structural_event_resume(&self.buf, self.scan_pos, Markers::default());
            let Some((event, _)) = ev else {
                self.scan_pos = resume_at;
                return false;
            };
            match event {
                BlockEvent::BlockClose(span) => {
                    if let Some(inv) = self.active.take() {
                        self.close_active_invoke(inv, delta);
                    }
                    if self.calls.is_empty() {
                        // Zero usable calls: emit full raw block verbatim and continue emitting trailing text.
                        if !self.block_prefix.is_empty() {
                            self.content.push_str(&self.block_prefix);
                            delta.content.push_str(&self.block_prefix);
                            self.block_prefix.clear();
                        }
                        let block_body = self.buf[..span.end].to_string();
                        self.content.push_str(&block_body);
                        delta.content.push_str(&block_body);
                        self.buf.drain(..span.end);
                        self.scan_pos = 0;
                        self.eos_scan_from = 0;
                        self.param_close_scan = 0;
                        self.skip_param_from = None;
                        self.phase = StreamPhase::PostFallbackContent;
                    } else {
                        self.block_prefix.clear();
                        self.buf.drain(..span.end);
                        self.scan_pos = 0;
                        self.eos_scan_from = 0;
                        self.param_close_scan = 0;
                        self.phase = StreamPhase::AfterCalls;
                    }
                    return true;
                }
                BlockEvent::InvokeOpen(head) => {
                    if let Some(prev) = self.active.take() {
                        self.close_active_invoke(prev, delta);
                    }
                    let resolved = self.tools.resolve(&head.name).map(str::to_string);
                    let call_index = resolved.as_ref().map(|rname| {
                        self.block_prefix.clear();
                        let idx = self.calls.len();
                        let id = new_call_id();
                        self.calls.push((id.clone(), rname.clone(), String::new()));
                        push_open_delta(&mut delta.tool_calls, idx, &id, rname);
                        idx
                    });
                    self.scan_pos = head.span.end;
                    self.active = Some(ActiveInvoke {
                        name: head.name,
                        resolved,
                        call_index,
                        seen: HashSet::new(),
                        arg_count: 0,
                        args_text: String::new(),
                        closed: false,
                        pending_param: None,
                    });
                }
                BlockEvent::InvokeClose(span) => {
                    if let Some(mut inv) = self.active.take() {
                        inv.closed = true;
                        self.close_active_invoke(inv, delta);
                    }
                    self.scan_pos = span.end;
                }
                BlockEvent::ParamOpen(head) => {
                    self.scan_pos = head.end;
                    self.param_close_scan = head.end;
                    if let Some(inv) = self.active.as_mut() {
                        inv.pending_param = Some(head);
                    } else {
                        self.skip_param_from = Some(head.end);
                    }
                }
            }
        }
    }

    fn close_active_invoke(&mut self, inv: ActiveInvoke, delta: &mut DeepseekV41Delta) {
        if let Some(idx) = inv.call_index {
            let tail = if inv.arg_count == 0 { "{}" } else { "}" };
            self.calls[idx].2.push_str(tail);
            push_args_delta(&mut delta.tool_calls, idx, tail);
        }
    }
}

fn drain_utf8_prefix(buf: &mut Vec<u8>) -> String {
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
                    out.push_str(std::str::from_utf8(&buf[..valid]).expect("validated UTF-8 prefix"));
                    buf.drain(..valid);
                }
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{fffd}');
                        buf.drain(..bad);
                    }
                    None => break,
                }
            }
        }
    }
    out
}

pub(super) fn push_open_delta(out: &mut Vec<Value>, index: usize, id: &str, name: &str) {
    let mut func = Dict::new();
    func.insert("name".into(), Value::str(name));
    func.insert("arguments".into(), Value::str(""));
    let mut item = Dict::new();
    item.insert("index".into(), Value::Int(index as i64));
    item.insert("id".into(), Value::str(id));
    item.insert("type".into(), Value::str("function"));
    item.insert("function".into(), Value::Dict(func));
    out.push(tool_calls_delta(item));
}

pub(super) fn push_args_delta(out: &mut Vec<Value>, index: usize, piece: &str) {
    if piece.is_empty() {
        return;
    }
    let mut func = Dict::new();
    func.insert("arguments".into(), Value::str(piece));
    let mut item = Dict::new();
    item.insert("index".into(), Value::Int(index as i64));
    item.insert("function".into(), Value::Dict(func));
    out.push(tool_calls_delta(item));
}

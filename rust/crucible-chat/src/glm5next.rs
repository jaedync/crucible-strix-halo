//! GLM-5.3-Flash (`glm5_next` / `Glm5NextForConditionalGeneration`) chat template preparation,
//! multimodal special token constants, and chunk-split invariant streaming `<think>` + `<tool_call>` parser.
//!
//! Verified against `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw` (`config.json`, `tokenizer_config.json`,
//! and `chat_template.jinja`):
//! - Model types: `glm5_next`, `glm5_next_text`, `glm5_next_vision`.
//! - Vocabulary size: `154880`; EOS token IDs: `[154820, 154827, 154829]`; pad token ID: `154820`.
//! - Prompt markers: `[gMASK]<sop>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`.
//! - Multimodal markers: `<|begin_of_image|>` (`154830`), image pad (`154854`), `<|end_of_image|>` (`154831`),
//!   `<|begin_of_video|>` (`154832`), video pad (`154855`), `<|end_of_video|>` (`154833`).
//! - Reasoning and tool-call format: `<think>...</think>` and
//!   `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>`.
use crate::pyjson::{self, DumpOptions, Duplicates, LoadOptions};
use crate::pystr;
use crate::tools::frame::{count_scan, delimited_end, find_counted, skip, strict_parameters, Definitions, Scan};
use crate::tools::output::{argument_value, call_value, pass_name, tool_calls_delta, unchecked, Soft};
use crate::tools::schema::{matches, resolve, types, TypeSet, WorkBudget};
use crate::tools::{dict_get, held_suffix, malformed, new_call_id, ToolResult, EMPTY_DICT};
use crate::value::{Dict, Value};
use crate::{Error, Result};

pub const MODEL_TYPE: &str = "glm5_next";
pub const TEXT_MODEL_TYPE: &str = "glm5_next_text";
pub const VISION_MODEL_TYPE: &str = "glm5_next_vision";
pub const ARCHITECTURE: &str = "Glm5NextForConditionalGeneration";

pub const VOCAB_SIZE: usize = 154_880;
pub const PAD_TOKEN_ID: u32 = 154_820;
pub const EOS_TOKEN_IDS: [u32; 3] = [154_820, 154_827, 154_829];

pub const IMAGE_START_TOKEN_ID: u32 = 154_830;
pub const IMAGE_END_TOKEN_ID: u32 = 154_831;
pub const VIDEO_START_TOKEN_ID: u32 = 154_832;
pub const VIDEO_END_TOKEN_ID: u32 = 154_833;
pub const IMAGE_TOKEN_ID: u32 = 154_854;
pub const VIDEO_TOKEN_ID: u32 = 154_855;

pub const ENDOFTEXT_TOKEN: &str = "<|endoftext|>";
pub const GMASK_TOKEN: &str = "[gMASK]";
pub const SOP_TOKEN: &str = "<sop>";
pub const EOP_TOKEN: &str = "<eop>";
pub const SYSTEM_TOKEN: &str = "<|system|>";
pub const USER_TOKEN: &str = "<|user|>";
pub const ASSISTANT_TOKEN: &str = "<|assistant|>";
pub const OBSERVATION_TOKEN: &str = "<|observation|>";
pub const BEGIN_OF_IMAGE: &str = "<|begin_of_image|>";
pub const END_OF_IMAGE: &str = "<|end_of_image|>";
pub const IMAGE_PLACEHOLDER: &str = "<|image|>";
pub const BEGIN_OF_VIDEO: &str = "<|begin_of_video|>";
pub const END_OF_VIDEO: &str = "<|end_of_video|>";
pub const VIDEO_PLACEHOLDER: &str = "<|video|>";

pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOL_CALL_START: &str = "<tool_call>";
pub const TOOL_CALL_END: &str = "</tool_call>";
pub const ARG_KEY_START: &str = "<arg_key>";
pub const ARG_KEY_END: &str = "</arg_key>";
pub const ARG_VALUE_START: &str = "<arg_value>";
pub const ARG_VALUE_END: &str = "</arg_value>";
pub const TOOL_RESPONSE_START: &str = "<tool_response>";
pub const TOOL_RESPONSE_END: &str = "</tool_response>";

const STOP_TAGS: [&str; 3] = [ENDOFTEXT_TOKEN, USER_TOKEN, OBSERVATION_TOKEN];
const THINK_DELIMS: [&str; 4] = [THINK_END, ENDOFTEXT_TOKEN, USER_TOKEN, OBSERVATION_TOKEN];
const CONTENT_DELIMS: [&str; 5] = [TOOL_CALL_START, THINK_START, ENDOFTEXT_TOKEN, USER_TOKEN, OBSERVATION_TOKEN];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JsonScan {
    At(usize),
    /// Reached end of input inside a JSON string with no pending escape sequence.
    OpenInString,
    /// Reached end of input outside a string or mid-escape (any next byte may finish or invalidate).
    OpenOutside,
    Invalid,
}

fn lstrip_pos(text: &str, pos: usize) -> usize {
    pos + (text[pos..].len() - pystr::lstrip(&text[pos..]).len())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EscapeState {
    None,
    Slash,
    Unicode(u8),
}

/// Incremental RFC 8259 structural scanner matching `json_end_strict` in O(1) amortized work per byte.
#[derive(Clone, Debug)]
struct StrictJsonCursor {
    pos: usize,
    stack: Vec<u8>,
    in_string: bool,
    escape: EscapeState,
    status: Option<JsonScan>,
}

impl StrictJsonCursor {
    fn new(start: usize) -> Self {
        Self { pos: start, stack: Vec::new(), in_string: false, escape: EscapeState::None, status: None }
    }

    fn advance_string_byte(&mut self, c: u8) -> Option<JsonScan> {
        match self.escape {
            EscapeState::Slash => {
                if c == b'u' {
                    self.escape = EscapeState::Unicode(4);
                } else if matches!(c, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    self.escape = EscapeState::None;
                } else {
                    return Some(JsonScan::Invalid);
                }
            }
            EscapeState::Unicode(rem) => {
                if !c.is_ascii_hexdigit() {
                    return Some(JsonScan::Invalid);
                }
                self.escape = if rem == 1 { EscapeState::None } else { EscapeState::Unicode(rem - 1) };
            }
            EscapeState::None => {
                if c == b'\\' {
                    self.escape = EscapeState::Slash;
                } else if c < 0x20 {
                    return Some(JsonScan::Invalid);
                } else if c == b'"' {
                    self.in_string = false;
                    if self.stack.is_empty() {
                        return Some(JsonScan::At(self.pos));
                    }
                }
            }
        }
        None
    }

    fn advance(&mut self, text: &str) -> JsonScan {
        if let Some(done) = self.status {
            return done;
        }
        let bytes = text.as_bytes();
        let start = self.pos;
        while self.pos < bytes.len() {
            let c = bytes[self.pos];
            self.pos += 1;
            let done = if self.in_string {
                self.advance_string_byte(c)
            } else {
                match c {
                    b'"' => { self.in_string = true; None }
                    b'{' => { self.stack.push(b'}'); None }
                    b'[' => { self.stack.push(b']'); None }
                    b'}' | b']' if self.stack.pop() != Some(c) => Some(JsonScan::Invalid),
                    b'}' | b']' if self.stack.is_empty() => Some(JsonScan::At(self.pos)),
                    b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r' | b':' | b',' | b'0'..=b'9' | b'-' | b'+' | b'.'
                    | b'e' | b'E' | b't' | b'r' | b'u' | b'f' | b'a' | b'l' | b's' | b'n' => None,
                    _ => Some(JsonScan::Invalid),
                }
            };
            if let Some(res) = done {
                count_scan(self.pos - start);
                self.status = Some(res);
                return res;
            }
        }
        count_scan(self.pos - start);
        if self.in_string && self.escape == EscapeState::None { JsonScan::OpenInString } else { JsonScan::OpenOutside }
    }
}

/// Strict RFC 8259 structural scan for an object, array, or string starting at `text[pos]`.
/// Rejecting invalid escapes, control bytes inside strings, mismatched delimiters, and non-JSON
/// bytes outside strings prevents unclosed raw values from scanning linearly across later arguments.
pub(crate) fn json_end_strict(text: &str, pos: usize) -> JsonScan {
    StrictJsonCursor::new(pos).advance(text)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NextArgPhase {
    SeekKeyOpen,
    SeekKeyClose,
    SeekValOpen,
    Found,
}

/// 3-state incremental cursor matching `has_next_argument` in O(1) amortized work per byte.
#[derive(Clone, Copy, Debug)]
struct NextArgCursor {
    pos: usize,
    phase: NextArgPhase,
}

impl NextArgCursor {
    fn new(start: usize) -> Self {
        Self { pos: start, phase: NextArgPhase::SeekKeyOpen }
    }

    fn advance(&mut self, text: &str, limit: usize) -> bool {
        let slice = &text[..limit];
        loop {
            match self.phase {
                NextArgPhase::Found => return true,
                NextArgPhase::SeekKeyOpen => {
                    if let Some(rel) = find_counted(&slice[self.pos..], ARG_KEY_START) {
                        self.pos += rel + ARG_KEY_START.len();
                        self.phase = NextArgPhase::SeekKeyClose;
                    } else {
                        let keep = held_suffix(slice, &[ARG_KEY_START]);
                        self.pos = self.pos.max(slice.len() - keep);
                        return false;
                    }
                }
                NextArgPhase::SeekKeyClose => {
                    if let Some(rel) = find_counted(&slice[self.pos..], ARG_KEY_END) {
                        self.pos += rel + ARG_KEY_END.len();
                        self.phase = NextArgPhase::SeekValOpen;
                    } else {
                        let keep = held_suffix(slice, &[ARG_KEY_END]);
                        self.pos = self.pos.max(slice.len() - keep);
                        return false;
                    }
                }
                NextArgPhase::SeekValOpen => {
                    let next = lstrip_pos(slice, self.pos);
                    count_scan(next - self.pos);
                    self.pos = next;
                    let tail = &slice[self.pos..];
                    if tail.starts_with(ARG_VALUE_START) {
                        self.phase = NextArgPhase::Found;
                        return true;
                    }
                    if ARG_VALUE_START.starts_with(tail) {
                        return false;
                    }
                    self.phase = NextArgPhase::SeekKeyOpen;
                }
            }
        }
    }
}

fn has_next_argument(slice: &str) -> bool {
    NextArgCursor::new(0).advance(slice, slice.len())
}

const MAX_BOUND_TAG: usize = if TOOL_CALL_END.len() > ARG_VALUE_END.len() {
    TOOL_CALL_END.len()
} else {
    ARG_VALUE_END.len()
};

/// Incremental bounded value-close scanner matching `find_bounded_close` in O(1) amortized work per byte.
#[derive(Clone, Copy, Debug)]
struct BoundedCloseCursor {
    floor: usize,
    scan: usize,
    call_end: Option<usize>,
}

fn scan_before(text: &str, floor: usize, scan: usize, primary: &str, blocker: &str) -> (Option<usize>, Option<usize>) {
    let from = text.floor_char_boundary(scan.saturating_sub(MAX_BOUND_TAG - 1)).max(floor);
    let hit = find_counted(&text[from..], primary).map(|r| from + r);
    let limit = hit.unwrap_or(text.len());
    let block = find_counted(&text[from..limit], blocker).map(|r| from + r);
    (hit, block)
}

impl BoundedCloseCursor {
    fn new(start: usize) -> Self {
        Self { floor: start, scan: start, call_end: None }
    }

    fn after_call_end(ce: usize) -> Self {
        Self { floor: ce, scan: ce, call_end: Some(ce) }
    }

    fn advance(&mut self, text: &str) -> Scan {
        if self.call_end.is_none() {
            let (val_end, ce) = scan_before(text, self.floor, self.scan, ARG_VALUE_END, TOOL_CALL_END);
            if let Some(c) = ce {
                (self.call_end, self.floor, self.scan) = (Some(c), c, c);
            } else if let Some(ve) = val_end {
                return Scan::At(ve);
            } else {
                self.scan = text.len();
                return Scan::Open;
            }
        }
        let (val_end, next_call) = scan_before(text, self.floor, self.scan, ARG_VALUE_END, TOOL_CALL_START);
        if next_call.is_some() {
            return Scan::Off;
        }
        if let Some(ve) = val_end {
            return Scan::At(ve);
        }
        self.scan = text.len();
        Scan::Open
    }
}

/// Single-pass scanner for `STOP_TAGS` (all three start with `"<|"`).
fn find_stop_tag(haystack: &str) -> Option<(usize, &'static str)> {
    let mut from = 0usize;
    while let Some(rel) = find_counted(&haystack[from..], "<|") {
        let pos = from + rel;
        let tail = &haystack[pos..];
        for &tag in &STOP_TAGS {
            if tail.starts_with(tag) {
                return Some((pos, tag));
            }
        }
        from = pos + 2;
    }
    None
}

/// Batch value-end finder for an already delimited `<tool_call>` body (`eof = true, need_call_end = false`).
fn batch_value_end(raw: &str) -> Option<usize> {
    let first = raw.find(ARG_VALUE_END)?;
    if !raw[first + ARG_VALUE_END.len()..].contains(ARG_VALUE_END) {
        return Some(first);
    }
    let start = skip(raw, 0);
    if !matches!(raw.as_bytes().get(start), Some(b'{' | b'[' | b'"')) {
        return Some(first);
    }
    let JsonScan::At(end) = json_end_strict(raw, start) else { return Some(first) };
    let close = skip(raw, end);
    if close <= first || !raw[close..].starts_with(ARG_VALUE_END) {
        return Some(first);
    }
    let bound = raw[..close].find(TOOL_CALL_END).map_or(first, |e| first.min(e));
    if has_next_argument(&raw[bound..close]) {
        return Some(first);
    }
    let tail = pystr::lstrip(&raw[close + ARG_VALUE_END.len()..]);
    if !(tail.is_empty() || tail.starts_with(ARG_KEY_START) || tail.starts_with(TOOL_CALL_END)) {
        return Some(first);
    }
    if pyjson::loads_with(&raw[start..end], strict_json_options()).is_ok() {
        Some(close)
    } else {
        Some(first)
    }
}

fn strict_value_close(text: &str, pos: usize, declared: TypeSet, eof: bool) -> Scan {
    let mut phase = if declared == TypeSet::STRING {
        StrictValPhase::Raw(BoundedCloseCursor::new(pos))
    } else {
        StrictValPhase::LeadSpace { pos }
    };
    advance_strict_val(text, pos, declared, eof, &mut phase)
}

fn strict_name_end(body: &str) -> Option<(usize, &'static str)> {
    [ARG_KEY_START, TOOL_CALL_END].iter().filter_map(|tag| body.find(tag).map(|i| (i, *tag))).min()
}

/// Schema-aware end of one `<tool_call>` body (starting right after `<tool_call>`).
/// Mirrors `tools::frame::call_end` and `tools::hy4_frame::call_end`.
pub(crate) fn tool_call_end(body: &str, definitions: &Definitions, b: &mut WorkBudget, eof: bool) -> ToolResult<Scan> {
    let Some((name_end, _)) = strict_name_end(body) else {
        return Ok(delimited_end(body, ARG_VALUE_START, ARG_VALUE_END).map_or(Scan::Open, Scan::At));
    };
    let name = pystr::strip(&body[..name_end]);
    let mut cursor = Glm5NextCallCursor::new(name, definitions, b, name_end)?;
    cursor.advance_with_eof(body, definitions, b, eof)
}

#[derive(Clone, Debug)]
enum StrictValPhase {
    LeadSpace { pos: usize },
    Json(StrictJsonCursor),
    Primitive { start: usize, pos: usize },
    TailSpace { pos: usize },
    Raw(BoundedCloseCursor),
}

#[derive(Clone, Debug)]
enum StrictStep {
    ExpectKeyOrEnd { index: usize },
    InKey { key_start: usize, scan: usize },
    ExpectValueOpen { key_start: usize, key_end: usize, pos: usize },
    InStrictValue { val_start: usize, declared: TypeSet, phase: StrictValPhase },
}

#[derive(Clone, Copy, Debug)]
enum DelimitedStep {
    OutsideValue { floor: usize, scan: usize },
    InsideValue { floor: usize, scan: usize, seen_end: Option<usize> },
}

#[derive(Clone, Debug)]
enum CallCursorMode {
    Strict { name: String, keys: Vec<String>, max_key_len: usize, step: StrictStep },
    Delimited(DelimitedStep),
}

/// Incremental O(N) cursor matching `tool_call_end(body, definitions, b, false)` without resetting `WorkBudget`.
#[derive(Clone, Debug)]
pub(crate) struct Glm5NextCallCursor {
    mode: CallCursorMode,
}

impl Glm5NextCallCursor {
    pub(crate) fn new(name: &str, definitions: &Definitions, b: &mut WorkBudget, name_end: usize) -> ToolResult<Self> {
        let mode = match strict_parameters(name, definitions, b)? {
            Some((properties, _)) => {
                let keys: Vec<String> = properties
                    .as_dict()
                    .map(|p| p.keys().cloned().collect())
                    .unwrap_or_default();
                let max_key_len = keys.iter().map(String::len).max().unwrap_or(0);
                CallCursorMode::Strict {
                    name: name.to_string(),
                    keys,
                    max_key_len,
                    step: StrictStep::ExpectKeyOrEnd { index: name_end },
                }
            }
            None => CallCursorMode::Delimited(DelimitedStep::OutsideValue { floor: 0, scan: 0 }),
        };
        Ok(Self { mode })
    }

    pub(crate) fn advance(&mut self, body: &str, definitions: &Definitions, b: &mut WorkBudget) -> ToolResult<Scan> {
        self.advance_with_eof(body, definitions, b, false)
    }

    fn advance_with_eof(
        &mut self,
        body: &str,
        definitions: &Definitions,
        b: &mut WorkBudget,
        eof: bool,
    ) -> ToolResult<Scan> {
        loop {
            match &mut self.mode {
                CallCursorMode::Strict { .. } => match self.step_strict(body, definitions, b, eof)? {
                    Scan::Off => {
                        self.mode = CallCursorMode::Delimited(DelimitedStep::OutsideValue { floor: 0, scan: 0 });
                    }
                    other => return Ok(other),
                },
                CallCursorMode::Delimited(step) => return Ok(step_delimited(body, step)),
            }
        }
    }

    fn step_strict(
        &mut self,
        body: &str,
        definitions: &Definitions,
        b: &mut WorkBudget,
        eof: bool,
    ) -> ToolResult<Scan> {
        let CallCursorMode::Strict { name, keys, max_key_len, step } = &mut self.mode else { unreachable!() };
        loop {
            match step {
                StrictStep::ExpectKeyOrEnd { index } => {
                    *index = lstrip_pos(body, *index);
                    let rest = &body[*index..];
                    if rest.starts_with(TOOL_CALL_END) {
                        return Ok(Scan::At(*index));
                    }
                    if rest.starts_with(ARG_KEY_START) {
                        let key_start = *index + ARG_KEY_START.len();
                        *step = StrictStep::InKey { key_start, scan: key_start };
                    } else if ARG_KEY_START.starts_with(rest) || TOOL_CALL_END.starts_with(rest) {
                        return Ok(Scan::Open);
                    } else {
                        return Ok(Scan::Off);
                    }
                }
                StrictStep::InKey { key_start, scan } => {
                    let from = body.floor_char_boundary(scan.saturating_sub(ARG_KEY_END.len() - 1)).max(*key_start);
                    if let Some(rel) = find_counted(&body[from..], ARG_KEY_END) {
                        let key_end = from + rel;
                        *step = StrictStep::ExpectValueOpen {
                            key_start: *key_start,
                            key_end,
                            pos: key_end + ARG_KEY_END.len(),
                        };
                    } else {
                        *scan = body.len();
                        let rem = &body[*key_start..];
                        if rem.len() > *max_key_len + ARG_KEY_END.len() {
                            return Ok(Scan::Off);
                        }
                        let partial = keys.iter().any(|k| {
                            k.starts_with(rem)
                                || rem.strip_prefix(k.as_str()).is_some_and(|tail| ARG_KEY_END.starts_with(tail))
                        });
                        return Ok(if partial { Scan::Open } else { Scan::Off });
                    }
                }
                StrictStep::ExpectValueOpen { key_start, key_end, pos } => {
                    *pos = lstrip_pos(body, *pos);
                    let rest = &body[*pos..];
                    if !rest.starts_with(ARG_VALUE_START) {
                        return Ok(if ARG_VALUE_START.starts_with(rest) { Scan::Open } else { Scan::Off });
                    }
                    let key = &body[*key_start..*key_end];
                    let Some((properties, root)) = strict_parameters(name, definitions, b)? else {
                        return Ok(Scan::Off);
                    };
                    let Some(schema) = properties.get(key) else { return Ok(Scan::Off) };
                    let declared = types(schema, root, 0, b)?;
                    let val_start = *pos + ARG_VALUE_START.len();
                    let phase = if declared == TypeSet::STRING {
                        StrictValPhase::Raw(BoundedCloseCursor::new(val_start))
                    } else {
                        StrictValPhase::LeadSpace { pos: val_start }
                    };
                    *step = StrictStep::InStrictValue { val_start, declared, phase };
                }
                StrictStep::InStrictValue { val_start, declared, phase } => {
                    match advance_strict_val(body, *val_start, *declared, eof, phase) {
                        Scan::At(close) => *step = StrictStep::ExpectKeyOrEnd { index: close + ARG_VALUE_END.len() },
                        other => return Ok(other),
                    }
                }
            }
        }
    }
}

fn raw_or_off(phase: &mut StrictValPhase, val_start: usize, raw_allowed: bool) -> Option<Scan> {
    if raw_allowed {
        *phase = StrictValPhase::Raw(BoundedCloseCursor::new(val_start));
        None
    } else {
        Some(Scan::Off)
    }
}

fn advance_strict_val(
    body: &str,
    val_start: usize,
    declared: TypeSet,
    eof: bool,
    phase: &mut StrictValPhase,
) -> Scan {
    let raw_allowed = declared.is_empty() || declared.has("string");
    let bytes = body.as_bytes();
    loop {
        match phase {
            StrictValPhase::Raw(bounded) => return bounded.advance(body),
            StrictValPhase::LeadSpace { pos } => {
                let next = skip(body, *pos);
                count_scan(next - *pos);
                *pos = next;
                if *pos == body.len() {
                    return Scan::Open;
                }
                match bytes[*pos] {
                    b'{' if declared.is_empty() || declared.has("object") => *phase = StrictValPhase::Json(StrictJsonCursor::new(*pos)),
                    b'[' if declared.is_empty() || declared.has("array") => *phase = StrictValPhase::Json(StrictJsonCursor::new(*pos)),
                    b'"' if raw_allowed => *phase = StrictValPhase::Json(StrictJsonCursor::new(*pos)),
                    b'{' | b'[' | b'"' => if let Some(s) = raw_or_off(phase, val_start, raw_allowed) { return s; },
                    _ => *phase = StrictValPhase::Primitive { start: *pos, pos: *pos },
                }
            }
            StrictValPhase::Json(cursor) => match cursor.advance(body) {
                JsonScan::At(end) => *phase = StrictValPhase::TailSpace { pos: end },
                JsonScan::OpenInString | JsonScan::OpenOutside if raw_allowed && eof => {
                    *phase = StrictValPhase::Raw(BoundedCloseCursor::new(val_start));
                }
                JsonScan::OpenInString | JsonScan::OpenOutside => return Scan::Open,
                JsonScan::Invalid => if let Some(s) = raw_or_off(phase, val_start, raw_allowed) { return s; },
            },
            StrictValPhase::Primitive { start, pos } => {
                let before = *pos;
                while *pos < bytes.len() && b"0123456789+-.eEtruefalsn".contains(&bytes[*pos]) {
                    *pos += 1;
                }
                count_scan(*pos - before);
                if *pos == body.len() {
                    return Scan::Open;
                }
                if *pos == *start {
                    if let Some(s) = raw_or_off(phase, val_start, raw_allowed) { return s; }
                } else {
                    *phase = StrictValPhase::TailSpace { pos: *pos };
                }
            }
            StrictValPhase::TailSpace { pos } => {
                let next = skip(body, *pos);
                count_scan(next - *pos);
                *pos = next;
                if body[*pos..].starts_with(ARG_VALUE_END) {
                    let close = *pos;
                    if raw_allowed {
                        let first = find_counted(&body[val_start..close], ARG_VALUE_END).map_or(close, |r| val_start + r);
                        let bound = find_counted(&body[val_start..first], TOOL_CALL_END).map_or(first, |r| val_start + r);
                        if close > bound && has_next_argument(&body[bound..close]) {
                            *phase = StrictValPhase::Raw(BoundedCloseCursor::new(val_start));
                            continue;
                        }
                    }
                    return Scan::At(close);
                }
                if ARG_VALUE_END.starts_with(&body[*pos..]) {
                    if !(raw_allowed && eof) {
                        return Scan::Open;
                    }
                    *phase = StrictValPhase::Raw(BoundedCloseCursor::new(val_start));
                } else if let Some(s) = raw_or_off(phase, val_start, raw_allowed) {
                    return s;
                }
            }
        }
    }
}

fn step_delimited(body: &str, step: &mut DelimitedStep) -> Scan {
    loop {
        match *step {
            DelimitedStep::OutsideValue { floor, scan } => {
                let (open, end) = scan_before(body, floor, scan, ARG_VALUE_START, TOOL_CALL_END);
                if let Some(e) = end {
                    return Scan::At(e);
                } else if let Some(op) = open {
                    let v = op + ARG_VALUE_START.len();
                    *step = DelimitedStep::InsideValue { floor: v, scan: v, seen_end: None };
                } else {
                    *step = DelimitedStep::OutsideValue { floor, scan: body.len() };
                    return Scan::Open;
                }
            }
            DelimitedStep::InsideValue { floor, scan, seen_end: None } => {
                let (close, end) = scan_before(body, floor, scan, ARG_VALUE_END, TOOL_CALL_END);
                if let Some(e) = end {
                    *step = DelimitedStep::InsideValue { floor: e, scan: e, seen_end: Some(e) };
                } else if let Some(cl) = close {
                    let next = cl + ARG_VALUE_END.len();
                    *step = DelimitedStep::OutsideValue { floor: next, scan: next };
                } else {
                    *step = DelimitedStep::InsideValue { floor, scan: body.len(), seen_end: None };
                    return Scan::Open;
                }
            }
            DelimitedStep::InsideValue { floor, scan, seen_end: Some(e) } => {
                let (close, next_call) = scan_before(body, floor, scan, ARG_VALUE_END, TOOL_CALL_START);
                if next_call.is_some() {
                    return Scan::At(e);
                } else if let Some(cl) = close {
                    let next = cl + ARG_VALUE_END.len();
                    *step = DelimitedStep::OutsideValue { floor: next, scan: next };
                } else {
                    *step = DelimitedStep::InsideValue { floor, scan: body.len(), seen_end: Some(e) };
                    return Scan::Open;
                }
            }
        }
    }
}

/// True when `model_type` identifies a GLM-5.3-Flash (`glm5_next` or `glm5_next_text`) checkpoint.
pub fn is_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some(MODEL_TYPE | TEXT_MODEL_TYPE))
}

/// Map `RenderOptions` thinking switch and effort string to the effort value expected by
/// GLM-5.3-Flash's `chat_template.jinja` (`"low"`, `"high"`, or `"max"`).
pub fn map_reasoning_effort(enable_thinking: bool, effort_word: Option<&str>, reasoning_effort: &str) -> Result<Value> {
    let raw = effort_word.unwrap_or(reasoning_effort).trim();
    let mapped = match raw {
        "" | "xhigh" | "max" => "max",
        "medium" | "high" => "high",
        "none" | "minimal" | "off" | "low" => "low",
        other => return Err(Error::Value(format!("Unknown reasoning_effort: {other}"))),
    };
    if !enable_thinking {
        return Ok(Value::str("low"));
    }
    Ok(Value::str(mapped))
}

fn strict_json_options() -> LoadOptions {
    LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: true }
}

fn check_finite_json(value: &Value) -> std::result::Result<(), String> {
    match value {
        Value::Float(f) if !f.is_finite() => Err("tool call arguments must contain only finite JSON numbers".into()),
        Value::List(items) => {
            for item in items {
                check_finite_json(item)?;
            }
            Ok(())
        }
        Value::Dict(map) => {
            for (_, v) in map {
                check_finite_json(v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Return a copy of `messages` ready for GLM-5.3-Flash's `chat_template.jinja`:
/// - Parses OpenAI assistant `tool_calls[].function.arguments` JSON strings into `Value::Dict` objects
///   (required by `_args.items()` in `chat_template.jinja`).
/// - When `vision_enabled` is true, rewrites `image`/`image_url` content parts into
///   `<|begin_of_image|><|image|><|end_of_image|>` text parts so the multimodal image token (`154854`)
///   reaches the tokenizer instead of the text-only `<reminder>` fallback.
pub fn canonicalize_messages(messages: &[Value], vision_enabled: bool) -> Result<Vec<Value>> {
    messages.iter().map(|m| canonicalize_message(m, vision_enabled)).collect()
}

fn canonicalize_message(message: &Value, vision_enabled: bool) -> Result<Value> {
    let Some(map) = message.as_dict() else {
        return Ok(message.clone());
    };
    let role = map.get("role").and_then(Value::as_str);
    let mut out = map.clone();
    let mut changed = false;

    if role == Some("assistant") {
        if let Some(Value::List(calls)) = map.get("tool_calls") {
            let mut new_calls = Vec::with_capacity(calls.len());
            for tc in calls {
                new_calls.push(canonicalize_tool_call(tc)?);
            }
            out.insert("tool_calls".into(), Value::List(new_calls));
            changed = true;
        }
    }

    if vision_enabled {
        if let Some(Value::List(parts)) = map.get("content") {
            let mut new_parts = Vec::with_capacity(parts.len());
            let mut parts_changed = false;
            for item in parts {
                if let Some(item_map) = item.as_dict() {
                    match item_map.get("type").and_then(Value::as_str) {
                        Some("image" | "image_url") => {
                            let mut text_part = Dict::new();
                            text_part.insert("type".into(), Value::str("text"));
                            text_part.insert(
                                "text".into(),
                                Value::Str(format!("{BEGIN_OF_IMAGE}{IMAGE_PLACEHOLDER}{END_OF_IMAGE}")),
                            );
                            new_parts.push(Value::Dict(text_part));
                            parts_changed = true;
                            continue;
                        }
                        Some("video" | "video_url") => {
                            let mut text_part = Dict::new();
                            text_part.insert("type".into(), Value::str("text"));
                            text_part.insert(
                                "text".into(),
                                Value::Str(format!("{BEGIN_OF_VIDEO}{VIDEO_PLACEHOLDER}{END_OF_VIDEO}")),
                            );
                            new_parts.push(Value::Dict(text_part));
                            parts_changed = true;
                            continue;
                        }
                        _ => {}
                    }
                }
                new_parts.push(item.clone());
            }
            if parts_changed {
                out.insert("content".into(), Value::List(new_parts));
                changed = true;
            }
        }
    }

    if changed { Ok(Value::Dict(out)) } else { Ok(message.clone()) }
}

fn canonicalize_tool_call(tc: &Value) -> Result<Value> {
    let Some(tc_map) = tc.as_dict() else {
        return Ok(tc.clone());
    };
    let Some(Value::Dict(fn_map)) = tc_map.get("function") else {
        return Ok(tc.clone());
    };
    // A client can leave out the arguments of a function that takes none.
    let raw_args = fn_map.get("arguments").unwrap_or(&Value::Null);
    let parsed_args = match raw_args {
        Value::Null => Value::Dict(Dict::new()),
        Value::Dict(_) => {
            check_finite_json(raw_args).map_err(Error::Value)?;
            return Ok(tc.clone());
        }
        Value::Str(s) => {
            let trimmed = pystr::strip(s);
            if trimmed.is_empty() {
                Value::Dict(Dict::new())
            } else {
                match pyjson::loads_with(trimmed, strict_json_options()) {
                    Ok(v @ Value::Dict(_)) => {
                        check_finite_json(&v).map_err(Error::Value)?;
                        v
                    }
                    Ok(_) => return Err(Error::Value("tool call arguments must be an object".into())),
                    Err(e) => return Err(Error::Value(format!("tool call arguments must be valid JSON: {e}"))),
                }
            }
        }
        _ => return Err(Error::Value("tool call arguments must be an object".into())),
    };
    let mut new_fn = fn_map.clone();
    new_fn.insert("arguments".into(), parsed_args);
    let mut new_tc = tc_map.clone();
    new_tc.insert("function".into(), Value::Dict(new_fn));
    Ok(Value::Dict(new_tc))
}

/// Parsed `<tool_call>` function name and raw `(key, value)` pairs.
pub type RawToolCall<'a> = (&'a str, Vec<(&'a str, &'a str)>);

/// Split `<tool_call>` inner body `{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...`
/// into `(name, [(key, raw_value)])`.
pub fn split_tool_call_body(body: &str) -> std::result::Result<RawToolCall<'_>, String> {
    let body = pystr::strip(body);
    let (name_raw, mut rest) = match body.find(ARG_KEY_START) {
        Some(idx) => (&body[..idx], &body[idx..]),
        None => (body, ""),
    };
    let name = pystr::strip(name_raw);
    if name.is_empty() {
        return Err("missing function name inside <tool_call>".into());
    }
    let mut pairs = Vec::new();
    while !rest.is_empty() {
        rest = pystr::lstrip(rest);
        if rest.is_empty() {
            break;
        }
        if !rest.starts_with(ARG_KEY_START) {
            return Err("unexpected text between <arg_key> tags inside <tool_call>".into());
        }
        let after_key_open = &rest[ARG_KEY_START.len()..];
        let Some(key_end) = after_key_open.find(ARG_KEY_END) else {
            return Err("missing </arg_key> inside <tool_call>".into());
        };
        let key = &after_key_open[..key_end];
        let after_key = pystr::lstrip(&after_key_open[key_end + ARG_KEY_END.len()..]);
        if !after_key.starts_with(ARG_VALUE_START) {
            return Err("missing <arg_value> after </arg_key> inside <tool_call>".into());
        }
        let after_val_open = &after_key[ARG_VALUE_START.len()..];
        let Some(val_end) = batch_value_end(after_val_open) else {
            return Err("missing </arg_value> inside <tool_call>".into());
        };
        let raw_val = &after_val_open[..val_end];
        pairs.push((key, raw_val));
        rest = &after_val_open[val_end + ARG_VALUE_END.len()..];
    }
    Ok((name, pairs))
}

fn split_tool_call_body_for<'a>(
    body: &'a str,
    definitions: &Definitions,
    b: &mut WorkBudget,
) -> ToolResult<RawToolCall<'a>> {
    let body = pystr::strip(body);
    let (name_raw, mut rest) = match body.find(ARG_KEY_START) {
        Some(idx) => (&body[..idx], &body[idx..]),
        None => (body, ""),
    };
    let name = pystr::strip(name_raw);
    if name.is_empty() {
        return Err(malformed("missing function name inside <tool_call>", "parameter_tag"));
    }
    let strict_props = strict_parameters(name, definitions, b)?;
    let mut pairs = Vec::new();
    while !rest.is_empty() {
        rest = pystr::lstrip(rest);
        if rest.is_empty() {
            break;
        }
        if !rest.starts_with(ARG_KEY_START) {
            return Err(malformed("unexpected text between <arg_key> tags inside <tool_call>", "parameter_tag"));
        }
        let after_key_open = &rest[ARG_KEY_START.len()..];
        let Some(key_end) = after_key_open.find(ARG_KEY_END) else {
            return Err(malformed("missing </arg_key> inside <tool_call>", "parameter_tag"));
        };
        let key = &after_key_open[..key_end];
        let after_key = pystr::lstrip(&after_key_open[key_end + ARG_KEY_END.len()..]);
        if !after_key.starts_with(ARG_VALUE_START) {
            return Err(malformed("missing <arg_value> after </arg_key> inside <tool_call>", "parameter_tag"));
        }
        let after_val_open = &after_key[ARG_VALUE_START.len()..];
        let missing = || malformed("missing </arg_value> inside <tool_call>", "parameter_tag");
        let val_end = if let Some((properties, root)) = strict_props {
            if let Some(schema) = properties.get(key) {
                let declared = types(schema, root, 0, b)?;
                match strict_value_close(after_val_open, 0, declared, true) {
                    Scan::At(end) => end,
                    Scan::Open => return Err(missing()),
                    Scan::Off => after_val_open.find(ARG_VALUE_END).ok_or_else(missing)?,
                    Scan::Broken => unreachable!("strict_value_close does not return Broken"),
                }
            } else {
                batch_value_end(after_val_open).ok_or_else(missing)?
            }
        } else {
            batch_value_end(after_val_open).ok_or_else(missing)?
        };
        pairs.push((key, &after_val_open[..val_end]));
        rest = &after_val_open[val_end + ARG_VALUE_END.len()..];
    }
    Ok((name, pairs))
}

/// Schema-aware parser for `ToolOutput(Flavor::Glm5Next)` inside `crucible-server`.
pub fn parse_glm5next_function(
    block: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Value> {
    let (name, pairs) = split_tool_call_body_for(block, definitions, b)?;
    let definition = definitions.get(name);
    let strict = definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))));
    let mut soft = if strict { None } else { soft };
    if definition.is_none() {
        if pass_name(name) {
            unchecked(&mut soft, "unknown_function", "the function is not advertised.")?;
        } else {
            unchecked(&mut None, "unknown_function", "the function is not advertised.")?;
        }
    }
    let root = match definition {
        Some(d) => dict_get(d, "parameters", &EMPTY_DICT)?,
        None => &EMPTY_DICT,
    };
    let resolved = resolve(root, root, 0, b)?;
    let properties = match resolved {
        Value::Dict(_) => dict_get(resolved, "properties", &EMPTY_DICT)?,
        _ => &EMPTY_DICT,
    };
    let first = soft.as_ref().map_or(0, |s| s.len());
    let mut args = Dict::new();
    for (key, raw) in pairs {
        if args.contains_key(key) {
            return Err(malformed(&format!("duplicate argument {key:?}."), "duplicate_parameter"));
        }
        let schema = dict_get(properties, key, &EMPTY_DICT)?;
        // argument_value strips one framing newline at each end (Qwen form); wrap GLM-5 values so
        // intentional leading or trailing newlines inside <arg_value>...</arg_value> are preserved verbatim.
        let value = argument_value(&format!("\n{raw}\n"), schema, root, b, soft.as_deref_mut(), whole)?;
        args.insert(key.to_string(), value);
    }
    if !matches(&Value::Dict(args.clone()), root, root, b)? && soft.as_ref().is_none_or(|s| s.len() == first) {
        unchecked(&mut soft, "schema_mismatch", "arguments do not match the advertised object schema.")?;
    }
    call_value(new_call_id(), name, &args)
}

fn coerce_unschematized_arg(raw: &str) -> Value {
    let trimmed = pystr::strip(raw);
    if trimmed.is_empty() {
        return Value::Str(raw.to_string());
    }
    match pyjson::loads_with(trimmed, strict_json_options()) {
        Ok(v) if check_finite_json(&v).is_ok() => v,
        _ => Value::Str(raw.to_string()),
    }
}

fn parse_unschematized_call(body: &str) -> std::result::Result<(String, String), String> {
    let (name, pairs) = split_tool_call_body(body)?;
    let mut args = Dict::new();
    for (k, raw_v) in pairs {
        if args.contains_key(k) {
            return Err(format!("duplicate argument {k:?} inside <tool_call>"));
        }
        args.insert(k.to_string(), coerce_unschematized_arg(raw_v));
    }
    let json = pyjson::dumps_with(&Value::Dict(args), &DumpOptions::compact()).map_err(|e| e.to_string())?;
    Ok((name.to_string(), json))
}

/// Incremental deltas emitted by one `feed` or `feed_token` call on [`Glm5NextStreamParser`].
#[derive(Clone, Debug, Default)]
pub struct Glm5NextDelta {
    pub reasoning_content: String,
    pub content: String,
    /// OpenAI streaming delta objects: `{"tool_calls": [{"index": i, "id": ..., "type": "function", "function": ...}]}`.
    pub tool_calls: Vec<Value>,
}

/// Final accumulated result returned by [`Glm5NextStreamParser::finish`].
#[derive(Clone, Debug)]
pub struct Glm5NextFinished {
    pub reasoning_content: String,
    pub content: String,
    /// Final OpenAI assistant `tool_calls` array entries (`{"id": ..., "type": "function", "function": ...}`).
    pub tool_calls: Vec<Value>,
    pub tail_reasoning_content: String,
    pub tail_content: String,
    pub tail_tool_calls: Vec<Value>,
    pub malformed: Vec<String>,
    pub finish_reason: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserState {
    Thinking,
    Content,
    ToolCall,
    Stopped,
}

#[derive(Clone, Debug)]
struct ActiveJsonArg {
    end: usize,
    json_start: usize,
    plain_end: Option<usize>,
    json: StrictJsonCursor,
    next_arg: NextArgCursor,
    outer_end_scan: usize,
}

#[derive(Clone, Debug)]
enum CallScanState {
    WaitCallEnd { cursor: usize, end_scan: usize },
    ActiveJson(ActiveJsonArg),
    WaitPlainClose { end: usize, bounded: BoundedCloseCursor },
}

impl Default for CallScanState {
    fn default() -> Self {
        Self::WaitCallEnd { cursor: 0, end_scan: 0 }
    }
}

enum StepResult {
    Wait,
    FallbackPlain(usize),
    Advance(usize, usize),
}

impl CallScanState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn advance(&mut self, body: &str, eof: bool) -> Option<usize> {
        loop {
            match self {
                CallScanState::WaitCallEnd { cursor, end_scan } => {
                    let cur = *cursor;
                    let from = body.floor_char_boundary(end_scan.saturating_sub(TOOL_CALL_END.len() - 1)).max(cur);
                    let Some(rel) = find_counted(&body[from..], TOOL_CALL_END) else {
                        *end_scan = body.len();
                        return None;
                    };
                    let end = from + rel;
                    if let Some(at) = self.scan_args_to_end(body, cur, end, eof) {
                        return Some(at);
                    }
                    if matches!(self, CallScanState::ActiveJson(_)) {
                        return None;
                    }
                }
                CallScanState::ActiveJson(arg) => match Self::step_active_json(arg, body, eof) {
                    StepResult::Wait => return None,
                    StepResult::FallbackPlain(end) => {
                        *self = CallScanState::WaitPlainClose { end, bounded: BoundedCloseCursor::after_call_end(end) };
                    }
                    StepResult::Advance(end, next) if next > end => {
                        *self = CallScanState::WaitCallEnd { cursor: next, end_scan: next };
                    }
                    StepResult::Advance(end, next) => {
                        if let Some(at) = self.scan_args_to_end(body, next, end, eof) {
                            return Some(at);
                        }
                        if matches!(self, CallScanState::ActiveJson(_)) {
                            return None;
                        }
                    }
                },
                CallScanState::WaitPlainClose { end, bounded } => {
                    let end = *end;
                    match bounded.advance(body) {
                        Scan::At(close) => {
                            let next = close + ARG_VALUE_END.len();
                            *self = CallScanState::WaitCallEnd { cursor: next, end_scan: next };
                        }
                        Scan::Off => return Some(end),
                        Scan::Open | Scan::Broken => return None,
                    }
                }
            }
        }
    }

    fn scan_args_to_end(&mut self, body: &str, mut cursor: usize, end: usize, eof: bool) -> Option<usize> {
        while let Some(rel) = find_counted(&body[cursor..end], ARG_VALUE_START) {
            let val_start = cursor + rel + ARG_VALUE_START.len();
            let plain_before = find_counted(&body[val_start..end], ARG_VALUE_END).map(|r| val_start + r);
            let json_start = skip(body, val_start);
            if !matches!(body.as_bytes().get(json_start), Some(b'{' | b'[' | b'"')) {
                if let Some(first) = plain_before {
                    cursor = first + ARG_VALUE_END.len();
                    continue;
                }
                *self = CallScanState::WaitPlainClose { end, bounded: BoundedCloseCursor::after_call_end(end) };
                return None;
            }
            let boundary = plain_before.unwrap_or(end);
            let mut active = ActiveJsonArg {
                end,
                json_start,
                plain_end: plain_before,
                json: StrictJsonCursor::new(json_start),
                next_arg: NextArgCursor::new(boundary),
                outer_end_scan: 0,
            };
            match Self::step_active_json(&mut active, body, eof) {
                StepResult::Wait => {
                    *self = CallScanState::ActiveJson(active);
                    return None;
                }
                StepResult::FallbackPlain(e) => {
                    *self = CallScanState::WaitPlainClose { end: e, bounded: BoundedCloseCursor::after_call_end(e) };
                    return None;
                }
                StepResult::Advance(_, next) if next > end => {
                    *self = CallScanState::WaitCallEnd { cursor: next, end_scan: next };
                    return None;
                }
                StepResult::Advance(_, next) => cursor = next,
            }
        }
        Some(end)
    }

    fn step_active_json(arg: &mut ActiveJsonArg, body: &str, eof: bool) -> StepResult {
        let fallback = |arg: &ActiveJsonArg| match arg.plain_end {
            Some(first) => StepResult::Advance(arg.end, first + ARG_VALUE_END.len()),
            None => StepResult::FallbackPlain(arg.end),
        };
        let jend = match arg.json.advance(body) {
            JsonScan::At(end) => end,
            JsonScan::Invalid => return fallback(arg),
            JsonScan::OpenInString | JsonScan::OpenOutside => {
                return if eof || arg.next_arg.advance(body, body.len()) { fallback(arg) } else { StepResult::Wait };
            }
        };
        let close = skip(body, jend);
        if !body[close..].starts_with(ARG_VALUE_END) {
            return if !eof && ARG_VALUE_END.starts_with(&body[close..]) { StepResult::Wait } else { fallback(arg) };
        }
        if arg.plain_end.is_some_and(|first| close <= first) {
            return StepResult::Advance(arg.end, close + ARG_VALUE_END.len());
        }
        if arg.next_arg.advance(body, close) {
            return fallback(arg);
        }
        let after = lstrip_pos(body, close + ARG_VALUE_END.len());
        let tail = &body[after..];
        if tail.starts_with(TOOL_CALL_END) {
            // Immediate call terminator after this value.
        } else if tail.starts_with(ARG_KEY_START) {
            let scan_from = body.floor_char_boundary(arg.outer_end_scan.saturating_sub(TOOL_CALL_END.len() - 1)).max(after);
            if find_counted(&body[scan_from..], TOOL_CALL_END).is_none() {
                arg.outer_end_scan = body.len();
                return if eof { fallback(arg) } else { StepResult::Wait };
            }
        } else if !eof && (ARG_KEY_START.starts_with(tail) || TOOL_CALL_END.starts_with(tail)) {
            return StepResult::Wait;
        } else {
            return fallback(arg);
        }
        if pyjson::loads_with(&body[arg.json_start..jend], strict_json_options()).is_ok() {
            StepResult::Advance(arg.end, close + ARG_VALUE_END.len())
        } else {
            fallback(arg)
        }
    }
}

/// Incremental, chunk-split invariant streaming parser for GLM-5.3-Flash assistant outputs
/// (`<think>...</think>` reasoning + `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value></tool_call>`).
#[derive(Clone, Debug)]
pub struct Glm5NextStreamParser {
    state: ParserState,
    ignore_eos: bool,
    eos_seen: bool,
    finish_reason: Option<String>,
    buf: String,
    stop_scan_from: usize,
    call_scan: CallScanState,
    reasoning_content: String,
    content: String,
    tool_calls: Vec<Value>,
    malformed: Vec<String>,
}

impl Default for Glm5NextStreamParser {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Glm5NextStreamParser {
    /// Create a new streaming parser. Pass `starts_in_thinking = true` when the generation prompt ended with
    /// `<|assistant|><think>` (the default in GLM-5.3-Flash's `chat_template.jinja`).
    pub fn new(starts_in_thinking: bool) -> Self {
        Glm5NextStreamParser {
            state: if starts_in_thinking { ParserState::Thinking } else { ParserState::Content },
            ignore_eos: false,
            eos_seen: false,
            finish_reason: None,
            buf: String::new(),
            stop_scan_from: 0,
            call_scan: CallScanState::default(),
            reasoning_content: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            malformed: Vec::new(),
        }
    }

    pub fn with_ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.ignore_eos = ignore_eos;
        self
    }

    pub fn stopped(&self) -> bool {
        self.eos_seen
    }

    pub fn feed(&mut self, text: &str) -> Glm5NextDelta {
        self.feed_token(None, text)
    }

    pub fn feed_token(&mut self, token_id: Option<u32>, text: &str) -> Glm5NextDelta {
        let mut delta = Glm5NextDelta::default();
        if self.state == ParserState::Stopped {
            return delta;
        }
        let is_eos = token_id.is_some_and(|id| EOS_TOKEN_IDS.contains(&id));
        if self.ignore_eos && is_eos {
            let trimmed = STOP_TAGS.iter().find_map(|tag| text.strip_suffix(tag)).unwrap_or(text);
            self.buf.push_str(trimmed);
        } else {
            self.buf.push_str(text);
            if is_eos && !STOP_TAGS.iter().any(|t| text.contains(t)) {
                self.buf.push_str(ENDOFTEXT_TOKEN);
            }
        }
        self.pump(&mut delta, false);
        delta
    }

    pub fn finish(&mut self, upstream_reason: &str) -> Glm5NextFinished {
        let mut tail = Glm5NextDelta::default();
        if self.finish_reason.is_none() {
            self.pump(&mut tail, true);
            let remaining = std::mem::take(&mut self.buf);
            match self.state {
                ParserState::Thinking if !remaining.is_empty() => {
                    self.reasoning_content.push_str(&remaining);
                    tail.reasoning_content.push_str(&remaining);
                }
                ParserState::Content if !remaining.is_empty() => {
                    self.content.push_str(&remaining);
                    tail.content.push_str(&remaining);
                }
                ParserState::ToolCall => {
                    // Always diagnose an open <tool_call> at EOF even when zero body bytes followed it.
                    self.malformed.push("unterminated <tool_call> block at end of generation".into());
                }
                ParserState::Thinking | ParserState::Content | ParserState::Stopped => {}
            }
            self.state = ParserState::Stopped;
            let reason = if !self.tool_calls.is_empty() && matches!(upstream_reason, "stop" | "eos" | "") {
                "tool_calls".to_string()
            } else if upstream_reason.is_empty() || upstream_reason == "eos" {
                "stop".to_string()
            } else {
                upstream_reason.to_string()
            };
            self.finish_reason = Some(reason);
        }
        Glm5NextFinished {
            reasoning_content: self.reasoning_content.clone(),
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
            tail_reasoning_content: tail.reasoning_content,
            tail_content: tail.content,
            tail_tool_calls: tail.tool_calls,
            malformed: self.malformed.clone(),
            finish_reason: self.finish_reason.clone().unwrap_or_else(|| "stop".into()),
        }
    }

    fn earliest_tag<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
        let mut best: Option<(usize, &'a str)> = None;
        for &tag in tags {
            if let Some(pos) = crate::tools::frame::find_counted(haystack, tag) {
                if best.is_none_or(|(bpos, _)| pos < bpos) {
                    best = Some((pos, tag));
                }
            }
        }
        best
    }

    fn pump(&mut self, delta: &mut Glm5NextDelta, eof: bool) {
        loop {
            match self.state {
                ParserState::Stopped => return,
                ParserState::Thinking => {
                    let delims: &[&str] = if self.ignore_eos { &[THINK_END] } else { &THINK_DELIMS };
                    if let Some((pos, tag)) = Self::earliest_tag(&self.buf, delims) {
                        if pos > 0 {
                            let chunk = &self.buf[..pos];
                            self.reasoning_content.push_str(chunk);
                            delta.reasoning_content.push_str(chunk);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == THINK_END {
                            self.state = ParserState::Content;
                            continue;
                        }
                        self.eos_seen = true;
                        self.buf.clear();
                        self.state = ParserState::Stopped;
                        return;
                    }
                    let keep = held_suffix(&self.buf, delims);
                    let emit = self.buf.len() - keep;
                    if emit > 0 {
                        let chunk = &self.buf[..emit];
                        self.reasoning_content.push_str(chunk);
                        delta.reasoning_content.push_str(chunk);
                        self.buf.drain(..emit);
                    }
                    return;
                }
                ParserState::Content => {
                    let delims: &[&str] =
                        if self.ignore_eos { &[TOOL_CALL_START, THINK_START] } else { &CONTENT_DELIMS };
                    if let Some((pos, tag)) = Self::earliest_tag(&self.buf, delims) {
                        if pos > 0 {
                            let chunk = &self.buf[..pos];
                            self.content.push_str(chunk);
                            delta.content.push_str(chunk);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TOOL_CALL_START {
                            self.state = ParserState::ToolCall;
                            self.stop_scan_from = 0;
                            self.call_scan.reset();
                            continue;
                        }
                        if tag == THINK_START {
                            self.state = ParserState::Thinking;
                            continue;
                        }
                        self.eos_seen = true;
                        self.buf.clear();
                        self.state = ParserState::Stopped;
                        return;
                    }
                    let keep = held_suffix(&self.buf, delims);
                    let emit = self.buf.len() - keep;
                    if emit > 0 {
                        let chunk = &self.buf[..emit];
                        self.content.push_str(chunk);
                        delta.content.push_str(chunk);
                        self.buf.drain(..emit);
                    }
                    return;
                }
                ParserState::ToolCall => {
                    if !self.step_tool_call(delta, eof) {
                        return;
                    }
                }
            }
        }
    }

    fn step_tool_call(&mut self, delta: &mut Glm5NextDelta, eof: bool) -> bool {
        let stop = if self.ignore_eos {
            None
        } else {
            let scan_from = self.stop_scan_from.min(self.buf.len());
            let found = find_stop_tag(&self.buf[scan_from..]).map(|(rel, tag)| (scan_from + rel, tag));
            if found.is_none() {
                let keep = held_suffix(&self.buf, &STOP_TAGS);
                self.stop_scan_from = self.buf.len() - keep;
            }
            found
        };
        let body = if let Some((pos, _)) = stop {
            &self.buf[..pos]
        } else if eof || self.ignore_eos {
            self.buf.as_str()
        } else {
            // Hold a partial STOP_TAGS prefix out of `body` so `body.len()` stays monotonic if a stop tag completes.
            let keep = held_suffix(&self.buf, &STOP_TAGS);
            &self.buf[..self.buf.len() - keep]
        };
        let at_eof = eof || stop.is_some();
        let end = self.call_scan.advance(body, at_eof).map(|i| (i, TOOL_CALL_END));
        let Some((pos, tag)) = stop.into_iter().chain(end).min_by_key(|(i, _)| *i) else {
            return false;
        };
        let body = self.buf[..pos].to_string();
        self.buf.drain(..pos + tag.len());
        self.stop_scan_from = 0;
        self.call_scan.reset();
        if tag == TOOL_CALL_END {
            self.record_tool_call(&body, delta);
            self.state = ParserState::Content;
            return true;
        }
        self.malformed.push("unterminated <tool_call> before end-of-turn token".into());
        self.eos_seen = true;
        self.buf.clear();
        self.state = ParserState::Stopped;
        false
    }

    fn record_tool_call(&mut self, body: &str, delta: &mut Glm5NextDelta) {
        match parse_unschematized_call(body) {
            Ok((name, args_json)) => {
                let index = self.tool_calls.len() as i64;
                let id = new_call_id();
                let mut func = Dict::new();
                func.insert("name".into(), Value::Str(name));
                func.insert("arguments".into(), Value::Str(args_json));

                let mut entry = Dict::new();
                entry.insert("id".into(), Value::Str(id.clone()));
                entry.insert("type".into(), Value::str("function"));
                entry.insert("function".into(), Value::Dict(func.clone()));
                self.tool_calls.push(Value::Dict(entry));

                let mut item = Dict::new();
                item.insert("index".into(), Value::Int(index));
                item.insert("id".into(), Value::Str(id));
                item.insert("type".into(), Value::str("function"));
                item.insert("function".into(), Value::Dict(func));
                delta.tool_calls.push(tool_calls_delta(item));
            }
            Err(err) => {
                self.malformed.push(err);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_glm5next_model_types_and_constants() {
        assert!(is_model_type(Some("glm5_next")));
        assert!(is_model_type(Some("glm5_next_text")));
        assert!(!is_model_type(Some("glm5_next_vision")));
        assert!(!is_model_type(Some("qwen4_moe")));
        assert!(!is_model_type(None));
        assert_eq!(EOS_TOKEN_IDS, [154_820, 154_827, 154_829]);
        assert_eq!(IMAGE_TOKEN_ID, 154_854);
        assert_eq!(VIDEO_TOKEN_ID, 154_855);
    }

    #[test]
    fn stream_parser_with_ignore_eos_continues_past_eos_tokens() {
        for eos in EOS_TOKEN_IDS {
            let mut normal = Glm5NextStreamParser::new(false);
            let _ = normal.feed_token(Some(100), "hi");
            let _ = normal.feed_token(Some(eos), "");
            let after = normal.feed_token(Some(101), " dropped");
            assert!(normal.stopped(), "eos={eos}");
            assert!(after.content.is_empty(), "eos={eos}");
        }

        let mut parser = Glm5NextStreamParser::new(true).with_ignore_eos(true);
        let mut reasoning = String::new();
        let mut content = String::new();
        for (id, text) in [
            (Some(100), "plan"),
            (Some(EOS_TOKEN_IDS[0]), ""),
            (Some(101), " more"),
            (Some(EOS_TOKEN_IDS[0]), ENDOFTEXT_TOKEN),
            (Some(102), " still"),
            (Some(EOS_TOKEN_IDS[1]), USER_TOKEN),
            (Some(103), "</think>Hello"),
            (Some(EOS_TOKEN_IDS[0]), "\u{FFFD}<|endoftext|>"),
            (Some(104), " world"),
            (Some(EOS_TOKEN_IDS[2]), OBSERVATION_TOKEN),
            (Some(105), "!"),
        ] {
            let delta = parser.feed_token(id, text);
            reasoning.push_str(&delta.reasoning_content);
            content.push_str(&delta.content);
        }
        // Literal stop-tag text without an EOS token ID stays literal content and does not stop.
        let lit = parser.feed(ENDOFTEXT_TOKEN);
        content.push_str(&lit.content);
        // Open <tool_call> block with decoded and empty EOS tokens must complete without malformed errors.
        let mut tool_calls = Vec::new();
        for (id, text) in [
            (Some(106), "<tool_call>read<arg_key>path</arg_key><arg_value>foo"),
            (Some(EOS_TOKEN_IDS[0]), ENDOFTEXT_TOKEN),
            (Some(EOS_TOKEN_IDS[1]), ""),
            (Some(107), ".txt</arg_value></tool_call>"),
            (Some(108), " done"),
        ] {
            let delta = parser.feed_token(id, text);
            content.push_str(&delta.content);
            tool_calls.extend(delta.tool_calls);
        }
        assert!(!parser.stopped());
        let done = parser.finish("length");
        reasoning.push_str(&done.tail_reasoning_content);
        content.push_str(&done.tail_content);
        assert_eq!(done.finish_reason, "length");
        assert!(done.malformed.is_empty(), "unexpected malformed: {:?}", done.malformed);
        assert_eq!(reasoning, "plan more still");
        assert_eq!(content, format!("Hello\u{FFFD} world!{ENDOFTEXT_TOKEN} done"));
        assert_eq!(done.reasoning_content, "plan more still");
        assert_eq!(done.content, format!("Hello\u{FFFD} world!{ENDOFTEXT_TOKEN} done"));
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(done.tool_calls.len(), 1);
        assert_eq!(
            done.tool_calls[0].get("function").and_then(|f| f.get("name")).and_then(Value::as_str),
            Some("read")
        );
        assert_eq!(
            done.tool_calls[0].get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str),
            Some(r#"{"path":"foo.txt"}"#)
        );
    }

    #[test]
    fn step_tool_call_ignores_stop_tags_when_ignore_eos_is_true() {
        for tag in STOP_TAGS {
            let input = format!("<tool_call>read<arg_key>path</arg_key><arg_value>a{tag}b</arg_value></tool_call>");

            // With ignore_eos == false, STOP_TAGS inside an open <tool_call> terminate the call as malformed.
            let mut strict_eos = Glm5NextStreamParser::new(false);
            for ch in input.chars() {
                let _ = strict_eos.feed(&ch.to_string());
            }
            assert!(strict_eos.stopped(), "tag={tag}");
            let strict_done = strict_eos.finish("stop");
            assert!(strict_done.tool_calls.is_empty(), "tag={tag}");
            assert!(!strict_done.malformed.is_empty(), "tag={tag}");

            // With ignore_eos == true, step_tool_call skips STOP_TAGS scanning and preserves the tag verbatim.
            let mut ignored = Glm5NextStreamParser::new(false).with_ignore_eos(true);
            for ch in input.chars() {
                let _ = ignored.feed(&ch.to_string());
            }
            assert!(!ignored.stopped(), "tag={tag}");
            let done = ignored.finish("length");
            assert!(done.malformed.is_empty(), "tag={tag}: {:?}", done.malformed);
            assert_eq!(done.tool_calls.len(), 1, "tag={tag}");
            assert_eq!(
                done.tool_calls[0].get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str),
                Some(format!(r#"{{"path":"a{tag}b"}}"#).as_str()),
                "tag={tag}"
            );
        }
    }
}

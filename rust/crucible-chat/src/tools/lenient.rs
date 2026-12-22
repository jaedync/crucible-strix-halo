//! Calls of a request without a call grammar (Flash-Next, Qwen4, GLM-5.3 and DeepSeek-V4.1).
//! One reader serves both stream modes: prose goes out as it comes, and a call goes out whole after it validates.
//! The first malformed call ends the calls: its text and all text after it are content.
//! A step without the end of the output decides only what no later text can change, so the splits do not matter.
use super::super::fences::Lines;
use super::super::frame::{
    block_end, delimited_end, match_at, space_end, strict_parameters, strict_value_close, Scan, END, FUNCTION,
    FUNCTION_CLOSE, FUNCTION_OPEN, INVOKE_END, INVOKE_START, PARAMETER, PARAMETER_CLOSE, PARAMETER_OPEN, START,
};
use super::super::qwen4::parse_qwen4_function;
use super::super::schema::{json_value, matches, whole_numbers, WorkBudget};
use super::super::{dict_get, held_suffix, malformed, new_call_id, ToolError, ToolResult, EMPTY_DICT};
use super::{
    call_name, call_value, parse_function, pass_name, strict_json, tool_calls_delta, unchecked, Flavor, ToolOutput,
    CHECKPOINT, INVOKE,
};
use crate::deepseekv41::dsml;
use crate::glm5next::{self, JsonScan, ARG_VALUE_END};
use crate::pyjson;
use crate::pystr;
use crate::value::{Dict, Value};

#[path = "lenient_dsml.rs"]
mod dsml_calls;

const MAX_CALLS: usize = 128;
/// A short open call is read again for each piece. A longer one is read again only at an end tag and just after it, and
/// all its rereads together stay linear in its length. A read that is skipped here happens at the end of the output.
const REREAD: usize = 256;
const AFTER_TAG: usize = 16;
const WORK: usize = 16;
const FREE_WORK: usize = 1 << 16;

#[derive(Default)]
pub(super) struct Lenient {
    calls: Vec<Value>,
    /// The number of calls that went out as deltas.
    sent: usize,
    /// The content length at each call.
    sites: Vec<usize>,
    /// White space (or one closing fence) after a call: content only if prose follows.
    gap: Option<Gap>,
    /// The code blocks of the content (DeepSeek only).
    lines: Lines,
    /// The reason code of the malformed call that ended the calls.
    broken: Option<&'static str>,
    /// pending starts with a call (or a spelled DSML block) that is still open.
    waiting: bool,
    spelled: Option<Hold>,
    tag_at: usize,
    /// The bytes that the rereads of the open call took.
    work: usize,
    /// A policy fault can still refuse all calls: the content length at the first call, and the raw text from there.
    held: Option<(usize, String)>,
    prose_after_call: bool,
    /// Only the exact form of an advertised call counts.
    exact: bool,
    /// The text is no token stream, so DSML in it is spelled.
    literal: bool,
}

#[derive(Default)]
struct Gap {
    text: String,
    ticks: usize,
    /// White space follows the ticks.
    ended: bool,
}

impl Gap {
    /// Add text, and tell if the gap still holds nothing but white space and at most one closing fence.
    fn push(&mut self, text: &str, fence: bool) -> bool {
        self.text.push_str(text);
        for c in text.chars() {
            if pystr::is_space(c) {
                self.ended |= self.ticks > 0;
            } else if fence && c == '`' && !self.ended && self.ticks < 3 {
                self.ticks += 1;
            } else {
                return false;
            }
        }
        true
    }
}

/// A spelled DSML block that can still be a call. closed: it has its end tag, so any text after it settles it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Hold {
    at: usize,
    closed: bool,
}

impl Lenient {
    pub(super) fn for_reasoning(&mut self, constraint: bool) {
        self.exact = constraint;
        self.literal = true;
    }

    pub(super) fn sites(&self) -> &[usize] {
        &self.sites
    }

    pub(super) fn only_calls(&self) -> bool {
        self.broken.is_none() && !self.prose_after_call
    }
}

/// What is known of the end of the output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum End {
    Unknown,
    /// The model ended its turn: a complete call can lack its end tags.
    Turn,
    /// A token limit or a stop string cut the output.
    Cut,
}

enum Step {
    Wait,
    Prose(usize),
    Calls { calls: Vec<Value>, soft: Vec<&'static str>, end: usize },
    Broken(&'static str),
}

/// A function body in the checkpoint form.
enum Body {
    /// The body ends at end, and the text after it starts at next. closed: it has its </function>.
    Closed {
        end: usize,
        next: usize,
        closed: bool,
    },
    /// Only end tags can be missing after end.
    Tail {
        end: usize,
    },
    Open,
    Off(&'static str),
}

/// How a block writes its calls.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    /// The form of the model's template.
    Exact,
    /// Another form with all its end tags, such as JSON.
    Other,
    /// An end tag is missing.
    Unended,
}

fn blank(text: &str) -> bool {
    pystr::strip(text).is_empty()
}

/// A malformed call keeps its place until its end tag: a cut call is incomplete_call, whatever its form.
fn off(text: &str, from: usize, code: &'static str, end: End) -> Step {
    if delimited_end(&text[from..], PARAMETER_OPEN, PARAMETER_CLOSE).is_some() {
        Step::Broken(code)
    } else {
        cut(end)
    }
}

fn cut(end: End) -> Step {
    if end == End::Unknown {
        Step::Wait
    } else {
        Step::Broken("incomplete_call")
    }
}

/// Skip the separators between JSON calls. Models can write extra or trailing commas.
fn skip_commas(text: &str) -> &str {
    text.trim_start_matches([',', ' ', '\t', '\r', '\n'])
}

/// The items of a complete JSON array of calls, or the one object.
fn json_items(span: &str) -> ToolResult<Vec<&str>> {
    let Some(mut rest) = span.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else { return Ok(vec![span]) };
    let mut items = Vec::new();
    loop {
        rest = skip_commas(rest);
        if rest.is_empty() {
            return Ok(items);
        }
        match glm5next::json_end_strict(rest, 0) {
            JsonScan::At(close) if rest.starts_with('{') => items.push(&rest[..close]),
            _ => return Err(malformed("the call is not valid JSON.", "invalid_json")),
        }
        rest = &rest[items[items.len() - 1].len()..];
    }
}

/// The code of a failed parse. An Escape is a server fault, as in ToolOutput::checked_calls.
fn code_of(error: ToolError) -> ToolResult<&'static str> {
    match error {
        ToolError::Malformed { code, .. } => Ok(code),
        ToolError::Escape(_) => Err(error),
        _ => Ok("parameter_json"),
    }
}

/// The value close of a parameter. A cut value must not take its close from the next call.
fn plain_close(text: &str, from: usize) -> Scan {
    let close = text[from..].find(PARAMETER_CLOSE).map(|i| from + i);
    let end = text[from..].find(END).map(|i| from + i);
    if let Some(end) = end.filter(|&end| close.is_none_or(|close| end < close)) {
        let next = text[end..].find(START).map(|i| end + i);
        if next.is_some_and(|next| close.is_none_or(|close| next < close)) {
            return Scan::Broken;
        }
    }
    close.map_or(Scan::Open, Scan::At)
}

/// Where a GLM call ends that has no end tag: at the next call.
fn glm_next_call(body: &str) -> Option<usize> {
    body.match_indices(START).map(|(at, _)| at).find(|&at| glm_complete(&body[..at]))
}

fn glm_complete(body: &str) -> bool {
    let body = pystr::strip(body);
    body.ends_with(ARG_VALUE_END) || (!body.is_empty() && !body.contains('<'))
}

impl ToolOutput {
    pub(super) fn is_lenient(&self) -> bool {
        self.flavor != Flavor::Hy4 && !self.request.constraint
    }

    /// A policy fault of a later call refuses all calls, so none can go out before the end.
    fn policy_can_refuse(&self) -> bool {
        !self.request.parallel_tool_calls
            || self.request.tool_choice.as_str() == Some("none")
            || matches!(self.request.tool_choice, Value::Dict(_))
    }

    pub(super) fn lenient_feed(&mut self, text: &str) -> ToolResult<String> {
        let (before, old) = (self.content.len(), self.pending.len());
        self.pending.push_str(text);
        if self.lenient.waiting && !self.reread(old) {
            return Ok(String::new());
        }
        self.drain(End::Unknown)?;
        let shown = self.lenient.held.as_ref().map_or(self.content.len(), |(at, _)| *at);
        Ok(self.content.get(before..shown).unwrap_or_default().to_string())
    }

    /// The new text (from old on) can settle the open call.
    fn reread(&mut self, old: usize) -> bool {
        let length = self.pending.len();
        if length < REREAD {
            return true;
        }
        if self.lenient.spelled.is_some_and(|hold| hold.closed) {
            return !blank(&self.pending[old..]);
        }
        let from = self.pending.floor_char_boundary(old.saturating_sub(64));
        let tag = self.last_end_tag(from).filter(|&tag| tag > old);
        self.lenient.tag_at = tag.unwrap_or(self.lenient.tag_at);
        let near = tag.is_some() || length - self.lenient.tag_at <= AFTER_TAG;
        if !near || self.lenient.work > WORK * length + FREE_WORK {
            return false;
        }
        self.lenient.work += length;
        true
    }

    /// The index after the last tag of pending[from..] that can end a call.
    fn last_end_tag(&self, from: usize) -> Option<usize> {
        let text = &self.pending[from..];
        let tag = if self.flavor == Flavor::DeepseekV41 {
            dsml::last_block_close(text)
        } else {
            [END, START, INVOKE_END].iter().filter_map(|tag| text.rfind(tag).map(|i| i + tag.len())).max()
        };
        tag.map(|i| from + i)
    }

    fn show(&mut self, text: &str) {
        self.content.push_str(text);
        if self.flavor == Flavor::DeepseekV41 {
            self.lenient.lines.push(text);
        }
    }

    fn prose(&mut self, text: &str) {
        let Some(gap) = &mut self.lenient.gap else { return self.show(text) };
        if !gap.push(text, self.flavor == Flavor::DeepseekV41) {
            self.end_gap();
        }
    }

    fn end_gap(&mut self) {
        if let Some(gap) = self.lenient.gap.take() {
            self.lenient.prose_after_call |= !blank(&gap.text);
            self.show(&gap.text);
        }
    }

    /// Keep the raw text from the first call on: it is the content if the policy refuses the calls.
    fn note(&mut self, raw: &str) {
        if let Some((_, held)) = &mut self.lenient.held {
            held.push_str(raw);
        }
    }

    fn accept(&mut self, calls: Vec<Value>, soft: Vec<&'static str>, raw: &str) {
        if self.lenient.held.is_none() && self.policy_can_refuse() {
            self.lenient.held = Some((self.content.len(), String::new()));
        }
        self.note(raw);
        if self.lenient.gap.as_ref().is_some_and(|gap| gap.ticks > 0) {
            self.end_gap();
        }
        self.lenient.gap = Some(Gap::default());
        self.unchecked.extend(soft);
        self.lenient.sites.extend(calls.iter().map(|_| self.content.len()));
        self.lenient.calls.extend(calls);
        if self.stream.is_some() && self.lenient.held.is_none() {
            let deltas = self.unsent();
            self.deltas.extend(deltas);
        }
    }

    fn unsent(&mut self) -> Vec<Value> {
        let sent = std::mem::replace(&mut self.lenient.sent, self.lenient.calls.len());
        let calls = self.lenient.calls.iter().enumerate().skip(sent);
        calls
            .map(|(index, call)| {
                let mut item = Dict::new();
                item.insert("index".into(), Value::Int(index as i64));
                item.extend(call.as_dict().expect("a call is a dict").iter().map(|(k, v)| (k.clone(), v.clone())));
                tool_calls_delta(item)
            })
            .collect()
    }

    fn fail(&mut self, code: &'static str) {
        self.lenient.broken = Some(code);
        self.end_gap();
        self.invalid = Some(code.to_string());
    }

    fn drain(&mut self, end: End) -> ToolResult<()> {
        let (waited, length) = (std::mem::take(&mut self.lenient.waiting), self.pending.len());
        self.lenient.spelled = None;
        if self.flavor == Flavor::DeepseekV41 {
            self.drain_dsml(end)?;
        } else {
            self.drain_tags(end)?;
        }
        if self.lenient.waiting && (!waited || self.pending.len() != length) {
            self.lenient.work = 0;
            self.lenient.tag_at = self.last_end_tag(0).unwrap_or(0);
        }
        Ok(())
    }

    fn drain_tags(&mut self, end: End) -> ToolResult<()> {
        let mut text = std::mem::take(&mut self.pending);
        let mut at = 0;
        while at < text.len() {
            let marker = if self.lenient.broken.is_some() { None } else { self.first_call(&text, at) };
            let Some(marker) = marker else {
                let held = if self.lenient.broken.is_some() { 0 } else { self.held(&text[at..]) };
                let ready = if end == End::Unknown { text.len() - held } else { text.len() };
                self.note(&text[at..ready]);
                self.prose(&text[at..ready]);
                if end != End::Unknown && text[text.len() - held..].starts_with("<tool") {
                    self.fail("incomplete_call");
                }
                at = ready;
                break;
            };
            let step = self.read(&text, marker, end)?;
            let prose = if let Step::Prose(n) = step { marker + n } else { marker };
            self.note(&text[at..prose]);
            self.prose(&text[at..prose]);
            at = prose;
            match step {
                Step::Wait => {
                    self.lenient.waiting = true;
                    break;
                }
                Step::Prose(_) => {}
                Step::Calls { calls, .. } if self.lenient.calls.len() + calls.len() > MAX_CALLS => {
                    self.fail("too_many_calls")
                }
                Step::Calls { calls, soft, end } => {
                    self.accept(calls, soft, &text[marker..end]);
                    at = end;
                }
                Step::Broken(code) => self.fail(code),
            }
        }
        text.drain(..at);
        self.pending = text;
        Ok(())
    }

    /// The call at text[at..], which starts with a call tag.
    fn read(&self, text: &str, at: usize, end: End) -> ToolResult<Step> {
        if text[at..].starts_with(INVOKE_START) {
            return self.read_invoke(text, at, end);
        }
        let from = at + START.len();
        let body = space_end(text, from);
        let rest = &text[body..];
        let array = rest.strip_prefix('[').map(pystr::lstrip);
        if rest.starts_with('{') || array.is_some_and(|items| items.starts_with(['{', ']'])) {
            return self.read_json(text, from, end);
        }
        if array == Some("") {
            return Ok(cut(end));
        }
        if self.flavor == Flavor::Glm5Next {
            return self.read_glm(text, from, end);
        }
        if rest.starts_with(FUNCTION_OPEN) {
            self.read_functions(text, from, end)
        } else if FUNCTION_OPEN.starts_with(rest) {
            Ok(cut(end))
        } else {
            Ok(Step::Prose(START.len()))
        }
    }

    /// The calls of a block. A strict call, and any call under a grammar, needs the exact form. A call without all its
    /// end tags must fit its schema.
    fn calls_step(
        &self,
        parsed: ToolResult<Vec<Value>>,
        soft: Vec<&'static str>,
        end: usize,
        form: Form,
    ) -> ToolResult<Step> {
        let calls = match parsed {
            Ok(calls) => calls,
            Err(error) => return Ok(Step::Broken(code_of(error)?)),
        };
        let strict = |call: &Value| {
            let definition = call_name(call).and_then(|name| self.definitions.get(name));
            definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))))
        };
        if self.lenient.exact && soft.contains(&"unknown_function") {
            return Ok(Step::Broken("unknown_function"));
        }
        let exact = self.lenient.exact || calls.iter().any(strict);
        match form {
            Form::Other if exact => return Ok(Step::Broken("function_tag")),
            Form::Unended if exact || !soft.is_empty() => return Ok(Step::Broken("incomplete_call")),
            _ => {}
        }
        Ok(Step::Calls { calls, soft, end })
    }

    fn read_invoke(&self, text: &str, at: usize, end: End) -> ToolResult<Step> {
        let mut b = WorkBudget::new();
        Ok(match block_end(text, at, &self.definitions, &mut b, end != End::Unknown)? {
            Scan::At(close) => {
                let close = close + INVOKE_END.len();
                let mut soft = Vec::new();
                let call =
                    parse_function(&text[at..close], &self.definitions, &mut b, Some(&mut soft), &INVOKE, self.whole);
                self.calls_step(call.map(|call| vec![call]), soft, close, Form::Exact)?
            }
            Scan::Off => Step::Prose(INVOKE_START.len()),
            Scan::Open => Step::Wait,
            Scan::Broken => Step::Broken("parameter_tag"),
        })
    }

    fn function_body(&self, text: &str, at: usize) -> ToolResult<Body> {
        let mut b = WorkBudget::new();
        let Some((mut index, name)) = match_at(&FUNCTION, text, at) else {
            let open = !text[at + FUNCTION_OPEN.len()..].contains(['<', '>', '\r', '\n']);
            return Ok(if open { Body::Open } else { Body::Off("function_tag") });
        };
        let strict = strict_parameters(pystr::strip(name), &self.definitions, &mut b)?;
        loop {
            index = space_end(text, index);
            let rest = &text[index..];
            if rest.starts_with(FUNCTION_CLOSE) {
                return Ok(Body::Closed { end: index, next: index + FUNCTION_CLOSE.len(), closed: true });
            }
            if rest.starts_with(END) || rest.starts_with(START) {
                return Ok(Body::Closed { end: index, next: index, closed: false });
            }
            if FUNCTION_CLOSE.starts_with(rest) {
                return Ok(Body::Tail { end: index });
            }
            let Some((value, key)) = match_at(&PARAMETER, text, index) else {
                let name = rest.strip_prefix(PARAMETER_OPEN);
                let open = [PARAMETER_OPEN, END, START].iter().any(|tag| tag.starts_with(rest))
                    || name.is_some_and(|name| !name.contains(['<', '>', '\r', '\n']));
                return Ok(if open { Body::Open } else { Body::Off("parameter_tag") });
            };
            let property = strict.and_then(|(properties, root)| Some((properties.get(key)?, root)));
            let close = match property {
                Some((property, root)) => strict_value_close(text, value, property, root, &mut b)?,
                None => Scan::Off,
            };
            match if close == Scan::Off { plain_close(text, value) } else { close } {
                Scan::At(close) => index = close + PARAMETER_CLOSE.len(),
                Scan::Broken => return Ok(Body::Off("incomplete_call")),
                _ => return Ok(Body::Open),
            }
        }
    }

    /// One or more function bodies between the call tags.
    fn read_functions(&self, text: &str, from: usize, end: End) -> ToolResult<Step> {
        let mut at = space_end(text, from);
        let (mut bodies, mut form) = (Vec::new(), Form::Exact);
        let stop = loop {
            let (body_end, next, closed) = match self.function_body(text, at)? {
                Body::Closed { end, next, closed } => (end, next, closed),
                Body::Tail { end: at_end } if end == End::Turn => (at_end, text.len(), false),
                Body::Tail { .. } | Body::Open => return Ok(cut(end)),
                Body::Off(code) => return Ok(off(text, from, code, end)),
            };
            bodies.push(&text[at..body_end]);
            if !closed {
                form = Form::Unended;
            } else if bodies.len() > 1 && form == Form::Exact {
                form = Form::Other;
            }
            let after = space_end(text, next);
            let rest = &text[after..];
            if rest.starts_with(END) {
                break after + END.len();
            }
            if rest.starts_with(FUNCTION_OPEN) {
                at = after;
                continue;
            }
            let tail = END.starts_with(rest);
            if tail || FUNCTION_OPEN.starts_with(rest) {
                if !tail || end != End::Turn {
                    return Ok(cut(end));
                }
                form = Form::Unended;
                break text.len();
            }
            form = Form::Unended;
            if rest.starts_with(START) {
                break next;
            }
            // Other text can still belong to the call. Only the end of the turn shows that its end tag is missing.
            let next_call = rest.find(START).unwrap_or(rest.len());
            if rest[..next_call].contains(END) {
                return Ok(Step::Broken("unexpected_text"));
            }
            if end != End::Turn {
                return Ok(cut(end));
            }
            if [FUNCTION_OPEN, FUNCTION_CLOSE, PARAMETER_OPEN, PARAMETER_CLOSE]
                .iter()
                .any(|t| rest[..next_call].contains(t))
            {
                return Ok(Step::Broken("parameter_tag"));
            }
            break next;
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        let calls = bodies
            .iter()
            .map(|body| {
                let block = format!("{body}{FUNCTION_CLOSE}");
                let soft = Some(&mut soft);
                match self.flavor {
                    Flavor::Qwen4 => parse_qwen4_function(&block, &self.definitions, &mut b, soft, self.whole),
                    _ => parse_function(&block, &self.definitions, &mut b, soft, &CHECKPOINT, self.whole),
                }
            })
            .collect();
        self.calls_step(calls, soft, stop, form)
    }

    /// JSON call objects, or arrays of them, between the call tags.
    fn read_json(&self, text: &str, from: usize, end: End) -> ToolResult<Step> {
        let (mut at, mut spans) = (from, Vec::new());
        let (stop, form) = loop {
            let rest = skip_commas(&text[at..]);
            at = text.len() - rest.len();
            if rest.starts_with(END) {
                break (at + END.len(), Form::Other);
            }
            if rest.starts_with(['{', '[']) {
                match glm5next::json_end_strict(text, at) {
                    JsonScan::At(close) => spans.push(&text[at..close]),
                    JsonScan::Invalid => return Ok(off(text, from, "invalid_json", end)),
                    JsonScan::OpenInString | JsonScan::OpenOutside => return Ok(cut(end)),
                }
                at += spans.last().expect("pushed above").len();
                continue;
            }
            if rest.starts_with(START) && !spans.is_empty() {
                break (at, Form::Unended);
            }
            if END.starts_with(rest) {
                if end != End::Turn || spans.is_empty() {
                    return Ok(cut(end));
                }
                break (text.len(), Form::Unended);
            }
            if START.starts_with(rest) {
                return Ok(cut(end));
            }
            return Ok(off(text, from, "unexpected_text", end));
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        self.calls_step(self.json_calls(&spans, &mut soft, &mut b), soft, stop, form)
    }

    fn json_calls(&self, spans: &[&str], soft: &mut Vec<&'static str>, b: &mut WorkBudget) -> ToolResult<Vec<Value>> {
        let mut calls = Vec::new();
        for span in spans {
            for item in json_items(span)? {
                if calls.len() == MAX_CALLS {
                    return Err(malformed("at most 128 calls are supported.", "too_many_calls"));
                }
                let (value, tainted) = pyjson::loads_report(item, strict_json())
                    .map_err(|_| malformed("the call is not valid JSON.", "invalid_json"))?;
                calls.push(self.json_call(&value, tainted, soft, b)?);
            }
        }
        if calls.is_empty() {
            return Err(malformed("the tool block holds no call.", "function_tag"));
        }
        Ok(calls)
    }

    fn json_call(
        &self,
        item: &Value,
        tainted: bool,
        soft: &mut Vec<&'static str>,
        b: &mut WorkBudget,
    ) -> ToolResult<Value> {
        let not_a_call = || malformed("expected a JSON object with a name and arguments.", "function_tag");
        // An unknown field can be an argument in the wrong place. The server does not drop it.
        let checked = |call: &'_ Dict, known: &[&str]| {
            let kind = call.get("type").is_none_or(|t| t.is_null() || t.as_str() == Some("function"));
            kind && call.keys().all(|key| known.contains(&key.as_str()))
        };
        let outer = item.as_dict().ok_or_else(not_a_call)?;
        let fields = match outer.get("function") {
            Some(Value::Dict(function)) if checked(outer, &["type", "id", "function"]) => function,
            Some(_) => return Err(not_a_call()),
            None => outer,
        };
        if !checked(fields, &["name", "arguments", "parameters", "id", "type"]) {
            return Err(not_a_call());
        }
        let name = fields.get("name").and_then(Value::as_str).map(pystr::strip).ok_or_else(not_a_call)?;
        let arguments = match (fields.get("arguments"), fields.get("parameters")) {
            (Some(_), Some(_)) => return Err(not_a_call()),
            (given, other) => given.or(other).unwrap_or(&Value::Null),
        };
        let not_an_object = || malformed("function arguments must be a JSON object.", "non_object_args");
        let (arguments, tainted) = match arguments {
            Value::Null => (Value::Dict(Dict::new()), false),
            Value::Str(text) if blank(text) => (Value::Dict(Dict::new()), false),
            Value::Str(text) => pyjson::loads_report(text, strict_json()).map_err(|_| not_an_object())?,
            other => (other.clone(), tainted),
        };
        json_value(&arguments, tainted, 0)?;
        let arguments = if self.whole { whole_numbers(&arguments) } else { arguments };
        let Value::Dict(fields) = &arguments else { return Err(not_an_object()) };
        let definition = self.definitions.get(name);
        let strict = definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))));
        let mut pass = (!strict && (definition.is_some() || pass_name(name))).then_some(soft);
        match definition {
            None => unchecked(&mut pass, "unknown_function", "the function is not advertised.")?,
            Some(definition) => {
                let schema = dict_get(definition, "parameters", &EMPTY_DICT)?;
                if !matches(&arguments, schema, schema, b)? {
                    unchecked(&mut pass, "schema_mismatch", "arguments do not match the advertised object schema.")?;
                }
            }
        }
        call_value(new_call_id(), name, fields)
    }

    fn read_glm(&self, text: &str, from: usize, end: End) -> ToolResult<Step> {
        let body = &text[from..];
        // A name holds no white space: text such as "<tool_call> opens a call" is prose.
        if pystr::strip(body.split('<').next().unwrap_or("")).contains(char::is_whitespace) {
            return Ok(Step::Prose(START.len()));
        }
        let mut b = WorkBudget::new();
        let mut parse = |block: &str, stop: usize, form: Form| {
            let mut soft = Vec::new();
            let call = glm5next::parse_glm5next_function(block, &self.definitions, &mut b, Some(&mut soft), self.whole);
            self.calls_step(call.map(|call| vec![call]), soft, stop, form)
        };
        let scan = glm5next::tool_call_end(body, &self.definitions, &mut WorkBudget::new(), end != End::Unknown)?;
        let step = match scan {
            Scan::At(close) => parse(&body[..close], from + close + END.len(), Form::Exact)?,
            _ => cut(end),
        };
        if !matches!(step, Step::Broken(_)) {
            return Ok(step);
        }
        let limit = if let Scan::At(close) = scan { close } else { body.len() };
        if let Some(next) = glm_next_call(&body[..limit]) {
            return parse(&body[..next], from + next, Form::Unended);
        }
        if end == End::Turn && !matches!(scan, Scan::At(_)) {
            let whole = &body[..body.len() - held_suffix(body, &[END])];
            if glm_complete(whole) {
                return parse(whole, text.len(), Form::Unended);
            }
        }
        Ok(step)
    }

    /// True inside a call that lacks more than its end tags.
    pub(super) fn lenient_open_call(&self) -> ToolResult<bool> {
        if !self.lenient.waiting || self.lenient.spelled.is_some() {
            return Ok(false);
        }
        let read = |end| match self.flavor {
            Flavor::DeepseekV41 => self.read_dsml(end),
            _ => self.read(&self.pending, 0, end),
        };
        Ok(matches!(read(End::Unknown)?, Step::Wait) && matches!(read(End::Turn)?, Step::Broken(_)))
    }

    /// Read the rest of the output and apply the request's tool policy.
    pub(super) fn lenient_calls(&mut self, turn_ended: bool) -> ToolResult<Vec<Value>> {
        self.drain(if turn_ended && !self.stopped { End::Turn } else { End::Cut })?;
        if self.lenient.gap.as_ref().is_some_and(|gap| matches!(gap.ticks, 1 | 2)) {
            self.end_gap();
        }
        self.lenient.gap = None;
        if self.lenient.calls.is_empty() {
            if let Some(code) = self.lenient.broken {
                return Err(malformed("the output holds no valid call.", code));
            }
        }
        if let Err(error) = self.check_policy(&self.lenient.calls) {
            if let Some((at, raw)) = self.lenient.held.take() {
                self.content.truncate(at);
                self.content.push_str(&raw);
            }
            self.lenient.calls.clear();
            self.lenient.sites.clear();
            return Err(error);
        }
        Ok(self.lenient.calls.clone())
    }

    pub(super) fn lenient_finish(&mut self, reason: &str) -> ToolResult<(Value, Vec<Value>, String)> {
        let calls = match self.lenient_calls(reason == "stop") {
            Ok(calls) => calls,
            Err(ToolError::Malformed { code, .. }) => {
                self.invalid = Some(code.to_string());
                Vec::new()
            }
            Err(other) => return Err(other),
        };
        self.fallback = self.invalid.is_some();
        let mut deltas = self.take_deltas();
        deltas.extend(self.unsent());
        // The token limit cut a later call. The turn is not complete, as for the native JSON families.
        let limited = reason == "length" && self.fallback;
        let reason = if calls.is_empty() || limited { reason } else { "tool_calls" };
        Ok((self.message(calls), deltas, reason.to_string()))
    }
}

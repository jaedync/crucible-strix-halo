//! Calls of a request without a call grammar (Flash-Next, Qwen4, GLM-5.3 and DeepSeek-V4.1).
//! One reader serves both stream modes: prose goes out as it comes, and a call goes out whole after it validates.
//! The first malformed call ends the calls: its text and all text after it are content.
//! A step without the end of the output decides only what no later text can change, so the splits do not matter.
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
use crate::deepseekv41::dsml::{self, Markers};
use crate::glm5next::{self, JsonScan, ARG_VALUE_END};
use crate::pyjson;
use crate::pystr;
use crate::value::{Dict, Value};

const MAX_CALLS: usize = 128;
/// An open call is read again after each tag and in the text that follows it, but not for each piece of a long value.
const REREAD: usize = 256;

#[derive(Default)]
pub(super) struct Lenient {
    calls: Vec<Value>,
    /// The number of calls that went out as deltas.
    sent: usize,
    /// White space (or one closing fence) after a call: content only if prose follows.
    gap: Option<String>,
    /// The reason code of the malformed call that ended the calls.
    broken: Option<&'static str>,
    /// pending starts with a call (or a spelled DSML block) that is still open.
    waiting: bool,
    spelled: bool,
    tag_at: usize,
    /// A policy fault can still refuse all calls: the content length at the first call, and the raw text from there.
    held: Option<(usize, String)>,
    prose_after_call: bool,
}

impl Lenient {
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
    Closed { end: usize, next: usize, closed: bool },
    /// Only end tags can be missing after end.
    Tail { end: usize },
    Open,
    Off(&'static str),
}

enum Spelled {
    None,
    Hold(usize),
    Calls(usize, Vec<Value>),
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

/// True if the line at the end of text is blank and no Markdown fence is open there.
fn at_free_line(before: &str, text: &str) -> bool {
    let all = format!("{before}{text}");
    let line = all.rfind('\n').map_or(0, |i| i + 1);
    let fences = all.lines().filter(|l| l.trim_start().starts_with("```") || l.trim_start().starts_with("~~~")).count();
    blank(&all[line..]) && fences % 2 == 0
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

    fn reread(&mut self, old: usize) -> bool {
        let from = self.pending.floor_char_boundary(old.saturating_sub(16));
        let new = &self.pending[from..];
        let tags = [END, START, FUNCTION_CLOSE, PARAMETER_CLOSE, INVOKE_END, ARG_VALUE_END, crate::deepseekv41::DSML];
        if tags.iter().any(|tag| new.contains(tag)) {
            self.lenient.tag_at = self.pending.len();
        }
        self.pending.len() - self.lenient.tag_at < REREAD
    }

    fn prose(&mut self, text: &str) {
        let Some(gap) = &mut self.lenient.gap else { return self.content.push_str(text) };
        gap.push_str(text);
        let fence = self.flavor == Flavor::DeepseekV41 && "```".starts_with(pystr::strip(gap));
        if !blank(gap) && !fence {
            self.end_gap();
        }
    }

    fn end_gap(&mut self) {
        if let Some(gap) = self.lenient.gap.take() {
            self.lenient.prose_after_call |= !blank(&gap);
            self.content.push_str(&gap);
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
        if self.lenient.gap.as_deref().is_some_and(|gap| !blank(gap)) {
            self.end_gap();
        }
        self.lenient.gap = Some(String::new());
        self.unchecked.extend(soft);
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
        self.lenient.spelled = false;
        if self.flavor == Flavor::DeepseekV41 {
            self.drain_dsml(end)?;
        } else {
            self.drain_tags(end)?;
        }
        if !waited || self.pending.len() != length {
            self.lenient.tag_at = self.pending.len();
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

    fn drain_dsml(&mut self, end: End) -> ToolResult<()> {
        while !self.pending.is_empty() {
            if self.lenient.broken.is_some() {
                let text = std::mem::take(&mut self.pending);
                self.note(&text);
                self.prose(&text);
                return Ok(());
            }
            let spelled = self.spelled(end)?;
            let tail = match &spelled {
                Spelled::Hold(at) | Spelled::Calls(at, _) => self.pending.split_off(*at),
                Spelled::None => String::new(),
            };
            let raw = self.lenient.held.is_some().then(|| self.pending.clone());
            let last = end != End::Unknown && matches!(spelled, Spelled::None);
            let (delta, opened) = self.dsml_prose.answer(&mut self.pending, last);
            if let Some(raw) = raw {
                self.note(&raw[..raw.len() - self.pending.len()]);
            }
            self.prose(&delta);
            self.pending.push_str(&tail);
            match spelled {
                Spelled::Hold(_) => {
                    self.lenient.waiting = true;
                    self.lenient.spelled = true;
                    return Ok(());
                }
                Spelled::Calls(_, calls) => {
                    let text = std::mem::take(&mut self.pending);
                    self.accept(calls, Vec::new(), &text);
                    return Ok(());
                }
                Spelled::None if !opened => return Ok(()),
                Spelled::None => {}
            }
            match self.read_dsml(end)? {
                Step::Calls { calls, .. } if self.lenient.calls.len() + calls.len() > MAX_CALLS => {
                    self.fail("too_many_calls")
                }
                Step::Calls { calls, soft, end } => {
                    let raw: String = self.pending.drain(..end).collect();
                    self.dsml_prose.skip(end);
                    self.accept(calls, soft, &raw);
                }
                Step::Broken(code) => self.fail(code),
                Step::Wait | Step::Prose(_) => {
                    self.lenient.waiting = true;
                    return Ok(());
                }
            }
        }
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
        if array == Some("") && end == End::Unknown {
            return Ok(Step::Wait);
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

    /// The calls of a block. A call without all its end tags stands only if it fits its schema and is not strict.
    fn calls_step(
        &self,
        parsed: ToolResult<Vec<Value>>,
        soft: Vec<&'static str>,
        end: usize,
        exact: bool,
    ) -> ToolResult<Step> {
        let calls = match parsed {
            Ok(calls) => calls,
            Err(error) => return Ok(Step::Broken(code_of(error)?)),
        };
        let strict = |call: &Value| {
            let definition = call_name(call).and_then(|name| self.definitions.get(name));
            definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))))
        };
        if !exact && (!soft.is_empty() || calls.iter().any(strict)) {
            return Ok(Step::Broken("incomplete_call"));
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
                self.calls_step(call.map(|call| vec![call]), soft, close, true)?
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
        let (mut bodies, mut exact) = (Vec::new(), true);
        let stop = loop {
            let (body_end, next, closed) = match self.function_body(text, at)? {
                Body::Closed { end, next, closed } => (end, next, closed),
                Body::Tail { end: at_end } if end == End::Turn => (at_end, text.len(), false),
                Body::Tail { .. } | Body::Open => return Ok(cut(end)),
                Body::Off(code) => return Ok(off(text, from, code, end)),
            };
            bodies.push(&text[at..body_end]);
            exact &= closed;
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
                exact = false;
                break text.len();
            }
            exact = false;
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
        self.calls_step(calls, soft, stop, exact)
    }

    /// JSON call objects, or arrays of them, between the call tags.
    fn read_json(&self, text: &str, from: usize, end: End) -> ToolResult<Step> {
        let (mut at, mut spans) = (from, Vec::new());
        let (stop, exact) = loop {
            let rest = skip_commas(&text[at..]);
            at = text.len() - rest.len();
            if rest.starts_with(END) {
                break (at + END.len(), true);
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
                break (at, false);
            }
            if END.starts_with(rest) {
                if end != End::Turn || spans.is_empty() {
                    return Ok(cut(end));
                }
                break (text.len(), false);
            }
            if START.starts_with(rest) {
                return Ok(cut(end));
            }
            return Ok(off(text, from, "unexpected_text", end));
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        self.calls_step(self.json_calls(&spans, &mut soft, &mut b), soft, stop, exact)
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
        let call = match item.get("function") {
            Some(function @ Value::Dict(_)) if item.get("name").is_none() => function,
            _ => item,
        };
        let fields = call.as_dict().ok_or_else(not_a_call)?;
        // An unknown field can be an argument in the wrong place. The server does not drop it.
        let known = ["name", "arguments", "parameters", "id", "type"];
        if fields.keys().any(|key| !known.contains(&key.as_str())) {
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
        let mut parse = |block: &str, stop: usize, exact: bool| {
            let mut soft = Vec::new();
            let call =
                glm5next::parse_glm5next_function(block, &self.definitions, &mut b, Some(&mut soft), self.whole);
            self.calls_step(call.map(|call| vec![call]), soft, stop, exact)
        };
        let scan = glm5next::tool_call_end(body, &self.definitions, &mut WorkBudget::new(), end != End::Unknown)?;
        let step = match scan {
            Scan::At(close) => parse(&body[..close], from + close + END.len(), true)?,
            _ => cut(end),
        };
        if !matches!(step, Step::Broken(_)) {
            return Ok(step);
        }
        let limit = if let Scan::At(close) = scan { close } else { body.len() };
        if let Some(next) = glm_next_call(&body[..limit]) {
            return parse(&body[..next], from + next, false);
        }
        if end == End::Turn && !matches!(scan, Scan::At(_)) {
            let whole = &body[..body.len() - held_suffix(body, &[END])];
            if glm_complete(whole) {
                return parse(whole, text.len(), false);
            }
        }
        Ok(step)
    }

    /// The DSML block at the start of pending.
    fn read_dsml(&self, end: End) -> ToolResult<Step> {
        let (text, markers) = (self.pending.as_str(), self.dsml_prose.markers());
        let stop = match dsml::block_extent(text, markers).0 {
            dsml::Extent::Closed(stop) => stop,
            dsml::Extent::Crossed => return Ok(Step::Broken("incomplete_call")),
            dsml::Extent::Open if end == End::Turn => text.len(),
            dsml::Extent::Open => return Ok(cut(end)),
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        let ends = Some(end == End::Turn);
        let calls = dsml::parse_marked_block(&text[..stop], &self.definitions, &mut b, Some(&mut soft), markers, ends);
        self.calls_step(calls, soft, stop, true)
    }

    /// A quantized model can write the DSML markers with ordinary tokens. Such a block is a call only if it starts a
    /// line outside a Markdown fence, ends the turn, and names advertised functions with valid arguments.
    fn spelled(&self, end: End) -> ToolResult<Spelled> {
        let markers = self.dsml_prose.markers();
        if !self.dsml_prose.has_controls() || !self.lenient.calls.is_empty() || self.refuses_calls() {
            return Ok(Spelled::None);
        }
        let text = self.pending.as_str();
        // A real block decides the turn: the text before it is prose.
        let mut from = 0;
        while let Some(tag) = dsml::block_tag(text, from, text.len(), false) {
            if markers.at(tag.start + 1) {
                return Ok(Spelled::None);
            }
            from = tag.end;
        }
        self.spelled_in(&self.content, text, end)
    }

    fn refuses_calls(&self) -> bool {
        self.request.tool_choice.as_str() == Some("none")
    }

    fn spelled_in(&self, before: &str, text: &str, end: End) -> ToolResult<Spelled> {
        let mut from = 0;
        while let Some(at) = text[from..].find('<').map(|i| from + i) {
            from = at + 1;
            let open = match dsml::block_tag_at(text, at, false) {
                dsml::Probe::Ok(_) => true,
                dsml::Probe::More => end == End::Unknown,
                dsml::Probe::No => end == End::Unknown && dsml::starts_marker(&text[at..]),
            };
            if !open || !at_free_line(before, &text[..at]) {
                continue;
            }
            if !matches!(dsml::block_tag_at(text, at, false), dsml::Probe::Ok(_)) {
                return Ok(Spelled::Hold(at));
            }
            let block = &text[at..];
            let (extent, junk) = dsml::block_extent(block, Markers::default());
            let last = match extent {
                dsml::Extent::Closed(stop) => blank(&block[stop..]),
                dsml::Extent::Open => !junk,
                dsml::Extent::Crossed => false,
            };
            if !last {
                continue;
            }
            match end {
                End::Unknown => return Ok(Spelled::Hold(at)),
                End::Cut => continue,
                End::Turn => {}
            }
            let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
            let block = pystr::strip(block);
            let ends = Some(true);
            match dsml::parse_marked_block(
                block,
                &self.definitions,
                &mut b,
                Some(&mut soft),
                Markers::default(),
                ends,
            ) {
                Ok(calls) if soft.is_empty() => return Ok(Spelled::Calls(at, calls)),
                Ok(_) => {}
                Err(error) => {
                    code_of(error)?;
                }
            }
        }
        Ok(Spelled::None)
    }

    /// The spelled DSML block that ends the reasoning of a turn without a thinking end.
    pub fn deepseek_block_in_reasoning(&self, reasoning: &str) -> ToolResult<Option<String>> {
        let text = format!("{reasoning}{}", self.pending);
        if self.refuses_calls() {
            return Ok(None);
        }
        Ok(match self.spelled_in("", &text, End::Turn)? {
            Spelled::Calls(at, _) => Some(text[at..].to_string()),
            _ => None,
        })
    }

    /// True inside a call that lacks more than its end tags.
    pub(super) fn lenient_open_call(&self) -> ToolResult<bool> {
        if !self.lenient.waiting || self.lenient.spelled {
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
        if self.lenient.gap.as_deref().is_some_and(|gap| !blank(gap) && pystr::strip(gap) != "```") {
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

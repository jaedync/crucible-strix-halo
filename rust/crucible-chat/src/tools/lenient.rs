//! Calls of a request without a call grammar (Flash-Next, Qwen4, GLM-5.3, Hy4 and DeepSeek-V4.1).
//! One reader serves both stream modes: prose goes out as it comes, and a call goes out whole after it validates.
//! The first malformed call ends the calls: its text and all text after it are content.
//! A call that does not have the template's tags gets a second reading (lenient_drift.rs).
//! A step without the end of the output decides only what no later text can change, so the splits do not matter.
use super::super::fences::Lines;
use super::super::frame::{
    block_end, delimited_end, re, space_end, strict_parameters, strict_value_close, Scan, END, FUNCTION_CLOSE,
    FUNCTION_OPEN, INVOKE_END, INVOKE_START, PARAMETER_CLOSE, PARAMETER_OPEN, START,
};
use super::super::hy4::CALLS_END;
use super::super::qwen4::parse_qwen4_function;
use super::super::schema::{resolve, WorkBudget};
use super::super::{dict_get, held_suffix, malformed, ToolError, ToolResult, EMPTY_DICT};
use super::{call_name, parse_function, tool_calls_delta, Flavor, ToolOutput, CHECKPOINT, INVOKE};
use crate::deepseekv41::dsml;
use crate::glm5next::{self, ARG_KEY_START, ARG_VALUE_END};
use crate::pyjson;
use crate::pystr;
use crate::value::{Dict, Value};
use drift::Spaced;
use regex::Regex;
use std::cell::Cell;
use std::sync::LazyLock;

/// What a value holds when it runs into the next parameter: a function tag and its first parameter tag, a parameter tag
/// that starts a line, a damaged end tag that runs into a parameter tag, such as "</parameter<parameter=path>" or
/// "</parameter ><parameter=path>", or (inline) a parameter tag in a line. The last can be a mention, unless the call lacks that parameter.
static PARAMETER_HEAD: LazyLock<Regex> = LazyLock::new(|| {
    let key = r#"(?:=([^<>]+)|\s+name="([^"<>\r\n]+)"\s*)>"#;
    let function = r#"<function=[^<>]+>|<invoke\s+name="[^"<>\r\n]+"\s*>"#;
    re(&format!(
        r"(?:{function}|</parameter\s+>)\s*<parameter[=\s]|(?:(?:\A|\n)[ \t]*|<)<parameter{key}|</[a-z]*\s*<?[a-z]*{key}|(?P<inline><parameter){key}"
    ))
});
/// The end of an argument key and the start of its value, in the GLM and the Hy4 tags.
static ARGUMENT_HEAD: LazyLock<Regex> = LazyLock::new(|| re(r"</arg_key\s*>\s*<arg_value>"));
static HY4_ARGUMENT_HEAD: LazyLock<Regex> = LazyLock::new(|| re(r"</arg_key:opensource\s*>\s*<arg_value:opensource>"));
static JSON_HEAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"\A\s*(?:\[\s*)?\{\s*""#).expect("a valid pattern"));

#[path = "lenient_drift.rs"]
mod drift;
#[path = "lenient_dsml.rs"]
mod dsml_calls;
#[path = "lenient_json.rs"]
mod json_calls;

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
    /// The code blocks of the text before the open call.
    lines: Lines,
    /// The reason code of the malformed call that ended the calls.
    broken: Option<&'static str>,
    /// The content length where the text of the failed calls starts.
    broken_at: Option<usize>,
    /// pending starts with a call (or a spelled DSML block) that is still open.
    waiting: bool,
    spelled: Option<Hold>,
    tag_at: usize,
    /// The bytes that the rereads of the open call took.
    work: usize,
    /// A policy fault can still refuse all calls: the content length at the first call, and the raw text from there.
    held: Option<(usize, String)>,
    prose_after_call: bool,
    /// The number of examples with damaged tags (lenient_drift.rs).
    examples: usize,
    /// Only the exact form of an advertised call counts.
    exact: bool,
    /// The text is no token stream, so DSML in it is spelled.
    literal: bool,
    /// The number of bytes that lenient_feed got.
    fed: usize,
    /// The last end tag of a text: (fed, the length of the text, the index of the tag).
    last_end: Cell<(usize, usize, Option<usize>)>,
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

    /// The number of the open call. A spelled DSML block is text until the output ends.
    pub(super) fn held_call(&self) -> Option<usize> {
        (self.waiting && self.spelled.is_none()).then_some(self.calls.len())
    }

    pub(super) fn sites(&self) -> &[usize] {
        &self.sites
    }

    /// The part of the content before the failed call. All of it is prose when no call failed.
    pub(super) fn before_failure<'t>(&self, content: &'t str) -> &'t str {
        &content[..self.broken_at.unwrap_or(content.len())]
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
    /// A call with damaged tags that is text. Each one costs two readings of the text after it, so their number has the
    /// limit MAX_CALLS too.
    Example(usize),
    Calls {
        calls: Vec<Value>,
        soft: Vec<&'static str>,
        end: usize,
    },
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

/// A tag with white space or line ends around its name. tag: the same tag as the template writes it.
struct Respelled {
    at: usize,
    end: usize,
    tag: String,
}

/// The tag at text[at..], such as "<parameter=": the index after its ">" and its raw name. Models can write a line end
/// before the ">". A name is on one line and holds no other tag.
fn named_tag<'t>(text: &'t str, at: usize, open: &str) -> Option<(usize, &'t str)> {
    let rest = text[at..].strip_prefix(open)?;
    let close = rest.find(['<', '>']).filter(|&i| rest[i..].starts_with('>'))?;
    let name = pystr::strip(&rest[..close]);
    (!name.is_empty() && !name.contains(['\r', '\n'])).then_some((at + open.len() + close + 1, &rest[..close]))
}

/// text is the start of such a tag, up to any place before its ">".
fn named_tag_grows(text: &str, open: &str) -> bool {
    let name = text.strip_prefix(open);
    open.starts_with(text)
        || name.is_some_and(|name| !name.contains(['<', '>']) && !pystr::strip(name).contains(['\r', '\n']))
}

fn blank(text: &str) -> bool {
    pystr::strip(text).is_empty()
}

fn cut(end: End) -> Step {
    if end == End::Unknown {
        Step::Wait
    } else {
        Step::Broken("incomplete_call")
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

/// The value close of a parameter. A cut value must not take its close from the next call. The search for that call stays
/// in the value, so a call with many parameters takes linear time.
fn plain_close(text: &str, from: usize) -> Scan {
    let close = text[from..].find(PARAMETER_CLOSE).map(|i| from + i);
    let value = &text[from..close.unwrap_or(text.len())];
    if value.find(END).is_some_and(|end| value[end..].contains(START)) {
        return Scan::Broken;
    }
    close.map_or(Scan::Open, Scan::At)
}

fn glm_complete(body: &str) -> bool {
    let body = pystr::strip(body);
    body.ends_with(ARG_VALUE_END) || (!body.is_empty() && !body.contains('<'))
}

impl ToolOutput {
    pub(super) fn is_lenient(&self) -> bool {
        !self.request.constraint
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
        self.lenient.fed += text.len();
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
        let last = |tag: &&str| match drift::spaced(text, text.rfind(drift::stem(tag))?, tag) {
            Spaced::At(end) => Some(end),
            _ => None,
        };
        let tag = match self.flavor {
            Flavor::DeepseekV41 => dsml::respell::last_block_close(text),
            Flavor::Hy4 => last(&CALLS_END),
            _ => [END, START, INVOKE_END].iter().filter_map(last).max(),
        };
        tag.map(|i| from + i)
    }

    /// An end tag in the template's form stands at or after from. Many calls without one must not each search the rest of
    /// the text for it.
    fn has_end(&self, text: &str, from: usize) -> bool {
        let (fed, length, mut last) = self.lenient.last_end.get();
        if (fed, length) != (self.lenient.fed, text.len()) {
            last = text.rfind(END);
            self.lenient.last_end.set((self.lenient.fed, text.len(), last));
        }
        last.is_some_and(|last| last >= from)
    }

    /// A malformed call keeps its place until its end tag: a cut call is incomplete_call, whatever its form.
    fn off(&self, text: &str, from: usize, code: &'static str, end: End) -> Step {
        if self.has_end(text, from) && delimited_end(&text[from..], PARAMETER_OPEN, PARAMETER_CLOSE).is_some() {
            Step::Broken(code)
        } else {
            cut(end)
        }
    }

    fn show(&mut self, text: &str) {
        self.content.push_str(text);
        if self.flavor == Flavor::DeepseekV41 {
            self.lenient.lines.push(text);
        }
    }

    fn prose(&mut self, text: &str) {
        if self.flavor != Flavor::DeepseekV41 {
            self.lenient.lines.push(text);
        }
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
        // The call is text of its line: spaces after it are no indentation.
        self.lenient.lines.push("x");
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
        self.lenient.broken_at = Some(self.content.len());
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
                    // The content already ends with the cut tag.
                    self.lenient.broken_at = Some(self.content.len() - held);
                }
                at = ready;
                break;
            };
            self.note(&text[at..marker]);
            self.prose(&text[at..marker]);
            at = marker;
            match self.read(&text, marker, end)? {
                Step::Wait => {
                    self.lenient.waiting = true;
                    break;
                }
                Step::Prose(n) => {
                    at = marker + n;
                    self.note(&text[marker..at]);
                    self.prose(&text[marker..at]);
                }
                Step::Example(_) if self.lenient.examples == MAX_CALLS => self.fail("too_many_calls"),
                Step::Example(n) => {
                    self.lenient.examples += 1;
                    at = marker + n;
                    self.note(&text[marker..at]);
                    self.prose(&text[marker..at]);
                }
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

    /// The call at text[at..], which starts with a call tag. The template's tags come first, so a call that has them reads
    /// the same whatever the second reading takes.
    fn read(&self, text: &str, at: usize, end: End) -> ToolResult<Step> {
        match self.read_exact(text, at, end)? {
            Step::Broken(code) => self.read_drift(text, at, end, code),
            step => Ok(step),
        }
    }

    fn read_exact(&self, text: &str, at: usize, end: End) -> ToolResult<Step> {
        if text[at..].starts_with(INVOKE_START) {
            return self.read_invoke(text, at, end);
        }
        if self.flavor == Flavor::Hy4 {
            return self.read_hy4(text, at, end);
        }
        let from = at + START.len();
        let body = space_end(text, from);
        let rest = &text[body..];
        let array = rest.strip_prefix('[').map(pystr::lstrip);
        if rest.starts_with('{') || array.is_some_and(|items| items.starts_with(['{', ']'])) {
            return self.read_json(text, from, end, false);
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

    /// True if text, which starts with the call start tag, starts a call. Prose can name the tag.
    fn starts_call(&self, text: &str, end: End) -> bool {
        let body = pystr::lstrip(&text[START.len()..]);
        if JSON_HEAD.is_match(body) {
            return true;
        }
        if self.flavor != Flavor::Glm5Next {
            return named_tag(body, 0, FUNCTION_OPEN).is_some();
        }
        let name = body.split('<').next().unwrap_or("");
        let (rest, name) = (&body[name.len()..], pystr::strip(name));
        // A name with no tag after it can be a word of prose, or a longer name.
        let known =
            self.definitions.contains_key(name) && (rest.starts_with(START) || (rest.is_empty() && end == End::Turn));
        let tag = rest.starts_with(ARG_KEY_START) || rest.starts_with(END);
        !name.is_empty() && !name.contains(char::is_whitespace) && (tag || known)
    }

    /// Where a GLM call ends that has no end tag: at the next call.
    fn glm_next_call(&self, body: &str, limit: usize, end: End) -> Option<usize> {
        // After an end tag with white space in it, only the second reading can end the call.
        let limit = drift::spaced_end(&body[..limit]).unwrap_or(limit);
        let starts = body[..limit].match_indices(START).map(|(at, _)| at);
        starts.filter(|&at| self.starts_call(&body[at..], end)).find(|&at| glm_complete(&body[..at]))
    }

    /// The advertised parameters of a function.
    fn properties(&self, name: &str, b: &mut WorkBudget) -> ToolResult<&Value> {
        let Some(definition) = self.definitions.get(name) else { return Ok(&EMPTY_DICT) };
        let root = dict_get(definition, "parameters", &EMPTY_DICT)?;
        Ok(resolve(root, root, 0, b)?.get("properties").unwrap_or(&EMPTY_DICT))
    }

    /// A value without its end tag runs into the next call or parameter and takes the end tag there. The joined value
    /// holds the tags between them. Such a call is malformed. Single tags in a value are data, and so is a JSON value.
    /// glm: the call has the GLM or the Hy4 form, where only the argument tags divide values. The tags of the XML form are
    /// data.
    fn unjoined(&self, call: Value, glm: bool) -> ToolResult<Value> {
        let function = call.get("function").and_then(Value::as_dict).expect("a call has a function");
        let text = |key: &str| function.get(key).and_then(Value::as_str).unwrap_or_default();
        let (name, arguments) = (text("name"), text("arguments"));
        if !arguments.contains(if glm { "<arg_" } else { "<parameter" }) {
            return Ok(call);
        }
        let properties = self.properties(name, &mut WorkBudget::new())?;
        let values = pyjson::loads(arguments).map_err(|e| ToolError::Value(e.to_string()))?;
        let joined = |value: &str| {
            if glm {
                let head = if self.flavor == Flavor::Hy4 { &HY4_ARGUMENT_HEAD } else { &ARGUMENT_HEAD };
                return head.is_match(value);
            }
            PARAMETER_HEAD.captures_iter(value).any(|head| {
                let inline = head.name("inline");
                let mut groups = head.iter().skip(1).flatten().filter(|group| Some(*group) != inline);
                groups.next().is_none_or(|key| {
                    let key = drift::known_name(key.as_str(), |key| properties.get(key).is_some());
                    properties.get(key).is_some() && (inline.is_none() || values.get(key).is_none())
                })
            })
        };
        let mut fields = values.as_dict().into_iter().flatten();
        if fields.any(|(key, value)| key.contains("<arg_key") || value.as_str().is_some_and(joined)) {
            return Err(malformed("a parameter end tag is missing.", "incomplete_call"));
        }
        Ok(call)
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
                self.calls_step(call.and_then(|call| Ok(vec![self.unjoined(call, false)?])), soft, close, Form::Exact)?
            }
            Scan::Off => Step::Prose(INVOKE_START.len()),
            Scan::Open => Step::Wait,
            Scan::Broken => Step::Broken("parameter_tag"),
        })
    }

    /// respelled: the tags of the body that are not in the form of the template.
    fn function_body(&self, text: &str, at: usize, respelled: &mut Vec<Respelled>) -> ToolResult<Body> {
        let mut b = WorkBudget::new();
        let Some((mut index, name)) = named_tag(text, at, FUNCTION_OPEN) else {
            let open = named_tag_grows(&text[at..], FUNCTION_OPEN);
            return Ok(if open { Body::Open } else { Body::Off("function_tag") });
        };
        let trimmed = pystr::strip(name);
        if trimmed != name {
            respelled.push(Respelled { at, end: index, tag: format!("{FUNCTION_OPEN}{trimmed}>") });
        }
        let strict = strict_parameters(trimmed, &self.definitions, &mut b)?;
        let properties = self.properties(trimmed, &mut b)?;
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
            let Some((value, raw_key)) = named_tag(text, index, PARAMETER_OPEN) else {
                let open =
                    [END, START].iter().any(|tag| tag.starts_with(rest)) || named_tag_grows(rest, PARAMETER_OPEN);
                return Ok(if open { Body::Open } else { Body::Off("parameter_tag") });
            };
            // A property can have spaces around its name.
            let exact = !raw_key.contains(['\r', '\n']) && properties.get(raw_key).is_some();
            let key = if exact { raw_key } else { pystr::strip(raw_key) };
            // Quotes around a name are a fault of the tag. Only the second reading repairs it.
            if !exact
                && self.definitions.contains_key(trimmed)
                && drift::unquoted(key).is_some()
                && properties.get(key).is_none()
            {
                return Ok(Body::Off("parameter_tag"));
            }
            if key != raw_key {
                respelled.push(Respelled { at: index, end: value, tag: format!("{PARAMETER_OPEN}{key}>") });
            }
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
            let mut respelled = Vec::new();
            let (body_end, next, closed) = match self.function_body(text, at, &mut respelled)? {
                Body::Closed { end, next, closed } => (end, next, closed),
                Body::Tail { end: at_end } if end == End::Turn => (at_end, text.len(), false),
                Body::Tail { .. } | Body::Open => return Ok(cut(end)),
                Body::Off(code) => return Ok(self.off(text, from, code, end)),
            };
            let other = !respelled.is_empty() || !bodies.is_empty();
            let (mut body, mut from) = (String::new(), at);
            for tag in respelled {
                body.push_str(&text[from..tag.at]);
                body.push_str(&tag.tag);
                from = tag.end;
            }
            body.push_str(&text[from..body_end]);
            bodies.push(body);
            if !closed {
                form = Form::Unended;
            } else if other && form == Form::Exact {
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
            let next_call = rest.match_indices(START).map(|(i, _)| i).find(|&i| self.starts_call(&rest[i..], end));
            if closed && next_call == Some(0) {
                break next;
            }
            if matches!(drift::spaced(text, after, END), Spaced::At(_)) {
                return Ok(Step::Broken("unexpected_text"));
            }
            // Other text can still belong to the call. Only the end of the turn shows that its end tag is missing.
            if !closed {
                if end == End::Turn && next_call == Some(0) {
                    break next;
                }
                return Ok(cut(end));
            }
            let next_call = next_call.unwrap_or(rest.len());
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
        self.function_calls(&bodies, stop, form)
    }

    /// bodies: functions in the checkpoint form, without their </function>.
    fn function_calls(&self, bodies: &[String], stop: usize, form: Form) -> ToolResult<Step> {
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        let calls = bodies
            .iter()
            .map(|body| {
                let block = format!("{body}{FUNCTION_CLOSE}");
                let soft = Some(&mut soft);
                let call = match self.flavor {
                    Flavor::Qwen4 => parse_qwen4_function(&block, &self.definitions, &mut b, soft, self.whole),
                    _ => parse_function(&block, &self.definitions, &mut b, soft, &CHECKPOINT, self.whole),
                };
                self.unjoined(call?, false)
            })
            .collect();
        self.calls_step(calls, soft, stop, form)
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
            let call = call.and_then(|call| self.exact_keys(block, self.unjoined(call, true)?));
            self.calls_step(call.map(|call| vec![call]), soft, stop, form)
        };
        let scan = if self.has_end(text, from) {
            glm5next::tool_call_end(body, &self.definitions, &mut WorkBudget::new(), end != End::Unknown)?
        } else {
            Scan::Open
        };
        let step = match scan {
            Scan::At(close) => parse(&body[..close], from + close + END.len(), Form::Exact)?,
            _ => cut(end),
        };
        if !matches!(step, Step::Broken(_)) {
            return Ok(step);
        }
        let limit = if let Scan::At(close) = scan { close } else { body.len() };
        if let Some(next) = self.glm_next_call(body, limit, end) {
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
                self.lenient.broken_at = Some(at);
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

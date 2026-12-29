//! The v15 generation grammar starts in the answer channel. Only control IDs change channels.
//! Hold calls until the complete group can be checked against the request's tool policy and schemas.
use super::{control, ARGS, END_THINK, EOS, SPECIALS, THINK, TOOL_CALLS};
use crate::glm5next::{json_end_strict, JsonScan};
use crate::pyjson::{self, LoadOptions};
use crate::reply_marks::Marks;
use crate::tools::{call_object::call_object, new_call_id, output, schema, CallForms};
use crate::{Dict, Value};
use std::borrow::Cow;

const MAX_CALLS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Answer,
    Reasoning,
    Call,
    Done,
}

pub struct Parser {
    state: State,
    parse_tools: bool,
    ignore_eos: bool,
    /// The open call group as the model wrote it, with the control spellings. A group that fails goes back to the
    /// client from here.
    held: String,
    /// The ordinary tokens in held. They count as reasoning if the group was a rehearsal.
    held_tokens: i64,
    /// Where the current call starts in held.
    body: usize,
    /// The [ARGS] marker of the current call in held: its start and end.
    args: Option<(usize, usize)>,
    /// The group started before [/THINK].
    in_thought: bool,
    error: Option<&'static str>,
    calls: Vec<Value>,
    forms: CallForms,
    /// The prose after each call of the group. It is content when the group does not fail.
    prose: Vec<String>,
}

impl Default for Parser {
    fn default() -> Self {
        Self::with_tools(true)
    }
}

#[derive(Default)]
pub struct Delta<'a> {
    pub reasoning: Cow<'a, str>,
    pub content: Cow<'a, str>,
    /// The ordinary tokens that this delta adds to the reasoning.
    pub reasoning_tokens: i64,
}

/// A Mistral tool ID has exactly nine alphanumeric characters. The ID never enters the prompt.
fn call_id() -> String {
    use std::hash::BuildHasher;
    const ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut bits = std::collections::hash_map::RandomState::new().hash_one(new_call_id());
    (0..9)
        .map(|_| {
            let index = (bits % 62) as usize;
            bits /= 62;
            char::from(ALPHABET[index])
        })
        .collect()
}

/// The decoder can supply final replacement characters before a control if the preceding ordinary bytes ended
/// partway through a Unicode character. They belong to the old channel.
fn before_control(id: u32, raw: &str) -> &str {
    match control(id).and_then(|s| raw.strip_suffix(s)) {
        Some(text) => text,
        None if id == EOS => raw,
        None => &raw[..raw.len() - raw.trim_start_matches('\u{FFFD}').len()],
    }
}

/// The call controls in the answer of a reply without calls. When no tool is available, the parser gives the text of a
/// call as content and drops [TOOL_CALLS] and [ARGS]. None if the client got another content.
pub fn dropped_controls(ids: &[u32], decode: impl Fn(&[u32]) -> Option<String>, content: &str) -> Option<Marks<u32>> {
    let answer = ids.iter().rposition(|id| *id == END_THINK).map_or(0, |at| at + 1);
    let (mut text, mut marks, mut known) = (String::new(), Marks::new(), true);
    for run in ids[answer..].chunk_by(|a, b| *a >= SPECIALS && *b >= SPECIALS) {
        match run[0] {
            EOS => break,
            id @ (TOOL_CALLS | ARGS) => marks.push((text.len(), id)),
            id if id < SPECIALS => known = false,
            _ => text.push_str(&decode(run)?),
        }
    }
    (text == content).then(|| if known { marks } else { Marks::new() })
}

fn strict_json(raw: &str) -> Result<Value, &'static str> {
    let strict = LoadOptions { replace_surrogates: false, ..output::strict_json() };
    let value = pyjson::loads_with(raw, strict).map_err(|_| {
        let cut = serde_json::from_str::<serde::de::IgnoredAny>(raw).is_err_and(|e| e.is_eof());
        if cut {
            "incomplete_call"
        } else {
            "invalid_json"
        }
    })?;
    schema::json_value(&value, false, 0).map_err(|_| "invalid_json")?;
    Ok(value)
}

fn call(name: &str, args: &Dict) -> Result<Value, &'static str> {
    if !output::pass_name(name) {
        return Err("invalid_name");
    }
    output::call_value(call_id(), name, args).map_err(|_| "invalid_json")
}

/// The form of older Mistral tokenizers: one JSON array of {"name", "arguments"} after [TOOL_CALLS].
fn array_calls(raw: &str) -> Result<Vec<Value>, &'static str> {
    let list = strict_json(raw)?;
    let list = list.as_list().ok_or("invalid_json")?;
    if list.is_empty() {
        return Err("incomplete_call");
    }
    list.iter()
        .map(|item| {
            let item = item.as_dict().ok_or("invalid_json")?;
            if item.keys().any(|key| !matches!(key.as_str(), "name" | "arguments" | "id")) {
                return Err("invalid_json");
            }
            let name = item.get("name").and_then(Value::as_str).ok_or("invalid_name")?;
            match item.get("arguments") {
                None => call(name, &Dict::new()),
                Some(args) => call(name, args.as_dict().ok_or("non_object_args")?),
            }
        })
        .collect()
}

/// The arguments of a call object: an object, its JSON text, or nothing for a function that takes none.
fn object_arguments(value: &Value) -> Option<Dict> {
    match value {
        Value::Null => Some(Dict::new()),
        Value::Str(text) if text.trim().is_empty() => Some(Dict::new()),
        Value::Str(text) => strict_json(text).ok()?.as_dict().cloned(),
        other => other.as_dict().cloned(),
    }
}

/// Prose after a call starts on a new line. Text on the same line, and JSON punctuation, can belong to the call.
fn is_prose(tail: &str) -> bool {
    let line_ends = tail.trim_start_matches([' ', '\t', '\r']).starts_with('\n');
    line_ends && !tail.trim_start().starts_with(['{', '}', '[', ']', ',', ':', '"'])
}

impl Parser {
    /// When `parse_tools` is false (no tools offered or `tool_choice: "none"`), spontaneous
    /// `[TOOL_CALLS]` and `[ARGS]` control tokens fall back to plain text instead of failing. Text after a
    /// `[TOOL_CALLS]` in the reasoning waits for `[/THINK]`: then it is reasoning, else it is the answer.
    pub fn with_tools(parse_tools: bool) -> Self {
        Self {
            state: State::Answer,
            parse_tools,
            ignore_eos: false,
            held: String::new(),
            held_tokens: 0,
            body: 0,
            args: None,
            in_thought: false,
            error: None,
            calls: Vec::new(),
            forms: CallForms::default(),
            prose: Vec::new(),
        }
    }

    pub fn with_forms(self, forms: CallForms) -> Self {
        Self { forms, ..self }
    }

    pub fn with_ignore_eos(self, ignore_eos: bool) -> Self {
        Self { ignore_eos, ..self }
    }

    pub fn stopped(&self) -> bool {
        self.state == State::Done
    }

    /// The next ordinary token is reasoning. An open call inside an unclosed `[THINK]` remains under
    /// the thinking budget and loop guard until `[/THINK]` or `EOS`.
    pub fn reasoning(&self) -> bool {
        match self.state {
            State::Reasoning => true,
            State::Call => self.in_thought,
            State::Answer | State::Done => false,
        }
    }

    /// Without tools, a new thought releases the pending call as answer text. Both sides report reasoning,
    /// but the repeat guard must not join them into a single thought.
    pub fn restarts_thought(&self, id: u32) -> bool {
        self.state == State::Call && !self.parse_tools && id == THINK
    }

    /// The place of the open call. It changes with each call.
    pub fn held_call(&self) -> Option<usize> {
        (self.state == State::Call && self.parse_tools).then_some(self.body)
    }

    /// The next ordinary token is answer text.
    pub fn answering(&self) -> bool {
        self.state == State::Answer
    }

    fn parse_call(&self) -> Result<Vec<Value>, &'static str> {
        let body = &self.held[self.body..];
        let (name, args) = match self.args {
            Some((end, start)) => (&self.held[self.body..end], &self.held[start..]),
            None if body.trim_start().starts_with('[') => return array_calls(body),
            None if body.trim().is_empty() => return Err("incomplete_call"),
            // Some generations omit [ARGS]. The first opening brace then starts the object.
            None => body.split_at(body.find('{').unwrap_or(body.len())),
        };
        let name = name.trim();
        // The model omits the arguments of a function that takes none.
        if args.trim().is_empty() {
            return Ok(vec![call(name, &Dict::new())?]);
        }
        if !output::pass_name(name) {
            return Err("invalid_name");
        }
        Ok(vec![call(name, strict_json(args)?.as_dict().ok_or("non_object_args")?)?])
    }

    /// The call in a form that parse_call refuses: a call object with other field names or without the array, or prose
    /// on a new line after the JSON. Also gives that prose.
    fn parse_other_form(&self) -> Option<(Vec<Value>, &str)> {
        let body = &self.held[self.body..];
        let (name, json) = match self.args {
            Some((end, start)) => (Some(&self.held[self.body..end]), &self.held[start..]),
            None if body.trim_start().starts_with(['[', '{']) => (None, body),
            None => body.split_at_checked(body.find('{')?).map(|(name, json)| (Some(name), json))?,
        };
        let json = json.trim_start();
        let JsonScan::At(end) = json_end_strict(json, 0) else { return None };
        let (json, tail) = json.split_at(end);
        let tail = if tail.trim().is_empty() { "" } else { Some(tail).filter(|tail| is_prose(tail))? };
        let value = strict_json(json).ok()?;
        let checked = |name: &str, args: &Dict| self.forms.any_for(name).then(|| call(name, args).ok())?;
        if let Some(name) = name {
            return Some((vec![checked(name.trim(), value.as_dict()?)?], tail));
        }
        let items = value.as_list().unwrap_or(std::slice::from_ref(&value));
        let calls: Option<Vec<_>> = items
            .iter()
            .map(|item| {
                let (name, arguments) = call_object(item, &["arguments", "parameters"])?;
                checked(name, &object_arguments(arguments)?)
            })
            .collect();
        calls.filter(|calls| !calls.is_empty()).map(|calls| (calls, tail))
    }

    /// Check the call that ends here. One bad call rejects the group; the first cause stays.
    fn end_call(&mut self) {
        if self.error.is_some() {
            return;
        }
        let parsed = self.parse_call().map(|calls| (calls, "")).or_else(|code| self.parse_other_form().ok_or(code));
        match parsed {
            Ok((calls, _)) if self.calls.len() + calls.len() > MAX_CALLS => self.error = Some("too_many_calls"),
            Ok((calls, tail)) => {
                // An array can contribute several calls. Its prose belongs after the last one, not the first.
                if !tail.is_empty() {
                    let prose = tail.to_owned();
                    self.prose.resize_with(self.calls.len() + calls.len() - 1, String::new);
                    self.prose.push(prose);
                }
                self.calls.extend(calls);
            }
            Err(code) => self.error = Some(code),
        }
    }

    fn start_call(&mut self) {
        if !self.parse_tools {
            return;
        }
        self.held.push_str("[TOOL_CALLS]");
        self.body = self.held.len();
        self.args = None;
    }

    pub fn feed<'a>(&mut self, id: u32, raw: &'a str) -> Delta<'a> {
        if id >= SPECIALS {
            let mut delta = self.text(raw);
            delta.reasoning_tokens = i64::from(self.state == State::Reasoning);
            self.held_tokens += i64::from(self.state == State::Call);
            return delta;
        }
        let text = before_control(id, raw);
        let mut delta = self.text(text);
        if id == EOS && self.ignore_eos {
            return delta;
        }
        match (self.state, id) {
            (State::Done, _) => {}
            (State::Call, _) => self.call_control(id, &raw[text.len()..], &mut delta),
            (_, EOS) => self.state = State::Done,
            (_, THINK) => self.state = State::Reasoning,
            (_, END_THINK) => self.state = State::Answer,
            (_, TOOL_CALLS) if self.parse_tools || self.state == State::Reasoning => {
                self.in_thought = self.state == State::Reasoning;
                self.state = State::Call;
                self.start_call();
            }
            // Any other control has no meaning in prose. Its spelling is not model text, and no call failed.
            _ => {}
        }
        delta
    }

    fn call_control(&mut self, id: u32, spelling: &str, delta: &mut Delta) {
        match id {
            // Without calls, an open thought that ends or starts again leaves its held text as the answer.
            EOS | THINK if !self.parse_tools => {
                self.state = if id == EOS { State::Done } else { State::Reasoning };
                self.held_tokens = 0;
                delta.content = self.take_held().into();
            }
            _ if !self.parse_tools && id != END_THINK => {}
            EOS => {
                self.end_call();
                self.state = State::Done;
            }
            TOOL_CALLS => {
                self.end_call();
                self.start_call();
            }
            ARGS if self.args.is_none() => {
                let start = self.held.len();
                self.held.push_str("[ARGS]");
                self.args = Some((start, self.held.len()));
            }
            // The model still thought: the group was a rehearsal, whether or not it parses.
            END_THINK if self.in_thought => {
                self.state = State::Answer;
                self.in_thought = false;
                self.error = None;
                self.calls.clear();
                self.prose.clear();
                delta.reasoning = std::mem::take(&mut self.held).into();
                delta.reasoning_tokens = std::mem::take(&mut self.held_tokens);
            }
            _ => {
                self.held.push_str(control(id).unwrap_or(spelling));
                self.error.get_or_insert("invalid_control");
            }
        }
    }

    pub fn text<'a>(&mut self, raw: &'a str) -> Delta<'a> {
        let mut delta = Delta::default();
        match self.state {
            State::Answer => delta.content = raw.into(),
            State::Reasoning => delta.reasoning = raw.into(),
            State::Call => self.held.push_str(raw),
            State::Done => {}
        }
        delta
    }

    /// The complete call group, or the fixed reason code of its first fault. Some engines consume EOS rather than
    /// forwarding it to the client.
    pub fn finish(&mut self) -> Result<Vec<Value>, &'static str> {
        if !self.parse_tools {
            // The text of an open thought stays in take_held.
            self.state = State::Done;
        } else if !self.stopped() {
            self.ignore_eos = false;
            self.feed(EOS, "");
        }
        match self.error {
            Some(code) => Err(code),
            None => Ok(std::mem::take(&mut self.calls)),
        }
    }

    /// Prose indexed by the preceding call. Omit trailing empty runs.
    pub fn take_prose(&mut self) -> Vec<String> {
        std::mem::take(&mut self.prose)
    }

    /// The text of the call group, for a reply that cannot use its calls. Without calls: the held end of the answer.
    pub fn take_held(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_stays_true_for_call_inside_open_thought() {
        let mut p = Parser::with_tools(true);
        let _ = p.feed(THINK, "[THINK]");
        assert!(p.reasoning());
        let _ = p.feed(SPECIALS, "plan");
        let _ = p.feed(TOOL_CALLS, "[TOOL_CALLS]");
        assert!(p.reasoning(), "open [TOOL_CALLS] inside [THINK] must remain in reasoning");
        assert!(p.held_call().is_some());
        let _ = p.feed(SPECIALS + 1, "ping");
        let _ = p.feed(ARGS, "[ARGS]");
        let _ = p.feed(SPECIALS + 2, "{}");
        assert!(p.reasoning());
        let closed = p.feed(END_THINK, "[/THINK]");
        assert!(!p.reasoning());
        assert!(p.answering());
        assert_eq!(closed.reasoning.as_ref(), "[TOOL_CALLS]ping[ARGS]{}");
        assert_eq!(closed.reasoning_tokens, 2);
        // After [/THINK] resets in_thought, a later [TOOL_CALLS] in the answer is not reasoning.
        let _ = p.feed(TOOL_CALLS, "[TOOL_CALLS]");
        assert!(!p.reasoning(), "call opened after [/THINK] must not report reasoning");
        assert!(p.held_call().is_some());
    }
}

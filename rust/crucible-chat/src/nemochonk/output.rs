//! The v15 generation grammar starts in the answer channel. Only control IDs change channels.
//! Hold calls until the complete group can be checked against the request's tool policy and schemas.
use super::{control, ARGS, END_THINK, EOS, SPECIALS, THINK, TOOL_CALLS};
use crate::pyjson::{self, LoadOptions};
use crate::tools::{new_call_id, output, schema};
use crate::{Error, Result, Value};

#[derive(Default, Debug, PartialEq, Eq)]
enum State {
    #[default]
    Answer,
    Reasoning,
    Name,
    Arguments,
    Invalid,
    Done,
}

pub struct Parser {
    state: State,
    parse_tools: bool,
    name: String,
    arguments: String,
    calls: Vec<Value>,
}

impl Default for Parser {
    fn default() -> Self {
        Self::with_tools(true)
    }
}

#[derive(Default)]
pub struct Delta<'a> {
    pub reasoning: &'a str,
    pub content: &'a str,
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

impl Parser {
    /// When `parse_tools` is false (no tools offered or `tool_choice: "none"`), spontaneous
    /// `[TOOL_CALLS]` and `[ARGS]` control tokens fall back to plain text instead of failing.
    pub fn with_tools(parse_tools: bool) -> Self {
        Self { state: State::Answer, parse_tools, name: String::new(), arguments: String::new(), calls: Vec::new() }
    }

    pub fn in_reasoning(&self) -> bool {
        self.state == State::Reasoning
    }

    pub fn stopped(&self) -> bool {
        self.state == State::Done
    }

    fn complete_call(&mut self) -> Option<()> {
        let name = self.name.trim();
        if !output::pass_name(name) || self.calls.len() >= 128 {
            return None;
        }
        let strict = LoadOptions { replace_surrogates: false, ..output::strict_json() };
        let args = pyjson::loads_with(&self.arguments, strict).ok()?;
        schema::json_value(&args, false, 0).ok()?;
        self.calls.push(output::call_value(call_id(), name, args.as_dict()?).ok()?);
        self.name.clear();
        self.arguments.clear();
        Some(())
    }

    /// The decoder can supply a final replacement character before a control if the preceding
    /// ordinary bytes ended partway through a Unicode character. Keep it on the old channel.
    pub fn feed<'a>(&mut self, id: u32, raw: &'a str) -> Delta<'a> {
        if id >= SPECIALS {
            return self.text(raw);
        }
        let preceding = control(id).and_then(|s| raw.strip_suffix(s)).unwrap_or(if id == EOS { raw } else { "" });
        let delta = self.text(preceding);
        use State::*;
        self.state = match (&self.state, id) {
            (Done, _) => Done,
            (Invalid, _) => Invalid,
            (Answer | Reasoning, THINK) => Reasoning,
            (Answer | Reasoning, END_THINK) => Answer,
            (Answer | Reasoning, TOOL_CALLS) if self.parse_tools => Name,
            (Answer | Reasoning, TOOL_CALLS) => Answer,
            (Name, ARGS) => Arguments,
            (Answer, ARGS) if !self.parse_tools => Answer,
            (Reasoning, ARGS) if !self.parse_tools => Reasoning,
            (Arguments, TOOL_CALLS | EOS) => {
                if self.complete_call().is_none() {
                    Invalid
                } else if id == EOS {
                    Done
                } else {
                    Name
                }
            }
            (Answer | Reasoning, EOS) => Done,
            _ => Invalid,
        };
        delta
    }

    pub fn text<'a>(&mut self, raw: &'a str) -> Delta<'a> {
        let mut delta = Delta::default();
        match self.state {
            State::Answer => delta.content = raw,
            State::Reasoning => delta.reasoning = raw,
            State::Name => {
                // Some generations omit [ARGS]. The first opening brace then starts the object.
                let end = raw.find('{').unwrap_or(raw.len());
                self.name.push_str(&raw[..end]);
                if end < raw.len() {
                    self.state = State::Arguments;
                    self.arguments.push_str(&raw[end..]);
                }
            }
            State::Arguments => self.arguments.push_str(raw),
            State::Done | State::Invalid => {}
        }
        delta
    }

    /// Some engines consume EOS rather than forwarding it to the client.
    pub fn finish(&mut self) -> Result<Vec<Value>> {
        if !self.stopped() {
            self.feed(EOS, "");
        }
        if self.state == State::Invalid {
            return Err(Error::Value("NemoChonk returned an invalid control or tool call.".into()));
        }
        Ok(std::mem::take(&mut self.calls))
    }
}

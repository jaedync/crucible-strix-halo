//! server/hy4_stream.py Hy4CallStream: stream Hy4-flash tool calls while the model writes them (the Hy4 tag form of
//! server/hy4_format.py). A child module of the stream, so it reads the stream's state as the Python subclass does.
//!
//! The id and name go out when the name ends (at the first <arg_key> or at </tool_call>) and pass the request's tool
//! policy. A string-only value streams as JSON-escaped text; another value goes out when it closes and parses. The rest
//! of the arguments goes out when </tool_call> arrives and the whole call parses with hy4_format.parse_call. At any
//! text that the final parser can read in another way, the stream stops; finish then decides the response.
//!
//! As vLLM hy_v4_tool_parser, the stream reads the tags as text, and it holds a partial tag.
use super::super::frame::{find_counted, raw_string, Scan};
use super::super::hy4::{gap, parse_call, ARG_KEY, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END, TAGS};
use super::super::output::{argument_value, tool_calls_delta, SentCall};
use super::super::schema::resolve;
use super::super::{dict_get, held_suffix, new_call_id, ToolError, ToolResult, EMPTY_DICT};
use super::{dumps, dumps_str, State, ToolCallStream};
use crate::pystr;
use crate::value::{Dict, Value};

const KEY_VALUE_SEP: &str = "</arg_key:opensource><arg_value:opensource>";

/// LONGEST: a value that is not a strict one ends at its first </arg_value>; a </tool_call> before it ends the call
/// there in the final parser (hy4_frame.call_end), so the stream stops at it.
const LONGEST: usize = if CALL_END.len() > ARG_VALUE_END.len() { CALL_END.len() } else { ARG_VALUE_END.len() };

/// hy4_stream.first_tag: (index, tag) of the first of tags in text.
fn first_tag(text: &str, tags: &[&'static str]) -> Option<(usize, &'static str)> {
    tags.iter().filter_map(|tag| text.find(tag).map(|i| (i, *tag))).min()
}

impl ToolCallStream {
    /// One state step of Hy4CallStream (advance's loop body): true when it moved on.
    pub(super) fn hy4_step(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        match self.state {
            State::Open => self.hy4_open(text),
            State::Between => self.hy4_between(text),
            State::Done => self.hy4_done(text),
            State::Function => self.hy4_function(text, deltas),
            State::Parameters => self.hy4_parameters(text, deltas),
            State::Key => self.hy4_key(text, deltas),
            State::Str => self.hy4_string(text, deltas),
            State::Val => self.hy4_value(text, deltas),
            State::CallEnd | State::Repeat | State::Closed => unreachable!("not a live Hy4 state"),
        }
    }

    /// Hy4CallStream._open.
    fn hy4_open(&mut self, text: &str) -> ToolResult<bool> {
        if !text.starts_with(CALLS) {
            return Err(ToolError::Stopped);
        }
        self.pos = CALLS.len();
        self.state = State::Between;
        Ok(true)
    }

    /// Whitespace is final even if the tag is incomplete. Only the tag needs another scan.
    fn tag_ahead(&mut self, text: &str, tags: &[&'static str]) -> ToolResult<Option<&'static str>> {
        let rest = &text[self.pos..];
        let stripped = pystr::lstrip(rest);
        self.pos = text.len() - stripped.len();
        if let Some(tag) = tags.iter().find(|tag| stripped.starts_with(**tag)) {
            return Ok(Some(tag));
        }
        if stripped.is_empty() || tags.iter().any(|tag| tag.starts_with(stripped)) {
            return Ok(None);
        }
        Err(ToolError::Stopped)
    }

    /// Hy4CallStream._between.
    fn hy4_between(&mut self, text: &str) -> ToolResult<bool> {
        let Some(tag) = self.tag_ahead(text, &[CALL, CALLS_END])? else { return Ok(false) };
        self.pos += tag.len();
        self.call_start = self.pos;
        self.state = if tag == CALL { State::Function } else { State::Done };
        Ok(true)
    }

    /// Hy4CallStream._done.
    fn hy4_done(&mut self, text: &str) -> ToolResult<bool> {
        if !pystr::strip(&text[self.pos..]).is_empty() {
            return Err(ToolError::Stopped);
        }
        self.pos = text.len();
        Ok(false)
    }

    /// Hy4CallStream._function.
    fn hy4_function(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        // parse_call trims the name. Skip new padding once and keep a possible tag for the next feed.
        self.pos = gap(text, self.pos);
        let rest = &text[self.pos..];
        let Some((index, tag)) = first_tag(rest, &TAGS) else {
            let end = text.len() - held_suffix(rest, &TAGS);
            if end > self.pos {
                let name = pystr::strip(&text[self.call_start..end]);
                let longest = self.definitions.keys().map(|name| pystr::len(name)).max().unwrap_or(0);
                if pystr::len(name) > longest {
                    return Err(ToolError::Stopped);
                }
                self.pos = end;
            }
            return Ok(false);
        };
        let name = pystr::strip(&text[self.call_start..self.pos + index]);
        if !(tag == ARG_KEY || tag == CALL_END) || name.is_empty() {
            return Err(ToolError::Stopped);
        }
        self.check_policy(name)?;
        let name = name.to_string();
        self.start_call(&name, deltas)?;
        self.pos += index;
        self.state = State::Parameters;
        Ok(true)
    }

    /// Hy4CallStream.start_call.
    fn start_call(&mut self, name: &str, deltas: &mut Vec<Value>) -> ToolResult<()> {
        let definitions = self.definitions.clone();
        let definition = &definitions[name];
        self.strict = matches!(definition.get("strict"), Some(Value::Bool(true)));
        self.name = name.to_string();
        let schema = dict_get(definition, "parameters", &EMPTY_DICT)?;
        resolve(schema, schema, 0, &mut self.budget)?;
        self.keys.clear();
        let id = new_call_id();
        self.calls.push(SentCall { id: id.clone(), name: name.to_string(), sent: String::new() });
        let mut function = Dict::new();
        function.insert("name".into(), Value::str(name));
        function.insert("arguments".into(), Value::str(""));
        let mut item = Dict::new();
        item.insert("index".into(), Value::Int(self.calls.len() as i64 - 1));
        item.insert("id".into(), Value::Str(id));
        item.insert("type".into(), Value::str("function"));
        item.insert("function".into(), Value::Dict(function));
        deltas.push(tool_calls_delta(item));
        Ok(())
    }

    /// Hy4CallStream._parameters.
    fn hy4_parameters(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let Some(tag) = self.tag_ahead(text, &[ARG_KEY, CALL_END])? else { return Ok(false) };
        if tag == CALL_END {
            self.end_call(text, self.pos, deltas)?;
            return Ok(true);
        }
        self.pos += tag.len();
        self.cursor.reset();
        self.state = State::Key;
        Ok(true)
    }

    /// Hy4CallStream._key.
    fn hy4_key(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let rest = &text[self.pos..];
        let Some(rel) = find_counted(&rest[self.cursor.scan..], "<") else {
            self.cursor.scan = rest.len();
            return Ok(false);
        };
        let index = self.cursor.scan + rel;
        if !rest[index..].starts_with(KEY_VALUE_SEP) {
            if KEY_VALUE_SEP.starts_with(&rest[index..]) {
                self.cursor.scan = index;
                return Ok(false);
            }
            return Err(ToolError::Stopped);
        }
        let key = &rest[..index];
        if key.is_empty() || self.keys.contains(key) {
            return Err(ToolError::Stopped);
        }
        let key = key.to_string();
        self.keys.insert(key.clone());
        self.pos += index + KEY_VALUE_SEP.len();
        self.value_start = self.pos;
        self.value_sent = 0;
        self.cursor.reset();
        let definitions = self.definitions.clone();
        let schema = dict_get(&definitions[self.name.as_str()], "parameters", &EMPTY_DICT)?;
        let properties = Self::properties(&definitions, &self.name)?;
        // A strict value in the grammar's form: raw is its reader's mode (hy4_frame.value_close).
        self.raw = match properties.get(&key) {
            Some(property) if self.strict => Some(raw_string(property, schema, &mut self.budget)?),
            _ => None,
        };
        self.state = if self.streams_as_string(properties, schema, &key)? { State::Str } else { State::Val };
        if self.state == State::Str {
            let head = if self.keys.len() == 1 { "{" } else { "," };
            self.send(deltas, &format!("{head}{}:\"", dumps_str(&key)));
        }
        self.key = key;
        Ok(true)
    }

    /// Hy4CallStream.value_end: where the value ends, or None while open. A strict value ends where the final parser
    /// ends it, advancing monotonically over new bytes. Another value ends at its first "</arg_value>".
    fn hy4_value_end(&mut self, raw: &str) -> ToolResult<Option<usize>> {
        match self.raw {
            Some(true) => {
                let start = raw.floor_char_boundary(self.cursor.scan.saturating_sub(ARG_VALUE_END.len() - 1));
                let found = find_counted(&raw[start..], ARG_VALUE_END).map(|rel| start + rel);
                if found.is_none() {
                    self.cursor.scan = raw.len();
                }
                return Ok(found);
            }
            Some(false) => {
                return match self.cursor.json.advance(raw, ARG_VALUE_END) {
                    Scan::At(close) => Ok(Some(close)),
                    Scan::Off => Err(ToolError::Stopped), // off the grammar's form: finish decides
                    _ => Ok(None),
                };
            }
            None => {}
        }
        // Python counts LONGEST characters back; no tag lies before scan, so a start of LONGEST bytes back (at a
        // character boundary) finds the same tags.
        let start = raw.floor_char_boundary(self.cursor.scan.saturating_sub(LONGEST));
        let close = find_counted(&raw[start..], ARG_VALUE_END).map(|i| start + i);
        if find_counted(&raw[start..close.unwrap_or(raw.len())], CALL_END).is_some() {
            return Err(ToolError::Stopped);
        }
        self.cursor.scan = raw.len();
        Ok(close)
    }

    /// Hy4CallStream.held_tags.
    fn held_tags(&self) -> &'static [&'static str] {
        if self.raw.is_some() {
            &[ARG_VALUE_END]
        } else {
            &[ARG_VALUE_END, CALL_END]
        }
    }

    /// Hy4CallStream._string.
    fn hy4_string(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let raw = &text[self.value_start..];
        let close = self.hy4_value_end(raw)?;
        let value = match close {
            None => &raw[..raw.len() - held_suffix(raw, self.held_tags())],
            Some(close) => &raw[..close],
        };
        if value.len() > self.value_sent {
            let piece = dumps_str(&value[self.value_sent..]);
            self.send(deltas, &piece[1..piece.len() - 1]);
            self.value_sent = value.len();
        }
        let Some(close) = close else { return Ok(false) };
        self.send(deltas, "\"");
        self.pos = self.value_start + close + ARG_VALUE_END.len();
        self.state = State::Parameters;
        Ok(true)
    }

    /// Hy4CallStream._value.
    fn hy4_value(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let raw = &text[self.value_start..];
        let Some(close) = self.hy4_value_end(raw)? else { return Ok(false) };
        if self.buffering() {
            // end_call validates the complete call before it goes out.
            self.pos = self.value_start + close + ARG_VALUE_END.len();
            self.state = State::Parameters;
            return Ok(true);
        }
        let definitions = self.definitions.clone();
        let schema = dict_get(&definitions[self.name.as_str()], "parameters", &EMPTY_DICT)?;
        let properties = Self::properties(&definitions, &self.name)?;
        let property = dict_get(properties, &self.key, &EMPTY_DICT)?;
        // As parse_call: argument_value trims one newline at each end, so the raw value gets one of each.
        let mut soft = Vec::new();
        let soft = if self.strict { None } else { Some(&mut soft) };
        let wrapped = format!("\n{}\n", &raw[..close]);
        let parsed = argument_value(&wrapped, property, schema, &mut self.budget, soft, self.whole)?;
        let head = if self.keys.len() == 1 { "{" } else { "," };
        let piece = format!("{head}{}:{}", dumps_str(&self.key), dumps(&parsed)?);
        self.send(deltas, &piece);
        self.pos = self.value_start + close + ARG_VALUE_END.len();
        self.state = State::Parameters;
        Ok(true)
    }

    /// Hy4CallStream.end_call.
    fn end_call(&mut self, text: &str, end: usize, deltas: &mut Vec<Value>) -> ToolResult<()> {
        let definitions = self.definitions.clone();
        let mut soft = Vec::new();
        let call =
            parse_call(&text[self.call_start..end], &definitions, &mut self.budget, Some(&mut soft), self.whole)?;
        let arguments = call.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str);
        let arguments = arguments.expect("a parsed call has arguments text");
        let sent = &self.calls.last().expect("a call is open").sent;
        if !arguments.starts_with(sent.as_str()) {
            return Err(ToolError::Stopped);
        }
        let piece = arguments[sent.len()..].to_string();
        self.send(deltas, &piece);
        self.pos = end + CALL_END.len();
        self.state = State::Between;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::hy4::{ARG_KEY_END, ARG_VALUE};

    #[test]
    fn key_value_sep_matches_hy4_constants() {
        assert_eq!(KEY_VALUE_SEP, format!("{ARG_KEY_END}{ARG_VALUE}"));
    }
}

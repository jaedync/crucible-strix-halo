//! server/hy4_format.py, the output side: the Hy4-flash (model_type hy_v4_flash) tags, token IDs and the tool-call
//! parser (Hy4ToolOutput, a [Flavor::Hy4] ToolOutput). The template, start and backend parts stay in Python.
//!
//! Each structural tag is one added token with the checkpoint suffix ":opensource". A tool block is <tool_calls>,
//! then for each call <tool_call>NAME, then pairs <arg_key>K</arg_key><arg_value>V</arg_value>, then </tool_call>,
//! and at the end </tool_calls>. A string value is raw text; another value is JSON.
//!
//! Positions are byte offsets. Every tool tag is ASCII, so each position falls on a character boundary.
use super::frame::{raw_string, Definitions, Scan};
use super::hy4_frame::{block_end, call_end, value_close};
use super::output::{argument_value, call_value, pass_name, unchecked, Flavor, Soft, ToolOutput};
use super::schema::{matches, resolve, WorkBudget};
use super::{dict_get, held_suffix, malformed, new_call_id, ToolError, ToolResult, EMPTY_DICT};
use crate::pystr;
use crate::value::{Dict, Value};

pub const SUFFIX: &str = ":opensource";
pub const VOCAB_SIZE: u32 = 120832;
pub const TURN_START: &str = "<\u{ff5c}hy_start:opensource\u{ff5c}>";
pub const TURN_MIDDLE: &str = "<\u{ff5c}hy_middle:opensource\u{ff5c}>";
pub const TURN_END: &str = "<\u{ff5c}hy_end:opensource\u{ff5c}>";
pub const THINK: &str = "<think:opensource>";
pub const THINK_END: &str = "</think:opensource>";
pub const CALLS: &str = "<tool_calls:opensource>";
pub const CALLS_END: &str = "</tool_calls:opensource>";
pub const CALL: &str = "<tool_call:opensource>";
pub const CALL_END: &str = "</tool_call:opensource>";
pub const ARG_KEY: &str = "<arg_key:opensource>";
pub const ARG_KEY_END: &str = "</arg_key:opensource>";
pub const ARG_VALUE: &str = "<arg_value:opensource>";
pub const ARG_VALUE_END: &str = "</arg_value:opensource>";
/// SPECIAL_IDS: the IDs from tokenizer.json (the tokenizer check compares them at load time).
pub const SPECIAL_IDS: [(&str, u32); 13] = [
    (TURN_START, 120000),
    (TURN_MIDDLE, 120001),
    (TURN_END, 120025),
    (THINK, 120029),
    (THINK_END, 120030),
    (CALL, 120033),
    (CALL_END, 120034),
    (CALLS, 120035),
    (CALLS_END, 120036),
    (ARG_KEY, 120040),
    (ARG_KEY_END, 120041),
    (ARG_VALUE, 120042),
    (ARG_VALUE_END, 120043),
];
/// STOP_IDS: SPECIAL_IDS[TURN_END].
pub const STOP_IDS: [u32; 1] = [120025];
/// MARKER_IDS: the token classes of crucible_turn (the think end, then a tool block from start to end).
pub const MARKER_IDS: [u32; 3] = [120030, 120035, 120036];
pub const TAGS: [&str; 8] = [CALLS, CALLS_END, CALL, CALL_END, ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END];
pub const MODEL_TYPE: &str = "hy_v4_flash";

/// hy4_format.special_id: SPECIAL_IDS[tag].
pub fn special_id(tag: &str) -> Option<u32> {
    SPECIAL_IDS.iter().find(|(name, _)| *name == tag).map(|(_, id)| *id)
}

/// hy4_format.gap: the index after the white space at text[pos..] (str.isspace, as the stream's lstrip).
pub fn gap(text: &str, pos: usize) -> usize {
    text.len() - pystr::lstrip(&text[pos..]).len()
}

/// hy4_format.read_pairs: [(key, raw value)] of the argument pairs in rest (the text after the name). A strict tool's
/// value ends where its grammar ends it (hy4_frame.value_close); another value ends at its first "</arg_value>".
pub fn read_pairs<'t>(
    rest: &'t str,
    properties: &Value,
    root: &Value,
    strict: bool,
    b: &mut WorkBudget,
) -> ToolResult<Vec<(&'t str, &'t str)>> {
    let mut pairs = Vec::new();
    let mut pos = gap(rest, 0);
    while pos < rest.len() {
        if !rest[pos..].starts_with(ARG_KEY) {
            return Err(malformed("unexpected text between the argument tags.", "parameter_tag"));
        }
        let key_start = pos + ARG_KEY.len();
        let key_end = rest[key_start..].find(ARG_KEY_END).map(|i| key_start + i);
        let Some(key_end) = key_end.filter(|end| rest[end + ARG_KEY_END.len()..].starts_with(ARG_VALUE)) else {
            return Err(malformed("expected an argument key and value tag.", "parameter_tag"));
        };
        let key = &rest[key_start..key_end];
        let value = key_end + ARG_KEY_END.len() + ARG_VALUE.len();
        let mut close = Scan::Off;
        if strict {
            if let Some(schema) = properties.get(key) {
                close = value_close(rest, value, raw_string(schema, root, b)?);
            }
        }
        if close == Scan::Off {
            close = rest[value..].find(ARG_VALUE_END).map_or(Scan::Open, |i| Scan::At(value + i));
        }
        let Scan::At(close) = close else {
            return Err(malformed("an argument end tag is missing.", "incomplete_call"));
        };
        pairs.push((key, &rest[value..close]));
        pos = gap(rest, close + ARG_VALUE_END.len());
    }
    Ok(pairs)
}

/// hy4_format.parse_call: one call from the text between "<tool_call>" and "</tool_call>", in
/// tool_output.parse_function's shape. soft (unchecked) collects the schema-only codes; a strict tool checks strictly.
pub fn parse_call(
    body: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Value> {
    let (name, rest) = match body.find(ARG_KEY) {
        None => (body, ""),
        Some(start) => (&body[..start], &body[start..]),
    };
    let name = pystr::strip(name);
    if name.is_empty() || TAGS.iter().any(|tag| name.contains(tag)) {
        return Err(malformed("expected a function name.", "function_tag"));
    }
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
    let schema = match definition {
        Some(d) => dict_get(d, "parameters", &EMPTY_DICT)?,
        None => &EMPTY_DICT,
    };
    let resolved = resolve(schema, schema, 0, b)?;
    let properties = match resolved {
        Value::Dict(_) => dict_get(resolved, "properties", &EMPTY_DICT)?,
        _ => &EMPTY_DICT,
    };
    let first = soft.as_ref().map_or(0, |s| s.len());
    let mut arguments = Dict::new();
    for (key, raw) in read_pairs(rest, properties, schema, strict, b)? {
        if arguments.contains_key(key) {
            return Err(malformed("parameter names must be unique.", "duplicate_parameter"));
        }
        // argument_value trims one newline at each end (the Qwen form); the Hy4 value has none, so add them.
        let property = dict_get(properties, key, &EMPTY_DICT)?;
        let value = argument_value(&format!("\n{raw}\n"), property, schema, b, soft.as_deref_mut(), whole)?;
        arguments.insert(key.to_string(), value);
    }
    if !matches(&Value::Dict(arguments.clone()), schema, schema, b)? && soft.as_ref().is_none_or(|s| s.len() == first) {
        unchecked(&mut soft, "schema_mismatch", "arguments do not match the advertised object schema.")?;
    }
    call_value(new_call_id(), name, &arguments)
}

/// hy4_format.parse_block: the calls of a tool block (text starts with "<tool_calls>"), read by its structure
/// (hy4_frame.call_end). A malformed block gives the 502 error of tool_output.malformed.
pub fn parse_block(
    text: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Vec<Value>> {
    let mut calls = Vec::new();
    let mut pos = gap(text, CALLS.len());
    while !text[pos..].starts_with(CALLS_END) {
        if !text[pos..].starts_with(CALL) {
            let rest = &text[pos..];
            if CALL.starts_with(rest) || CALLS_END.starts_with(rest) {
                return Err(malformed("the tool block is not closed.", "incomplete_call"));
            }
            return Err(malformed("expected a tool call tag.", "function_tag"));
        }
        let Scan::At(end) = call_end(text, pos, definitions, b)? else {
            return Err(malformed("a tool call end tag is missing.", "incomplete_call"));
        };
        calls.push(parse_call(&text[pos + CALL.len()..end], definitions, b, soft.as_deref_mut(), whole)?);
        pos = gap(text, end + CALL_END.len());
    }
    if !pystr::strip(&text[pos + CALLS_END.len()..]).is_empty() {
        return Err(malformed("unexpected text after the tool block.", "unexpected_text"));
    }
    if calls.is_empty() {
        return Err(malformed("the tool block holds no call.", "function_tag"));
    }
    Ok(calls)
}

/// hy4_format.parse_tool_calls: (content, calls) for the full generated answer. A malformed block (an ApiError in
/// the original) keeps the whole text as content.
pub fn parse_tool_calls(text: &str, definitions: &Definitions, b: &mut WorkBudget) -> ToolResult<(String, Vec<Value>)> {
    let Some(start) = text.find(CALLS) else { return Ok((text.to_string(), Vec::new())) };
    match parse_block(&text[start..], definitions, b, Some(&mut Vec::new()), false) {
        Ok(calls) => Ok((text[..start].to_string(), calls)),
        Err(ToolError::Malformed { .. } | ToolError::Api(_)) => Ok((text.to_string(), Vec::new())),
        Err(other) => Err(other),
    }
}

/// hy4_format.held: the length of the suffix of text that can start the tool block marker.
pub fn held(text: &str) -> usize {
    held_suffix(text, &[CALLS])
}

/// hy4_format.Hy4ToolOutput: the overridden methods of ToolOutput for the Hy4 tag form. Prose goes out until
/// "<tool_calls>". With a stream, the calls go out while the model writes them (hy4_stream.py); else whole when the
/// output ends. finish() is the shared one.
impl ToolOutput {
    /// Hy4ToolOutput.open_call: true inside a tool block that the model has not closed yet, read by its structure.
    pub(super) fn hy4_open_call(&self) -> ToolResult<bool> {
        let Some(text) = &self.calls_text else { return Ok(false) };
        Ok(block_end(text, &self.definitions, &mut WorkBudget::new())? == Scan::Open)
    }

    /// Hy4ToolOutput.feed.
    pub(super) fn hy4_feed(&mut self, text: &str) -> ToolResult<String> {
        debug_assert_eq!(self.flavor, Flavor::Hy4);
        if let Some(calls) = &mut self.calls_text {
            calls.push_str(text);
            self.hy4_advance()?;
            return Ok(String::new());
        }
        let combined = format!("{}{}", self.pending, text);
        let delta = match combined.find(CALLS) {
            None => {
                let keep = held(&combined);
                self.pending = combined[combined.len() - keep..].to_string();
                combined[..combined.len() - keep].to_string()
            }
            Some(marker) => {
                self.calls_text = Some(combined[marker..].to_string());
                self.pending.clear();
                self.hy4_advance()?;
                combined[..marker].to_string()
            }
        };
        self.content.push_str(&delta);
        Ok(delta)
    }

    /// Hy4ToolOutput.advance.
    fn hy4_advance(&mut self) -> ToolResult<()> {
        let text = self.calls_text.as_deref().expect("advance runs with calls text");
        if let Some(stream) = &mut self.stream {
            let deltas = stream.advance(text)?;
            self.deltas.extend(deltas);
        }
        Ok(())
    }

    /// Hy4ToolOutput.parse_calls.
    pub(super) fn hy4_parse_calls(&mut self) -> ToolResult<Vec<Value>> {
        let Some(text) = self.calls_text.clone() else {
            let pending = std::mem::take(&mut self.pending);
            self.content.push_str(&pending);
            return Ok(Vec::new());
        };
        parse_block(&text, &self.definitions, &mut WorkBudget::new(), Some(&mut self.unchecked), self.whole)
    }
}

#[cfg(test)]
mod tests {
    //! Mirrors of server/tests/test_hy4_format.py (TagTests, ToolParseTests, ThinkTests, ToolOutputTests).
    use super::*;
    use crate::pyjson;
    use crate::thinking::{ThinkSplitter, END};
    use crate::tools::frame::{Definitions, FUNCTION};
    use crate::tools::output::{parse_function, ToolRequest, CHECKPOINT};

    const TOOLS: &str = r#"[
      {"name": "read", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "limit": {"type": "integer"}, "opts": {"type": "object"}}}},
      {"name": "noargs", "parameters": {"type": "object", "properties": {}}}]"#;
    const STRICT: &str = r#"[{"name": "put", "strict": true, "parameters": {"type": "object", "required": ["text"],
      "additionalProperties": false, "properties": {"text": {"type": "string"}, "obj": {"type": "object"}}}}]"#;

    fn functions(text: &str) -> Vec<Value> {
        pyjson::loads(text).expect("json").as_list().expect("a list").to_vec()
    }

    fn definitions(text: &str) -> Definitions {
        functions(text).into_iter().map(|f| (f.get("name").and_then(Value::as_str).unwrap().to_string(), f)).collect()
    }

    fn call(name: &str, arguments: &[(&str, &str)]) -> String {
        let body: String = arguments
            .iter()
            .map(|(key, value)| format!("{ARG_KEY}{key}{ARG_KEY_END}{ARG_VALUE}{value}{ARG_VALUE_END}"))
            .collect();
        format!("{CALL}{name}{body}{CALL_END}")
    }

    fn arguments(call: &Value) -> &str {
        call.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str).expect("arguments")
    }

    fn name_of(call: &Value) -> &str {
        call.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).expect("a name")
    }

    fn parse(text: &str) -> (String, Vec<Value>) {
        parse_tool_calls(text, &definitions(TOOLS), &mut WorkBudget::new()).expect("no uncaught error")
    }

    // TagTests

    #[test]
    fn tags_carry_the_checkpoint_suffix() {
        assert_eq!(THINK_END, "</think:opensource>");
        assert_eq!(CALLS, "<tool_calls:opensource>");
        assert_eq!(TURN_END, "<\u{ff5c}hy_end:opensource\u{ff5c}>");
        for tag in TAGS.iter().chain([THINK, THINK_END].iter()) {
            assert!(tag.ends_with(&format!("{SUFFIX}>")), "{tag}");
        }
    }

    #[test]
    fn ids_match_the_checkpoint_tokenizer() {
        assert_eq!(VOCAB_SIZE, 120832);
        assert_eq!(STOP_IDS, [120025]);
        assert_eq!(special_id(TURN_END), Some(STOP_IDS[0]));
        assert_eq!(special_id(THINK_END), Some(120030));
        assert_eq!(special_id(CALLS), Some(120035));
        assert_eq!(special_id(ARG_VALUE_END), Some(120043));
        assert_eq!(MARKER_IDS.map(Some), [special_id(THINK_END), special_id(CALLS), special_id(CALLS_END)]);
    }

    // ToolParseTests

    #[test]
    fn text_without_a_block_is_content() {
        let (content, calls) = parse("no tools <tool_call> here");
        assert_eq!((content.as_str(), calls.len()), ("no tools <tool_call> here", 0));
    }

    #[test]
    fn two_calls_with_typed_values() {
        let text = format!(
            "Let me look.{CALLS}{}{}{CALLS_END}",
            call("read", &[("path", "a b.txt"), ("limit", "20"), ("opts", r#"{"x": [1]}"#)]),
            call("noargs", &[])
        );
        let (content, calls) = parse(&text);
        assert_eq!(content, "Let me look.");
        assert_eq!(calls.iter().map(name_of).collect::<Vec<_>>(), ["read", "noargs"]);
        assert_eq!(arguments(&calls[0]), r#"{"path":"a b.txt","limit":20,"opts":{"x":[1]}}"#);
        assert_eq!(arguments(&calls[1]), "{}");
    }

    #[test]
    fn a_string_value_stays_raw_text() {
        let (_, calls) = parse(&format!("{CALLS}{}{CALLS_END}", call("read", &[("path", "\n{\"not\": \"json\"} ")])));
        assert_eq!(arguments(&calls[0]), r#"{"path":"\n{\"not\": \"json\"} "}"#);
    }

    #[test]
    fn the_call_shape_is_the_checkpoint_parser_shape() {
        let (_, ours) = parse(&format!("{CALLS}{}{CALLS_END}", call("read", &[("path", "x")])));
        let block = "<function=read>\n<parameter=path>\nx\n</parameter>\n</function>";
        let theirs = parse_function(block, &definitions(TOOLS), &mut WorkBudget::new(), None, &CHECKPOINT, false);
        let theirs = theirs.expect("a call");
        let keys = |v: &Value| v.as_dict().expect("a dict").keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&ours[0]), keys(&theirs));
        assert_eq!(pyjson::dumps(ours[0].get("type").unwrap()), pyjson::dumps(theirs.get("type").unwrap()));
        assert_eq!(pyjson::dumps(ours[0].get("function").unwrap()), pyjson::dumps(theirs.get("function").unwrap()));
        assert!(ours[0].get("id").and_then(Value::as_str).unwrap().starts_with("call_"));
        assert!(FUNCTION.is_match(block));
    }

    #[test]
    fn a_malformed_block_stays_content() {
        let texts = [
            format!("{CALLS}{CALL}read{ARG_KEY}path{CALLS_END}"),
            format!("{CALLS}{}", call("read", &[("path", "x")])),
            format!("{CALLS}{CALL}{CALL_END}{CALLS_END}"),
            format!("{CALLS}{}junk{CALLS_END}", call("read", &[("path", "x")])),
        ];
        for text in texts {
            let (content, calls) = parse(&text);
            assert_eq!((content.as_str(), calls.len()), (text.as_str(), 0), "{text}");
        }
    }

    // ThinkTests

    #[test]
    fn the_hy4_close_tag_splits_reasoning() {
        let mut splitter = ThinkSplitter::new(true, THINK_END, None);
        let pieces: Vec<_> = ["plan</thi", "nk:open", "source>Answer"].iter().map(|t| splitter.feed(t, None)).collect();
        assert_eq!(pieces.iter().map(|p| p.0.as_str()).collect::<String>(), "plan");
        assert_eq!(pieces.iter().map(|p| p.1.as_str()).collect::<String>(), "Answer");
    }

    #[test]
    fn the_default_close_tag_is_unchanged() {
        assert_eq!(ThinkSplitter::new(true, END, None).feed("a</think>\n\nb", None), ("a".into(), "b".into()));
    }

    // ToolOutputTests: Hy4ToolOutput through ToolOutput.finish, the real reply path.

    fn tool_request(functions_json: &str, tool_choice: Value) -> ToolRequest {
        let tools = functions(functions_json)
            .into_iter()
            .map(|f| {
                let mut tool = Dict::new();
                tool.insert("type".into(), Value::str("function"));
                tool.insert("function".into(), f);
                Value::Dict(tool)
            })
            .collect();
        ToolRequest { tools, tool_choice, parallel_tool_calls: true, constraint: false }
    }

    fn output(functions_json: &str, tool_choice: &str) -> ToolOutput {
        ToolOutput::new(Flavor::Hy4, tool_request(functions_json, Value::str(tool_choice)), false, false).unwrap()
    }

    fn run_output(pieces: &[&str], tool_choice: &str) -> (String, (Value, Vec<Value>, String), ToolOutput) {
        let mut out = output(TOOLS, tool_choice);
        let streamed: String = pieces.iter().map(|p| out.feed(p).unwrap()).collect();
        let finished = out.finish("stop").unwrap();
        (streamed, finished, out)
    }

    fn content(message: &Value) -> Option<&str> {
        message.get("content").and_then(Value::as_str)
    }

    fn calls(message: &Value) -> &[Value] {
        message.get("tool_calls").and_then(Value::as_list).unwrap_or(&[])
    }

    #[test]
    fn prose_then_calls() {
        let text = format!("Look.{CALLS}{}{CALLS_END}", call("read", &[("path", "x"), ("limit", "3")]));
        let (streamed, (message, deltas, reason), out) = run_output(&[&text[..7], &text[7..30], &text[30..]], "auto");
        assert_eq!(streamed, "Look.");
        assert_eq!(reason, "tool_calls");
        assert_eq!(content(&message), Some("Look."));
        assert_eq!(arguments(&calls(&message)[0]), r#"{"path":"x","limit":3}"#);
        let first = &deltas[0].get("tool_calls").and_then(Value::as_list).unwrap()[0];
        assert!(matches!(first.get("index"), Some(Value::Int(0))));
        assert!(!out.open_call().unwrap());
    }

    #[test]
    fn a_partial_marker_is_held_then_released() {
        let (streamed, (message, _, reason), _) = run_output(&["a <tool_ca", "ll> b"], "auto");
        assert_eq!(streamed, "a <tool_call> b");
        assert_eq!((content(&message), reason.as_str()), (Some("a <tool_call> b"), "stop"));
    }

    #[test]
    fn a_strict_json_value_can_hold_the_tags() {
        let soup = format!("{ARG_VALUE_END}{CALL_END}{CALLS_END}");
        let obj = format!("{{\"s\": \"{soup}\"}}");
        let text_value = format!("t{CALL_END}");
        let text = format!("{CALLS}{}{CALLS_END}", call("put", &[("text", &text_value), ("obj", &obj)]));
        let mut out = output(STRICT, "auto");
        let cut = text.find(&soup).unwrap() + soup.len();
        out.feed(&text[..cut]).unwrap();
        assert!(out.open_call().unwrap());
        out.feed(&text[cut..]).unwrap();
        assert!(!out.open_call().unwrap());
        let (message, _, reason) = out.finish("stop").unwrap();
        assert_eq!(reason, "tool_calls");
        let want = format!("{{\"text\":\"t{CALL_END}\",\"obj\":{{\"s\":\"{soup}\"}}}}");
        assert_eq!(arguments(&calls(&message)[0]), want);
    }

    #[test]
    fn a_loose_value_ends_at_its_own_end_tag() {
        let path = format!("a{CALLS}b");
        let text = format!("{CALLS}{}{CALLS_END}", call("read", &[("path", &path)]));
        let (_, (message, _, _), _) = run_output(&[&text], "auto");
        assert_eq!(arguments(&calls(&message)[0]), format!("{{\"path\":\"{path}\"}}"));
        // The call end tag in it is data, as in the other tag families. Two joined calls are malformed.
        let path = format!("a{CALL_END}b");
        let text = format!("{CALLS}{}{CALLS_END}", call("read", &[("path", &path)]));
        let (_, (message, _, _), _) = run_output(&[&text], "auto");
        assert_eq!(arguments(&calls(&message)[0]), format!("{{\"path\":\"{path}\"}}"));
        let joined = format!(
            "{CALLS}{CALL}read{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}a{CALL_END}{}{CALLS_END}",
            call("read", &[("path", "b")])
        );
        let (_, (message, _, _), out) = run_output(&[&joined], "auto");
        assert_eq!((content(&message), out.invalid.as_deref()), (Some(joined.as_str()), Some("incomplete_call")));
    }

    #[test]
    fn a_cut_block_falls_back_to_content() {
        let text = format!("{CALLS}{CALL}read{ARG_KEY}path");
        let mut out = output(TOOLS, "auto");
        out.feed(&text).unwrap();
        assert!(out.open_call().unwrap());
        let (message, deltas, reason) = out.finish("length").unwrap();
        assert_eq!((content(&message), deltas.len(), reason.as_str()), (Some(text.as_str()), 0, "length"));
        assert_eq!(out.invalid.as_deref(), Some("incomplete_call"));
    }

    #[test]
    fn tool_choice_none_rejects_a_call() {
        let text = format!("{CALLS}{}{CALLS_END}", call("read", &[("path", "x")]));
        let (_, (message, _, _), out) = run_output(&[&text], "none");
        assert_eq!(content(&message), Some(text.as_str()));
        assert_eq!(out.invalid.as_deref(), Some("tool_choice"));
    }

    #[test]
    fn a_schema_failure_passes_unchecked() {
        let text = format!("{CALLS}{}{CALLS_END}", call("read", &[("limit", "many")]));
        let (_, (message, _, _), out) = run_output(&[&text], "auto");
        assert_eq!(arguments(&calls(&message)[0]), r#"{"limit":"many"}"#);
        assert!(out.unchecked.contains(&"parameter_json"));
    }

    // Port checks of the parts that the Python tests reach only through the parser.

    #[test]
    fn gap_and_held_count_python_white_space_and_the_marker() {
        assert_eq!(gap("a\u{1c} \u{3000}b", 1), "a\u{1c} \u{3000}".len());
        assert_eq!(held("text <tool_calls:open"), "<tool_calls:open".len());
        assert_eq!(held("雪<"), 1);
        assert_eq!(held("<tool_call:"), 0);
    }

    #[test]
    fn an_unknown_name_passes_only_in_the_pass_form() {
        let defs = definitions(TOOLS);
        let mut soft = Vec::new();
        let body = format!("other{ARG_KEY}a{ARG_KEY_END}{ARG_VALUE}1{ARG_VALUE_END}");
        let one = parse_call(&body, &defs, &mut WorkBudget::new(), Some(&mut soft), false).unwrap();
        assert_eq!((arguments(&one), soft.as_slice()), (r#"{"a":1}"#, ["unknown_function"].as_slice()));
        let bad = parse_call("bad name", &defs, &mut WorkBudget::new(), Some(&mut Vec::new()), false);
        assert!(matches!(bad, Err(ToolError::Malformed { code: "unknown_function", .. })));
        let tagged = parse_call(&format!("x{CALL}"), &defs, &mut WorkBudget::new(), None, false);
        assert!(matches!(tagged, Err(ToolError::Malformed { code: "function_tag", .. })));
    }
}

//! The parity gate of Pillar 2 M1: replay the Python recordings (parity/record_plugin.py, parity/build_corpus.py)
//! against this crate. Every case must give the same bytes, token IDs, values and error class as Python.
//!
//! PARITY_CORPUS=DIR (required) selects the corpus (cases-*.jsonl and files/); parity/run_parity.sh makes it and
//! runs this test. The corpus is not in the repository: its case and tokenizer files are data files that the leak
//! guard (tools/leak_guard.py) accepts only after a person reviews them. So the test is ignored in a plain cargo test.
//! PARITY_MIN_CASES (default 1) fails the run when fewer unique cases ran: the gate fails closed on an empty or cut
//! corpus.
use crucible_chat::content::{ContentEncoder, Kept};
use crucible_chat::pyjson;
use crucible_chat::qwen4::{self, EncodeOptions, Qwen4ChatEncoder, Segment};
use crucible_chat::template::{ChatTemplate, RenderOptions};
use crucible_chat::thinking::{self, ThinkSplitter};
use crucible_chat::tokenizer::{HfPair, SegmentTokenizer};
use crucible_chat::tools::frame::{self, Definitions, Scan};
use crucible_chat::tools::output::{self, Flavor, ToolOutput, ToolRequest};
use crucible_chat::tools::qwen4::{self as q4tools, Qwen4ToolParser, StreamingParseResult};
use crucible_chat::tools::schema::{self, WorkBudget};
use crucible_chat::tools::ToolError;
use crucible_chat::value::{Dict, Value};
use crucible_chat::Error;
use indexmap::IndexMap;
use regex::Regex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

type Check = Result<(), String>;

struct Corpus {
    dir: PathBuf,
    segment_tokenizers: HashMap<String, Rc<SegmentTokenizer>>,
    hf: HashMap<String, Rc<HfPair>>,
}

impl Corpus {
    fn file(&self, sha: &str) -> PathBuf {
        self.dir.join("files").join(sha)
    }

    fn text(&self, sha: &str) -> String {
        std::fs::read_to_string(self.file(sha)).expect("a corpus file")
    }

    /// A Qwen4SegmentTokenizer from its reference ({"qwen4_hf": sha} or {"qwen4_tiktoken": sha, "specials": {...}}).
    fn segment_tokenizer(&mut self, reference: &Value) -> Result<Rc<SegmentTokenizer>, String> {
        let key = pyjson::dumps(reference);
        if let Some(tok) = self.segment_tokenizers.get(&key) {
            return Ok(tok.clone());
        }
        let tok = if let Some(sha) = reference.get("qwen4_hf").and_then(Value::as_str) {
            SegmentTokenizer::from_hf(&self.file(sha)).map_err(|e| e.to_string())?
        } else if let Some(sha) = reference.get("qwen4_tiktoken").and_then(Value::as_str) {
            let specials: IndexMap<String, u32> = reference
                .get("specials")
                .and_then(Value::as_dict)
                .map(|d| d.iter().map(|(k, v)| (k.clone(), int(v) as u32)).collect())
                .unwrap_or_default();
            SegmentTokenizer::from_tiktoken(&self.file(sha), &specials).map_err(|e| e.to_string())?
        } else {
            return Err(format!("not a Qwen4 tokenizer reference: {key}"));
        };
        let tok = Rc::new(tok);
        self.segment_tokenizers.insert(key, tok.clone());
        Ok(tok)
    }

    fn hf(&mut self, sha: &str) -> Rc<HfPair> {
        if let Some(pair) = self.hf.get(sha) {
            return pair.clone();
        }
        let pair = Rc::new(HfPair::load(&self.file(sha)).expect("a tokenizer.json"));
        self.hf.insert(sha.to_string(), pair.clone());
        pair
    }
}

fn int(v: &Value) -> i64 {
    match v {
        Value::Int(i) => *i,
        Value::Bool(b) => i64::from(*b),
        other => panic!("not an int: {other:?}"),
    }
}

/// The corpus encodes a non-finite float as {"$float": repr}.
fn decode_floats(v: Value) -> Value {
    match v {
        Value::Dict(d) if d.len() == 1 && d.contains_key("$float") => match d["$float"].as_str().expect("a repr") {
            "nan" => Value::Float(f64::NAN),
            "inf" => Value::Float(f64::INFINITY),
            "-inf" => Value::Float(f64::NEG_INFINITY),
            other => panic!("float repr {other}"),
        },
        Value::Dict(d) => Value::Dict(d.into_iter().map(|(k, v)| (k, decode_floats(v))).collect()),
        Value::List(items) => Value::List(items.into_iter().map(decode_floats).collect()),
        other => other,
    }
}

/// Structural equality as JSON shows it: an int is not a float, true is not 1, dict order counts.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Big(x), Value::Big(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::List(x), Value::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Dict(x), Value::Dict(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|((k, v), (l, w))| k == l && same(v, w))
        }
        _ => false,
    }
}

fn show(v: &Value) -> String {
    let text = pyjson::dumps(v);
    if text.len() > 600 {
        format!("{}...({} bytes)", &text[..text.char_indices().nth(600).map_or(text.len(), |(i, _)| i)], text.len())
    } else {
        text
    }
}

fn expect(expected: &Value, got: &Value) -> Check {
    if same(expected, got) {
        Ok(())
    } else {
        Err(format!("python {}\n      rust   {}", show(expected), show(got)))
    }
}

fn ids_value(ids: &[u32]) -> Value {
    Value::List(ids.iter().map(|&i| Value::Int(i64::from(i))).collect())
}

fn labels_value(labels: &[i64]) -> Value {
    Value::List(labels.iter().map(|&i| Value::Int(i)).collect())
}

fn str_value(s: &str) -> Value {
    Value::str(s)
}

fn get<'a>(v: &'a Value, key: &str) -> &'a Value {
    static NULL: Value = Value::Null;
    v.get(key).unwrap_or(&NULL)
}

fn text_of(v: &Value, key: &str) -> String {
    get(v, key).as_str().unwrap_or_else(|| panic!("{key} is not a str")).to_string()
}

/// Python's error class as recorded: the base class name (ValueError, TypeError, KeyError, AttributeError).
fn python_base(error: &Value) -> String {
    get(error, "base").as_str().unwrap_or("").to_string()
}

/// The message of a recorded ApiError (the text that the client gets), when the recording has it.
fn api_message(error: &Value) -> Option<&str> {
    matches!(get(error, "api"), Value::Bool(true)).then(|| get(error, "message").as_str()).flatten()
}

/// A crate error against the recorded Python error: ValueError (and ApiError, with the same message) is Error::Value;
/// TypeError, KeyError and AttributeError are Error::Type; a template or tokenizer error matches only an error of no
/// such class (a jinja2 TemplateError, a tokenizers exception) or a RecursionError.
fn expect_error(case: &Value, got: &Error) -> Check {
    let error = get(case, "error");
    let base = python_base(error);
    let ok = match got {
        Error::Value(message) => base == "ValueError" && api_message(error).is_none_or(|m| m == message),
        Error::Type(_) => matches!(base.as_str(), "TypeError" | "KeyError" | "AttributeError"),
        Error::Template(_) | Error::Tokenizer(_) => base.is_empty() || base == "RecursionError",
    };
    if ok {
        Ok(())
    } else {
        Err(format!("python raised {} ({base}); rust {got}", show(error)))
    }
}

fn expect_result(case: &Value, got: Result<Value, Error>) -> Check {
    match (case.get("out"), got) {
        (Some(out), Ok(v)) => expect(out, &v),
        (None, Err(e)) => expect_error(case, &e),
        (Some(out), Err(e)) => Err(format!("python gave {}; rust raised {e}", show(out))),
        (None, Ok(v)) => Err(format!("python raised {}; rust gave {}", show(get(case, "error")), show(&v))),
    }
}

/// A tool error against the recorded Python error: the ApiError status and code, or the exception's base class.
fn tool_error_matches(error: &Value, got: &ToolError) -> bool {
    let base = python_base(error);
    let api = matches!(get(error, "api"), Value::Bool(true));
    let status = get(error, "status").clone();
    match got {
        ToolError::Malformed { code, message } => {
            api && same(&status, &Value::Int(502))
                && get(error, "code").as_str() == Some(*code)
                && api_message(error).is_none_or(|m| m.strip_prefix("Malformed model tool call: ") == Some(message))
        }
        ToolError::Api(message) => {
            api && same(&status, &Value::Int(400)) && api_message(error).is_none_or(|m| m == message)
        }
        ToolError::Value(_) => base == "ValueError" && !api,
        ToolError::Type(_) => base == "TypeError",
        ToolError::Escape(_) => matches!(base.as_str(), "KeyError" | "AttributeError"),
        ToolError::Stopped => get(error, "class").as_str() == Some("Stopped"),
    }
}

fn expect_tool_result(case: &Value, got: Result<Value, ToolError>) -> Check {
    match (case.get("out"), got) {
        (Some(out), Ok(v)) => expect(out, &v),
        (None, Err(e)) if tool_error_matches(get(case, "error"), &e) => Ok(()),
        (None, Err(e)) => Err(format!("python raised {}; rust raised {e}", show(get(case, "error")))),
        (Some(out), Err(e)) => Err(format!("python gave {}; rust raised {e}", show(out))),
        (None, Ok(v)) => Err(format!("python raised {}; rust gave {}", show(get(case, "error")), show(&v))),
    }
}

fn segments_value(segs: &[Segment]) -> Value {
    Value::List(
        segs.iter()
            .map(|s| {
                Value::List(vec![
                    Value::str(s.text.as_str()),
                    Value::Bool(s.allow_special),
                    Value::Bool(s.trainable),
                    Value::str(&s.tag),
                ])
            })
            .collect(),
    )
}

fn segments_from(v: &Value) -> Vec<Segment> {
    v.as_list()
        .expect("segments")
        .iter()
        .map(|s| {
            let s = s.as_list().expect("a segment");
            Segment {
                text: s[0].as_str().expect("text").into(),
                allow_special: matches!(s[1], Value::Bool(true)),
                trainable: matches!(s[2], Value::Bool(true)),
                tag: s[3].as_str().expect("tag").to_string(),
            }
        })
        .collect()
}

fn list_of(v: &Value) -> Vec<Value> {
    match v {
        Value::Null => Vec::new(),
        Value::List(items) => items.clone(),
        other => vec![other.clone()],
    }
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_list().expect("ids").iter().map(|i| int(i) as u32).collect()
}

fn encode_options(kw: &Value) -> EncodeOptions {
    let mut options = EncodeOptions::default();
    if let Some(v) = kw.get("add_generation_prompt") {
        options.add_generation_prompt = v.truthy();
    }
    if let Some(v) = kw.get("enable_thinking") {
        options.enable_thinking = v.clone();
    }
    if let Some(v) = kw.get("reasoning_effort") {
        options.reasoning_effort = v.clone();
    }
    if let Some(v) = kw.get("preserve_thinking") {
        options.preserve_thinking = v.clone();
    }
    options
}

fn encoder_of(input: &Value) -> Qwen4ChatEncoder {
    Qwen4ChatEncoder {
        strict_arguments: !matches!(input.get("strict_arguments"), Some(Value::Bool(false))),
        reorder_tool_results: !matches!(input.get("reorder_tool_results"), Some(Value::Bool(false))),
    }
}

fn qwen4_encode(case: &Value) -> Check {
    let input = get(case, "in");
    let encoder = encoder_of(input);
    let result = encoder
        .encode(&list_of(get(input, "messages")), get(input, "tools"), &encode_options(get(input, "kw")))
        .map(|segs| segments_value(&segs));
    expect_result(case, result)
}

fn qwen4_render_tokens(corpus: &mut Corpus, case: &Value, labels: bool) -> Check {
    let input = get(case, "in");
    let tok = corpus.segment_tokenizer(get(input, "tok"))?;
    let encoder = encoder_of(input);
    let result = encoder
        .encode(&list_of(get(input, "messages")), get(input, "tools"), &encode_options(get(input, "kw")))
        .and_then(|segs| {
            if labels {
                let (ids, labels) = encoder.to_tokens_and_labels(&tok, &segs)?;
                Ok(Value::List(vec![ids_value(&ids), labels_value(&labels)]))
            } else {
                Ok(ids_value(&encoder.to_tokens(&tok, &segs)?))
            }
        });
    expect_result(case, result)
}

fn qwen4_to_tokens(corpus: &mut Corpus, case: &Value, labels: bool) -> Check {
    let input = get(case, "in");
    let tok = corpus.segment_tokenizer(get(input, "tok"))?;
    let segs = segments_from(get(input, "segments"));
    let encoder = Qwen4ChatEncoder::default();
    let result = if labels {
        encoder
            .to_tokens_and_labels(&tok, &segs)
            .map(|(ids, labels)| Value::List(vec![ids_value(&ids), labels_value(&labels)]))
    } else {
        encoder.to_tokens(&tok, &segs).map(|ids| ids_value(&ids))
    };
    expect_result(case, result)
}

fn qwen4_prompt(corpus: &mut Corpus, case: &Value) -> Check {
    let input = get(case, "in");
    let tok = corpus.segment_tokenizer(get(input, "tok"))?;
    let result = (|| {
        let (prepared, available) = qwen4::prepare_chat_inputs(
            &list_of(get(input, "messages")),
            get(input, "tools"),
            get(input, "tool_choice"),
        )?;
        let level = qwen4::template_effort(
            get(input, "enable_thinking"),
            get(input, "effort_word"),
            get(input, "reasoning_effort"),
        );
        let options = EncodeOptions {
            add_generation_prompt: true,
            enable_thinking: Value::Null,
            reasoning_effort: Value::str(level),
            preserve_thinking: get(input, "preserve_thinking").clone(),
        };
        let encoder = Qwen4ChatEncoder::default();
        let segs = encoder.encode(&prepared, &available, &options)?;
        let (ids, labels) = encoder.to_tokens_and_labels(&tok, &segs)?;
        let mut out = Dict::new();
        out.insert("ids".into(), ids_value(&ids));
        out.insert("labels".into(), labels_value(&labels));
        Ok(Value::Dict(out))
    })();
    expect_result(case, result)
}

fn evalset(corpus: &mut Corpus, case: &Value) -> Check {
    let input = get(case, "in");
    let tok = corpus.segment_tokenizer(get(input, "tok"))?;
    let encoder = Qwen4ChatEncoder::default();
    let options = EncodeOptions { reasoning_effort: get(input, "effort").clone(), ..EncodeOptions::default() };
    let segs =
        encoder.encode(&list_of(get(input, "messages")), get(input, "tools"), &options).map_err(|e| e.to_string())?;
    let (ids, labels) = encoder.to_tokens_and_labels(&tok, &segs).map_err(|e| e.to_string())?;
    let out = get(case, "out");
    expect(get(out, "ids"), &ids_value(&ids))?;
    expect(get(out, "labels"), &labels_value(&labels))
}

fn flashnext_prompt(corpus: &mut Corpus, case: &Value, templates: &mut HashMap<String, Rc<ChatTemplate>>) -> Check {
    let input = get(case, "in");
    let tok_sha = text_of(input, "tokenizer");
    let source_sha = text_of(input, "source");
    let template = templates
        .entry(source_sha.clone())
        .or_insert_with(|| {
            let special = get(input, "special_tokens").as_dict().cloned().unwrap_or_default();
            Rc::new(ChatTemplate::from_source(&corpus.text(&source_sha), false, special).expect("a template"))
        })
        .clone();
    let stop_ids = u32s(get(input, "stop_ids"));
    let encoder = ContentEncoder::new(&corpus.text(&tok_sha), &stop_ids).map_err(|e| e.to_string())?;
    let result = (|| {
        let (messages, tools, restore) =
            encoder.escape(&list_of(get(input, "messages")), &list_of(get(input, "tools")))?;
        let options = render_options(input, tools);
        let text = template.render(&messages, &options)?;
        Ok(ids_value(&encoder.encode(&text, &restore)?))
    })();
    expect_result(case, result)
}

fn render_options(input: &Value, tools: Vec<Value>) -> RenderOptions {
    RenderOptions {
        enable_thinking: get(input, "enable_thinking").truthy(),
        reasoning_effort: get(input, "reasoning_effort").as_str().unwrap_or("xhigh").to_string(),
        tools,
        tool_choice: get(input, "tool_choice").clone(),
        add_generation_prompt: !matches!(input.get("add_generation_prompt"), Some(Value::Bool(false))),
        preserve_thinking: match get(input, "preserve_thinking") {
            Value::Bool(b) => Some(*b),
            _ => None,
        },
        effort_word: get(input, "effort_word").as_str().map(str::to_string),
    }
}

fn chat_template_session(corpus: &Corpus, case: &Value) -> Check {
    let init = get(case, "init");
    let special = get(init, "special_tokens").as_dict().cloned().unwrap_or_default();
    let template =
        ChatTemplate::from_source(&corpus.text(&text_of(init, "source")), get(init, "qwen4").truthy(), special)
            .map_err(|e| e.to_string())?;
    for (n, op) in get(case, "ops").as_list().expect("ops").iter().enumerate() {
        let args = get(op, "args");
        let result = template
            .render(&list_of(get(args, "messages")), &render_options(args, list_of(get(args, "tools"))))
            .map(|t| str_value(&t));
        expect_result(op, result).map_err(|e| format!("op {n} render: {e}"))?;
    }
    Ok(())
}

fn byte_of_char(text: &str, chars: usize) -> usize {
    text.char_indices().nth(chars).map_or(text.len(), |(i, _)| i)
}

fn char_of_byte(text: &str, byte: usize) -> usize {
    text[..byte].chars().count()
}

fn kept_from(text: &str, v: &Value) -> Kept {
    v.as_list()
        .expect("kept")
        .iter()
        .map(|pair| {
            let pair = pair.as_list().expect("a pair");
            (byte_of_char(text, int(&pair[0]) as usize), pair[1].as_str().expect("a string").to_string())
        })
        .collect()
}

fn kept_value(text: &str, kept: &Kept) -> Value {
    let mut pairs: Vec<(usize, String)> = kept.iter().map(|(b, s)| (char_of_byte(text, *b), s.clone())).collect();
    pairs.sort();
    Value::List(pairs.into_iter().map(|(o, s)| Value::List(vec![Value::Int(o as i64), Value::Str(s)])).collect())
}

fn content_encoder_session(corpus: &mut Corpus, case: &Value) -> Check {
    let init = get(case, "init");
    let sha = text_of(init, "tokenizer");
    let mut encoder =
        ContentEncoder::new(&corpus.text(&sha), &u32s(get(init, "stop_ids"))).map_err(|e| e.to_string())?;
    let pair = corpus.hf(&sha);
    let stop: HashSet<u32> = u32s(get(init, "stop_ids")).into_iter().collect();
    let decode = move |ids: &[u32]| -> crucible_chat::Result<String> {
        let kept: Vec<u32> = ids.iter().copied().filter(|t| !stop.contains(t)).collect();
        pair.full.decode(&kept, false).map_err(|e| Error::Tokenizer(e.to_string()))
    };
    for (n, op) in get(case, "ops").as_list().expect("ops").iter().enumerate() {
        let args = get(op, "args");
        let name = text_of(op, "op");
        let text = get(args, "text").as_str().unwrap_or("").to_string();
        let result: Result<Value, Error> = match name.as_str() {
            "escape" => {
                encoder.escape(&list_of(get(args, "messages")), &list_of(get(args, "tools"))).map(|(m, t, r)| {
                    let mut out = Dict::new();
                    out.insert("messages".into(), Value::List(m));
                    out.insert("tools".into(), Value::List(t));
                    out.insert(
                        "restore".into(),
                        Value::Dict(r.into_iter().map(|(c, s)| (c.to_string(), Value::Str(s))).collect()),
                    );
                    Value::Dict(out)
                })
            }
            "encode" => {
                let restore: BTreeMap<char, String> = get(args, "restore")
                    .as_dict()
                    .map(|d| {
                        d.iter()
                            .map(|(k, v)| (k.chars().next().expect("a char"), v.as_str().unwrap_or("").to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                encoder.encode(&text, &restore).map(|ids| ids_value(&ids))
            }
            "encode_text" => {
                encoder.encode_text(&text, &kept_from(&text, get(args, "kept"))).map(|ids| ids_value(&ids))
            }
            "remember" => {
                if let Value::Int(limit) = get(args, "limit") {
                    encoder.generated_limit = *limit as usize;
                }
                encoder.remember(&text, kept_from(&text, get(args, "kept")));
                Ok(Value::Null)
            }
            "kept" => Ok(kept_value(&text, &encoder.kept(&text))),
            "has_special" => Ok(Value::Bool(encoder.has_special(&text))),
            "generated_strings" => {
                if let Value::Int(n) = get(args, "max_copies") {
                    encoder.max_copies = *n as usize;
                }
                encoder.generated_strings(&decode, &u32s(get(args, "ids")), &text).map(|k| kept_value(&text, &k))
            }
            other => return Err(format!("op {n}: unknown content encoder op {other}")),
        };
        expect_result(op, result).map_err(|e| format!("op {n} {name}: {e}"))?;
    }
    Ok(())
}

fn think_splitter_session(case: &Value) -> Check {
    let init = get(case, "init");
    let end_id = match get(init, "end_id") {
        Value::Null => None,
        v => Some(int(v) as u32),
    };
    let mut splitter = ThinkSplitter::new(get(init, "enabled").truthy(), &text_of(init, "end"), end_id);
    for (n, op) in get(case, "ops").as_list().expect("ops").iter().enumerate() {
        let args = get(op, "args");
        let (r, c) = match text_of(op, "op").as_str() {
            "feed" => {
                let token = match get(args, "token") {
                    Value::Null => None,
                    v => Some(int(v) as u32),
                };
                splitter.feed(&text_of(args, "text"), token)
            }
            _ => splitter.flush(),
        };
        expect(get(op, "out"), &Value::List(vec![Value::Str(r), Value::Str(c)])).map_err(|e| format!("op {n}: {e}"))?;
        if let Some(state) = op.get("state") {
            expect(get(state, "reasoning"), &str_value(&splitter.reasoning))
                .map_err(|e| format!("op {n} reasoning: {e}"))?;
            expect(get(state, "answer"), &str_value(&splitter.answer)).map_err(|e| format!("op {n} answer: {e}"))?;
        }
    }
    Ok(())
}

/// Replace each "call_" + 32 hex id by its order of first use in the session, on both sides.
struct Ids {
    re: Regex,
    seen: HashMap<String, usize>,
}

impl Ids {
    fn new() -> Self {
        Ids { re: Regex::new("call_[0-9a-f]{32}").expect("pattern"), seen: HashMap::new() }
    }

    fn normalize(&mut self, v: &Value) -> String {
        let text = pyjson::dumps(v);
        let mut out = String::new();
        let mut last = 0;
        for m in self.re.find_iter(&text) {
            out.push_str(&text[last..m.start()]);
            let next = self.seen.len();
            let n = *self.seen.entry(m.as_str().to_string()).or_insert(next);
            out.push_str(&format!("call_#{n}"));
            last = m.end();
        }
        out.push_str(&text[last..]);
        out
    }
}

fn request_of(v: &Value) -> ToolRequest {
    ToolRequest {
        tools: list_of(get(v, "tools")),
        tool_choice: get(v, "tool_choice").clone(),
        parallel_tool_calls: get(v, "parallel_tool_calls").truthy(),
        constraint: get(v, "constraint").truthy(),
    }
}

fn tool_output_session(case: &Value, flavor: Flavor) -> Check {
    let init = get(case, "init");
    let mut out = ToolOutput::new(
        flavor,
        request_of(get(init, "request")),
        get(init, "stream").truthy(),
        get(init, "whole").truthy(),
    )
    .map_err(|e| format!("init: {e}"))?;
    let (mut py_ids, mut rs_ids) = (Ids::new(), Ids::new());
    for (n, op) in get(case, "ops").as_list().expect("ops").iter().enumerate() {
        let args = get(op, "args");
        let name = text_of(op, "op");
        let result: Result<Value, ToolError> = match name.as_str() {
            "feed" => {
                if let Value::Bool(on) = get(args, "stream") {
                    if *on != out.stream.is_some() {
                        out.set_stream(*on);
                    }
                }
                out.feed(&text_of(args, "text")).map(Value::Str)
            }
            "take_deltas" => Ok(Value::List(out.take_deltas())),
            "open_call" => out.open_call().map(Value::Bool),
            "finish" => out
                .finish(&text_of(args, "reason"))
                .map(|(m, d, r)| Value::List(vec![m, Value::List(d), Value::Str(r)])),
            other => return Err(format!("op {n}: unknown tool output op {other}")),
        };
        match (op.get("out"), result) {
            (Some(expected), Ok(got)) => {
                let (e, g) = (py_ids.normalize(expected), rs_ids.normalize(&got));
                if e != g {
                    return Err(format!("op {n} {name}: python {e}\n      rust   {g}"));
                }
            }
            (None, Err(e)) if tool_error_matches(get(op, "error"), &e) => {}
            (expected, got) => {
                return Err(format!("op {n} {name}: python {expected:?} / {:?}; rust {got:?}", op.get("error")))
            }
        }
        if let Some(state) = op.get("state") {
            let mut mine = Dict::new();
            mine.insert("content".into(), Value::Str(out.content.clone()));
            mine.insert("pending".into(), Value::Str(out.pending.clone()));
            mine.insert("calls_text".into(), out.calls_text.clone().map_or(Value::Null, Value::Str));
            mine.insert("fallback".into(), Value::Bool(out.fallback));
            mine.insert("invalid".into(), out.invalid.clone().map_or(Value::Null, Value::Str));
            mine.insert("unchecked".into(), Value::List(out.unchecked.iter().map(|c| Value::str(*c)).collect()));
            mine.insert("free_text".into(), Value::Bool(out.free_text));
            expect(state, &Value::Dict(mine)).map_err(|e| format!("op {n} {name} state: {e}"))?;
        }
    }
    Ok(())
}

fn parse_result_value(r: &StreamingParseResult) -> Value {
    let mut d = Dict::new();
    d.insert("normal_text".into(), Value::str(&r.normal_text));
    d.insert(
        "calls".into(),
        Value::List(
            r.calls
                .iter()
                .map(|c| {
                    Value::List(vec![Value::Int(c.tool_index as i64), Value::str(&c.name), Value::str(&c.parameters)])
                })
                .collect(),
        ),
    );
    Value::Dict(d)
}

fn qwen4_tool_parser_session(case: &Value) -> Check {
    let mut parser = Qwen4ToolParser::new();
    for (n, op) in get(case, "ops").as_list().expect("ops").iter().enumerate() {
        let args = get(op, "args");
        let tools = list_of(get(args, "tools"));
        let name = text_of(op, "op");
        let result = match name.as_str() {
            "detect_and_parse" => Qwen4ToolParser::detect_and_parse(&text_of(args, "text"), &tools),
            "parse_streaming_increment" => parser.parse_streaming_increment(&text_of(args, "text"), &tools),
            _ => parser.finish(&tools),
        };
        expect_tool_result(op, result.map(|r| parse_result_value(&r))).map_err(|e| format!("op {n} {name}: {e}"))?;
    }
    Ok(())
}

fn definitions_of(v: &Value) -> Definitions {
    v.as_dict().cloned().unwrap_or_default()
}

fn scan_value(text: &str, scan: Scan) -> Value {
    match scan {
        Scan::At(i) => Value::Int(char_of_byte(text, i) as i64),
        Scan::Open => Value::Int(-1),
        Scan::Broken => Value::Int(-2),
        Scan::Off => Value::Null,
    }
}

fn run_case(corpus: &mut Corpus, case: &Value, templates: &mut HashMap<String, Rc<ChatTemplate>>) -> Check {
    let input = get(case, "in");
    match text_of(case, "kind").as_str() {
        "qwen4_encode" => qwen4_encode(case),
        "qwen4_render_tokens" => qwen4_render_tokens(corpus, case, false),
        "qwen4_render_tokens_and_labels" => qwen4_render_tokens(corpus, case, true),
        "qwen4_to_tokens" => qwen4_to_tokens(corpus, case, false),
        "qwen4_to_tokens_and_labels" => qwen4_to_tokens(corpus, case, true),
        "qwen4_tokenize" => {
            let tok = corpus.segment_tokenizer(get(input, "tok"))?;
            expect_result(
                case,
                tok.tokenize_segment(&text_of(input, "text"), get(input, "allow_special").truthy())
                    .map(|i| ids_value(&i)),
            )
        }
        "qwen4_decode" => {
            let tok = corpus.segment_tokenizer(get(input, "tok"))?;
            expect_result(case, tok.decode(&u32s(get(input, "ids"))).map(|t| str_value(&t)))
        }
        "qwen4_prompt" => qwen4_prompt(corpus, case),
        "evalset" => evalset(corpus, case),
        "flashnext_prompt" => flashnext_prompt(corpus, case, templates),
        "prepare_chat_inputs" => expect_result(
            case,
            qwen4::prepare_chat_inputs(
                &list_of(get(input, "messages")),
                get(input, "tools"),
                get(input, "tool_choice"),
            )
            .map(|(p, a)| Value::List(vec![Value::List(p), Value::List(list_of(&a))])),
        ),
        "template_effort" => expect_result(
            case,
            Ok(str_value(qwen4::template_effort(get(input, "thinking"), get(input, "word"), get(input, "level")))),
        ),
        "decode_parameter_value" => expect_tool_result(
            case,
            q4tools::decode_parameter_value(
                &text_of(input, "raw"),
                input.get("schema").filter(|v| !v.is_null()),
                input.get("root").filter(|v| !v.is_null()),
                None,
            )
            .map(|d| d.into_value(&text_of(input, "raw"))),
        ),
        "parse_assistant_response_ids" => {
            let tok = corpus.segment_tokenizer(get(input, "tok"))?;
            let result =
                q4tools::parse_assistant_response_ids(&u32s(get(input, "ids")), &tok, &list_of(get(input, "tools")))
                    .map(|r| {
                        let mut d = Dict::new();
                        d.insert("reasoning_content".into(), r.reasoning_content.map_or(Value::Null, Value::Str));
                        d.insert("content".into(), r.content.map_or(Value::Null, Value::Str));
                        d.insert(
                            "tool_calls".into(),
                            Value::List(
                                r.tool_calls
                                    .into_iter()
                                    .map(|(name, args)| {
                                        let mut call = Dict::new();
                                        call.insert("name".into(), Value::Str(name));
                                        call.insert("arguments".into(), Value::Dict(args));
                                        Value::Dict(call)
                                    })
                                    .collect(),
                            ),
                        );
                        Value::Dict(d)
                    });
            expect_result(case, result)
        }
        "close_ids" => {
            let reference = get(input, "tok");
            let (before, after, end_tag) =
                (text_of(input, "before"), text_of(input, "after"), text_of(input, "end_tag"));
            let result = if let Some(sha) = reference.get("hf_json").and_then(Value::as_str) {
                let pair = HfPair::from_json(&corpus.text(sha)).map_err(|e| e.to_string())?;
                let end_id = pair.full.token_to_id(&end_tag);
                thinking::close_ids(|t| HfPair::encode(&pair.full, t), &end_tag, end_id, &before, &after)
            } else {
                let tok = corpus.segment_tokenizer(reference)?;
                thinking::close_ids(
                    |t| tok.tokenize_segment(t, false),
                    &end_tag,
                    tok.token_to_id(&end_tag),
                    &before,
                    &after,
                )
            };
            expect_result(case, result.map(|ids| ids_value(&ids)))
        }
        "think_cap" => {
            let opt = |v: &Value| if v.is_null() { None } else { Some(int(v)) };
            let cap =
                thinking::think_cap(int(get(input, "max_tokens")), opt(get(input, "budget")), opt(get(input, "room")));
            expect_result(
                case,
                Ok(cap.map_or(Value::Null, |c| Value::List(vec![Value::Int(c.tokens), Value::str(c.by)]))),
            )
        }
        "answer_room" => {
            let room = get(input, "room");
            let room = if room.is_null() { None } else { Some(int(room)) };
            expect_result(case, Ok(Value::Int(thinking::answer_room(int(get(input, "max_tokens")), room))))
        }
        "skips_thinking" => {
            let opt = |v: &Value| if v.is_null() { None } else { Some(int(v)) };
            let skips = thinking::skips_thinking(
                int(get(input, "max_tokens")),
                opt(get(input, "budget")),
                opt(get(input, "room")),
                int(get(input, "minimum")),
            );
            expect_result(case, Ok(Value::Bool(skips)))
        }
        "schema_matches" => expect_tool_result(
            case,
            schema::matches(get(input, "value"), get(input, "schema"), get(input, "root"), &mut WorkBudget::new())
                .map(Value::Bool),
        ),
        "parse_function" | "parse_qwen4_function" => {
            let definitions = definitions_of(get(input, "definitions"));
            let mut soft: Option<Vec<&'static str>> = match get(input, "soft") {
                Value::Null => None,
                _ => Some(Vec::new()),
            };
            let block = text_of(input, "block");
            let whole = get(input, "whole").truthy();
            let mut b = WorkBudget::new();
            let result = if text_of(case, "kind") == "parse_function" {
                let form =
                    if get(input, "form").as_str() == Some("invoke") { &output::INVOKE } else { &output::CHECKPOINT };
                output::parse_function(&block, &definitions, &mut b, soft.as_mut(), form, whole)
            } else {
                q4tools::parse_qwen4_function(&block, &definitions, &mut b, soft.as_mut(), whole)
            };
            match (case.get("out"), result) {
                (Some(expected), Ok(got)) => {
                    let (e, g) = (Ids::new().normalize(expected), Ids::new().normalize(&got));
                    if e == g {
                        Ok(())
                    } else {
                        Err(format!("python {e}\n      rust   {g}"))
                    }
                }
                (None, Err(e)) if tool_error_matches(get(case, "error"), &e) => Ok(()),
                (expected, got) => Err(format!("python {expected:?} / {:?}; rust {got:?}", case.get("error"))),
            }
        }
        "call_end" => {
            let text = text_of(input, "text");
            let start = byte_of_char(&text, int(get(input, "start")) as usize);
            let result =
                frame::call_end(&text, start, &definitions_of(get(input, "definitions")), &mut WorkBudget::new());
            expect_tool_result(case, result.map(|s| scan_value(&text, s)))
        }
        "block_end" => {
            let text = text_of(input, "text");
            let pos = byte_of_char(&text, int(get(input, "pos")) as usize);
            let result = frame::block_end(
                &text,
                pos,
                &definitions_of(get(input, "definitions")),
                &mut WorkBudget::new(),
                get(input, "final").truthy(),
            );
            expect_tool_result(case, result.map(|s| scan_value(&text, s)))
        }
        "session:think_splitter" => think_splitter_session(case),
        "session:tool_output" => tool_output_session(case, Flavor::Checkpoint),
        "session:qwen4_tool_output" => tool_output_session(case, Flavor::Qwen4),
        "session:qwen4_tool_parser" => qwen4_tool_parser_session(case),
        "session:chat_template" => chat_template_session(corpus, case),
        "session:content_encoder" => content_encoder_session(corpus, case),
        other => Err(format!("unknown case kind {other}")),
    }
}

#[test]
#[ignore = "needs PARITY_CORPUS: run parity/run_parity.sh"]
fn python_parity() {
    let dir = PathBuf::from(std::env::var("PARITY_CORPUS").expect("set PARITY_CORPUS to a corpus folder"));
    let min_cases: usize = std::env::var("PARITY_MIN_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("cases") && n.ends_with(".jsonl"))
        })
        .collect();
    paths.sort();
    let mut corpus = Corpus { dir: dir.clone(), segment_tokenizers: HashMap::new(), hf: HashMap::new() };
    let mut templates = HashMap::new();
    let mut seen = HashSet::new();
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut shown: HashMap<String, usize> = HashMap::new();
    let (mut total, mut duplicates) = (0, 0);
    for path in &paths {
        let text = std::fs::read_to_string(path).expect("a cases file");
        for line in text.lines() {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            line.hash(&mut h);
            if !seen.insert((h.finish(), line.len())) {
                duplicates += 1;
                continue;
            }
            let case = decode_floats(pyjson::loads(line).expect("a JSON case"));
            let kind = text_of(&case, "kind");
            let entry = counts.entry(kind.clone()).or_default();
            entry.0 += 1;
            total += 1;
            if let Err(diff) = run_case(&mut corpus, &case, &mut templates) {
                entry.1 += 1;
                let n = shown.entry(kind.clone()).or_default();
                *n += 1;
                if *n <= 3 {
                    eprintln!("DIFF {kind} ({}): {diff}", path.display());
                    if let Ok(out) = std::env::var("PARITY_DIFFS_DIR") {
                        let _ = std::fs::create_dir_all(&out);
                        let name = format!("{}-{n}.json", kind.replace(':', "_"));
                        let _ = std::fs::write(Path::new(&out).join(name), line);
                    }
                }
            }
        }
    }
    let mut fails = 0;
    for (kind, (n, f)) in &counts {
        eprintln!("{kind:36} {n:7} cases {f:5} diffs");
        fails += f;
    }
    eprintln!("PARITY {total} unique cases ({duplicates} duplicates skipped), {fails} diffs");
    assert!(total >= min_cases, "only {total} cases ran; PARITY_MIN_CASES is {min_cases}");
    assert_eq!(fails, 0, "{fails} parity diffs");
}

//! Native JSON calls (NemoChonk, Inkling) that fail return the model's text with HTTP 200, as the tag parsers do.
use super::*;
use crucible_chat::nemochonk::{ARGS, END_THINK, EOS, SPECIALS, THINK, TOOL_CALLS};
use proptest::prelude::*;

mod forms;

const CONTROLS: [(u32, &str); 7] = [
    (EOS, ""),
    (4, "[/INST]"),
    (7, "[TOOL_RESULTS]"),
    (TOOL_CALLS, "[TOOL_CALLS]"),
    (ARGS, "[ARGS]"),
    (THINK, "[THINK]"),
    (END_THINK, "[/THINK]"),
];
const AUTO: &str = "";

/// Control strings become control IDs. Every other piece is one ordinary token.
struct Nano {
    pieces: Vec<String>,
    reason: &'static str,
}

impl Nano {
    fn ids(&self) -> Vec<i64> {
        let id = |(i, piece): (usize, &String)| {
            let control = CONTROLS.iter().find(|(_, s)| s == piece).map(|(id, _)| *id);
            i64::from(control.unwrap_or(SPECIALS + i as u32))
        };
        self.pieces.iter().enumerate().map(id).collect()
    }

    fn piece(&self, id: i64) -> String {
        let control = CONTROLS.iter().find(|(c, _)| i64::from(*c) == id).map(|(_, s)| (*s).to_string());
        control.unwrap_or_else(|| self.pieces[id as usize - SPECIALS as usize].clone())
    }
}

impl Tokenizer for Nano {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, name: &str) -> bool {
        name == "nemochonk"
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![1, 3, 1000, 4])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.piece(token))
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.piece(id)).collect())
    }
}

impl Backend for Nano {
    fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        Ok(events(self.ids(), ids.len(), self.reason))
    }
}

/// Nano pieces are control IDs. Inkling reads its controls from the text.
struct Inkling {
    pieces: Vec<String>,
    reason: &'static str,
}

fn events(tokens: impl IntoIterator<Item = i64>, prompt: usize, reason: &str) -> JobRef {
    let mut events: VecDeque<Value> =
        tokens.into_iter().map(|id| Value::Dict(dict! {"event" => "token", "id" => id})).collect();
    let n = events.len();
    events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => reason,
    "prompt_tokens" => prompt, "completion_tokens" => n}));
    Arc::new(Events(Mutex::new(events)))
}

impl Tokenizer for Inkling {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, name: &str) -> bool {
        name == "inkling2"
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![1])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.pieces[token as usize].clone())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.pieces[id as usize].as_str()).collect())
    }
}

impl Backend for Inkling {
    fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        Ok(events(0..self.pieces.len() as i64, ids.len(), self.reason))
    }
}

#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with params.json and tekken.json"]
fn cut_tekken_scalar_stays_in_the_last_reasoning_item() {
    use crate::cli::native_tokenizer::NativeTokenizer;
    struct Cut;
    impl Backend for Cut {
        fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            // A, [THINK], then the first byte of a three-byte character. Only decode can flush that byte.
            Ok(events([1065, i64::from(THINK), 1226], ids.len(), "length"))
        }
    }
    let root = std::path::PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    let tok = Arc::new(NativeTokenizer::load(&root, "text").unwrap());
    for stream in [true, false] {
        let body = json(&format!(r#"{{"input":"Go","reasoning":{{"effort":"high"}},"stream":{stream}}}"#));
        let trace =
            serve_pair(RESPONSES_PATH, &body, Default::default(), Default::default(), Arc::new(Cut), tok.clone());
        assert_eq!(trace.status, [200], "{:?}", trace.writes);
        let wire = if stream {
            trace.events().last().unwrap().get("response").unwrap().clone()
        } else {
            json(&trace.writes.concat())
        };
        let items = wire.get("output").unwrap().as_list().unwrap();
        assert_eq!(string(&items[0], "type"), "message");
        assert_eq!(string(&items[1], "type"), "reasoning");
        assert_eq!(string(&items[1], "status"), "incomplete");
        assert_eq!(string(&items[1].get("content").unwrap().as_list().unwrap()[0], "text"), "\u{fffd}");
    }
}

/// Nano with a call grammar.
struct Strict(Nano);

impl Tokenizer for Strict {
    fn has(&self, name: &str) -> bool {
        self.0.has(name)
    }
    fn flag(&self, name: &str) -> bool {
        self.0.flag(name)
    }
    fn encode(&self, request: &Request) -> Res<Vec<i64>> {
        self.0.encode(request)
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        self.0.stream()
    }
    fn step(&self, state: &StreamState, token: i64) -> Res<String> {
        self.0.step(state, token)
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        self.0.decode(ids)
    }
}

impl Backend for Strict {
    fn constraint_ready(&self) -> bool {
        true
    }
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        self.0.submit(ids, request, options)
    }
}

/// The parts of a reply that a client reads, in one shape for every route and both stream modes.
#[derive(Debug, Default, PartialEq)]
struct Reply {
    content: String,
    reasoning: String,
    calls: Vec<(String, String)>,
    reason: String,
    invalid: Option<String>,
    reasoning_tokens: i64,
}

fn string<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

impl Reply {
    fn message(&mut self, message: &Value) {
        self.content.push_str(string(message, "content"));
        self.reasoning.push_str(string(message, "reasoning_content"));
        for call in message.get("tool_calls").and_then(Value::as_list).unwrap_or_default() {
            let f = call.get("function").unwrap();
            self.calls.push((string(f, "name").into(), string(f, "arguments").into()));
        }
    }

    fn usage(&mut self, usage: &Value) {
        assert_eq!(
            matches!(usage.get("tool_call_fallback"), Some(Value::Bool(true))),
            usage.get("tool_call_invalid").is_some()
        );
        self.invalid = usage.get("tool_call_invalid").and_then(Value::as_str).map(str::to_owned);
        if let Some(Value::Int(n)) = usage.get("completion_tokens_details").and_then(|d| d.get("reasoning_tokens")) {
            self.reasoning_tokens = *n;
        }
    }

    fn read(trace: &Trace, stream: bool) -> Self {
        assert_eq!(trace.status, [200], "{:?} {:?}", trace.writes, trace.logs);
        let mut reply = Self::default();
        if !stream {
            let body = json(&trace.writes.concat());
            let choice = &body.get("choices").unwrap().as_list().unwrap()[0];
            reply.message(choice.get("message").unwrap());
            reply.reason = string(choice, "finish_reason").into();
            reply.usage(body.get("usage").unwrap());
        } else {
            assert_eq!(trace.writes.last().unwrap(), "data: [DONE]\n\n");
            for event in trace.events() {
                assert!(event.get("error").is_none(), "{event:?}");
                if let Some(choice) = event.get("choices").and_then(Value::as_list).and_then(|c| c.first()) {
                    assert!(reply.reason.is_empty(), "a delta follows the finish reason");
                    reply.message(choice.get("delta").unwrap());
                    reply.reason = string(choice, "finish_reason").into();
                } else {
                    reply.usage(event.get("usage").unwrap());
                }
            }
        }
        let line = trace.logs.iter().find(|line| line.starts_with("crucible_error "));
        assert_eq!(line.is_some(), reply.invalid.is_some(), "{:?}", trace.logs);
        if let Some(line) = line {
            let line = json(line.strip_prefix("crucible_error ").unwrap());
            assert!(matches!(line.get("status"), Some(Value::Int(200))));
            assert!(matches!(line.get("streamed"), Some(Value::Bool(s)) if *s == stream));
            assert_eq!(string(&line, "error"), "tool_call_fallback");
            assert_eq!(string(&line, "invalid"), reply.invalid.as_deref().unwrap());
        }
        reply
    }
}

const TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"run",
    "strict":true,"parameters":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}}}]"#;

fn chat_body(extra: &str, stream: bool) -> Value {
    let options = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
    json(&format!(r#"{{"messages":[{{"role":"user","content":"Go"}}],"stream":{stream}{options}{extra}}}"#))
}

/// The same reply from both stream modes.
fn nano(extra: &str, pieces: &[&str], reason: &'static str) -> Reply {
    let [whole, streamed] = [false, true].map(|stream| {
        let trace = serve(CHAT, &chat_body(&format!(",{TOOLS}{extra}"), stream), false, |_| Nano {
            pieces: pieces.iter().map(|s| s.to_string()).collect(),
            reason,
        });
        Reply::read(&trace, stream)
    });
    assert_eq!(whole, streamed, "{pieces:?}");
    whole
}

fn calls(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter().map(|(n, a)| (n.to_string(), a.to_string())).collect()
}

#[test]
fn a_bad_nano_call_returns_its_text_with_http_200() {
    let one = r#","parallel_tool_calls":false"#;
    let named = r#","tool_choice":{"type":"function","function":{"name":"run"}}"#;
    let required = r#","tool_choice":"required""#;
    for (extra, call, code) in [
        (AUTO, vec!["[TOOL_CALLS]", "run", "[ARGS]", r#"{"x":"#], "incomplete_call"),
        (AUTO, vec!["[TOOL_CALLS]"], "incomplete_call"),
        (AUTO, vec!["[TOOL_CALLS]", "run", "[ARGS]", "x = 1"], "invalid_json"),
        (AUTO, vec!["[TOOL_CALLS]", "run", "[ARGS]", "[1]"], "non_object_args"),
        (AUTO, vec!["[TOOL_CALLS]", "run it now"], "invalid_name"),
        (AUTO, vec!["[TOOL_CALLS]", "run", "[ARGS]", r#"{"x":"#, "[/INST]", "1}"], "invalid_control"),
        (AUTO, vec!["[TOOL_CALLS]", "nope", "[ARGS]", "{}"], "unknown_function"),
        (AUTO, vec!["[TOOL_CALLS]", "run", "[ARGS]", r#"{"x":"a"}"#], "schema_mismatch"),
        (named, vec!["[TOOL_CALLS]", "ping", "[ARGS]", "{}"], "tool_choice"),
        (one, vec!["[TOOL_CALLS]", "ping", "[TOOL_CALLS]", "ping"], "parallel_calls"),
        (required, vec![], "tool_choice"),
    ] {
        let mut pieces = vec!["[THINK]", "plan", "[/THINK]", "Look: "];
        pieces.extend(&call);
        pieces.push("");
        let reply = nano(extra, &pieces, "stop");
        assert_eq!(reply.content, format!("Look: {}", call.concat()), "{code}");
        assert_eq!((reply.reasoning.as_str(), reply.reasoning_tokens), ("plan", 1));
        assert_eq!((reply.reason.as_str(), reply.invalid.as_deref()), ("stop", Some(code)));
        assert!(reply.calls.is_empty());
    }
}

#[test]
fn recoverable_nano_calls_stay_calls() {
    for (pieces, expected) in [
        (vec!["[TOOL_CALLS]", "ping", ""], calls(&[("ping", "{}")])),
        (vec!["[TOOL_CALLS]", "ping", "[ARGS]", ""], calls(&[("ping", "{}")])),
        (
            vec!["[TOOL_CALLS]", "ping", "[TOOL_CALLS]", "run", "[ARGS]", r#"{"x":1}"#, ""],
            calls(&[("ping", "{}"), ("run", r#"{"x":1}"#)]),
        ),
        (vec!["[TOOL_CALLS]", r#"[{"name":"run","#, r#""arguments":{"x":1}}]"#, ""], calls(&[("run", r#"{"x":1}"#)])),
        (vec!["[THINK]", "p", "[TOOL_CALLS]", "ping", ""], calls(&[("ping", "{}")])),
    ] {
        let reply = nano(AUTO, &pieces, "stop");
        assert_eq!(reply.calls, expected);
        assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.invalid), ("", "tool_calls", None));
    }
}

#[test]
fn a_rehearsed_call_stays_in_the_reasoning() {
    let think = ["[THINK]", "a", "[ARGS]", "b", "[TOOL_CALLS]", "ping", "[ARGS]", "{}", "[/THINK]"];
    let reply = nano(AUTO, &[&think[..], &["Done.", ""]].concat(), "stop");
    assert_eq!((reply.content.as_str(), reply.reasoning.as_str()), ("Done.", "ab[TOOL_CALLS]ping[ARGS]{}"));
    assert_eq!((reply.reason.as_str(), reply.reasoning_tokens, reply.invalid), ("stop", 4, None));
    assert!(reply.calls.is_empty());
    let reply = nano(AUTO, &[&think[..], &["[TOOL_CALLS]", "run", "[ARGS]", r#"{"x":2}"#, ""]].concat(), "stop");
    assert_eq!(reply.calls, calls(&[("run", r#"{"x":2}"#)]));
}

#[test]
fn stray_controls_without_a_call_are_not_a_tool_failure() {
    let pieces = ["[THINK]", "a", "[/INST]", "b", "[/THINK]", "c", "[ARGS]", "d", "[TOOL_RESULTS]", "e", ""];
    let reply = nano(AUTO, &pieces, "stop");
    assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("ab", "cde"));
    assert_eq!((reply.reason.as_str(), reply.invalid), ("stop", None));
}

#[test]
fn a_token_limit_inside_a_nano_call_keeps_its_text_and_reason() {
    let call = ["ok ", "[TOOL_CALLS]", "ping", "[ARGS]", "{}"];
    let reply = nano(AUTO, &call, "length");
    assert_eq!((reply.content.as_str(), reply.reason.as_str()), ("ok [TOOL_CALLS]ping[ARGS]{}", "length"));
    assert_eq!((reply.calls.len(), reply.invalid.as_deref()), (0, Some("incomplete_call")));
    // An end marker on the last allowed token completes the reply.
    let reply = nano(AUTO, &[&call[..], &[""]].concat(), "length");
    assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.calls.len()), ("ok ", "tool_calls", 1));
    let reply = nano(AUTO, &["[TOOL_CALLS]", "bad name", ""], "length");
    assert_eq!((reply.reason.as_str(), reply.invalid.as_deref()), ("stop", Some("invalid_name")));
}

#[test]
fn a_stop_string_also_cuts_the_fallback_text() {
    let reply = nano(r#","stop":["END"]"#, &["aE", "[TOOL_CALLS]", "bad name END tail", ""], "stop");
    assert_eq!((reply.content.as_str(), reply.reason.as_str()), ("aE[TOOL_CALLS]bad name ", "stop"));
    assert_eq!(reply.invalid.as_deref(), Some("invalid_name"));
}

proptest! {
    /// Each control order gives HTTP 200, the same reply in both stream modes, and all ordinary text or its calls.
    #[test]
    fn any_nano_output_is_a_complete_reply(
        pieces in prop::collection::vec(prop::sample::select(vec!["[TOOL_CALLS]", "[TOOL_CALLS]", "[ARGS]", "[THINK]",
            "[/THINK]", "[/INST]", "run", "ping", "{", "}", r#"{"x":1}"#, "水 ", "🐬"]), 0..14),
        end in any::<bool>(),
        length in any::<bool>(),
    ) {
        let mut tokens = pieces.clone();
        if end {
            tokens.push("");
        }
        let reply = nano(AUTO, &tokens, if length { "length" } else { "stop" });
        let strip = |s: &str| CONTROLS[1..].iter().fold(s.to_string(), |s, (_, spelling)| s.replace(spelling, ""));
        if reply.calls.is_empty() {
            let mut sent: Vec<char> = strip(&pieces.concat()).chars().collect();
            let mut shown: Vec<char> = strip(&(reply.reasoning + &reply.content)).chars().collect();
            sent.sort_unstable();
            shown.sort_unstable();
            prop_assert_eq!(shown, sent);
            prop_assert_eq!(reply.reason, if length && !end { "length" } else { "stop" });
        } else {
            prop_assert_eq!((reply.reason.as_str(), reply.invalid), ("tool_calls", None));
            prop_assert!(end || !length);
        }
    }
}

fn message_blocks(pieces: &[&str], display: &str, stream: bool) -> Vec<(String, String)> {
    let body = json(&format!(
        r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":64,"stream":{stream},"thinking":{{"type":"adaptive","display":"{display}"}}}}"#
    ));
    let trace = serve(MESSAGES_PATH, &body, false, |_| Nano {
        pieces: pieces.iter().map(|s| s.to_string()).collect(),
        reason: "stop",
    });
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    if !stream {
        let reply = json(&trace.writes.concat());
        return reply
            .get("content")
            .unwrap()
            .as_list()
            .unwrap()
            .iter()
            .map(|block| {
                let kind = string(block, "type");
                if kind == "thinking" {
                    assert_eq!(block.get("signature").and_then(Value::as_str), Some(""));
                }
                (kind.into(), string(block, kind).into())
            })
            .collect();
    }
    let mut blocks: Vec<(String, String)> = vec![];
    for event in trace.events() {
        match string(&event, "type") {
            "content_block_start" => {
                blocks.push((string(event.get("content_block").unwrap(), "type").into(), String::new()))
            }
            "content_block_delta" => {
                let (kind, value) = blocks.last_mut().unwrap();
                value.push_str(string(event.get("delta").unwrap(), kind));
            }
            _ => {}
        }
    }
    blocks
}

#[test]
fn messages_interleave_thinking_and_text_like_the_stream() {
    let pieces = [
        "[THINK]", "水", "[/THINK]", "a", "β", "[THINK]", "two", "[/THINK]", "🚀", "[THINK]", "三", "[/THINK]", "end",
        "",
    ];
    for display in ["summarized", "omitted"] {
        for start in [0, 3] {
            let stream = message_blocks(&pieces[start..], display, true);
            assert_eq!(stream.len(), if start == 0 { 6 } else { 5 });
            assert_eq!(message_blocks(&pieces[start..], display, false), stream);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn messages_interleave_arbitrary_channel_runs(thoughts in prop::collection::vec(any::<bool>(), 1..12)) {
        let mut pieces = vec![];
        for thought in thoughts {
            if thought {
                pieces.extend(["[THINK]", "水", "[/THINK]"]);
            } else {
                pieces.push("β");
            }
        }
        pieces.push("");
        prop_assert_eq!(message_blocks(&pieces, "summarized", false), message_blocks(&pieces, "summarized", true));
    }
}

#[test]
fn responses_and_messages_deliver_the_fallback_as_text() {
    let bad = ["Look: ", "[TOOL_CALLS]", "run", "[ARGS]", r#"{"x":"#, ""];
    let text = bad.concat();
    for (path, body) in [
        (
            RESPONSES_PATH,
            r#""input":"Go","tools":[{"type":"function","name":"run","strict":false,"parameters":{"type":"object"}}]"#,
        ),
        (
            MESSAGES_PATH,
            r#""messages":[{"role":"user","content":"Go"}],"max_tokens":64,"tools":[{"name":"run","input_schema":{"type":"object"}}]"#,
        ),
    ] {
        for (stream, cut) in [(false, false), (true, false), (false, true), (true, true)] {
            let body = json(&format!(r#"{{{body},"stream":{stream}}}"#));
            let (pieces, reason) = if cut { (&bad[..5], "length") } else { (&bad[..], "stop") };
            let make = |_| Nano { pieces: pieces.iter().map(|s| s.to_string()).collect(), reason };
            let trace = serve(path, &body, false, make);
            assert_eq!(trace.status, [200], "{path}: {:?}", trace.writes);
            assert!(trace.logs.iter().any(|l| l.contains(r#""error": "tool_call_fallback""#)), "{:?}", trace.logs);
            let events = trace.events();
            let usage = if !stream {
                json(&trace.writes.concat()).get("usage").unwrap().clone()
            } else if path == MESSAGES_PATH {
                let start = events[0].get("message").unwrap().get("usage").unwrap();
                assert!(start.get("tool_call_fallback").is_none());
                events.iter().find(|e| string(e, "type") == "message_delta").unwrap().get("usage").unwrap().clone()
            } else {
                events.last().unwrap().get("response").unwrap().get("usage").unwrap().clone()
            };
            assert!(matches!(usage.get("tool_call_fallback"), Some(Value::Bool(true))), "{usage:?}");
            assert_eq!(string(&usage, "tool_call_invalid"), "incomplete_call");
            let (joined, end) = if stream {
                let joined = events
                    .iter()
                    .filter(|e| matches!(string(e, "type"), "response.output_text.delta" | "content_block_delta"))
                    .map(|e| e.get("delta").unwrap())
                    .map(|d| d.as_str().unwrap_or_else(|| string(d, "text")))
                    .collect::<String>();
                (joined, string(events.last().unwrap(), "type").to_string())
            } else {
                let reply = json(&trace.writes.concat());
                let blocks = if path == MESSAGES_PATH {
                    reply.get("content").unwrap().as_list().unwrap()
                } else {
                    reply.get("output").unwrap().as_list().unwrap()[0].get("content").unwrap().as_list().unwrap()
                };
                assert_eq!(blocks.len(), 1);
                let end = if path == MESSAGES_PATH { "stop_reason" } else { "status" };
                (string(&blocks[0], "text").into(), string(&reply, end).into())
            };
            assert_eq!(joined, text, "{path} {stream}");
            let expected = match (path == MESSAGES_PATH, stream, cut) {
                (true, true, _) => "message_stop",
                (true, false, false) => "end_turn",
                (true, false, true) => "max_tokens",
                (false, true, false) => "response.completed",
                (false, true, true) => "response.incomplete",
                (false, false, false) => "completed",
                (false, false, true) => "incomplete",
            };
            assert_eq!(end, expected);
        }
    }
}

#[test]
fn a_bad_inkling_call_returns_its_payload_with_http_200() {
    let tool = "<|message_model|><|content_invoke_tool_json|>";
    let end = "<|end_message|>";
    let good = r#"{"name":"ping","args":{}}"#;
    for (tools, payloads, code) in [
        (true, vec![r#"{"name":"run","args":{"x":"#], "invalid_json"),
        (true, vec![r#"{"name":"nope","args":{}}"#], "unknown_function"),
        (true, vec![good, r#"{"name":"run","args":{"x":"a"}}"#], "schema_mismatch"),
        (false, vec![good], "unknown_function"),
    ] {
        let blocks: Vec<String> = payloads.iter().map(|p| format!("{tool}{p}{end}")).collect();
        let mut pieces = vec!["<|message_model|><|content_text|>Look: ", end];
        pieces.extend(blocks.iter().map(String::as_str));
        pieces.push("<|content_model_end_sampling|>");
        let extra = if tools { format!(",{TOOLS}") } else { String::new() };
        for stream in [false, true] {
            let trace = run(CHAT, &chat_body(&extra, stream), false, &pieces, "inkling2", 0);
            let reply = Reply::read(&trace, stream);
            assert_eq!(reply.content, format!("Look: {}", payloads.join("\n")));
            assert_eq!((reply.reason.as_str(), reply.invalid.as_deref()), ("stop", Some(code)));
            assert!(reply.calls.is_empty());
        }
    }
    let cut = [r#"<|message_model|><|content_invoke_tool_json|>{"name":"pi"#];
    let trace = run(CHAT, &chat_body(&format!(",{TOOLS}"), true), false, &cut, "inkling2", 0);
    let reply = Reply::read(&trace, true);
    assert_eq!((reply.content.as_str(), reply.invalid.as_deref()), (r#"{"name":"pi"#, Some("incomplete_call")));
}

/// One Inkling reply in both stream modes, as one token per block, as one token and as one token per character.
fn inkling(extra: &str, blocks: &[&str], end: bool, reason: &'static str) -> Reply {
    let mut text: Vec<String> = blocks
        .iter()
        .map(|b| match b.strip_prefix("tool:") {
            Some(payload) => format!("<|message_model|><|content_invoke_tool_json|>{payload}<|end_message|>"),
            None => format!("<|message_model|><|content_text|>{b}<|end_message|>"),
        })
        .collect();
    if end {
        text.push("<|content_model_end_sampling|>".into());
    }
    let whole = text.concat();
    let split: Vec<&str> = text.iter().map(String::as_str).collect();
    let mut replies = vec![];
    let chars: Vec<&str> = whole.split("").filter(|c| !c.is_empty()).collect();
    for pieces in [split, vec![whole.as_str()], chars] {
        for stream in [false, true] {
            let extra = format!(r#",{TOOLS},"max_tokens":4096{extra}"#);
            let trace = serve(CHAT, &chat_body(&extra, stream), false, |_| Inkling {
                pieces: pieces.iter().map(|p| p.to_string()).collect(),
                reason,
            });
            replies.push(Reply::read(&trace, stream));
        }
    }
    let first = replies.remove(0);
    for reply in replies {
        assert_eq!(reply, first, "{blocks:?}");
    }
    first
}

#[test]
fn a_failed_inkling_group_keeps_the_order_of_its_text() {
    let stop = r#","stop":["MARK"]"#;
    for (extra, blocks, content) in [
        (AUTO, ["Before ", "tool:bad", " After"], "Before bad After"),
        (stop, ["Before ", "tool:bad MARK payload", " After"], "Before bad "),
        (stop, ["Before ", "tool:bad", " After MARK tail"], "Before bad After "),
    ] {
        let reply = inkling(extra, &blocks, true, "stop");
        assert_eq!(reply.content, content);
        assert_eq!((reply.reason.as_str(), reply.invalid.as_deref()), ("stop", Some("invalid_json")));
        assert!(reply.calls.is_empty());
    }
    let good = r#"tool:{"name":"ping","args":{}}"#;
    // A valid group keeps its prose without the payload. A token limit keeps the prose and withholds the group.
    let reply = inkling(AUTO, &["Before ", good, " After"], true, "stop");
    assert_eq!((reply.content.as_str(), reply.calls), ("Before  After", calls(&[("ping", "{}")])));
    let reply = inkling(AUTO, &["Before ", good, " After"], false, "length");
    assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.invalid), ("Before  After", "length", None));
    assert!(reply.calls.is_empty());
    let reply = inkling(stop, &["Before ", good, " After MARK tail"], true, "stop");
    assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.calls.len()), ("Before  After ", "stop", 0));
}

proptest! {
    /// The first call holds all later text. The result of the group and the stop string then select one ordered text.
    #[test]
    fn inkling_text_keeps_its_order_for_each_group_result(
        blocks in prop::collection::vec(prop::sample::select(vec!["a水", "MA", "RK b", "preMARK", " c🐬", "tool:bad", "tool:x MARK y",
            r#"tool:{"name":"ping","args":{}}"#]), 1..7),
        stop in any::<bool>(),
        cut in any::<bool>(),
    ) {
        let payload = |b: &&str| b.strip_prefix("tool:").map(str::to_owned);
        // A stop string in the prose of one run after a call ends the reply before the token limit.
        let input = blocks.clone();
        let mut blocks = blocks;
        let mut run: Option<String> = None;
        let early = blocks.iter().position(|b| {
            if payload(b).is_some() {
                run = Some(String::new());
            } else if let Some(run) = &mut run {
                run.push_str(b);
            }
            stop && run.as_ref().is_some_and(|run| run.contains("MARK"))
        });
        let limit = cut;
        if let Some(i) = early {
            blocks.truncate(i + 1);
        }
        let cut = cut && early.is_none();
        let failed = blocks.iter().filter_map(payload).any(|p| !p.starts_with('{'));
        let valid = blocks.iter().filter_map(payload).count();
        let mut text = String::new();
        let mut after_payload = false;
        for block in &blocks {
            match payload(block) {
                None => {
                    text.push_str(block);
                    after_payload = false;
                }
                Some(p) if failed && !cut => {
                    text.push_str(if after_payload { "\n" } else { "" });
                    text.push_str(&p);
                    after_payload = true;
                }
                // A call that is no text separates the runs, so a stop string does not match across it.
                Some(_) => text.push('\0'),
            }
        }
        let at = if stop { text.find("MARK") } else { None };
        let extra = if stop { r#","stop":["MARK"]"# } else { AUTO };
        let reply = inkling(extra, &input, !limit, if limit { "length" } else { "stop" });
        prop_assert_eq!(&reply.content, &text[..at.unwrap_or(text.len())].replace('\0', ""));
        let sent = if failed || cut || at.is_some() { 0 } else { valid };
        prop_assert_eq!(reply.calls.len(), sent);
        let reason = if sent > 0 { "tool_calls" } else if cut && at.is_none() { "length" } else { "stop" };
        prop_assert_eq!(reply.reason, reason);
        let before = blocks.iter().position(|b| payload(b).is_some()).unwrap_or(blocks.len());
        let live_stop = stop && blocks[..before].concat().contains("MARK");
        prop_assert_eq!(reply.invalid.as_deref(), (failed && !cut && !live_stop).then_some("invalid_json"));
    }
}

#[test]
fn an_inkling_call_after_a_stop_string_does_not_change_the_reply() {
    let stop = r#","stop":["MARK"]"#;
    let good = r#"tool:{"name":"ping","args":{}}"#;
    for (blocks, end, reason, content, invalid) in [
        ([good, "preMARK", "tool:bad"], true, "stop", "pre", None),
        (["tool:bad", "preMARK", good], false, "length", "badpre", Some("invalid_json")),
    ] {
        let reply = inkling(stop, &blocks, end, reason);
        assert_eq!((reply.content.as_str(), reply.reason.as_str()), (content, "stop"));
        assert_eq!((reply.invalid.as_deref(), reply.calls.len()), (invalid, 0));
    }
}

#[test]
fn a_stop_string_in_a_cut_closing_tag_ends_the_reply_before_the_token_limit() {
    let head = "<|message_model|><|content_invoke_tool_json|>bad<|end_message|><|message_model|><|content_text|>pre";
    let tag = "<|end_message|>";
    let extra = format!(r#",{TOOLS},"max_tokens":4096,"stop":["<|"]"#);
    for n in 0..=tag.len() {
        let whole = format!("{head}{}", &tag[..n]);
        // The parser holds a partial tag. At the token limit it is text, so a stop string in it counts.
        let (content, reason, invalid) = match n {
            0 => ("pre", "length", None),
            1 => ("pre<", "length", None),
            n if n == tag.len() => ("pre", "length", None),
            _ => ("badpre", "stop", Some("invalid_json")),
        };
        for pieces in [vec![whole.clone()], whole.chars().map(String::from).collect()] {
            for stream in [false, true] {
                let make = |_| Inkling { pieces: pieces.clone(), reason: "length" };
                let reply = Reply::read(&serve(CHAT, &chat_body(&extra, stream), false, make), stream);
                assert_eq!((reply.content.as_str(), reply.reason.as_str()), (content, reason), "{n}");
                assert_eq!((reply.invalid.as_deref(), reply.calls.len()), (invalid, 0), "{n}");
            }
        }
    }
}

#[test]
fn a_stop_string_does_not_join_the_prose_around_an_inkling_call() {
    let reply = inkling(r#","stop":["MARK"]"#, &["tool:bad", "MA", "tool:x", "RK b", " tail"], true, "stop");
    assert_eq!((reply.content.as_str(), reply.reason.as_str()), ("badMAxRK b tail", "stop"));
    let good = r#"tool:{"name":"ping","args":{}}"#;
    for (blocks, content, count) in [
        (vec!["MA", good, "RK"], "MARK", 1),
        (vec![good, "MA", good, "RK"], "MARK", 2),
        (vec!["MA", good, good, "RK"], "MARK", 2),
    ] {
        let reply = inkling(r#","stop":["MARK"]"#, &blocks, true, "stop");
        assert_eq!((reply.content.as_str(), reply.reason.as_str()), (content, "tool_calls"), "{blocks:?}");
        assert_eq!((reply.calls.len(), reply.invalid), (count, None), "{blocks:?}");
    }
    for call in ["tool:bad", good] {
        let reply = inkling(r#","stop":["MARK"]"#, &["MA", call, "RK"], false, "length");
        assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.calls.len()), ("MARK", "length", 0), "{call}");
    }
}

#[test]
fn a_stop_in_later_inkling_prose_ends_the_generation() {
    let blocks = [
        r#"<|message_model|><|content_invoke_tool_json|>bad<|end_message|>"#,
        "<|message_model|><|content_text|> After MARK",
        " tail",
        " more",
    ];
    let trace = serve(CHAT, &chat_body(&format!(r#",{TOOLS},"stop":["MARK"]"#), false), false, |_| Inkling {
        pieces: blocks.iter().map(|p| p.to_string()).collect(),
        reason: "stop",
    });
    let body = json(&trace.writes.concat());
    assert!(matches!(body.get("usage").unwrap().get("completion_tokens"), Some(Value::Int(2))), "{body:?}");
    assert_eq!(Reply::read(&trace, false).content, "bad After ");
}

#[test]
fn a_closed_rehearsal_stays_in_the_reasoning_when_calls_are_disabled() {
    let none = format!(r#",{TOOLS},"tool_choice":"none""#);
    let closed = ["[THINK]", "plan", "[TOOL_CALLS]", "draft", "[ARGS]", "{", "[/THINK]", "AnswerEND", ""];
    let open = ["[THINK]", "plan", "[TOOL_CALLS]", "draft", "[ARGS]", "{", ""];
    for extra in ["", none.as_str()] {
        let extra = format!(r#"{extra},"stop":["END"]"#);
        for stream in [false, true] {
            let reply = |pieces: &[&str], reason| {
                let trace = serve(CHAT, &chat_body(&extra, stream), false, |_| Nano {
                    pieces: pieces.iter().map(|s| s.to_string()).collect(),
                    reason,
                });
                Reply::read(&trace, stream)
            };
            let r = reply(&closed, "stop");
            assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.reasoning_tokens), ("plandraft{", "Answer", 3));
            assert_eq!((r.invalid, r.calls.len()), (None, 0));
            // Without the close, the text is the answer, also at the token limit.
            for (pieces, reason) in [(&open[..], "stop"), (&open[..6], "length")] {
                let r = reply(pieces, reason);
                assert_eq!((r.reasoning.as_str(), r.content.as_str(), r.reasoning_tokens), ("plan", "draft{", 1));
                assert_eq!((r.reason.as_str(), r.invalid), (reason, None));
            }
        }
    }
}

#[test]
fn only_an_ended_strict_call_is_a_grammar_violation() {
    let tool = r#","tools":[{"type":"function","function":{"name":"run","strict":true,"parameters":{"type":"object",
        "properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}}}]"#;
    let cut = ["[TOOL_CALLS]", "run", "[ARGS]", r#"{"x":"#];
    for (pieces, reason, violation) in [(cut.to_vec(), "length", false), ([&cut[..], &[""]].concat(), "stop", true)] {
        for stream in [false, true] {
            let trace = serve(CHAT, &chat_body(tool, stream), false, |_| {
                Strict(Nano { pieces: pieces.iter().map(|s| s.to_string()).collect(), reason })
            });
            let reply = Reply::read(&trace, stream);
            assert_eq!((reply.reason.as_str(), reply.invalid.as_deref()), (reason, Some("incomplete_call")));
            let line = trace.logs.iter().find(|l| l.starts_with("crucible_error ")).unwrap();
            assert_eq!(line.contains("constraint_violation"), violation, "{line}");
        }
    }
}

struct Muse {
    pieces: Vec<String>,
    reason: &'static str,
}

impl Tokenizer for Muse {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, name: &str) -> bool {
        name == "muse_glimmer"
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![1])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.pieces[token as usize].clone())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.pieces[id as usize].as_str()).collect())
    }
}

impl Backend for Muse {
    fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        Ok(events(0..self.pieces.len() as i64, ids.len(), self.reason))
    }
}

#[test]
fn muse_glimmer_feed_splits_on_start_assistant_enforcing_stop_and_run_order() {
    let lookup_tool = r#","tools":[{"type":"function","function":{"name":"lookup"}}]"#;
    let call_seg = r#" to=lookup<|message|><atem:function_calls><atem:invoke name="lookup"></atem:invoke></atem:function_calls>"#;

    let run_muse = |extra: &str, pieces: &[String], stream: bool| {
        let trace = serve(
            CHAT,
            &chat_body(&format!(r#"{lookup_tool},"max_tokens":4096{extra}"#), stream),
            false,
            |_| Muse { pieces: pieces.to_vec(), reason: "stop" },
        );
        Reply::read(&trace, stream)
    };

    // Subcase 1: STOP in Run 1 after Call 1 and before Call 2 in a single chunk with `<|start|>assistant` (no `<|eom|>`).
    let with_stop = format!(
        "{call_seg}<|start|>assistant to=user<|message|>Run1 STOP<|start|>assistant{call_seg}<|start|>assistant to=user<|message|>Run2<|eot|>"
    );
    let chars_stop: Vec<String> = with_stop.chars().map(String::from).collect();
    for stream in [false, true] {
        let whole = run_muse(r#","stop":["STOP"]"#, std::slice::from_ref(&with_stop), stream);
        let split = run_muse(r#","stop":["STOP"]"#, &chars_stop, stream);
        assert_eq!(whole, split, "combined chunk must match 1-char split (stream={stream})");
        assert_eq!(whole.content, "Run1 ");
        assert_eq!(whole.reason, "stop");
        assert!(whole.calls.is_empty(), "STOP in Run 1 must stop before Call 2");
    }

    // Subcase 2: Stop sequence "12" split across Run 1 ("Run1") + Call 2 + Run 2 ("2Run") must stay separate.
    let split_stop = format!(
        "{call_seg}<|start|>assistant to=user<|message|>Run1<|start|>assistant{call_seg}<|start|>assistant to=user<|message|>2Run<|eot|>"
    );
    let chars_no_stop: Vec<String> = split_stop.chars().map(String::from).collect();
    for stream in [false, true] {
        let whole = run_muse(r#","stop":["12"]"#, std::slice::from_ref(&split_stop), stream);
        let split = run_muse(r#","stop":["12"]"#, &chars_no_stop, stream);
        assert_eq!(whole, split, "held_prose runs must not merge across Call 2 (stream={stream})");
        assert_eq!(whole.content, "Run12Run");
        assert_eq!(whole.reason, "tool_calls");
        assert_eq!(whole.calls.len(), 2);
    }
}

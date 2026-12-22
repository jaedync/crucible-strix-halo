//! Native JSON calls (NemoChonk, Inkling) that fail return the model's text with HTTP 200, as the tag parsers do.
use super::*;
use crucible_chat::nemochonk::{ARGS, END_THINK, EOS, SPECIALS, THINK, TOOL_CALLS};
use proptest::prelude::*;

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
        let tokens = self.ids();
        let n = tokens.len();
        let mut events: VecDeque<Value> =
            tokens.into_iter().map(|id| Value::Dict(dict! {"event" => "token", "id" => id})).collect();
        events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => self.reason,
        "prompt_tokens" => ids.len(), "completion_tokens" => n}));
        Ok(Arc::new(Events(Mutex::new(events))))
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
        for stream in [false, true] {
            let body = json(&format!(r#"{{{body},"stream":{stream}}}"#));
            let make = |_| Nano { pieces: bad.iter().map(|s| s.to_string()).collect(), reason: "stop" };
            let trace = serve(path, &body, false, make);
            assert_eq!(trace.status, [200], "{path}: {:?}", trace.writes);
            assert!(trace.logs.iter().any(|l| l.contains(r#""error": "tool_call_fallback""#)), "{:?}", trace.logs);
            let events = trace.events();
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
            assert!(matches!(end.as_str(), "response.completed" | "message_stop" | "completed" | "end_turn"), "{end}");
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

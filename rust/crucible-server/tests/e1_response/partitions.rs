//! Use identical byte token IDs throughout. Only the time at which decoded text becomes available changes.
use super::*;
use crucible_server::error::Res;
use crucible_server::request::Request;
use crucible_server::service::Service;
use crucible_server::traits::{StreamState, Tokenizer};
use proptest::prelude::*;

struct Pieces {
    family: &'static str,
    text: String,
    pieces: Vec<String>,
}

impl Tokenizer for Pieces {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, name: &str) -> bool {
        name == self.family
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        unreachable!()
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.pieces[token as usize].clone())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        assert_eq!(ids.len(), self.text.len());
        Ok(self.text.clone())
    }
}

fn run(family: &'static str, text: &str, cuts: &[usize], request: &Request, upstream: &str) -> Output {
    let mut pieces = vec![String::new(); text.len()];
    let mut start = 0;
    for &end in cuts {
        // An incomplete UTF-8 scalar produces an empty step. Unreleased bytes arrive in decode() at EOF.
        let ready = text.floor_char_boundary(end);
        if ready > start {
            pieces[end - 1] = text[start..ready].into();
            start = ready;
        }
    }
    let tokenizer = Pieces { family, text: text.into(), pieces };
    let s = Service::new(
        Arc::new(FakeBackend::new(Value::Null)),
        Arc::new(tokenizer),
        named("test"),
        None,
        None,
        Arc::new(Lines::default()),
    );
    let (mut w, raw) = wire();
    let mut response = CompletionResponse::new(&s, request, &[1], None).unwrap();
    response.start(&mut w).unwrap();
    for token in 0..text.len() {
        response.token(&mut w, &s, token as i64, Value::Null).unwrap();
    }
    response.finish(&mut w, &s, &crucible_server::dict! {"finish_reason" => upstream}).unwrap();
    let frames = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
    let mut output = Output::read(&frames);
    output.check_message(&response.message.unwrap(), family);
    output
}

#[derive(Default, Debug, PartialEq)]
struct Output {
    content: String,
    reasoning: String,
    calls: Vec<(String, String, String)>,
    reason: String,
    stop: Option<String>,
}

fn string<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

impl Output {
    fn read(frames: &str) -> Self {
        let mut output = Self::default();
        let mut data = frames.lines().filter_map(|line| line.strip_prefix("data: "));
        assert_eq!(data.next_back(), Some("[DONE]"));
        for frame in data {
            assert!(output.reason.is_empty());
            let body = j(frame);
            let choice = &body.get("choices").unwrap().as_list().unwrap()[0];
            let delta = choice.get("delta").unwrap();
            output.content.push_str(string(delta, "content"));
            output.reasoning.push_str(string(delta, "reasoning_content"));
            output.reason = string(choice, "finish_reason").into();
            output.stop = choice.get("stop_reason").and_then(Value::as_str).map(str::to_owned);
            for call in delta.get("tool_calls").and_then(Value::as_list).unwrap_or_default() {
                let Some(Value::Int(index)) = call.get("index") else { panic!("missing call index") };
                let function = call.get("function").unwrap();
                if let Some(id) = call.get("id") {
                    assert_eq!(*index as usize, output.calls.len());
                    output.calls.push((id.as_str().unwrap().into(), string(function, "name").into(), String::new()));
                }
                // The adapters can only append to the most recent call.
                assert_eq!(*index as usize + 1, output.calls.len());
                output.calls[*index as usize].2.push_str(string(function, "arguments"));
            }
        }
        assert!(!output.reason.is_empty());
        output
    }

    fn check_message(&mut self, message: &Value, family: &str) {
        assert_eq!(self.content, string(message, "content"));
        assert_eq!(self.reasoning.trim(), string(message, "reasoning_content"));
        let calls = message.get("tool_calls").and_then(Value::as_list).unwrap_or_default();
        if family == "qwen4" && self.reason == "length" {
            // A provisional delta can precede a fallback. Only the final message authorizes a call.
            assert!(calls.is_empty());
            assert!(self.calls.len() <= 1);
            for (id, name, args) in self.calls.drain(..) {
                assert!(!id.is_empty());
                assert_eq!(name, "read");
                let (_, path) = self.content.split_once("<parameter=path>").unwrap();
                let path = path.split('<').next().unwrap();
                assert!(format!(r#"{{"path":"{path}"}}"#).starts_with(&args));
            }
        }
        assert_eq!(self.calls.len(), calls.len());
        for ((id, name, args), call) in self.calls.iter_mut().zip(calls) {
            let function = call.get("function").unwrap();
            assert!(!id.is_empty());
            assert_eq!(id, string(call, "id"));
            assert_eq!(name, string(function, "name"));
            assert_eq!(args, string(function, "arguments"));
            // Call IDs are random per request. Compare them within a stream only.
            id.clear();
        }
    }
}

fn compare(family: &'static str, text: &str, cuts: Vec<usize>, stops: &[&str], upstream: &str) -> Output {
    let body = r#"{"messages":[{"role":"user","content":"test"}],"stream":true,"tools":[{"type":"function",
        "function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]}"#;
    let mut request = validate(body, "chat", &opts("crucible")).unwrap();
    request.enable_thinking = true;
    request.stop = stops.iter().map(|s| s.to_string()).collect();
    let whole = run(family, text, &[text.len()], &request, upstream);
    assert_eq!(run(family, text, &[], &request, upstream), whole);
    let mut random: Vec<_> = cuts.iter().map(|i| i % (text.len() + 1)).collect();
    random.sort_unstable();
    assert_eq!(run(family, text, &random, &request, upstream), whole);
    let bytes: Vec<_> = (1..=text.len()).collect();
    assert_eq!(run(family, text, &bytes, &request, upstream), whole);
    whole
}

proptest! {
    #[test]
    fn xml_and_json_calls(
        inkling in any::<bool>(), args in prop::collection::vec("[a-z0-9é🦀水]{1,8}", 1..3),
        cuts in prop::collection::vec(any::<usize>(), 0..60),
    ) {
        let mut text = if inkling {
            "<|message_model|><|content_thinking|>水<think>é<|end_message|><|content_text|>🦀<|end_message|>".to_string()
        } else {
            "水<think>é</think>🦀".to_string()
        };
        for path in &args {
            if inkling {
                text.push_str(&format!(r#"<|message_model|><|content_invoke_tool_json|>{{"name":"read","args":{{"path":"{path}"}}}}<|end_message|>"#));
            } else {
                text.push_str(&format!("<tool_call>\n<function=read>\n<parameter=path>\n{path}\n</parameter>\n</function>\n</tool_call>"));
            }
        }
        let output = compare(if inkling { "inkling2" } else { "qwen4" }, &text, cuts, &[], "stop");
        prop_assert_eq!(output.reasoning, "水<think>é");
        prop_assert_eq!(output.content, "🦀");
        prop_assert_eq!(output.reason, "tool_calls");
        prop_assert_eq!(output.calls.len(), args.len());
        for ((_, name, json), expected) in output.calls.iter().zip(args) {
            prop_assert_eq!(name, "read");
            prop_assert_eq!(string(&j(json), "path").to_owned(), expected);
        }
    }

    #[test]
    fn cut_xml_calls_fall_back_to_text(
        path in "[a-z水🦀]{1,12}", end in 0usize..12,
        cuts in prop::collection::vec(any::<usize>(), 0..20),
    ) {
        let partial = &"</parameter>"[..end];
        let raw = format!("<tool_call><function=read><parameter=path>{path}{partial}");
        let text = format!("水</think>{raw}");
        let output = compare("qwen4", &text, cuts, &[], "length");
        prop_assert_eq!(output.content, raw);
        prop_assert_eq!(output.reasoning, "水");
        prop_assert_eq!(output.reason, "length");
        prop_assert!(output.calls.is_empty());
    }

    #[test]
    fn inkling_never_releases_a_partial_call_group(
        value in "(?s).{0,12}", end in any::<usize>(), complete in any::<bool>(),
        cuts in prop::collection::vec(any::<usize>(), 0..24),
    ) {
        let args = dumps(&Value::str(&value));
        let call = format!(r#"<|message_model|><|content_invoke_tool_json|>{{"name":"read","args":{{"path":{args}}}}}<|end_message|>"#);
        let last = format!("{call}{}", crucible_chat::inkling2::EOS_TOKEN);
        let prefix = if complete { last.len() } else { last.floor_char_boundary(end % last.len()) };
        let text = format!("<|content_text|>水<|end_message|>{call}{}", &last[..prefix]);
        let output = compare("inkling2", &text, cuts, &[], "length");
        prop_assert_eq!(output.content, "水");
        prop_assert_eq!(output.reason, if complete { "tool_calls" } else { "length" });
        prop_assert_eq!(output.calls.len(), if complete { 2 } else { 0 });
        for (_, _, json) in output.calls {
            assert_py_eq(j(&json).get("path").unwrap(), &Value::str(&value));
        }
    }

    #[test]
    fn nested_tags_and_eof_prefixes(
        parts in prop::collection::vec(prop_oneof![Just("<think>"), Just("</think>"), Just("</thi"),
            Just("🦀"), Just("水"), Just("é"), Just("<tool_c"), Just("\n"), Just("{}")], 0..14),
        suffix in 0usize..8, cuts in prop::collection::vec(any::<usize>(), 0..25),
    ) {
        let text = format!("水{}{}", parts.concat(), &"</think>"[..suffix]);
        let (reason, answer) = text.split_once("</think>").unwrap_or((&text, ""));
        let answer = answer.trim_start_matches('\n');
        let (content, stop) = match answer.split_once("🦀") {
            Some((s, _)) if s.ends_with('水') => (&s[..s.len()-'水'.len_utf8()], Some("水🦀")),
            Some((s, _)) => (s, Some("🦀")),
            None => (answer, None),
        };
        let output = compare("qwen4", &text, cuts, &["🦀", "水🦀"], "stop");
        prop_assert_eq!(output.reasoning, reason);
        prop_assert_eq!(output.content, content);
        prop_assert_eq!(output.stop.as_deref(), stop);
        prop_assert!(output.calls.is_empty());
    }
}

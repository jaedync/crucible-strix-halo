//! E1 mirror tests of server/response.py (rust/crucible-server/src/response.rs).
//! The expected values are the Python outputs of the same calls (e1gen/gen_response.py). The Python handler is a
//! SimpleNamespace; here a recording Conn under a Wire takes its place, and the test reads the JSON body that it wrote.
mod e1_common;
#[path = "e1_response/history.rs"]
mod history;
#[path = "e1_response/partitions.rs"]
mod partitions;
#[path = "e1_response/protocol.rs"]
mod protocol;
use crucible_chat::tools::output::Flavor;
use crucible_server::conn::Conn;
use crucible_server::error::{ApiError, Fail};
use crucible_server::response::{scoring_field, CompletionResponse};
use crucible_server::service::ServiceOptions;
use crucible_server::wire::Wire;
use crucible_server::{Dict, Value};
use e1_common::fakes::*;
#[allow(unused_imports)]
use e1_common::*;
use std::sync::{Arc, Mutex};

/// The handler's output: the bytes that the response wrote.
struct Recorder(Arc<Mutex<Vec<u8>>>);

impl Conn for Recorder {
    fn send_response(&mut self, code: u16) {
        self.0.lock().unwrap().extend(format!("STATUS {code}\n").as_bytes());
    }
    fn send_header(&mut self, _name: &str, _value: &str) {}
    fn end_headers(&mut self) -> Result<(), Fail> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
        self.0.lock().unwrap().extend(data);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, _n: usize) -> Result<Vec<u8>, Fail> {
        Ok(vec![])
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, _text: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

fn wire() -> (Wire, Arc<Mutex<Vec<u8>>>) {
    let out = Arc::new(Mutex::new(vec![]));
    let w = Wire {
        conn: Box::new(Recorder(out.clone())),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(Lines::default()),
        canary: false,
    };
    (w, out)
}

/// The JSON body of a send_json reply (the bytes after the status line).
fn sent_body(out: &Arc<Mutex<Vec<u8>>>) -> Dict {
    let bytes = out.lock().unwrap().clone();
    let text = String::from_utf8(bytes).unwrap();
    let (status, body) = text.split_once('\n').unwrap();
    assert_eq!(status, "STATUS 200");
    d(body)
}

fn api(f: Fail) -> ApiError {
    match f {
        Fail::Api(e) => e,
        other => panic!("not an ApiError: {other:?}"),
    }
}

fn request_with(top_logprobs: i64) -> crucible_server::request::Request {
    let mut r = validate(r#"{"prompt": [1], "max_tokens": 1}"#, "completion", &opts("crucible")).unwrap();
    r.top_logprobs = top_logprobs;
    r
}

proptest::proptest! {
    #[test]
    fn text_frames_match_generic_chunks(
        chat in proptest::bool::ANY, reasoning in proptest::bool::ANY, usage in proptest::bool::ANY,
        metrics in proptest::bool::ANY, token_ids in proptest::bool::ANY,
        parts in proptest::collection::vec((".{0,36}",proptest::option::of(proptest::num::i64::ANY)),1..12)
    ) {
        let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), named("quote\"\n🌎"));
        let mut request = request_with(0);
        request.kind = if chat { "chat" } else { "completion" }.to_string();
        request.stream = true;
        request.include_usage = usage;
        request.return_token_ids = token_ids;
        request.crucible_metrics = metrics;
        let mut out = CompletionResponse::new(&s, &request, &[42], None).unwrap();
        out.token_time = Value::Float(0.125);
        let ((mut fast, a), (mut generic, b)) = (wire(),wire());
        for (text, token) in parts {
            if reasoning && chat {
                out.reasoning(&mut fast,&text,token).unwrap();
            } else {
                out.content(&mut fast,&text,token).unwrap();
            }
            if !text.is_empty() || (token_ids && token.is_some()) {
                let delta = if chat {
                    let field = if reasoning { "reasoning_content" } else { "content" };
                    Value::Dict(crucible_server::dict! {field => text})
                } else { Value::Str(text) };
                out.chunk(&mut generic,delta,None,token,None,false).unwrap();
            }
        }
        assert_eq!(*a.lock().unwrap(),*b.lock().unwrap());
        assert_eq!(fast.last_write > 0.,generic.last_write > 0.);
    }
}

fn named(model: &str) -> ServiceOptions {
    ServiceOptions { model: model.into(), ..ServiceOptions::default() }
}

/// server/tests/test_logprobs.py::LogprobsTest::test_response_field (and more top_logprobs counts)
#[test]
fn logprobs_response_field() {
    assert_eq!(dumps(&scoring_field(&request_with(2), 7, &j(r#"[[7, -0.25], [9, -2.5]]"#)).unwrap()), "{\"content\": [{\"token_id\": 7, \"logprob\": -0.25, \"top_logprobs\": [{\"token_id\": 7, \"logprob\": -0.25}, {\"token_id\": 9, \"logprob\": -2.5}]}]}");
    assert_eq!(dumps(&scoring_field(&request_with(1), 7, &j(r#"[[7, -0.25], [9, -2.5]]"#)).unwrap()), "{\"content\": [{\"token_id\": 7, \"logprob\": -0.25, \"top_logprobs\": [{\"token_id\": 7, \"logprob\": -0.25}]}]}");
    assert_eq!(dumps(&scoring_field(&request_with(0), 9, &j(r#"[[7, -0.25], [9, -2.5]]"#)).unwrap()), "{\"content\": [{\"token_id\": 9, \"logprob\": -2.5, \"top_logprobs\": [{\"token_id\": 7, \"logprob\": -0.25}]}]}");
    assert_eq!(dumps(&scoring_field(&request_with(5), 3, &j(r#"[[7, -0.25], [9, -2]]"#)).unwrap()), "{\"content\": [{\"token_id\": 3, \"logprob\": null, \"top_logprobs\": [{\"token_id\": 7, \"logprob\": -0.25}, {\"token_id\": 9, \"logprob\": -2}]}]}");
    assert_eq!(dumps(&scoring_field(&request_with(2), 7, &j(r#"[[7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0]]"#)).unwrap()), "{\"content\": [{\"token_id\": 7, \"logprob\": -1.0, \"top_logprobs\": [{\"token_id\": 7, \"logprob\": -1.0}, {\"token_id\": 7, \"logprob\": -1.0}]}]}");
    {
        let e = api(scoring_field(&request_with(2), 7, &Value::Null).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j("[]")).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j("[[7]]")).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(
            &request_with(2),
            7,
            &Value::List(vec![Value::List(vec![Value::Int(7), Value::Float(f64::NAN)])]),
        )
        .unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j(r#"[["a", -1.0]]"#)).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j(r#"[[7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0], [7, -1.0]]"#)).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j("[[true, -1.0]]")).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j("[[7, true]]")).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j("[[7, -1.0, 2]]")).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j("[7]")).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(&request_with(2), 7, &j("[[7.0, -1.0]]")).unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
    {
        let e = api(scoring_field(
            &request_with(2),
            7,
            &Value::List(vec![Value::List(vec![Value::Int(7), Value::Float(f64::INFINITY)])]),
        )
        .unwrap_err());
        assert_eq!((e.message.as_str(), e.status), ("The engine returned an invalid logprobs list.", 500));
    }
}

/// server/tests/test_cache.py::CacheTest::test_cached_usage_and_invalid_counts (the whole body but id, created and seed)
#[test]
fn cache_cached_usage_and_invalid_counts() {
    let mut tok = FakeTokenizer::new(vec![]);
    tok.text = "x".into();
    let (s, _) = service(FakeBackend::new(Value::Null), tok, named("crucible"));
    let r = validate(r#"{"prompt": [1, 2, 3], "max_tokens": 1}"#, "completion", &opts("crucible")).unwrap();
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": 0}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Ok("{\"object\": \"text_completion\", \"model\": \"crucible\", \"choices\": [{\"index\": 0, \"finish_reason\": \"length\", \"stop_reason\": null, \"text\": \"x\"}], \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 1, \"total_tokens\": 4, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}");
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": 2}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Ok("{\"object\": \"text_completion\", \"model\": \"crucible\", \"choices\": [{\"index\": 0, \"finish_reason\": \"length\", \"stop_reason\": null, \"text\": \"x\"}], \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 1, \"total_tokens\": 4, \"prompt_tokens_details\": {\"cached_tokens\": 2}}}");
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": 3}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Ok("{\"object\": \"text_completion\", \"model\": \"crucible\", \"choices\": [{\"index\": 0, \"finish_reason\": \"length\", \"stop_reason\": null, \"text\": \"x\"}], \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 1, \"total_tokens\": 4, \"prompt_tokens_details\": {\"cached_tokens\": 3}}}");
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length"}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Ok("{\"object\": \"text_completion\", \"model\": \"crucible\", \"choices\": [{\"index\": 0, \"finish_reason\": \"length\", \"stop_reason\": null, \"text\": \"x\"}], \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 1, \"total_tokens\": 4}}");
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": -1}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Err(("The engine returned an invalid cache count.", 500));
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": 4}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Err(("The engine returned an invalid cache count.", 500));
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": true}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Err(("The engine returned an invalid cache count.", 500));
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": "2"}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Err(("The engine returned an invalid cache count.", 500));
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
    {
        let (mut w, out) = wire();
        let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
        resp.token(&mut w, &s, 4, Value::Null).unwrap();
        let got = resp.finish(&mut w, &s, &d(r#"{"finish_reason": "length", "cached_tokens": 2.0}"#)).map(|()| {
            let mut body = sent_body(&out);
            assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
            body.shift_remove("created");
            body.shift_remove("seed");
            dumps(&Value::Dict(body))
        });
        let want: Result<&str, (&str, u16)> = Err(("The engine returned an invalid cache count.", 500));
        assert_eq!(
            got.map_err(|f| {
                let e = api(f);
                (e.message, e.status)
            }),
            want.map(String::from).map_err(|(m, s)| (m.to_string(), s))
        );
    }
}

/// ANTHROPIC-03: JSON format constraints preserve stop strings; forced structural_tag grammars skip them.
#[test]
fn structured_stop_strings_skip_constrained_answers() {
    let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), named("crucible"));
    let body = r#"{"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "stop": ["}"]}"#;
    let r = validate(body, "chat", &opts("crucible")).unwrap();
    let mut plain = CompletionResponse::new(&s, &r, &[1], None).unwrap();
    assert_eq!(plain.stop_filter.feed("a}b"), "a");
    let mut json_fmt = r.clone();
    json_fmt.constraint = Some(j(r#"{"kind": "json_object", "spec": ""}"#));
    let mut json_resp = CompletionResponse::new(&s, &json_fmt, &[1], None).unwrap();
    assert_eq!(json_resp.stop_filter.feed("a}b"), "a");
    let mut forced = r.clone();
    forced.constraint = Some(j(r#"{"kind": "structural_tag", "spec": "{}"}"#));
    let mut constrained = CompletionResponse::new(&s, &forced, &[1], None).unwrap();
    assert_eq!(constrained.stop_filter.feed("a}b"), "a}b");
}

#[test]
fn nemochonk_stream_and_message_check_parallel_calls_before_release() {
    use crucible_server::error::Res;
    use crucible_server::request::Request;
    use crucible_server::service::Service;
    use crucible_server::traits::{StreamState, Tokenizer};
    struct Pieces;
    impl Tokenizer for Pieces {
        fn has(&self, _: &str) -> bool {
            false
        }
        fn flag(&self, name: &str) -> bool {
            name == "nemochonk"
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
            self.decode(&[token])
        }
        fn decode(&self, ids: &[i64]) -> Res<String> {
            Ok(ids
                .iter()
                .map(|id| match id {
                    34 => "[THINK]",
                    35 => "[/THINK]",
                    9 => "[TOOL_CALLS]",
                    32 => "[ARGS]",
                    2 => "",
                    1001 => " plan ",
                    1002 => "answer",
                    1003 => "ping",
                    1004 => r#"{"n":1}"#,
                    1005 => r#"{"n":false}"#,
                    1006 => "[TOOL_CALLS]",
                    _ => unreachable!(),
                })
                .collect())
        }
    }
    let s = Service::new(
        Arc::new(FakeBackend::new(Value::Null)),
        Arc::new(Pieces),
        named("nano"),
        None,
        None,
        Arc::new(Lines::default()),
    );
    let strict_body = r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function",
        "function":{"name":"ping","strict":true,"parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}]}"#;
    let mut request = validate(strict_body, "chat", &opts("crucible")).unwrap();
    for stream in [false, true] {
        request.stream = stream;
        for (tail, finish, count) in [
            // A group that the reply cannot use goes out as content (HTTP 200), never as a call.
            (vec![], "length", Err("incomplete_call")),
            (vec![9, 1003], "length", Err("incomplete_call")),
            (vec![9, 1003, 32, 1004, 2], "stop", Ok(2)),
            (vec![9, 1003, 32, 1005, 2], "stop", Err("schema_mismatch")),
            (vec![], "stop", Ok(1)),
        ] {
            let (mut w, raw) = wire();
            let mut response = CompletionResponse::new(&s, &request, &[1], None).unwrap();
            let held: String = [9, 1003, 32, 1004].iter().chain(&tail).map(|id| Pieces.decode(&[*id]).unwrap()).collect();
            for token in [34, 1001, 35, 1002, 1006, 9, 1003, 32, 1004].into_iter().chain(tail) {
                response.token(&mut w, &s, token, Value::Null).unwrap();
            }
            let before = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
            assert!(!before.contains("ping") && !before.contains("[ARGS]"));
            if stream {
                assert!(before.contains(" plan ") && before.contains("answer"));
            }
            response.finish(&mut w, &s, &crucible_server::dict! {"finish_reason" => finish}).unwrap();
            let text = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
            let m = response.message.unwrap();
            assert_eq!(m.get("reasoning_content").and_then(Value::as_str), Some(" plan "));
            let content = m.get("content").and_then(Value::as_str).unwrap();
            let count = match count {
                Ok(count) => count,
                Err(code) => {
                    assert_eq!(content, format!("answer[TOOL_CALLS]{held}"));
                    assert!(m.get("tool_calls").is_none() && !text.contains("tool_calls"), "{text}");
                    // The stream has no usage frame unless the client asks for one.
                    assert_eq!(text.contains(&format!(r#""tool_call_invalid": "{code}""#)), !stream, "{text}");
                    continue;
                }
            };
            assert_eq!(content, "answer[TOOL_CALLS]");
            assert_eq!(m.get("tool_calls").and_then(Value::as_list).map_or(0, <[_]>::len), count);
            assert_eq!(text.matches("ping").count(), count);
            assert!(!text.contains("[THINK]") && !text.contains("[ARGS]"));
        }
    }
    // Non-strict tool calls with a schema mismatch must pass through so the client can return a tool error.
    let non_strict_body = r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function",
        "function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}]}"#;
    let mut non_strict_req = validate(non_strict_body, "chat", &opts("crucible")).unwrap();
    for stream in [false, true] {
        non_strict_req.stream = stream;
        let (mut w, raw) = wire();
        let mut response = CompletionResponse::new(&s, &non_strict_req, &[1], None).unwrap();
        for token in [34, 1001, 35, 1002, 9, 1003, 32, 1005, 2] {
            response.token(&mut w, &s, token, Value::Null).unwrap();
        }
        response.finish(&mut w, &s, &crucible_server::dict! {"finish_reason" => "stop"}).unwrap();
        let m = response.message.unwrap();
        assert_eq!(m.get("tool_calls").and_then(Value::as_list).map_or(0, <[_]>::len), 1);
        assert_eq!(response.tools.as_ref().unwrap().unchecked, vec!["schema_mismatch"]);
        let text = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
        assert!(text.contains("ping"));
    }
}

#[test]
fn nemochonk_unrequested_tool_calls_fall_back_to_content_without_502() {
    use crucible_server::error::Res;
    use crucible_server::request::Request;
    use crucible_server::service::Service;
    use crucible_server::traits::{StreamState, Tokenizer};
    struct Pieces;
    impl Tokenizer for Pieces {
        fn has(&self, _: &str) -> bool {
            false
        }
        fn flag(&self, name: &str) -> bool {
            name == "nemochonk"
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
            self.decode(&[token])
        }
        fn decode(&self, ids: &[i64]) -> Res<String> {
            Ok(ids
                .iter()
                .map(|id| match id {
                    34 => "[THINK]",
                    35 => "[/THINK]",
                    9 => "[TOOL_CALLS]",
                    32 => "[ARGS]",
                    2 => "",
                    1001 => " plan ",
                    1002 => "answer",
                    1003 => "ping",
                    1004 => r#"{"n":1}"#,
                    1005 => "{bad",
                    _ => unreachable!(),
                })
                .collect())
        }
    }
    let s = Service::new(
        Arc::new(FakeBackend::new(Value::Null)),
        Arc::new(Pieces),
        named("nano"),
        None,
        None,
        Arc::new(Lines::default()),
    );
    let no_tools = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let none_with_tools = r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping"}}],"tool_choice":"none"}"#;
    for body in [no_tools, none_with_tools] {
        let mut req = validate(body, "chat", &opts("crucible")).unwrap();
        for stream in [false, true] {
            req.stream = stream;
            // Answer-phase spontaneous [TOOL_CALLS] + [ARGS] must return HTTP 200 content, never HTTP 502.
            for (tokens, finish, want_reason, want_content) in [
                (vec![34, 1001, 35, 1002, 9, 1003, 32, 1004, 2], "stop", Some(" plan "), r#"answerping{"n":1}"#),
                (vec![34, 1001, 9, 1003, 32, 1004, 2], "stop", Some(" plan "), r#"ping{"n":1}"#),
                (vec![9, 1003, 32, 1005], "length", None, "ping{bad"),
                (vec![1002, 32, 1004, 2], "stop", None, r#"answer{"n":1}"#),
            ] {
                let (mut w, raw) = wire();
                let mut response = CompletionResponse::new(&s, &req, &[1], None).unwrap();
                for token in tokens {
                    response.token(&mut w, &s, token, Value::Null).unwrap();
                }
                response
                    .finish(&mut w, &s, &crucible_server::dict! {"finish_reason" => finish})
                    .unwrap();
                let m = response.message.unwrap();
                assert_eq!(m.get("content").and_then(Value::as_str), Some(want_content));
                assert_eq!(m.get("reasoning_content").and_then(Value::as_str), want_reason);
                assert!(m.get("tool_calls").is_none());
                let wire_text = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
                assert!(!wire_text.contains("[TOOL_CALLS]") && !wire_text.contains("[ARGS]"), "{wire_text}");
                assert!(!wire_text.contains("tool_calls"), "{wire_text}");
            }
        }
    }
}

#[test]
fn a_cut_inkling_call_returns_length_without_executable_calls() {
    let mut t = FakeTokenizer::new(vec![]);
    t.flags = vec!["inkling2"];
    t.text = r#"<|message_model|><|content_invoke_tool_json|>{"name":"ping","args":{"#.into();
    let (s, _) = service(FakeBackend::new(Value::Null), t, named("crucible"));
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping"}}],"tool_choice":"required"}"#;
    let request = validate(body, "chat", &opts("crucible")).unwrap();
    let (mut w, raw) = wire();
    let mut response = CompletionResponse::new(&s, &request, &[1], None).unwrap();
    response.token(&mut w, &s, 2, Value::Null).unwrap();
    response.finish(&mut w, &s, &d(r#"{"finish_reason":"length"}"#)).unwrap();
    let reply = sent_body(&raw);
    let choice = &reply["choices"].as_list().unwrap()[0];
    assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"));
    assert!(choice.get("message").unwrap().get("tool_calls").is_none());
}

#[test]
fn inkling_withholds_parallel_calls_until_eos_at_the_token_limit() {
    let call = r#"<|message_model|><|content_invoke_tool_json|>{"name":"ping","args":{}}<|end_message|>"#;
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping"}}],"tool_choice":"required"}"#;
    let mut request = validate(body, "chat", &opts("crucible")).unwrap();
    for stream in [false, true] {
        request.stream = stream;
        for (suffix, complete) in [
            ("", false),
            ("<|message_model|><|content_invoke_", false),
            (call, false),
            ("<|content_model_end_sampling|>", true),
        ] {
            let mut t = FakeTokenizer::new(vec![]);
            t.flags = vec!["inkling2"];
            t.text = format!("{call}{suffix}");
            let (s, _) = service(FakeBackend::new(Value::Null), t, named("crucible"));
            let (mut w, raw) = wire();
            let mut response = CompletionResponse::new(&s, &request, &[1], None).unwrap();
            // In the non-streaming case decode() supplies the entire tail, including any EOS.
            if stream {
                response.token(&mut w, &s, 2, Value::Null).unwrap();
            }
            response.finish(&mut w, &s, &d(r#"{"finish_reason":"length"}"#)).unwrap();
            let message = response.message.unwrap();
            assert_eq!(message.get("tool_calls").is_some(), complete, "{suffix}");
            let text = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
            assert_eq!(text.contains("tool_calls"), complete, "{text}");
            assert_eq!(text.contains(r#""length""#), !complete, "{text}");
            assert!(!text.contains("<|"), "{text}");
        }
    }
}

#[test]
fn inkling_checks_native_tool_blocks_before_returning_calls() {
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function",
        "function":{"name":"ping","strict":true,"parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}]}"#;
    let initial = validate(body, "chat", &opts("crucible")).unwrap();
    for (name, args, choice, parallel, count, invalid) in [
        ("ping", "{}", "auto", true, 1, None),
        ("ping", "{}", "none", true, 1, Some("tool_choice")),
        ("unknown", "{}", "auto", true, 1, Some("unknown_function")),
        ("ping", r#"{"n":false}"#, "auto", true, 1, Some("schema_mismatch")),
        ("ping", "{}", "auto", false, 2, Some("parallel_calls")),
        ("ping", "{}", "required", true, 0, Some("tool_choice")),
    ] {
        let mut tokenizer = FakeTokenizer::new(vec![]);
        tokenizer.flags = vec!["inkling2"];
        tokenizer.text =
            format!(r#"<|message_model|><|content_invoke_tool_json|>{{"name":"{name}","args":{args}}}<|end_message|>"#)
                .repeat(count);
        let (s, _) = service(FakeBackend::new(Value::Null), tokenizer, named("crucible"));
        let mut request = initial.clone();
        request.stream = true;
        request.include_usage = true;
        request.parallel_tool_calls = parallel;
        request.tool_choice = Value::str(choice);
        let (mut w, raw) = wire();
        let mut response = CompletionResponse::new(&s, &request, &[1], None).unwrap();
        response.token(&mut w, &s, 2, Value::Null).unwrap();
        response.finish(&mut w, &s, &d(r#"{"finish_reason":"stop"}"#)).unwrap();
        let message = response.message.unwrap();
        let text = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
        // The reply shows the payload of a refused group as content. It never offers the call.
        assert_eq!(text.contains("tool_calls"), invalid.is_none(), "{text}");
        if let Some(code) = invalid {
            let payload = vec![format!(r#"{{"name":"{name}","args":{args}}}"#); count].join("\n");
            assert_eq!(message.get("content").and_then(Value::as_str), Some(payload.as_str()));
            assert!(text.contains(&format!(r#""tool_call_invalid": "{code}""#)), "{text}");
        } else {
            assert_eq!(message.get("tool_calls").unwrap().as_list().unwrap().len(), 1);
        }
    }
}

#[test]
fn inkling_sampling_separates_reasoning_and_text_with_or_without_thinking() {
    for stream in [false, true] {
        for thinking in [false, true] {
            let mut tokenizer = FakeTokenizer::new(vec![]);
            tokenizer.flags = vec!["inkling2"];
            if thinking {
                tokenizer.text.push_str("<|message_model|><|content_thinking|>plan<|end_message|>");
            }
            tokenizer.text.push_str("<|message_model|><|content_text|>answer<|end_message|>");
            let (s, _) = service(FakeBackend::new(Value::Null), tokenizer, named("crucible"));
            let mut request =
                validate(r#"{"messages":[{"role":"user","content":"hi"}]}"#, "chat", &opts("crucible")).unwrap();
            request.stream = stream;
            request.enable_thinking = thinking;
            let (mut w, raw) = wire();
            let mut response = CompletionResponse::new(&s, &request, &[1], None).unwrap();
            response.token(&mut w, &s, 2, Value::Null).unwrap();
            response.finish(&mut w, &s, &d(r#"{"finish_reason":"stop"}"#)).unwrap();
            let message = response.message.unwrap();
            assert_eq!(message.get("content").and_then(Value::as_str), Some("answer"));
            assert_eq!(message.get("reasoning_content").and_then(Value::as_str), thinking.then_some("plan"));
            let text = String::from_utf8(raw.lock().unwrap().clone()).unwrap();
            assert!(text.contains("answer") && !text.contains("<|"), "{text}");
        }
    }
}

/// server/tests/test_qwen4_format.py::...::test_response_wiring_selects_qwen4_tool_output (and a plain tokenizer)
#[test]
fn qwen4_response_wiring_selects_qwen4_tool_output() {
    let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "lookup_weather", "description": "Look up weather by postal code.", "parameters": {"type": "object", "properties": {"postal_code": {"type": "string"}, "days": {"type": "integer"}, "temp_c": {"type": "number"}, "hourly": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}}, "opts": {"type": "object"}}, "required": ["postal_code"]}}}, {"type": "function", "function": {"name": "ping", "description": "No-arg tool.", "parameters": {"type": "object", "properties": {}}}}]}"#, "chat", &opts("m")).unwrap();
    for (flags, flavor) in [(vec!["qwen4"], Flavor::Qwen4), (vec![], Flavor::Checkpoint)] {
        let mut tok = FakeTokenizer::new(vec![]);
        tok.flags = flags;
        let (s, _) = service(FakeBackend::new(Value::Null), tok, named("m"));
        let resp = CompletionResponse::new(&s, &r, &[1, 2], None).unwrap();
        assert!(resp.tools.is_some());
        assert_eq!(resp.flavor, flavor);
    }
}

// The draft counters on the wire (draft_n, draft_n_accepted, draft_rounds): native tests, the Python original has
// none. They ride the finish() reply: the body's timings object, or the last SSE chunk of a stream.

/// The job whose turn() is the scheduler's turn record of the request's wire.
struct TurnJob(Value);

impl crucible_server::traits::Job for TurnJob {
    fn next_event(&self, _timeout: f64) -> crucible_server::error::Res<Option<Value>> {
        Ok(None)
    }
    fn cancel(&self) {}
    fn turn(&self) -> Value {
        self.0.clone()
    }
}

/// turn(submit 100.0, first 100.5, done 102.5): the clock timings() reads, with no draft counters on the turn.
fn clock_job() -> crucible_server::traits::JobRef {
    let mut t = Dict::new();
    for (name, v) in [("t_submit", 100.0), ("t_first_token", 100.5), ("t_done", 102.5)] {
        t.insert(name.into(), Value::Float(v));
    }
    let job: crucible_server::traits::JobRef = Arc::new(TurnJob(Value::Dict(t)));
    job
}

/// The done event of a speculative request whose counters the engine reported (three tokens, two rounds).
const SPEC_DONE: &str =
    r#"{"event": "done", "finish_reason": "length", "cached_tokens": 0, "draft_proposed": 4, "draft_accepted": 3, "spec_steps": 2}"#;

/// The SSE chunks the response wrote (skipping the status line, headers and [DONE]).
fn sse_chunks(out: &Arc<Mutex<Vec<u8>>>) -> Vec<Dict> {
    let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|body| *body != "[DONE]")
        .map(d)
        .collect()
}

/// The three draft counters of a timings object (ints, never floats).
fn draft_of(timings: &Dict) -> (i64, i64, i64) {
    let n = |key: &str| match timings.get(key) {
        Some(Value::Int(v)) => *v,
        other => panic!("{key}: {other:?}"),
    };
    (n("draft_n"), n("draft_n_accepted"), n("draft_rounds"))
}

/// A speculative reply of three tokens: the finish event's counters, invariants held (accepted 3 <= predicted 3).
fn spec_tokens(w: &mut Wire, s: &crucible_server::service::Service, resp: &mut CompletionResponse) {
    for id in [4, 5, 6] {
        resp.token(w, s, id, Value::Null).unwrap();
    }
}

/// A non-streaming reply carries the three draft fields inside its timings object (llama-swap's contract).
#[test]
fn draft_counters_ride_a_non_streaming_reply() {
    let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), named("crucible"));
    let r = validate(r#"{"prompt": [1, 2, 3], "max_tokens": 3}"#, "completion", &opts("crucible")).unwrap();
    let (mut w, out) = wire();
    w.jobs.push(clock_job());
    let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
    spec_tokens(&mut w, &s, &mut resp);
    resp.finish(&mut w, &s, &d(SPEC_DONE)).unwrap();
    let body = sent_body(&out);
    let Some(Value::Dict(timings)) = body.get("timings") else { panic!("no timings dict: {body:?}") };
    assert_eq!(draft_of(timings), (4, 3, 2));
    assert!(matches!(timings.get("predicted_n"), Some(Value::Int(3))));
}

/// A stream with stream_options.include_usage carries them in the timings of the usage chunk.
#[test]
fn draft_counters_ride_the_usage_chunk() {
    let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), named("crucible"));
    let mut r = validate(r#"{"prompt": [1, 2, 3], "max_tokens": 3, "stream": true}"#, "completion", &opts("crucible")).unwrap();
    r.include_usage = true;
    let (mut w, out) = wire();
    w.jobs.push(clock_job());
    let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
    spec_tokens(&mut w, &s, &mut resp);
    resp.finish(&mut w, &s, &d(SPEC_DONE)).unwrap();
    let usage = sse_chunks(&out).into_iter().rev().find(|c| c.contains_key("usage")).expect("the usage chunk");
    let Some(Value::Dict(timings)) = usage.get("timings") else { panic!("no timings on the usage chunk: {usage:?}") };
    assert_eq!(draft_of(timings), (4, 3, 2));
}

/// A stream without include_usage carries them in the timings of the finish-reason chunk.
#[test]
fn draft_counters_ride_the_finish_chunk() {
    let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), named("crucible"));
    let r = validate(r#"{"prompt": [1, 2, 3], "max_tokens": 3, "stream": true}"#, "completion", &opts("crucible")).unwrap();
    let (mut w, out) = wire();
    w.jobs.push(clock_job());
    let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
    spec_tokens(&mut w, &s, &mut resp);
    resp.finish(&mut w, &s, &d(SPEC_DONE)).unwrap();
    let last = sse_chunks(&out).into_iter().rev().find(|c| c.contains_key("timings")).expect("the timings chunk");
    let Some(Value::Dict(timings)) = last.get("timings") else { panic!("no timings dict") };
    assert_eq!(draft_of(timings), (4, 3, 2));
    assert!(last.contains_key("choices"));
}

/// A reply whose request ran without drafting keeps the nine llama.cpp fields and names none of the draft keys.
#[test]
fn a_plain_reply_keeps_the_nine_fields() {
    let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), named("crucible"));
    let r = validate(r#"{"prompt": [1, 2, 3], "max_tokens": 3}"#, "completion", &opts("crucible")).unwrap();
    let (mut w, out) = wire();
    w.jobs.push(clock_job());
    let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
    spec_tokens(&mut w, &s, &mut resp);
    let plain = d(r#"{"event": "done", "finish_reason": "length", "cached_tokens": 0}"#);
    resp.finish(&mut w, &s, &plain).unwrap();
    let body = sent_body(&out);
    let Some(Value::Dict(timings)) = body.get("timings") else { panic!("no timings dict: {body:?}") };
    assert!(timings.get("draft_n").is_none());
    assert!(timings.get("draft_n_accepted").is_none());
    assert!(timings.get("draft_rounds").is_none());
}

//! GLM opens a think block even when the requested effort is off.
mod e1_common;
use crucible_server::cli::native_tokenizer::NativeTokenizer;
use crucible_server::conn::{Conn, Headers};
use crucible_server::error::Res;
use crucible_server::handler::{Handler, Incoming};
use crucible_server::request::Request;
use crucible_server::service::{Service, ServiceOptions};
use crucible_server::traits::{Backend, JobRef, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{dict, Dict, Value};
use e1_common::{fakes::*, opts, validate};
use std::sync::{Arc, Mutex};

#[test]
fn glm5next_caps_every_open_block_without_changing_effort() {
    let mut tokenizer = FakeTokenizer::new(vec![42]);
    tokenizer.flags.push("glm5next");
    tokenizer.has.push("think_close_ids");
    let (mut s, _) = service(
        FakeBackend::new(Value::Int(4096)),
        tokenizer,
        ServiceOptions { min_thinking_tokens: 256, clamp_max_tokens: true, ..Default::default() },
    );
    let options = opts("glm-5.3-flash");
    for effort in ["off", "low"] {
        for (limit, expected) in [(3, 1), (64, 48), (1024, 768), (1279, 960), (1280, 960)] {
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"reasoning_effort":"{effort}","max_tokens":{limit}}}"#
            );
            let mut r = validate(&body, "chat", &options).unwrap();
            let (planned, _, _) = s.plan(&r).unwrap();
            assert_eq!(planned.enable_thinking, r.enable_thinking);
            assert_eq!(planned.thinking_skipped_by, None);
            assert_eq!(s.think_cap(&planned).map(|c| c.tokens), Some(expected), "{effort}, {limit}");
            r.thinking_budget = Some(128);
            let (planned, _, _) = s.plan(&r).unwrap();
            assert_eq!(s.think_cap(&planned).map(|c| c.tokens), Some(expected.min(128)));
        }
    }
    let off = validate(
        r#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false,"max_tokens":8192}"#,
        "chat",
        &options,
    )
    .unwrap();
    let fitted = s.fit(&off, 2818).unwrap();
    assert_eq!(fitted.max_tokens, 1279);
    assert_eq!(s.think_cap(&fitted).unwrap().tokens, 960);
    s.opt.thinking_answer_room = Some(1);
    assert_eq!(s.think_cap(&fitted).unwrap().tokens, 1277);
    let completion = validate(r#"{"prompt":[42]}"#, "completion", &options).unwrap();
    assert_eq!(s.think_cap(&completion), None);
}

struct MemoryConn {
    body: Vec<u8>,
    reply: Arc<Mutex<Vec<u8>>>,
}

impl Conn for MemoryConn {
    fn send_response(&mut self, code: u16) {
        assert_eq!(code, 200);
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Res<()> {
        self.reply.lock().unwrap().extend(data);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        assert_eq!(n, self.body.len());
        Ok(std::mem::take(&mut self.body))
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, _: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

const CLOSE: i64 = 154_842;

struct Script {
    natural: bool,
    prompts: Mutex<Vec<Vec<i64>>>,
}

impl Backend for Script {
    fn submit(&self, ids: &[i64], r: &Request, options: &Dict) -> Res<JobRef> {
        let mut prompts = self.prompts.lock().unwrap();
        prompts.push(ids.to_vec());
        let tokens = if prompts.len() == 2 || ids.last() == Some(&CLOSE) {
            assert_eq!(ids.last(), Some(&CLOSE));
            assert!(r.max_tokens >= 1);
            assert!(!options.contains_key("think_cap"));
            vec![2]
        } else if self.natural {
            vec![CLOSE, 2]
        } else {
            vec![1; r.max_tokens as usize]
        };
        let count = tokens.len();
        let mut events: Vec<_> = tokens.into_iter().map(|t| Value::Dict(dict! {"event"=>"token", "id"=>t})).collect();
        events.push(Value::Dict(dict! {"event"=>"done", "prompt_tokens"=>ids.len(), "completion_tokens"=>count,
        "finish_reason"=>if count == r.max_tokens as usize { "length" } else { "stop" }}));
        Ok(QueueJob::new(events))
    }
}

fn tokenizer() -> Arc<NativeTokenizer> {
    load_tokenizer("glm-plan", |json| json)
}

fn load_tokenizer(name: &str, edit: impl Fn(String) -> String) -> Arc<NativeTokenizer> {
    let dir = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{{ reasoning_effort }}{% if add_generation_prompt %}<think>{% endif %}",
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), edit(r#"{"model":{"type":"WordLevel","unk_token":"unknown","vocab":{
        "unknown":0,"plan":1,"OK":2,"low":3,"<|endoftext|>":154820,"<|user|>":154827,"<|observation|>":154829,
        "<|begin_of_image|>":154830,"<|end_of_image|>":154831,"<|image|>":154854,"<think>":154841,"</think>":154842}},
        "added_tokens":[{"id":154841,"content":"<think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        {"id":154842,"content":"</think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#.into())).unwrap();
    let tok = NativeTokenizer::load(&dir, "parse").unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(tok.flag("glm5next"));
    Arc::new(tok)
}

/// v0.57.0 armed the forced close here by default, and the reply then failed with HTTP 500 at the limit.
#[test]
fn a_checkpoint_with_no_end_token_never_arms_the_forced_close() {
    let tok = load_tokenizer("glm-no-end", |json| {
        json.replace(r#","</think>":154842"#, "").replace(r#""content":"</think>""#, r#""content":"<other>""#)
    });
    assert!(tok.think_end_id().is_null());
    assert!(!tok.has("think_close_ids"));
    let backend = Arc::new(FakeBackend::new(Value::Int(4096)));
    let s = Service::new(backend, tok, ServiceOptions::default(), None, None, Arc::new(Lines::default()));
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2048}"#;
    let request = validate(body, "chat", &opts("glm-5.3-flash")).unwrap();
    assert_eq!(s.think_cap(&request), None);
}

fn post(s: &Service, path: &str, body: Vec<u8>) -> Value {
    let req = Incoming {
        command: "POST".into(),
        path: path.into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), body.len().to_string()),
        ])),
    };
    let reply = Arc::new(Mutex::new(Vec::new()));
    let wire = Wire {
        conn: Box::new(MemoryConn { body, reply: reply.clone() }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: s.log.clone(),
        canary: false,
    };
    Handler::new(s, wire, req).dispatch_raising().unwrap();
    let bytes = reply.lock().unwrap();
    e1_common::j(std::str::from_utf8(&bytes).unwrap())
}

fn check_planned_input_tokens(tokenizer: Arc<dyn Tokenizer>) {
    let backend = Arc::new(Script { natural: false, prompts: Mutex::default() });
    let options = ServiceOptions { default_thinking: true, min_thinking_tokens: 256, ..Default::default() };
    let service = Service::new(backend.clone(), tokenizer, options, None, None, Arc::new(Lines::default()));
    let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
    let counted = post(&service, "/v1/messages/count_tokens", body.to_vec());
    assert!(backend.prompts.lock().unwrap().is_empty());
    let reply = post(&service, "/v1/messages", body.to_vec());
    let prompts = backend.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 1);
    assert!(prompts[0].ends_with(&[154_841, CLOSE]));
    let used = reply.get("usage").unwrap().get("input_tokens").unwrap();
    assert!(matches!(used, Value::Int(3)));
    e1_common::assert_py_eq(counted.get("input_tokens").unwrap(), used);
}

#[test]
fn planned_input_tokens_for_glm_short_replies() {
    check_planned_input_tokens(load_tokenizer("glm-count", |json| json));
}

#[test]
fn planned_input_tokens_below_min_thinking_tokens() {
    let mut tokenizer = FakeTokenizer::new(vec![3, 154_841]);
    tokenizer.has.push("think_close_ids");
    tokenizer.off_ids = Some(vec![3, 154_841, CLOSE]);
    tokenizer.text = "OK".into();
    check_planned_input_tokens(Arc::new(tokenizer));
}

#[test]
fn glm5next_returns_visible_text_after_a_natural_or_forced_close() {
    let tok = tokenizer();
    for limit in [1279, 1280, 3, 64, 1, 2] {
        for effort in ["off", "low"] {
            for natural in [true, false] {
                let backend = Arc::new(Script { natural, prompts: Mutex::default() });
                let options = ServiceOptions { min_thinking_tokens: 256, ..Default::default() };
                let log = Arc::new(Lines::default());
                let s = Service::new(backend.clone(), tok.clone(), options, None, None, log.clone());
                let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"reasoning_effort":"{effort}","max_tokens":{limit}}}"#).into_bytes();
                let response = post(&s, "/v1/chat/completions", body);
                let choice = &response.get("choices").unwrap().as_list().unwrap()[0];
                let text = choice.get("message").unwrap().get("content").unwrap().as_str().unwrap();
                assert_eq!(text.trim(), "OK", "{effort} {limit} natural={natural}");
                let prompts = backend.prompts.lock().unwrap();
                if limit < 3 {
                    assert_eq!(prompts[0], [3, 154_841, CLOSE]);
                } else {
                    assert_eq!(prompts[0], [3, 154_841]);
                }
                assert_eq!(prompts.len(), if natural || limit < 3 { 1 } else { 2 });
            }
        }
    }
}

#[test]
fn glm5next_short_reply_preclose_never_overflows_exact_fit_context() {
    struct ExactFitTokenizer {
        prompt_len: usize,
    }
    impl Tokenizer for ExactFitTokenizer {
        fn flag(&self, name: &str) -> bool {
            name == "glm5next"
        }
        fn has(&self, name: &str) -> bool {
            name == "think_close_ids"
        }
        fn encode(&self, request: &Request) -> Res<Vec<i64>> {
            let mut ids = vec![1; self.prompt_len];
            if request.in_thinking == Some(false) {
                ids.push(CLOSE);
            }
            Ok(ids)
        }
        fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
            Ok((self.encode(request)?, vec![]))
        }
        fn render_chat(&self, _: &Request) -> Res<String> {
            Ok(String::new())
        }
        fn stream(&self) -> Res<crucible_server::traits::StreamState> {
            unreachable!()
        }
        fn step(&self, _: &crucible_server::traits::StreamState, _: i64) -> Res<String> {
            Ok(String::new())
        }
        fn decode(&self, _: &[i64]) -> Res<String> {
            Ok(String::new())
        }
        fn think_close_ids(&self) -> Res<Vec<i64>> {
            Ok(vec![CLOSE])
        }
    }

    let make_service = |prompt_len: usize, clamp: bool, ctx: i64| {
        Service::new(
            Arc::new(FakeBackend::new(Value::Int(ctx))),
            Arc::new(ExactFitTokenizer { prompt_len }),
            ServiceOptions { clamp_max_tokens: clamp, ..Default::default() },
            None,
            None,
            Arc::new(Lines::default()),
        )
    };
    let options = opts("glm-5.3-flash");
    let ctx = 4096_i64;

    // 1. Exact-fit prompt at ctx tokens with max_tokens=1: appending </think> (+1) would make 4097 > ctx.
    for clamp in [false, true] {
        let s = make_service(ctx as usize, clamp, ctx);
        let r = validate(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#, "chat", &options).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert!(s.fits(&ids, &planned), "clamp={clamp}: pre-close overflowed exact-fit ctx prompt");
        assert_eq!(ids.len(), ctx as usize);
        assert_eq!(planned.in_thinking, None);
    }

    // 2. Prompt at ctx - 1 tokens with max_tokens=2 and clamp_max_tokens=false:
    //    original fits (4095 + 2 - 1 == 4096), but appending </think> would need 4096 + 2 - 1 == 4097 > ctx.
    {
        let s = make_service((ctx - 1) as usize, false, ctx);
        let r = validate(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#, "chat", &options).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert!(s.fits(&ids, &planned), "clamp=false: pre-close overflowed ctx-1 prompt");
        assert_eq!(ids.len(), (ctx - 1) as usize);
        assert_eq!(planned.max_tokens, 2);
        assert_eq!(planned.in_thinking, None);
    }

    // 3. Prompt at ctx - 1 tokens with max_tokens=2 and clamp_max_tokens=true:
    //    appending </think> (4096) clamps max_tokens to 1 and still fits (4096 + 1 - 1 == 4096).
    {
        let s = make_service((ctx - 1) as usize, true, ctx);
        let r = validate(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#, "chat", &options).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert!(s.fits(&ids, &planned));
        assert_eq!(ids.len(), ctx as usize);
        assert_eq!(ids.last(), Some(&CLOSE));
        assert_eq!(planned.max_tokens, 1);
        assert_eq!(planned.in_thinking, Some(false));
    }

    // 4. Prompt at ctx - 2 tokens with max_tokens=2 and clamp_max_tokens=false:
    //    appending </think> (4095) still fits (4095 + 2 - 1 == 4096), so pre-close succeeds.
    {
        let s = make_service((ctx - 2) as usize, false, ctx);
        let r = validate(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#, "chat", &options).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert!(s.fits(&ids, &planned));
        assert_eq!(ids.len(), (ctx - 1) as usize);
        assert_eq!(ids.last(), Some(&CLOSE));
        assert_eq!(planned.max_tokens, 2);
        assert_eq!(planned.in_thinking, Some(false));
    }
}

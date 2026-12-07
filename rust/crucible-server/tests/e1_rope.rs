//! E1 mirror tests of server/rope.py (rust/crucible-server/src/rope.rs): plain_max_tokens, request_mode, context_error,
//! state_dir_error, implied_word and rope_context_cap. The Python start-up tests (server/tests/test_yarn_host.py
//! LongContextFlagTest) check the refusal texts of serve; here the same --ctx and CRUCIBLE_ROPE_MODE pairs go to the
//! functions that make those texts. Expected values are the Python outputs (e1gen/gen_rope.py).
mod e1_common;
use crucible_server::rope::{
    self, context_error, implied_word, plain_max_tokens, request_mode, rope_context_cap, state_dir_error,
    ROPE_NATIVE_POSITIONS,
};
#[allow(unused_imports)]
use e1_common::*;

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_the_rule_function
#[test]
fn rope_the_rule_function() {
    assert_eq!(plain_max_tokens(240000, 32000, 32768), None);
    assert_eq!(plain_max_tokens(100000, 200000, 32768), Some(162145));
    assert_eq!(plain_max_tokens(100000, 128, 32768), Some(128));
    assert_eq!(plain_max_tokens(250000, 8000, 32768), Some(8000));
    assert_eq!(plain_max_tokens(258000, 8000, 32768), None);
    assert_eq!(plain_max_tokens(262145, 1, 32768), None);
    assert_eq!(plain_max_tokens(262144, 1, 32768), Some(1));
}

/// server/tests/test_yarn_request_mode.py::RequestModeTest::test_the_fit_decides_the_mode_once (rope.request_mode)
#[test]
fn rope_request_mode_of_the_fit_test() {
    assert_eq!(request_mode("auto:2", 524288, 1), Some("yarn2".to_string()));
    assert_eq!(request_mode("auto:2", 524288, 2), None);
}

/// server/tests/test_yarn_request_mode.py::RequestModeTest::test_m1_a_serial_bounded_first_job_keeps_the_server_mode (rope.plain_max_tokens)
#[test]
fn rope_m1_plain_max_tokens() {
    assert_eq!(plain_max_tokens(232000, 32768, rope::YARN_REPLY_RESERVE), None);
}

/// server/tests/test_yarn_host.py::LongContextFlagTest::test_a_context_above_262144_turns_yarn_on (the rope functions)
#[test]
fn rope_a_context_above_262144_turns_yarn_on() {
    assert_eq!(context_error(524288, None, ROPE_NATIVE_POSITIONS), None);
    assert_eq!(implied_word(524288, None, ROPE_NATIVE_POSITIONS), Some("auto:2"));
    assert_eq!(context_error(262144, None, ROPE_NATIVE_POSITIONS), None);
    assert_eq!(implied_word(262144, None, ROPE_NATIVE_POSITIONS), None);
    assert_eq!(context_error(1048576, None, ROPE_NATIVE_POSITIONS), Some("--ctx 1048576 is above the native 262144 positions: it needs CRUCIBLE_ROPE_MODE=auto:4 in the environment (YaRN above 262144; requests at or below it stay plain)".to_string()));
    assert_eq!(implied_word(1048576, None, ROPE_NATIVE_POSITIONS), None);
    assert_eq!(
        state_dir_error(None, 524288, ROPE_NATIVE_POSITIONS),
        Some("CRUCIBLE_ROPE_MODE=auto:2 keeps states out of the disk tier: remove --state-dir".to_string())
    );
    assert_eq!(state_dir_error(None, 262144, ROPE_NATIVE_POSITIONS), None);
}

/// server/tests/test_yarn_host.py::LongContextFlagTest::test_the_word_must_hold_the_context (rope.context_error)
#[test]
fn rope_the_word_must_hold_the_context() {
    assert_eq!(context_error(1048576, Some("auto:2"), ROPE_NATIVE_POSITIONS), Some("--ctx 1048576 is above the native 262144 positions: it needs CRUCIBLE_ROPE_MODE=auto:4 in the environment (YaRN above 262144; requests at or below it stay plain)".to_string()));
    assert_eq!(implied_word(1048576, Some("auto:2"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(context_error(262145, Some("plain"), ROPE_NATIVE_POSITIONS), Some("--ctx 262145 is above the native 262144 positions: it needs CRUCIBLE_ROPE_MODE=auto:2 in the environment (YaRN above 262144; requests at or below it stay plain)".to_string()));
    assert_eq!(implied_word(262145, Some("plain"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(
        context_error(1048577, Some("auto:4"), ROPE_NATIVE_POSITIONS),
        Some("--ctx must be in [1,1048576]".to_string())
    );
    assert_eq!(implied_word(1048577, Some("auto:4"), ROPE_NATIVE_POSITIONS), None);
}

/// server/tests/test_yarn_host.py::LongContextFlagTest::test_a_rope_word_refuses_the_disk_tier (rope.state_dir_error)
#[test]
fn rope_a_rope_word_refuses_the_disk_tier() {
    assert_eq!(
        state_dir_error(Some("auto:2"), 262144, ROPE_NATIVE_POSITIONS),
        Some("CRUCIBLE_ROPE_MODE=auto:2 keeps states out of the disk tier: remove --state-dir".to_string())
    );
    assert_eq!(
        state_dir_error(Some("yarn:2"), 262144, ROPE_NATIVE_POSITIONS),
        Some("CRUCIBLE_ROPE_MODE=yarn:2 keeps states out of the disk tier: remove --state-dir".to_string())
    );
    assert_eq!(
        state_dir_error(Some("auto:4"), 262144, ROPE_NATIVE_POSITIONS),
        Some("CRUCIBLE_ROPE_MODE=auto:4 keeps states out of the disk tier: remove --state-dir".to_string())
    );
}

/// server/tests/test_yarn_host.py::LongContextFlagTest::test_the_long_profile_starts (rope.context_error)
#[test]
fn rope_the_long_profile_starts() {
    assert_eq!(context_error(524288, Some("auto:2"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(implied_word(524288, Some("auto:2"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(context_error(524288, Some("auto:2"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(implied_word(524288, Some("auto:2"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(context_error(524288, Some("yarn:2"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(implied_word(524288, Some("yarn:2"), ROPE_NATIVE_POSITIONS), None);
}

/// server/tests/test_yarn_host.py::LongContextFlagTest::test_the_daily_context_is_unchanged (rope.context_error)
#[test]
fn rope_the_daily_context_is_unchanged() {
    assert_eq!(context_error(262144, None, ROPE_NATIVE_POSITIONS), None);
    assert_eq!(implied_word(262144, None, ROPE_NATIVE_POSITIONS), None);
}

/// server/tests/test_yarn_host.py::ReplyReserveFlagTest::test_the_reserve_is_on_with_an_auto_word_only (rope.reserve_word)
#[test]
fn rope_reserve_word() {
    assert!(rope::reserve_word(Some("auto:2")));
    assert!(rope::reserve_word(Some("auto:4")));
    assert!(!rope::reserve_word(Some("yarn:2")));
    assert!(!rope::reserve_word(None));
    assert!(!rope::reserve_word(Some("")));
    assert!(!rope::reserve_word(Some("plain")));
}

/// server/tests/test_yarn_host.py::LongContextFlagTest (the words of rope_context_cap that the start checks use)
#[test]
fn rope_context_cap_words() {
    assert_eq!(rope_context_cap(None, ROPE_NATIVE_POSITIONS), Some(262144));
    assert_eq!(rope_context_cap(Some(""), ROPE_NATIVE_POSITIONS), Some(262144));
    assert_eq!(rope_context_cap(Some("plain"), ROPE_NATIVE_POSITIONS), Some(262144));
    assert_eq!(rope_context_cap(Some("yarn:2"), ROPE_NATIVE_POSITIONS), Some(524288));
    assert_eq!(rope_context_cap(Some("yarn:4"), ROPE_NATIVE_POSITIONS), Some(1048576));
    assert_eq!(rope_context_cap(Some("auto:2"), ROPE_NATIVE_POSITIONS), Some(524288));
    assert_eq!(rope_context_cap(Some("auto:4"), ROPE_NATIVE_POSITIONS), Some(1048576));
    assert_eq!(rope_context_cap(Some("auto:2.0"), ROPE_NATIVE_POSITIONS), Some(524288));
    assert_eq!(rope_context_cap(Some("yarn:4.0"), ROPE_NATIVE_POSITIONS), Some(1048576));
    assert_eq!(rope_context_cap(Some("yarn:3"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(rope_context_cap(Some("auto:"), ROPE_NATIVE_POSITIONS), None);
    assert_eq!(rope_context_cap(Some("x"), ROPE_NATIVE_POSITIONS), None);
}

// Mirrors of the three internal-patching continuation tests in server/tests/test_yarn_request_mode.py
// (close_thinking with shorter canonical render, resume_bounded, and keep_end_of_turn), run end-to-end
// through the real Rust HTTP Server/Handler.
mod continuation_yarn_mode {
    use crucible_chat::{Dict, Value};
    use crucible_server::error::Res;
    use crucible_server::listener::Server;
    use crucible_server::request::Request;
    use crucible_server::rope::{self, ROPE_NATIVE_POSITIONS};
    use crucible_server::service::{Log, Service, ServiceOptions};
    use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    struct NullLog;
    impl Log for NullLog {
        fn emit(&self, _line: &str) {}
        fn stderr(&self, _text: &str) {}
    }

    struct ScriptedJob {
        events: Mutex<VecDeque<Value>>,
        bounded_at: Option<i64>,
        cancelled: AtomicBool,
    }

    impl ScriptedJob {
        fn new(events: Vec<Value>, bounded_at: Option<i64>) -> Arc<Self> {
            Arc::new(Self { events: Mutex::new(events.into()), bounded_at, cancelled: AtomicBool::new(false) })
        }
    }

    impl Job for ScriptedJob {
        fn next_event(&self, _timeout: f64) -> Res<Option<Value>> {
            Ok(self.events.lock().unwrap().pop_front())
        }
        fn cancel(&self) {
            self.cancelled.store(true, Ordering::SeqCst);
        }
        fn bounded_at(&self) -> Value {
            self.bounded_at.map(Value::Int).unwrap_or(Value::Null)
        }
    }

    struct RecordingBackend {
        context: i64,
        use_continue: bool,
        jobs: Mutex<VecDeque<Arc<ScriptedJob>>>,
        calls: Mutex<Vec<(Vec<i64>, Request, Dict)>>,
    }

    impl RecordingBackend {
        fn new(use_continue: bool, jobs: Vec<Arc<ScriptedJob>>) -> Arc<Self> {
            Arc::new(Self {
                context: 524_288,
                use_continue,
                jobs: Mutex::new(jobs.into()),
                calls: Mutex::new(Vec::new()),
            })
        }
    }

    impl Backend for RecordingBackend {
        fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
            self.calls.lock().unwrap().push((ids.to_vec(), request.clone(), options.clone()));
            Ok(self.jobs.lock().unwrap().pop_front().expect("unexpected submit"))
        }
        fn has_continue_job(&self) -> bool {
            self.use_continue
        }
        fn continue_job(&self, _first: &JobRef, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
            self.calls.lock().unwrap().push((ids.to_vec(), request.clone(), options.clone()));
            Ok(self.jobs.lock().unwrap().pop_front().expect("unexpected continue_job"))
        }
        fn context(&self) -> Value {
            Value::Int(self.context)
        }
    }

    struct RopeTokenizer {
        prompt_len: usize,
        shorter: usize,
    }

    impl Tokenizer for RopeTokenizer {
        fn has(&self, name: &str) -> bool {
            matches!(name, "think_close_ids" | "closed_think_ids" | "end_of_turn_text_ids")
        }
        fn flag(&self, _name: &str) -> bool {
            false
        }
        fn encode(&self, _request: &Request) -> Res<Vec<i64>> {
            Ok(vec![1; self.prompt_len])
        }
        fn encode_images(&self, _request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
            Ok((vec![1; self.prompt_len], Vec::new()))
        }
        fn render_chat(&self, _request: &Request) -> Res<String> {
            Ok(String::new())
        }
        fn stream(&self) -> Res<StreamState> {
            Ok(StreamState::Value(Value::Null))
        }
        fn step(&self, _stream: &StreamState, token: i64) -> Res<String> {
            Ok(match token {
                248046 | 248044 => String::new(),
                248069 => "</think>".into(),
                _ => "a".into(),
            })
        }
        fn decode(&self, ids: &[i64]) -> Res<String> {
            Ok(ids
                .iter()
                .filter(|&&id| id != 248046 && id != 248044)
                .map(|&id| if id == 248069 { "</think>" } else { "a" })
                .collect())
        }
        fn think_close_ids(&self) -> Res<Vec<i64>> {
            Ok(vec![7, 248069])
        }
        fn closed_think_ids(&self, _reasoning: &str, ids: &[i64]) -> Res<Option<Vec<i64>>> {
            Ok(Some(ids[..ids.len().saturating_sub(self.shorter)].to_vec()))
        }
        fn think_end_id(&self) -> Value {
            Value::Int(248069)
        }
        fn end_of_turn_text_ids(&self, _token: i64) -> Res<Option<Vec<i64>>> {
            Ok(Some(vec![5, 6]))
        }
    }

    fn tok_ev(id: i64) -> Value {
        let mut d = Dict::new();
        d.insert("event".into(), Value::str("token"));
        d.insert("id".into(), Value::Int(id));
        Value::Dict(d)
    }

    fn done_ev(reason: &str, prompt: i64, completion: i64) -> Value {
        let mut d = Dict::new();
        d.insert("event".into(), Value::str("done"));
        d.insert("finish_reason".into(), Value::str(reason));
        d.insert("prompt_tokens".into(), Value::Int(prompt));
        d.insert("completion_tokens".into(), Value::Int(completion));
        Value::Dict(d)
    }

    fn post_chat(service: Arc<Service>, body: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = Server::new(service);
        let serving = srv.clone();
        let handle = std::thread::spawn(move || serving.serve(listener));
        let mut stream = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            addr.port(),
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        srv.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(addr);
        handle.join().unwrap();
        resp
    }

    fn yarn_service(
        backend: Arc<RecordingBackend>,
        prompt_len: usize,
        shorter: usize,
        answer_room: Option<i64>,
    ) -> Arc<Service> {
        let opt = ServiceOptions {
            rope_reserve: Some(rope::YARN_REPLY_RESERVE),
            rope_word: Some("auto:2".into()),
            end_of_turn_guard: true,
            thinking_answer_room: answer_room,
            ..ServiceOptions::default()
        };
        Arc::new(Service::new(
            backend,
            Arc::new(RopeTokenizer { prompt_len, shorter }),
            opt,
            None,
            None,
            Arc::new(NullLog),
        ))
    }

    /// server/tests/test_yarn_request_mode.py::RequestModeTest::test_m2_a_shorter_canonical_continuation_keeps_yarn
    #[test]
    fn yarn_request_mode_shorter_canonical_continuation_keeps_yarn() {
        let mut first_events: Vec<Value> = (100..200).map(tok_ev).collect();
        first_events.push(done_ev("length", 262_000, 100));
        // Continuation has 262_000 + (100 + 2 - 60) = 262_042 prompt tokens, emits 1 token + stop.
        let second_events = vec![tok_ev(42), tok_ev(248046), done_ev("stop", 262_042, 2)];
        let backend = RecordingBackend::new(
            true,
            vec![ScriptedJob::new(first_events, None), ScriptedJob::new(second_events, None)],
        );
        let svc = yarn_service(backend.clone(), 262_000, 60, Some(0));
        let resp = post_chat(
            svc,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":200,"enable_thinking":true,"thinking_budget":100}"#,
        );
        assert!(resp.starts_with("HTTP/1.1 200"), "resp={resp}");
        let calls = backend.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        let (cont_ids, cont_req, _) = &calls[1];
        assert!(cont_ids.len() as i64 + cont_req.max_tokens - 1 <= ROPE_NATIVE_POSITIONS);
        assert_eq!(cont_req.rope_mode.as_deref(), Some("yarn2"));
    }

    /// server/tests/test_yarn_request_mode.py::RequestModeTest::test_the_serial_resume_keeps_the_mode
    #[test]
    fn yarn_request_mode_serial_resume_keeps_the_mode() {
        let mut first_events: Vec<Value> = (100..199).map(tok_ev).collect();
        first_events.push(tok_ev(248069));
        first_events.push(done_ev("length", 232_000, 100));
        let second_events = vec![tok_ev(42), tok_ev(248046), done_ev("stop", 232_100, 2)];
        let backend = RecordingBackend::new(
            false,
            vec![ScriptedJob::new(first_events, Some(100)), ScriptedJob::new(second_events, None)],
        );
        let svc = yarn_service(backend.clone(), 232_000, 0, None);
        let resp =
            post_chat(svc, r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":32768,"enable_thinking":true}"#);
        assert!(resp.starts_with("HTTP/1.1 200"), "resp={resp}");
        let calls = backend.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].1.rope_mode.as_deref(), Some("yarn2"));
    }

    /// server/tests/test_yarn_request_mode.py::RequestModeTest::test_the_end_of_turn_continuation_keeps_the_mode
    #[test]
    fn yarn_request_mode_end_of_turn_continuation_keeps_the_mode() {
        let mut first_events: Vec<Value> = (100..110).map(tok_ev).collect();
        first_events.push(tok_ev(248046));
        first_events.push(done_ev("stop", 232_000, 11));
        let second_events = vec![tok_ev(248069), tok_ev(42), tok_ev(248046), done_ev("stop", 232_012, 3)];
        let backend = RecordingBackend::new(
            false,
            vec![ScriptedJob::new(first_events, None), ScriptedJob::new(second_events, None)],
        );
        let svc = yarn_service(backend.clone(), 232_000, 0, None);
        let resp =
            post_chat(svc, r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":32768,"enable_thinking":true}"#);
        assert!(resp.starts_with("HTTP/1.1 200"), "resp={resp}");
        let calls = backend.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        let (cont_ids, cont_req, cont_opts) = &calls[1];
        assert_eq!(cont_req.rope_mode.as_deref(), Some("yarn2"));
        let cap = match cont_opts.get("think_cap") {
            Some(Value::Int(n)) => *n,
            other => panic!("expected Int think_cap, got {other:?}"),
        };
        assert!(cont_ids.len() as i64 + cap - 1 < ROPE_NATIVE_POSITIONS);
    }
}

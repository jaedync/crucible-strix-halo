//! n > 1 from a real socket to the engine process: one prompt, fair streams, and no slot after the client leaves.
use super::*;
use crucible_chat::pyjson;
use std::collections::BTreeMap;

pub(super) const SLOTS: (&str, &str) = ("FAKE_SLOT_CONTEXTS", "128,128,128,128");

fn body(n: usize, max_tokens: i64, stream: bool) -> String {
    format!(
        r#"{{"model":"crucible","prompt":"hello","max_tokens":{max_tokens},"spec":0,"seed":5,"n":{n},"stream":{stream}{}}}"#,
        if stream { r#","stream_options":{"include_usage":true}"# } else { "" }
    )
}

fn head(port: u16, body: &str) -> String {
    format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

pub(super) struct Rig {
    _guard: EnvGuard,
    backend: Arc<BatchedEngineBackend>,
    pub(super) port: u16,
    server: Arc<Server>,
    thread: Option<JoinHandle<()>>,
}

impl Rig {
    pub(super) fn new(env: &[(&str, &str)]) -> Rig {
        let (guard, backend) = start_relay_backend(env);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().unwrap().port();
        let options = ServiceOptions { model: "crucible".into(), ..ServiceOptions::default() };
        let service = Service::new(backend.clone(), Arc::new(SimpleTokenizer), options, None, None, Arc::new(QuietLog));
        let server = Server::new(Arc::new(service));
        let serving = server.clone();
        let thread = Some(std::thread::spawn(move || serving.serve(listener)));
        Rig { _guard: guard, backend, port, server, thread }
    }

    fn send(&self, n: usize, max_tokens: i64, stream: bool) -> (u16, String) {
        http_request(self.port, &head(self.port, &body(n, max_tokens, stream)))
    }

    /// The seconds until no slot and no queue place is in use.
    fn idle_after(&self) -> f64 {
        let started = Instant::now();
        while self.backend.shared.request_load() != (0, 0) {
            assert!(started.elapsed() < Duration::from_secs(10), "{:?}", self.backend.shared.request_load());
            std::thread::sleep(Duration::from_millis(5));
        }
        started.elapsed().as_secs_f64()
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        let _ = self.backend.close();
        let _ = self.thread.take().map(JoinHandle::join);
    }
}

fn payload(raw: &str) -> &str {
    raw.split_once("\r\n\r\n").expect("a reply").1
}

/// The text of each choice by index, the finish count and the usage.
fn read(raw: &str, stream: bool) -> (BTreeMap<i64, String>, usize, Value) {
    let bodies: Vec<Value> = if stream {
        assert_eq!(raw.matches("data: [DONE]").count(), 1);
        let data = payload(raw).lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]");
        data.map(|l| pyjson::loads(l).unwrap()).collect()
    } else {
        vec![pyjson::loads(payload(raw)).unwrap()]
    };
    let (mut texts, mut ends, mut usage) = (BTreeMap::new(), 0, Value::Null);
    for body in &bodies {
        for choice in body.get("choices").and_then(Value::as_list).unwrap() {
            let Some(Value::Int(index)) = choice.get("index") else { panic!("{choice:?}") };
            let text: &mut String = texts.entry(*index).or_default();
            text.push_str(choice.get("text").and_then(Value::as_str).unwrap());
            ends += usize::from(choice.get("finish_reason").and_then(Value::as_str) == Some("length"));
        }
        if let Some(found) = body.get("usage").filter(|u| !u.is_null()) {
            usage = found.clone();
        }
    }
    (texts, ends, usage)
}

fn int(value: &Value, key: &str) -> i64 {
    match value.get(key) {
        Some(Value::Int(i)) => *i,
        other => panic!("{key}: {other:?}"),
    }
}

#[test]
fn choices_share_one_prompt_from_the_socket_to_the_engine() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // "": an engine without the capability.
    for fork in ["1", "cold", ""] {
        for (n, stream) in [(1usize, false), (2, false), (4, false), (1, true), (2, true), (4, true)] {
            let log = std::env::temp_dir().join(format!("e3-choices-{}", std::process::id()));
            let _ = std::fs::remove_file(&log);
            let path = log.to_string_lossy().into_owned();
            let rig = Rig::new(&[SLOTS, ("FAKE_FORK", fork), ("FAKE_COMMAND_LOG", &path)]);
            let (status, raw) = rig.send(n, 6, stream);
            assert_eq!(status, 200, "{raw}");
            let (texts, ends, usage) = read(&raw, stream);
            let expected = "t14 t15 t16 t17 t18 t19 ";
            assert_eq!((texts.len(), ends), (n, n));
            assert!(texts.values().all(|text| text == expected), "{texts:?}");
            assert_eq!((int(&usage, "prompt_tokens"), int(&usage, "completion_tokens")), (4, 6 * n as i64));
            rig.idle_after();
            drop(rig);
            let commands = std::fs::read_to_string(&log).unwrap();
            let opens = commands.lines().filter(|l| l.contains(r#""op":"open""#) || l.contains(r#""op": "open""#));
            assert_eq!(opens.count(), n);
            let forks = commands.matches("fork_from").count();
            assert_eq!(forks, if fork.is_empty() { 0 } else { n - 1 }, "{fork} {n}");
            let _ = std::fs::remove_file(&log);
        }
    }
}

/// Six clients want 16 streams of an engine with 4. Every one gets all its choices.
#[test]
fn concurrent_groups_end_on_a_saturated_engine() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for fork in ["1", "cold", ""] {
        let rig = Rig::new(&[SLOTS, ("FAKE_FORK", fork)]);
        std::thread::scope(|scope| {
            for (i, n) in [4usize, 3, 2, 4, 1, 2].into_iter().enumerate() {
                let rig = &rig;
                scope.spawn(move || {
                    let stream = i % 2 == 0;
                    let (status, raw) = rig.send(n, 12, stream);
                    assert_eq!(status, 200, "{raw}");
                    let (texts, ends, _) = read(&raw, stream);
                    assert_eq!((texts.len(), ends), (n, n));
                });
            }
        });
        rig.idle_after();
    }
}

#[test]
fn a_closed_socket_frees_the_slot_of_each_choice() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rig = Rig::new(&[SLOTS, ("FAKE_FORK", "1"), ("FAKE_DELAY", "0.05")]);
    for n in [1usize, 2, 4] {
        for stream in [false, true] {
            let mut socket = TcpStream::connect(("127.0.0.1", rig.port)).expect("connect");
            socket.write_all(head(rig.port, &body(n, 100, stream)).as_bytes()).expect("write");
            let started = Instant::now();
            while rig.backend.shared.request_load().0 != n {
                assert!(started.elapsed() < Duration::from_secs(5), "{:?}", rig.backend.shared.request_load());
                std::thread::sleep(Duration::from_millis(2));
            }
            drop(socket);
            // 100 tokens take 5 s or more. The poll of the client is 0.25 s.
            let seconds = rig.idle_after();
            assert!(seconds < 2.0, "n={n} stream={stream}: {seconds} s");
        }
    }
}

#[test]
fn n_above_the_streams_is_refused_before_the_engine() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rig = Rig::new(&[SLOTS]);
    let (status, raw) = rig.send(5, 4, false);
    assert_eq!(status, 400);
    assert!(raw.contains("[1,4]") && raw.contains("--streams 4"), "{raw}");
}

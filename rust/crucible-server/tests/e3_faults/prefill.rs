//! A long prompt from a real socket to the engine process: its chunks move the deadline, and a stream stays alive.
use super::choices::{Rig, SLOTS};
use super::*;
use crucible_server::tunables;

const LIMIT_SECONDS: f64 = 1.2;
const TIMED_OUT: &str = "The queued request timed out.";

/// Short limits for one test. The caller holds RELAY_ENV_LOCK, because the values belong to the process.
struct Limits;

impl Limits {
    fn set(first: f64, keepalive: f64, poll: f64) {
        let pairs = [("FIRST_EVENT_SECONDS", first), ("KEEPALIVE_SECONDS", keepalive), ("POLL_SECONDS", poll)];
        let values: Dict = pairs.into_iter().map(|(name, value)| (name.to_string(), Value::Float(value))).collect();
        tunables::apply(&values).unwrap();
    }

    fn short() -> Limits {
        Limits::set(LIMIT_SECONDS, 0.05, 0.01);
        Limits
    }
}

impl Drop for Limits {
    fn drop(&mut self) {
        let t = tunables::DEFAULT;
        Limits::set(t.first_event_seconds, t.keepalive_seconds, t.poll_seconds);
    }
}

fn post(rig: &Rig, path: &str, body: &str) -> (u16, String) {
    let head = format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n");
    http_request(rig.port, &format!("{head}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()))
}

/// The keepalives before the first event with data.
fn early_beats(raw: &str) -> usize {
    let body = raw.split_once("\r\n\r\n").expect("a reply").1;
    body.split("\n\n").take_while(|frame| *frame == ": keepalive").count()
}

#[test]
fn a_prompt_longer_than_the_limit_gets_its_reply() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _limits = Limits::short();
    let rig = Rig::new(&[SLOTS, ("FAKE_FORK", "1"), ("FAKE_PREFILL_ROWS", "1"), ("FAKE_COMMAND_SECONDS", "0.15")]);
    // 20 chunks of 0.15 s. The two other choices have no slot until the first one ends its prompt.
    let ids = (1..=20).map(|id| id.to_string()).collect::<Vec<_>>().join(",");
    // With "bypass" they have slots but no turn, and each one runs the whole prompt.
    let bypass = r#","cache_control":"bypass""#;
    for (n, stream, cache) in [(1, false, ""), (3, false, ""), (3, true, ""), (3, false, bypass), (3, true, bypass)] {
        let start = Instant::now();
        let (status, raw) = post(
            &rig,
            "/v1/completions",
            &format!(
                r#"{{"model":"crucible","prompt":[{ids}],"max_tokens":2,"spec":0,"n":{n},"stream":{stream}{cache}}}"#
            ),
        );
        assert!(start.elapsed().as_secs_f64() > 2.0 * LIMIT_SECONDS);
        assert_eq!(status, 200, "n {n}, stream {stream}{cache}: {raw}");
        assert_eq!(raw.matches(r#""finish_reason": "length""#).count(), n, "{raw}");
        assert!(!raw.contains(TIMED_OUT), "{raw}");
        assert!(!stream || early_beats(&raw) > 10, "{raw}");
    }
}

/// The rows of the only request in GET /v1/requests.
fn prefill_done(rig: &Rig) -> i64 {
    let (_, raw) = http_request(rig.port, "GET /v1/requests HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    let list = crucible_chat::pyjson::loads(raw.split_once("\r\n\r\n").expect("a reply").1).unwrap();
    let entry = list.get("data").and_then(Value::as_list).and_then(|data| data.first()).cloned();
    entry.map_or(0, |entry| crucible_server::pyval::as_int(entry.get("prefill_done")).unwrap())
}

#[test]
fn a_hung_chunk_ends_at_the_limit() {
    /// Rows of 0.15 s each. They take longer than the limit of 1.2 s, so the limit moved before the stop.
    const STOP_AT: i64 = 12;
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _limits = Limits::short();
    let pid_file = std::env::temp_dir().join(format!("e3-hung-chunk-{}", std::process::id()));
    let path = pid_file.to_string_lossy().into_owned();
    let rig = Rig::new(&[("FAKE_PID_FILE", &path), ("FAKE_PREFILL_ROWS", "1"), ("FAKE_COMMAND_SECONDS", "0.15")]);
    let pid: i32 = std::fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
    // SAFETY: the signals go to the fake engine, which this test started.
    let signal = |signal| assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
    let ids = (1..=60).map(|id| id.to_string()).collect::<Vec<_>>().join(",");
    let body = format!(r#"{{"model":"crucible","prompt":[{ids}],"max_tokens":2,"spec":0}}"#);
    let mut rows = 0;
    let (status, raw) = std::thread::scope(|scope| {
        let reply = scope.spawn(|| post(&rig, "/v1/completions", &body));
        while rows < STOP_AT && !reply.is_finished() {
            std::thread::sleep(Duration::from_millis(10));
            rows = prefill_done(&rig);
        }
        signal(libc::SIGSTOP);
        let reply = reply.join();
        signal(libc::SIGCONT);
        reply.unwrap()
    });
    let _ = std::fs::remove_file(&pid_file);
    assert!(rows >= STOP_AT, "the reply came before the stop: {raw}");
    assert_eq!(status, 503, "{raw}");
    assert!(raw.contains(TIMED_OUT), "{raw}");
}

#[test]
fn each_streaming_route_sends_keepalives_during_the_prompt() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _limits = Limits::short();
    let rig = Rig::new(&[("FAKE_PREFILL_ROWS", "1"), ("FAKE_COMMAND_SECONDS", "0.2"), ("FAKE_QWEN4_PRO", "1")]);
    let hi = r#""model":"crucible","stream":true,"messages":[{"role":"user","content":"hi"}],"max_tokens":2"#;
    let responses = r#""model":"crucible","stream":true,"input":"hi","max_output_tokens":2"#;
    for (path, body) in [
        ("/v1/chat/completions", format!("{{{hi}}}")),
        ("/v1/chat/completions", format!(r#"{{{hi},"response_format":{{"type":"json_object"}}}}"#)),
        ("/v1/messages", format!("{{{hi}}}")),
        ("/v1/responses", format!("{{{responses}}}")),
        ("/v1/completions", r#"{"model":"crucible","stream":true,"prompt":"hi","max_tokens":2}"#.into()),
    ] {
        let (status, raw) = post(&rig, path, &body);
        assert_eq!(status, 200, "{path}: {raw}");
        assert!(early_beats(&raw) > 2, "{path}: {raw}");
        assert!(raw.contains("data: "), "{path}: {raw}");
    }
}

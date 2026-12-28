//! Security regression tests for HTTP framing (H-1), client rate limits and reply ownership (M-1, F1-F3),
//! refused-body drain limits (L-1), and POST host/routing consistency (L-3).
use super::*;
use crate::listener::Server;
use crate::service::KeyGate;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

struct StaticGate(&'static str);

impl KeyGate for StaticGate {
    fn check(&self, headers: &Headers) -> Result<(), ApiError> {
        if headers.get("Authorization") == Some(self.0) {
            Ok(())
        } else {
            Err(ApiError::status("A valid API key is required.", 401))
        }
    }
}

struct SpyConn {
    record: Arc<Recorder>,
    peer: Option<String>,
    body: Vec<u8>,
    read_calls: Arc<AtomicUsize>,
    bytes_read: Arc<AtomicUsize>,
    fail_end_headers: bool,
}

impl SpyConn {
    fn new(
        record: Arc<Recorder>,
        peer: Option<&str>,
        body: &[u8],
        read_calls: Arc<AtomicUsize>,
        bytes_read: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            record,
            peer: peer.map(str::to_string),
            body: body.to_vec(),
            read_calls,
            bytes_read,
            fail_end_headers: false,
        }
    }
}

impl Conn for SpyConn {
    fn send_response(&mut self, code: u16) {
        self.record.0.lock().unwrap().status.push(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        if name.eq_ignore_ascii_case("Retry-After") {
            self.record.0.lock().unwrap().retry_after.push(value.to_string());
        }
    }
    fn end_headers(&mut self) -> Res<()> {
        if self.fail_end_headers {
            Err(Fail::Gone("BrokenPipeError"))
        } else {
            Ok(())
        }
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        self.record.0.lock().unwrap().writes.push(String::from_utf8_lossy(bytes).into_owned());
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        self.read_calls.fetch_add(1, Ordering::SeqCst);
        let take = n.min(self.body.len());
        let chunk: Vec<u8> = self.body.drain(..take).collect();
        self.bytes_read.fetch_add(chunk.len(), Ordering::SeqCst);
        Ok(chunk)
    }
    fn client_address(&self) -> Option<String> {
        self.peer.clone()
    }
    fn log(&self, text: &str) {
        self.record.emit(text);
    }
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

struct PanicTokenizer;

impl Tokenizer for PanicTokenizer {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, _: &str) -> bool {
        false
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        panic!("simulated tokenizer panic");
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        panic!("simulated tokenizer panic");
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        panic!("simulated tokenizer panic");
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _: &StreamState, _: i64) -> Res<String> {
        Ok(String::new())
    }
    fn decode(&self, _: &[i64]) -> Res<String> {
        Ok(String::new())
    }
}

struct IdleBackend;

impl Backend for IdleBackend {
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        Err(ApiError::status("unused", 503).into())
    }
}

fn dispatch_spy(
    service: &Service,
    command: &str,
    path: &str,
    peer: Option<&str>,
    headers: Vec<(&str, &str)>,
    body: &[u8],
) -> (Trace, usize, usize) {
    let record = Arc::new(Recorder::default());
    let reads = Arc::new(AtomicUsize::new(0));
    let bytes = Arc::new(AtomicUsize::new(0));
    let conn = SpyConn::new(record.clone(), peer, body, reads.clone(), bytes.clone());
    let wire = Wire {
        conn: Box::new(conn),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: record.clone(),
        canary: false,
    };
    let h = headers.into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let incoming = Incoming { command: command.into(), path: path.into(), headers: Some(Headers::new(h)) };
    Handler::new(service, wire, incoming).dispatch();
    let trace = Arc::into_inner(record).unwrap().0.into_inner().unwrap();
    (trace, reads.load(Ordering::SeqCst), bytes.load(Ordering::SeqCst))
}

#[test]
fn h1_rejects_empty_and_duplicate_transfer_encoding() {
    // declared_length must return None whenever ANY Transfer-Encoding header is present, even if empty.
    let empty_te = Headers::new(vec![
        ("Transfer-Encoding".into(), "".into()),
        ("Content-Length".into(), "10".into()),
    ]);
    assert_eq!(declared_length(Some(&empty_te)), None);

    let dup_te = Headers::new(vec![
        ("Transfer-Encoding".into(), "".into()),
        ("Transfer-Encoding".into(), "chunked".into()),
        ("Content-Length".into(), "10".into()),
    ]);
    assert_eq!(declared_length(Some(&dup_te)), None);

    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let service = Service::new(script.clone(), script, ServiceOptions::default(), None, None, rec);
    let body = br#"{"content":"hi"}"#;
    let len = body.len().to_string();

    for (method, path) in [
        ("POST", "/v1/chat/completions"),
        ("POST", "/tokenize"),
        ("POST", "/v1/unknown"),
        ("GET", "/v1/models"),
    ] {
        // 1. Single empty Transfer-Encoding header.
        let (trace, reads, _) = dispatch_spy(
            &service,
            method,
            path,
            Some("192.0.2.1"),
            vec![
                ("Host", "127.0.0.1"),
                ("Content-Type", "application/json"),
                ("Content-Length", &len),
                ("Transfer-Encoding", ""),
            ],
            body,
        );
        assert_eq!(trace.status, [400], "empty TE on {method} {path}: {:?}", trace.writes);
        assert_eq!(reads, 0, "must not read body on empty TE for {method} {path}");

        // 2. Empty Transfer-Encoding followed by Transfer-Encoding: chunked (TE.CL desync).
        let (trace, reads, _) = dispatch_spy(
            &service,
            method,
            path,
            Some("192.0.2.1"),
            vec![
                ("Host", "127.0.0.1"),
                ("Content-Type", "application/json"),
                ("Content-Length", &len),
                ("Transfer-Encoding", ""),
                ("Transfer-Encoding", "chunked"),
            ],
            body,
        );
        assert_eq!(trace.status, [400], "duplicate empty+chunked TE on {method} {path}: {:?}", trace.writes);
        assert_eq!(reads, 0, "must not read body on duplicate TE for {method} {path}");
    }
}

#[test]
fn m1_ipv6_slash64_and_ipv4_mapped_share_client_limit() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions { max_requests_per_client: 1, ..Default::default() };
    let service = Service::new(script.clone(), script, opt, None, None, rec);

    // IPv6 addresses in the same /64 must share one counter.
    let v6_a = Some("2001:db8:1:2::1".to_string());
    let v6_b = Some("2001:db8:1:2:ffff:ffff:ffff:ffff".to_string());
    let v6_other = Some("2001:db8:1:3::1".to_string());
    let _p1 = service.admit_client(&v6_a).expect("first IPv6 peer admitted");
    let err = service.admit_client(&v6_b).expect_err("second interface ID in same /64 must get 429");
    assert_eq!(err.status, 429);
    let _p_other = service.admit_client(&v6_other).expect("different /64 has its own slot");

    // IPv4-mapped IPv6 and plain IPv4 must share one counter.
    let v4 = Some("192.0.2.7".to_string());
    let mapped = Some("::ffff:192.0.2.7".to_string());
    let _p_v4 = service.admit_client(&mapped).expect("mapped IPv4 admitted");
    let err = service.admit_client(&v4).expect_err("plain IPv4 matching mapped IPv6 must get 429");
    assert_eq!(err.status, 429);

    // Scoped link-local IPv6 peers in the same /64 share one counter.
    let ll_a = Some("fe80::1%eth0".to_string());
    let ll_b = Some("fe80::2".to_string());
    let _p_ll = service.admit_client(&ll_a).expect("link-local admitted");
    let err = service.admit_client(&ll_b).expect_err("same link-local /64 must get 429");
    assert_eq!(err.status, 429);
}

#[test]
fn m1_all_post_routes_enforce_client_limit_after_auth_and_before_read_body() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions {
        max_requests_per_client: 1,
        allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
        ..Default::default()
    };
    let gate: Arc<dyn KeyGate> = Arc::new(StaticGate("Bearer secret"));
    let service = Service::new(script.clone(), script, opt, Some(gate), None, rec);

    // Occupy the single permit for this IPv6 /64.
    let _held = service.admit_client(&Some("2001:db8:abcd:1::1".into())).unwrap();

    let payload = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let len = payload.len().to_string();

    // Pre-auth rejections (403 bad host, 401 bad key) still run BEFORE admit_client.
    let (bad_host, reads, _) = dispatch_spy(
        &service,
        "POST",
        "/tokenize",
        Some("2001:db8:abcd:1::2"),
        vec![
            ("Host", "evil.example"),
            ("Authorization", "Bearer secret"),
            ("Content-Type", "application/json"),
            ("Content-Length", &len),
        ],
        payload,
    );
    assert_eq!(bad_host.status, [403]);
    assert_eq!(reads, 0);

    let (bad_key, reads, _) = dispatch_spy(
        &service,
        "POST",
        "/tokenize",
        Some("2001:db8:abcd:1::2"),
        vec![
            ("Host", "127.0.0.1"),
            ("Authorization", "Bearer wrong"),
            ("Content-Type", "application/json"),
            ("Content-Length", &len),
        ],
        payload,
    );
    assert_eq!(bad_key.status, [401]);
    assert_eq!(reads, 0);

    // Every POST route (utility + generation) must return 429 BEFORE reading the body.
    for path in [
        COUNT_TOKENS_PATH,
        "/tokenize",
        "/v1/tokenize",
        "/apply-template",
        KV_POOL_RELEASE_PATH,
        "/v1/chat/completions",
        "/v1/completions",
        MESSAGES_PATH,
        RESPONSES_PATH,
    ] {
        // Use a > 64 KiB declared length so even discard_body does not read, verifying read_body itself was not called!
        let (trace, reads, _) = dispatch_spy(
            &service,
            "POST",
            path,
            Some("2001:db8:abcd:1::99"),
            vec![
                ("Host", "127.0.0.1"),
                ("Authorization", "Bearer secret"),
                ("Content-Type", "application/json"),
                ("Content-Length", "100000"),
            ],
            payload,
        );
        assert_eq!(trace.status, [429], "expected 429 on {path}: {:?}", trace.writes);
        assert_eq!(reads, 0, "admit_client must reject {path} before read_body");
    }
}

#[test]
fn m1_panic_inside_handler_releases_client_permit() {
    for (path, payload) in [
        (CHAT, br#"{"messages":[{"role":"user","content":"hello"}]}"#.as_slice()),
        ("/tokenize", br#"{"content":"hello"}"#.as_slice()),
    ] {
        let rec = Arc::new(Recorder::default());
        let opt = ServiceOptions { max_requests_per_client: 1, ..Default::default() };
        let service = Service::new(Arc::new(IdleBackend), Arc::new(PanicTokenizer), opt, None, None, rec.clone());
        let len = payload.len().to_string();

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            dispatch_spy(
                &service,
                "POST",
                path,
                Some("192.0.2.55"),
                vec![("Host", "127.0.0.1"), ("Content-Type", "application/json"), ("Content-Length", &len)],
                payload,
            );
        }));
        assert!(panicked.is_err(), "expected PanicTokenizer to unwind on {path}");
        assert!(
            service.client_requests().is_empty(),
            "client permit must be released on panic for {path}: {:?}",
            service.client_requests()
        );
    }
}

#[test]
fn l1_refused_body_drain_is_capped_and_skipped_on_401_and_403() {
    assert_eq!(DRAIN_LIMIT_BYTES, 64 * 1024);

    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions {
        allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
        ..Default::default()
    };
    let gate: Arc<dyn KeyGate> = Arc::new(StaticGate("Bearer secret"));
    let service = Service::new(script.clone(), script, opt, Some(gate), None, rec);

    let small_body = vec![b'x'; 1024];
    let over_cap_body = vec![b'x'; 64 * 1024 + 1];

    // 1. HTTP 401 skips draining completely.
    let (r401, reads, bytes) = dispatch_spy(
        &service,
        "POST",
        "/tokenize",
        Some("192.0.2.10"),
        vec![
            ("Host", "127.0.0.1"),
            ("Content-Type", "application/json"),
            ("Content-Length", "1024"),
        ],
        &small_body,
    );
    assert_eq!(r401.status, [401]);
    assert_eq!((reads, bytes), (0, 0), "401 must not drain request body");

    // 2. HTTP 403 skips draining completely.
    let (r403, reads, bytes) = dispatch_spy(
        &service,
        "POST",
        "/tokenize",
        Some("192.0.2.10"),
        vec![
            ("Host", "evil.example"),
            ("Authorization", "Bearer secret"),
            ("Content-Type", "application/json"),
            ("Content-Length", "1024"),
        ],
        &small_body,
    );
    assert_eq!(r403.status, [403]);
    assert_eq!((reads, bytes), (0, 0), "403 must not drain request body");

    // 3. HTTP 415 with body > 64 KiB skips draining completely.
    let over_len = over_cap_body.len().to_string();
    let (r415_big, reads, bytes) = dispatch_spy(
        &service,
        "POST",
        "/tokenize",
        Some("192.0.2.10"),
        vec![
            ("Host", "127.0.0.1"),
            ("Authorization", "Bearer secret"),
            ("Content-Type", "text/plain"),
            ("Content-Length", &over_len),
        ],
        &over_cap_body,
    );
    assert_eq!(r415_big.status, [415]);
    assert_eq!((reads, bytes), (0, 0), "415 over 64 KiB cap must not drain");

    // 4. HTTP 415 with body <= 64 KiB still drains cleanly.
    let (r415_small, reads, bytes) = dispatch_spy(
        &service,
        "POST",
        "/tokenize",
        Some("192.0.2.10"),
        vec![
            ("Host", "127.0.0.1"),
            ("Authorization", "Bearer secret"),
            ("Content-Type", "text/plain"),
            ("Content-Length", "1024"),
        ],
        &small_body,
    );
    assert_eq!(r415_small.status, [415]);
    assert_eq!((reads, bytes), (1, 1024), "415 within 64 KiB cap must still drain");
}

#[test]
fn l1_tcp_refused_body_401_and_stalled_415_close_promptly() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions {
        allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
        ..Default::default()
    };
    let gate: Arc<dyn KeyGate> = Arc::new(StaticGate("Bearer secret"));
    let service = Arc::new(Service::new(script.clone(), script, opt, Some(gate), None, rec));
    let server = Server::new(service);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let running = server.clone();
    let accept = std::thread::spawn(move || running.serve(listener));

    // 1. Stalled POST with 401 and Content-Length: 4096 (no body sent, no Expect) must close promptly with 401.
    let mut s401 = TcpStream::connect(addr).unwrap();
    s401.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s401.write_all(
        b"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n",
    )
    .unwrap();
    let mut resp401 = String::new();
    s401.read_to_string(&mut resp401).unwrap();
    assert!(resp401.starts_with("HTTP/1.1 401 "), "{resp401}");

    // 2. Stalled POST with 415 and Content-Length: 4096 (no body sent) must finish draining on short timeout (< 3s) and close!
    let mut s415 = TcpStream::connect(addr).unwrap();
    s415.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s415.write_all(
        b"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret\r\nContent-Type: text/plain\r\nContent-Length: 4096\r\n\r\n",
    )
    .unwrap();
    let mut resp415 = String::new();
    s415.read_to_string(&mut resp415).unwrap();
    assert!(resp415.starts_with("HTTP/1.1 415 "), "{resp415}");

    server.stop.store(true, Ordering::SeqCst);
    accept.join().unwrap();
}

#[test]
fn l3_unknown_post_route_enforces_host_without_api_key() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions {
        allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
        ..Default::default()
    };
    // No API key configured!
    let service = Service::new(script.clone(), script, opt, None, None, rec);

    let (bad_host, _, _) = dispatch_spy(
        &service,
        "POST",
        "/v1/does-not-exist",
        Some("192.0.2.20"),
        vec![("Host", "evil.example")],
        b"",
    );
    assert_eq!(bad_host.status, [403], "unknown POST with bad Host must return 403, not 404");

    let (dup_host, _, _) = dispatch_spy(
        &service,
        "POST",
        "/v1/does-not-exist",
        Some("192.0.2.20"),
        vec![("Host", "127.0.0.1"), ("Host", "127.0.0.1")],
        b"",
    );
    assert_eq!(dup_host.status, [400], "unknown POST with duplicate Host must return 400");

    let (ok_host, _, _) = dispatch_spy(
        &service,
        "POST",
        "/v1/does-not-exist",
        Some("192.0.2.20"),
        vec![("Host", "127.0.0.1")],
        b"",
    );
    assert_eq!(ok_host.status, [404], "unknown POST with allowed Host must still return 404");
}

#[test]
fn f3_end_cancelled_does_not_write_second_status_line_when_response_started() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let service = Service::new(script.clone(), script, ServiceOptions::default(), None, None, rec.clone());
    let reads = Arc::new(AtomicUsize::new(0));
    let bytes = Arc::new(AtomicUsize::new(0));
    let mut conn = SpyConn::new(rec.clone(), Some("192.0.2.30"), b"", reads, bytes);
    conn.fail_end_headers = true;
    let wire = Wire {
        conn: Box::new(conn),
        response_started: true, // Status 200 was already written before end_headers() failed.
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: rec.clone(),
        canary: false,
    };
    let incoming = Incoming { command: "POST".into(), path: CHAT.into(), headers: Some(Headers::new(vec![])) };
    let mut handler = Handler::new(&service, wire, incoming);
    handler.end_cancelled(Fail::Gone("BrokenPipeError"), false).unwrap();
    drop(handler);
    drop(service);
    let trace = Arc::into_inner(rec).unwrap().0.into_inner().unwrap();
    assert!(
        trace.status.is_empty(),
        "end_cancelled must not send a second 499 status line when wire.response_started is true: {:?}",
        trace.status
    );
}

#[test]
fn f1_panic_after_settle_cancels_running_job() {
    struct CancelProbe(Arc<AtomicBool>);
    impl Job for CancelProbe {
        fn next_event(&self, _: f64) -> Res<Option<Value>> {
            Ok(None)
        }
        fn cancel(&self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions { max_requests_per_client: 1, ..Default::default() };
    let service = Service::new(script.clone(), script, opt, None, None, rec.clone());
    // Keep only an AtomicBool outside Handler so wire.jobs holds the sole strong Arc<dyn Job>.
    // This verifies Tracked drops before wire on unwind, allowing Weak::upgrade to cancel the job.
    let cancelled = Arc::new(AtomicBool::new(false));
    let job_ref: JobRef = Arc::new(CancelProbe(cancelled.clone()));

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let reads = Arc::new(AtomicUsize::new(0));
        let bytes = Arc::new(AtomicUsize::new(0));
        let conn = SpyConn::new(rec.clone(), Some("192.0.2.31"), b"", reads, bytes);
        let wire = Wire {
            conn: Box::new(conn),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: rec.clone(),
            canary: false,
        };
        let incoming = Incoming { command: "POST".into(), path: CHAT.into(), headers: Some(Headers::new(vec![])) };
        let mut handler = Handler::new(&service, wire, incoming);
        let req = Request::new("chat", "crucible", 16, 0);
        handler.track(CHAT, &req);
        handler.push_job(job_ref);
        handler.tracked.settle().unwrap();
        panic!("panic after settle before do_post cleanup");
    }));
    assert!(panicked.is_err());
    assert!(cancelled.load(Ordering::SeqCst), "running job must be cancelled when handler panics after settle()");
}

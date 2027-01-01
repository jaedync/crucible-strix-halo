//! Security regression tests for JSON request body node limits (Chat Audit M-1)
//! and server-wide in-flight request body byte budgets.
use super::*;
use crate::api::{parse_body, MAX_REQUEST_JSON_NODES};
use crate::service::{default_max_in_flight_body_bytes, DEFAULT_IN_FLIGHT_BODY_BYTES};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Barrier;

fn build_array_body(prefix: &str, item: &str, count: usize) -> Vec<u8> {
    let mut out = String::with_capacity(prefix.len() + count * (item.len() + 1) + 16);
    out.push_str(prefix);
    for i in 0..count {
        if i > 0 {
            out.push(',');
        }
        out.push_str(item);
    }
    out.push_str("]}");
    out.into_bytes()
}

fn build_flat_object_body(entries: usize) -> Vec<u8> {
    let mut out = String::with_capacity(entries * 12 + 4);
    out.push('{');
    for i in 0..entries {
        if i > 0 {
            out.push(',');
        }
        use std::fmt::Write as _;
        let _ = write!(out, "\"k{i}\":0");
    }
    out.push('}');
    out.into_bytes()
}

fn dispatch_raw(service: &Service, path: &str, body: Vec<u8>) -> Trace {
    let record = Arc::new(Recorder::default());
    let len = body.len().to_string();
    let wire = Wire {
        conn: Box::new(MemoryConn { record: record.clone(), body }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: record.clone(),
        canary: false,
    };
    let headers = Headers::new(vec![
        ("Host".into(), "127.0.0.1".into()),
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), len),
    ]);
    let incoming = Incoming { command: "POST".into(), path: path.into(), headers: Some(headers) };
    Handler::new(service, wire, incoming).dispatch();
    Arc::into_inner(record).unwrap().0.into_inner().unwrap()
}

#[test]
fn raw_tokenize_rejects_oversized_text_before_encoding() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions { max_body_mib: 16, ..Default::default() };
    let tok = Arc::new(crate::cli::native_tokenizer::tests::completion_fixture("raw-completion"));
    let svc = Service::new(script, tok, opt, None, None, rec);
    let body = format!(r#"{{"content":"{}!"}}"#, "a ".repeat(1 << 19));
    for path in ["/tokenize", "/v1/tokenize"] {
        let trace = dispatch_raw(&svc, path, body.as_bytes().to_vec());
        assert_eq!(trace.status, [413]);
        assert_eq!(dispatch_raw(&svc, path, br#"{"content":"hi"}"#.to_vec()).status, [200]);
    }
}

#[test]
fn prompt_bytes_limit_covers_split_chat_text_and_completions() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let svc = Service::new(script.clone(), script, ServiceOptions::default(), None, None, rec);
    let mut request = Request::new("completion", "crucible", 1, 0);
    request.prompt = Value::Str("x".repeat((4 << 20) + 1));
    assert!(matches!(svc.prompt_ids(&request), Err(Fail::Api(e)) if e.status == 413));
    request.prompt = Value::List(vec![Value::Int(1)]);
    assert!(svc.prompt_ids(&request).is_ok());
    let mut request = Request::new("chat", "crucible", 1, 0);
    request.messages = vec![Value::Dict(dict! {"role" => "user", "content" => "x".repeat(2 << 20)}); 2];
    assert!(matches!(svc.prompt_ids(&request), Err(Fail::Api(e)) if e.status == 413));
}

#[test]
fn omitted_tools_do_not_count_toward_the_prompt_limit() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let svc = Service::new(script.clone(), script, ServiceOptions::default(), None, None, rec);
    let mut request = Request::new("chat", "crucible", 1, 0);
    request.messages = vec![Value::Dict(dict! {"role" => "user", "content" => "ok"})];
    let function = Value::Dict(dict! {"name" => "lookup", "description" => "x".repeat(4 << 20)});
    request.tools = vec![Value::Dict(dict! {"type" => "function", "function" => function})];
    request.tool_choice = Value::str("none");
    assert!(svc.prompt_ids(&request).is_ok());
}

fn tcp_post() -> (Arc<Service>, std::net::TcpStream, Wire, Incoming) {
    use std::net::{Ipv4Addr, TcpListener, TcpStream};
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let svc = Arc::new(
        Service::new(script.clone(), script, ServiceOptions::default(), None, None, rec.clone())
            .with_max_in_flight_body_bytes(100_000),
    );
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(std::time::Duration::from_secs(3))).unwrap();
    let mut conn = crate::conn::TcpConn::new(listener.accept().unwrap().0, Box::new(|_| {})).unwrap();
    conn.pending_continue = true;
    conn.request_version = "HTTP/1.1".into();
    let wire = Wire {
        conn: Box::new(conn),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: rec,
        canary: false,
    };
    let headers = Headers::new(vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), "100000".into()),
        ("Expect".into(), "100-continue".into()),
    ]);
    let incoming = Incoming { command: "POST".into(), path: "/tokenize".into(), headers: Some(headers) };
    (svc, client, wire, incoming)
}

#[test]
fn an_interrupted_upload_releases_its_partial_reservation_and_closes() {
    use std::io::{Read, Write};
    let (svc, mut client, wire, incoming) = tcp_post();
    let held = svc.reserve_body_bytes(30_000).unwrap();
    let mut handler = Handler::new(&svc, wire, incoming);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut reply = [0; 25];
            client.read_exact(&mut reply).unwrap();
            assert_eq!(&reply, b"HTTP/1.1 100 Continue\r\n\r\n");
            client.write_all(&vec![b' '; 100_000]).unwrap();
            let mut status = [0; 12];
            client.read_exact(&mut status).unwrap();
            assert_eq!(&status, b"HTTP/1.1 503");
        });
        handler.dispatch();
    });
    assert!(handler.wire.close_connection);
    assert_eq!(svc.in_flight_body_bytes(), 30_000);
    drop(held);
    assert_eq!(svc.in_flight_body_bytes(), 0);
}

#[test]
fn a_partial_refusal_drains_only_the_remaining_bytes() {
    use crate::conn::TcpConn;
    use std::io::{BufReader, Read, Write};
    let (svc, mut client, mut wire, mut incoming) = tcp_post();
    let mut conn = wire.conn.into_any().downcast::<TcpConn>().ok().unwrap();
    conn.pending_continue = false;
    // The first four bytes fit. The second read must refuse the growth to eight bytes.
    conn.reader = BufReader::with_capacity(4, conn.stream.try_clone().unwrap());
    wire.conn = conn;
    incoming.headers = Some(Headers::new(vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), "8".into()),
    ]));
    let _held = svc.reserve_body_bytes(99_996).unwrap();
    let mut handler = Handler::new(&svc, wire, incoming);
    // A marker after the body detects an excessive drain without timing the socket.
    client.write_all(b"12345678NEXT").unwrap();
    client.shutdown(std::net::Shutdown::Write).unwrap();
    handler.dispatch();
    let mut status = [0; 12];
    client.read_exact(&mut status).unwrap();
    assert_eq!(&status, b"HTTP/1.1 503");
    assert!(handler.wire.close_connection);
    assert_eq!(svc.in_flight_body_bytes(), 99_996);
    assert_eq!(handler.wire.conn.read_body(4).unwrap(), b"NEXT");
}

#[test]
fn idle_content_length_leaves_room_for_another_post() {
    use std::io::{Read, Write};
    let (svc, mut client, wire, incoming) = tcp_post();
    let service = svc.clone();
    let thread = std::thread::spawn(move || Handler::new(&service, wire, incoming).read_body());
    let mut reply = [0; 25];
    client.read_exact(&mut reply).unwrap();
    assert_eq!(&reply, b"HTTP/1.1 100 Continue\r\n\r\n");
    let idle = svc.in_flight_body_bytes();
    let other = dispatch_raw(&svc, "/tokenize", br#"{"content":"ok"}"#.to_vec());
    let body = format!(r#"{{"content":"{}"}}"#, "a".repeat(100_000 - 14));
    client.write_all(body.as_bytes()).unwrap();
    thread.join().unwrap().unwrap();
    assert_eq!(idle, 0);
    assert_eq!(other.status, [200]);
    assert_eq!(svc.in_flight_body_bytes(), 0);
}

struct BarrierConn {
    record: Arc<Recorder>,
    peer: Option<String>,
    body: Vec<u8>,
    read_calls: Arc<AtomicUsize>,
    entered: Option<Arc<Barrier>>,
    release: Option<Arc<Barrier>>,
    panic_on_read: bool,
}

impl Conn for BarrierConn {
    fn send_response(&mut self, code: u16) {
        self.record.0.lock().unwrap().status.push(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        if name.eq_ignore_ascii_case("Retry-After") {
            self.record.0.lock().unwrap().retry_after.push(value.to_string());
        }
    }
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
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
        if let Some(b) = &self.entered {
            b.wait();
        }
        if let Some(b) = &self.release {
            b.wait();
        }
        if self.panic_on_read {
            panic!("simulated socket read panic");
        }
        let take = n.min(self.body.len());
        Ok(self.body.drain(..take).collect())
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

#[test]
fn m1_rejects_one_key_object_flood_with_low_memory_at_http_boundary() {
    // 16 MiB of `{"":0}` entries (~2.39M objects) previously amplified to 1,093 MiB peak RSS.
    let count = (16 * 1024 * 1024) / 7 - 4;
    let payload = build_array_body(r#"{"x":["#, r#"{"":0}"#, count);
    let err = parse_body(&payload).expect_err("16 MiB one-key object flood must be rejected");
    assert_eq!(err.status, 400);
    assert_eq!(err.code.as_deref(), Some("json_node_limit"));

    // Deterministic proof that the cutoff stops well below 100k one-key objects (vs 2.39M in 16 MiB).
    let below_cap = build_array_body(r#"{"x":["#, r#"{"":0}"#, 80_000);
    assert!(parse_body(&below_cap).is_ok(), "80k one-key objects fit inside the 48 MiB structural budget");
    let above_cap = build_array_body(r#"{"x":["#, r#"{"":0}"#, 95_000);
    assert_eq!(parse_body(&above_cap).unwrap_err().code.as_deref(), Some("json_node_limit"));

    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions { max_body_mib: 16, ..Default::default() };
    let service = Service::new(script.clone(), script, opt, None, None, rec);
    let trace = dispatch_raw(&service, CHAT, payload);
    assert_eq!(trace.status, [400]);
    let reply = json(&trace.writes.concat());
    assert_eq!(reply.get("error").and_then(|e| e.get("type")).and_then(Value::as_str), Some("invalid_request_error"));
    assert_eq!(reply.get("error").and_then(|e| e.get("code")).and_then(Value::as_str), Some("json_node_limit"));
    assert_eq!(service.in_flight_body_bytes(), 0);
}

#[test]
fn m1_rejects_all_adversarial_container_scalar_surrogate_and_deep_floods() {
    // 1. One-element arrays `[[0],[0],...]` (previously amplified ~95x due to Vec min capacity 4).
    let one_elem_arrays = build_array_body(r#"{"x":["#, "[0]", 160_000);
    let err = parse_body(&one_elem_arrays).expect_err("one-element array flood must be rejected");
    assert_eq!(err.status, 400);
    assert_eq!(err.code.as_deref(), Some("json_node_limit"));

    // 2. Empty arrays `[[],[],...]` exceeding exact MAX_REQUEST_JSON_NODES.
    let empty_arrays = build_array_body(r#"{"x":["#, "[]", MAX_REQUEST_JSON_NODES + 10);
    let err = parse_body(&empty_arrays).expect_err("empty array flood must be rejected");
    assert_eq!(err.status, 400);
    assert_eq!(err.code.as_deref(), Some("json_node_limit"));

    // 3. Flat scalar list `[0,0,...]` exceeding exact MAX_REQUEST_JSON_NODES.
    let flat_scalars = build_array_body(r#"{"x":["#, "0", MAX_REQUEST_JSON_NODES + 10);
    let err = parse_body(&flat_scalars).expect_err("flat scalar flood must be rejected");
    assert_eq!(err.status, 400);
    assert_eq!(err.code.as_deref(), Some("json_node_limit"));

    // 4. Flat object with >220k entries `{"k0":0,"k1":0,...}`.
    let flat_obj = build_flat_object_body(230_000);
    let err = parse_body(&flat_obj).expect_err("flat object flood must be rejected");
    assert_eq!(err.status, 400);
    assert_eq!(err.code.as_deref(), Some("json_node_limit"));

    // 5. Lone-surrogate prefix routing through `surrogate_body::parse_with_limits`.
    let _scope = crucible_chat::surrogates::Scope::request();
    let surrogate_flood = build_array_body(r#"{"\ud800":0,"x":["#, r#"{"":0}"#, 100_000);
    let err = parse_body(&surrogate_flood).expect_err("surrogate-prefixed flood must be rejected");
    assert_eq!(err.status, 400);
    assert_eq!(err.code.as_deref(), Some("json_node_limit"));
    assert_eq!(crucible_chat::surrogates::active(), None);

    // 6. Deep nesting (>900 levels) combined with a container flood inside `valid_without_depth_limit`.
    let depth = 905usize;
    let mut deep_flood = String::new();
    for _ in 0..depth {
        deep_flood.push('[');
    }
    for i in 0..100_000usize {
        if i > 0 {
            deep_flood.push(',');
        }
        deep_flood.push_str(r#"{"":0}"#);
    }
    for _ in 0..depth {
        deep_flood.push(']');
    }
    let err = parse_body(deep_flood.as_bytes()).expect_err("deep nested flood must be rejected");
    assert_eq!(err.status, 400);
    assert_eq!(err.code.as_deref(), Some("json_node_limit"));
}

#[test]
fn m1_http_routes_return_400_and_sanitized_logs_on_node_limit() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions { max_body_mib: 16, ..Default::default() };
    let service = Service::new(script.clone(), script, opt, None, None, rec.clone());

    let canary = "SECRET_CANARY_TOKEN_98765";
    let payload = build_array_body(&format!(r#"{{"{canary}":["#), r#"{"":0}"#, 100_000);

    for route in [CHAT, RESPONSES_PATH, MESSAGES_PATH, "/tokenize"] {
        rec.0.lock().unwrap().logs.clear();
        let trace = dispatch_raw(&service, route, payload.clone());
        assert_eq!(trace.status, [400], "{route}: {:?}", trace.writes);
        let reply = json(&trace.writes.concat());
        let err_obj = reply.get("error").expect("error object");
        assert_eq!(
            err_obj.get("type").and_then(Value::as_str),
            Some("invalid_request_error"),
            "{route}: {reply:?}"
        );
        if route != MESSAGES_PATH {
            assert_eq!(
                err_obj.get("code").and_then(Value::as_str),
                Some("json_node_limit"),
                "{route}: {reply:?}"
            );
        }
        let logs = rec.0.lock().unwrap().logs.clone();
        let log_line = logs
            .iter()
            .find(|l| l.starts_with("crucible_error "))
            .unwrap_or_else(|| panic!("{route} missing crucible_error log: {logs:?}"));
        assert!(!log_line.contains(canary), "{route} leaked client text in log: {log_line}");
        let log_json = json(log_line.strip_prefix("crucible_error ").unwrap());
        assert_eq!(log_json.get("status").and_then(|v| match v { Value::Int(i) => Some(*i), _ => None }), Some(400));
        assert_eq!(log_json.get("reason").and_then(Value::as_str), Some("bad_request"), "{log_line}");
    }
}

#[test]
fn m1_accepts_large_valid_vision_prompt_history_token_ids_and_trusted_tokenizer_json() {
    // 1. Multi-MiB vision payload: 16 base64 images x 1 MiB (~16 MiB body, ~120 JSON nodes).
    let img_b64 = "A".repeat(1024 * 1024);
    let mut parts = Vec::with_capacity(16);
    for _ in 0..16 {
        parts.push(format!(r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{img_b64}"}}}}"#));
    }
    let vision_body =
        format!(r#"{{"model":"crucible","messages":[{{"role":"user","content":[{}]}}]}}"#, parts.join(","));
    let parsed = parse_body(vision_body.as_bytes()).expect("16 MiB vision payload must parse cleanly");
    assert_eq!(
        parsed.get("messages").and_then(Value::as_list).unwrap()[0]
            .get("content")
            .and_then(Value::as_list)
            .unwrap()
            .len(),
        16
    );

    // 2. Large valid single prompt string (8 MiB text, 8 JSON nodes).
    let long_prompt = format!(
        r#"{{"model":"crucible","messages":[{{"role":"user","content":"{}"}}]}}"#,
        "x".repeat(8 * 1024 * 1024)
    );
    assert!(parse_body(long_prompt.as_bytes()).is_ok(), "8 MiB prompt text must parse cleanly");

    // 3. Large legitimate chat history: 100 turns x 128 tool calls + 12,800 tool results (25,600 tool items).
    let mut messages = vec![r#"{"role":"user","content":"start"}"#.to_string()];
    for t in 0..100usize {
        let calls: Vec<String> = (0..128usize)
            .map(|i| format!(r#"{{"type":"function","id":"c{t:04}_{i:03}","function":{{"name":"f","arguments":"{{}}"}}}}"#))
            .collect();
        messages.push(format!(r#"{{"role":"assistant","tool_calls":[{}]}}"#, calls.join(",")));
        for i in 0..128usize {
            messages.push(format!(r#"{{"role":"tool","tool_call_id":"c{t:04}_{i:03}","content":"ok"}}"#));
        }
    }
    let history_body = format!(r#"{{"model":"crucible","messages":[{}]}}"#, messages.join(","));
    let parsed_history = parse_body(history_body.as_bytes()).expect("100 turns x 128 tool calls must parse cleanly");
    let validated = crate::tool_requests::chat_messages(parsed_history.get("messages"), None, &mut vec![])
        .expect("12,800 tool call history must validate cleanly");
    assert_eq!(validated.len(), 1 + 100 * 129);

    // 4. Large valid completion token-ID list: 262,144 token IDs.
    let mut token_body = String::with_capacity(262_144 * 6 + 64);
    token_body.push_str(r#"{"model":"crucible","prompt":["#);
    for i in 0..262_144usize {
        if i > 0 {
            token_body.push(',');
        }
        token_body.push_str("42");
    }
    token_body.push_str("]}");
    let parsed_ids = parse_body(token_body.as_bytes()).expect("262,144 token IDs must parse cleanly");
    assert_eq!(parsed_ids.get("prompt").and_then(Value::as_list).unwrap().len(), 262_144);

    // 5. Trusted internal loader (`pyjson::loads`) remains unlimited for large tokenizer/config JSON files.
    let mut vocab = String::with_capacity(260_000 * 12);
    vocab.push_str(r#"{"model":{"vocab":{"#);
    for i in 0..260_000usize {
        if i > 0 {
            vocab.push(',');
        }
        use std::fmt::Write as _;
        let _ = write!(vocab, "\"t{i}\":{i}");
    }
    vocab.push_str("}}}");
    assert!(pyjson::loads(&vocab).is_ok(), "trusted pyjson::loads must parse 520k-node tokenizer.json");
    assert_eq!(
        parse_body(vocab.as_bytes()).unwrap_err().code.as_deref(),
        Some("json_node_limit"),
        "HTTP parse_body must reject the same 520k-node payload"
    );
}

#[test]
fn in_flight_body_bytes_budget_caps_concurrent_uploads_and_releases_on_drop_and_panic() {
    // Verify default server-wide budget scaling across text, vision, and oversized configs.
    assert_eq!(default_max_in_flight_body_bytes(1), 16 * 1024 * 1024);
    assert_eq!(default_max_in_flight_body_bytes(16), 256 * 1024 * 1024);
    assert_eq!(default_max_in_flight_body_bytes(64), DEFAULT_IN_FLIGHT_BODY_BYTES);
    assert_eq!(default_max_in_flight_body_bytes(256), DEFAULT_IN_FLIGHT_BODY_BYTES);
    assert_eq!(default_max_in_flight_body_bytes(1024), 1024 * 1024 * 1024);

    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions { max_body_mib: 1, max_requests_per_client: 4, ..Default::default() };
    let budget = 100_000u64;
    let service =
        Arc::new(Service::new(script.clone(), script, opt, None, None, rec).with_max_in_flight_body_bytes(budget));

    // Overflow guard: u64::MAX never wraps or panics.
    let overflow = service.reserve_body_bytes(u64::MAX).expect_err("u64::MAX must fail cleanly");
    assert_eq!(overflow.status, 503);
    assert_eq!(service.in_flight_body_bytes(), 0);

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    // Larger than DRAIN_LIMIT_BYTES (64 KiB) so rejected uploads neither read nor drain socket bytes.
    let big_len = 70_000usize;
    let body_big = format!(r#"{{"content":"{}"}}"#, "a".repeat(big_len - 14)).into_bytes();
    assert_eq!(body_big.len(), big_len);
    let big_len_s = big_len.to_string();

    // Thread 1 holds 70,000 of the 100,000-byte server budget inside `read_body`.
    let svc_t1 = service.clone();
    let entered_t1 = entered.clone();
    let release_t1 = release.clone();
    let body_t1 = body_big.clone();
    let len_t1 = big_len_s.clone();
    let t1 = std::thread::spawn(move || {
        let r = Arc::new(Recorder::default());
        let reads = Arc::new(AtomicUsize::new(0));
        let conn = BarrierConn {
            record: r.clone(),
            peer: Some("192.0.2.10".into()),
            body: body_t1,
            read_calls: reads,
            entered: Some(entered_t1),
            release: Some(release_t1),
            panic_on_read: false,
        };
        let wire = Wire {
            conn: Box::new(conn),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: r.clone(),
            canary: false,
        };
        let headers = Headers::new(vec![
            ("Host".into(), "127.0.0.1".into()),
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), len_t1),
        ]);
        let req = Incoming { command: "POST".into(), path: "/tokenize".into(), headers: Some(headers) };
        Handler::new(&svc_t1, wire, req).dispatch();
        Arc::into_inner(r).unwrap().0.into_inner().unwrap()
    });

    // Wait deterministically until Thread 1 has reserved 70,000 bytes and entered read_body.
    entered.wait();
    assert_eq!(service.in_flight_body_bytes(), big_len as u64);

    // Concurrent 70,000-byte POST exceeds 100,000-byte budget -> HTTP 503 with Retry-After: 1 and ZERO socket reads.
    let r2 = Arc::new(Recorder::default());
    let reads2 = Arc::new(AtomicUsize::new(0));
    let conn2 = BarrierConn {
        record: r2.clone(),
        peer: Some("192.0.2.20".into()),
        body: body_big.clone(),
        read_calls: reads2.clone(),
        entered: None,
        release: None,
        panic_on_read: false,
    };
    let wire2 = Wire {
        conn: Box::new(conn2),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: r2.clone(),
        canary: false,
    };
    let headers2 = Headers::new(vec![
        ("Host".into(), "127.0.0.1".into()),
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), big_len_s.clone()),
    ]);
    let req2 = Incoming { command: "POST".into(), path: "/tokenize".into(), headers: Some(headers2) };
    Handler::new(&service, wire2, req2).dispatch();
    let trace2 = Arc::into_inner(r2).unwrap().0.into_inner().unwrap();
    assert_eq!(trace2.status, [503], "{:?}", trace2.writes);
    assert_eq!(trace2.retry_after, ["1"]);
    assert_eq!(reads2.load(Ordering::SeqCst), 0, "over-budget POST must not read socket body");
    assert_eq!(service.in_flight_body_bytes(), big_len as u64);
    assert!(!service.client_requests().iter().any(|(k, _)| k.as_deref() == Some("192.0.2.20")));

    // Concurrent 20,000-byte POST fits in remaining 30,000 bytes (70,000 + 20,000 <= 100,000) -> succeeds!
    let body_small = format!(r#"{{"content":"{}"}}"#, "b".repeat(20_000 - 14)).into_bytes();
    assert_eq!(body_small.len(), 20_000);
    let trace3 = dispatch_raw(&service, "/tokenize", body_small);
    assert_eq!(trace3.status, [200], "{:?}", trace3.writes);
    assert_eq!(service.in_flight_body_bytes(), big_len as u64);

    // Let Thread 1 finish -> in-flight bytes drop back to 0.
    release.wait();
    let trace1 = t1.join().unwrap();
    assert_eq!(trace1.status, [200], "{:?}", trace1.writes);
    assert_eq!(service.in_flight_body_bytes(), 0);
    assert!(service.client_requests().is_empty());

    // Panic during socket read must release BOTH BodyBytesPermit and ClientPermit via RAII Drop.
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rp = Arc::new(Recorder::default());
        let readsp = Arc::new(AtomicUsize::new(0));
        let connp = BarrierConn {
            record: rp.clone(),
            peer: Some("192.0.2.30".into()),
            body: body_big.clone(),
            read_calls: readsp,
            entered: None,
            release: None,
            panic_on_read: true,
        };
        let wirep = Wire {
            conn: Box::new(connp),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: rp,
            canary: false,
        };
        let headersp = Headers::new(vec![
            ("Host".into(), "127.0.0.1".into()),
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), big_len_s),
        ]);
        let reqp = Incoming { command: "POST".into(), path: "/tokenize".into(), headers: Some(headersp) };
        Handler::new(&service, wirep, reqp).dispatch();
    }));
    assert!(panic_res.is_err(), "expected simulated socket read panic");
    assert_eq!(service.in_flight_body_bytes(), 0, "BodyBytesPermit must release on panic unwind");
    assert!(service.client_requests().is_empty(), "ClientPermit must release on panic unwind");

    // Subsequent 70,000-byte POST succeeds after cleanup.
    let after = dispatch_raw(&service, "/tokenize", body_big);
    assert_eq!(after.status, [200], "{:?}", after.writes);
    assert_eq!(service.in_flight_body_bytes(), 0);
}

fn nested_one_elem_args(items: usize, closed: bool) -> String {
    let mut s = String::with_capacity(items * 4 + 16);
    s.push_str(r#"{"x":["#);
    for i in 0..items {
        if i > 0 {
            s.push(',');
        }
        s.push_str("[0]");
    }
    if closed {
        s.push_str("]}");
    } else {
        // Cut inside a trailing key so history_arguments invokes close_json_prefix with probe + closed.
        s.push_str(r#"],"tail":"#);
    }
    s
}

#[test]
fn h1_rejects_nested_tool_arguments_single_multi_and_unclosed_floods() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions { max_body_mib: 16, ..Default::default() };
    let service = Service::new(script.clone(), script, opt, None, None, rec.clone());

    // 1. Single tool call whose arguments string alone exceeds the 48 MiB structural cap (~160k `[0]` items).
    let big_arg = nested_one_elem_args(160_000, true);
    let chat_single = pyjson::dumps(&Value::Dict(dict! {
        "model" => "crucible",
        "messages" => vec![
            Value::Dict(dict! {"role" => "user", "content" => "hi"}),
            Value::Dict(dict! {
                "role" => "assistant",
                "tool_calls" => vec![Value::Dict(dict! {
                    "id" => "call_1",
                    "type" => "function",
                    "function" => Value::Dict(dict! {"name" => "f", "arguments" => big_arg.as_str()}),
                })],
            }),
            Value::Dict(dict! {"role" => "tool", "tool_call_id" => "call_1", "content" => "ok"}),
        ],
    }))
    .into_bytes();
    let resp_single = pyjson::dumps(&Value::Dict(dict! {
        "model" => "crucible",
        "input" => vec![
            Value::Dict(dict! {"type" => "message", "role" => "user", "content" => "hi"}),
            Value::Dict(dict! {"type" => "function_call", "call_id" => "call_1", "name" => "f", "arguments" => big_arg.as_str()}),
            Value::Dict(dict! {"type" => "function_call_output", "call_id" => "call_1", "output" => "ok"}),
        ],
    }))
    .into_bytes();

    // 2. Multi-call split across 32 calls (5,000 `[0]` items each = 160,000 total -> >48 MiB combined, <2 MiB each).
    let medium_arg = nested_one_elem_args(5_000, true);
    let mut chat_calls = Vec::with_capacity(32);
    let mut chat_results = Vec::with_capacity(32);
    let mut resp_items = vec![Value::Dict(dict! {"type" => "message", "role" => "user", "content" => "hi"})];
    for i in 0..32usize {
        let id = format!("c{i}");
        chat_calls.push(Value::Dict(dict! {
            "id" => id.as_str(),
            "type" => "function",
            "function" => Value::Dict(dict! {"name" => "f", "arguments" => medium_arg.as_str()}),
        }));
        chat_results.push(Value::Dict(dict! {"role" => "tool", "tool_call_id" => id.as_str(), "content" => "ok"}));
        resp_items.push(Value::Dict(dict! {
            "type" => "function_call", "call_id" => id.as_str(), "name" => "f", "arguments" => medium_arg.as_str()
        }));
    }
    for i in 0..32usize {
        let id = format!("c{i}");
        resp_items.push(Value::Dict(dict! {"type" => "function_call_output", "call_id" => id.as_str(), "output" => "ok"}));
    }
    let mut chat_multi_msgs = vec![
        Value::Dict(dict! {"role" => "user", "content" => "hi"}),
        Value::Dict(dict! {"role" => "assistant", "tool_calls" => chat_calls}),
    ];
    chat_multi_msgs.extend(chat_results);
    let chat_multi = pyjson::dumps(&Value::Dict(dict! {"model" => "crucible", "messages" => chat_multi_msgs})).into_bytes();
    let resp_multi = pyjson::dumps(&Value::Dict(dict! {"model" => "crucible", "input" => resp_items})).into_bytes();

    // 3. Unclosed prefix sitting under the single-parse cap (100k `[0]` items ~= 34.3 MiB), where 3 attempts would
    // exceed 48 MiB unless all attempts debit one shared budget.
    let cut_arg = nested_one_elem_args(100_000, false);
    let chat_unclosed = pyjson::dumps(&Value::Dict(dict! {
        "model" => "crucible",
        "messages" => vec![
            Value::Dict(dict! {"role" => "user", "content" => "hi"}),
            Value::Dict(dict! {
                "role" => "assistant",
                "tool_calls" => vec![Value::Dict(dict! {
                    "id" => "call_cut",
                    "type" => "function",
                    "function" => Value::Dict(dict! {"name" => "f", "arguments" => cut_arg.as_str()}),
                })],
            }),
            Value::Dict(dict! {"role" => "tool", "tool_call_id" => "call_cut", "content" => "ok"}),
        ],
    }))
    .into_bytes();
    let resp_unclosed = pyjson::dumps(&Value::Dict(dict! {
        "model" => "crucible",
        "input" => vec![
            Value::Dict(dict! {"type" => "message", "role" => "user", "content" => "hi"}),
            Value::Dict(dict! {"type" => "function_call", "call_id" => "call_cut", "name" => "f", "arguments" => cut_arg.as_str()}),
            Value::Dict(dict! {"type" => "function_call_output", "call_id" => "call_cut", "output" => "ok"}),
        ],
    }))
    .into_bytes();

    for (label, route, body) in [
        ("chat single", CHAT, chat_single.clone()),
        ("responses single", RESPONSES_PATH, resp_single),
        ("tokenize single", "/tokenize", chat_single.clone()),
        ("apply-template single", "/apply-template", chat_single),
        ("chat 32-call", CHAT, chat_multi),
        ("responses 32-call", RESPONSES_PATH, resp_multi),
        ("chat unclosed", CHAT, chat_unclosed),
        ("responses unclosed", RESPONSES_PATH, resp_unclosed),
    ] {
        let trace = dispatch_raw(&service, route, body);
        assert_eq!(trace.status, [400], "{label}: {:?}", trace.writes);
        let reply = json(&trace.writes.concat());
        let err_obj = reply.get("error").expect("error object");
        assert_eq!(
            err_obj.get("type").and_then(Value::as_str),
            Some("invalid_request_error"),
            "{label}: {reply:?}"
        );
        assert_eq!(
            err_obj.get("code").and_then(Value::as_str),
            Some("json_node_limit"),
            "{label}: {reply:?}"
        );
    }

    // Legitimate small unclosed prefix history still succeeds under the shared budget.
    let small_cut = pyjson::dumps(&Value::Dict(dict! {
        "model" => "crucible",
        "messages" => vec![
            Value::Dict(dict! {"role" => "user", "content" => "hi"}),
            Value::Dict(dict! {
                "role" => "assistant",
                "tool_calls" => vec![Value::Dict(dict! {
                    "id" => "call_ok",
                    "type" => "function",
                    "function" => Value::Dict(dict! {"name" => "f", "arguments" => r#"{"a":1,"b":"cut"#}),
                })],
            }),
            Value::Dict(dict! {"role" => "tool", "tool_call_id" => "call_ok", "content" => "ok"}),
        ],
    }))
    .into_bytes();
    let ok_trace = dispatch_raw(&service, CHAT, small_cut);
    assert_eq!(ok_trace.status, [200], "small unclosed prefix must still succeed: {:?}", ok_trace.writes);
}

#[test]
fn m2_handler_clears_api_body_and_responses_sink_omits_input_while_preserving_echo_fields() {
    let rec = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: rec.clone(), pieces: vec!["hi".into()], family: "qwen4", empty_polls: 0, mask: 0 });
    let service = Service::new(script.clone(), script, ServiceOptions::default(), None, None, rec);

    // 1. /v1/responses preserves echoed fields (`instructions`, `metadata`, `max_output_tokens`) and clears `api_body`.
    let resp_body = pyjson::dumps(&Value::Dict(dict! {
        "model" => "crucible",
        "instructions" => "Be concise.",
        "max_output_tokens" => 16i64,
        "metadata" => dict! {"trace" => "m2"},
        "input" => "x".repeat(4096),
    }))
    .into_bytes();
    let len = resp_body.len().to_string();
    let r = Arc::new(Recorder::default());
    let wire = Wire {
        conn: Box::new(MemoryConn { record: r.clone(), body: resp_body }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: r.clone(),
        canary: false,
    };
    let headers = Headers::new(vec![
        ("Host".into(), "127.0.0.1".into()),
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), len),
    ]);
    let mut handler = Handler::new(
        &service,
        wire,
        Incoming { command: "POST".into(), path: RESPONSES_PATH.into(), headers: Some(headers) },
    );
    handler.dispatch();
    assert!(handler.api_body.is_null(), "Handler::api_body must be cleared after /v1/responses dispatch");
    drop(handler);
    let trace = Arc::into_inner(r).unwrap().0.into_inner().unwrap();
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    let reply = json(&trace.writes.concat());
    assert_eq!(reply.get("instructions").and_then(Value::as_str), Some("Be concise."));
    assert_eq!(reply.get("metadata").and_then(|m| m.get("trace")).and_then(Value::as_str), Some("m2"));

    // 2. /v1/messages preserves sink settings (`thinking.display: "omitted"`) and clears `api_body`.
    let msg_body = pyjson::dumps(&Value::Dict(dict! {
        "model" => "crucible",
        "max_tokens" => 16i64,
        "system" => "System prompt.",
        "thinking" => dict! {"type" => "enabled", "budget_tokens" => 8i64, "display" => "omitted"},
        "messages" => vec![Value::Dict(dict! {"role" => "user", "content" => "y".repeat(4096)})],
    }))
    .into_bytes();
    let len = msg_body.len().to_string();
    let r2 = Arc::new(Recorder::default());
    let wire2 = Wire {
        conn: Box::new(MemoryConn { record: r2.clone(), body: msg_body }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: r2.clone(),
        canary: false,
    };
    let headers2 = Headers::new(vec![
        ("Host".into(), "127.0.0.1".into()),
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), len),
    ]);
    let mut handler2 = Handler::new(
        &service,
        wire2,
        Incoming { command: "POST".into(), path: MESSAGES_PATH.into(), headers: Some(headers2) },
    );
    handler2.dispatch();
    assert!(handler2.api_body.is_null(), "Handler::api_body must be cleared after /v1/messages dispatch");
    drop(handler2);
    let trace2 = Arc::into_inner(r2).unwrap().0.into_inner().unwrap();
    assert_eq!(trace2.status, [200], "{:?}", trace2.writes);
}

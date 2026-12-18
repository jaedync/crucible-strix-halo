//! Exercise HTTP through the real batch worker and the CPU-only engine fixture.
use super::{Recorder, Script};
use crate::listener::Server;
use crate::sched::testkit::{fake_options, start, Scratch};
use crate::service::{Service, ServiceOptions};
use crate::Value;
use crucible_chat::pyjson;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{atomic::Ordering, Arc};
use std::time::{Duration, Instant};

fn tokenizer(log: Arc<Recorder>) -> Script {
    Script { record: log, pieces: vec!["x".to_owned(); 512], family: "", empty_polls: 0, mask: 0 }
}

fn post(options: Vec<String>, path: &str, body: &str, status: u16) -> (Value, String) {
    let scratch = Scratch::new();
    let mut opts =
        fake_options(&[("FAKE_COMMAND_LOG", &scratch.file("commands")), ("FAKE_SLOT_CONTEXTS", "8192,8192")]);
    opts.context = 8192;
    opts.engine_options = options;
    let started = start(opts);
    let log = Arc::new(Recorder::default());
    let tok = tokenizer(log.clone());
    let service = Service::new(started.backend.clone(), Arc::new(tok), ServiceOptions::default(), None, None, log);
    let server = Server::new(Arc::new(service));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let running = server.clone();
    let handle = std::thread::spawn(move || running.serve(listener));
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(socket, "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
    let mut response = String::new();
    let read = socket.read_to_string(&mut response);
    server.stop.store(true, Ordering::SeqCst);
    handle.join().unwrap();
    read.unwrap();
    assert!(response.starts_with(&format!("HTTP/1.1 {status} ")), "{response}");
    let result = pyjson::loads(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    (result, scratch.read("commands"))
}

// The worker may issue decoder capacity controls before the generation.
// Inspect the request actually opened, independently of control logging.
fn opened_request(commands: &str) -> Value {
    let mut opens = commands
        .lines()
        .map(|line| pyjson::loads(line).unwrap())
        .filter(|cmd| cmd.get("op").and_then(Value::as_str) == Some("open"));
    let open = opens.next().expect("expected decoder open");
    assert!(opens.next().is_none(), "unexpected second decoder open");
    open.get("request").unwrap().clone()
}

fn local_generation(options: Vec<String>, body: &str) -> Value {
    let (result, commands) = post(options, "/v1/completions", body, 200);
    let choice = &result.get("choices").unwrap().as_list().unwrap()[0];
    assert_eq!(choice.get("text").unwrap().as_str(), Some("xxx"));
    let request = opened_request(&commands);
    assert!(request.get("pd_ticket").is_none() && request.get("pd_full_logits").is_none());
    assert_ne!(request.get("cache_control").and_then(Value::as_str), Some("refresh"));
    request
}

#[test]
fn dead_producer_falls_back_to_local_http_200() {
    check_dead_producer(
        r#"{"model":"crucible","prompt":"a","seed":42,"max_tokens":3,"spec":0,"temperature":0,"return_token_ids":true}"#,
        false,
    );
}

#[test]
fn sampled_dead_producer_preserves_local_http_request() {
    check_dead_producer(
        r#"{"model":"crucible","prompt":"a","seed":42,"max_tokens":3,"spec":0,"temperature":0.7,"presence_penalty":0.5,"return_token_ids":true}"#,
        true,
    );
}

fn check_dead_producer(body: &str, sampled: bool) {
    let scratch = Scratch::new();
    let key = scratch.file("key");
    std::fs::write(&key, [42; 32]).unwrap();
    std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = socket.local_addr().unwrap();
    let config = scratch.file("pd.json");
    let settings = format!(
        r#"{{
            "role":"recv","control":"{addr}","bind":"127.0.0.2,127.0.0.4",
            "peer":"127.0.0.1,127.0.0.3","port":23450,"key-file":{},
            "identity":"{}","threshold":1,"sampled":{sampled}
        }}"#,
        pyjson::dumps(&Value::str(&key)),
        "a".repeat(64)
    );
    std::fs::write(&config, settings).unwrap();
    let original = local_generation(vec![], body);
    if sampled {
        assert_eq!(crate::pyval::as_f64(original.get("temperature")), Some(0.7));
        assert_eq!(crate::pyval::as_f64(original.get("presence_penalty")), Some(0.5));
    }
    // Simulate the peer dying during the handshake. Observing a challenge
    // proves the HTTP request really took the remote preparation branch.
    socket.set_nonblocking(true).unwrap();
    let peer = std::thread::spawn(move || {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            match socket.accept() {
                Ok((mut conn, _)) => {
                    conn.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                    conn.read_exact(&mut [0; 32]).unwrap();
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("expected a producer handshake: {e}"),
            }
        }
    });
    let recovered = local_generation(vec!["--pd-config".into(), config], body);
    peer.join().unwrap();
    assert_eq!(pyjson::dumps(&original), pyjson::dumps(&recovered));
}

#[test]
fn http_rejects_private_pd_logits_marker_before_submission() {
    for (path, base) in [
        ("/v1/completions", r#""prompt":"a""#),
        ("/v1/chat/completions", r#""messages":[{"role":"user","content":"a"}]"#),
        ("/v1/messages", r#""max_tokens":3,"messages":[{"role":"user","content":"a"}]"#),
        ("/v1/responses", r#""input":"hello""#),
    ] {
        for field in [r#""pd_full_logits":1"#.to_owned(), format!(r#""pd_ticket":"{}""#, "a".repeat(64))] {
            for extra in [
                field.clone(),
                format!(r#""extra_body":{{{field}}}"#),
                format!(r#""chat_template_kwargs":{{{field}}}"#),
            ] {
                let body = format!(r#"{{"model":"crucible",{base},{extra}}}"#);
                let (_, commands) = post(vec![], path, &body, 400);
                assert!(commands.is_empty(), "{path} {extra} {commands}");
            }
        }
    }
}

#[test]
fn sampled_chat_with_ordinary_tools_gets_a_real_remote_ticket() {
    use crate::api::{validate_request, ValidateOptions};
    use crate::traits::Tokenizer;

    let body = r#"{
        "model":"crucible","messages":[{"role":"user","content":"Read the current file."}],
        "tools":[{"type":"function","function":{"name":"read_file","description":"Read the specified file.",
            "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],
        "tool_choice":"auto","temperature":0.7,"top_p":0.8,"top_k":20,"max_tokens":3,"seed":42,
        "enable_thinking":false,"spec":7
    }"#;
    let request = validate_request(&pyjson::loads(body).unwrap(), "chat", &ValidateOptions::new("crucible")).unwrap();
    assert_eq!(request.tools.len(), 1);
    assert!(request.constraint.is_none() && !request.phased());
    let tok = tokenizer(Arc::new(Recorder::default()));
    assert!(tok.render_chat(&request).unwrap().contains("read_file"));
    let rows = tok.encode(&request).unwrap().len();

    let scratch = Scratch::new();
    let key = scratch.file("key");
    std::fs::write(&key, [42; 32]).unwrap();
    std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let config = scratch.file("pd.json");
    let settings = format!(
        r#"{{
        "role":"recv","control":"{addr}","bind":"127.0.0.2,127.0.0.4",
        "peer":"127.0.0.1,127.0.0.3","port":23450,"key-file":{},
        "identity":"{}","threshold":1,"sampled":true,"mtp":true
    }}"#,
        pyjson::dumps(&Value::str(&key)),
        "a".repeat(64)
    );
    std::fs::write(&config, settings).unwrap();
    let peer = std::thread::spawn(move || {
        listener.set_nonblocking(true).unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            match listener.accept() {
                Ok((mut conn, _)) => {
                    conn.set_nonblocking(false).unwrap();
                    break crate::sched::pd::serve_test_prompt(&mut conn, rows);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("expected a producer handshake: {e}"),
            }
        }
    });
    let (_, commands) = post(vec!["--pd-config".into(), config], "/v1/chat/completions", body, 200);
    let source = peer.join().unwrap();
    let target = opened_request(&commands);
    let ticket = source.get("pd_ticket").and_then(Value::as_str).unwrap();
    assert_eq!(target.get("pd_ticket").and_then(Value::as_str), Some(ticket));
    assert_eq!(target.get("cache_control").and_then(Value::as_str), Some("refresh"));
    assert!(target.get("pd_full_logits").is_none());
    assert_eq!(crate::pyval::as_f64(target.get("temperature")), Some(0.7));
    assert_eq!(crate::pyval::as_f64(source.get("temperature")), Some(0.0));
    assert!(matches!(source.get("pd_full_logits"), Some(Value::Int(1))));
    assert_eq!(pyjson::dumps(source.get("ids").unwrap()), pyjson::dumps(target.get("ids").unwrap()));
}

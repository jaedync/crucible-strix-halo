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
use std::time::Duration;

fn local_generation(options: Vec<String>) -> Value {
    let scratch = Scratch::new();
    let mut opts = fake_options(&[("FAKE_COMMAND_LOG", &scratch.file("commands"))]);
    opts.engine_options = options;
    let started = start(opts);
    let log = Arc::new(Recorder::default());
    let tok = Script { record: log.clone(), pieces: vec!["x".to_owned(); 256], family: "", empty_polls: 0, mask: 0 };
    let service = Service::new(started.backend.clone(), Arc::new(tok), ServiceOptions::default(), None, None, log);
    let server = Server::new(Arc::new(service));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let running = server.clone();
    let handle = std::thread::spawn(move || running.serve(listener));
    let body = r#"{"model":"crucible","prompt":"a","seed":42,"max_tokens":3,"spec":0,"temperature":0,"return_token_ids":true}"#;
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(socket, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
    let mut response = String::new();
    let read = socket.read_to_string(&mut response);
    server.stop.store(true, Ordering::SeqCst);
    handle.join().unwrap();
    read.unwrap();
    assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
    let result = pyjson::loads(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    let choice = &result.get("choices").unwrap().as_list().unwrap()[0];
    assert_eq!(choice.get("text").unwrap().as_str(), Some("xxx"));
    let commands = scratch.read("commands");
    assert!(!commands.contains("pd_ticket"));
    let opened = pyjson::loads(commands.lines().next().unwrap()).unwrap();
    assert_eq!(opened.get("op").unwrap().as_str(), Some("open"));
    opened.get("request").unwrap().clone()
}

#[test]
fn dead_producer_falls_back_to_local_http_200() {
    let scratch = Scratch::new();
    let key = scratch.file("key");
    std::fs::write(&key, [42; 32]).unwrap();
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = socket.local_addr().unwrap();
    let config = scratch.file("pd.json");
    let settings = format!(
        r#"{{
            "role":"recv","control":"{addr}","bind":"127.0.0.2,127.0.0.4",
            "peer":"127.0.0.1,127.0.0.3","port":23450,"key-file":{},
            "identity":"{}","threshold":1
        }}"#,
        pyjson::dumps(&Value::str(&key)),
        "a".repeat(64)
    );
    std::fs::write(&config, settings).unwrap();
    let original = local_generation(vec![]);
    // Simulate the peer dying during the handshake. Observing a challenge
    // proves the HTTP request really took the remote preparation branch.
    socket.set_nonblocking(true).unwrap();
    let peer = std::thread::spawn(move || {
        let until = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            match socket.accept() {
                Ok((mut conn, _)) => {
                    conn.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                    conn.read_exact(&mut [0; 32]).unwrap();
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && std::time::Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("expected a producer handshake: {e}"),
            }
        }
    });
    let recovered = local_generation(vec!["--pd-config".into(), config]);
    peer.join().unwrap();
    assert_eq!(pyjson::dumps(&original), pyjson::dumps(&recovered));
}

//! The listener cuts a connection that has not shown its key, to make room for another one. The whole request can be in
//! the buffer by then. Each case sends one request over a real socket.
use super::*;
use crate::conn::TcpConn;
use crate::service::KeyGate;
use std::io::{BufRead, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};

struct AnyKey;

impl KeyGate for AnyKey {
    fn check(&self, _: &Headers) -> Result<(), ApiError> {
        Ok(())
    }
}

/// Counts the calls that read or change the page pool of the engine, and the looks at its health.
#[derive(Default)]
struct PoolEngine {
    pool: AtomicUsize,
    health: AtomicUsize,
}

impl Backend for PoolEngine {
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        unreachable!("these routes start no job")
    }
    fn fatal(&self) -> Value {
        self.health.fetch_add(1, Ordering::SeqCst);
        Value::Null
    }
    fn kv_pool_snapshot(&self) -> Option<Dict> {
        self.pool.fetch_add(1, Ordering::SeqCst);
        Some(dict! {})
    }
    fn kv_pool_release(&self, _: u32) -> Res<Option<Dict>> {
        self.pool.fetch_add(1, Ordering::SeqCst);
        Ok(Some(dict! {}))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Cut {
    No,
    /// The listener shut down both directions, before the handler checked the key.
    ByServer,
    /// The read deadline passed while the handler read the body. The listener shut down both directions.
    AtDeadline,
    /// The client sent its request and closed its write side.
    HalfByClient,
}

struct Outcome {
    reply: String,
    pool_calls: usize,
    health_looks: usize,
    /// The cancel route found its target and cancelled it.
    cancelled: bool,
    closed: bool,
    failed: bool,
    logs: Vec<String>,
}

/// keyed: the server has a key file, so the listener can cut a connection before the key check.
fn exchange_over_socket(method: &str, path: &str, body: &str, keyed: bool, cut: Cut) -> Outcome {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(std::time::Duration::from_secs(20))).unwrap();
    let (socket, _) = listener.accept().unwrap();
    client.write_all(body.as_bytes()).unwrap();
    let mut conn = TcpConn::new(socket.try_clone().unwrap(), Box::new(|_| {})).unwrap();
    conn.request_version = "HTTP/1.1".into();
    if !body.is_empty() {
        let mut waiting = vec![0; body.len()];
        while socket.peek(&mut waiting).unwrap() < body.len() {
            std::thread::yield_now();
        }
        conn.reader.fill_buf().unwrap();
    }
    match cut {
        Cut::No | Cut::AtDeadline => {}
        Cut::ByServer => socket.shutdown(Shutdown::Both).unwrap(),
        Cut::HalfByClient => {
            client.shutdown(Shutdown::Write).unwrap();
            until_half_closed(&mut conn);
        }
    }
    let late = (cut == Cut::AtDeadline).then(|| socket.try_clone().unwrap());
    drop(socket);

    let record = Arc::new(Recorder::default());
    let engine = Arc::new(PoolEngine::default());
    let words = Script { record: record.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 };
    let gate = keyed.then(|| Arc::new(AnyKey) as Arc<dyn KeyGate>);
    let opt = ServiceOptions::default();
    let service = Service::new(engine.clone(), Arc::new(words), opt, gate, None, record.clone());
    let target = service.active_requests.register(Default::default());
    let headers = vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), body.len().to_string()),
        ("Host".into(), "localhost".into()),
    ];
    let incoming = Incoming {
        command: method.into(),
        path: path.replace("{id}", &target.entry().id().to_string()),
        headers: Some(Headers::new(headers)),
    };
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
    let mut handler = Handler::new(&service, wire, incoming);
    if keyed {
        handler.on_keyed = Some(Box::new(|| {}));
    }
    if let Some(socket) = late {
        handler.on_read = Some(Box::new(move || socket.shutdown(Shutdown::Both).unwrap()));
    }
    let failed = handler.dispatch_raising().is_err();
    let closed = handler.wire.close_connection;
    drop(handler);
    let mut reply = vec![];
    let _ = client.read_to_end(&mut reply);
    let logs = record.0.lock().unwrap().logs.clone();
    Outcome {
        reply: String::from_utf8(reply).unwrap(),
        pool_calls: engine.pool.load(Ordering::SeqCst),
        health_looks: engine.health.load(Ordering::SeqCst),
        cancelled: target.entry().is_cancelled(),
        closed,
        failed,
        logs,
    }
}

/// The FIN of the client crosses the loopback device first.
fn until_half_closed(conn: &mut TcpConn) {
    let limit = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !conn.client_gone() {
        assert!(std::time::Instant::now() < limit, "the FIN did not come");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

const ROUTES: [(&str, &str, &str); 10] = [
    ("POST", KV_POOL_RELEASE_PATH, "{}"),
    ("POST", "/tokenize", r#"{"content":"a"}"#),
    ("POST", "/apply-template", r#"{"messages":[{"role":"user","content":"a"}]}"#),
    ("POST", COUNT_TOKENS_PATH, r#"{"model":"crucible","messages":[{"role":"user","content":"a"}]}"#),
    ("POST", "/v1/requests/{id}/cancel", ""),
    ("GET", "/v1/requests", ""),
    ("GET", "/v1/crucible/kv-pool", ""),
    ("GET", "/v1/models", ""),
    ("GET", "/metrics", ""),
    ("GET", "/health", ""),
];

#[test]
fn a_connection_that_the_server_cut_runs_no_route() {
    for (method, path, body) in ROUTES {
        let open = exchange_over_socket(method, path, body, true, Cut::No);
        assert!(open.reply.starts_with("HTTP/1.1 200 "), "{path}: {}", open.reply);
        assert_eq!(open.pool_calls, usize::from(path.contains("kv-pool") || path == "/metrics"), "{path}");
        assert_eq!(open.cancelled, path.contains("cancel"), "{path}");
        assert!(path != "/health" || open.health_looks > 0);

        for (keyed, when) in
            [(true, Cut::ByServer), (false, Cut::ByServer), (true, Cut::AtDeadline), (false, Cut::AtDeadline)]
        {
            if when == Cut::AtDeadline && path.contains("cancel") {
                continue; // It reads no body, so nothing waits between the key check and the cancel.
            }
            let cut = exchange_over_socket(method, path, body, keyed, when);
            assert_eq!((cut.pool_calls, cut.health_looks), (0, 0), "{path} ran after the cut");
            assert!(!cut.cancelled, "{path} ran after the cut");
            assert!(cut.reply.is_empty() && !cut.failed && cut.closed, "{path}: {}", cut.reply);
            assert!(cut.logs.is_empty(), "{path}: {:?}", cut.logs);
        }
    }
}

/// A client can close its write side after its request and still read the reply.
#[test]
fn a_half_closed_client_keeps_its_reply() {
    for (method, path, body) in ROUTES {
        for keyed in [true, false] {
            let half = exchange_over_socket(method, path, body, keyed, Cut::HalfByClient);
            assert!(half.reply.starts_with("HTTP/1.1 200 "), "{path}: {}", half.reply);
            assert_eq!(half.cancelled, path.contains("cancel"), "{path}");
        }
    }
}

//! GET /v1/requests and POST /v1/requests/{id}/cancel over HTTP, with the real batch worker and the CPU-only engine
//! fixture.
use super::super::requests::Tracked;
use super::{Recorder, Script};
use crate::active_requests::ActiveRequests;
use crate::conn::Headers;
use crate::error::ApiError;
use crate::listener::Server;
use crate::sched::testkit::{fake_options, start, Scratch, Started};
use crate::service::{KeyGate, Service, ServiceOptions};
use crate::Value;
use crucible_chat::pyjson;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const KEY: &str = "Bearer a-key-that-only-this-test-uses";
/// A word of each prompt, and the text of each token. No reply of the two routes may hold them.
const SECRET: &str = "marmalade";
const PIECE: &str = "zebra ";
/// More tokens than the engine makes while a test runs.
const LONG: usize = 400;
const FIELDS: [&str; 9] =
    ["id", "state", "endpoint", "streamed", "choices", "prompt_tokens", "prefill_done", "completion_tokens", "age_ms"];

/// Other work on the machine can slow the engine process, so the limit is far above the usual time.
fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let limit = Instant::now() + Duration::from_secs(20);
    while !ready() {
        assert!(Instant::now() < limit, "the state did not come: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A pro branch puts a private strategy in its output. The model did not make those tokens.
#[test]
fn the_tokens_of_a_private_strategy_do_not_count() {
    let registry = ActiveRequests::default();
    let request = registry.register(Default::default());
    let mut branch = Tracked::part_of(Some(request.entry().clone()));
    branch.count(2);
    branch.count(9);
    branch.leave_out(7);
    branch.count(12);
    assert_eq!(request.entry().completion_tokens(), 5);
}

struct Gate;

impl KeyGate for Gate {
    fn check(&self, headers: &Headers) -> Result<(), ApiError> {
        match headers.get("Authorization") {
            Some(KEY) => Ok(()),
            _ => Err(ApiError::status("A key is required.", 401)),
        }
    }
}

struct Reply {
    status: u16,
    head: String,
    body: String,
}

impl Reply {
    fn parse(text: &str) -> Reply {
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text, ""));
        let status = head.split(' ').nth(1).and_then(|code| code.parse().ok()).unwrap_or(0);
        Reply { status, head: head.to_string(), body: body.to_string() }
    }
    fn json(&self) -> Value {
        pyjson::loads(&self.body).unwrap_or_else(|_| panic!("not JSON: {}", self.body))
    }
    fn error(&self, field: &str) -> Option<String> {
        self.json().get("error")?.get(field)?.as_str().map(str::to_string)
    }
}

struct Site {
    started: Started,
    server: Arc<Server>,
    addr: SocketAddr,
    log: Arc<Recorder>,
    scratch: Scratch,
    running: Option<JoinHandle<()>>,
}

/// delay: the seconds of one engine command. rows: the prompt rows of one prefill command.
fn site(slots: &str, delay: &str, rows: &str) -> Site {
    site_with(slots, delay, rows, false)
}

fn site_with(slots: &str, delay: &str, rows: &str, locked: bool) -> Site {
    let engine = [("FAKE_SLOT_CONTEXTS", slots), ("FAKE_DELAY", delay), ("FAKE_PREFILL_ROWS", rows)];
    launch(&engine, vec![PIECE.to_owned(); 1024], "", locked)
}

/// engine: the variables of the engine fixture, the slot contexts first. pieces: the text of each token ID.
fn launch(engine: &[(&str, &str)], pieces: Vec<String>, family: &'static str, locked: bool) -> Site {
    let scratch = Scratch::new();
    let commands = scratch.file("commands");
    let mut options = fake_options(&[engine, &[("FAKE_COMMAND_LOG", &commands), ("FAKE_FORK", "1")]].concat());
    let slots: Vec<i64> = engine[0].1.split(',').map(|context| context.parse().unwrap()).collect();
    (options.context, options.streams) = (slots[0], slots.len() as i64);
    options.output_timeout = 30.0;
    let started = start(options);
    let log = Arc::new(Recorder::default());
    let words = Script { record: log.clone(), pieces, family, empty_polls: 0, mask: 0 };
    let hosts = locked.then(|| vec![("localhost".to_string(), None)]);
    let opt = ServiceOptions { allowed_hosts: hosts, ..Default::default() };
    let gate = locked.then(|| Arc::new(Gate) as Arc<dyn KeyGate>);
    let service = Service::new(started.backend.clone(), Arc::new(words), opt, gate, None, log.clone());
    let server = Server::new(Arc::new(service));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let accepting = server.clone();
    let running = Some(std::thread::spawn(move || accepting.serve(listener)));
    Site { started, server, addr, log, scratch, running }
}

impl Drop for Site {
    fn drop(&mut self) {
        self.server.stop.store(true, Ordering::SeqCst);
        let ended = self.running.take().unwrap().join();
        assert!(ended.is_ok() || std::thread::panicking());
    }
}

fn send(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> TcpStream {
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut head = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n");
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    if !body.is_empty() {
        head.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()));
    }
    write!(socket, "{head}\r\n{body}").unwrap();
    socket
}

fn read(mut socket: TcpStream) -> Reply {
    let mut text = String::new();
    socket.read_to_string(&mut text).unwrap();
    Reply::parse(&text)
}

const LOCAL: [(&str, &str); 1] = [("Host", "localhost")];

/// The body of a request for `tokens` tokens.
fn body(path: &str, tokens: usize, stream: bool, extra: &str) -> String {
    let prompt = match path {
        "/v1/completions" => format!(r#""prompt":"{SECRET}","spec":0,"max_tokens""#),
        "/v1/responses" => format!(r#""input":"{SECRET}","max_output_tokens""#),
        _ => format!(r#""messages":[{{"role":"user","content":"{SECRET}"}}],"max_tokens""#),
    };
    format!(r#"{{"model":"crucible",{prompt}:{tokens},"stream":{stream}{extra}}}"#)
}

fn int(entry: &Value, key: &str) -> i64 {
    crate::pyval::as_int(entry.get(key)).unwrap_or_else(|| panic!("no {key}: {}", pyjson::dumps(entry)))
}

fn text<'v>(entry: &'v Value, key: &str) -> &'v str {
    entry.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("no {key}: {}", pyjson::dumps(entry)))
}

impl Site {
    fn ask(&self, method: &str, path: &str) -> Reply {
        read(send(self.addr, method, path, &LOCAL, ""))
    }

    /// The entries of the list. Each one has the known fields only, and no text of a client or of the model.
    fn list(&self) -> Vec<Value> {
        let reply = self.ask("GET", "/v1/requests");
        assert_eq!(reply.status, 200, "{}{}", reply.head, reply.body);
        assert!(reply.head.contains("Cache-Control: no-store"), "{}", reply.head);
        assert!(!reply.body.contains(SECRET) && !reply.body.contains(PIECE.trim()), "{}", reply.body);
        let whole = reply.json();
        assert_eq!(text(&whole, "object"), "list");
        let entries = whole.get("data").and_then(Value::as_list).unwrap().to_vec();
        for entry in &entries {
            let names = entry.as_dict().unwrap().keys().map(String::as_str);
            let known: Vec<_> = names.filter(|name| *name != "client_request_id").collect();
            assert_eq!(known, FIELDS, "{}", reply.body);
        }
        assert!(entries.windows(2).all(|two| int(&two[0], "id") < int(&two[1], "id")), "{}", reply.body);
        entries
    }

    fn cancel(&self, id: i64) -> Reply {
        self.ask("POST", &format!("/v1/requests/{id}/cancel"))
    }

    /// Send a request and wait until the list shows it in this state.
    fn begin(&self, path: &str, body: &str, state: &str) -> (TcpStream, i64) {
        let before: Vec<i64> = self.list().iter().map(|entry| int(entry, "id")).collect();
        let socket = send(self.addr, "POST", path, &LOCAL, body);
        let mut id = 0;
        until(state, || {
            let entries = self.list();
            let new = entries.iter().find(|entry| !before.contains(&int(entry, "id")));
            id = new.map_or(0, |entry| int(entry, "id"));
            new.is_some_and(|entry| text(entry, "state") == state)
        });
        (socket, id)
    }

    fn lines(&self, name: &str) -> Vec<Value> {
        let trace = self.log.0.lock().unwrap();
        let sink = self.started.sink.lines();
        let all = trace.logs.iter().chain(sink.iter());
        all.filter_map(|line| line.strip_prefix(name)).map(|line| pyjson::loads(line.trim()).unwrap()).collect()
    }

    /// The one cancel line of a request, and no error line.
    fn cancel_line(&self, id: i64) -> Value {
        let lines = self.lines("crucible_cancel ");
        let mut own = lines.into_iter().filter(|line| int(line, "request_id") == id);
        let line = own.next().expect("a cancel line");
        assert!(own.next().is_none(), "two cancel lines for {id}");
        assert_eq!(text(&line, "reason"), "api");
        // A cancel that finds no request logs its own 404.
        let mut errors = self.lines("crucible_error ").into_iter().filter(|line| int(line, "status") != 404);
        assert!(errors.next().is_none(), "an error line for {id}");
        line
    }

    fn opened(&self) -> usize {
        self.scratch.read("commands").lines().filter(|line| line.contains(r#""op": "open""#)).count()
    }

    fn drained(&self) {
        until("a free engine", || self.started.backend.shared.request_load() == (0, 0));
        assert_eq!(self.started.backend.shared.pending_tokens(), 0);
        until("an empty list", || self.list().is_empty());
    }
}

#[test]
fn the_routes_need_the_host_and_the_key() {
    let site = site_with("2048", "0", "4096", true);
    let good = ("Host", "localhost");
    let key = ("Authorization", KEY);
    for (method, path, found) in [("GET", "/v1/requests", 200), ("POST", "/v1/requests/7/cancel", 404)] {
        let ask = |headers: &[(&str, &str)]| read(send(site.addr, method, path, headers, "")).status;
        assert_eq!(ask(&[good, key]), found, "{path}");
        assert_eq!(ask(&[good]), 401, "{path}");
        assert_eq!(ask(&[good, ("Authorization", "Bearer wrong")]), 401, "{path}");
        assert_eq!(ask(&[("Host", "evil.example"), key]), 403, "{path}");
        assert_eq!(ask(&[key]), 403, "{path}");
        assert_eq!(ask(&[good, good, key]), 400, "{path}");
        // A client without the key learns nothing about the methods or the IDs.
        let other = read(send(site.addr, "DELETE", path, &[good], "")).status;
        assert_eq!(other, 401, "{path}");
    }
}

#[test]
fn the_routes_refuse_other_methods_queries_and_ids() {
    let site = site("2048", "0", "4096");
    for (method, path, allow) in [
        ("POST", "/v1/requests", "GET"),
        ("DELETE", "/v1/requests", "GET"),
        ("PUT", "/v1/requests", "GET"),
        ("GET", "/v1/requests/7/cancel", "POST"),
        ("DELETE", "/v1/requests/7/cancel", "POST"),
    ] {
        let reply = site.ask(method, path);
        assert_eq!(reply.status, 405, "{method} {path}");
        assert!(reply.head.contains(&format!("Allow: {allow}\r\n")), "{method} {path} {}", reply.head);
    }
    assert_eq!(site.ask("GET", "/v1/requests?state=queued").status, 400);
    assert_eq!(site.ask("GET", "/v1/requests?").status, 200);
    assert_eq!(site.ask("POST", "/v1/requests/7/cancel?force=1").status, 400);
    for id in ["0", "-1", "+1", "007", "abc", "1.0", "0x1", "%31", "1%20", "", "7/8", "18446744073709551616"] {
        let reply = site.ask("POST", &format!("/v1/requests/{id}/cancel"));
        assert_eq!((reply.status, reply.error("param").as_deref()), (400, Some("id")), "{id:?} {}", reply.body);
    }
    for path in ["/v1/requests/7/cancel/", "/v1/requests/7/cancel/now"] {
        assert_eq!(site.ask("POST", path).status, 400, "{path}");
    }
    for id in ["7", "18446744073709551615"] {
        let reply = site.ask("POST", &format!("/v1/requests/{id}/cancel"));
        assert_eq!((reply.status, reply.error("code").as_deref()), (404, Some("request_not_found")), "{}", reply.body);
        assert_eq!(reply.error("type").as_deref(), Some("invalid_request_error"));
    }
    for path in ["/v1/requests/", "/v1/requests/7", "/v1/requests/7/stop"] {
        assert_eq!(site.ask("POST", path).status, 404, "{path}");
    }
}

/// A browser sends a POST without a body to another origin and asks nobody first. It names the page in Origin.
#[test]
fn a_page_of_another_origin_cannot_cancel() {
    let site = site("2048", ".01", "4096");
    let (socket, id) = site.begin("/v1/completions", &body("/v1/completions", LONG, true, ""), "decoding");
    let path = format!("/v1/requests/{id}/cancel");
    let from = |origin| read(send(site.addr, "POST", &path, &[LOCAL[0], ("Origin", origin)], "")).status;
    assert_eq!(from("https://evil.example"), 403);
    assert_eq!(from("null"), 403);
    assert_eq!(site.list().len(), 1);
    assert_eq!(from("http://localhost"), 200);
    drop(socket);
    site.drained();
}

#[test]
fn the_access_log_names_the_route_and_not_the_id() {
    use crate::conn::access_line;
    let line = |path| access_line(Some("POST"), Some(path), Some("HTTP/1.1"), "-", "200", "-");
    assert!(line("/v1/requests").contains("POST /v1/requests HTTP/1.1"));
    for path in ["/v1/requests/12/cancel", "/v1/requests/marmalade/cancel?x=marmalade"] {
        let line = line(path);
        assert!(line.contains("POST /v1/requests/{id}/cancel HTTP/1.1"), "{line}");
    }
    assert!(line("/v1/requests/marmalade").contains("POST <other> HTTP/1.1"));
}

#[test]
fn the_turn_times_breakpoint_resolution_even_without_a_usable_offset() {
    let marked = r#"{"model":"crucible","max_tokens":1,"system":[
        {"type":"text","text":"rules","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"hi"}]}"#;
    let plain = body("/v1/messages", 1, false, "");
    for family in ["breakpoints", ""] {
        let site = launch(&[("FAKE_SLOT_CONTEXTS", "2048")], vec![PIECE.to_owned(); 1024], family, false);
        for prompt in [marked, &plain] {
            let reply = read(send(site.addr, "POST", "/v1/messages", &LOCAL, prompt));
            assert_eq!(reply.status, 200, "{}", reply.body);
            assert!(!reply.body.contains("cache_breakpoint_s"));
        }
        let turns = site.lines("crucible_turn ");
        assert_eq!(turns.len(), 2);
        if family == "breakpoints" {
            assert!(matches!(
                turns[0].get("cache_breakpoint_s"),
                Some(Value::Float(s)) if *s >= 0.0 && s.is_finite()
            ));
        } else {
            assert!(turns[0].get("cache_breakpoint_s").is_none());
        }
        assert!(turns[1].get("cache_breakpoint_s").is_none());
    }
}

#[test]
fn the_list_follows_a_request_through_the_engine() {
    let site = site("2048", ".01", "1");
    assert!(site.list().is_empty());
    let chat = body("/v1/chat/completions", 150, true, "");
    let headers = [LOCAL[0], ("X-Client-Request-Id", "gateway-7")];
    let first = send(site.addr, "POST", "/v1/chat/completions", &headers, &chat);
    let one = || site.list().into_iter().next();
    until("a prompt in work", || one().is_some_and(|entry| int(&entry, "prefill_done") > 1));
    let entry = one().unwrap();
    assert_eq!(text(&entry, "state"), "prefilling");
    assert_eq!(text(&entry, "endpoint"), "/v1/chat/completions");
    assert!(matches!(entry.get("streamed"), Some(Value::Bool(true))));
    assert_eq!((int(&entry, "id"), int(&entry, "choices"), int(&entry, "completion_tokens")), (1, 1, 0));
    assert!((2..int(&entry, "prompt_tokens")).contains(&int(&entry, "prefill_done")));
    assert_eq!(text(&entry, "client_request_id"), "gateway-7");
    // The only slot is busy, so the next request waits.
    let (second, id) = site.begin("/v1/completions", &body("/v1/completions", 3, false, ""), "queued");
    assert_eq!(id, 2);
    let waiting = site.list().pop().unwrap();
    assert!(waiting.get("client_request_id").is_none());
    assert_eq!((int(&waiting, "prompt_tokens"), int(&waiting, "prefill_done")), (1, 0));
    until("tokens", || one().is_some_and(|entry| int(&entry, "completion_tokens") > 1));
    let entry = one().unwrap();
    assert_eq!((int(&entry, "id"), text(&entry, "state")), (1, "decoding"));
    assert_eq!(int(&entry, "prefill_done"), int(&entry, "prompt_tokens"));
    let tokens = int(&entry, "completion_tokens");
    let age = int(&entry, "age_ms");
    assert!(age > 0);
    until("more tokens", || one().is_some_and(|entry| int(&entry, "completion_tokens") > tokens));
    assert!(one().is_some_and(|entry| int(&entry, "age_ms") > age));
    // The reply ends after the request left the list.
    assert_eq!(read(first).status, 200);
    assert!(site.list().iter().all(|entry| int(entry, "id") != 1));
    assert_eq!(read(second).status, 200);
    assert!(site.list().is_empty());
    // The ID of the list is the ID of the log lines.
    let turns: Vec<i64> = site.lines("crucible_turn ").iter().map(|line| int(line, "request_id")).collect();
    assert_eq!(turns, [1, 2]);
    assert_eq!(site.cancel(1).status, 404);
    assert_eq!(site.lines("crucible_cancel ").len(), 0);
    site.drained();
}

#[test]
fn a_request_that_ends_early_leaves_the_list() {
    let site = site("2048", ".01", "4096");
    let (socket, id) = site.begin("/v1/completions", &body("/v1/completions", LONG, true, ""), "decoding");
    socket.shutdown(Shutdown::Both).unwrap();
    drop(socket);
    site.drained();
    let lines = site.lines("crucible_cancel ");
    assert_eq!(lines.iter().map(|line| int(line, "request_id")).collect::<Vec<_>>(), [id]);
    assert!(lines[0].get("reason").is_none(), "a client that left");
    assert_eq!(site.cancel(id).status, 404);
    // A prompt that does not fit the context gets its error after the request is in the list.
    let refused = body("/v1/completions", 5000, false, "");
    assert_eq!(read(send(site.addr, "POST", "/v1/completions", &LOCAL, &refused)).status, 400);
    assert!(site.list().is_empty());
}

#[test]
fn a_cancelled_request_in_the_queue_never_opens() {
    for stream in [false, true] {
        let site = site("2048", ".01", "4096");
        let (first, busy) = site.begin("/v1/completions", &body("/v1/completions", 100, false, ""), "decoding");
        let (second, id) = site.begin("/v1/completions", &body("/v1/completions", 5, stream, ""), "queued");
        let reply = site.cancel(id);
        assert_eq!(
            (reply.status, reply.body.as_str()),
            (200, format!(r#"{{"id": {id}, "status": "cancelled"}}"#).as_str())
        );
        assert!(reply.head.contains("Cache-Control: no-store"), "{}", reply.head);
        // The cancel removes the request, so each later answer is the same.
        assert_eq!(site.list().iter().map(|entry| int(entry, "id")).collect::<Vec<_>>(), [busy]);
        assert_eq!(site.cancel(id).status, 404);
        check_ended(&read(second), "/v1/completions", stream);
        let line = site.cancel_line(id);
        assert_eq!(int(&line, "completion_tokens"), 0);
        assert!(matches!(line.get("streamed"), Some(Value::Bool(sent)) if *sent == stream));
        assert_eq!(read(first).status, 200);
        site.drained();
        assert_eq!(site.opened(), 1);
    }
}

/// A caller that got no byte gets a 499. A caller with an open stream gets one error, and the stream ends.
fn check_ended(reply: &Reply, path: &str, stream: bool) {
    let case = format!("{path} {stream} {}{}", reply.head, reply.body);
    assert_eq!(reply.body.matches("The request was cancelled.").count(), 1, "{case}");
    if stream {
        assert_eq!(reply.status, 200, "{case}");
        assert!(!reply.body.contains("finish_reason\": \"stop"), "{case}");
        if matches!(path, "/v1/completions" | "/v1/chat/completions") {
            assert!(reply.body.ends_with("data: [DONE]\n\n"), "{case}");
        }
    } else {
        assert!(reply.head.starts_with("HTTP/1.1 499 Client Closed Request"), "{case}");
        assert_eq!(reply.error("message").as_deref(), Some("The request was cancelled."), "{case}");
    }
}

#[test]
fn a_cancel_frees_the_slot_of_a_prompt() {
    for stream in [false, true] {
        let site = site("2048", ".01", "1");
        let chat = body("/v1/chat/completions", 5, stream, "");
        let (socket, id) = site.begin("/v1/chat/completions", &chat, "prefilling");
        assert_eq!(site.cancel(id).status, 200);
        check_ended(&read(socket), "/v1/chat/completions", stream);
        assert_eq!(int(&site.cancel_line(id), "completion_tokens"), 0);
        site.drained();
        // The free slot serves the next request.
        let next = body("/v1/completions", 3, false, "");
        assert_eq!(read(send(site.addr, "POST", "/v1/completions", &LOCAL, &next)).status, 200);
    }
}

#[test]
fn a_cancel_ends_an_answer_on_each_api() {
    std::thread::scope(|scope| {
        for path in ["/v1/completions", "/v1/chat/completions", "/v1/responses", "/v1/messages"] {
            for stream in [false, true] {
                scope.spawn(move || {
                    let site = site("2048", ".01", "4096");
                    let (socket, id) = site.begin(path, &body(path, LONG, stream, ""), "decoding");
                    until("tokens", || site.list().iter().any(|entry| int(entry, "completion_tokens") > 2));
                    assert_eq!(site.cancel(id).status, 200);
                    check_ended(&read(socket), path, stream);
                    let line = site.cancel_line(id);
                    assert!((3..LONG as i64).contains(&int(&line, "completion_tokens")), "{path} {stream}");
                    assert!(matches!(line.get("streamed"), Some(Value::Bool(sent)) if *sent == stream));
                    site.drained();
                });
            }
        }
    });
}

/// The CPU engine ends a lease after two tokens. Keep those tokens and resume only the balance.
#[test]
fn an_implicit_decode_dead_end_keeps_the_reply() {
    let path = "/v1/chat/completions";
    let tools = r#", "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}], "parallel_tool_calls":false"#;
    let engine = [
        ("FAKE_SLOT_CONTEXTS", "4096"),
        ("FAKE_QWEN4_PRO", "1"),
        ("FAKE_DEAD_END", "1010"),
        ("FAKE_DEAD_END_AFTER", "2"),
    ];
    for stream in [false, true] {
        let pieces = (0..1280).map(|i| format!("[{i}]")).collect();
        let site = launch(&engine, pieces, "nemochonk", false);
        let usage = if stream { r#", "stream_options":{"include_usage":true}"# } else { "" };
        let request = body(path, 8, stream, &format!("{tools}{usage}"));
        let reply = read(send(site.addr, "POST", path, &LOCAL, &request));
        assert_eq!(reply.status, 200, "{}", reply.body);
        let packets = if stream {
            assert!(reply.body.trim_end().ends_with("data: [DONE]"), "{}", reply.body);
            reply
                .body
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| pyjson::loads(line).unwrap())
                .collect()
        } else {
            vec![reply.json()]
        };
        assert!(packets.iter().all(|p| p.get("error").is_none()), "{}", reply.body);
        let reasons: Vec<_> = packets
            .iter()
            .filter_map(|p| p.get("choices")?.as_list()?.first()?.get("finish_reason")?.as_str())
            .collect();
        assert_eq!(reasons, ["length"]);
        let field = if stream { "delta" } else { "message" };
        let content: String = packets
            .iter()
            .filter_map(|p| p.get("choices")?.as_list()?.first()?.get(field)?.get("content")?.as_str())
            .collect();
        assert_eq!(content, "[1011][1012][1013][1014][1015][1016][1017][1018]");
        assert_eq!(int(packets.last().unwrap().get("usage").unwrap(), "completion_tokens"), 8);
        site.drained();
        let opens: Vec<_> = site
            .scratch
            .read("commands")
            .lines()
            .map(|line| pyjson::loads(line).unwrap())
            .filter(|cmd| text(cmd, "op") == "open")
            .collect();
        assert_eq!(opens.len(), 2);
        let first = opens[0].get("request").unwrap();
        assert_eq!(int(first.get("constraint").unwrap(), "implicit"), 1);
        let next = opens[1].get("request").unwrap();
        assert!(next.get("constraint").is_none() && next.get("constraint_from").is_none());
        assert_eq!(int(next, "max_tokens"), 6);
        let mut ids = first.get("ids").unwrap().as_list().unwrap().to_vec();
        ids.extend([Value::Int(1011), Value::Int(1012)]);
        assert!(crucible_chat::value::py_eq(next.get("ids").unwrap(), &Value::List(ids)));
    }
}

/// Issue #481: the engine writes one line of an argument again and again. The server stops it long before max_tokens. The
/// only slot then serves the next request, and the list is empty.
#[test]
fn a_looped_tool_call_frees_its_slot() {
    const MOST: usize = 6000;
    let tools = r#","tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]"#;
    // The prompt ends with a line end (ID 10), and the engine counts up from there.
    let mut pieces = vec![PIECE.to_owned(); 1024];
    pieces[11] = "<tool_call>\n<function=read>\n<parameter=path>\n".into();
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        for stream in [false, true] {
            let case = format!("{path} {stream}");
            let engine = [("FAKE_SLOT_CONTEXTS", "16384"), ("FAKE_LOOP", "1:20")];
            let site = launch(&engine, pieces.clone(), "qwen4", false);
            let call = match path {
                "/v1/responses" => tools.replace(r#""function":{"#, "").replace("}}}]", "}}]"),
                "/v1/messages" => r#","tools":[{"name":"read","input_schema":{"type":"object"}}]"#.into(),
                _ => tools.to_string(),
            };
            let looped = send(site.addr, "POST", path, &LOCAL, &body(path, MOST, stream, &call));
            let next = send(site.addr, "POST", "/v1/completions", &LOCAL, &body("/v1/completions", 3, false, ""));
            let reply = read(looped);
            assert_eq!(reply.status, 200, "{case} {}{}", reply.head, reply.body);
            assert_eq!(read(next).status, 200, "{case}");
            site.drained();
            let guard = site.lines("crucible_tool_loop_guard ");
            assert_eq!(guard.len(), 1, "{case}");
            let tokens = 1 + crate::tool_loop::MIN_SPAN;
            assert_eq!((int(&guard[0], "period"), int(&guard[0], "completion_tokens")), (20, tokens as i64), "{case}");
            let errors = site.lines("crucible_error ");
            assert_eq!(errors.len(), 1, "{case}");
            assert_eq!(text(&errors[0], "invalid"), "tool_call_loop", "{case}");
            assert_eq!(int(&errors[0], "request_id"), int(&guard[0], "request_id"), "{case}");
            assert!(site.lines("crucible_cancel ").is_empty(), "{case}: the client did not cancel");
            let steps = site.scratch.read("commands").lines().filter(|line| line.contains("step")).count();
            assert!((tokens / 8..MOST - 1000).contains(&steps), "{case}: {steps} steps");
        }
    }
}

/// A client that leaves, or a cancel, before the limit: the guard has no part in it.
#[test]
fn a_cancel_inside_a_looped_tool_call_is_a_plain_cancel() {
    let tools = r#","tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]"#;
    let mut pieces = vec![PIECE.to_owned(); 1024];
    pieces[11] = "<tool_call>\n<function=read>\n<parameter=path>\n".into();
    for leaves in [false, true] {
        let engine = [("FAKE_SLOT_CONTEXTS", "16384"), ("FAKE_LOOP", "1:20"), ("FAKE_DELAY", ".005")];
        let site = launch(&engine, pieces.clone(), "qwen4", false);
        let path = "/v1/chat/completions";
        let (socket, id) = site.begin(path, &body(path, 6000, false, tools), "decoding");
        until("tokens", || site.list().iter().any(|entry| int(entry, "completion_tokens") > 50));
        if leaves {
            socket.shutdown(Shutdown::Both).unwrap();
        } else {
            assert_eq!(site.cancel(id).status, 200);
            check_ended(&read(socket), path, false);
        }
        site.drained();
        assert_eq!(site.lines("crucible_cancel ").len(), 1);
        assert!(site.lines("crucible_tool_loop_guard ").is_empty() && site.lines("crucible_error ").is_empty());
    }
}

#[test]
fn a_cancel_ends_all_choices_with_one_line() {
    for stream in [false, true] {
        let site = site("2048,2048", ".01", "4096");
        let both = body("/v1/completions", LONG, stream, r#","n":2"#);
        let (socket, id) = site.begin("/v1/completions", &both, "decoding");
        until("tokens", || site.list().iter().any(|entry| int(entry, "completion_tokens") > 4));
        assert_eq!(int(&site.list()[0], "choices"), 2);
        assert_eq!(site.list().len(), 1);
        assert_eq!(site.cancel(id).status, 200);
        check_ended(&read(socket), "/v1/completions", stream);
        assert!(int(&site.cancel_line(id), "completion_tokens") > 4);
        assert_eq!(site.lines("crucible_cancel ").len(), 1);
        site.drained();
    }
}

/// Cancels, clients that leave and short answers at the same time. Each 200 has one cancel line, each line of the API
/// has one 200, and nothing stays in the list or in the engine.
#[test]
fn cancels_races_with_the_end_of_a_request() {
    const ROUNDS: usize = 12;
    const CLIENTS: usize = 6;
    let site = site("2048,2048,2048", ".0005", "8");
    let accepted = std::sync::Mutex::new(vec![]);
    let start = Barrier::new(CLIENTS + 2);
    let live = std::sync::atomic::AtomicUsize::new(CLIENTS);
    std::thread::scope(|scope| {
        for client in 0..CLIENTS {
            let (site, start, live) = (&site, &start, &live);
            scope.spawn(move || {
                start.wait();
                for round in 0..ROUNDS {
                    let seed = client * ROUNDS + round;
                    let extra = if seed % 4 == 3 { r#","n":2"# } else { "" };
                    let one = body("/v1/completions", 1 + seed * 7 % 40, seed.is_multiple_of(2), extra);
                    let socket = send(site.addr, "POST", "/v1/completions", &LOCAL, &one);
                    if seed % 3 == 2 {
                        std::thread::sleep(Duration::from_millis((seed % 11) as u64));
                        drop(socket);
                    } else {
                        let reply = read(socket);
                        assert!(matches!(reply.status, 200 | 499), "{}{}", reply.head, reply.body);
                    }
                }
                live.fetch_sub(1, Ordering::SeqCst);
            });
        }
        for _ in 0..2 {
            let (site, start, live, accepted) = (&site, &start, &live, &accepted);
            scope.spawn(move || {
                start.wait();
                while live.load(Ordering::SeqCst) > 0 {
                    for id in site.list().iter().map(|entry| int(entry, "id")).filter(|id| id % 3 != 0) {
                        match site.cancel(id).status {
                            200 => accepted.lock().unwrap().push(id),
                            status => assert_eq!(status, 404),
                        }
                    }
                }
            });
        }
    });
    site.drained();
    let mut accepted = accepted.into_inner().unwrap();
    accepted.sort_unstable();
    assert!(!accepted.is_empty());
    let logged = |api: bool| {
        let lines = site.lines("crucible_cancel ").into_iter().filter(|line| line.get("reason").is_some() || !api);
        let mut ids: Vec<i64> = lines.map(|line| int(&line, "request_id")).collect();
        ids.sort_unstable();
        ids
    };
    // Nobody reads the reply of a client that left, so its cancel line can come after the last client.
    until("the cancel lines", || logged(true).len() >= accepted.len());
    assert_eq!(logged(true), accepted);
    let all = logged(false);
    assert!(all.windows(2).all(|two| two[0] < two[1]), "one line for each request: {all:?}");
}

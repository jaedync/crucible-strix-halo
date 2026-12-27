//! A capped thought ends in the open engine slot. The client must see the same reply as from a new request.
use super::Recorder;
use crate::api::ServerDefaults;
use crate::error::Res;
use crate::listener::Server;
use crate::request::Request;
use crate::sched::testkit::{fake_options, start, wait_for, Scratch};
use crate::service::{Service, ServiceOptions};
use crate::traits::{StreamState, Tokenizer};
use crate::Value;
use crucible_chat::pyjson;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{atomic::Ordering, Arc, Mutex};
use std::time::Duration;

const PROMPT: [i64; 6] = [5, 5, 5, 5, 5, 100];
const CLOSE: [i64; 2] = [900, 901];

/// The fixture counts up from the last prompt token, so each token ID names its place in the reply.
struct Counting {
    /// The model ends its thought with this token.
    natural: i64,
    /// The handler asks for the close tokens while the engine holds the slot. The test lets it go on.
    gate: Option<Gate>,
}

struct Gate {
    held: Mutex<Sender<()>>,
    go: Mutex<Receiver<()>>,
}

impl Counting {
    fn text(&self, id: i64) -> String {
        match id {
            900 => " Time is up. ".into(),
            id if id == CLOSE[1] || id == self.natural => "</think>".into(),
            id => format!("w{id} "),
        }
    }
}

impl Tokenizer for Counting {
    fn is_stop(&self, _: i64) -> Res<bool> {
        Ok(false)
    }
    fn has(&self, name: &str) -> bool {
        name == "think_close_ids"
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        if let Some(gate) = &self.gate {
            gate.held.lock().unwrap().send(()).unwrap();
            gate.go.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
        }
        Ok(CLOSE.to_vec())
    }
    fn flag(&self, _: &str) -> bool {
        false
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(PROMPT.to_vec())
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.text(token))
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.text(id)).collect())
    }
}

struct Reply {
    /// The bodies without IDs and times.
    bodies: Vec<String>,
    ops: Vec<String>,
    /// The request of the last open or append, without its seed.
    last_request: String,
    busy: i64,
}

/// IDs and times differ between two runs of the same request.
fn scrub(value: &Value) -> Value {
    match value {
        Value::Dict(fields) => Value::Dict(
            fields
                .iter()
                .filter(|(key, _)| {
                    !["id", "item_id", "created", "created_at", "completed_at", "seed", "timings"]
                        .contains(&key.as_str())
                })
                .map(|(key, value)| (key.clone(), scrub(value)))
                .collect(),
        ),
        Value::List(items) => Value::List(items.iter().map(scrub).collect()),
        other => other.clone(),
    }
}

fn exchange(append: &str, path: &str, body: &str, natural: i64, limits: (i64, i64)) -> Reply {
    run(append, path, body, Counting { natural, gate: None }, limits, |mut socket| {
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        response
    })
}

fn run(
    append: &str,
    path: &str,
    body: &str,
    tokenizer: Counting,
    (room, spec): (i64, i64),
    client: impl FnOnce(TcpStream) -> String,
) -> Reply {
    let scratch = Scratch::new();
    // A client that leaves is seen between two events, so its engine must not finish the answer first.
    let delay = if tokenizer.gate.is_some() { "0.2" } else { "0" };
    let mut options = fake_options(&[
        ("FAKE_COMMAND_LOG", &scratch.file("commands")),
        ("FAKE_APPEND", append),
        ("FAKE_DELAY", delay),
    ]);
    options.output_timeout = 30.0;
    let started = start(options);
    let service = Service::new(
        started.backend.clone(),
        Arc::new(tokenizer),
        ServiceOptions {
            thinking_answer_room: Some(room),
            min_thinking_tokens: 1,
            defaults: ServerDefaults { spec, ..Default::default() },
            ..Default::default()
        },
        None,
        None,
        Arc::new(Recorder::default()),
    );
    let server = Server::new(Arc::new(service));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let running = server.clone();
    let handle = std::thread::spawn(move || running.serve(listener));
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(
        socket,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let response = client(socket);
    wait_for("an idle engine", || started.backend.counts().0 == 0);
    server.stop.store(true, Ordering::SeqCst);
    handle.join().unwrap();
    let payload = match response.split_once("\r\n\r\n") {
        Some((head, payload)) => {
            assert!(head.starts_with("HTTP/1.1 200 "), "{response}");
            payload
        }
        None => "",
    };
    let lines: Vec<&str> = payload.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
    let lines = if lines.is_empty() && !payload.is_empty() { vec![payload] } else { lines };
    let bodies = lines
        .iter()
        .filter(|line| **line != "[DONE]")
        .map(|line| pyjson::dumps(&scrub(&pyjson::loads(line).unwrap())))
        .collect();
    let commands: Vec<Value> = scratch.read("commands").lines().map(|line| pyjson::loads(line).unwrap()).collect();
    let ops = commands.iter().map(|c| c.get("op").and_then(Value::as_str).unwrap().to_string()).collect();
    let last_request = commands.iter().filter_map(|c| c.get("request")).next_back().map(scrub);
    let last_request = pyjson::dumps(&last_request.unwrap());
    let busy = started.backend.counts().0;
    Reply { bodies, ops, last_request, busy }
}

fn count(reply: &Reply, op: &str) -> usize {
    reply.ops.iter().filter(|o| *o == op).count()
}

const APIS: [(&str, &str); 3] = [
    ("/v1/chat/completions", r#""messages":[{"role":"user","content":"Go"}],"enable_thinking":true,"max_tokens""#),
    ("/v1/responses", r#""input":"Go","enable_thinking":true,"max_output_tokens""#),
    ("/v1/messages", r#""messages":[{"role":"user","content":"Go"}],"enable_thinking":true,"max_tokens""#),
];

#[test]
fn every_api_gets_the_same_reply_from_an_append() {
    std::thread::scope(|scope| {
        for (path, fields) in APIS {
            scope.spawn(move || check_api(path, fields));
        }
    });
}

fn check_api(path: &str, fields: &str) {
    // The natural close: none, before the cap, on the cap.
    for (natural, closes) in [(-1, true), (103, false), (104, false)] {
        for (stream, spec) in [(false, 0), (false, 3), (true, 0), (true, 3)] {
            let body = format!(r#"{{"model":"crucible",{fields}:14,"temperature":0,"stream":{stream}}}"#);
            let old = exchange("", path, &body, natural, (10, spec));
            let case = format!("{path} natural={natural} stream={stream} spec={spec}");
            assert_eq!((count(&old, "open"), count(&old, "append")), (1 + usize::from(closes), 0), "{case}");
            let all = old.bodies.concat();
            assert_eq!(all.contains("Time is up."), closes, "{case} {all}");
            for mode in ["1", "refuse"] {
                let new = exchange(mode, path, &body, natural, (10, spec));
                assert_eq!(new.bodies, old.bodies, "{case} {mode}");
                assert_eq!(new.busy, 0);
                if closes {
                    // The engine gets the same request in the held slot as in a new one.
                    assert_eq!(new.last_request, old.last_request, "{case} {mode}");
                }
                if mode == "1" {
                    // One slot for the whole reply. The answer or the natural close takes one append.
                    assert_eq!((count(&new, "open"), count(&new, "close")), (1, 0), "{case} {:?}", new.ops);
                    assert_eq!(count(&new, "append"), 1, "{case} {:?}", new.ops);
                } else if closes {
                    assert_eq!((count(&new, "open"), count(&new, "close")), (2, 1), "{case} {:?}", new.ops);
                }
            }
        }
    }
}

/// The client leaves while the engine holds the slot: the slot is free again, and no answer runs.
#[test]
fn a_client_that_leaves_a_held_slot_frees_it() {
    for (path, fields) in APIS {
        for stream in [false, true] {
            let body = format!(r#"{{"model":"crucible",{fields}:14,"stream":{stream}}}"#);
            let (held, is_held) = channel();
            let (go, wait) = channel();
            let gate = Some(Gate { held: Mutex::new(held), go: Mutex::new(wait) });
            let reply = run("1", path, &body, Counting { natural: -1, gate }, (10, 0), |socket| {
                is_held.recv_timeout(Duration::from_secs(10)).unwrap();
                socket.shutdown(Shutdown::Both).unwrap();
                drop(socket);
                go.send(()).unwrap();
                String::new()
            });
            assert_eq!(reply.busy, 0, "{path} {stream}");
            assert_eq!((count(&reply, "open"), count(&reply, "close")), (1, 1), "{path} {stream} {:?}", reply.ops);
        }
    }
}

/// The API cancels the request while the engine holds the slot: the slot is free again, and no answer runs.
#[test]
fn an_api_cancel_of_a_held_slot_frees_it() {
    for (path, fields) in APIS {
        for stream in [false, true] {
            let body = format!(r#"{{"model":"crucible",{fields}:14,"stream":{stream}}}"#);
            let (held, is_held) = channel();
            let (go, wait) = channel();
            let gate = Some(Gate { held: Mutex::new(held), go: Mutex::new(wait) });
            let reply = run("1", path, &body, Counting { natural: -1, gate }, (10, 0), |mut socket| {
                is_held.recv_timeout(Duration::from_secs(10)).unwrap();
                let mut other = TcpStream::connect(socket.peer_addr().unwrap()).unwrap();
                let cancel = "POST /v1/requests/1/cancel HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
                other.write_all(cancel.as_bytes()).unwrap();
                let mut answer = String::new();
                other.read_to_string(&mut answer).unwrap();
                assert!(answer.starts_with("HTTP/1.1 200 "), "{answer}");
                go.send(()).unwrap();
                let mut response = String::new();
                socket.read_to_string(&mut response).unwrap();
                assert_eq!(response.matches("The request was cancelled.").count(), 1, "{response}");
                String::new()
            });
            assert_eq!((reply.busy, count(&reply, "append")), (0, 0), "{path} {stream} {:?}", reply.ops);
        }
    }
}

#[test]
fn a_close_without_answer_room_frees_the_held_slot() {
    // S2-F2: thinking_answer_room=1 upgrades to 2 and shortens the close to the end token, so max_tokens=5 leaves 1 answer token.
    let body_five =
        r#"{"model":"crucible","messages":[{"role":"user","content":"Go"}],"enable_thinking":true,"max_tokens":5}"#;
    let old = exchange("", "/v1/chat/completions", body_five, -1, (1, 0));
    let new = exchange("1", "/v1/chat/completions", body_five, -1, (1, 0));
    assert_eq!(new.bodies, old.bodies);
    assert_eq!((count(&new, "open"), count(&new, "append"), count(&new, "close")), (1, 1, 0), "{:?}", new.ops);

    // At max_tokens=2 with explicit thinking_budget=1 (so min_thinking_tokens=1 does not skip thinking),
    // one thinking token plus the shortened end token leaves zero room for an answer: free the held slot.
    let body_two =
        r#"{"model":"crucible","messages":[{"role":"user","content":"Go"}],"enable_thinking":true,"max_tokens":2,"thinking_budget":1}"#;
    let old2 = exchange("", "/v1/chat/completions", body_two, -1, (1, 0));
    let new2 = exchange("1", "/v1/chat/completions", body_two, -1, (1, 0));
    assert_eq!(new2.bodies, old2.bodies);
    assert_eq!((count(&new2, "open"), count(&new2, "append"), count(&new2, "close")), (1, 0, 1), "{:?}", new2.ops);
}

//! Replay the traces of httpListenerConn.qnt on the real listener, handler and loopback sockets, one action at a time.
//!
//! Each connection has its own thread, as in the server. The thread stops at the `step` calls of listener.rs and at the
//! calls into the key gate, the backend and the job. The trace says when it goes on. After each action, the slots, the
//! line, the entries, the sockets, the jobs and the replies must be those of the model.
use super::tests::{is_cut, QuietLog, TestTokenizer};
use super::*;
use crate::conn::Headers;
use crate::error::{ApiError, Fail, Res};
use crate::pyval::TEST_MONOTONIC;
use crate::request::Request;
use crate::service::{KeyGate, ServiceOptions};
use crate::traits::{Backend, Job, JobRef};
use crucible_chat::{pyjson, Dict, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::net::SocketAddr;
use std::os::fd::{AsRawFd, FromRawFd};
use std::thread::JoinHandle;

const SCRIPTED: &str = "scripted panic";
const WAIT: Duration = Duration::from_secs(20);
const BODY: &str = r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":4,"enable_thinking":false}"#;
/// Bytes after the body: an empty line, as old clients send it, and the next request.
const EXTRA: &str = "\r\nGET /health HTTP/1.1\r\nHost: a\r\n\r\n";

enum Go {
    On,
    /// The last event of the job. With `looks`, it comes POLL_SECONDS after the last look at the client.
    Done {
        looks: bool,
    },
    Panic,
}

#[derive(Default)]
struct State {
    /// The stop of the thread, or "" while it runs.
    at: &'static str,
    go: Option<Go>,
    /// Let the thread run to its end.
    free: bool,
    job: Option<Arc<Probe>>,
}

#[derive(Default)]
struct Pad {
    state: Mutex<State>,
    cv: Condvar,
}

thread_local!(static PAD: RefCell<Option<Arc<Pad>>> = const { RefCell::new(None) });

fn pad() -> Option<Arc<Pad>> {
    PAD.with_borrow(Clone::clone)
}

fn stop(at: &'static str) -> Go {
    pad().map_or(Go::On, |pad| pad.park(at))
}

/// A thread of a replay stops here. The model has a segment border at each one.
pub(super) fn step(at: &'static str) {
    stop(at);
}

/// The trace decides when the time of a waiter is over.
pub(super) fn wait_limit(seconds: f64) -> f64 {
    if pad().is_some() {
        0.0
    } else {
        seconds
    }
}

impl Pad {
    fn park(&self, at: &'static str) -> Go {
        let mut state = self.state.lock().unwrap();
        state.at = at;
        self.cv.notify_all();
        let mut state = self.cv.wait_while(state, |s| s.go.is_none() && !s.free).unwrap();
        state.at = "";
        state.go.take().unwrap_or(Go::Done { looks: false })
    }
    fn wait(&self) -> &'static str {
        let state = self.state.lock().unwrap();
        let (state, late) = self.cv.wait_timeout_while(state, WAIT, |s| s.at.is_empty() || s.go.is_some()).unwrap();
        assert!(!late.timed_out(), "the thread reaches no stop");
        state.at
    }
    /// Let the thread run to its end.
    fn open(&self) {
        self.state.lock().unwrap().free = true;
        self.cv.notify_all();
    }

    fn go(&self, go: Go) -> &'static str {
        let mut state = self.state.lock().unwrap();
        assert_ne!(state.at, "exited", "the thread has ended");
        state.go = Some(go);
        self.cv.notify_all();
        drop(state);
        self.wait()
    }
}

/// The last thing of a thread, also when it unwinds.
struct Exit(Arc<Pad>);

impl Drop for Exit {
    fn drop(&mut self) {
        self.0.state.lock().unwrap_or_else(|e| e.into_inner()).at = "exited";
        self.0.cv.notify_all();
    }
}

#[derive(Default)]
struct Probe(AtomicBool);

impl Job for Probe {
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        match stop("wait") {
            Go::On => Ok(None),
            Go::Done { looks } => {
                let now = monotonic();
                TEST_MONOTONIC.set(Some(if looks { now + tunables::get().poll_seconds } else { now }));
                Ok(Some(Value::Dict(crate::dict! {
                    "event" => "done", "finish_reason" => "stop", "prompt_tokens" => 3, "completion_tokens" => 0
                })))
            }
            Go::Panic => std::panic::resume_unwind(Box::new(SCRIPTED)),
        }
    }
    fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

struct Engine;

impl Backend for Engine {
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        unreachable!("the handler uses submit_checked")
    }
    /// A copy of the rule of check_submission (sched/batch_backend.rs): a caller that left gets no job. The tests of the
    /// real queue are `cancelled_submission_*` in that file.
    fn submit_checked(&self, _: &[i64], _: &Request, _: &Dict, gone: &mut dyn FnMut() -> bool) -> Res<JobRef> {
        stop("submit");
        if gone() {
            return Err(Fail::Gone("BrokenPipeError"));
        }
        let job = Arc::new(Probe::default());
        pad().expect("a thread of the replay").state.lock().unwrap().job = Some(job.clone());
        Ok(job)
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
}

struct Key;

impl KeyGate for Key {
    fn check(&self, headers: &Headers) -> Result<(), ApiError> {
        stop("auth");
        match headers.get("Authorization") {
            Some("Bearer good") => Ok(()),
            _ => Err(ApiError::status("A valid API key is required.", 401)),
        }
    }
}

// The ITF form of a state.
fn get<'v>(value: &'v Value, key: &str) -> &'v Value {
    value.get(key).unwrap_or_else(|| panic!("no {key} in {}", pyjson::dumps(value)))
}

fn number(value: &Value) -> usize {
    get(value, "#bigint").as_str().unwrap().parse().unwrap()
}

fn numbers(value: &Value) -> Vec<usize> {
    value.as_list().unwrap().iter().map(number).collect()
}

fn text<'v>(value: &'v Value, key: &str) -> &'v str {
    get(value, key).as_str().unwrap()
}

fn yes(value: &Value, key: &str) -> bool {
    matches!(get(value, key), Value::Bool(true))
}

fn action(step: &Value) -> &str {
    text(step, "mbt::actionTaken")
}

fn pick<'v>(step: &'v Value, key: &str) -> &'v Value {
    get(get(get(step, "mbt::nondetPicks"), key), "value")
}

/// The connections of a state, from number 1.
fn conns(step: &Value) -> Vec<&Value> {
    let pairs = get(get(step, "conns"), "#map").as_list().unwrap();
    let mut pairs: Vec<_> = pairs.iter().map(|pair| pair.as_list().unwrap()).map(|p| (number(&p[0]), &p[1])).collect();
    pairs.sort_by_key(|pair| pair.0);
    pairs.into_iter().map(|pair| pair.1).collect()
}

/// A loopback client at 127.0.0.`host`.
fn connect(server: SocketAddr, host: u8) -> TcpStream {
    // SAFETY: a new socket that the stream owns from here on.
    let stream = unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        assert!(fd >= 0);
        TcpStream::from_raw_fd(fd)
    };
    let place = |host: u8, port: u16| libc::sockaddr_in {
        sin_family: libc::AF_INET as libc::sa_family_t,
        sin_port: port.to_be(),
        sin_addr: libc::in_addr { s_addr: u32::from_ne_bytes([127, 0, 0, host]) },
        sin_zero: [0; 8],
    };
    let (here, there) = (place(host, 0), place(1, server.port()));
    let size = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
    // SAFETY: two valid IPv4 addresses and their size.
    unsafe {
        assert_eq!(libc::bind(stream.as_raw_fd(), (&raw const here).cast(), size), 0);
        assert_eq!(libc::connect(stream.as_raw_fd(), (&raw const there).cast(), size), 0);
    }
    stream.set_read_timeout(Some(WAIT)).unwrap();
    stream
}

/// The bytes that the server did not read yet.
fn unread(side: &TcpStream) -> usize {
    let mut count: libc::c_int = 0;
    // SAFETY: FIONREAD writes one int.
    assert_eq!(unsafe { libc::ioctl(side.as_raw_fd(), libc::FIONREAD, &mut count) }, 0);
    count as usize
}

fn arrived(side: &TcpStream, bytes: usize) {
    let start = std::time::Instant::now();
    while unread(side) < bytes {
        assert!(start.elapsed() < WAIT, "the bytes do not arrive");
        std::thread::yield_now();
    }
}

struct Run {
    pad: Arc<Pad>,
    client: TcpStream,
    /// The server side of the connection, for a look at its state.
    side: TcpStream,
    thread: Option<JoinHandle<()>>,
    /// The place in Slots and the key in Deadlines and Unkeyed.
    ticket: u64,
    id: u64,
    answered: bool,
    /// The trace had the panic of this handler.
    scripted: bool,
}

/// Another thread holds the lock now.
fn held<T>(lock: &Mutex<T>) -> bool {
    matches!(lock.try_lock(), Err(std::sync::TryLockError::WouldBlock))
}

/// Go on to the next stop of the model. The stops before it are inside one locked step, so their locks must be held.
fn go_on(pad: &Pad, server: &Server) -> &'static str {
    loop {
        match pad.go(Go::On) {
            "room" => assert!(held(&server.slots.state), "a slot can become free before the waiter chooses a victim"),
            "cut" => {
                let items = &server.unkeyed.as_ref().unwrap().items;
                assert!(held(items), "a connection without an entry has an open socket");
            }
            at => return at,
        }
    }
}

struct Replay<'t> {
    server: Arc<Server>,
    listener: TcpListener,
    runs: Vec<Run>,
    steps: &'t [Value],
}

/// A server with a key file, `slots` connections and `places` in the line.
fn server(slots: usize, places: usize) -> Arc<Server> {
    let service = Service::new(
        Arc::new(Engine),
        Arc::new(TestTokenizer),
        ServiceOptions::default(),
        Some(Arc::new(Key)),
        None,
        Arc::new(QuietLog),
    );
    Arc::new(Server {
        service: Arc::new(service),
        slots: Slots::new(slots),
        waiters: Slots::new(places),
        // The trace runs the work of the http-deadlines thread.
        deadlines: Arc::new(Deadlines { started: AtomicBool::new(true), ..Default::default() }),
        unkeyed: Some(Unkeyed { per_address_override: Some(1), ..Default::default() }),
        next_id: AtomicU64::new(1),
        stop: AtomicBool::new(false),
        alive_at: AtomicU64::new(0),
        tunables_override: None,
    })
}

impl<'t> Replay<'t> {
    fn new(steps: &'t [Value]) -> Replay<'t> {
        let start = |key| number(get(&steps[0], key));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        Replay { server: server(start("free"), start("places")), listener, runs: vec![], steps }
    }

    /// What a later action of connection `c` picks. The client sends its key and has its address before that action.
    fn later(&self, name: &str, c: usize, key: &str) -> Option<&'t Value> {
        let found = self.steps.iter().skip(1).find(|s| action(s) == name && number(pick(s, "c")) == c);
        found.map(|step| pick(step, key))
    }

    fn accept(&mut self, spawned: bool) {
        let host = self.later("begin", self.runs.len() + 1, "address").map_or(1, number);
        let client = connect(self.listener.local_addr().unwrap(), host as u8);
        let (stream, _) = self.listener.accept().unwrap();
        let side = stream.try_clone().unwrap();
        let (pad, ticket) = (Arc::<Pad>::default(), self.server.slots.lock().next_ticket);
        let (mut thread, place) = (None, pad.clone());
        self.server.dispatch_accepted_with(stream, |task| {
            if !spawned {
                return Err(std::io::Error::other("no thread"));
            }
            thread = Some(std::thread::spawn(move || {
                let _exit = Exit(place.clone());
                PAD.set(Some(place));
                // The time of this thread stands still, so a slow machine changes nothing. Full seconds keep sums exact.
                TEST_MONOTONIC.set(Some(monotonic().floor()));
                step("spawned");
                task();
            }));
            Ok(())
        });
        self.runs.push(Run { pad, client, side, thread, ticket, id: 0, answered: false, scripted: false });
    }

    /// Run the code that the action stands for.
    fn act(&mut self, step: &Value) {
        let name = action(step);
        if matches!(name, "settled" | "step" | "") {
            return;
        }
        if name == "accept" {
            self.accept(matches!(pick(step, "spawned"), Value::Bool(true)));
            if text(conns(step)[self.runs.len() - 1], "pc") == "begin" {
                let pad = &self.runs[self.runs.len() - 1].pad;
                assert_eq!((pad.wait(), pad.go(Go::On)), ("spawned", "begin"));
            }
            return;
        }
        let c = number(pick(step, "c"));
        let good = matches!(self.later("auth", c, "good"), None | Some(Value::Bool(true)));
        let server = self.server.clone();
        let run = &mut self.runs[c - 1];
        match name {
            "evict" | "take" | "giveUp" | "leaveLine" | "readHead" | "readBody" | "submit" | "poll" | "clean"
            | "release" => {
                go_on(&run.pad, &server);
            }
            "begin" => {
                run.id = server.next_id.load(Ordering::SeqCst);
                go_on(&run.pad, &server);
                // Only `age` makes an entry old.
                set_time(&server, run.id, f64::INFINITY);
            }
            "auth" => {
                // post_body and read_body each check the key (handler.rs). A connection that the server cut ends before
                // the second check.
                if run.pad.go(Go::On) == "body" && !is_cut(&run.side) {
                    assert_eq!((run.pad.go(Go::On), run.pad.go(Go::On)), ("auth", "body"));
                }
            }
            "finish" => {
                let looks = matches!(pick(step, "looks"), Value::Bool(true));
                run.pad.go(Go::Done { looks });
            }
            "panic" => {
                run.scripted = true;
                run.pad.go(Go::Panic);
            }
            "expire" => {
                server.deadlines.map.lock().unwrap().get_mut(&run.id).expect("a deadline").0 = f64::NEG_INFINITY;
                server.deadlines.expire(f64::NEG_INFINITY);
            }
            "age" => set_time(&server, run.id, f64::NEG_INFINITY),
            "send" => {
                let head = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer {}\r\n\
                     Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    if good { "good" } else { "bad" },
                    BODY.len()
                );
                let body = |extra| if extra { [BODY, EXTRA].concat() } else { BODY.into() };
                let conn = conns(step)[c - 1];
                let bytes = if number(get(conn, "sent")) == 1 { head } else { body(yes(conn, "extra")) };
                let before = unread(&run.side);
                run.client.write_all(bytes.as_bytes()).unwrap();
                arrived(&run.side, before + bytes.len());
            }
            "more" => {
                let before = unread(&run.side);
                run.client.write_all(EXTRA.as_bytes()).unwrap();
                arrived(&run.side, before + EXTRA.len());
            }
            "hangUp" => {
                run.client.shutdown(Shutdown::Write).unwrap();
                let mut item = libc::pollfd { fd: run.side.as_raw_fd(), events: libc::POLLRDHUP, revents: 0 };
                // SAFETY: one valid pollfd for a live socket.
                assert_eq!(unsafe { libc::poll(&mut item, 1, WAIT.as_millis() as i32) }, 1);
            }
            other => panic!("unknown action: {other}"),
        }
    }

    /// The state of the server against the state of the model.
    fn compare(&mut self, step: &Value) {
        let server = self.server.clone();
        let (ids, tickets): (Vec<u64>, Vec<u64>) = self.runs.iter().map(|run| (run.id, run.ticket)).unzip();
        let of = |list: &[u64], conns: Vec<usize>| -> Vec<u64> { conns.iter().map(|c| list[c - 1]).collect() };
        {
            let slots = server.slots.lock();
            assert_eq!(slots.free, number(get(step, "free")), "the free slots");
            assert_eq!(Vec::from(slots.line.clone()), of(&tickets, numbers(get(step, "line"))), "the line");
        }
        if number(get(step, "free")) <= numbers(get(step, "line")).len() {
            assert!(!server.slots.acquire(), "a later connection takes the slot of a waiter");
        }
        assert_eq!(server.waiters.lock().free, number(get(step, "places")), "the free places of waiters");
        let items: Vec<u64> = server.unkeyed.as_ref().unwrap().items.lock().unwrap().iter().map(|i| i.0).collect();
        assert_eq!(items, of(&ids, numbers(get(step, "items"))), "the entries without a key");
        let model = conns(step);
        let timed = (1..=self.runs.len()).filter(|c| yes(model[c - 1], "timer")).collect();
        let mut deadlines: Vec<u64> = server.deadlines.map.lock().unwrap().keys().copied().collect();
        deadlines.sort_unstable();
        let mut timed = of(&ids, timed);
        timed.sort_unstable();
        assert_eq!(deadlines, timed, "the deadlines");
        for (run, model) in self.runs.iter_mut().zip(model) {
            run.compare(model);
        }
    }

    /// Let each thread run to its end. Only a handler with a panic in the trace can end with one, and with that one.
    fn end(self, trace: usize) {
        for (index, run) in self.runs.into_iter().enumerate() {
            run.pad.open();
            let _ = run.side.shutdown(Shutdown::Both);
            let Some(thread) = run.thread else { continue };
            let panic = thread.join().err().map(|payload| match payload.downcast::<&str>() {
                Ok(text) => text.to_string(),
                Err(payload) => payload.downcast::<String>().map_or("no text".into(), |text| *text),
            });
            assert_eq!(panic.as_deref(), run.scripted.then_some(SCRIPTED), "trace {trace}, connection {}", index + 1);
        }
    }
}

/// Set the start time of an entry in Unkeyed.
fn set_time(server: &Server, id: u64, time: f64) {
    let mut items = server.unkeyed.as_ref().unwrap().items.lock().unwrap();
    items.iter_mut().find(|item| item.0 == id).expect("an entry").2 = time;
}

impl Run {
    fn compare(&mut self, model: &Value) {
        let pc = text(model, "pc");
        if self.thread.is_some() {
            let stop = match pc {
                "evict" => "spawned",
                "closed" => "exited",
                pc => pc,
            };
            assert_eq!(self.pad.wait(), stop, "the stop of the thread");
        } else {
            assert_eq!(pc, "closed", "a connection without a thread");
        }
        // After its reply, the handler shuts down its own direction.
        if matches!(pc, "head" | "auth" | "body" | "submit" | "wait") {
            assert_eq!(is_cut(&self.side), yes(model, "cut"), "the shutdown of the socket in {pc}");
        }
        let job = self.pad.state.lock().unwrap().job.as_ref().map(|job| !job.0.load(Ordering::SeqCst));
        assert_eq!(job == Some(true), text(model, "job") == "run", "the job in {pc}");
        if !matches!(pc, "end" | "closed") || std::mem::replace(&mut self.answered, true) {
            return;
        }
        let mut head = [0; 12];
        match number(get(model, "reply")) {
            0 => {
                self.client.set_nonblocking(true).unwrap();
                let got = self.client.read(&mut head).unwrap_or(0);
                assert_eq!(got, 0, "a reply that the model does not have: {}", String::from_utf8_lossy(&head));
            }
            status => {
                self.client.read_exact(&mut head).unwrap();
                assert_eq!(String::from_utf8_lossy(&head), format!("HTTP/1.1 {status}"));
            }
        }
    }
}

/// Run `work` on a thread that stops at the `step` calls.
fn gated(work: impl FnOnce() + Send + 'static) -> (Arc<Pad>, JoinHandle<()>) {
    let pad = Arc::<Pad>::default();
    let place = pad.clone();
    let thread = std::thread::spawn(move || {
        let _exit = Exit(place.clone());
        PAD.set(Some(place));
        work();
    });
    (pad, thread)
}

/// Connection 1 ends, and connection 2 gets old, while waiter 3 is between its look for a slot and its look for a
/// victim. Waiter 3 then has the slot of connection 1, and must not shut down connection 2.
#[test]
fn no_slot_becomes_free_between_the_check_and_the_choice_of_a_victim() {
    let (server, listener) = (server(0, 1), TcpListener::bind("127.0.0.1:0").unwrap());
    let connection = || {
        let client = connect(listener.local_addr().unwrap(), 1);
        (client, listener.accept().unwrap().0)
    };
    let (_second, side) = connection();
    let side = Arc::new(side);
    server.unkeyed.as_ref().unwrap().add(2, &side, Some("127.0.0.1"));
    set_time(&server, 2, f64::INFINITY);
    let (third, stream) = connection();
    let mut waiter = None;
    server.dispatch_accepted_with(stream, |task| {
        waiter = Some(gated(task));
        Ok(())
    });
    let (pad, thread) = waiter.unwrap();
    assert_eq!(pad.wait(), "room");
    assert!(held(&server.slots.state), "a slot can become free before the waiter chooses a victim");
    let first = server.clone();
    let release = std::thread::spawn(move || first.slots.release());
    assert_eq!(pad.go(Go::On), "line");
    release.join().unwrap();
    set_time(&server, 2, f64::NEG_INFINITY);
    assert_eq!((pad.go(Go::On), pad.go(Go::On)), ("leave", "begin"));
    assert!(!is_cut(&side));
    drop(third);
    pad.open();
    thread.join().unwrap();
}

/// A handler that finds no entry after its deadline must find the socket cut.
#[test]
fn a_deadline_cuts_the_socket_under_the_lock_of_its_entry() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let _client = connect(listener.local_addr().unwrap(), 1);
    let side = Arc::new(listener.accept().unwrap().0);
    let deadlines = Arc::new(Deadlines { started: AtomicBool::new(true), ..Default::default() });
    deadlines.watch(1, &side, 0.0);
    let late = deadlines.clone();
    let (pad, thread) = gated(move || late.expire(f64::INFINITY));
    assert_eq!(pad.wait(), "cut");
    assert!(held(&deadlines.map), "a connection without an entry has an open socket");
    assert_eq!(pad.go(Go::On), "exited");
    assert!(is_cut(&side) && deadlines.map.lock().unwrap().is_empty());
    thread.join().unwrap();
}

#[test]
fn the_listener_follows_the_connection_model() {
    // A rebuild of the crate takes minutes, so new traces do not need one.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/formal/http-listener-conn/traces.itf.jsonl.gz");
    let data = std::fs::read(path).unwrap();
    let (mut traces, mut steps_seen) = (0, 0);
    let mut actions = BTreeMap::<String, usize>::new();
    for (index, line) in BufReader::new(flate2::read::GzDecoder::new(&data[..])).lines().enumerate() {
        let doc = pyjson::loads(&line.unwrap()).unwrap();
        let steps = get(&doc, "states").as_list().unwrap();
        let mut replay = Replay::new(steps);
        for (n, step) in steps.iter().enumerate().skip(1) {
            let check = std::panic::AssertUnwindSafe(|| {
                replay.act(step);
                replay.compare(step);
            });
            if std::panic::catch_unwind(check).is_err() {
                panic!("trace {index}, step {n}: {}", pyjson::dumps(step));
            }
            *actions.entry(action(step).to_string()).or_default() += 1;
            steps_seen += 1;
        }
        replay.end(index);
        traces += 1;
    }
    println!("{traces} traces with {steps_seen} steps: {actions:?}");
    assert!(traces >= 300, "{traces} traces");
    let driven =
        "accept evict take giveUp leaveLine begin readHead auth readBody submit poll finish panic clean release \
                  expire age send more hangUp";
    let absent: Vec<&str> = driven.split_whitespace().filter(|name| !actions.contains_key(*name)).collect();
    assert!(absent.is_empty(), "no trace has {absent:?}");
}

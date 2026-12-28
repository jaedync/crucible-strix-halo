//! Runs the server's own link code against the probe plugin. crucible-ffi and sched/sync.rs compile whole. The text of
//! OwnerThread, exit_now_if_pass_runs, OwnerDropGuard and PluginServeLineLink (cli/plugin_link.rs) and of Closer
//! (sched/batch_backend.rs) is cut out of the files by link_probe.py. The types around them are small copies.
//!
//! Usage: link_probe SCENARIO PLUGIN.so
#![allow(dead_code)]
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

extern "C" {
    fn gate_new() -> *mut c_void;
    fn gate_await(gate: *mut c_void, point: *const c_char) -> c_int;
    fn gate_go(gate: *mut c_void, free_run: c_int, throws: c_int);
    fn gate_remove_pixels(gate: *mut c_void);
    fn gate_live(gate: *mut c_void) -> c_int;
    fn gate_pixel_misses(gate: *mut c_void) -> c_int;
    fn gate_finishes(gate: *mut c_void) -> c_int;
    fn join_mark_thread();
    fn join_await_call() -> c_int;
}

#[derive(Clone, Copy)]
pub struct Gate(*mut c_void);
unsafe impl Send for Gate {}
unsafe impl Sync for Gate {}
impl Gate {
    fn wait_for(&self, point: &str) {
        let name = CString::new(point).unwrap();
        assert_eq!(unsafe { gate_await(self.0, name.as_ptr()) }, 1, "the owner thread did not reach {point}");
    }
    fn go(&self) {
        unsafe { gate_go(self.0, 0, 0) }
    }
    fn go_free(&self) {
        unsafe { gate_go(self.0, 1, 0) }
    }
    fn go_and_throw(&self) {
        unsafe { gate_go(self.0, 1, 1) }
    }
    fn live(&self) -> i32 {
        unsafe { gate_live(self.0) }
    }
    fn pixel_misses(&self) -> i32 {
        unsafe { gate_pixel_misses(self.0) }
    }
    fn finishes(&self) -> i32 {
        unsafe { gate_finishes(self.0) }
    }
}

mod conn {
    pub fn stderr_write(text: &str) {
        eprint!("{text}");
    }
}

mod sched {
    #[path = "sync.rs"]
    pub mod sync;

    pub mod error {
        #[derive(Debug)]
        pub enum SchedError {
            Protocol(String),
            Os { kind: &'static str, text: String },
            Other { kind: String, at: String },
        }
        pub type SchedResult<T> = Result<T, SchedError>;
        impl SchedError {
            pub fn protocol(text: &str) -> SchedError {
                SchedError::Protocol(text.to_string())
            }
        }
        impl From<std::io::Error> for SchedError {
            fn from(error: std::io::Error) -> SchedError {
                SchedError::Os { kind: "OSError", text: error.to_string() }
            }
        }
    }

    pub mod link {
        use super::error::SchedResult;
        pub type Value = String;
        pub const ENGINE_EVENTS: usize = 128;
        pub const ENGINE_STOPPED: &str = "The engine stopped.";
        pub const INVALID_EVENT: &str = "The engine returned an invalid protocol event.";
        pub trait LineSink: Send + Sync {}
        pub struct NoSink;
        impl LineSink for NoSink {}
        pub trait EngineLink: Send + Sync {
            fn send(&self, line: &str) -> SchedResult<()>;
            fn send_owned(&self, line: String) -> SchedResult<()>;
            fn recv(&self, timeout: f64) -> Option<Value>;
            fn pid(&self) -> Option<u32>;
            fn poll(&self) -> Option<i64>;
            fn wait(&self, timeout: f64) -> Option<i64>;
            fn shutdown(&self, flush_seconds: f64, sink: &dyn LineSink) -> SchedResult<()>;
            fn join_reader(&self, timeout: f64) -> bool;
        }
        pub fn parse_event_line(line: &[u8]) -> Result<Value, std::string::FromUtf8Error> {
            String::from_utf8(line.to_vec())
        }
    }
}

/// A counter that a thread can wait for.
#[derive(Default)]
struct Count {
    value: Mutex<usize>,
    changed: Condvar,
}
impl Count {
    fn add(&self) {
        *self.value.lock().unwrap() += 1;
        self.changed.notify_all();
    }
    fn wait_for(&self, least: usize, what: &str) {
        let limit = Duration::from_secs(30);
        let value = self.value.lock().unwrap();
        let (value, _) = self.changed.wait_timeout_while(value, limit, |v| *v < least).unwrap();
        assert!(*value >= least, "{what}: {} of {least}", *value);
    }
}

/// The count of unjoined threads that the last code of the owner thread saw.
static COUNT_AT_THREAD_END: AtomicUsize = AtomicUsize::new(usize::MAX);

/// A thread_local value of the owner thread. Its destructor runs after the thread reported its end, and it waits until
/// the server is inside the join. The thread still runs there, so exit_now_if_pass_runs must still count it.
struct ThreadEnd;
impl ThreadEnd {
    fn mark_this_thread() -> ThreadEnd {
        unsafe { join_mark_thread() };
        ThreadEnd
    }
}
impl Drop for ThreadEnd {
    fn drop(&mut self) {
        assert_eq!(unsafe { join_await_call() }, 1, "no thread joins the owner thread");
        COUNT_AT_THREAD_END.store(plugin_link::unjoined(), Ordering::SeqCst);
    }
}
thread_local!(static THREAD_END: ThreadEnd = ThreadEnd::mark_this_thread());

/// The parts of sched/backend/shared.rs that the link and the closer use.
pub struct Config {
    flush_seconds: f64,
}
pub struct Pixels(Gate);
impl Pixels {
    fn close(&self) {
        unsafe { gate_remove_pixels(self.0 .0) }
    }
}
pub struct Shared {
    closed: AtomicBool,
    closes: Count,
    lines: Count,
    fatal: Mutex<Option<String>>,
    config: Config,
    sink: Arc<dyn sched::link::LineSink>,
    pixels: Pixels,
}
impl Shared {
    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
    fn close_jobs(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.closes.add();
    }
    fn set_fatal(&self, text: &str) {
        *self.fatal.lock().unwrap() = Some(text.into());
    }
    fn set_fatal_if_unset(&self, text: &str) {
        self.fatal.lock().unwrap().get_or_insert(text.into());
    }
    /// The sink calls this on the owner thread for each line, before it puts the line into the queue.
    fn note_event(&self) {
        THREAD_END.with(|_| ());
        self.lines.add();
    }
    fn config(&self) -> &Config {
        &self.config
    }
    fn emit(&self, text: &str) {
        eprintln!("{text}");
    }
}

mod plugin_link {
    use crate::sched::error::{SchedError, SchedResult};
    use crate::sched::link::{
        parse_event_line, EngineLink, LineSink, Value, ENGINE_EVENTS, ENGINE_STOPPED, INVALID_EVENT,
    };
    use crate::sched::sync::{lock, BoundedQueue, Event};
    use crate::Shared;
    use crucible_ffi::{EnginePlugin, PluginServeLine, ServeConfig, Status};
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};
    include!(concat!(env!("LINK_PROBE_TEXT"), "/plugin_link_text.rs"));
    pub fn unjoined() -> usize {
        UNJOINED_OWNER_THREADS.load(Ordering::SeqCst)
    }
}

mod batch_backend {
    use crate::sched::error::SchedResult;
    use crate::sched::link::EngineLink;
    use crate::sched::sync::lock;
    use crate::Shared;
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    include!(concat!(env!("LINK_PROBE_TEXT"), "/closer_text.rs"));
}

struct Server {
    gate: Gate,
    shared: Arc<Shared>,
    link: Arc<plugin_link::PluginServeLineLink>,
    closer: Arc<batch_backend::Closer>,
}

use sched::link::EngineLink;

fn start(plugin: &str) -> Server {
    let gate = Gate(unsafe { gate_new() });
    let shared = Arc::new(Shared {
        closed: AtomicBool::new(false),
        closes: Count::default(),
        lines: Count::default(),
        fatal: Mutex::new(None),
        config: Config { flush_seconds: 10.0 },
        sink: Arc::new(sched::link::NoSink),
        pixels: Pixels(gate),
    });
    let address = (gate.0 as usize).to_string();
    let argv: Vec<String> = ["crucible", "serve", "/probe", "--streams", "4", "--gate", &address, "--mode", "run"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let link = plugin_link::PluginServeLineLink::start(std::path::Path::new(plugin), None, &argv, shared.clone())
        .expect("the plugin starts");
    assert_eq!(plugin_link::unjoined(), 1);
    let closer = Arc::new(batch_backend::Closer::new(shared.clone(), link.clone()));
    Server { gate, shared, link, closer }
}

impl Server {
    /// One prompt of 64 rows is open, and its launch stands before layer 0.
    fn stand_in_pass(&self) {
        let ids = vec!["3"; 64].join(",");
        self.link
            .send(&format!(
                r#"{{"op":"open","request_id":1,"request":{{"ids":[{ids}],"max_tokens":60,"spec":0,"stop_ids":[9],"cache_control":"bypass"}}}}"#
            ))
            .unwrap();
        self.link.send(r#"{"op":"prefill","request_id":1}"#).unwrap();
        self.gate.wait_for("layer:0");
    }
    fn check_left(&self) {
        assert_eq!(self.gate.live(), 0, "objects of the plugin are left");
        assert_eq!(plugin_link::unjoined(), 0, "the owner thread is not joined");
        let seen = COUNT_AT_THREAD_END.load(Ordering::SeqCst);
        assert_eq!(seen, 1, "the count of unjoined threads while the owner thread still ran");
    }
}

fn mapped(plugin: &str) -> bool {
    std::fs::read_to_string("/proc/self/maps").unwrap().contains(plugin)
}

/// An idle engine: the stop flushes, everything is freed, and the process takes the normal exit.
fn idle_close(plugin: &str, resident: bool) -> i32 {
    let server = start(plugin);
    server.gate.go_free();
    server.closer.close().unwrap();
    server.check_left(); // a close that runs into its deadline leaves the thread unjoined
    assert_eq!(server.gate.finishes(), 1);
    assert_eq!(server.link.poll(), Some(0));
    assert_eq!(mapped(plugin), resident, "the mapping of the library");
    plugin_link::exit_now_if_pass_runs(0)
}

/// Nothing reads the event queue, so the owner thread stands in the sink with one line more than the queue can hold.
fn close_with_full_queue(plugin: &str) -> i32 {
    let server = start(plugin);
    server.gate.go_free();
    for _ in 0..sched::link::ENGINE_EVENTS {
        server.link.send(r#"{"op":"ping"}"#).unwrap();
    }
    server.shared.lines.wait_for(sched::link::ENGINE_EVENTS + 1, "the lines of the engine");
    server.closer.close().unwrap();
    server.check_left();
    assert_eq!(server.gate.finishes(), 1);
    assert_eq!(server.link.poll(), Some(0));
    plugin_link::exit_now_if_pass_runs(0)
}

/// A pass that is longer than the deadline. This is finding F1.
fn close_in_pass(plugin: &str) -> i32 {
    let server = start(plugin);
    server.stand_in_pass();
    let began = Instant::now();
    server.closer.close().unwrap();
    println!("close returned after {:.0} s with the owner thread inside the pass", began.elapsed().as_secs_f64());
    assert_eq!(plugin_link::unjoined(), 1);
    server.gate.go();
    server.gate.wait_for("layer:1");
    println!("pixel files read after their removal: {}", server.gate.pixel_misses());
    use std::io::Write;
    std::io::stdout().flush().unwrap();
    plugin_link::exit_now_if_pass_runs(7);
    99 // not reached: a pass runs, so the call above ends the process with status 7
}

/// The device fails inside a pass: a fatal text, no flush, and all is freed before any close.
fn pass_throws(plugin: &str) -> i32 {
    let server = start(plugin);
    server.stand_in_pass();
    server.gate.go_and_throw();
    assert_eq!(server.link.wait(20.0), Some(1));
    server.closer.close().unwrap();
    server.check_left();
    assert_eq!(server.gate.finishes(), 0, "a poisoned session was flushed");
    assert_eq!(server.shared.fatal.lock().unwrap().as_deref(), Some(sched::link::ENGINE_STOPPED));
    plugin_link::exit_now_if_pass_runs(3)
}

/// Two threads close while a pass runs, and the pass ends inside the deadline.
fn two_closes(plugin: &str) -> i32 {
    let server = start(plugin);
    server.stand_in_pass();
    let threads: Vec<_> = (0..2)
        .map(|_| {
            let closer = server.closer.clone();
            std::thread::spawn(move || closer.close().unwrap())
        })
        .collect();
    server.shared.closes.wait_for(2, "the threads inside the close");
    server.gate.go_free();
    threads.into_iter().for_each(|t| t.join().unwrap());
    server.check_left();
    assert_eq!(server.gate.pixel_misses(), 0);
    assert_eq!(server.gate.finishes(), 1);
    plugin_link::exit_now_if_pass_runs(0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match args[1].as_str() {
        "idle-close" => idle_close(&args[2], true),
        "idle-close-unmaps" => idle_close(&args[2], false),
        "close-with-full-queue" => close_with_full_queue(&args[2]),
        "close-in-pass" => close_in_pass(&args[2]),
        "pass-throws" => pass_throws(&args[2]),
        "two-closes" => two_closes(&args[2]),
        other => panic!("no scenario {other}"),
    };
    println!("ok");
    std::process::exit(code);
}

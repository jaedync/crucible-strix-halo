//! The link to the engine: one batch-v1 command line out, engine event lines back.
//!
//! server/backend.py keeps a subprocess (Popen with text pipes), a reader thread that parses each stdout line into
//! the engine_events queue, and the close sequence of close(). EngineLink is that contract as a trait, so the same
//! worker runs on:
//! - SubprocessLink: an engine command over stdin and stdout (the Python server's way; the tests run the Python
//!   fake engine server/tests/fake_batch_engine.py with it);
//! - later, the in-process serve-line C ABI (serve_start, serve_command, events as JSON lines, serve_stop), driven
//!   from the one GPU-owner thread. That implementation puts each event line through parse_event_line into the
//!   same kind of queue and reports its end through the LinkObserver.
//!
//! Every send and recv happens on the one worker thread (batch_backend.py _work); pid, poll and shutdown may run on
//! any thread.
use super::backend::Shared;
use super::error::{SchedError, SchedResult};
use super::lines::{self, LineSink};
use super::sync::{lock, BoundedQueue, Event};
use crucible_chat::pyjson;
use crucible_chat::Value;
use indexmap::IndexMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Poll interval while waiting for a full engine stdin pipe to become writable.
const STDIN_POLL_MS: libc::c_int = 50;
/// Default upper bound on blocking writes to engine stdin.
const DEFAULT_WRITE_TIMEOUT_SECONDS: f64 = 30.0;

/// server/backend.py: the reader's fatal text for a line that is not one JSON value of at most 65536 characters.
pub const INVALID_EVENT: &str = "The engine returned an invalid protocol event. Check its stderr log.";
/// server/backend.py (and sd_notify.GENERIC_FATAL): the reader's fatal text when the engine closed its output.
pub const ENGINE_STOPPED: &str = "The engine stopped. Check its stderr log.";
/// server/backend.py: the engine_events queue size.
pub const ENGINE_EVENTS: usize = 128;
/// server/backend.py _read: the longest event line (characters, with the newline).
pub const MAX_EVENT_CHARS: usize = 65536;
/// Upper byte bound for one UTF-8 event line of at most MAX_EVENT_CHARS scalar values.
const MAX_EVENT_LINE_BYTES: usize = 4 * MAX_EVENT_CHARS;

/// What the link tells the backend (the attributes that server/backend.py _read writes).
pub trait LinkObserver: Send + Sync {
    /// _note_event(time.monotonic()): one engine line arrived.
    fn note_event(&self);
    /// self.closed.is_set()
    fn is_closed(&self) -> bool;
    /// self.fatal = text (the reader's except branch)
    fn set_fatal(&self, text: &str);
    /// self.fatal = self.fatal or text (the reader's finally branch, when not closed)
    fn set_fatal_if_unset(&self, text: &str);
}

/// The engine as the worker sees it.
pub trait EngineLink: Send + Sync {
    /// process.stdin.write(line + "\n"); process.stdin.flush(). An OSError (BrokenPipeError after an engine exit)
    /// keeps the line unsent, as Python's buffered writer does; a write after close is a ValueError.
    fn send(&self, line: &str) -> SchedResult<()>;
    /// Plugin queues can transfer a formatted command to the engine owner without copying it.
    fn send_owned(&self, line: String) -> SchedResult<()> {
        self.send(&line)
    }
    /// engine_events.get(timeout=...): the next parsed engine event, or None when none came in time.
    fn recv(&self, timeout: f64) -> Option<Value>;
    /// process.pid
    fn pid(&self) -> Option<u32>;
    /// process.poll(): the exit code (negative: the signal), or None while the engine runs.
    fn poll(&self) -> Option<i64>;
    /// process.wait(timeout): the exit code, or None when the engine still runs after the timeout.
    fn wait(&self, timeout: f64) -> Option<i64>;
    /// The close_lock part of EngineBackend.close(): end of input and the flush wait, then SIGKILL (a tier engine)
    /// or SIGTERM and SIGKILL, then _close_stdin and the stdout close.
    fn shutdown(&self, flush_seconds: f64, sink: &dyn LineSink) -> SchedResult<()>;
    /// reader.join(timeout): true when the reader has ended.
    fn join_reader(&self, timeout: f64) -> bool;
}

/// One stdout line of the engine as server/backend.py _read takes it: at most MAX_EVENT_CHARS characters (with the
/// newline) of one JSON value. Err: the reader's fatal error.
pub fn parse_event_line(line: &[u8]) -> Result<Value, InvalidEvent> {
    let text = std::str::from_utf8(line).map_err(|_| InvalidEvent)?;
    if text.len() > MAX_EVENT_CHARS && text.chars().count() > MAX_EVENT_CHARS {
        return Err(InvalidEvent);
    }
    if let Some(token) = plain_token(text) {
        return Ok(token);
    }
    pyjson::loads(text).map_err(|_| InvalidEvent)
}

/// BatchEventLine without scores or draft counters. Accept only the exact native
/// spelling. The Python-compatible scanner handles extensions and all other numbers.
fn plain_token(text: &str) -> Option<Value> {
    fn number<'a>(text: &'a str, suffix: &str) -> Option<(i64, &'a str)> {
        let digits = text.as_bytes().iter().take_while(|b| b.is_ascii_digit()).count();
        if digits == 0 || digits > 18 || (digits > 1 && text.starts_with('0')) {
            return None;
        }
        let (n, rest) = text.split_at(digits);
        Some((n.parse().ok()?, rest.strip_prefix(suffix)?))
    }
    let tail = text.strip_prefix(r#"{"event":"token","request_id":"#)?;
    let (request, tail) = number(tail, r#","slot_generation":"#)?;
    let (generation, tail) = number(tail, r#","id":"#)?;
    let (id, tail) = number(tail, "}")?;
    if !matches!(tail, "" | "\n") {
        return None;
    }
    let mut event = crucible_chat::Dict::with_capacity(4);
    event.insert("event".into(), Value::str("token"));
    event.insert("request_id".into(), Value::Int(request));
    event.insert("slot_generation".into(), Value::Int(generation));
    event.insert("id".into(), Value::Int(id));
    Some(Value::Dict(event))
}

/// An engine line that is not one JSON value within MAX_EVENT_CHARS, or a read error of the pipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidEvent;

/// The reader loop of server/backend.py _read over any line source.
pub fn read_events(mut source: &mut dyn BufRead, events: &BoundedQueue<Value>, observer: &dyn LinkObserver) {
    let result = (|| -> Result<(), InvalidEvent> {
        loop {
            let line = crate::conn::read_line(&mut source, MAX_EVENT_LINE_BYTES + 1).map_err(|_| InvalidEvent)?;
            if line.is_empty() {
                return Ok(());
            }
            observer.note_event();
            if line.len() > MAX_EVENT_LINE_BYTES {
                return Err(InvalidEvent);
            }
            let mut event = parse_event_line(&line)?;
            while !observer.is_closed() {
                match events.put_timeout(event, 0.1) {
                    Ok(()) => break,
                    Err(back) => event = back,
                }
            }
        }
    })();
    if result.is_err() {
        observer.set_fatal_if_unset(INVALID_EVENT);
    }
    if !observer.is_closed() {
        observer.set_fatal_if_unset(ENGINE_STOPPED);
    }
}

/// How long a worker with a broken pipe waits for the reader to name the cause.
const STOP_CAUSE_SECONDS: f64 = 1.0;

/// Record that a worker failed, and return the stop cause for its clients. The first cause stays. After an engine exit,
/// the write of the worker can fail before the reader sees the end of the output.
pub(super) fn stop_cause(shared: &Shared, error: &SchedError, text: &str) -> String {
    if matches!(error, SchedError::Os { kind: "BrokenPipeError", .. }) {
        let deadline = Instant::now() + Duration::from_secs_f64(STOP_CAUSE_SECONDS);
        while shared.fatal().is_none() && !shared.closed.is_set() && Instant::now() < deadline {
            shared.closed.wait(0.002);
        }
    }
    shared.set_fatal_if_unset(text);
    shared.fatal().unwrap_or_else(|| text.to_string())
}

struct Stdin {
    pipe: Option<ChildStdin>,
    /// Bytes that a failed write left in Python's buffer: the close flushes them again.
    unsent: Vec<u8>,
    closed: bool,
    /// A test seam: the errno that the next close() gives after it closed the pipe (the FailingStdin of
    /// test_backend_close_pipe.py).
    close_errno: Option<i32>,
}

fn set_nonblocking(stdin: &ChildStdin) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = stdin.as_raw_fd();
    // SAFETY: `fd` is the open pipe descriptor owned by `stdin`.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is the open pipe descriptor owned by `stdin`; setting `O_NONBLOCK` only updates file status flags.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

impl Stdin {
    /// Write the buffer without blocking past `deadline` or shutdown; the written bytes leave it.
    fn flush(&mut self, shutting_down: &AtomicBool, deadline: Instant) -> std::io::Result<()> {
        use std::os::unix::io::AsRawFd;
        let Some(pipe) = self.pipe.as_mut() else { return Ok(()) };
        let fd = pipe.as_raw_fd();
        while !self.unsent.is_empty() {
            if shutting_down.load(Ordering::Acquire) {
                return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
            }
            match pipe.write(&self.unsent) {
                Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::WriteZero)),
                Ok(n) => {
                    self.unsent.drain(..n);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "timed out writing to engine stdin",
                        ));
                    }
                    let remaining_ms = deadline.saturating_duration_since(now).as_millis();
                    let timeout_ms = remaining_ms.min(STDIN_POLL_MS as u128).max(1) as libc::c_int;
                    let mut pfd = libc::pollfd { fd, events: libc::POLLOUT, revents: 0 };
                    // SAFETY: `pfd` points to one valid `pollfd` for the open pipe descriptor owned by `pipe`.
                    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() != std::io::ErrorKind::Interrupted {
                            return Err(err);
                        }
                    } else if rc > 0 && (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                        return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        pipe.flush()
    }

    /// Drop stdin without flushing unsent bytes (used during shutdown/drop so a full pipe never blocks).
    fn close_without_flush(&mut self) {
        self.closed = true;
        self.pipe = None;
        self.unsent.clear();
    }

    /// file.close(): flush unless shutting down, then close the pipe even when the flush failed.
    fn close(&mut self, shutting_down: &AtomicBool) -> std::io::Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let result = self.flush(shutting_down, Instant::now());
        self.pipe = None;
        self.unsent.clear();
        match self.close_errno.take() {
            Some(errno) => Err(std::io::Error::from_raw_os_error(errno)),
            None => result,
        }
    }
}

/// An engine subprocess (subprocess.Popen with stdin and stdout pipes, stderr inherited).
pub struct SubprocessLink {
    child: Mutex<Child>,
    pid: u32,
    exit: Mutex<Option<i64>>,
    stdin: Mutex<Stdin>,
    shutting_down: AtomicBool,
    /// Upper bound on waiting for a full stdin pipe in `send()`; a test seam makes it short.
    write_timeout_seconds: Mutex<f64>,
    events: Arc<BoundedQueue<Value>>,
    reader: Mutex<Option<JoinHandle<()>>>,
    reader_done: Arc<Event>,
    close_lock: Mutex<()>,
    /// The wait after SIGTERM before SIGKILL (process.wait(timeout=10)); a test makes it short.
    term_seconds: Mutex<f64>,
}

fn exit_code(status: std::process::ExitStatus) -> i64 {
    use std::os::unix::process::ExitStatusExt;
    match (status.code(), status.signal()) {
        (Some(code), _) => i64::from(code),
        (None, Some(signal)) => -i64::from(signal),
        (None, None) => -1,
    }
}

/// Kills and reaps `child` if it has not already exited, avoiding double-reap and PID reuse races.
fn reap_child(child: &mut Child) -> Option<i64> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(exit_code(status)),
            Ok(None) => {
                let _ = child.kill();
                return child.wait().ok().map(exit_code);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
}

/// RAII guard that kills and reaps a spawned child if startup fails before `SubprocessLink` owns it.
struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn as_mut(&mut self) -> Option<&mut Child> {
        self.0.as_mut()
    }

    fn disarm(&mut self) -> Option<Child> {
        self.0.take()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = reap_child(&mut child);
        }
    }
}

impl SubprocessLink {
    /// Popen(arguments, env=environment) and the reader thread.
    pub fn spawn(
        arguments: &[String],
        environment: &IndexMap<String, String>,
        observer: Arc<dyn LinkObserver>,
    ) -> SchedResult<Arc<SubprocessLink>> {
        Self::spawn_with_streams(arguments, environment, observer, None)
    }

    pub(super) fn spawn_with_streams(
        arguments: &[String],
        environment: &IndexMap<String, String>,
        observer: Arc<dyn LinkObserver>,
        streams: Option<[i32; 4]>,
    ) -> SchedResult<Arc<SubprocessLink>> {
        Self::spawn_with_streams_and_reader(arguments, environment, observer, streams, |stdout, queue, done, obs| {
            std::thread::Builder::new().name("engine-reader".into()).spawn(move || {
                let mut source = BufReader::new(stdout);
                read_events(&mut source, &queue, obs.as_ref());
                done.set();
            })
        })
    }

    fn spawn_with_streams_and_reader<F>(
        arguments: &[String],
        environment: &IndexMap<String, String>,
        observer: Arc<dyn LinkObserver>,
        streams: Option<[i32; 4]>,
        spawn_reader: F,
    ) -> SchedResult<Arc<SubprocessLink>>
    where
        F: FnOnce(
            std::process::ChildStdout,
            Arc<BoundedQueue<Value>>,
            Arc<Event>,
            Arc<dyn LinkObserver>,
        ) -> std::io::Result<JoinHandle<()>>,
    {
        let (program, rest) = arguments.split_first().ok_or_else(|| SchedError::value("no engine command"))?;
        let mut command = Command::new(program);
        super::pd::inherit_streams(&mut command, streams);
        let child = command
            .args(rest)
            .env_clear()
            .envs(environment)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut guard = ChildGuard::new(child);
        let stdin = guard.as_mut().and_then(|c| c.stdin.take());
        if let Some(ref pipe) = stdin {
            set_nonblocking(pipe)?;
        }
        let stdout = guard
            .as_mut()
            .and_then(|c| c.stdout.take())
            .ok_or_else(|| SchedError::value("the engine has no stdout pipe"))?;
        let events = Arc::new(BoundedQueue::new(ENGINE_EVENTS));
        let reader_done = Arc::new(Event::new());
        let reader = spawn_reader(stdout, events.clone(), reader_done.clone(), observer)?;
        let child = guard.disarm().ok_or_else(|| SchedError::value("the engine child disappeared"))?;
        Ok(Arc::new(SubprocessLink {
            pid: child.id(),
            child: Mutex::new(child),
            exit: Mutex::new(None),
            stdin: Mutex::new(Stdin { pipe: stdin, unsent: vec![], closed: false, close_errno: None }),
            shutting_down: AtomicBool::new(false),
            write_timeout_seconds: Mutex::new(DEFAULT_WRITE_TIMEOUT_SECONDS),
            events,
            reader: Mutex::new(Some(reader)),
            reader_done,
            close_lock: Mutex::new(()),
            term_seconds: Mutex::new(10.0),
        }))
    }

    fn signal(&self, signal: libc::c_int) {
        let mut exit = lock(&self.exit);
        if exit.is_none() {
            let mut child = lock(&self.child);
            if let Ok(Some(status)) = child.try_wait() {
                *exit = Some(exit_code(status));
                return;
            }
            // SAFETY: kill(2) targets self.pid while self.exit and self.child are locked and unreaped.
            unsafe { libc::kill(self.pid as libc::pid_t, signal) };
        }
    }

    /// process.terminate()
    pub fn terminate(&self) {
        self.signal(libc::SIGTERM);
    }

    /// process.kill()
    pub fn kill(&self) {
        self.signal(libc::SIGKILL);
    }

    /// stdin.close() without blocking flush or error (the flush path of close and Drop).
    fn close_stdin_quietly(&self) {
        lock(&self.stdin).close_without_flush();
    }

    /// server/backend.py: _close_stdin. A BrokenPipeError of an exited engine is logged once with its exit code;
    /// any other error, or a pipe error of a live engine, is raised.
    fn close_stdin(&self, sink: &dyn LineSink) -> SchedResult<()> {
        let result = lock(&self.stdin).close(&self.shutting_down);
        match result {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => match self.poll() {
                None => Err(e.into()),
                Some(code) => {
                    sink.emit(&lines::engine_exit_line(Some(code)));
                    Ok(())
                }
            },
            Err(e) => Err(e.into()),
        }
    }

    /// A test seam: the next stdin close fails with this errno (after it closed the pipe).
    pub fn fail_next_close(&self, errno: i32) {
        lock(&self.stdin).close_errno = Some(errno);
    }

    /// A test seam: the wait after SIGTERM.
    pub fn set_term_seconds(&self, seconds: f64) {
        *lock(&self.term_seconds) = seconds;
    }

    /// A test seam: the write timeout for a full stdin pipe.
    pub fn set_write_timeout_seconds(&self, seconds: f64) {
        *lock(&self.write_timeout_seconds) = seconds;
    }

    /// The stdin of a test: true when it is closed.
    pub fn stdin_closed(&self) -> bool {
        lock(&self.stdin).closed
    }
}

impl Drop for SubprocessLink {
    fn drop(&mut self) {
        self.shutting_down.store(true, Ordering::Release);
        self.close_stdin_quietly();
        let mut exit = lock(&self.exit);
        if exit.is_none() {
            let mut child = lock(&self.child);
            if let Some(code) = reap_child(&mut child) {
                *exit = Some(code);
            }
        }
    }
}

impl EngineLink for SubprocessLink {
    fn send(&self, line: &str) -> SchedResult<()> {
        let timeout = *lock(&self.write_timeout_seconds);
        let timeout_s = if timeout.is_finite() { timeout.clamp(0.0, 1e9) } else { DEFAULT_WRITE_TIMEOUT_SECONDS };
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s);
        let mut stdin = lock(&self.stdin);
        if stdin.closed {
            return Err(SchedError::value("I/O operation on closed file."));
        }
        stdin.unsent.extend_from_slice(line.as_bytes());
        stdin.unsent.push(b'\n');
        stdin.flush(&self.shutting_down, deadline).map_err(SchedError::from)
    }

    fn recv(&self, timeout: f64) -> Option<Value> {
        self.events.get_timeout(timeout)
    }

    fn pid(&self) -> Option<u32> {
        Some(self.pid)
    }

    fn poll(&self) -> Option<i64> {
        let mut exit = lock(&self.exit);
        if exit.is_none() {
            if let Ok(Some(status)) = lock(&self.child).try_wait() {
                *exit = Some(exit_code(status));
            }
        }
        *exit
    }

    fn wait(&self, timeout: f64) -> Option<i64> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(timeout.max(0.0));
        loop {
            if let Some(code) = self.poll() {
                return Some(code);
            }
            if std::time::Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn shutdown(&self, flush_seconds: f64, sink: &dyn LineSink) -> SchedResult<()> {
        self.shutting_down.store(true, Ordering::Release);
        let _close = lock(&self.close_lock);
        if self.poll().is_none() && flush_seconds > 0.0 {
            self.close_stdin_quietly();
            self.wait(flush_seconds);
        }
        if self.poll().is_none() && flush_seconds > 0.0 {
            // A tier engine keeps running after SIGTERM (it would flush again): it overran its flush time.
            self.kill();
            self.wait(10.0);
        }
        if self.poll().is_none() {
            self.terminate();
            let term_seconds = *lock(&self.term_seconds);
            if self.wait(term_seconds).is_none() {
                self.kill();
                self.wait(10.0);
            }
        }
        self.close_stdin(sink)
    }

    fn join_reader(&self, timeout: f64) -> bool {
        if !self.reader_done.wait(timeout) {
            return false;
        }
        if let Some(handle) = lock(&self.reader).take() {
            if handle.join().is_err() {
                return false;
            }
        }
        true
    }
}

/// A scripted engine for unit tests (the backend._next = lambda: script.pop(0) of the Python tests): the commands
/// that the worker sends, and the events it reads. A responder may answer each command with its events.
#[derive(Default)]
pub struct ScriptLink {
    pub script: Mutex<std::collections::VecDeque<Value>>,
    pub sent: Mutex<Vec<String>>,
    #[allow(clippy::type_complexity)] // one boxed closure type, named here only
    pub responder: Mutex<Option<Box<dyn FnMut(&Value) -> Vec<Value> + Send>>>,
    pub exit: Mutex<Option<i64>>,
    /// The recv calls (engine_events.get.call_count).
    pub recvs: std::sync::atomic::AtomicUsize,
}

impl ScriptLink {
    pub fn new() -> Arc<ScriptLink> {
        Arc::new(ScriptLink::default())
    }

    /// backend.script += events
    pub fn push(&self, events: impl IntoIterator<Item = Value>) {
        lock(&self.script).extend(events);
    }

    pub fn respond(&self, f: impl FnMut(&Value) -> Vec<Value> + Send + 'static) {
        *lock(&self.responder) = Some(Box::new(f));
    }

    /// The commands sent so far, parsed.
    pub fn commands(&self) -> Vec<Value> {
        lock(&self.sent).iter().filter_map(|l| pyjson::loads(l).ok()).collect()
    }

    pub fn ops(&self) -> Vec<String> {
        self.commands().iter().filter_map(|c| c.get("op").and_then(Value::as_str).map(String::from)).collect()
    }
}

impl EngineLink for ScriptLink {
    fn send(&self, line: &str) -> SchedResult<()> {
        lock(&self.sent).push(line.to_string());
        let command = pyjson::loads(line).unwrap_or(Value::Null);
        let answer = lock(&self.responder).as_mut().map(|f| f(&command));
        if let Some(events) = answer {
            self.push(events);
        }
        Ok(())
    }

    fn recv(&self, _timeout: f64) -> Option<Value> {
        self.recvs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        lock(&self.script).pop_front()
    }

    fn pid(&self) -> Option<u32> {
        None
    }

    fn poll(&self) -> Option<i64> {
        *lock(&self.exit)
    }

    fn wait(&self, _timeout: f64) -> Option<i64> {
        self.poll()
    }

    fn shutdown(&self, _flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
        lock(&self.exit).get_or_insert(0);
        Ok(())
    }

    fn join_reader(&self, _timeout: f64) -> bool {
        true
    }
}

#[cfg(test)]
mod stop_cause_tests {
    use super::super::backend::Shared;
    use super::super::testkit::scripted;
    use super::*;

    fn read(shared: &Shared, lines: &str) {
        read_events(&mut lines.as_bytes(), &BoundedQueue::new(8), shared);
    }

    /// The write to a dead engine can fail before the reader sees the end of its output.
    #[test]
    fn a_broken_pipe_waits_for_the_reader() {
        let broken = || SchedError::from(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
        let s = scripted();
        let shared = s.batch.shared.clone();
        let reader = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            read(&shared, "");
        });
        assert_eq!(stop_cause(&s.batch.shared, &broken(), "worker"), ENGINE_STOPPED);
        reader.join().unwrap();
        // A reader that names no cause does not stop the worker, and another error does not wait.
        assert_eq!(stop_cause(&scripted().batch.shared, &broken(), "worker"), "worker");
        let start = Instant::now();
        assert_eq!(stop_cause(&scripted().batch.shared, &SchedError::protocol("x"), "worker"), "worker");
        assert!(start.elapsed().as_secs_f64() < STOP_CAUSE_SECONDS);
    }

    #[test]
    fn the_first_stop_cause_stays() {
        let s = scripted();
        read(&s.batch.shared, "not JSON\n");
        assert_eq!(s.batch.shared.fatal().as_deref(), Some(INVALID_EVENT));
        let s = scripted();
        read(&s.batch.shared, "");
        assert_eq!(s.batch.shared.fatal().as_deref(), Some(ENGINE_STOPPED));
        read(&s.batch.shared, "not JSON\n");
        assert_eq!(s.batch.shared.fatal().as_deref(), Some(ENGINE_STOPPED));
    }
}

#[cfg(test)]
mod token_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn native_and_extended_lines_match_full_parser(request in any::<u64>(), generation in any::<u32>(),
            token in -1..248320i64, suffix in prop::sample::select(vec!["}","}\n",",\"extra\":1}","}x",".5}","e5}","",",\"id\":3}"])) {
            let line = format!(r#"{{"event":"token","request_id":{request},"slot_generation":{generation},"id":{token}{suffix}"#);
            let expected = pyjson::loads(&line).map(|v|pyjson::dumps(&v)).ok();
            let actual = parse_event_line(line.as_bytes()).map(|v|pyjson::dumps(&v)).ok();
            prop_assert_eq!(actual,expected);
        }
    }

    #[test]
    fn only_plain_canonical_decimal_fields_take_the_shortcut() {
        let line = r#"{"event":"token","request_id":1,"slot_generation":2,"id":0}"#;
        assert!(plain_token(line).is_some());
        for invalid in ["00", "01", "+1", "", "1 ", "１２"] {
            assert!(plain_token(&line.replace(":0}", &format!(":{invalid}}}"))).is_none());
        }
    }
}

#[cfg(test)]
mod bounded_read_tests {
    use super::super::testkit::scripted;
    use super::*;
    use std::io::{self, BufRead, Read};

    struct NoNewlineStream {
        prefix: Vec<u8>,
        prefix_pos: usize,
        remaining_filler: usize,
        chunk: Vec<u8>,
        consumed: usize,
    }

    impl NoNewlineStream {
        fn new(prefix: &[u8], filler_bytes: usize) -> Self {
            Self {
                prefix: prefix.to_vec(),
                prefix_pos: 0,
                remaining_filler: filler_bytes,
                chunk: vec![b'a'; 8192],
                consumed: 0,
            }
        }
    }

    impl Read for NoNewlineStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let available = self.fill_buf()?;
            let n = available.len().min(buf.len());
            buf[..n].copy_from_slice(&available[..n]);
            self.consume(n);
            Ok(n)
        }
    }

    impl BufRead for NoNewlineStream {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if self.prefix_pos < self.prefix.len() {
                return Ok(&self.prefix[self.prefix_pos..]);
            }
            if self.remaining_filler == 0 {
                return Ok(&[]);
            }
            let n = self.remaining_filler.min(self.chunk.len());
            Ok(&self.chunk[..n])
        }

        fn consume(&mut self, amt: usize) {
            self.consumed += amt;
            if self.prefix_pos < self.prefix.len() {
                self.prefix_pos = (self.prefix_pos + amt).min(self.prefix.len());
            } else {
                self.remaining_filler = self.remaining_filler.saturating_sub(amt);
            }
        }
    }

    #[test]
    fn multi_megabyte_non_newline_stream_stops_at_event_byte_cap() {
        let s = scripted();
        let queue = BoundedQueue::new(8);
        let mut stream = NoNewlineStream::new(b"", 4 * 1024 * 1024);
        read_events(&mut stream, &queue, s.batch.shared.as_ref());
        assert_eq!(s.batch.shared.fatal().as_deref(), Some(INVALID_EVENT));
        assert!(
            stream.consumed <= 4 * MAX_EVENT_CHARS + 1,
            "reader consumed {} bytes without newline, exceeding cap {}",
            stream.consumed,
            4 * MAX_EVENT_CHARS + 1
        );
        assert!(queue.get_timeout(0.0).is_none());
    }

    #[test]
    fn valid_event_followed_by_runaway_line_delivers_first_then_stops_bounded() {
        let s = scripted();
        let queue = BoundedQueue::new(8);
        let prefix = b"{\"event\":\"ready\"}\n";
        let mut stream = NoNewlineStream::new(prefix, 4 * 1024 * 1024);
        read_events(&mut stream, &queue, s.batch.shared.as_ref());
        assert_eq!(s.batch.shared.fatal().as_deref(), Some(INVALID_EVENT));
        let first = queue.get_timeout(0.0).expect("first valid event delivered");
        assert_eq!(first.get("event").and_then(Value::as_str), Some("ready"));
        assert!(
            stream.consumed <= prefix.len() + 4 * MAX_EVENT_CHARS + 1,
            "reader consumed {} bytes total, exceeding bounded cap",
            stream.consumed
        );
    }

    #[test]
    fn max_utf8_event_chars_line_succeeds_and_one_more_char_fails() {
        // 4-byte UTF-8 JSON string of exact MAX_EVENT_CHARS chars (quotes + 65533 emoji + newline = 65536 chars, 262135 bytes).
        let ok_line = format!("\"{}\"\n", "😀".repeat(MAX_EVENT_CHARS - 3));
        assert_eq!(ok_line.chars().count(), MAX_EVENT_CHARS);
        let s = scripted();
        let queue = BoundedQueue::new(8);
        read_events(&mut ok_line.as_bytes(), &queue, s.batch.shared.as_ref());
        assert!(queue.get_timeout(0.0).is_some(), "exact MAX_EVENT_CHARS multibyte line must parse");
        assert_eq!(s.batch.shared.fatal().as_deref(), Some(ENGINE_STOPPED));

        let too_long = format!("\"{}\"\n", "😀".repeat(MAX_EVENT_CHARS - 2));
        assert_eq!(too_long.chars().count(), MAX_EVENT_CHARS + 1);
        let s2 = scripted();
        let queue2 = BoundedQueue::new(8);
        read_events(&mut too_long.as_bytes(), &queue2, s2.batch.shared.as_ref());
        assert_eq!(s2.batch.shared.fatal().as_deref(), Some(INVALID_EVENT));
        assert!(queue2.get_timeout(0.0).is_none());
    }
}

#[cfg(test)]
mod drop_reap_tests {
    use super::super::backend::{os_environ, EngineConfig, Shared};
    use super::super::clock::SystemClock;
    use super::super::lines::CaptureSink;
    use super::*;

    fn child_reaped(pid: libc::pid_t) -> bool {
        let mut status: libc::c_int = 0;
        // SAFETY: waitpid(WNOHANG) queries whether pid is still an unreaped child of this process.
        let waited = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if waited == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ECHILD) {
            // SAFETY: kill(pid, 0) checks process existence without delivering a signal.
            let exists = unsafe { libc::kill(pid, 0) };
            return exists == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
        }
        false
    }

    fn force_cleanup(pid: libc::pid_t) {
        // SAFETY: test cleanup for an unreaped child created in this test.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
            libc::waitpid(pid, std::ptr::null_mut(), 0);
        }
    }

    #[test]
    fn dropping_live_subprocess_link_kills_and_reaps_child() {
        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        ));
        let script = r#"printf '{"event":"ready"}\n'; exec sleep 60"#;
        let process = SubprocessLink::spawn(
            &["/bin/sh".into(), "-c".into(), script.into()],
            &os_environ(),
            shared.clone(),
        )
        .expect("spawn");
        let ready = shared.next_event(process.as_ref()).expect("ready event");
        assert_eq!(ready.get("event").and_then(Value::as_str), Some("ready"));
        let pid = process.pid().expect("pid") as libc::pid_t;
        // SAFETY: kill(pid, 0) checks the live child spawned above.
        assert_eq!(unsafe { libc::kill(pid, 0) }, 0, "child should be alive before drop");

        drop(process);

        let reaped = child_reaped(pid);
        if !reaped {
            force_cleanup(pid);
        }
        assert!(reaped, "dropping SubprocessLink must kill and reap live child pid {pid}");
    }

    #[test]
    fn dropping_already_shutdown_subprocess_link_does_not_double_reap() {
        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        ));
        let script = r#"printf '{"event":"ready"}\n'; exec sleep 60"#;
        let process = SubprocessLink::spawn(
            &["/bin/sh".into(), "-c".into(), script.into()],
            &os_environ(),
            shared.clone(),
        )
        .expect("spawn");
        assert!(shared.next_event(process.as_ref()).is_ok());
        let pid = process.pid().expect("pid") as libc::pid_t;
        process.set_term_seconds(0.2);
        process.shutdown(0.0, shared.sink.as_ref()).expect("shutdown");
        assert!(process.poll().is_some());
        assert!(process.join_reader(5.0));

        drop(process);
        assert!(child_reaped(pid));
    }

    #[test]
    fn spawn_reader_failure_kills_and_reaps_child() {
        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        ));
        let observed_pid = Arc::new(Mutex::new(None::<libc::pid_t>));
        let pid_slot = observed_pid.clone();
        let result = SubprocessLink::spawn_with_streams_and_reader(
            &["/bin/sh".into(), "-c".into(), "echo $$; exec sleep 60".into()],
            &os_environ(),
            shared,
            None,
            move |stdout, _queue, _done, _obs| {
                let mut line = String::new();
                BufReader::new(stdout).read_line(&mut line).expect("read child pid");
                let pid: libc::pid_t = line.trim().parse().expect("parse child pid");
                *lock(&pid_slot) = Some(pid);
                Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
            },
        );
        assert!(result.is_err(), "reader thread spawn failure must return Err");
        let pid = lock(&observed_pid).expect("child pid observed before reader spawn failed");
        let reaped = child_reaped(pid);
        if !reaped {
            force_cleanup(pid);
        }
        assert!(reaped, "ChildGuard must kill and reap child pid {pid} when engine-reader spawn fails");
    }

    #[test]
    fn child_guard_kills_and_reaps_when_stdout_pipe_missing() {
        let child = Command::new("/bin/sh")
            .args(["-c", "exec sleep 60"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = child.id() as libc::pid_t;
        let result: SchedResult<()> = (|| {
            let mut guard = ChildGuard::new(child);
            let _stdout = guard
                .as_mut()
                .and_then(|c| c.stdout.take())
                .ok_or_else(|| SchedError::value("the engine has no stdout pipe"))?;
            Ok(())
        })();
        assert!(result.is_err());
        let reaped = child_reaped(pid);
        if !reaped {
            force_cleanup(pid);
        }
        assert!(reaped, "ChildGuard must kill and reap child pid {pid} when stdout take fails");
    }

    #[test]
    fn shutdown_unblocks_wedged_send_and_reaps_child() {
        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        ));
        let script = r#"printf '{"event":"ready"}\n'; exec sleep 60"#;
        let process = SubprocessLink::spawn(
            &["/bin/sh".into(), "-c".into(), script.into()],
            &os_environ(),
            shared.clone(),
        )
        .expect("spawn");
        let ready = shared.next_event(process.as_ref()).expect("ready event");
        assert_eq!(ready.get("event").and_then(Value::as_str), Some("ready"));
        let pid = process.pid().expect("pid") as libc::pid_t;

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (send_tx, send_rx) = std::sync::mpsc::channel();
        let p_send = process.clone();
        let sender = std::thread::spawn(move || {
            let payload = "x".repeat(2 * 1024 * 1024);
            started_tx.send(()).expect("signal sender start");
            let _ = send_tx.send(p_send.send(&payload));
        });
        started_rx.recv_timeout(Duration::from_secs(5)).expect("sender started");

        // Wait deterministically until the sender thread holds `self.stdin` blocked on the full pipe.
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_deadline {
            if process.stdin.try_lock().is_err() {
                break;
            }
            std::thread::yield_now();
        }
        assert!(process.stdin.try_lock().is_err(), "sender must hold stdin mutex on full pipe");

        let (shut_tx, shut_rx) = std::sync::mpsc::channel();
        let p_shut = process.clone();
        let sink = shared.sink.clone();
        let shutdown_thread = std::thread::spawn(move || {
            let _ = shut_tx.send(p_shut.shutdown(0.2, sink.as_ref()));
        });

        let shut_res = shut_rx.recv_timeout(Duration::from_secs(5));
        if shut_res.is_err() {
            force_cleanup(pid);
            let _ = sender.join();
            let _ = shutdown_thread.join();
            panic!("shutdown deadlocked while send() was blocked on a full stdin pipe");
        }
        shut_res.expect("shutdown completed").expect("shutdown returned Ok");
        let send_res = send_rx.recv_timeout(Duration::from_secs(5)).expect("sender unblocked");
        assert!(
            matches!(&send_res, Err(SchedError::Os { kind: "BrokenPipeError", .. })),
            "expected BrokenPipeError from unblocked send, got {send_res:?}"
        );
        sender.join().expect("sender joined");
        shutdown_thread.join().expect("shutdown joined");
        assert!(process.poll().is_some(), "child must have exited");
        assert!(process.stdin_closed(), "stdin must be closed");
        assert!(process.join_reader(5.0), "reader must exit");
        let reaped = child_reaped(pid);
        if !reaped {
            force_cleanup(pid);
        }
        assert!(reaped, "child pid {pid} must be reaped after shutdown");
    }

    #[test]
    fn send_times_out_on_full_pipe_and_shutdown_does_not_block_on_unsent() {
        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        ));
        let script = r#"printf '{"event":"ready"}\n'; exec sleep 60"#;
        let process = SubprocessLink::spawn(
            &["/bin/sh".into(), "-c".into(), script.into()],
            &os_environ(),
            shared.clone(),
        )
        .expect("spawn");
        let ready = shared.next_event(process.as_ref()).expect("ready event");
        assert_eq!(ready.get("event").and_then(Value::as_str), Some("ready"));
        let pid = process.pid().expect("pid") as libc::pid_t;

        process.set_write_timeout_seconds(0.05);
        let payload = "y".repeat(2 * 1024 * 1024);
        let send_res = process.send(&payload);
        assert!(
            matches!(&send_res, Err(SchedError::Os { kind: "TimeoutError", .. })),
            "expected TimeoutError on full pipe, got {send_res:?}"
        );
        // Unsent bytes remain buffered on a still-live non-reading child; shutdown must not block on flush.
        process.shutdown(0.2, shared.sink.as_ref()).expect("shutdown after timed-out send");
        assert!(process.poll().is_some(), "child must have exited");
        assert!(process.stdin_closed(), "stdin must be closed");
        assert!(process.join_reader(5.0), "reader must exit");
        let reaped = child_reaped(pid);
        if !reaped {
            force_cleanup(pid);
        }
        assert!(reaped, "child pid {pid} must be reaped");
    }
}

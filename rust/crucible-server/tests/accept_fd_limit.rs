//! The accept loop at the limit of open files. The limit is for the whole process, so this test has its own.
#![cfg(target_os = "linux")]
use crucible_server::error::{ApiError, Res};
use crucible_server::listener::Server;
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, JobRef, StreamState, Tokenizer};
use crucible_server::{Dict, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(20);

struct Fake;

impl Backend for Fake {
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        Err(ApiError::status("unused", 500).into())
    }
}

impl Tokenizer for Fake {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, _: &str) -> bool {
        false
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        Ok((vec![], vec![]))
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        Ok(String::new())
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

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn emit(&self, _: &str) {}
    fn stderr(&self, text: &str) {
        self.0.lock().unwrap().push(text.into());
    }
}

/// The time from one pass of the accept loop to the next one, in seconds.
fn pass(server: &Server) -> f64 {
    let (start, before) = (Instant::now(), server.alive_at());
    while server.alive_at() == before {
        assert!(start.elapsed() < WAIT, "the accept loop stands still");
        std::hint::spin_loop();
    }
    server.alive_at() - before
}

/// Set the soft limit of open files, and return the one before.
fn limit_files(soft: u64) -> u64 {
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: one valid rlimit for both calls.
    unsafe {
        assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit), 0);
        let before = std::mem::replace(&mut limit.rlim_cur, soft);
        assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &limit), 0);
        before
    }
}

/// At the limit, accept fails and the connection stays in the backlog, so poll returns at once. The loop must sleep and
/// write one log line, and it must take the connection when a file closes.
#[test]
fn the_accept_loop_waits_for_a_file_without_a_spin() {
    let log = Arc::new(Lines::default());
    let options = ServiceOptions::default();
    let server = Server::new(Arc::new(Service::new(Arc::new(Fake), Arc::new(Fake), options, None, None, log.clone())));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
    client.set_read_timeout(Some(WAIT)).unwrap();
    let failures = || log.0.lock().unwrap().iter().filter(|line| line.contains("os error 24")).count();
    // File 0 is open, so each new file is above the limit. poll() refuses a limit of 0.
    let before = limit_files(1);
    let start = Instant::now();
    let serving = server.clone();
    let accept = std::thread::spawn(move || serving.serve(listener));
    while failures() == 0 && start.elapsed() < WAIT {
        std::thread::yield_now();
    }
    // From the first line on, each pass has a failed call and a sleep, which is never shorter than its time.
    let shortest = (0..5).map(|_| pass(&server)).fold(f64::INFINITY, f64::min);
    let lines = failures();
    let most = 1 + start.elapsed().as_secs() / 10;
    limit_files(before);
    let mut reply = String::new();
    client.read_to_string(&mut reply).unwrap();
    server.stop.store(true, Ordering::SeqCst);
    accept.join().unwrap();
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    assert!(shortest > 0.049, "the loop makes a pass in {shortest} s");
    assert!((1..=most).contains(&(lines as u64)), "{lines} lines");
}

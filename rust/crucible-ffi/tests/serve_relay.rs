//! The serve line ([ServeLine]) on the CPU fake library, whose serve line relays the batch-v1 loop to
//! server/tests/fake_batch_engine.py in a child process (engine/ffi/serve_relay.cc). The fake engine reads its FAKE_*
//! switches from the environment that the child gets at the start, so each test holds ENV while it sets them and
//! runs. Its own test binary: the other tests (threads of one process) must not see these variables.
#![cfg(all(feature = "static-fake", not(feature = "engine")))]
use crucible_ffi::{ServeConfig, ServeLine, Status};
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};

static ENV: Mutex<()> = Mutex::new(());

/// The FAKE_* switches of one test, removed at its end. Holds ENV for the whole test.
struct Fake {
    names: Vec<&'static str>,
    _lock: MutexGuard<'static, ()>,
}

impl Fake {
    fn new(switches: &[(&'static str, &str)]) -> Fake {
        let lock = ENV.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fake_batch_engine.py");
        let script = script.canonicalize().expect("tests/fake_batch_engine.py");
        std::env::set_var("FAKE_SERVE_COMMAND", format!("python3 -I {}", script.display()));
        for (name, value) in switches {
            std::env::set_var(name, value);
        }
        Fake { names: switches.iter().map(|(name, _)| *name).collect(), _lock: lock }
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        for name in &self.names {
            std::env::remove_var(name);
        }
        std::env::remove_var("FAKE_SERVE_COMMAND");
    }
}

/// The lines that the sink got, as text.
#[derive(Clone, Default)]
struct Lines(Rc<RefCell<Vec<String>>>);

impl Lines {
    fn sink(&self) -> impl FnMut(&[u8]) + 'static {
        let lines = self.0.clone();
        move |line| lines.borrow_mut().push(String::from_utf8(line.to_vec()).expect("UTF-8 line"))
    }
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.0.borrow_mut())
    }
}

fn config() -> ServeConfig {
    ServeConfig::new("/no/checkpoint", ["--streams", "2", "--ctx", "128"])
}

fn event(line: &str) -> &str {
    let rest = line.split("\"event\": \"").nth(1).unwrap_or("");
    &rest[..rest.find('"').unwrap_or(0)]
}

fn events(lines: &[String]) -> Vec<&str> {
    lines.iter().map(|line| event(line)).collect()
}

const OPEN: &str = r#"{"op":"open","request_id":1,"request":{"ids":[1,2,3,4,5],"max_tokens":3,"spec":0}}"#;

#[test]
fn open_prefill_step_close_and_ping() {
    let _fake = Fake::new(&[("FAKE_PING", "1"), ("FAKE_PREFILL_ROWS", "2")]);
    let lines = Lines::default();
    let mut serve = ServeLine::start(&config(), lines.sink()).expect("start");
    let ready = lines.take();
    assert_eq!(events(&ready), ["ready"]);
    assert!(ready[0].contains("\"protocol\": \"batch-v1\""), "{ready:?}");

    serve.command(r#"{"op":"ping"}"#).expect("ping");
    assert_eq!(lines.take(), [r#"{"event": "batch_end", "op": "ping"}"#]);

    serve.command(OPEN).expect("open");
    assert_eq!(events(&lines.take()), ["opened", "batch_end"]);
    // 5 prompt rows in chunks of 2: the third prefill gives the first token.
    serve.command(r#"{"op":"prefill","request_id":1}"#).expect("prefill");
    serve.command(r#"{"op":"prefill","request_id":1}"#).expect("prefill");
    assert_eq!(events(&lines.take()), ["batch_end", "batch_end"]);
    serve.command(r#"{"op":"prefill","request_id":1}"#).expect("prefill");
    assert_eq!(events(&lines.take()), ["token", "batch_end"]);
    serve.command(r#"{"op":"step","request_ids":[1]}"#).expect("step");
    serve.command(r#"{"op":"step","request_ids":[1]}"#).expect("step");
    let decoded = lines.take();
    assert_eq!(events(&decoded), ["token", "batch_end", "token", "done", "batch_end"], "{decoded:?}");

    serve.command(r#"{"op":"open","request_id":2,"request":{"ids":[4],"max_tokens":3,"spec":0}}"#).expect("open");
    serve.command(r#"{"op":"close","request_id":2}"#).expect("close");
    assert_eq!(events(&lines.take()), ["opened", "batch_end", "batch_end"]);
    serve.stop().expect("stop");
}

#[test]
fn a_request_error_event_keeps_the_loop() {
    let _fake = Fake::new(&[("FAKE_REJECT_TOKEN", "5"), ("FAKE_PING", "1")]);
    let lines = Lines::default();
    let mut serve = ServeLine::start(&config(), lines.sink()).expect("start");
    lines.take();
    serve.command(OPEN).expect("open");
    let got = lines.take();
    assert_eq!(events(&got), ["error", "batch_end"]);
    assert!(got[0].contains("fixture request rejected"), "{got:?}");
    serve.command(r#"{"op":"ping"}"#).expect("ping after the error");
    serve.stop().expect("stop");
}

#[test]
fn a_poisoned_loop_ends_with_exit_status_1() {
    // A failed prompt end: the error line follows the prefill's batch_end and the engine exits 1. The relay sees
    // both at the next call.
    let _fake = Fake::new(&[("FAKE_SETTLE_ERROR", "1"), ("FAKE_PING", "1")]);
    let lines = Lines::default();
    let mut serve = ServeLine::start(&config(), lines.sink()).expect("start");
    serve.command(OPEN).expect("open");
    serve.command(r#"{"op":"prefill","request_id":1}"#).expect("prefill");
    lines.take();
    let error = serve.command(r#"{"op":"ping"}"#).expect_err("the loop ended");
    assert_eq!(error.status, Status::Poisoned, "{error}");
    let got = lines.take();
    assert_eq!(events(&got), ["error"]);
    assert!(got[0].contains("prompt end failed"), "{got:?}");
    assert_eq!(serve.command(r#"{"op":"ping"}"#).err().map(|e| e.status), Some(Status::Poisoned));
    let exit = serve.stop().expect_err("a poisoned loop does not exit 0");
    assert_eq!((exit.error.status, exit.exit_status), (Status::Poisoned, 1));
}

#[test]
fn stop_during_work_flushes_and_exits_0() {
    let _fake = Fake::new(&[("FAKE_PREFILL_ROWS", "2"), ("FAKE_FLUSH_DELAY", "0.2")]);
    let lines = Lines::default();
    let mut serve = ServeLine::start(&config(), lines.sink()).expect("start");
    serve.command(OPEN).expect("open");
    serve.command(r#"{"op":"open","request_id":2,"request":{"ids":[7],"max_tokens":9,"spec":0}}"#).expect("open");
    serve.command(r#"{"op":"prefill","request_id":2}"#).expect("prefill");
    serve.command(r#"{"op":"prefill","request_id":1}"#).expect("prefill");
    serve.command(r#"{"op":"step","request_ids":[2]}"#).expect("step");
    serve.stop().expect("stop with requests in flight");
    // A drop also stops a loop.
    let dropped = ServeLine::start(&config(), lines.sink()).expect("start");
    drop(dropped);
}

#[test]
fn an_admission_refusal_gives_its_line_and_exit_status_4() {
    let _fake = Fake::new(&[("FAKE_ADMISSION_REFUSED", "1")]);
    let lines = Lines::default();
    let Err(exit) = ServeLine::start(&config(), lines.sink()) else { panic!("the start must fail") };
    assert_eq!((exit.error.status, exit.exit_status), (Status::Refused, 4), "{exit}");
    assert_eq!(events(&lines.take()), ["admission_refused"]);
}

#[test]
fn bad_arguments_fail_before_the_start() {
    let _fake = Fake::new(&[]);
    let lines = Lines::default();
    let Err(exit) = ServeLine::start(&ServeConfig::new("/no/checkpoint", ["--ctx", "128"]), lines.sink()) else {
        panic!("--streams is required")
    };
    assert_eq!((exit.error.status, exit.exit_status), (Status::InvalidArgument, 2));
    let Err(exit) = ServeLine::start(&ServeConfig::new("bad\0path", ["--streams", "1"]), lines.sink()) else {
        panic!("a NUL byte is refused")
    };
    assert_eq!(exit.error.status, Status::InvalidArgument);
    assert!(lines.take().is_empty());

    let mut serve = ServeLine::start(&config(), lines.sink()).expect("start");
    let error = serve.command("{\"op\":\"ping\"}\n{\"op\":\"ping\"}").expect_err("a newline is refused");
    assert_eq!(error.status, Status::InvalidArgument);
    serve.stop().expect("stop");
}

#[test]
fn a_panic_in_the_sink_resumes_after_the_call() {
    let _fake = Fake::new(&[("FAKE_PING", "1")]);
    let seen = Lines::default();
    let mut record = seen.sink();
    let mut serve = ServeLine::start(&config(), move |line: &[u8]| {
        record(line);
        if line.starts_with(br#"{"event": "batch_end", "op": "ping""#) {
            panic!("sink panic");
        }
    })
    .expect("start");
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| serve.command(r#"{"op":"ping"}"#)));
    let payload = caught.expect_err("the panic resumes");
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"sink panic"));
    // The loop goes on, and the panicked sink is never called again (sticky panic).
    serve.command(OPEN).expect("open after the panic");
    assert_eq!(events(&seen.take()), ["ready", "batch_end"]);
    serve.stop().expect("stop");
}

#[test]
fn stopping_sibling_serve_line_in_sink_succeeds_while_nested_start_is_reentrant() {
    let _fake = Fake::new(&[("FAKE_PING", "1")]);
    let sibling_lines = Lines::default();
    let sibling = ServeLine::start(&config(), sibling_lines.sink()).expect("start sibling");
    sibling_lines.take();
    #[derive(Debug, PartialEq, Eq)]
    struct NestedOutcome {
        cmd: Result<(), Status>,
        stop: Result<(), Status>,
        nested_start: Status,
    }
    let sibling_slot = Rc::new(RefCell::new(Some(sibling)));
    let nested_results: Rc<RefCell<Option<NestedOutcome>>> = Rc::new(RefCell::new(None));
    let slot_cb = sibling_slot.clone();
    let res_cb = nested_results.clone();
    let mut outer = ServeLine::start(&config(), move |line: &[u8]| {
        if !line.starts_with(br#"{"event": "batch_end", "op": "ping""#) {
            return;
        }
        if let Some(mut sib) = slot_cb.borrow_mut().take() {
            let cmd = sib.command(r#"{"op":"ping"}"#).map_err(|e| e.status);
            let stop = sib.stop().map_err(|e| e.error.status);
            let nested_start = ServeLine::start(&config(), |_| {})
                .err()
                .expect("nested start must be refused")
                .error
                .status;
            *res_cb.borrow_mut() = Some(NestedOutcome { cmd, stop, nested_start });
        }
    })
    .expect("start outer");
    outer.command(r#"{"op":"ping"}"#).expect("outer ping");
    outer.stop().expect("stop outer");
    assert_eq!(
        *nested_results.borrow(),
        Some(NestedOutcome { cmd: Ok(()), stop: Ok(()), nested_start: Status::Reentrant }),
        "sibling command/stop must succeed while nested start stays CRUCIBLE_E_REENTRANT"
    );
    assert_eq!(events(&sibling_lines.take()), ["batch_end"]);
}

//! The choices of one n > 1 request on the fake engine process (tests/fake_batch_engine.py).
use super::backend::SubmitOptions;
use super::batch_backend::batch_submit_choices;
use super::job::SchedJob;
use super::lines::int_of;
use super::testkit::{collect_done, fake_options, freeze_clock, request, start, v, Scratch, Started};
use crate::request::Request;
use crucible_chat::Value;
use std::sync::Arc;

fn choices(n: u64, max_tokens: i64) -> Vec<Request> {
    (0..n).map(|i| Request { seed: 7 + i, ..request(max_tokens) }).collect()
}

fn submit(server: &Started, ids: &[i64], requests: &[Request]) -> Vec<Arc<SchedJob>> {
    batch_submit_choices(&server.shared, ids, requests, &SubmitOptions::new(), &mut || false).expect("submit")
}

fn commands(scratch: &Scratch, op: &str) -> Vec<Value> {
    let lines = scratch.read("commands");
    lines.lines().map(v).filter(|c| c.get("op").and_then(Value::as_str) == Some(op)).collect()
}

fn run(fork: Option<&str>) -> Vec<Value> {
    run_with(fork, "auto")
}

fn run_with(fork: Option<&str>, cache_control: &str) -> Vec<Value> {
    let scratch = Scratch::new();
    let log = scratch.file("commands");
    let mut env = vec![("FAKE_COMMAND_LOG", log.as_str()), ("FAKE_SLOT_CONTEXTS", "128,128,128,128")];
    env.extend(fork.map(|mode| ("FAKE_FORK", mode)));
    let mut options = fake_options(&env);
    options.streams = 4;
    freeze_clock(&mut options);
    let server = start(options);
    let requests: Vec<_> =
        choices(4, 5).into_iter().map(|r| Request { cache_control: cache_control.into(), ..r }).collect();
    let jobs = submit(&server, &[40, 41, 42], &requests);
    assert_eq!(jobs.len(), 4);
    for job in &jobs {
        assert_eq!(collect_done(job).0, [43, 44, 45, 46, 47]);
    }
    assert_eq!(server.pending_tokens(), 0);
    commands(&scratch, "open")
}

#[test]
fn siblings_fork_the_leader_with_their_own_seeds() {
    let opens = run(Some("1"));
    let field = |key: &str| opens.iter().map(|open| int_of(open.get(key))).collect::<Vec<_>>();
    assert_eq!(field("fork_children"), [Some(3), None, None, None]);
    assert_eq!(field("fork_from"), [None, Some(1), Some(1), Some(1)]);
    let seeds: Vec<_> = opens.iter().map(|open| int_of(open.get("request").unwrap().get("seed"))).collect();
    assert_eq!(seeds, [Some(7), Some(8), Some(9), Some(10)]);
}

#[test]
fn an_engine_that_refuses_a_fork_still_ends_each_choice() {
    assert_eq!(run(Some("cold")).len(), 4);
}

/// An older engine sees no new field. Each choice is an ordinary request.
#[test]
fn an_engine_without_fork_gets_ordinary_opens() {
    let opens = run(None);
    assert_eq!(opens.len(), 4);
    assert!(opens.iter().all(|open| open.as_dict().unwrap().len() == 3), "{opens:?}");
}

/// A bypass and a refresh ask for their own prompt.
#[test]
fn only_auto_cache_control_forks() {
    for cache_control in ["bypass", "refresh"] {
        let opens = run_with(Some("1"), cache_control);
        assert_eq!(opens.len(), 4);
        assert!(opens.iter().all(|open| open.as_dict().unwrap().len() == 3), "{opens:?}");
    }
}

/// The bytes of the open of a single choice do not depend on the fork capability.
#[test]
fn a_single_request_sends_the_same_open() {
    let lines = ["", "1"].map(|mode| {
        let scratch = Scratch::new();
        let log = scratch.file("commands");
        let server = start(fake_options(&[("FAKE_COMMAND_LOG", &log), ("FAKE_FORK", mode)]));
        let job = server.submit_job(&[5, 6], &choices(1, 3)[0], &SubmitOptions::new()).unwrap();
        assert_eq!(collect_done(&job).0, [7, 8, 9]);
        scratch.read("commands")
    });
    assert_eq!(lines[0], lines[1]);
}

/// A 16-choice request reserves one prompt of the queue budget.
#[test]
fn a_group_reserves_one_prompt() {
    let server = start(fake_options(&[("FAKE_FORK", "1"), ("FAKE_DELAY", "0.05")]));
    super::sync::lock(&server.shared.admission).limit = 4;
    let jobs = submit(&server, &[1, 2, 3], &choices(2, 2));
    for job in &jobs {
        assert_eq!(collect_done(job).0, [4, 5]);
    }
    assert_eq!(server.pending_tokens(), 0);
}

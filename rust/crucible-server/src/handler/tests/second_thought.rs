//! NemoChonk can write [THINK] again after a close. The think cap and the loop guard hold for each thought of the reply,
//! and a model that does not stop thinking ends after a fixed number of closes.
use super::jobs::{turn, Turn, PROMPT};
use super::native_close::{detail, run_jobs, run_with, Run, CLOSE};
use super::*;
use proptest::prelude::*;

/// The first job, and one continuation for each close that the server can write.
const MOST_JOBS: usize = 5;
/// thinking_loop::MIN_EXACT_SPAN
const LOOP_SPAN: usize = 80;
const CLOSED: &str = "\n\nTime is up.";

fn words(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("w{i} ")).collect()
}

fn looped(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("l{} ", i % 4)).collect()
}

fn job(head: &[&str], rest: &[String], reason: &'static str) -> Turn {
    let pieces: Vec<&str> = head.iter().copied().chain(rest.iter().map(String::as_str)).collect();
    turn(&pieces, reason)
}

fn answer() -> Turn {
    turn(&["Done.", ""], "stop")
}

fn int(run: &Run, key: &str) -> Option<i64> {
    match detail(run, key) {
        Some(Value::Int(n)) => Some(n),
        _ => None,
    }
}

fn check(run: &Run, jobs: usize, content: &str, reason: &str, note: &str) {
    assert_eq!(run.seen.lock().unwrap().len(), jobs, "{note}");
    assert_eq!((run.content.as_str(), run.reason.as_str()), (content, reason), "{note}");
}

/// The think cap is max_tokens - room. It holds for a thought that opens after the close.
#[test]
fn a_second_thought_after_the_cap_closes_at_once() {
    let first = turn(&["[THINK]", "a ", "b ", "c ", "d "], "stop");
    for stream in [false, true] {
        for rest in [words(200), looped(200)] {
            let run = run_jobs(stream, 200, 196, "", &[first.clone(), job(&["[THINK]"], &rest, "length"), answer()]);
            check(&run, 3, "Done.", "stop", "the cap closes the second thought");
            assert_eq!(run.reasoning, format!("a b c {CLOSED}{CLOSED}"));
            // 4 tokens, the close, and the marker of the second thought.
            assert_eq!(int(&run, "reasoning_closed_at"), Some(8));
            assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("answer_room"));
        }
    }
}

/// The loop guard does not replace the cap of the request.
#[test]
fn the_cap_stays_after_the_loop_guard_closes_a_thought() {
    for stream in [false, true] {
        let jobs = [job(&["[THINK]"], &looped(200), "length"), job(&["[THINK]"], &words(200), "length"), answer()];
        let run = run_jobs(stream, 250, 130, "", &jobs);
        check(&run, 3, "Done.", "stop", "the guard at 81, then the cap at 120");
        assert_eq!(int(&run, "reasoning_closed_at"), Some(120));
        assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("answer_room"));
    }
}

/// Each thought has its own guard, after a close by the model and after a close by the server.
#[test]
fn each_thought_has_a_loop_guard() {
    for stream in [false, true] {
        let jobs = [job(&["[THINK]", "a", "[/THINK]", "[THINK]"], &looped(200), "length"), answer()];
        let run = run_jobs(stream, 200, 0, "", &jobs);
        check(&run, 2, "Done.", "stop", "no cap");
        assert_eq!(int(&run, "reasoning_closed_at"), Some(4 + LOOP_SPAN as i64));
        assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("loop_guard"));

        let jobs = [job(&["[THINK]"], &looped(200), "length"), job(&["[THINK]"], &looped(200), "length"), answer()];
        let run = run_jobs(stream, 400, 0, "", &jobs);
        check(&run, 3, "Done.", "stop", "the guard closes two thoughts");
        assert_eq!(int(&run, "reasoning_closed_at"), Some(2 * (1 + LOOP_SPAN as i64) + 3));
    }
}

/// The model answers over the token count of the cap, and opens a thought after it.
#[test]
fn a_thought_that_opens_above_the_cap_closes_at_once() {
    let head = ["[THINK]", "a", "[/THINK]", "x ", "y ", "z ", "q ", "[THINK]"];
    for stream in [false, true] {
        let run = run_jobs(stream, 200, 194, "", &[job(&head, &looped(200), "length"), answer()]);
        check(&run, 2, "x y z q Done.", "stop", "cap 6");
        assert_eq!(run.reasoning, format!("a{CLOSED}"));
        assert_eq!(int(&run, "reasoning_closed_at"), Some(8));
        // A thought that opens below the cap goes on to the cap.
        let head = ["[THINK]", "a", "[/THINK]", "[THINK]"];
        let run = run_jobs(stream, 200, 180, "", &[job(&head, &looped(200), "length"), answer()]);
        check(&run, 2, "Done.", "stop", "cap 20");
        assert_eq!(int(&run, "reasoning_closed_at"), Some(20));
    }
}

/// An open call in a thought is not a thought that the server can close (native_close.rs).
#[test]
fn an_open_call_in_a_thought_runs_to_its_end() {
    let tools = r#","tools":[{"type":"function","function":{"name":"ping"}}]"#;
    let head = ["[THINK]", "a", "[TOOL_CALLS]", "ping", "[ARGS]", "{}"];
    for stream in [false, true] {
        let run = run_jobs(stream, 200, 180, tools, &[job(&head, &looped(200), "length")]);
        assert_eq!(run.seen.lock().unwrap().len(), 1);
        assert_eq!(run.reason, "length");
    }
}

/// A model that thinks again after each close gets no job after the last permitted one.
#[test]
fn a_model_that_always_thinks_again_ends() {
    for stream in [false, true] {
        for (room, rest) in [(996, words(20)), (0, looped(200))] {
            let turns: Vec<_> = (0..40).map(|_| job(&["[THINK]"], &rest, "length")).collect();
            let run = run_jobs(stream, 1000, room, "", &turns);
            check(&run, MOST_JOBS, "", "length", "the last thought ends the reply");
            assert_eq!(run.reasoning.matches(CLOSED).count(), MOST_JOBS - 1);
        }
    }
}

/// With the guard off (CRUCIBLE_EXACT=1 does the same) and no cap, the server never closes a thought.
#[test]
fn a_second_thought_without_limits_uses_all_tokens() {
    let jobs = [job(&["[THINK]", "a", "[/THINK]", "[THINK]"], &looped(300), "length")];
    let opt = ServiceOptions { thinking_loop_guard: false, thinking_answer_room: Some(0), ..Default::default() };
    for stream in [false, true] {
        let run = run_with(stream, 200, opt.clone(), "", &jobs);
        check(&run, 1, "", "length", "no limits");
        assert!(detail(&run, "reasoning_closed_at").is_none());
    }
}

/// The channel after each token, as the v15 grammar has it. Without tools, a call marker is only text.
#[derive(Clone, Copy, PartialEq)]
enum Channel {
    Answer,
    Thought,
    Call { in_thought: bool },
}

fn channel_after(channel: Channel, piece: &str, tools: bool) -> Channel {
    use Channel::*;
    match (channel, piece) {
        (Call { in_thought: true }, "[/THINK]") => Answer,
        (Call { .. }, _) => channel,
        (_, "[THINK]") => Thought,
        (_, "[/THINK]") => Answer,
        (_, "[TOOL_CALLS]") if tools => Call { in_thought: channel == Thought },
        _ => channel,
    }
}

/// The thought ends in an exact cycle that is long enough for the guard (thinking_loop.rs, rule A).
fn loops(thought: &[&str]) -> bool {
    (1..=thought.len() / 4).any(|period| {
        let span = LOOP_SPAN.max(period * if period <= 3 { 5 } else { 4 });
        let Some(from) = thought.len().checked_sub(span) else { return false };
        (from + period..thought.len()).all(|i| thought[i] == thought[i - period])
    })
}

struct Limits {
    max_tokens: usize,
    cap: Option<usize>,
    guard: bool,
    tools: bool,
}

/// The reply that the limits permit: the prompt of each job, and the output tokens. A thought that reaches the cap or
/// loops gets no other token of the model, and the server closes at most MOST_JOBS - 1 thoughts.
fn permitted(jobs: &[Vec<String>], limits: &Limits) -> (Vec<String>, usize) {
    let (mut out, mut prompts): (Vec<&str>, Vec<String>) = (vec![], vec![PROMPT.into()]);
    for pieces in jobs {
        let (mut channel, mut thought, mut closed) = (Channel::Answer, vec![], false);
        for piece in pieces.iter().take(limits.max_tokens - out.len()) {
            out.push(piece);
            if piece.is_empty() {
                break;
            }
            let was = channel;
            channel = channel_after(was, piece, limits.tools);
            if (was, channel) == (Channel::Thought, Channel::Thought) {
                thought.push(piece.as_str());
            } else {
                thought.clear();
            }
            let capped = limits.cap.is_some_and(|cap| out.len() >= cap);
            if channel == Channel::Thought && (capped || (limits.guard && loops(&thought))) {
                closed = prompts.len() < MOST_JOBS;
                break;
            }
        }
        if !closed {
            break;
        }
        let room = limits.max_tokens - out.len();
        out.extend(CLOSE.iter().skip(if room > CLOSE.len() { 0 } else { CLOSE.len() - 1 }).take(room));
        if out.len() == limits.max_tokens {
            break;
        }
        prompts.push(format!("{PROMPT}{}", out.concat()));
    }
    (prompts, out.len())
}

fn script() -> impl Strategy<Value = Vec<String>> {
    let control = prop::sample::select(vec!["[THINK]", "[THINK]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"]);
    let segment = prop_oneof![
        5 => control.prop_map(|piece| vec![piece.to_string()]),
        3 => (0usize..40, 1usize..30).prop_map(|(from, n)| (from..from + n).map(|i| format!("w{i} ")).collect()),
        3 => (1usize..30, 1usize..150).prop_map(|(cycle, n)| (0..n).map(|i| format!("l{} ", i % cycle)).collect()),
        1 => Just(vec![String::new()]),
    ];
    prop::collection::vec(segment, 1..9).prop_map(|parts| {
        let mut pieces = parts.concat();
        // The engine ends a job at its stop token.
        if let Some(stop) = pieces.iter().position(String::is_empty) {
            pieces.truncate(stop + 1);
        }
        pieces
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 192, ..Default::default() })]

    /// No order of thoughts, calls, loops and stops passes the cap or the guard, and the number of jobs has a limit.
    #[test]
    fn no_order_of_thoughts_passes_a_limit(
        jobs in prop::collection::vec(script(), MOST_JOBS + 1),
        max_tokens in 8usize..400,
        cap in prop::option::weighted(0.7, 1usize..200),
        guard in prop::bool::weighted(0.8),
        tools in any::<bool>(),
        stream in any::<bool>(),
    ) {
        let cap = cap.filter(|cap| cap + 2 <= max_tokens);
        let extra = if tools { r#","tools":[{"type":"function","function":{"name":"ping"}}]"# } else { "" };
        let opt = ServiceOptions {
            thinking_answer_room: Some(cap.map_or(0, |cap| (max_tokens - cap) as i64)),
            thinking_loop_guard: guard,
            ..Default::default()
        };
        let turns: Vec<_> = jobs.iter().map(|pieces| job(&[], pieces, "length")).collect();
        let run = run_with(stream, max_tokens as i64, opt, extra, &turns);
        let (prompts, tokens) = permitted(&jobs, &Limits { max_tokens, cap, guard, tools });
        let sent: Vec<String> = run.seen.lock().unwrap().iter().map(|seen| seen.text.clone()).collect();
        prop_assert!(sent.len() <= MOST_JOBS);
        prop_assert_eq!(sent, prompts);
        prop_assert!(matches!(run.usage.get("completion_tokens"), Some(Value::Int(n)) if *n == tokens as i64),
            "{:?}, not {} tokens", run.usage, tokens);
    }
}

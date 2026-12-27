//! An implicit grammar (structured::implicit) never fails, stalls or pauses a request: the job opens without it.
use super::state_order_tests::*;
use super::*;
use crate::sched::clock::Clock;
use crate::sched::constraint::{COMPILE_WAIT_SECONDS, IMPLICIT_WAIT_SECONDS};
use crate::sched::job::JobParts;
use proptest::prelude::*;

const REFUSALS: [&str; 7] = [
    BUSY,
    "constraint_limit: the grammar compile exceeds kHelperDeadlineMs = 5000",
    "constraint_compile: the grammar helper does not run",
    "constraint_unsupported: this engine has no structured output",
    "constraint_replay: the output so far breaks the constraint",
    "constraint_vocab: the tokenizer file does not open",
    "unknown constraint field; check the serve protocol documentation",
];

fn constrained(implicit: bool, after: Option<&Arc<SchedJob>>) -> Arc<SchedJob> {
    let ids = [1, 2, 3];
    let fields = d(r#"{"max_tokens": 9, "constraint": {"kind": "structural_tag"}, "constraint_from": 2}"#);
    let (payload, _) = crate::sched::payload::Payload::prepare(fields, &ids);
    let mut parts = JobParts::new(payload.fields, 0.0);
    parts.implicit_constraint = implicit;
    parts.after = after.cloned();
    SchedJob::with_prompt(parts, payload.prompt)
}

/// The request of the last open, and whether it had the grammar.
fn last_open(s: &Scripted) -> (Value, bool) {
    let commands = s.link.commands();
    let open = commands.iter().rev().find(|c| c.get("op").and_then(Value::as_str) == Some("open")).expect("an open");
    let request = open.get("request").expect("a request").clone();
    let fields = ["constraint", "constraint_from"].map(|key| request.get(key).is_some());
    assert_eq!(fields[0], fields[1], "the engine refuses constraint_from alone");
    (request, fields[0])
}

/// The engine refuses each open with a grammar and opens each other one.
fn answer_grammar(refusal: &'static str) -> impl Fn(&Value) -> Vec<Value> {
    move |command| {
        let grammar = command.get("request").and_then(|r| r.get("constraint")).is_some();
        answer_open(command, if grammar { Answer::Refuses(refusal) } else { Answer::Opens })
    }
}

fn start(implicit: bool, paused: bool, after: bool) -> (Scripted, Arc<SchedJob>) {
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.free_contexts = vec![128];
    let first = job(r#"{"ids": [1], "max_tokens": 8}"#);
    let j = constrained(implicit, after.then_some(&first));
    if paused {
        s.batch.paused.push_back(paused_job(&j, 3, &[80, 81]));
    } else {
        queue(&mut s, &j);
    }
    (s, j)
}

#[test]
fn a_refused_implicit_grammar_opens_without_it() {
    for refusal in REFUSALS {
        for (paused, after) in [(false, false), (true, false), (false, true)] {
            let note = format!("{refusal} paused={paused} after={after}");
            let (mut s, j) = start(true, paused, after);
            s.link.respond(answer_grammar(refusal));
            s.batch.admit().unwrap();
            if !s.batch.running(&j) {
                s.batch.admit().unwrap();
            }
            assert!(s.batch.running(&j), "{note}: the clock did not move");
            assert!(events(&j).is_empty(), "{note}");
            assert_eq!(s.link.ops(), ["open", "open"], "{note}");
            let (request, grammar) = last_open(&s);
            assert!(!grammar, "{note}");
            // A resume keeps its output and its remaining tokens.
            let ids = request.get("ids").and_then(Value::as_list).unwrap().len();
            assert_eq!((ids, int_of(request.get("max_tokens"))), if paused { (5, Some(7)) } else { (3, Some(9)) }, "{note}");
            assert!(s.batch.compile_waits.is_empty() && s.batch.free_contexts.is_empty(), "{note}");
            assert_eq!(s.batch.shared.pending_tokens(), 0, "{note}");
            assert_eq!(s.sink.lines().iter().filter(|line| line.contains("engine_error")).count(), 1, "{note}");
        }
    }
}

/// The client asked for the constraint, so a reply without it is wrong.
#[test]
fn a_refused_explicit_constraint_ends_the_request() {
    for refusal in REFUSALS {
        let (mut s, j) = start(false, false, false);
        answer_opens(&s, Answer::Refuses(refusal));
        if refusal == BUSY {
            // constraint_from marks a reply that started. That one waits (state_order_tests).
            s.batch.admit().unwrap();
            assert!(events(&j).is_empty() && last_open(&s).1);
            continue;
        }
        s.batch.admit().unwrap();
        assert_eq!(int_of(events(&j)[0].get("status")), Some(400), "{refusal}");
        assert_eq!(s.link.ops(), ["open"], "{refusal}");
    }
}

#[test]
fn a_slow_implicit_grammar_opens_without_it() {
    for paused in [false, true] {
        let (mut s, j) = start(true, paused, false);
        s.link.respond(answer_grammar(PENDING));
        while s.clock.now() < IMPLICIT_WAIT_SECONDS {
            s.batch.admit().unwrap();
            assert!(!s.batch.running(&j) && last_open(&s).1, "paused={paused} at {}", s.clock.now());
            s.clock.advance(0.5);
        }
        for _ in 0..3 {
            s.clock.advance(0.1);
            s.batch.admit().unwrap();
        }
        assert!(s.batch.running(&j) && !last_open(&s).1, "paused={paused}");
        assert!(events(&j).is_empty() && s.batch.compile_waits.is_empty(), "paused={paused}");
    }
}

/// A further choice and a think-cap continuation reserve no ID. Each open gives them a new engine ID, and all of their
/// log lines keep the first one.
#[test]
fn the_line_of_a_dropped_grammar_has_the_id_of_the_request() {
    // The first refusal comes as a pending grammar, the second one as an error.
    for (refusal, paused) in [(PENDING, false), (PENDING, true), (REFUSALS[1], false), (REFUSALS[1], true)] {
        let note = format!("{refusal} paused={paused}");
        let (mut s, j) = start(true, paused, false);
        let shown = if paused { 4 } else { 1 };
        if paused {
            // The open before the pause wrote it.
            j.turn_set("request_id", Value::Int(4));
        }
        s.batch.grammars_are_slow = true;
        s.link.respond(answer_grammar(refusal));
        s.batch.admit().unwrap();
        if !s.batch.running(&j) {
            s.batch.admit().unwrap();
        }
        assert!(s.batch.running(&j) && j.request_id().is_none() && j.constraint_dropped(), "{note}");
        let lines = s.sink.lines();
        let line = lines.iter().find_map(|line| line.strip_prefix("crucible_engine_error ")).expect("an error line");
        assert_eq!(as_id(v(line).get("request_id")), Some(shown), "{note}");
        // The crucible_turn line has the ID of the turn.
        assert_eq!(as_id(j.turn_get("request_id").as_ref()), Some(shown), "{note}");
        let (&id, entry) = s.batch.active.first().expect("the open request");
        assert_eq!((id, entry.shown_id(id)), (2, shown), "{note}");
        assert_eq!(as_id(Some(&s.batch.logged_id(id))), Some(shown), "{note}: a later error");
        s.link.respond(|_| {
            let pause = r#"{"event":"paused","request_id":2,"slot_generation":2,"reason":"kv_pool_lifo"}"#;
            vec![v(pause), batch_end("prefill")]
        });
        s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 2i64}, Some(3)).expect("a pause");
        assert_eq!(s.batch.paused.front().map(|pj| pj.original_request_id), Some(shown), "{note}");
    }
}

/// A replacement lease has one chance. It keeps the output from a previous pause, even at the first draw.
#[test]
fn an_implicit_dead_end_reopens_once() {
    use crate::sched::constraint::DEAD_END_TEXT;
    for (implicit, error) in [(true, DEAD_END_TEXT), (false, DEAD_END_TEXT), (true, POOL_BUSY)] {
        let (mut s, j) = start(implicit, true, false);
        let recover = implicit && error == DEAD_END_TEXT;
        for attempt in 0..=usize::from(recover) {
            answer_opens(&s, Answer::Opens);
            assert!(s.batch.admit().unwrap());
            let (request, grammar) = last_open(&s);
            assert_eq!(grammar, attempt == 0);
            assert_eq!(int_of(request.get("max_tokens")), Some(7));
            assert!(same(request.get("ids"), "[1,2,3,80,81]"));
            let id = *s.batch.active.keys().next().unwrap() as i64;
            s.link.respond(move |_| {
                let dead = crate::dict! {"event" => "error", "request_id" => id, "slot_generation" => id,
                "error" => error, "recoverable" => true};
                vec![Value::Dict(dead), batch_end("prefill")]
            });
            s.batch.command(crate::dict! {"op" => "prefill", "request_id" => id}, Some(5)).unwrap();
            assert_eq!(s.batch.free_contexts, [128]);
            assert!(!s.batch.kv_pool_blocked);
            assert_eq!(s.batch.shared.pending_tokens(), 0);
            if recover && attempt == 0 {
                assert!(events(&j).is_empty() && j.constraint_dropped());
                assert_eq!(s.batch.paused.len(), 1);
            } else {
                let out = events(&j);
                assert_eq!(out.len(), 1);
                assert_eq!(int_of(out[0].get("status")), Some(503));
                assert!(s.batch.paused.is_empty());
            }
        }
    }
}

/// The grammar compiles in milliseconds. A later request that takes the slot meanwhile keeps it for its full reply.
#[test]
fn a_job_with_an_implicit_grammar_keeps_its_place_while_it_compiles() {
    for (implicit, paused) in [(true, false), (true, true), (false, false)] {
        let (mut s, first) = start(implicit, paused, false);
        let later = job(r#"{"ids": [7], "max_tokens": 8}"#);
        queue(&mut s, &later);
        s.link.respond(answer_grammar(PENDING));
        s.batch.admit().unwrap();
        for _ in 0..3 {
            s.batch.admit().unwrap();
        }
        // An explicit grammar can take minutes, so its job lets the later one pass.
        assert_eq!(s.batch.running(&later), !implicit, "implicit={implicit} paused={paused}");
        if implicit {
            s.clock.advance(crate::sched::constraint::COMPILE_POLL_SECONDS);
            answer_opens(&s, Answer::Opens);
            s.batch.admit().unwrap();
            assert!(s.batch.running(&first) && last_open(&s).1 && !s.batch.running(&later), "paused={paused}");
        }
    }
}

/// Only the last free slot waits for the grammar.
#[test]
fn a_job_with_an_implicit_grammar_leaves_the_other_slots_to_later_jobs() {
    let (mut s, first) = start(true, false, false);
    s.batch.free_contexts = vec![128, 128];
    let later = [7, 8].map(|id| job(&format!(r#"{{"ids": [{id}], "max_tokens": 8}}"#)));
    later.iter().for_each(|j| queue(&mut s, j));
    s.link.respond(answer_grammar(PENDING));
    for _ in 0..4 {
        s.batch.admit().unwrap();
    }
    assert!(s.batch.running(&later[0]) && !s.batch.running(&later[1]) && !s.batch.running(&first));
    s.clock.advance(crate::sched::constraint::COMPILE_POLL_SECONDS);
    answer_opens(&s, Answer::Opens);
    s.batch.admit().unwrap();
    assert!(s.batch.running(&first) && last_open(&s).1);
}

/// A compiler that hangs costs the queue one wait, and not one for each request.
#[test]
fn after_a_slow_implicit_grammar_the_next_ones_do_not_wait() {
    let (mut s, first) = start(true, false, false);
    s.batch.free_contexts = vec![128; 4];
    s.link.respond(answer_grammar(PENDING));
    s.batch.admit().unwrap();
    s.clock.advance(IMPLICIT_WAIT_SECONDS + 0.1);
    let next = constrained(true, None);
    queue(&mut s, &next);
    for _ in 0..4 {
        s.batch.admit().unwrap();
    }
    assert!(s.batch.running(&first) && s.batch.running(&next) && !last_open(&s).1, "the clock did not move");
    // A grammar that opens shows that the compiler works, so the next one waits again.
    for (answer, opens) in [(Answer::Opens, true), (Answer::Refuses(PENDING), false)] {
        let j = constrained(true, None);
        queue(&mut s, &j);
        answer_opens(&s, answer);
        s.batch.admit().unwrap();
        s.batch.admit().unwrap();
        assert!(s.batch.running(&j) == opens && last_open(&s).1);
    }
}

/// The first job wrote output that no grammar checked, so its continuation and its siblings go on without one.
#[test]
fn a_dropped_grammar_stays_dropped_in_the_later_jobs_of_the_request() {
    let first = constrained(true, None);
    let follow = constrained(true, Some(&first));
    let last = constrained(true, Some(&follow));
    let asked = constrained(false, Some(&first));
    let mut parts = JobParts::new(first.payload.fields.clone(), 0.0);
    parts.implicit_constraint = true;
    parts.fork_of = Some(Arc::downgrade(&first));
    let sibling = SchedJob::from_parts(parts);
    assert!(last.bare_payload().is_none() && sibling.has_implicit_constraint());
    assert!(first.drop_implicit_constraint());
    for job in [&first, &follow, &last, &sibling] {
        let bare = job.bare_payload().expect("a payload without the grammar");
        assert!(!bare.fields.contains_key("constraint") && !bare.fields.contains_key("constraint_from"));
    }
    assert!(asked.bare_payload().is_none(), "the client asked for this one");
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..Default::default() })]

    /// In each order of refusals and waits, the job gets no error, keeps one slot and never gets a dropped grammar back.
    #[test]
    fn no_order_of_refusals_ends_a_job_with_an_implicit_grammar(
        paused in any::<bool>(),
        answers in proptest::collection::vec((0usize..5, prop::sample::select(vec![0.0, 0.01, 0.05, 3.0, 200.0])), 0..12),
    ) {
        let (mut s, j) = start(true, paused, false);
        let mut dropped = false;
        for (answer, wait) in answers {
            let answer = [Answer::Refuses(PENDING), Answer::Refuses(BUSY), Answer::Refuses(REFUSALS[1]),
                Answer::Refuses(POOL_BUSY), Answer::Opens][answer];
            s.link.respond(move |command| {
                let grammar = command.get("request").and_then(|r| r.get("constraint")).is_some();
                let about_grammar = matches!(answer, Answer::Refuses(text) if text != POOL_BUSY);
                answer_open(command, if about_grammar && !grammar { Answer::Opens } else { answer })
            });
            let before = s.link.ops().len();
            s.batch.kv_pool_blocked = false;
            s.batch.completion_epoch += 1;
            s.batch.admit().unwrap();
            if s.link.ops().len() > before {
                let (_, grammar) = last_open(&s);
                prop_assert!(!(dropped && grammar), "the grammar came back");
                dropped = !grammar;
            }
            prop_assert!(events(&j).is_empty());
            if s.batch.running(&j) {
                break;
            }
            prop_assert_eq!(s.batch.waiting.len() + s.batch.paused.len(), 1);
            prop_assert_eq!(s.batch.free_contexts.as_slice(), &[128][..]);
            s.clock.advance(wait);
        }
        s.batch.kv_pool_blocked = false;
        s.batch.completion_epoch += 1;
        s.clock.advance(COMPILE_WAIT_SECONDS);
        answer_opens(&s, Answer::Opens);
        s.batch.admit().unwrap();
        prop_assert!(s.batch.running(&j) && s.batch.compile_waits.is_empty());
        prop_assert!(s.batch.free_contexts.is_empty());
    }
}

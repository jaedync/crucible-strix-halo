//! A prompt that takes hours: the deadline follows its rows, and its stream is never silent for long.
use super::*;
use crate::handler::waiting::{Limit, Prompt};
use crate::traits::{JobPhase, JobProgress};
use proptest::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use JobPhase::{Decoding, Ended, Prefilling, Waiting};

/// The prompt of issue #694, in chunks of 2048 rows. At 27 s for each chunk it takes 3.8 hours.
const ROWS: i64 = 1_032_298;
const CHUNK: i64 = 2048;
const CHUNK_SECONDS: f64 = 27.0;
const TIMED_OUT: &str = "The queued request timed out. Try again later.";

#[derive(Clone, Debug)]
enum Step {
    Show(JobPhase, i64),
    Token,
    Done,
    Error(i64),
}
use Step::{Done, Show, Token};

/// What the engine does, and at which second of the test clock.
type Plan = Vec<(f64, Step)>;

struct Planned {
    plan: Plan,
    /// The first step that next_event did not pass.
    next: AtomicUsize,
    prompt: usize,
}

impl Planned {
    fn new(plan: Plan, prompt: usize) -> Arc<Planned> {
        Arc::new(Planned { plan, next: AtomicUsize::new(0), prompt })
    }
}

impl Job for Planned {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        let until = monotonic() + timeout;
        while let Some((at, step)) = self.plan.get(self.next.load(Ordering::SeqCst)).filter(|(at, _)| *at <= until) {
            self.next.fetch_add(1, Ordering::SeqCst);
            let event = match step {
                Show(..) => continue,
                Token => dict! {"event" => "token", "id" => 0i64},
                Done => dict! {"event" => "done", "finish_reason" => "stop", "prompt_tokens" => self.prompt,
                "completion_tokens" => 1i64},
                Step::Error(status) => dict! {"event" => "error", "status" => *status, "error" => "refused"},
            };
            TEST_MONOTONIC.set(Some(at.max(monotonic())));
            return Ok(Some(Value::Dict(event)));
        }
        TEST_MONOTONIC.set(Some(until));
        Ok(None)
    }
    fn cancel(&self) {}
    fn progress(&self) -> Option<JobProgress> {
        let now = monotonic();
        let past = self.plan.partition_point(|(at, _)| *at <= now);
        self.plan[..past].iter().rev().find_map(|(_, step)| match step {
            Show(phase, prefilled) => Some(JobProgress { phase: *phase, prefilled: *prefilled }),
            _ => None,
        })
    }
}

/// submit: how long a remote prefill holds the submission, and its refusal.
#[derive(Default)]
struct Engine {
    plan: Plan,
    submit: f64,
    refusal: Option<u16>,
    /// The first job ends at a bounded string, and the handler submits the rest of the reply.
    bounded: AtomicBool,
}

/// A job that the engine ends after its first token.
struct Bounded(Arc<Planned>);

impl Job for Bounded {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        let mut event = self.0.next_event(timeout)?;
        if let Some(Value::Dict(done)) = event.as_mut().filter(|event| event.get("finish_reason").is_some()) {
            done.insert("finish_reason".into(), Value::str("length"));
        }
        Ok(event)
    }
    fn cancel(&self) {}
    fn bounded_at(&self) -> Value {
        Value::Int(1)
    }
}

impl Backend for Engine {
    fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        let job = Planned::new(self.plan.clone(), ids.len());
        Ok(if self.bounded.swap(false, Ordering::SeqCst) { Arc::new(Bounded(job)) } else { job })
    }
    fn submit_checked(
        &self,
        ids: &[i64],
        request: &Request,
        options: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<JobRef> {
        let until = monotonic() + self.submit;
        while monotonic() < until {
            if gone() {
                assert!(gone(), "the caller came back");
                return Err(Fail::Gone("BrokenPipeError"));
            }
            TEST_MONOTONIC.set(Some(monotonic() + 0.25));
        }
        match self.refusal {
            Some(status) => Err(ApiError::status("refused", status).into()),
            None => self.submit(ids, request, options),
        }
    }
    fn choice_slots(&self) -> i64 {
        4
    }
    fn constraint_ready(&self) -> bool {
        true
    }
}

fn words(record: Arc<Recorder>) -> Arc<Script> {
    Arc::new(Script { record, pieces: vec!["{}".into()], family: "structured", empty_polls: 0, mask: 0 })
}

/// The reply to one request, and the second at which it ended.
fn reply(path: &str, body: &str, plan: Plan) -> (Trace, f64) {
    reply_of(path, body, Engine { plan, ..Default::default() })
}

fn reply_of(path: &str, body: &str, engine: Engine) -> (Trace, f64) {
    let previous = TEST_MONOTONIC.replace(Some(0.0));
    let record = Arc::new(Recorder::default());
    let trace = serve_pair(path, &json(body), Default::default(), record.clone(), Arc::new(engine), words(record));
    (trace, TEST_MONOTONIC.replace(previous).unwrap())
}

const HI: &str = r#""messages":[{"role":"user","content":"hi"}],"max_tokens":32"#;

/// Every route that streams. constrained: the client asked for a grammar, so an open can still fail with a 400.
fn bodies(stream: bool, constrained: bool) -> Vec<(&'static str, String)> {
    let field = |text: &'static str| if constrained { text } else { "" };
    let format = field(r#","response_format":{"type":"json_object"}"#);
    let text = field(r#","text":{"format":{"type":"json_object"}}"#);
    let config = field(r#","output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}"#);
    let mut bodies = vec![
        (CHAT, format!(r#"{{{HI},"stream":{stream}{format}}}"#)),
        (RESPONSES_PATH, format!(r#"{{"input":"hi","stream":{stream}{text}}}"#)),
        (MESSAGES_PATH, format!(r#"{{{HI},"stream":{stream}{config}}}"#)),
    ];
    if !constrained {
        bodies.push(("/v1/completions", format!(r#"{{"prompt":"hi","max_tokens":32,"stream":{stream}}}"#)));
    }
    bodies
}

/// Chunks from `from` seconds on, until the prompt has `rows` rows.
fn chunks(from: f64, rows: i64) -> Plan {
    let count = (rows + CHUNK - 1) / CHUNK;
    (0..=count).map(|i| (from + i as f64 * CHUNK_SECONDS, Show(Prefilling, (i * CHUNK).min(rows)))).collect()
}

fn then(mut plan: Plan, after: f64, steps: &[Step]) -> Plan {
    let end = plan.last().map_or(0.0, |(at, _)| *at) + after;
    plan.extend(steps.iter().map(|step| (end, step.clone())));
    plan
}

fn whole(trace: &Trace) -> String {
    trace.writes.concat()
}

fn assert_answered((trace, _): &(Trace, f64), note: &str) {
    let text = whole(trace);
    assert_eq!(trace.status, [200], "{note}: {text}");
    assert!(text.contains("{}") && !text.contains(TIMED_OUT), "{note}: {text}");
}

fn assert_timed_out((trace, ended): &(Trace, f64), at: f64, note: &str) {
    assert_eq!(trace.status, [503], "{note}");
    assert!(whole(trace).contains(TIMED_OUT), "{note}");
    assert_eq!(*ended, at, "{note}");
}

#[test]
fn a_prompt_of_four_hours_gets_its_reply_on_each_route() {
    let plan = then(chunks(0.0, ROWS), 0.0, &[Token, Done]);
    assert!(plan.last().unwrap().0 > 3.7 * 3600.0);
    for stream in [false, true] {
        for constrained in [false, true] {
            for (path, body) in bodies(stream, constrained) {
                let note = format!("{path} stream {stream} constrained {constrained}");
                let answer = reply(path, &body, plan.clone());
                assert_answered(&answer, &note);
                assert_eq!(answer.1, plan.last().unwrap().0, "{note}");
                let trace = answer.0;
                if !stream {
                    assert_eq!(trace.writes.len(), 1, "{note}");
                    continue;
                }
                // A refused grammar keeps its HTTP status, so a constrained stream starts after the first chunk.
                let first = if constrained { CHUNK_SECONDS } else { 10.0 };
                assert!(trace.times[0] <= first + 0.25, "{note}: {}", trace.times[0]);
                assert!(trace.times.windows(2).all(|pair| pair[1] - pair[0] <= 10.25), "{note}");
                let beats = trace.writes.iter().filter(|w| *w == ": keepalive\n\n").count();
                assert!(beats > 1000, "{note}: {beats}");
            }
        }
    }
}

#[test]
fn a_prompt_that_stops_ends_one_hour_after_its_last_chunk() {
    let rows = 300 * CHUNK;
    let last = 300.0 * CHUNK_SECONDS;
    assert!(last > 2.0 * 3600.0);
    for (path, body) in bodies(false, false) {
        assert_timed_out(&reply(path, &body, chunks(0.0, rows)), last + 3600.0, path);
    }
    // The headers of a stream are out, so the error is an event of the stream.
    for (path, body) in bodies(true, false) {
        let (trace, ended) = reply(path, &body, chunks(0.0, rows));
        assert_eq!((trace.status.as_slice(), ended), ([200].as_slice(), last + 3600.0), "{path}");
        assert!(whole(&trace).contains(TIMED_OUT), "{path}");
    }
}

#[test]
fn a_request_that_never_gets_a_slot_ends_after_one_hour() {
    for (path, body) in bodies(false, false) {
        assert_timed_out(&reply(path, &body, vec![(0.0, Show(Waiting, 0))]), 3600.0, path);
        // A backend without progress.
        assert_timed_out(&reply(path, &body, vec![]), 3600.0, path);
    }
    // An open that the engine refuses again and again shows a prompt without rows. Only the first one counts.
    let flaps = (0..400).map(|i| (f64::from(i) * 20.0, Show(if i % 2 == 0 { Waiting } else { Prefilling }, 0)));
    let (path, body) = &bodies(false, false)[0];
    assert_timed_out(&reply(path, body, flaps.collect()), 3620.0, "flaps");
    // The hour starts again at the slot.
    let mut late = vec![(0.0, Show(Waiting, 0))];
    late.extend(chunks(3000.0, ROWS));
    assert_answered(&reply(path, body, then(late, 0.0, &[Token, Done])), "late slot");
}

#[test]
fn a_prompt_can_start_again_but_not_for_ever() {
    let (path, body) = &bodies(false, false)[0];
    let half = 250 * CHUNK;
    let mut plan = then(chunks(0.0, half), 0.0, &[Show(Waiting, 0)]);
    plan.extend(chunks(plan.last().unwrap().0 + 60.0, ROWS));
    assert_answered(&reply(path, body, then(plan, 0.0, &[Token, Done])), "one restart");
    // Three chunks, and the slot is gone. The second run counts as the first one did. A third run gains nothing.
    let mut plan = vec![];
    for run in 0..100 {
        plan.extend(then(chunks(f64::from(run) * 100.0, 3 * CHUNK), 5.0, &[Show(Waiting, 0)]));
    }
    let (trace, ended) = reply(path, body, plan);
    assert_eq!(trace.status, [503]);
    assert!((3600.0..=3600.0 + 200.0).contains(&ended), "{ended}");
}

/// A request can lose its slot in the middle of its answer. Its prompt then runs again, with 360 s between two tokens.
#[test]
fn a_paused_answer_waits_for_its_prompt() {
    let (path, body) = &bodies(true, false)[0];
    let paused = |rows| {
        let mut plan =
            vec![(0.0, Show(Prefilling, 0)), (5.0, Token), (5.0, Show(Decoding, 0)), (6.0, Show(Waiting, 0))];
        plan.extend(chunks(300.0, rows));
        plan
    };
    let (trace, _) = reply(path, body, then(paused(ROWS), 0.0, &[Show(Decoding, ROWS), Done]));
    assert!(whole(&trace).ends_with("data: [DONE]\n\n") && !whole(&trace).contains(TIMED_OUT));
    let (trace, ended) = reply(path, body, paused(100 * CHUNK));
    assert!(whole(&trace).contains(TIMED_OUT));
    assert_eq!(ended, 300.0 + 100.0 * CHUNK_SECONDS + 360.0);
}

#[test]
fn a_refused_stream_keeps_its_http_status() {
    let queue = vec![(0.0, Show(Waiting, 0)), (90.0, Show(Prefilling, 0))];
    // The grammar compiles for 100 s, and the engine opened no request.
    let slow = then(then(queue, 5.0, &[Show(Ended, 0)]), 5.0, &[Step::Error(400)]);
    // An early error, after the first rows.
    let early = vec![(0.0, Show(Prefilling, 0)), (1.0, Show(Prefilling, CHUNK)), (9.0, Step::Error(400))];
    for plan in [slow, early] {
        for (status, sent) in [(400, 400), (503, 503)] {
            let mut plan = plan.clone();
            plan.last_mut().unwrap().1 = Step::Error(status);
            for (path, body) in bodies(true, true) {
                let (trace, _) = reply(path, &body, plan.clone());
                assert_eq!(trace.status, [sent], "{path}");
                assert_eq!(trace.content_type, ["application/json"], "{path}");
                assert!(json(&whole(&trace)).get("error").is_some(), "{path}");
            }
        }
    }
}

/// A remote prefill holds the submission (sched/pd.rs), and the engine has no job yet.
#[test]
fn a_stream_is_alive_during_a_remote_prefill() {
    let plan = vec![(0.0, Show(Prefilling, 0)), (120.0, Token), (120.0, Done)];
    for constrained in [false, true] {
        for (path, body) in bodies(true, constrained) {
            let (trace, _) = reply_of(
                path,
                &body,
                Engine { plan: plan.clone(), submit: 120.0, refusal: None, ..Default::default() },
            );
            assert_eq!(trace.status, [200], "{path}");
            assert!(whole(&trace).contains("{}"), "{path}");
            // The grammar can still be refused, so its stream has no headers.
            let beats = trace.writes.iter().take_while(|w| *w == ": keepalive\n\n").count();
            assert_eq!(beats, if constrained { 0 } else { 12 }, "{path}: {:?}", trace.times);
            // A refusal in the first seconds has its status. A later one is an event of the stream that is open.
            for (submit, status) in [(9.0, 503), (60.0, if constrained { 503 } else { 200 })] {
                let engine = Engine { plan: vec![], submit, refusal: Some(503), ..Default::default() };
                let (trace, _) = reply_of(path, &body, engine);
                assert_eq!(trace.status, [status], "{path} {submit}");
                assert!(whole(&trace).contains("refused"), "{path} {submit}");
            }
        }
    }
    let body = format!(r#"{{{HI},"stream":true,"n":2}}"#);
    let (trace, _) =
        reply_of(CHAT, &body, Engine { plan: vec![], submit: 60.0, refusal: Some(503), ..Default::default() });
    assert_eq!(trace.status, [200]);
    assert_eq!(trace.writes.iter().take_while(|w| *w == ": keepalive\n\n").count(), 5);
}

/// The rest of a reply can go to a remote prefill again.
#[test]
fn a_stream_is_alive_during_a_second_submission() {
    for (path, body) in bodies(true, false) {
        let engine =
            Engine { plan: vec![(0.0, Token), (0.0, Done)], submit: 60.0, bounded: true.into(), ..Default::default() };
        let (trace, ended) = reply_of(path, &body, engine);
        assert!(whole(&trace).contains("{}"), "{path}");
        assert_eq!(ended, 120.0, "{path}: two submissions");
        assert!(trace.times.windows(2).all(|pair| pair[1] - pair[0] <= 10.25), "{path}: {:?}", trace.times);
    }
}

/// The backend asks again while it cleans up (sched/pd.rs).
#[test]
fn a_failed_write_ends_the_submission() {
    for choices in [1, 2] {
        let previous = TEST_MONOTONIC.replace(Some(0.0));
        let record = Arc::new(Recorder::default());
        record.0.lock().unwrap().cut_headers = true;
        let body = json(&format!(r#"{{{HI},"stream":true,"n":{choices}}}"#));
        let engine = Arc::new(Engine { plan: vec![], submit: 60.0, refusal: None, ..Default::default() });
        let trace = serve_pair(CHAT, &body, Default::default(), record.clone(), engine, words(record));
        TEST_MONOTONIC.set(previous);
        assert_eq!(trace.status, [200], "n {choices}");
        assert!(trace.writes.is_empty(), "n {choices}: {:?}", trace.writes);
    }
}

/// The wait of a choice that has no slot, while other choices run their prompts.
fn sibling_wait(others: Vec<Plan>, sibling: Plan) -> (Res<Dict>, f64) {
    let previous = TEST_MONOTONIC.replace(Some(0.0));
    let record = Arc::new(Recorder::default());
    let service =
        Service::new(Arc::<Engine>::default(), words(record.clone()), Default::default(), None, None, record.clone());
    let wire = Wire {
        conn: Box::new(MemoryConn { record: record.clone(), body: vec![] }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: record,
        canary: false,
    };
    let mut handler =
        Handler::new(&service, wire, Incoming { command: "POST".into(), path: String::new(), headers: None });
    let sibling: JobRef = Planned::new(sibling, 1);
    let group = Arc::new(crate::handler::choices::Group::default());
    for plan in others {
        let other: JobRef = Planned::new(plan, 1);
        group.add(&other);
    }
    group.add(&sibling);
    handler.group = Some(group);
    let event = handler.wait_event(&sibling, true);
    drop(handler);
    (event, TEST_MONOTONIC.replace(previous).unwrap())
}

#[test]
fn a_choice_waits_for_the_prompt_of_the_first_choice() {
    // With a free slot the choice shows its prompt at once, but the scheduler runs one prompt to its end first.
    for phase in [Waiting, Prefilling] {
        let prompt = chunks(0.0, ROWS);
        let end = prompt.last().unwrap().0;
        let waiting = vec![(0.0, Show(phase, 0))];
        let (event, ended) = sibling_wait(vec![prompt], then(waiting.clone(), end + 1.0, &[Token]));
        assert!(event.is_ok_and(|event| event.contains_key("id")), "{phase:?} after {ended} s");
        // The first choice stops too: both end.
        let (event, ended) = sibling_wait(vec![chunks(0.0, 200 * CHUNK)], waiting.clone());
        assert!(matches!(event, Err(Fail::Api(e)) if e.status == 503));
        assert_eq!(ended, 200.0 * CHUNK_SECONDS + 3600.0, "{phase:?}");
        // The first choice decodes for hours, and this one gets no turn.
        let decoding = (0..500).map(|i| (f64::from(i) * 60.0, Show(Decoding, CHUNK))).collect();
        assert_eq!(sibling_wait(vec![decoding], waiting).1, 3600.0, "{phase:?}");
    }
}

/// Choices that cannot share a prompt (cache_control "bypass") run it one after the other on one lane.
#[test]
fn each_choice_has_its_own_rows() {
    let rows = 200 * CHUNK;
    let turn = 201.0 * CHUNK_SECONDS;
    let run = |place: f64| {
        let mut plan = vec![(0.0, Show(Waiting, 0))];
        plan.extend(chunks(place * turn, rows));
        then(plan, 0.0, &[Show(Decoding, rows)])
    };
    assert!(turn > 3600.0);
    let (event, ended) = sibling_wait(vec![run(0.0), run(1.0), run(2.0)], then(run(3.0), 0.0, &[Token]));
    assert!(event.is_ok(), "{event:?} after {ended} s");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Any order of looks at the rows and the disk: only new rows start the limit again, and a loop without a gain ends.
    #[test]
    fn a_limit_moves_only_for_new_rows(
        looks in prop::collection::vec(
            (0u32..900, prop::option::of((0usize..3, 0i64..12)), prop::option::of(0u32..9_000)), 1..40),
    ) {
        let timeout = 360.0;
        let (mut now, mut disk, mut best) = (1000.0, 0.0, [None; 3]);
        let mut limit = Limit::new(now, timeout);
        let mut play = |limit: &mut Limit| {
            let mut moved = false;
            for (seconds, rows, read) in &looks {
                now += f64::from(*seconds);
                disk = read.map_or(disk, |ago| now - f64::from(ago));
                let before = limit.deadline(0.0);
                if let Some((job, rows)) = *rows {
                    limit.see(now, Prompt { job, rows });
                    if best[job].is_none_or(|best| rows > best) {
                        best[job] = Some(rows);
                        assert_eq!(limit.deadline(0.0), now + timeout);
                    }
                    // The same rows again are no progress.
                    let same = limit.clone();
                    limit.see(now + 1.0, Prompt { job, rows });
                    assert_eq!(limit.deadline(0.0), same.deadline(0.0));
                }
                let after = limit.deadline(0.0);
                assert!(after == before || rows.is_some() && after == now + timeout);
                let reading = limit.deadline(disk);
                assert!((after..=(after + 1800.0).min((now + timeout).max(after))).contains(&reading));
                moved |= after > before;
            }
            moved
        };
        // The same rows in a second run count once more. After that, no number of runs moves the deadline.
        play(&mut limit);
        play(&mut limit);
        prop_assert!(!play(&mut limit) && !play(&mut limit));
    }

    /// Each order of a queue wait, chunks and stops ends when a reference that reads the plan says so.
    #[test]
    fn the_deadline_follows_the_last_new_rows(
        queue in 0u32..16_000,
        gaps in prop::collection::vec((prop_oneof![6 => 1u32..2_000, 1 => 14_300u32..14_500], 1i64..4096), 1..24),
    ) {
        let mut plan = vec![(0.0, Show(Waiting, 0)), (f64::from(queue) / 4.0, Show(Prefilling, 0))];
        for (quarters, rows) in gaps {
            let (at, Show(_, before)) = plan.last().unwrap().clone() else { unreachable!() };
            plan.push((at + f64::from(quarters) / 4.0, Show(Prefilling, before + rows)));
        }
        let plan = then(plan, 0.0, &[Token, Done]);
        let mut deadline = 3600.0;
        for (at, step) in &plan {
            if *at > deadline {
                break;
            }
            if matches!(step, Show(Prefilling, _)) {
                deadline = at + 3600.0;
            }
        }
        let end = plan.last().unwrap().0;
        let (path, body) = &bodies(false, false)[0];
        let answer = reply(path, body, plan);
        if end <= deadline {
            assert_answered(&answer, "all chunks came in time");
        } else {
            assert_timed_out(&answer, deadline, "a gap");
        }
    }
}

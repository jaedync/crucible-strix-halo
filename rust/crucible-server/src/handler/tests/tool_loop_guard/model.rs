//! Replay the handler and the batch worker separately. Join the two at cancellation and at retry submission.
use super::*;
use std::io::{BufRead, BufReader};
use std::sync::Weak;

mod slots;

struct Step<'a>(&'a Value);

impl Step<'_> {
    fn action(&self) -> &str {
        self.0.get("mbt::actionTaken").unwrap().as_str().unwrap()
    }
    fn pick(&self, key: &str) -> &str {
        self.0.get("mbt::nondetPicks").unwrap().get(key).unwrap().get("value").unwrap().as_str().unwrap()
    }
    fn field(&self, key: &str) -> &Value {
        self.0.get("s").unwrap().get(key).unwrap()
    }
    fn text(&self, key: &str) -> &str {
        self.field(key).as_str().unwrap()
    }
    fn yes(&self, key: &str) -> bool {
        matches!(self.field(key), Value::Bool(true))
    }
    fn number(&self, key: &str) -> usize {
        self.field(key).get("#bigint").unwrap().as_str().unwrap().parse().unwrap()
    }
}

// handler.rs:1146-1154. The next read or cancellation sees all writes for the previous token.
type Writes = Arc<Mutex<Vec<Vec<usize>>>>;
struct Observed {
    inner: JobRef,
    index: usize,
    record: Weak<Recorder>,
    writes: Writes,
}

impl Observed {
    fn sample(&self) {
        // Stack unwinding cancels active jobs, so recover dropped recorders and poisoned locks without aborting.
        let Some(record) = self.record.upgrade() else {
            return;
        };
        let n = record.0.lock().unwrap_or_else(|e| e.into_inner()).writes.len();
        let mut writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = writes.get_mut(self.index) {
            slot.push(n);
        }
    }
}

impl Job for Observed {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        self.sample();
        self.inner.next_event(timeout)
    }
    fn cancel(&self) {
        self.sample();
        self.inner.cancel();
    }
}

struct Engine {
    jobs: Arc<Jobs>,
    record: Weak<Recorder>,
    writes: Writes,
}

impl Backend for Engine {
    fn constraint_ready(&self) -> bool {
        true
    }
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let index = {
            let mut writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
            let index = writes.len();
            writes.push(Vec::new());
            index
        };
        let inner = self.jobs.submit(ids, request, options)?;
        Ok(Arc::new(Observed { inner, index, record: self.record.clone(), writes: self.writes.clone() }))
    }
}

/// Expand the period into real token IDs. A tail after the threshold distinguishes a cut from natural exhaustion.
fn turns(steps: &[Step<'_>], f: &Family) -> (Vec<Turn>, Vec<(usize, usize)>) {
    let mut pieces = f.thought.to_vec();
    let cycle = line(f).repeat(2048 / LINE.len() + 1);
    let mut cuts = vec![];
    let mut reason = "stop";
    let mut retry = None;
    for (i, s) in steps.iter().enumerate() {
        match s.action() {
            "priorCall" => {
                pieces.extend(["<tool_call>\n<function=write>\n", f.open[1], "prior.py"]);
                pieces.extend(f.close);
            }
            "startCall" => {
                pieces.extend(f.open);
                pieces.push("FIRST");
            }
            "repeatPrefix" => pieces.extend(&cycle[..2047]),
            "lastToken" => pieces.push(cycle[2047]),
            "finish" => match s.pick("reason") {
                "valid" => pieces.extend(f.close),
                "length" => reason = "length",
                "stop" => {}
                other => panic!("unknown finish: {other}"),
            },
            "refuse" => retry = Some(Turn::Refused(503)),
            "probeEnd" => retry = Some(probe(f, s.pick("answer"))),
            _ => continue,
        }
        if matches!(s.action(), "priorCall" | "startCall" | "repeatPrefix" | "lastToken" | "finish") {
            cuts.push((i, pieces.len()));
        }
    }
    if steps.last().unwrap().text("first") == "loop" {
        pieces.push("NEVER_READ");
    }
    let mut jobs = vec![turn(&pieces, reason)];
    jobs.extend(retry);
    (jobs, cuts)
}

fn probe(f: &Family, outcome: &str) -> Turn {
    let bad = [f.open, &["SECOND"]].concat();
    match outcome {
        "valid" => turn(&[&bad[..], f.close].concat(), "stop"),
        "bad" => turn(&bad, "stop"),
        "error" => Turn::Broken(bad.iter().map(|s| s.to_string()).collect()),
        "loop" => looped(f, false),
        _ => panic!("unknown probe: {outcome}"),
    }
}

fn send_trace(steps: &[Step<'_>]) -> (Trace, Reply, Vec<Seen>) {
    let config = &steps[1];
    let mode = config.pick("mode");
    let f = family(if mode == "implicit" { "nemochonk" } else { "qwen4" });
    let messages = matches!(mode, "eager" | "buffered");
    let path = if messages { MESSAGES_PATH } else { CHAT };
    let stream = mode != "whole";
    let mut request = if messages {
        messages_tools(&[("read", mode == "eager"), ("write", true)])
    } else {
        body(path, stream, false)
    };
    let Value::Dict(fields) = &mut request else { unreachable!() };
    fields.insert("max_tokens".into(), Value::Int((config.number("room") + f.thought.len()) as i64));
    let opt = ServiceOptions {
        tool_loop_guard: config.pick("guard") != "off",
        tool_call_retry: config.yes("retry"),
        stream_tool_calls: messages,
        ..defaults()
    };
    let (turns, cuts) = turns(steps, f);
    let seen = Submissions::default();
    let jobs = Arc::new(Jobs::new(f.name, &turns, &[], true, seen.clone()));
    let record = Arc::new(Recorder::default());
    let writes = Writes::default();
    let engine = Engine { jobs: jobs.clone(), record: Arc::downgrade(&record), writes: writes.clone() };
    let trace = serve_pair(path, &request, opt, record, Arc::new(engine), jobs);
    let reply = read(path, stream, &trace);
    assert_eq!(super::super::tool_retry::reasoning(path, stream, &trace), "Plan it.");
    if messages {
        assert!(trace.events().iter().all(|event| event.get("choices").is_none()));
    }
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    check_writes(steps, &cuts, &writes.lock().unwrap(), &trace, messages);
    if let Some(next) = seen.get(1) {
        assert!(next.alone && next.request.constraint.is_some());
        assert_eq!(next.text, format!("{PROMPT}{}", f.thought.concat()));
        assert_eq!(next.request.max_tokens, config.number("room") as i64);
    }
    (trace, reply, seen)
}

fn check_writes(steps: &[Step<'_>], cuts: &[(usize, usize)], writes: &[Vec<usize>], trace: &Trace, messages: bool) {
    for &(index, count) in cuts {
        let state = &steps[index];
        let before = &trace.writes[..writes[0][count]];
        if messages {
            let blocks = before.iter().filter(|chunk| chunk.contains(": \"tool_use\"")).count();
            let visible = usize::from(state.yes("prior")) + usize::from(state.yes("exposed"));
            assert_eq!(blocks, visible, "{} at {count}", state.action());
            assert_eq!(blocks != 0, state.yes("answered"));
        }
        if state.number("attempts") == 0 && !state.yes("exposed") {
            assert!(before.iter().all(|chunk| !chunk.contains("FIRST")));
        }
    }
    if let Some(retry) = writes.get(1).filter(|v| !v.is_empty()) {
        let first = retry[0];
        assert!(trace.writes[..first].iter().all(|w| !w.contains("FIRST")));
        // The last cancel can follow delivery. Only reads belong to the private probe.
        for &size in retry.iter().take(retry.len().saturating_sub(1)) {
            assert!(trace.writes[first..size].iter().all(|w| w == ": keepalive\n\n"));
        }
    }
}

fn check_finish(end: &Step<'_>, trace: &Trace, reply: &Reply) {
    let messages = matches!(end.text("mode"), "buffered" | "eager");
    let path = if messages { MESSAGES_PATH } else { CHAT };
    let fallback = end.text("result") == "fallback";
    let reason = if !fallback {
        called(path)
    } else if matches!(end.text("first"), "loop" | "length") {
        cut(path)
    } else if messages {
        "end_turn"
    } else {
        "stop"
    };
    assert_eq!(reply.end, reason);
    assert_eq!(reply.fallback, fallback);
    if end.text("mode") != "whole" {
        let last = if messages { "event: message_stop" } else { "data: [DONE]" };
        let wire = trace.writes.concat();
        assert_eq!(wire.matches(last).count(), 1);
        assert!(wire.trim_end().rsplit_once("\n\n").unwrap().1.contains(last));
    }
}

fn check_reply(end: &Step<'_>, trace: &Trace, reply: &Reply, seen: &[Seen]) {
    check_finish(end, trace, reply);
    assert_eq!(seen.len(), 1 + end.number("attempts"));
    let metrics = |tag: &str| trace.logs.iter().filter(|l| l.starts_with(tag)).count();
    assert_eq!(metrics("crucible_tool_call_retry "), end.number("attempts"));
    let loops = [end.text("first"), end.text("second")].into_iter().filter(|v| *v == "loop").count();
    assert_eq!(metrics("crucible_tool_loop_guard "), loops);
    if end.text("mode") == "implicit" {
        assert!(seen[0].request.constraint.as_ref().is_some_and(crate::structured::implicit::is_implicit));
    }
    let prior = usize::from(end.yes("prior"));
    if prior == 1 {
        assert_eq!(json(&reply.calls[0]).get("path").unwrap().as_str(), Some("prior.py"));
    }
    match end.text("result") {
        "first" | "rescued" => {
            assert_eq!(reply.calls.len(), prior + 1);
            let marker = if end.text("result") == "rescued" { "SECOND" } else { "FIRST" };
            let args = json(&reply.calls[prior]);
            let path = args.get("path").unwrap().as_str().unwrap();
            assert!(path.starts_with(marker));
            if marker == "SECOND" || end.number("span") == 0 {
                assert_eq!(path, marker);
            }
            assert!(reply.text.is_empty() && !reply.fallback);
        }
        "fallback" => {
            assert_eq!(reply.calls.len(), prior);
            if prior == 0 {
                assert!(reply.fallback && reply.text.contains("FIRST"), "{reply:?}");
            } else {
                assert!(reply.text.is_empty());
            }
            assert!(!trace.writes.iter().any(|w| w.contains("SECOND")));
        }
        other => panic!("unknown result: {other}"),
    }
    assert_eq!(trace.status, [end.number("status") as u16]);
}

fn replay(steps: &[Step<'_>]) {
    let end = steps.last().unwrap();
    let seen = if end.number("status") == 200 {
        let (trace, reply, seen) = send_trace(steps);
        check_reply(end, &trace, &reply, &seen);
        seen
    } else {
        vec![]
    };
    slots::replay(steps, &seen);
}

#[test]
fn replay_tool_loop_traces() {
    // service.rs:26 reads the process environment. Never change it under another test.
    let exact = std::env::var_os("FV_EXACT_CHILD").is_some();
    if !exact {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "handler::tests::tool_loop_guard::model::replay_tool_loop_traces"])
            .env("FV_EXACT_CHILD", "1")
            .env("CRUCIBLE_EXACT", "1")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&result.stdout);
        assert!(
            result.status.success() && out.contains("1 passed"),
            "{out}{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let data = include_bytes!("../../../../../../tests/formal/tool-loop-retry/traces.itf.jsonl.gz");
    let reader = BufReader::new(flate2::read::GzDecoder::new(&data[..]));
    let mut total = 0;
    let mut ran = 0;
    for (i, line) in reader.lines().enumerate() {
        let doc = json(&line.unwrap());
        let steps: Vec<_> = doc
            .get("states")
            .unwrap()
            .as_list()
            .unwrap()
            .iter()
            .map(Step)
            .take_while(|s| !s.action().is_empty())
            .collect();
        total += 1;
        if (steps[1].text("guard") == "exact") == exact {
            eprintln!("trace {i}: {}", pyjson::dumps(steps.last().unwrap().0.get("s").unwrap()));
            replay(&steps);
            ran += 1;
        }
    }
    assert_eq!(total, 272);
    assert!(ran > 0);
}

#[test]
fn observed_sample_and_engine_submit_survive_unwind_and_poison() {
    let seen = Submissions::default();
    let jobs = Arc::new(Jobs::new("qwen4", &[turn(&["ok"], "stop")], &[], true, seen));
    let record = Arc::new(Recorder::default());
    let writes = Writes::default();
    let engine = Engine { jobs, record: Arc::downgrade(&record), writes: writes.clone() };
    let req = Request::new("chat", "crucible", 4, 0);
    let opts = Dict::new();

    // First submit succeeds; second submit panics inside jobs.submit without poisoning writes.
    let first = engine.submit(&[], &req, &opts).expect("first submit");
    let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = engine.submit(&[], &req, &opts);
    }));
    assert!(panic_result.is_err());
    assert!(!writes.is_poisoned());
    first.cancel();
    assert_eq!(writes.lock().unwrap()[0], vec![0]);

    // Poison both locks and drop the recorder; sample() must still return without panicking.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = record.0.lock().unwrap();
        panic!("poison record");
    }));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = writes.lock().unwrap();
        panic!("poison writes");
    }));
    let out_of_bounds = Observed {
        inner: first.clone(),
        index: 99,
        record: Arc::downgrade(&record),
        writes: writes.clone(),
    };
    first.cancel();
    out_of_bounds.sample();
    drop(record);
    first.cancel();
}

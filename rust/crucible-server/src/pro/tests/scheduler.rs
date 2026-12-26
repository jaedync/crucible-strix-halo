//! Run the actual batch worker and the fake engine process. This checks whether the pause used for a strategy
//! still permits ForkSequence and whether simultaneous strategy appends and thought closures free every lease.
use super::*;
use crate::sched::testkit::{fake_options, start, v, wait_for, Scratch, Started};

const PROMPT: [i64; 3] = [40, 41, 42];
const END: i64 = 900;
const LIMIT: i64 = 64;

struct Bridge {
    batch: Started,
    profile: Fake,
}

/// The scheduler fixture reports qwen4_exp and generates consecutive IDs. It implements fork and append, but not
/// expert routing or phase sampling. Only the test bridge translates these fields, after the HTTP recipe check.
fn translate(request: &Request) -> Request {
    assert!(matches!(request.think_moe_top_k, Some(10 | 12 | 14 | 16)));
    Request {
        think_moe_top_k: None,
        think_moe_alpha_norm: false,
        output_sampling: None,
        tool_sampling: None,
        ..request.clone()
    }
}

impl Backend for Bridge {
    fn engine_identity(&self) -> Option<EngineIdentity> {
        self.profile.engine_identity()
    }
    fn sampling_limits(&self) -> SamplingLimits {
        self.profile.sampling_limits()
    }
    fn output_sampling_ready(&self) -> bool {
        true
    }
    fn choice_slots(&self) -> i64 {
        self.batch.choice_slots()
    }
    fn constraint_ready(&self) -> bool {
        true
    }
    fn has_continue_job(&self) -> bool {
        self.batch.has_continue_job()
    }
    fn context(&self) -> Value {
        self.batch.context()
    }
    fn submit(&self, ids: &[i64], row: &Request, opts: &Dict) -> Res<JobRef> {
        self.batch.submit(ids, &translate(row), opts)
    }
    fn submit_choices(
        &self,
        ids: &[i64],
        rows: &[Request],
        opts: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<Vec<JobRef>> {
        let rows: Vec<_> = rows.iter().map(translate).collect();
        self.batch.submit_choices(ids, &rows, opts, gone)
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], row: &Request, opts: &Dict) -> Res<JobRef> {
        self.batch.continue_job(first, ids, &translate(row), opts)
    }
}

impl Tokenizer for Bridge {
    fn has(&self, name: &str) -> bool {
        self.profile.has(name)
    }
    fn flag(&self, name: &str) -> bool {
        self.profile.flag(name)
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![END])
    }
    fn think_end_id(&self) -> Value {
        Value::Int(END)
    }
    fn tool_start_id(&self) -> Value {
        Value::Int(990)
    }
    fn tool_end_id(&self) -> Value {
        Value::Int(991)
    }
    fn is_stop(&self, _: i64) -> Res<bool> {
        Ok(false)
    }
    fn encode(&self, r: &Request) -> Res<Vec<i64>> {
        if r.is_chat() {
            return Ok(PROMPT.to_vec());
        }
        let text = r.prompt.as_str().unwrap();
        let cue = text.as_bytes()[1];
        Ok(vec![100 + i64::from(cue); 16])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, r: &Request) -> Res<String> {
        self.profile.render_chat(r)
    }
    fn stream(&self) -> Res<StreamState> {
        self.profile.stream()
    }
    fn step(&self, _: &StreamState, id: i64) -> Res<String> {
        self.decode(&[id])
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids
            .iter()
            .map(|&id| match id {
                END => "</think>".to_string(),
                _ => format!("w{id} "),
            })
            .collect())
    }
}

fn run(append: &str) -> Vec<Value> {
    let scratch = Scratch::new();
    let log = scratch.file("commands");
    let mut options = fake_options(&[
        ("FAKE_FORK", "1"),
        ("FAKE_APPEND", append),
        ("FAKE_SLOT_CONTEXTS", "128,128,128,128"),
        ("FAKE_COMMAND_LOG", &log),
    ]);
    options.streams = 4;
    options.output_timeout = 30.0;
    let state = Arc::new(State::default());
    let engine = Arc::new(Bridge { batch: start(options), profile: Fake(state.clone()) });
    let body = format!(r#"{{"model":"crucible-pro-n4",{QUESTION},"max_tokens":{LIMIT},"seed":7}}"#);
    exchange(state.clone(), engine.clone(), CHAT, body, true);
    let raw = state.replies.lock().unwrap();
    assert_eq!(*state.status.lock().unwrap(), [200], "{raw}");
    let output = v(&raw);
    let usage = output.get("usage").unwrap();
    // The fixture always ends at its cap. Empty clusters cause independent synthesis without a critique.
    assert_eq!(crate::pyval::as_int(usage.get("completion_tokens")), Some(5 * LIMIT));
    assert_eq!(crate::pyval::as_int(usage.get("prompt_tokens")), Some(PROMPT.len() as i64));
    assert_eq!(crate::pyval::as_int(usage.get("total_tokens")), Some(5 * LIMIT + PROMPT.len() as i64));
    let choices = output.get("choices").unwrap().as_list().unwrap();
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0].get("finish_reason").and_then(Value::as_str), Some("length"));
    assert!(raw.contains("w901"));
    wait_for("pro wave to drain", || engine.batch.counts().0 == 0);
    assert_eq!(engine.batch.pending_tokens(), 0);
    scratch.read("commands").lines().map(v).collect()
}

fn commands(lines: &[Value], op: &str) -> Vec<Value> {
    lines.iter().filter(|line| line.get("op").and_then(Value::as_str) == Some(op)).cloned().collect()
}

fn request_ids(command: &Value) -> Vec<i64> {
    let ids = command.get("request").unwrap().get("ids").unwrap().as_list().unwrap();
    ids.iter().map(|id| crate::pyval::as_int(Some(id)).expect("a token ID")).collect()
}

#[test]
fn cache_outcomes_only_warm_the_winning_slot() {
    use crate::sched::slot_lru::{SlotEvictionTracker, SlotFinishReason};
    let state = http(State { agree: true, ..Default::default() }, CHAT, chat(""), true);
    let mut tracker = SlotEvictionTracker::default();
    tracker.configure_slots(&[8192; 4], 0.0);
    for i in 0..4 {
        // Four opening jobs precede the four private continuations in the fixture.
        let key = i as u64 + 4;
        tracker.acquire_slot(i, key, 100 + key, 1024, 0.0).unwrap();
        tracker.finish_request(key, SlotFinishReason::Stop, None, 1.0);
    }
    let events = state.heat.lock().unwrap();
    for (key, reason) in events.iter() {
        let outcome = SlotFinishReason::from_finish_reason(Some(reason), false);
        tracker.apply_session_outcome(*key, outcome, 2.0);
    }
    let warm: Vec<_> = tracker.slots().iter().filter(|s| s.heat != 0).collect();
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].last_request_id, Some(events.last().unwrap().0));
}

#[test]
fn a_client_budget_limits_each_private_continuation() {
    let state = Arc::new(State::default());
    let engine = Arc::new(Fake(state.clone()));
    let opts = ServiceOptions { default_thinking: true, ..Default::default() };
    let service = Service::new(engine.clone(), engine, opts, None, None, state);
    let mut request = Request::new("chat", "base", 4096, 0);
    request.enable_thinking = true;
    request.thinking_requested = true;
    request.thinking_budget = Some(32);
    let recipe = recipe::Recipe { width: 4, sampling: recipe::Sampling::TopK, high: 4.0 };
    let wave = Wave::new(escalate::Phase::Scout, 4, String::new());
    let batch = wave.prepare(&service, &request, recipe, Domain::Code).unwrap();
    assert_eq!(batch.cap.tokens, 32);
    request.thinking_budget = Some(1);
    assert!(wave.prepare(&service, &request, recipe, Domain::Code).is_err());
}

#[test]
fn real_worker_forks_the_common_prompt_then_appends_the_private_cues() {
    let lines = run("1");
    let opened = commands(&lines, "open");
    assert_eq!(opened.len(), 5);
    assert_eq!(crate::pyval::as_int(opened[0].get("fork_children")), Some(3));
    for child in &opened[1..4] {
        assert_eq!(crate::pyval::as_int(child.get("fork_from")), crate::pyval::as_int(opened[0].get("request_id")));
        assert_eq!(request_ids(child), request_ids(&opened[0]));
        let initial = child.get("request").unwrap();
        assert_eq!(crate::pyval::as_int(initial.get("pause_at")), Some(OPENING as i64));
        assert_eq!(crate::pyval::as_int(initial.get("max_tokens")), Some(LIMIT));
    }
    let appends = commands(&lines, "append");
    let mut cues = std::collections::BTreeSet::new();
    for command in &appends {
        let ids = request_ids(command);
        if ids.len() == PROMPT.len() + OPENING + 16 {
            assert_eq!(ids[3..5], [43, 44]);
            cues.insert(ids[5]);
        } else {
            assert_eq!(ids.last(), Some(&END));
        }
    }
    assert_eq!(cues.len(), 4);
    assert_eq!(appends.len(), 9);
}

#[test]
fn refused_append_reopens_without_holding_the_other_scout_slots() {
    let lines = run("refuse");
    let opened = commands(&lines, "open");
    let appends = commands(&lines, "append");
    assert_eq!(appends.len(), 9);
    assert_eq!(opened.len(), 5 + appends.len());
    for command in appends {
        assert!(opened.iter().any(|open| request_ids(open) == request_ids(&command)));
    }
}

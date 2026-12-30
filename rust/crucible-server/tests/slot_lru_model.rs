//! Replay slotLru.qnt through the tracker, PrefixMarks and the real batch admission loop.
//! Only tokenizer outputs and the engine wire are fixtures. The model never supplies a choice.
use crucible_chat::pyjson;
use crucible_server::pyval::{as_int, ints};
use crucible_server::request::Request;
use crucible_server::sched::batch::Batch;
use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crucible_server::sched::job::SchedJob;
use crucible_server::sched::lines::CaptureSink;
use crucible_server::sched::link::ScriptLink;
use crucible_server::sched::prefix_marks::{request_tools, system_sentinel, user_sentinel, HeadTokenizer, PrefixMarks};
use crucible_server::sched::slot_lru::{SlotEvictionStats, SlotEvictionTracker, SlotFinishReason as Reason};
use crucible_server::{dict, Value};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::sync::Arc;

const UNIT: i64 = 32_768;
const CONTEXT: i64 = 4096;

fn get<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key}"))
}
fn word<'a>(v: &'a Value, key: &str) -> &'a str {
    get(v, key).as_str().unwrap()
}
fn number(v: &Value) -> i64 {
    word(v, "#bigint").parse().unwrap()
}
fn n(v: &Value, key: &str) -> i64 {
    number(get(v, key))
}
fn yes(v: &Value, key: &str) -> bool {
    match get(v, key) {
        Value::Bool(b) => *b,
        _ => panic!("expected boolean {key}"),
    }
}
fn pick<'a>(step: &'a Value, key: &str) -> &'a Value {
    let choice = get(get(step, "mbt::nondetPicks"), key);
    assert_eq!(word(choice, "tag"), "Some");
    get(choice, "value")
}
fn action(step: &Value) -> &str {
    word(step, "mbt::actionTaken")
}
fn checked(index: usize, pos: usize, step: &Value, f: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
        panic!("MISMATCH trace {index}, step {pos}: {} ({})", action(step), word(step, "pc"));
    }
}

fn prefix(code: i64) -> &'static [i64] {
    match code {
        0 => &[],
        1 => &[7],
        2 => &[7, 8],
        3 => &[7, 9],
        _ => panic!("head {code}"),
    }
}
fn reason(op: &str) -> Reason {
    match op {
        "tool" | "upgrade" => Reason::ToolCalls,
        "length" | "restore" => Reason::Length,
        "stop" => Reason::Stop,
        "cancel" => Reason::Cancelled,
        _ => panic!("outcome {op}"),
    }
}
fn compare_pool(tracker: &SlotEvictionTracker, p: &Value) {
    let slots = get(p, "slots").as_list().unwrap();
    assert_eq!(tracker.slots().len(), slots.len());
    assert_eq!(tracker.busy_count() as i64, n(p, "opens") - n(p, "released"));
    assert_eq!(tracker.busy_count() + tracker.idle_count(), slots.len());
    assert_eq!(
        tracker.stats(),
        SlotEvictionStats {
            opens: n(p, "opens") as u64,
            session_hits: n(p, "hits") as u64,
            cold_fills: n(p, "fills") as u64,
            evictions: n(p, "evictions") as u64,
            hot_large_evictions: n(p, "hot") as u64,
        }
    );
    for (i, (real, x)) in tracker.slots().iter().zip(slots).enumerate() {
        let id = |field| (n(x, field) != 0).then(|| n(x, field) as u64);
        assert_eq!(real.slot_id, i);
        assert_eq!(real.slot_context, n(x, "cap") * UNIT);
        assert_eq!(real.busy, yes(x, "busy"));
        assert_eq!(real.active_request_id, id("active"));
        assert_eq!(real.last_request_id, id("last"));
        assert_eq!(real.session_key, id("key"));
        assert_eq!(real.prefix_tokens, prefix(n(x, "head")));
        assert_eq!(real.cached_tokens, (n(x, "size") * UNIT) as u64);
        assert_eq!(i64::from(real.heat), n(x, "heat"));
        assert_eq!(real.last_active_at, n(x, "at") as f64);
        let outcome = word(x, "reason");
        assert_eq!(real.last_outcome, (outcome != "none").then(|| reason(outcome)));
        let idle = n(p, "now") - n(x, "at") - 60 * n(x, "size") - 90 * n(x, "heat");
        assert_eq!(tracker.effective_idle_seconds(i, n(p, "now") as f64), Some(idle as f64));
    }
}

fn acquire(tracker: &mut SlotEvictionTracker, ev: &Value, now: f64, p: &Value) {
    let id = n(ev, "id") as u64;
    let key = n(ev, "key") as u64;
    let need = n(ev, "need") * UNIT;
    let size = (n(ev, "size") * UNIT) as u64;
    let tokens = prefix(n(ev, "head"));
    let exact = yes(ev, "exact");
    let picked = if exact {
        tracker.select_slot_in_class_with_prefix(need, size, Some(key), tokens, now)
    } else {
        tracker.select_slot_with_prefix(need, size, Some(key), tokens, now)
    };
    assert_eq!(picked, usize::try_from(n(p, "picked")).ok());
    if exact {
        let hot = picked.is_some_and(|i| SlotEvictionTracker::is_hot_large_entry(&tracker.slots()[i]));
        assert_eq!(tracker.would_evict_hot_large(need, size, key, tokens, now), hot && yes(p, "evicted"));
        let matched = tracker.matches_hot_large_slot(need, size, key, tokens);
        if !yes(p, "hit") || hot {
            assert_eq!(matched, yes(p, "hit"));
        }
        assert_eq!(tracker.acquire_in_class_with_prefix(need, id, key, size, tokens, now), picked);
    } else if let Some(i) = picked {
        let evicted = tracker.acquire_slot_with_prefix(i, id, key, size, tokens, now).unwrap();
        assert_eq!(evicted, yes(p, "evicted"));
    }
    // The explicit acquisition API must independently reject an occupied slot.
    if let Some(i) = picked {
        assert_eq!(tracker.acquire_slot(i, 99, 99, 1, now), Err("slot is already busy"));
    }
}

fn track(tracker: &mut SlotEvictionTracker, ev: &Value, now: f64, p: &Value) {
    let id = n(ev, "id") as u64;
    let picked = usize::try_from(n(p, "picked")).ok();
    match word(ev, "op") {
        "open" => acquire(tracker, ev, now, p),
        "progress" => tracker.record_progress(id, (n(ev, "size") * UNIT) as u64, now),
        "cancel" => tracker.release_if_busy(id, Reason::Cancelled, now),
        op @ ("upgrade" | "restore") => assert_eq!(tracker.apply_session_outcome(id, reason(op), now), picked),
        op => assert_eq!(tracker.finish_request(id, reason(op), None, now), picked),
    }
}

fn slots(index: usize, steps: &[Value]) {
    let mut tracker = SlotEvictionTracker::default();
    let mut now = 0;
    for (pos, step) in steps.iter().enumerate() {
        checked(index, pos, step, || {
            let p = get(step, "pool");
            match action(step) {
                "init" => {
                    assert!(tracker.slots().is_empty());
                    return;
                }
                "configure" => {
                    let mixed = pick(step, "path").as_str() == Some("mixed");
                    tracker.configure_slots(&[8 * UNIT, if mixed { 2 * UNIT } else { 8 * UNIT }], 0.0);
                }
                "track" => {
                    compare_pool(&tracker, get(step, "before"));
                    let ev = pick(step, "ev");
                    now += n(ev, "delay");
                    track(&mut tracker, ev, now as f64, p);
                }
                "idle" => (),
                other => panic!("tracker action {other}"),
            }
            assert_eq!(n(p, "now"), now);
            compare_pool(&tracker, p);
        });
    }
}

// A word can merge with the following separator. Encode both sides of that split
// so prefix_marks.rs:252-275 has to compare real candidate digests, in order.
struct Head {
    key: i64,
    rendered: Cell<bool>,
}
impl HeadTokenizer for Head {
    fn render_template(&self, _: &[Value], _: &Request) -> Result<String, String> {
        self.rendered.set(true);
        if self.key == 67 {
            return Err("template unavailable".into());
        }
        Ok(format!("R{}{}", system_sentinel(), user_sentinel()))
    }
    fn render_prompt(&self, _: &Request, _: &[Value]) -> Result<(String, Value), String> {
        let sys = system_sentinel();
        let user = user_sentinel();
        let text = match self.key {
            65 => format!("R{sys}T{user}"),
            66 => format!("R{sys}{user}"),
            _ => format!("RT{} {sys}{user}", self.key),
        };
        Ok((text, Value::Null))
    }
    fn encode_prompt(&self, text: &str, _: &Value) -> Result<Vec<i64>, String> {
        Ok(if text.ends_with(' ') { vec![self.key, 2, 3] } else { vec![self.key, 1] })
    }
}
fn request(key: i64) -> Request {
    let mut req = Request::new("chat", "model", 1, 0);
    req.tools = vec![Value::Dict(dict! {"name" => format!("tool{key}")})];
    req.tool_choice = Value::str(if key == 66 { "none" } else { "auto" });
    req
}
fn check_marks(cache: &PrefixMarks, kind: &str, m: &Value) {
    let key = match kind {
        "other" => 2,
        "post" | "absent" => 65,
        "off" => 66,
        "broken" => 67,
        _ => 1,
    };
    let mut req = request(key);
    if kind == "completion" {
        req.kind = "completion".into();
    }
    let ids = match kind {
        "short" => vec![key],
        "full" => vec![key, 2, 3],
        "changed" => vec![key, 9, 3],
        "overflow" => vec![key, i64::MAX],
        _ => vec![key, 1, 3],
    };
    let end = match kind {
        "absent" => 0,
        "changed" => 7,
        _ => 5,
    };
    let head = Head { key, rendered: Cell::new(false) };
    let fields = cache.marks(&head, &req, &ids, end);
    assert_eq!(head.rendered.get(), yes(m, "rendered"));
    assert_eq!(key, n(m, "key"));
    if !yes(m, "visible") {
        assert!(fields.is_empty());
        return;
    }
    let count = n(m, "count");
    assert_eq!(as_int(fields.get("prefix_tool_count")), Some(count));
    for (field, name) in [("prefix_system_end_tokens", "system"), ("prefix_tools_end_tokens", "tools")] {
        let expected = n(m, name);
        assert_eq!(as_int(fields.get(field)), (expected > 0).then_some(expected));
    }
    assert_eq!(fields.get("prefix_tool_hashes").and_then(Value::as_list).map_or(0, |v| v.len()), count as usize);
    assert_eq!(fields.contains_key("prefix_tools_hash"), count != 0);
    assert_eq!(fields["prefix_reasoning_hash"].as_str().unwrap(), cache.keyed_hash("reasoning", "R"));
}

fn compare_cache(cache: &PrefixMarks, order: &Value) {
    let actual = cache.cache.lock().unwrap();
    let keys = order.as_list().unwrap();
    assert_eq!(actual.len(), keys.len());
    for ((digest, entry), expected) in actual.iter().zip(keys) {
        let key = number(expected);
        let req = request(key);
        assert_eq!(*digest, cache.cache_key(&request_tools(&req), &req));
        assert_eq!(entry.tools_at_system_end, key == 65);
        assert!(!entry.fields.contains_key("prefix_system_end_tokens"));
        assert!(!entry.fields.contains_key("prefix_tools_end_tokens"));
        let mut candidates = vec![];
        if key != 65 {
            candidates.push((2, cache.digest(&[key, 1]).unwrap()));
            if key != 66 {
                candidates.push((3, cache.digest(&[key, 2, 3]).unwrap()));
            }
        }
        assert_eq!(entry.prefixes, candidates);
    }
}
fn marks(index: usize, steps: &[Value]) {
    let cache = PrefixMarks::new();
    for (pos, step) in steps.iter().enumerate() {
        checked(index, pos, step, || {
            let m = get(step, "m");
            match action(step) {
                "init" | "idle" => (),
                "prime" => {
                    if matches!(pick(step, "full"), Value::Bool(true)) {
                        for key in 1..=64 {
                            let head = Head { key, rendered: Cell::new(false) };
                            let fields = cache.marks(&head, &request(key), &[key, 1], 5);
                            assert_eq!(as_int(fields.get("prefix_tools_end_tokens")), Some(2));
                        }
                    }
                }
                "mark" => {
                    compare_cache(&cache, get(m, "prior"));
                    check_marks(&cache, pick(step, "kind").as_str().unwrap(), m);
                }
                other => panic!("marks action {other}"),
            }
            compare_cache(&cache, get(m, "order"));
        });
    }
}

// The backend validates this ready message and derives its own private grid and cut floor.
// Only the wire is scripted (link.rs:565-635). An open gets a lease, and each
// prefill or close completes without a token (batch/command.rs:460-524).
fn start(pair: &Value, link: Arc<ScriptLink>) -> Arc<BatchedEngineBackend> {
    let family = word(pair, "family");
    let paged = family == "qwen4_moe";
    let (vocab, layers, hidden, eos) = match family {
        "nemochonk" => (262144_i64, 72_i64, 3072_i64, 2_i64),
        "glm5_next" => (154880, 45, 4096, 154820),
        "qwen4_moe" => (248320, 40, 2048, 248044),
        other => panic!("family {other}"),
    };
    let model = dict! {"arch" => family, "vocab" => vocab, "layers" => layers, "hidden" => hidden, "eos" => eos};
    let options = BatchOptions {
        context: CONTEXT,
        streams: 2,
        prefill: Some(64),
        sink: Some(Arc::new(CaptureSink::default())),
        environ: Some(Default::default()),
        paged_kv_pool: paged,
        conversation_cache_mib: if paged { 0 } else { 256 },
        ..Default::default()
    };
    link.push([Value::Dict(dict! {
        "event" => "ready", "model" => Value::Dict(model), "protocol" => "batch-v1", "context" => CONTEXT,
        "streams" => 2_i64, "slot_contexts" => ints(&[CONTEXT, CONTEXT]), "prefill_rows" => 64_i64, "kv_pool" => paged,
        "prefill_batch" => true, "prefill_batch_rows" => 1024_i64
    })]);
    link.respond(|cmd| {
        let op = word(cmd, "op");
        let mut answer = match op {
            "kv_pool_status" => {
                vec![Value::Dict(dict! {"event" => "kv_pool", "data" => Value::Dict(Default::default())})]
            }
            "open" => vec![Value::Dict(dict! {"event" => "opened", "request_id" => get(cmd, "request_id").clone(),
            "slot_generation" => 1_i64, "slot_context" => CONTEXT})],
            "prefill" | "close" => vec![],
            other => panic!("unexpected command {other}"),
        };
        answer.push(Value::Dict(dict! {"event" => "batch_end", "op" => op}));
        answer
    });
    #[expect(clippy::result_large_err, reason = "start_with_link requires the unboxed scheduler error type")]
    let backend = BatchedEngineBackend::start_with_link(options, move |_, _, shared| {
        shared.config_mut().stop_ids = vec![eos];
        Ok(link)
    });
    backend.unwrap()
}

fn prompt(input: &Value, peer: bool) -> Arc<SchedJob> {
    let kind = word(input, "kind");
    let len = n(input, if peer { "right" } else { "left" });
    let common = n(input, "common");
    let mut ids = (0..len).map(|i| if peer && i >= common { 9 } else { 7 }).collect::<Vec<_>>();
    // Identical raw IDs isolate the image guard from the token comparison.
    if kind == "image" {
        ids[0] = 248056;
    }
    let mut fields = dict! {"ids" => ints(&ids), "max_tokens" => 1_i64, "spec" => 0_i64};
    if !peer {
        for (name, field) in [("mark", "shared_prefix_tokens"), ("bound", "cache_prefix_tokens")] {
            if n(input, name) > 0 {
                fields.insert(field.into(), Value::Int(n(input, name)));
            }
        }
    }
    match (kind, peer) {
        ("exact", _) => {
            fields.insert("exact".into(), Value::Bool(true));
        }
        ("tenant" | "marked", true) => {
            fields.insert("tenant".into(), Value::Str("b".repeat(64)));
        }
        ("route", true) => {
            fields.insert("think_moe_top_k".into(), Value::Int(16));
            fields.insert("in_thinking".into(), Value::Int(1));
            fields.insert("think_end_id".into(), Value::Int(35));
        }
        ("refresh", true) => {
            fields.insert("cache_control".into(), Value::str("refresh"));
        }
        ("imageSame" | "imageSplit" | "imageShort", _) => {
            let (offset, rows) = match kind {
                "imageSame" => (224, 32),
                "imageShort" => (240, 32),
                _ => (288, 40),
            };
            ids[offset..offset + rows].fill(248056);
            fields.insert("ids".into(), ints(&ids));
            let image = dict! {"offset" => offset as i64, "height" => 32_i64, "width" => (rows * 32) as i64,
            "digest" => "a".repeat(64), "path" => if peer { "peer.rgb" } else { "producer.rgb" }};
            let mut images = vec![Value::Dict(image)];
            if kind == "imageSplit" {
                ids[128..160].fill(248056);
                fields.insert("ids".into(), ints(&ids));
                images.insert(
                    0,
                    Value::Dict(dict! {"offset" => 128_i64, "height" => 128_i64,
                    "width" => 256_i64, "digest" => "c".repeat(64), "path" => "first.rgb"}),
                );
            }
            fields.insert("images".into(), Value::List(images));
        }
        ("image", true) => {
            // ScriptLink consumes metadata only. It never reads pixels from the path.
            let image = dict! {"offset" => 0_i64, "height" => 32_i64, "width" => 32_i64,
            "digest" => crucible_server::vision::image_digest(32, 32, &[0; 32 * 32 * 3]),
            "path" => "/dev/shm/slot-lru.rgb"};
            fields.insert("images".into(), Value::List(vec![Value::Dict(image)]));
        }
        _ => (),
    }
    SchedJob::new(fields)
}

fn compare_batch(batch: &Batch, jobs: &[Arc<SchedJob>; 2], a: &Value) {
    let active = usize::from(yes(a, "producer")) + usize::from(yes(a, "consumer"));
    assert_eq!(batch.active.len(), active);
    assert_eq!(batch.free_contexts.len(), 2 - active);
    assert_eq!(batch.slot_lru.busy_count(), active);
    assert_eq!(batch.waiting.len(), usize::from(yes(a, "queued")));
    assert_eq!(batch.shared.pending_tokens(), if yes(a, "queued") { jobs[1].ids_len() } else { 0 });
    if let Some(waiting) = batch.waiting.front() {
        assert!(Arc::ptr_eq(waiting, &jobs[1]));
    }
    for (job, name) in jobs.iter().zip(["producer", "consumer"]) {
        let live = batch.active.iter().find(|(_, entry)| Arc::ptr_eq(&entry.job, job));
        assert_eq!(live.is_some(), yes(a, name));
        if let Some((&id, entry)) = live {
            assert_eq!(entry.prefilled, if name == "producer" { n(a, "rows") } else { 0 });
            let i = if name == "producer" { 0 } else { n(a, "peerSlot") as usize };
            assert_eq!(entry.slot_id, Some(i));
            let slot = &batch.slot_lru.slots()[i];
            assert_eq!(slot.active_request_id, Some(id));
            assert_eq!(slot.session_key, Some(Batch::job_session_key(job)));
            assert_eq!(slot.prefix_tokens, Batch::job_prefix_tokens(job));
            let watermark = if name == "producer" { job.ids_len() } else { n(a, "watermark") };
            assert_eq!(slot.cached_tokens, watermark as u64);
        }
    }
}

// A mismatched tenant never waits. Only the producer with a positive private cut
// must run alone (batch/dispatch.rs:306-374). Both requests fit the 1,024-row budget.
fn check_packing(batch: &mut Batch, a: &Value) {
    if !matches!(word(get(a, "pair"), "kind"), "tenant" | "marked") {
        return;
    }
    let ids = batch.active.keys().copied().collect::<Vec<_>>();
    assert_eq!(ids.len(), 2);
    let pending = batch.pending_prefills();
    let packed = batch.prefill_batch_candidates(ids[0], &pending).unwrap();
    assert_eq!(packed, if n(a, "cut") == 0 { ids } else { Vec::new() });
}

fn batch_steps(index: usize, steps: &[Value], batch: &mut Batch, link: &ScriptLink) {
    let input = pick(&steps[1], "input");
    let jobs = [prompt(input, false), prompt(input, true)];
    let mut waits = 0;
    for (pos, step) in steps.iter().enumerate() {
        checked(index, pos, step, || {
            let a = get(step, "a");
            match action(step) {
                "init" | "idle" => (),
                "plan" => {
                    // Normal jobs reserve their prompt length until open (job.rs:258-264).
                    for job in &jobs {
                        batch.shared.add_pending(job.ids_len());
                        assert!(batch.shared.jobs.put_nowait(job.clone()).is_ok());
                    }
                    assert!(batch.admit().unwrap());
                    let commands = link.commands();
                    let open = commands.iter().find(|cmd| word(cmd, "op") == "open").unwrap();
                    let sent = as_int(get(open, "request").get("shared_prefix_tokens"));
                    assert_eq!(sent.unwrap_or(0), n(a, "wire"));
                }
                "admit" => {
                    let deferred = !batch.admit().unwrap();
                    assert_eq!(deferred, yes(a, "deferred"));
                    waits += i64::from(deferred);
                    check_packing(batch, a);
                }
                "prefill" => {
                    let id = *batch.active.keys().next().unwrap();
                    batch.prefill(id).unwrap();
                }
                "close" => {
                    for entry in batch.active.values() {
                        entry.job.cancel_job();
                    }
                    assert!(batch.cancelled().unwrap());
                }
                other => panic!("batch action {other}"),
            }
            assert_eq!(waits, n(a, "waits"));
            compare_batch(batch, &jobs, a);
        });
    }
    // A named witness can end on a live step. Drain through the same scheduler APIs.
    for job in jobs {
        job.cancel_job();
    }
    batch.sweep_cancelled();
    batch.cancelled().unwrap();
    assert!(batch.active.is_empty() && batch.waiting.is_empty());
    assert_eq!(batch.slot_lru.busy_count(), 0);
    assert_eq!(batch.free_contexts.len(), 2);
    assert_eq!(batch.shared.pending_tokens(), 0);
}

fn admission(index: usize, steps: &[Value]) {
    let link = ScriptLink::new();
    let backend = start(pick(&steps[1], "input"), link.clone());
    // with_state holds the worker mutex for the walk (batch_backend.rs:843-845,982-1006).
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        backend.with_state(|batch| batch_steps(index, steps, batch, &link));
    }));
    backend.close().unwrap();
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
    assert_eq!(backend.fatal_text(), None);
}

#[test]
fn replay_slot_lru() {
    let data = include_bytes!("../../../tests/formal/slot-lru/traces.itf.jsonl.gz");
    let manifest = pyjson::loads(include_str!("../../../tests/formal/slot-lru/fv.json")).unwrap();
    let traces = get(&manifest, "traces");
    let mut witnesses = BTreeSet::new();
    let (mut walks, mut states) = (0, 0);
    for (index, line) in BufReader::new(flate2::read::GzDecoder::new(&data[..])).lines().enumerate() {
        let doc = pyjson::loads(&line.unwrap()).unwrap();
        let meta = get(&doc, "#meta");
        let steps = get(&doc, "states").as_list().unwrap();
        assert_eq!(word(meta, "check"), word(traces, "check"));
        assert_eq!(word(meta, "source"), word(&manifest, "spec"));
        assert_eq!(word(meta, "seed"), word(traces, "seed"));
        if let Some(name) = meta.get("witness") {
            assert!(witnesses.insert(name.as_str().unwrap().to_owned()));
        } else {
            assert_eq!(as_int(meta.get("index")), Some(walks));
            assert_eq!(word(steps.last().unwrap(), "pc"), "done");
            walks += 1;
        }
        states += steps.len();
        assert_eq!(action(&steps[0]), "init");
        match action(&steps[1]) {
            "configure" => slots(index, steps),
            "prime" => marks(index, steps),
            "plan" => admission(index, steps),
            other => panic!("entry {other}"),
        }
    }
    assert!(walks >= 200);
    assert_eq!(Some(walks), as_int(traces.get("n")));
    let named = get(traces, "witnesses").as_list().unwrap().iter().map(|v| v.as_str().unwrap().to_owned()).collect();
    assert_eq!(witnesses, named);
    println!("{walks} random walks, {} witnesses, {states} states", witnesses.len());
}

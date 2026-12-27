//! Replays the traces of the model tests/formal/sched-fork-pd against the real worker phases of Batch and the real handler
//! functions. A fake engine gives the answers that the trace chose. After each step the test compares the worker state,
//! the client view and the engine leases with the state of the model.
use super::*;
use crate::request::Request;
use crate::sched::admission::Reservation;
use crate::sched::append::enqueue_append;
use crate::sched::backend::{build_job, enqueue, EngineConfig, SubmitOptions};
use crate::sched::batch_backend::{batch_continue, batch_submit, batch_submit_choices};
use crate::sched::clock::FakeClock;
use crate::sched::link::ScriptLink;
use crate::sched::testkit::{request, v, Scratch};
use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;

/// The attributes of a model job (type Attr of the spec).
#[derive(Clone, Copy)]
struct Attr {
    name: &'static str,
    prompt: i64,
    max: i64,
    cap: i64,
    tenant: &'static str,
    mode: &'static str,
    ids: i64,
    constr: bool,
    banks: i64,
    leader: &'static str,
    hint: bool,
}

const PLAIN: Attr = Attr {
    name: "",
    prompt: 4,
    max: 2,
    cap: 0,
    tenant: "a",
    mode: "m",
    ids: 1,
    constr: false,
    banks: 0,
    leader: "",
    hint: false,
};
const LEADER: Attr = Attr { name: "L", max: 3, cap: 2, ..PLAIN };
const FOLLOW: Attr = Attr { name: "F", prompt: 7, ids: 2, constr: true, ..PLAIN };

/// A model configuration (type Cfg of the spec).
struct Config {
    jobs: Vec<Attr>,
    slots: Vec<i64>,
    banks: i64,
    hold: bool,
    pool: bool,
    grid: bool,
    disk: bool,
    limit: i64,
}

fn config(name: &str) -> Config {
    let base = |jobs: Vec<Attr>| Config {
        jobs,
        slots: vec![8, 8],
        banks: 0,
        hold: true,
        pool: true,
        grid: false,
        disk: false,
        limit: 64,
    };
    let named = |name, attr: Attr| Attr { name, ..attr };
    match name {
        "pool" => base(vec![
            LEADER,
            named("S", Attr { leader: "L", ..PLAIN }),
            FOLLOW,
            named("X", Attr { tenant: "b", ..PLAIN }),
        ]),
        "append" => Config {
            limit: 12,
            ..base(vec![LEADER, FOLLOW, named("G", FOLLOW), named("X", Attr { prompt: 6, ..PLAIN })])
        },
        "kept" => Config {
            slots: vec![8, 8, 8],
            ..base(vec![
                LEADER,
                FOLLOW,
                named("X", Attr { max: 3, ids: 3, ..PLAIN }),
                named("Y", Attr { ids: 4, ..PLAIN }),
            ])
        },
        "classes" => Config {
            slots: vec![8, 16],
            banks: 1,
            pool: false,
            ..base(vec![
                Attr { banks: 1, ..LEADER },
                Attr { max: 4, banks: 1, ..FOLLOW },
                named("X", Attr { prompt: 12, ids: 3, ..PLAIN }),
                named("Y", Attr { ids: 4, banks: 1, ..PLAIN }),
            ])
        },
        "pd" | "pdslot" => Config {
            slots: if name == "pd" { vec![8, 8] } else { vec![8] },
            hold: false,
            disk: true,
            ..base(vec![
                named("P", Attr { prompt: 6, constr: true, hint: true, ..PLAIN }),
                named("X", Attr { ids: 3, ..PLAIN }),
            ])
        },
        "prefix" => Config {
            grid: true,
            ..base(vec![
                named("A", PLAIN),
                named("B", PLAIN),
                named("C", Attr { tenant: "b", ..PLAIN }),
                named("D", Attr { mode: "n", ..PLAIN }),
            ])
        },
        "three" => Config {
            slots: vec![8, 8, 8],
            hold: false,
            ..base(vec![
                named("X", Attr { max: 3, ..PLAIN }),
                named("Y", Attr { ids: 3, ..PLAIN }),
                named("Z", Attr { max: 3, ids: 4, ..PLAIN }),
            ])
        },
        "choices" => Config {
            hold: false,
            ..base(vec![
                named("L", Attr { constr: true, ..PLAIN }),
                named("S", Attr { constr: true, leader: "L", ..PLAIN }),
                named("X", Attr { ids: 3, ..PLAIN }),
            ])
        },
        "resume" => Config {
            hold: false,
            ..base(vec![
                named("X", Attr { max: 3, constr: true, ..PLAIN }),
                named("Y", Attr { max: 3, ids: 3, constr: true, ..PLAIN }),
            ])
        },
        other => panic!("no configuration {other}"),
    }
}

struct Lease {
    job: usize,
    slot: usize,
    rows: i64,
    count: i64,
    max: i64,
    pause_at: Option<i64>,
    held: bool,
    stepped: bool,
    children: i64,
    generation: u64,
}

/// The engine: its own slot choice and its own refusals, in the order of BatchSession::Open.
#[derive(Default)]
struct Engine {
    slots: Vec<i64>,
    banks: i64,
    pool: bool,
    jobs: Vec<Attr>,
    leases: BTreeMap<u64, Lease>,
    generation: u64,
    /// The answer that the trace chose for the next open or append. The commands after it succeed.
    want: String,
    victim: u64,
    stopper: u64,
    tickets: HashSet<usize>,
    /// The ID that the log lines of each job show: the one of its first open, or of the job whose slot it took.
    shown: BTreeMap<&'static str, u64>,
    faults: Vec<String>,
}

/// The token that ends an answer before max_tokens.
const STOP: i64 = 2;

fn error(text: &str) -> Value {
    Value::Dict(crate::dict! {"event" => "error", "error" => text, "recoverable" => true})
}

impl Engine {
    fn open(&mut self, id: u64, command: &Value) -> Value {
        let want = std::mem::replace(&mut self.want, "ok".into());
        let request = command.get("request").expect("request");
        // Each job has its own seed, as the choices of a real request have.
        let job = int_of(request.get("seed")).expect("seed") as usize;
        let attr = self.jobs[job];
        self.shown.entry(attr.name).or_insert(id);
        let rows = request.get("ids").and_then(Value::as_list).expect("ids").len() as i64;
        let max = int_of(request.get("max_tokens")).expect("max_tokens");
        if attr.constr && want == "pending" {
            return error("constraint_pending: the grammar is not compiled yet");
        }
        if attr.constr && want == "full" {
            return error("constraint_busy: the grammar compile queue is full (kCompileQueue = 8)");
        }
        let used: HashSet<usize> = self.leases.values().map(|l| l.slot).collect();
        let slot = (0..self.slots.len())
            .filter(|s| !used.contains(s) && self.slots[*s] >= rows + max - 1)
            .min_by_key(|s| (self.slots[*s], *s));
        let banks: i64 = self.leases.values().map(|l| self.jobs[l.job].banks).sum();
        let Some(slot) = slot.filter(|_| self.banks == 0 || attr.banks <= self.banks - banks) else {
            self.faults.push(format!("open {id} of {} does not fit", attr.name));
            return error("no free sequence slot");
        };
        if self.pool && want == "busy" {
            return error("kv_pool_busy: unified KV pool active pages full");
        }
        let mut cached = if attr.hint && want != "miss" { rows } else { 0 };
        if let Some(from) = as_id(command.get("fork_from")) {
            let donor = self.leases.get(&from).filter(|d| {
                d.count == 1 && !d.stepped && !d.held && d.rows == rows && self.jobs[d.job].tenant == attr.tenant
            });
            if donor.is_none_or(|d| d.children == 0) {
                self.faults.push(format!("open {id} of {} forks {from}, which is not at its prompt end", attr.name));
            }
            cached = rows;
        }
        if request.get("pd_ticket").is_some() {
            self.tickets.insert(job);
        }
        self.generation += 1;
        let lease = Lease {
            job,
            slot,
            rows,
            count: 0,
            max,
            pause_at: int_of(request.get("pause_at")),
            held: false,
            stepped: false,
            children: int_of(command.get("fork_children")).unwrap_or(0),
            generation: self.generation,
        };
        self.leases.insert(id, lease);
        Value::Dict(
            crate::dict! {"event" => "opened", "request_id" => id_value(id), "slot_generation" => id_value(self.generation),
            "slot_context" => self.slots[slot], "cached_tokens" => cached},
        )
    }

    fn append(&mut self, id: u64, request: Option<&Value>) -> Option<Value> {
        let context = self.slots[self.leases[&id].slot];
        let lease = self.leases.get_mut(&id).filter(|l| l.held).expect("append needs a held request");
        let Some(request) = request else {
            lease.held = false;
            lease.pause_at = None;
            return None;
        };
        let job = int_of(request.get("seed")).expect("seed") as usize;
        match std::mem::replace(&mut self.want, "ok".into()).as_str() {
            "pending" if self.jobs[job].constr => {
                return Some(error("constraint_pending: the grammar is not compiled yet"))
            }
            "full" if self.jobs[job].constr => {
                return Some(error("constraint_busy: the grammar compile queue is full"))
            }
            "busy" if self.pool => return Some(error("kv_pool_busy: unified KV pool active pages full")),
            _ => {}
        }
        let rows = request.get("ids").and_then(Value::as_list).expect("ids").len() as i64;
        let live = lease.rows + lease.count - 1;
        if self.jobs[job].tenant != self.jobs[lease.job].tenant || rows <= lease.rows + lease.count {
            self.faults.push(format!("append to {id} does not extend its request"));
        }
        self.shown.insert(self.jobs[job].name, self.shown[self.jobs[lease.job].name]);
        *lease = Lease {
            job,
            rows,
            count: 0,
            max: int_of(request.get("max_tokens")).expect("max_tokens"),
            pause_at: None,
            held: false,
            children: 0,
            ..*lease
        };
        Some(Value::Dict(crate::dict! {"event" => "opened", "request_id" => id_value(id),
        "slot_generation" => id_value(lease.generation), "slot_context" => context, "cached_tokens" => live}))
    }

    fn token(&mut self, id: u64, events: &mut Vec<Value>) {
        let lease = self.leases.get_mut(&id).expect("a lease");
        assert!(!lease.held, "a pass of the held request {id}");
        lease.count += 1;
        let (rows, count, generation) = (lease.rows, lease.count, lease.generation);
        let event = |kind: &str| crate::dict! {"event" => kind, "request_id" => id_value(id), "slot_generation" => id_value(generation)};
        let stop = self.stopper == id;
        let mut token = event("token");
        token.insert("id".into(), Value::Int(if stop { STOP } else { 1000 + rows + count }));
        events.push(Value::Dict(token));
        if count == lease.max || stop {
            let mut done = event("done");
            done.extend(crate::dict! {"prompt_tokens" => rows, "completion_tokens" => count,
            "finish_reason" => if stop { "stop" } else { "length" }, "prefill_seconds" => 0i64, "decode_seconds" => 0i64});
            events.push(Value::Dict(done));
            self.leases.remove(&id);
        } else if lease.pause_at == Some(count) {
            lease.held = true;
            events.push(Value::Dict(event("held")));
        }
    }

    fn respond(&mut self, command: &Value) -> Vec<Value> {
        let op = command.get("op").and_then(Value::as_str).expect("op").to_string();
        let id = as_id(command.get("request_id")).unwrap_or(0);
        let mut events = vec![];
        match op.as_str() {
            "open" => events.push(self.open(id, command)),
            "append" => events.extend(self.append(id, command.get("request"))),
            "close" => assert!(self.leases.remove(&id).is_some(), "close of {id}"),
            "prefill" | "step" | "verify_step" => {
                let ids: Vec<u64> = match command.get("request_ids").and_then(Value::as_list) {
                    Some(ids) => ids.iter().filter_map(|i| as_id(Some(i))).collect(),
                    None => vec![id],
                };
                // As in BatchSession: the leases that end come first, then the pause, then the leases that go on.
                let (victim, stopper) = (self.victim, self.stopper);
                let last = |lease: &Lease, id: u64| lease.count + 1 == lease.max || id == stopper;
                let (ends, grows): (Vec<u64>, Vec<u64>) =
                    ids.into_iter().filter(|id| *id != victim).partition(|id| last(&self.leases[id], *id));
                for id in ends.iter().chain(&grows) {
                    self.leases.get_mut(id).expect("a lease").stepped |= op != "prefill";
                }
                ends.into_iter().for_each(|id| self.token(id, &mut events));
                if let Some(lease) = self.leases.remove(&victim) {
                    events.push(v(&format!(
                        r#"{{"event":"paused","request_id":{victim},"slot_generation":{},"reason":"kv_pool_lifo"}}"#,
                        lease.generation
                    )));
                }
                grows.into_iter().for_each(|id| self.token(id, &mut events));
            }
            other => panic!("unexpected op {other}"),
        }
        events.push(v(&format!(r#"{{"event":"batch_end","op":"{op}"}}"#)));
        events
    }
}

// ---- The model state in the trace (ITF)

fn at<'a>(state: &'a Value, key: &str) -> &'a Value {
    state.get(key).unwrap_or_else(|| panic!("no field {key}"))
}

fn num(value: &Value) -> i64 {
    value.get("#bigint").and_then(Value::as_str).and_then(|n| n.parse().ok()).expect("a number")
}

fn text<'a>(state: &'a Value, key: &str) -> &'a str {
    at(state, key).as_str().expect("a string")
}

fn flag(state: &Value, key: &str) -> bool {
    at(state, key).truthy()
}

fn list<'a>(state: &'a Value, key: &str) -> &'a [Value] {
    at(state, key).as_list().expect("a list")
}

fn map<'a>(state: &'a Value, key: &str) -> Vec<(&'a Value, &'a Value)> {
    let pairs = at(state, key).get("#map").and_then(Value::as_list).expect("a map");
    pairs.iter().map(|p| p.as_list().expect("a pair")).map(|p| (&p[0], &p[1])).collect()
}

fn names(state: &Value, key: &str) -> Vec<String> {
    list(state, key).iter().map(|j| j.as_str().expect("a job").to_string()).collect()
}

fn pick<'a>(state: &'a Value, key: &str) -> &'a Value {
    at(at(state, "mbt::nondetPicks"), key).get("value").unwrap_or(&Value::Null)
}

fn positive(n: i64) -> Option<i64> {
    (n > 0).then_some(n)
}

struct Replay {
    batch: Batch,
    config: Config,
    engine: Arc<Mutex<Engine>>,
    clock: Arc<FakeClock>,
    reads: Arc<std::sync::atomic::AtomicBool>,
    jobs: HashMap<String, Arc<SchedJob>>,
    /// A continuation between its build and its queue entry.
    built: Option<Arc<SchedJob>>,
    tokens: HashMap<String, Vec<i64>>,
    ends: HashMap<String, i64>,
    results: HashMap<String, mpsc::Sender<Option<Payload>>>,
    /// The result of the last fork_siblings (batch.rs work_once: forked).
    forked: bool,
    link: Arc<ScriptLink>,
    at: String,
    _scratch: Option<Scratch>,
}

/// A real router: its producer address has no listener, so its own helper thread cannot give a payload.
fn router(shared: &mut Shared) -> Scratch {
    let scratch = Scratch::new();
    let (key, file) = (scratch.file("key"), scratch.file("config"));
    std::fs::write(&key, [1; 32]).expect("key");
    std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).expect("mode");
    let fields = crate::dict! {"role" => "recv", "control" => "127.0.0.3:9", "bind" => "127.0.0.1,127.0.0.2",
    "peer" => "127.0.0.3,127.0.0.4", "port" => 35420i64, "key-file" => key.as_str(), "identity" => "0123456789abcdef".repeat(4),
    "threshold" => 1i64};
    std::fs::write(&file, crucible_chat::pyjson::dumps(&Value::Dict(fields))).expect("config");
    let mut options = vec!["--pd-config".to_string(), file];
    shared.pd = crate::sched::pd::Router::from_options(&mut options, &shared.work_ready).expect("a router");
    scratch
}

impl Replay {
    fn new(name: &str) -> Replay {
        let config = config(name);
        let clock = Arc::new(FakeClock::at(0.0));
        let options = EngineConfig {
            context: 64,
            bounds_think_cap: false,
            counts_stall: true,
            event_capacity: 32,
            append_op: config.hold,
            fork_op: true,
            loop_request: true,
            loop_max_passes: 8,
            loop_pass_banks: config.banks,
            stop_ids: vec![STOP],
            ..Default::default()
        };
        let mut shared = Shared::new(options, clock.clone(), Arc::new(lines::CaptureSink::default()));
        let scratch = config.jobs.iter().any(|j| j.hint).then(|| router(&mut shared));
        let shared = Arc::new(shared);
        lock(&shared.admission).limit = config.limit;
        let link = ScriptLink::new();
        let engine = Arc::new(Mutex::new(Engine {
            slots: config.slots.clone(),
            banks: config.banks,
            pool: config.pool,
            jobs: config.jobs.clone(),
            want: "ok".into(),
            ..Engine::default()
        }));
        let responder = engine.clone();
        link.respond(move |command| lock(&responder).respond(command));
        let mut batch = Batch::new(shared, link.clone());
        batch.slot_lru.configure_slots(&config.slots, 0.0);
        batch.expected_contexts = config.slots.clone();
        batch.free_contexts = config.slots.clone();
        batch.streams = config.slots.len() as i64;
        batch.prefix_grid = config.grid.then_some(2);
        batch.state_disk = config.disk;
        batch.stage_min_tokens = 5;
        let reads = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reading = reads.clone();
        batch.stage_stub = Some(Box::new(move |_, _, _, _| {
            StageReply::state(if reading.load(std::sync::atomic::Ordering::Relaxed) { "reading" } else { "ready" })
        }));
        Replay {
            batch,
            config,
            engine,
            clock,
            reads,
            jobs: HashMap::new(),
            built: None,
            tokens: HashMap::new(),
            ends: HashMap::new(),
            results: HashMap::new(),
            forked: false,
            link,
            at: String::new(),
            _scratch: scratch,
        }
    }

    fn attr(&self, name: &str) -> (usize, Attr) {
        let index = self.config.jobs.iter().position(|j| j.name == name).expect("a job");
        (index, self.config.jobs[index])
    }

    fn request(&self, name: &str) -> Request {
        let (index, attr) = self.attr(name);
        Request {
            seed: index as u64,
            ablate: attr.mode == "n",
            loop_passes: if attr.banks > 0 { attr.banks + 1 } else { 0 },
            ..request(attr.max)
        }
    }

    fn prompt(&self, name: &str) -> Vec<i64> {
        let (_, attr) = self.attr(name);
        if name == "F" || name == "G" {
            // The handler sends the prompt, the tokens to the cap and the close token.
            let mut ids = self.prompt("L");
            ids.extend(&self.tokens["L"][..2]);
            ids.push(99);
            return ids;
        }
        (0..attr.prompt).map(|i| 100 * attr.ids + i).collect()
    }

    fn submit(&mut self, name: &str) {
        let (_, attr) = self.attr(name);
        let ids = self.prompt(name);
        let options = SubmitOptions { think_cap: positive(attr.cap), ..SubmitOptions::new() };
        let sibling = self.config.jobs.iter().find(|j| j.leader == name).map(|j| j.name);
        let shared = self.batch.shared.clone();
        if let Some(sibling) = sibling {
            let requests = [self.request(name), self.request(sibling)];
            let jobs = batch_submit_choices(&shared, &ids, &requests, &options, &mut || false).expect("submit");
            self.jobs.extend([name, sibling].into_iter().map(String::from).zip(jobs));
        } else if attr.tenant != "a" || shared.pd.is_some() {
            // The parts of batch_submit. The server sends no tenant yet, so the test puts one in the payload. With a
            // router, batch_submit would ask the producer first: the model starts after a dispatch that stayed local.
            let reservation = Reservation::new(&shared, ids.len() as i64).expect("room");
            let mut job = build_job(&shared, &ids, &self.request(name), &options).expect("a job");
            let mut fields = job.payload.fields.clone();
            fields.insert("tenant".into(), Value::Str(attr.tenant.repeat(64)));
            Arc::get_mut(&mut job).expect("one owner").payload = Payload::prepare(fields, &ids).0;
            // pd.rs dispatch: a long prompt with a warm estimate stays local and keeps the threshold.
            job.pd_threshold.store(usize::from(attr.hint), std::sync::atomic::Ordering::Relaxed);
            enqueue(&shared, &job, Some(reservation)).expect("submit");
            self.jobs.insert(name.into(), job);
        } else {
            let job = batch_submit(&shared, &ids, &self.request(name), &options).expect("submit");
            self.jobs.insert(name.into(), job);
        }
    }

    fn build_follow(&self, name: &str) -> Arc<SchedJob> {
        let options = SubmitOptions { after: Some(self.jobs["L"].clone()), ..SubmitOptions::new() };
        build_job(&self.batch.shared, &self.prompt(name), &self.request(name), &options).expect("a continuation")
    }

    /// One handler step, with the parts of batch_continue. Some(n): the real batch_continue did n steps of the trace.
    fn handler(&mut self, action: &str, states: &[Value]) -> usize {
        let shared = self.batch.shared.clone();
        let next = |n: usize| states.get(n).and_then(|s| s.get("mbt::actionTaken")).and_then(Value::as_str);
        match action {
            "contStart" => {
                let first = self.jobs["L"].clone();
                let whole = match (next(1), next(2)) {
                    (Some("contAppend"), _) => 2,
                    (Some("contSubmit"), Some("contCancel")) => 3,
                    _ => 0,
                };
                if whole > 0 {
                    let options = SubmitOptions::new();
                    let follow = batch_continue(&shared, &first, &self.prompt("F"), &self.request("F"), &options);
                    self.jobs.insert("F".into(), follow.expect("the trace takes it"));
                    return whole;
                }
                assert_eq!(first.is_held(), text(at(&states[0], "s"), "cont") == "append", "{}", self.at);
                self.built = Some(self.build_follow("F"));
            }
            "contAppend" | "contSubmit" => {
                let follow = self.built.take().expect("a built continuation");
                let sent = if action == "contAppend" {
                    enqueue_append(&shared, &follow)
                } else {
                    Reservation::for_continuation(&shared, follow.ids_len())
                        .and_then(|r| enqueue(&shared, &follow, Some(r)))
                };
                match sent {
                    Ok(()) => drop(self.jobs.insert("F".into(), follow)),
                    Err(_) => self.jobs["L"].cancel_job(),
                }
            }
            "contCancel" => self.jobs["L"].cancel_job(),
            "secondAppend" => {
                let follow = self.build_follow("G");
                if enqueue_append(&shared, &follow).is_ok() {
                    self.jobs.insert("G".into(), follow);
                }
            }
            "clearCap" => self.jobs["L"].set_think_cap(None),
            other => panic!("{}: unknown action {other}", self.at),
        }
        1
    }

    /// Make the choice of Batch::schedule the choice of the trace: only times and the turn of the
    /// prompt decide between the legal commands.
    fn steer(&mut self, prefill: Option<u64>) {
        let now = self.batch.mono();
        self.batch.prompt_waited = false;
        for (id, entry) in &mut self.batch.active {
            entry.capped_at = None;
            entry.last_step = entry.ready.then_some(if prefill.is_some() { now } else { now - 1000.0 });
            entry.admitted_at = if prefill == Some(*id) { now - 1e6 } else { now };
        }
    }

    fn worker(&mut self, action: &str, state: &Value) {
        let model = at(state, "s");
        // The scope ends the engine lock before the worker sends a command.
        {
            let mut engine = lock(&self.engine);
            engine.want = pick(state, "want").as_str().unwrap_or("ok").into();
            let id = |key| pick(state, key).get("#bigint").map_or(0, |_| num(pick(state, key)) as u64);
            (engine.victim, engine.stopper) = (id("victim"), id("stopper"));
        }
        self.reads.store(pick(state, "reads").truthy(), std::sync::atomic::Ordering::Relaxed);
        let run: SchedResult<()> = (|| {
            match action {
                "serveHeld" => drop(self.batch.serve_held()?),
                "closeLeases" => drop(self.batch.cancelled()?),
                "forkPhase" => {
                    self.forked = self.batch.fork_siblings()?;
                    assert_eq!(self.forked, flag(model, "forked"), "{}: progress of fork_siblings", self.at);
                }
                "admitPhase" => {
                    let again = self.batch.admit()? || self.forked;
                    assert_eq!(again, text(model, "pc") == "fork", "{}: progress of admit", self.at);
                }
                "prefillOne" => {
                    self.steer(Some(num(pick(state, "lease")) as u64));
                    assert!(self.batch.schedule()?, "{}", self.at);
                }
                "stepAll" => {
                    self.steer(None);
                    assert!(self.batch.schedule()?, "{}", self.at);
                }
                "noCommand" => assert!(!self.batch.schedule()?, "{}", self.at),
                other => panic!("{}: unknown action {other}", self.at),
            }
            Ok(())
        })();
        if let Err(error) = run {
            panic!("{}: the worker failed: {error}", self.at);
        }
    }

    fn step(&mut self, states: &[Value]) -> usize {
        let state = &states[0];
        let action = at(state, "mbt::actionTaken").as_str().expect("an action").to_string();
        match action.as_str() {
            "init" => {}
            "submit" => self.submit(pick(state, "j").as_str().expect("a job")),
            "cancel" => self.jobs[pick(state, "j").as_str().expect("a job")].cancel_job(),
            "tick" => self.clock.advance(num(pick(state, "d")) as f64),
            "pdResult" => {
                let name = pick(state, "j").as_str().expect("a job");
                let job = &self.jobs[name];
                let payload = pick(state, "ticket").truthy().then(|| {
                    let mut fields = job.payload.fields.clone();
                    fields.insert("pd_ticket".into(), Value::Str("a".repeat(64)));
                    fields.insert("cache_control".into(), Value::str("refresh"));
                    Payload::prepare(fields, job.payload.prompt.as_ref().expect("a prompt").ids()).0
                });
                self.results.remove(name).expect("a helper").send(payload).expect("the worker waits");
            }
            "serveHeld" | "closeLeases" | "forkPhase" | "admitPhase" | "prefillOne" | "stepAll" | "noCommand" => {
                self.worker(&action, state);
            }
            _ => return self.handler(&action, states),
        }
        1
    }

    fn name(&self, job: &Arc<SchedJob>) -> String {
        self.jobs.iter().find(|(_, j)| Arc::ptr_eq(j, job)).map(|(n, _)| n.clone()).expect("a known job")
    }

    fn drain(&mut self) {
        for (name, job) in &self.jobs {
            while let Some(event) = job.events.get_nowait() {
                match event.get("event").and_then(Value::as_str) {
                    Some("token") => {
                        self.tokens.entry(name.clone()).or_default().push(int_of(event.get("id")).expect("id"))
                    }
                    Some("done" | "error") => *self.ends.entry(name.clone()).or_default() += 1,
                    other => panic!("{}: event {other:?}", self.at),
                }
            }
        }
    }

    fn check(&mut self, model: &Value) {
        self.drain();
        let (b, at_step) = (&self.batch, &self.at);
        let of = |jobs: Vec<Arc<SchedJob>>| jobs.iter().map(|j| self.name(j)).collect::<Vec<_>>();
        assert_eq!(of(b.waiting.iter().cloned().collect()), names(model, "waiting"), "{at_step}: waiting");
        assert_eq!(of(b.siblings.iter().cloned().collect()), names(model, "siblings"), "{at_step}: siblings");
        assert_eq!(
            of(b.shared.jobs.with_items(|q| q.iter().cloned().collect())),
            names(model, "queue"),
            "{at_step}: queue"
        );
        assert_eq!(
            of(lock(&b.shared.appends).iter().cloned().collect()),
            names(model, "appends"),
            "{at_step}: appends"
        );
        assert_eq!(b.kv_pool_blocked, flag(model, "blocked"), "{at_step}: kv_pool_blocked");
        assert_eq!(b.completion_epoch as i64, num(at(model, "epoch")), "{at_step}: completion_epoch");
        assert_eq!(b.next_id as i64, num(at(model, "nextId")), "{at_step}: next_id");
        assert_eq!(b.shared.pending_tokens(), num(at(model, "pending")), "{at_step}: pending tokens");
        for (class, free) in map(model, "free") {
            let real = b.free_contexts.iter().filter(|c| **c == num(class)).count() as i64;
            assert_eq!(real, num(free), "{at_step}: free slots of class {}", num(class));
        }
        let kept: Vec<_> = b.kept.values().map(|(j, slot, since)| (self.name(j), *slot, *since as i64)).collect();
        let want: Vec<_> = list(model, "kept")
            .iter()
            .map(|k| (text(k, "first").to_string(), num(at(k, "class")), num(at(k, "since"))))
            .collect();
        assert_eq!(kept, want, "{at_step}: kept");
        self.check_paused(model);
        self.check_active(model);
        self.check_jobs(model);
        let engine = lock(&self.engine);
        assert!(engine.faults.is_empty(), "{at_step}: {:?}", engine.faults);
    }

    /// The spec names a paused job by the engine ID of its last open. The worker keeps the ID of the first one.
    fn check_paused(&self, model: &Value) {
        let engine = lock(&self.engine);
        let real: Vec<_> = self
            .batch
            .paused
            .iter()
            .map(|p| {
                let gen = p.generated_tokens.len() as i64;
                (self.name(&p.job), gen, p.original_request_id as i64, p.paused_epoch as i64, p.paused_at as i64)
            })
            .collect();
        let want: Vec<_> = list(model, "paused")
            .iter()
            .map(|p| {
                (
                    text(p, "job").to_string(),
                    num(at(p, "gen")),
                    engine.shown[text(p, "job")] as i64,
                    num(at(p, "epoch")),
                    num(at(p, "at")),
                )
            })
            .collect();
        assert_eq!(real, want, "{}: paused", self.at);
    }

    fn check_active(&self, model: &Value) {
        let (engine, at_step) = (lock(&self.engine), &self.at);
        let entries = map(model, "active");
        let ids: Vec<i64> = entries.iter().map(|(id, _)| num(id)).collect();
        let mut real: Vec<i64> = self.batch.active.keys().map(|id| *id as i64).collect();
        real.sort_unstable();
        let mut want = ids;
        want.sort_unstable();
        assert_eq!(real, want, "{at_step}: active");
        assert_eq!(engine.leases.len(), real.len(), "{at_step}: engine leases");
        for (id, e) in entries {
            let id = num(id) as u64;
            let (entry, lease) = (&self.batch.active[&id], &engine.leases[&id]);
            let n = |key| num(at(e, key));
            assert_eq!(self.name(&entry.job), text(e, "job"), "{at_step}: owner of {id}");
            assert_eq!(engine.jobs[lease.job].name, text(e, "job"), "{at_step}: engine owner of {id}");
            assert_eq!(
                (entry.slot_context, engine.slots[lease.slot]),
                (n("class"), n("class")),
                "{at_step}: class of {id}"
            );
            assert_eq!(entry.ready, flag(e, "ready"), "{at_step}: ready of {id}");
            assert_eq!((entry.count, lease.count), (n("count"), n("count")), "{at_step}: count of {id}");
            assert_eq!(entry.already_emitted, n("already"), "{at_step}: already_emitted of {id}");
            assert_eq!(entry.generated_tokens.len() as i64, n("already") + n("count"), "{at_step}: tokens of {id}");
            assert_eq!(
                (entry.stepped, lease.stepped),
                (flag(e, "stepped"), flag(e, "stepped")),
                "{at_step}: stepped of {id}"
            );
            assert_eq!(entry.held.map(|t| t as i64), Some(n("heldAt")).filter(|t| *t >= 0), "{at_step}: hold of {id}");
            assert_eq!(lease.held, n("heldAt") >= 0, "{at_step}: engine hold of {id}");
            assert_eq!(entry.pause_at, positive(n("pauseAt")), "{at_step}: pause_at of {id}");
            assert_eq!(entry.effective_max_tokens(), n("max"), "{at_step}: max_tokens of {id}");
            let resumed = (n("orig") != 0).then(|| engine.shown[text(e, "job")]);
            assert_eq!(entry.original_request_id, resumed, "{at_step}: original ID of {id}");
            assert_eq!(entry.shown_id(id), engine.shown[text(e, "job")], "{at_step}: shown ID of {id}");
            assert_eq!(entry.prefix_cut > 0, flag(e, "cut"), "{at_step}: prefix cut of {id}");
        }
    }

    fn check_jobs(&self, model: &Value) {
        let (b, at_step) = (&self.batch, &self.at);
        for (name, o) in map(model, "jobs") {
            let name = name.as_str().expect("a job");
            let Some(job) = self.jobs.get(name) else {
                assert!(!flag(o, "owned"), "{at_step}: {name} is not here");
                continue;
            };
            let n = |key| num(at(o, key));
            assert_eq!(lock(&b.shared.owned).contains_key(&job.key()), flag(o, "owned"), "{at_step}: {name} owned");
            assert_eq!(job.is_cancelled(), flag(o, "cancelled"), "{at_step}: {name} cancelled");
            assert_eq!(job.is_held(), flag(o, "held"), "{at_step}: {name} held");
            assert_eq!(
                job.arrival.load(std::sync::atomic::Ordering::Relaxed) as i64,
                n("arrived"),
                "{at_step}: {name} arrival"
            );
            assert_eq!(self.tokens.get(name).map_or(0, Vec::len) as i64, n("sent"), "{at_step}: {name} tokens");
            assert_eq!(self.ends.get(name).copied().unwrap_or(0), n("ends"), "{at_step}: {name} terminal events");
            let wait = b.compile_waits.get(&job.key()).map(|w| (w.0 as i64, w.1 as i64));
            assert_eq!(wait, Some((n("first"), n("next"))).filter(|w| w.0 >= 0), "{at_step}: {name} compile_waits");
            assert_eq!(
                b.prefix_waits.get(&job.key()).map_or(0, |id| *id as i64),
                n("pfx"),
                "{at_step}: {name} prefix_waits"
            );
            let retry = match b.pd_retries.get(&job.key()) {
                None => ("none", false),
                Some(PdRetry::Preparing(_)) => ("preparing", false),
                Some(PdRetry::Staging(payload)) => {
                    ("staging", payload.as_ref().is_some_and(|p| p.contains_key("pd_ticket")))
                }
            };
            let want = at(o, "retry");
            let kind = text(want, "kind");
            assert_eq!(retry, (kind, kind == "staging" && flag(want, "ticket")), "{at_step}: {name} pd_retries");
            let stage = b.staging.get(&job.key()).map_or("none", |r| r.state.as_str());
            assert_eq!(stage, text(at(o, "stage"), "st"), "{at_step}: {name} staging");
            let claimed = lock(&self.engine).tickets.contains(&self.attr(name).0);
            assert_eq!(claimed, text(o, "ticket") == "claimed", "{at_step}: {name} ticket");
        }
    }

    /// The test gives the result of the PD helper, so that the trace chooses its time and its payload.
    fn take_helper(&mut self, model: &Value) {
        for (name, o) in map(model, "jobs") {
            let (name, retry) = (name.as_str().expect("a job"), at(o, "retry"));
            if text(retry, "kind") == "preparing" && !flag(retry, "done") && !self.results.contains_key(name) {
                let key = self.jobs[name].key();
                assert!(
                    matches!(self.batch.pd_retries.get(&key), Some(PdRetry::Preparing(_))),
                    "{}: no helper",
                    self.at
                );
                let (tx, rx) = mpsc::channel();
                self.batch.pd_retries.insert(key, PdRetry::Preparing(rx));
                self.results.insert(name.into(), tx);
            } else if text(retry, "kind") != "preparing" {
                self.results.remove(name);
            }
        }
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        // The helper threads of the router stop.
        self.batch.shared.closed.set();
    }
}

/// Replay one trace, and count its actions, its refusals and the wire commands that it reached.
fn replay(trace: &Value, index: usize, seen: &mut BTreeMap<String, usize>) {
    let name = text(at(trace, "#meta"), "check").to_string();
    let states = list(trace, "states");
    let mut r = Replay::new(&name);
    let mut i = 0;
    while i < states.len() {
        let action = at(&states[i], "mbt::actionTaken").as_str().unwrap_or("").to_string();
        r.at = format!("{name} trace {index} step {i} {action}");
        i += r.step(&states[i..]);
        let model = at(&states[i - 1], "s");
        r.take_helper(model);
        r.check(model);
        *seen.entry(action).or_default() += 1;
    }
    let last = at(states.last().expect("a state"), "s");
    for key in ["nBusy", "nPend", "nFull", "nPauses", "nReads", "nCancels", "nTicks"] {
        *seen.entry(key.into()).or_default() += num(at(last, key)) as usize;
    }
    for command in r.link.commands() {
        let op = command.get("op").and_then(Value::as_str);
        let kind = match op {
            Some("open") if command.get("fork_from").is_some() => "wire fork",
            Some("open") if command.get("request").is_some_and(|q| q.get("pd_ticket").is_some()) => "wire ticket",
            Some("append") if command.get("request").is_some() => "wire append",
            Some("append") => "wire lift",
            _ => continue,
        };
        *seen.entry(kind.into()).or_default() += 1;
    }
    *seen.entry(format!("config {name}")).or_default() += 1;
}

#[test]
fn the_worker_follows_the_fork_pd_model() {
    use std::io::{BufRead, BufReader};
    let traces = include_bytes!("../../../../../tests/formal/sched-fork-pd/traces.itf.jsonl.gz");
    let reader = BufReader::new(flate2::read::MultiGzDecoder::new(&traces[..]));
    let mut seen = BTreeMap::new();
    let mut count = 0;
    for line in reader.lines() {
        replay(&v(&line.expect("a line")), count, &mut seen);
        count += 1;
    }
    assert!(count >= 100, "{count} traces");
    for rare in [
        "wire fork",
        "wire append",
        "wire lift",
        "wire ticket",
        "nBusy",
        "nPend",
        "nFull",
        "nPauses",
        "nReads",
        "nCancels",
        "pdResult",
        "contStart",
        "secondAppend",
        "clearCap",
    ] {
        assert!(seen.get(rare).is_some_and(|n| *n > 0), "no trace reaches {rare}: {seen:?}");
    }
    println!("{count} traces: {seen:?}");
}

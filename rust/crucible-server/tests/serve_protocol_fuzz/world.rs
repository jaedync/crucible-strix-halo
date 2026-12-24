//! One scheduler on one thread, with the peers that disturb a request: other clients, forks, a full KV pool, slow grammars
//! and clients that leave. The clock is a counter, so a seed always gives the same run.
use super::engine::{Engine, ROWS};
use super::model::{mix, Family, Rng, Script, WORD};
use crucible_server::request::Request;
use crucible_server::sched::backend::{legacy_model, EngineConfig, ModelInfo, Shared, SubmitOptions};
use crucible_server::sched::batch::Batch;
use crucible_server::sched::batch_backend::{batch_continue, batch_submit, batch_submit_choices};
use crucible_server::sched::clock::FakeClock;
use crucible_server::sched::job::SchedJob;
use crucible_server::sched::lines::{int_of, CaptureSink};
use crucible_server::sched::link::ScriptLink;
use crucible_server::sched::sync::lock;
use crucible_server::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const CONTEXT: i64 = 8192;
const SLOTS: usize = 3;
const MAX_PEERS: usize = 4;
/// Passes without an end of all work: more than any case needs.
const MAX_PASSES: usize = 60_000;

/// A completion that a test client reads to its end.
struct Peer {
    job: Arc<SchedJob>,
    script: Script,
    prompt: Vec<i64>,
    output: Vec<i64>,
    /// The tokens of this job.
    count: i64,
    max_tokens: i64,
    /// The client answers a held request once.
    answered: bool,
}

struct State {
    batch: Batch,
    rng: Rng,
    peers: Vec<Peer>,
    chaos: bool,
    passes: usize,
    leaves: Option<(usize, Arc<AtomicBool>)>,
    finished_peers: usize,
}

pub struct World {
    state: Mutex<State>,
    pub shared: Arc<Shared>,
    pub engine: Arc<Mutex<Engine>>,
    pub link: Arc<ScriptLink>,
    pub clock: Arc<FakeClock>,
    pub seed: u64,
}

fn config(family: Family) -> EngineConfig {
    let nemo = family == Family::Nemo;
    let model = if nemo {
        ModelInfo { arch: "nemochonk".into(), vocab: 262_144, eos: 2, layers: 52, hidden: 2688 }
    } else {
        legacy_model()
    };
    let default = EngineConfig::default();
    EngineConfig {
        context: CONTEXT,
        stop_ids: if nemo { vec![2] } else { default.stop_ids.clone() },
        event_capacity: 64,
        bounds_think_cap: false,
        counts_stall: true,
        append_op: true,
        fork_op: true,
        cache_breakpoints_op: true,
        model,
        ..default
    }
}

impl World {
    /// chaos: other clients and engine faults disturb the request with this seed.
    pub fn new(seed: u64, script: Script, chaos: bool) -> Arc<World> {
        let clock = Arc::new(FakeClock::at(100.0));
        let shared = Arc::new(Shared::new(config(script.family), clock.clone(), Arc::new(CaptureSink::default())));
        lock(&shared.admission).limit = 1 << 20;
        let contexts = vec![CONTEXT; SLOTS];
        let engine = Arc::new(Mutex::new(Engine::new(contexts.clone())));
        lock(&engine).scripts.insert(seed, script);
        let link = ScriptLink::new();
        let responder = engine.clone();
        link.respond(move |command| lock(&responder).respond(command));
        let mut batch = Batch::new(shared.clone(), link.clone());
        batch.slot_lru.configure_slots(&contexts, 100.0);
        batch.expected_contexts = contexts.clone();
        batch.free_contexts = contexts;
        batch.streams = SLOTS as i64;
        batch.prefill_rows = Some(ROWS);
        batch.output_timeout = 30.0;
        let state =
            State { batch, rng: Rng::new(seed), peers: vec![], chaos, passes: 0, leaves: None, finished_peers: 0 };
        Arc::new(World { state: Mutex::new(state), shared, engine, link, clock, seed })
    }

    /// The client of the request closes its connection at this pass.
    pub fn leave_at(&self, pass: usize, gone: Arc<AtomicBool>) {
        lock(&self.state).leaves = Some((pass, gone));
    }

    /// True once in n calls, in a run with chaos.
    pub fn one_in(&self, n: u64) -> bool {
        let mut s = lock(&self.state);
        s.chaos && s.rng.one_in(n)
    }

    /// One pass of the worker, after what the other clients and the pool do. False when nothing could run.
    pub fn pass(&self) -> bool {
        let mut s = lock(&self.state);
        s.passes += 1;
        assert!(s.passes < MAX_PASSES, "seed {}: the work does not end", self.seed);
        self.clock.advance(0.01);
        if let Some((_, gone)) = s.leaves.as_ref().filter(|(pass, _)| *pass <= s.passes) {
            gone.store(true, Ordering::Relaxed);
        }
        if s.chaos {
            self.disturb(&mut s);
        }
        self.announce_returns(&s);
        let progress = s.batch.work_once();
        self.check(&s);
        let progress = progress.unwrap_or_else(|e| panic!("seed {}: the worker failed: {e}", self.seed));
        self.read_peers(&mut s);
        progress
    }

    /// What lets the scheduler try the full pool again without the end of a lease.
    fn announce_returns(&self, s: &State) {
        let b = &s.batch;
        let now = self.clock.monotonic_now();
        let returns = |(first, _, since): &(Arc<SchedJob>, i64, f64)| {
            now - since > b.keep_seconds || first.successor().is_none_or(|f| f.is_cancelled())
        };
        if b.kept.values().any(returns) {
            lock(&self.engine).kept_slot_returns();
        }
        let left = |job: &Arc<SchedJob>| job.is_cancelled();
        if b.paused.iter().any(|p| left(&p.job))
            || b.waiting.iter().any(left)
            || self.shared.jobs.with_items(|q| q.iter().any(left))
        {
            lock(&self.engine).queue_moves();
        }
    }

    fn check(&self, s: &State) {
        let engine = lock(&self.engine);
        assert!(engine.violations.is_empty(), "seed {}, pass {}: {:?}", self.seed, s.passes, engine.violations);
        let slots = s.batch.free_contexts.len() + s.batch.active.len() + s.batch.kept.len();
        assert_eq!(slots, SLOTS, "seed {}, pass {}: a slot leaked or came back twice", self.seed, s.passes);
    }

    fn new_script(&self, s: &mut State) -> Script {
        let script = Script { family: Family::Peer, seed: 1 + s.rng.below(1 << 40), open: false };
        lock(&self.engine).scripts.insert(script.seed, script.clone());
        script
    }

    fn disturb(&self, s: &mut State) {
        let draw = s.rng.below(200);
        let room = s.peers.len() < MAX_PEERS;
        match draw {
            0..=13 if room => self.submit_peer(s, None),
            14..=25 if room => {
                let cap = 1 + s.rng.below(12) as i64;
                self.submit_peer(s, Some(cap));
            }
            26..=31 if room => self.submit_group(s),
            32..=43 => lock(&self.engine).preempt = true,
            44..=47 => lock(&self.engine).busy_opens = 1,
            48..=51 => lock(&self.engine).refused_appends = 1,
            52 => lock(&self.engine).cold_forks = 1,
            53 => lock(&self.engine).busy_forks = 1,
            54..=57 => {
                let refusals = 1 + s.rng.below(3) as i64;
                lock(&self.engine).pending.insert(self.seed, refusals);
            }
            58..=60 if !s.peers.is_empty() => {
                let n = s.rng.index(s.peers.len());
                s.peers.swap_remove(n).job.cancel_job();
            }
            _ => {}
        }
    }

    fn peer_request(script: &Script, max_tokens: i64) -> Request {
        let mut request = Request::new("completion", "crucible", max_tokens, 0);
        request.seed = script.seed;
        request
    }

    fn prompt(s: &mut State) -> Vec<i64> {
        let (tag, length) = (s.rng.below(1 << 30), 1 + s.rng.below(400));
        (0..length).map(|n| WORD + (mix(tag, n) % 4000) as i64).collect()
    }

    fn submit_peer(&self, s: &mut State, think_cap: Option<i64>) {
        let (script, prompt, max_tokens) = (self.new_script(s), World::prompt(s), 1 + s.rng.below(40) as i64);
        let options = SubmitOptions { think_cap, ..SubmitOptions::new() };
        let request = World::peer_request(&script, max_tokens);
        let job = batch_submit(&self.shared, &prompt, &request, &options).expect("the queue has room");
        s.peers.push(Peer { job, script, prompt, output: vec![], count: 0, max_tokens, answered: think_cap.is_none() });
    }

    fn submit_group(&self, s: &mut State) {
        let (prompt, max_tokens) = (World::prompt(s), 1 + s.rng.below(20) as i64);
        let scripts: Vec<Script> = (0..2 + s.rng.below(3)).map(|_| self.new_script(s)).collect();
        let requests: Vec<Request> = scripts.iter().map(|script| World::peer_request(script, max_tokens)).collect();
        let jobs = batch_submit_choices(&self.shared, &prompt, &requests, &SubmitOptions::new(), &mut || false);
        for (job, script) in jobs.expect("the queue has room").into_iter().zip(scripts) {
            let prompt = prompt.clone();
            s.peers.push(Peer { job, script, prompt, output: vec![], count: 0, max_tokens, answered: true });
        }
    }

    /// Each peer reads its events. A token must be the next one of its model: none is lost, repeated or changed.
    fn read_peers(&self, s: &mut State) {
        let mut peers = std::mem::take(&mut s.peers);
        peers.retain_mut(|peer| {
            while let Some(event) = peer.job.events.get_nowait() {
                match event.get("event").and_then(Value::as_str) {
                    Some("token") => {
                        let expected = peer.script.next(&peer.output);
                        assert_eq!(int_of(event.get("id")), Some(expected), "seed {}: a peer's token", self.seed);
                        peer.output.push(expected);
                        peer.count += 1;
                    }
                    Some("done") => {
                        assert_eq!(peer.count, peer.max_tokens, "seed {}: a peer's length", self.seed);
                        assert_eq!(int_of(event.get("completion_tokens")), Some(peer.count), "seed {}", self.seed);
                        s.finished_peers += 1;
                        return false;
                    }
                    _ => panic!("seed {}: a peer got {event:?}", self.seed),
                }
            }
            if !peer.answered && peer.job.think_cap_value() == Some(peer.count) && s.rng.one_in(3) {
                self.answer(&mut s.rng, peer);
            }
            true
        });
        s.peers = peers;
    }

    /// The client of a request at its think cap goes on: with the same tokens, or with a close and a slow grammar.
    fn answer(&self, rng: &mut Rng, peer: &mut Peer) {
        peer.answered = true;
        if rng.one_in(4) {
            return peer.job.set_think_cap(None);
        }
        let close = 1 + rng.below(5);
        peer.output.extend((0..close).map(|n| WORD + n as i64));
        if !rng.one_in(3) {
            lock(&self.engine).pending.insert(peer.script.seed, rng.below(4) as i64);
        }
        let ids: Vec<i64> = peer.prompt.iter().chain(&peer.output).copied().collect();
        (peer.count, peer.max_tokens) = (0, 1 + rng.below(20) as i64);
        let request = World::peer_request(&peer.script, peer.max_tokens);
        let next = batch_continue(&self.shared, &peer.job, &ids, &request, &SubmitOptions::new());
        peer.job = next.expect("the queue has room");
    }

    /// Run the other clients to their ends. Then the scheduler and the engine hold nothing.
    pub fn settle(&self) -> usize {
        lock(&self.state).chaos = false;
        loop {
            let progress = self.pass();
            let s = lock(&self.state);
            let b = &s.batch;
            let busy = b.active.len() + b.waiting.len() + b.paused.len() + b.kept.len() + s.peers.len();
            if busy == 0 && !progress {
                assert!(lock(&self.engine).idle(), "seed {}: the engine kept a lease", self.seed);
                assert_eq!(self.shared.pending_tokens(), 0, "seed {}: reserved tokens leaked", self.seed);
                assert_eq!(self.shared.request_load(), (0, 0), "seed {}: a request leaked", self.seed);
                return s.finished_peers;
            }
            if !progress {
                self.clock.advance(0.5);
            }
        }
    }
}

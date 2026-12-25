//! Random /v1/messages requests against the real handler, scheduler and Qwen tokenizer, with a fake engine.
//!
//! The model of the engine is a pure function of the output so far. Thus the reply of a request that runs alone is the
//! correct reply of the same request among other clients, forks, a full KV pool, slow grammars, refused appends and
//! pauses. Each case compares the two, and checks the order of the stream events, the length and the closes of the
//! thoughts, the slots, the reserved tokens and the protocol after each pass. Other cases close the connection in the middle.
//!
//! There is one thread for each case and no wall clock. CRUCIBLE_FUZZ_SEEDS=N runs N seeds in place of the default.
#![allow(clippy::result_large_err)] // the traits of the server give the unboxed error

#[path = "serve_protocol_fuzz/client.rs"]
mod client;
#[path = "serve_protocol_fuzz/conversation.rs"]
mod conversation;
#[path = "serve_protocol_fuzz/engine.rs"]
mod engine;
#[path = "serve_protocol_fuzz/model.rs"]
mod model;
#[path = "serve_protocol_fuzz/reply.rs"]
mod reply;
#[path = "serve_protocol_fuzz/world.rs"]
mod world;

use client::{Host, MemoryConn, NemoWords, Quiet, Received};
use conversation::Marks;
use crucible_chat::pyjson;
use crucible_server::cli::native_tokenizer::NativeTokenizer;
use crucible_server::conn::Headers;
use crucible_server::error::Fail;
use crucible_server::handler::{Handler, Incoming};
use crucible_server::sched::sync::lock;
use crucible_server::service::{Service, ServiceOptions};
use crucible_server::traits::Tokenizer;
use crucible_server::wire::Wire;
use crucible_server::{dict, tunables, Value};
use model::{letter, Family, Rng, Script, QWEN_CONTROLS};
use reply::Reply;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};
use world::World;

const DEFAULT_SEEDS: u64 = 128;
/// Seeds past the default ones that found a new request in a full pool.
const OPENED_INTO_A_FULL_POOL: [u64; 2] = [189, 222];
/// The closes of one reply (MAX_CLOSED_THOUGHTS in src/handler.rs), each with one more job, and the first job.
const MAX_JOBS: usize = 5;

/// The Qwen tokenizer with one token for each character.
fn qwen() -> Arc<NativeTokenizer> {
    static TOKENIZER: OnceLock<Arc<NativeTokenizer>> = OnceLock::new();
    TOKENIZER
        .get_or_init(|| {
            let dir = std::env::temp_dir().join(format!("crucible-protocol-fuzz-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("a scratch folder");
            let write = |name: &str, text: String| std::fs::write(dir.join(name), text).expect("a scratch file");
            write("config.json", r#"{"model_type": "qwen4_moe", "hidden_size": 2048}"#.into());
            write("tokenizer_config.json", r#"{"chat_template": "{{ messages }}"}"#.into());
            write("tokenizer.json", tokenizer_json());
            let tokenizer = NativeTokenizer::load(&dir, "text").expect("a tokenizer");
            std::fs::remove_dir_all(&dir).expect("remove the scratch folder");
            Arc::new(tokenizer)
        })
        .clone()
}

fn tokenizer_json() -> String {
    let mut vocab = dict! {"\u{010a}" => 0i64, "\u{0120}" => 1i64};
    vocab.extend(('\x21'..='\x7e').map(|c| (c.to_string(), Value::Int(letter(c)))));
    let mut added = vec![];
    for (text, id) in QWEN_CONTROLS {
        vocab.insert(text.into(), Value::Int(id));
        added.push(Value::Dict(dict! {
            "id" => id, "content" => text, "single_word" => false, "lstrip" => false, "rstrip" => false,
            "normalized" => false, "special" => true,
        }));
    }
    let bytes =
        pyjson::loads(r#"{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}"#)
            .expect("JSON");
    let mut bpe = match pyjson::loads(
        r#"{"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "merges": []}"#,
    ) {
        Ok(Value::Dict(bpe)) => bpe,
        other => panic!("{other:?}"),
    };
    bpe.insert("vocab".into(), Value::Dict(vocab));
    pyjson::dumps(&Value::Dict(dict! {
        "version" => "1.0", "truncation" => Value::Null, "padding" => Value::Null, "added_tokens" => added,
        "normalizer" => Value::Null, "pre_tokenizer" => bytes.clone(), "post_processor" => Value::Null,
        "decoder" => bytes, "model" => bpe,
    }))
}

/// One request and the server settings that it meets.
struct Case {
    seed: u64,
    family: Family,
    body: String,
    stream: bool,
    options: fn() -> ServiceOptions,
}

/// --thinking-answer-room auto --thinking-loop-guard on
fn auto_room() -> ServiceOptions {
    ServiceOptions {
        default_thinking: true,
        thinking_answer_room: None,
        thinking_loop_guard: true,
        ..Default::default()
    }
}

/// The loop guard alone closes a thought.
fn no_room() -> ServiceOptions {
    ServiceOptions { thinking_answer_room: Some(0), ..auto_room() }
}

#[derive(Default)]
struct Leaves {
    at_pass: Option<usize>,
    at_write: Option<usize>,
}

struct Run {
    reply: Option<Reply>,
    jobs: usize,
    peers: usize,
    world: Arc<World>,
}

fn family(seed: u64) -> Family {
    if seed.is_multiple_of(2) {
        Family::Qwen
    } else {
        Family::Nemo
    }
}

impl Case {
    fn new(seed: u64, body: String, stream: bool) -> Case {
        Case { seed, family: family(seed), body, stream, options: if seed % 5 < 3 { auto_room } else { no_room } }
    }

    fn random(seed: u64) -> Case {
        let mut rng = Rng::new(seed);
        let history = conversation::history(&mut rng, &mut Marks::random());
        let (controls, stream) = conversation::controls(&mut rng, seed, family(seed));
        Case::new(seed, format!("{{{controls}, {history}}}"), stream)
    }

    fn run(&self, chaos: bool, leaves: &Leaves) -> Run {
        let open = self.family == Family::Qwen && !self.body.contains("disabled");
        let script = Script { family: self.family, seed: self.seed, open };
        let world = World::new(self.seed, script, chaos);
        let host = Arc::new(Host { world: world.clone(), jobs: Mutex::default() });
        let tokenizer: Arc<dyn Tokenizer> = if self.family == Family::Nemo { Arc::new(NemoWords) } else { qwen() };
        let service = Service::new(host.clone(), tokenizer, (self.options)(), None, None, Arc::new(Quiet));
        let (received, gone) = (Arc::new(Mutex::new(Received::default())), Arc::new(AtomicBool::new(false)));
        if let Some(pass) = leaves.at_pass {
            world.leave_at(pass, gone.clone());
        }
        let body = self.body.clone().into_bytes();
        let headers =
            vec![("Content-Type".into(), "application/json".into()), ("Content-Length".into(), body.len().to_string())];
        let conn = MemoryConn { body, received: received.clone(), gone, breaks_at: leaves.at_write };
        let wire = Wire {
            conn: Box::new(conn),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: Arc::new(Quiet),
            canary: false,
        };
        let incoming =
            Incoming { command: "POST".into(), path: "/v1/messages".into(), headers: Some(Headers::new(headers)) };
        let result = Handler::new(&service, wire, incoming).dispatch_raising();
        let peers = world.settle();
        let jobs = lock(&host.jobs).len();
        let left = leaves.at_pass.is_some() || leaves.at_write.is_some();
        let reply = match result {
            Ok(()) | Err(Fail::Gone(_)) if left => None,
            Ok(()) => Some(Reply::read(&lock(&received), self.stream)),
            Err(e) => panic!("seed {}: {e:?}", self.seed),
        };
        Run { reply, jobs, peers, world }
    }
}

fn seeds() -> u64 {
    let set = std::env::var("CRUCIBLE_FUZZ_SEEDS").ok();
    // The handler reads the wall clock between events to look for its client. Only the polls of a case do that here.
    tunables::apply(&dict! {"POLL_SECONDS" => 1e6, "KEEPALIVE_SECONDS" => 1e6, "FIRST_EVENT_SECONDS" => 1e6,
    "NEXT_EVENT_SECONDS" => 1e6})
    .expect("tunables");
    set.map_or(DEFAULT_SEEDS, |n| n.parse().expect("CRUCIBLE_FUZZ_SEEDS is a count"))
}

/// The cases of a part of the seeds that can still find something: a sum of what they reached.
#[derive(Default, Debug)]
struct Reached {
    pauses: usize,
    paused_holds: usize,
    resumes: usize,
    forks: usize,
    appends: usize,
    refused: usize,
    marked: usize,
    peers: usize,
    closes: usize,
    most_jobs: usize,
    calls: usize,
}

impl Reached {
    fn add(&mut self, run: &Run) {
        let engine = lock(&run.world.engine);
        let c = &engine.counts;
        self.pauses += c.pauses;
        self.paused_holds += c.paused_holds;
        self.resumes += c.resumes;
        self.forks += c.forks;
        self.appends += c.appends;
        self.refused += c.refused;
        self.marked += c.marked;
        self.peers += run.peers;
        self.closes += run.jobs - 1;
        self.most_jobs = self.most_jobs.max(run.jobs);
        let blocks = run.reply.iter().flat_map(|r| &r.blocks);
        self.calls += blocks.filter(|(kind, _)| kind == "tool_use").count();
    }

    /// The generator must keep reaching each part of the protocol.
    fn check(&self, breakpoints: bool) {
        if seeds() < DEFAULT_SEEDS {
            return;
        }
        let r = self;
        let parts = [
            r.pauses,
            r.paused_holds,
            r.resumes,
            r.forks,
            r.appends,
            r.refused,
            r.peers,
            r.closes,
            r.calls,
            r.most_jobs,
        ];
        assert!(parts.iter().all(|n| *n >= 3) && (!breakpoints || r.marked >= 3), "{self:?}");
    }
}

fn check_reply(case: &Case, alone: &Run, busy: &Run) {
    let seed = case.seed;
    let (Some(expected), Some(reply)) = (&alone.reply, &busy.reply) else { panic!("seed {seed}: no reply") };
    assert_eq!(expected.status, Some(200), "seed {seed}: {expected:?}");
    assert_eq!(expected.error, None, "seed {seed}");
    assert_eq!(reply, expected, "seed {seed}: the other clients changed the reply");
    assert_eq!(busy.jobs, alone.jobs, "seed {seed}");
    let engine = lock(&alone.world.engine);
    assert_eq!(expected.prompt_tokens, engine.opens[0].ids.len() as i64, "seed {seed}");
    if case.family == Family::Nemo {
        assert!(alone.jobs <= MAX_JOBS, "seed {seed}: {} jobs for one reply", alone.jobs);
    }
}

fn run_family(first: u64) {
    let mut reached = Reached::default();
    let old = OPENED_INTO_A_FULL_POOL.into_iter().filter(|seed| seed % 2 == first);
    for seed in (first..seeds()).step_by(2).chain(old) {
        let case = Case::random(seed);
        let (alone, busy) = (case.run(false, &Leaves::default()), case.run(true, &Leaves::default()));
        check_reply(&case, &alone, &busy);
        reached.add(&busy);
        if seed % 16 < 4 {
            let again = case.run(true, &Leaves::default());
            assert_eq!(*lock(&busy.world.link.sent), *lock(&again.world.link.sent), "seed {seed}: another order");
        }
    }
    eprintln!("{reached:?}");
    reached.check(first == 0);
}

#[test]
fn other_clients_do_not_change_a_qwen_reply() {
    run_family(0);
}

#[test]
fn other_clients_do_not_change_a_nemochonk_reply() {
    run_family(1);
}

/// A client that leaves at any write or pass: the scheduler and the engine keep nothing of its request.
#[test]
fn a_client_can_leave_at_any_time() {
    for seed in 0..seeds() / 2 {
        let case = Case::random(10_000 + seed);
        let mut rng = Rng::new(seed);
        let leaves = match rng.below(2) {
            0 => Leaves { at_pass: Some(1 + rng.index(120)), at_write: None },
            _ => Leaves { at_pass: None, at_write: Some(1 + rng.index(90)) },
        };
        case.run(true, &leaves);
    }
}

/// The text after a cache_control mark does not move its breakpoint, and the prompts agree up to it.
#[test]
fn a_cache_breakpoint_depends_only_on_the_text_before_it() {
    let mut marked = 0;
    for seed in (20_000..20_000 + 2 * seeds()).step_by(2) {
        let block = Rng::new(seed).index(14);
        let opened = [7, 8].map(|tail| {
            let history = conversation::history(&mut Rng::new(seed), &mut Marks::only(block, tail));
            let body = format!(
                r#"{{"model": "crucible", "seed": {seed}, "max_tokens": 1, "chat_template_kwargs": {{"preserve_thinking": false}}, {history}}}"#
            );
            let run = Case::new(seed, body, false).run(false, &Leaves::default());
            let engine = &mut *lock(&run.world.engine);
            engine.opens.remove(0)
        });
        let [first, second] = &opened;
        let same = first.ids.iter().zip(&second.ids).take_while(|(a, b)| a == b).count() as i64;
        assert_eq!(first.breakpoints, second.breakpoints, "seed {seed}, block {block}: {same} equal tokens");
        assert!(first.breakpoints.iter().all(|end| *end <= same), "seed {seed}, block {block}: {same} equal tokens");
        marked += first.breakpoints.len();
    }
    eprintln!("{marked} breakpoints");
    assert!(seeds() < DEFAULT_SEEDS || marked >= 30, "the marks no longer give breakpoints");
}

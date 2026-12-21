//! Tests for per-request looping, minimal `-looped` aliases, `loop_ctx` fitting,
//! engine ready/payload handling, and pooled loop pass-bank batch admission.
mod e1_common;

use crucible_chat::{Dict, Value};
use crucible_server::api::{MaxDefault, ValidateOptions};
use crucible_server::error::Res;
use crucible_server::looped::{self, engine_fields, looped_names, passes_to_banks};
use crucible_server::messages_api;
use crucible_server::request::Request;
use crucible_server::responses_api;
use crucible_server::sched::backend::{build_job, validate_ready_base, EngineConfig, Shared, SubmitOptions};
use crucible_server::sched::batch::{Batch, LiveRequest};
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::job::{JobParts, SchedJob};
use crucible_server::sched::lines::CaptureSink;
use crucible_server::sched::link::EngineLink;
use crucible_server::sched::error::SchedResult;
use crucible_server::service::{Service, ServiceOptions, StderrLog};
use crucible_server::traits::{Backend, JobRef, StreamState, Tokenizer};
use e1_common::*;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

const SERVED: &str = "crucible";
const ALIAS: &str = "qwen3.8-flash-next";

fn loop_opts(max_passes: i64, pass_banks: i64) -> ValidateOptions {
    let mut o = opts(SERVED);
    o.ablated_names = Some(crucible_server::ablation::ablated_names(SERVED, ALIAS));
    o.ablate_available = true;
    o.looped_names = Some(looped_names(SERVED, ALIAS));
    o.loop_available = true;
    o.loop_max_passes = max_passes;
    o.loop_pass_banks = pass_banks;
    o
}

#[test]
fn looped_helpers_match_contract() {
    assert_eq!(looped_names(SERVED, ALIAS), [format!("{SERVED}-looped"), format!("{ALIAS}-looped")]);
    assert_eq!(looped_names(SERVED, ""), [format!("{SERVED}-looped")]);
    assert_eq!(looped_names(SERVED, SERVED), [format!("{SERVED}-looped")]);

    assert_eq!(passes_to_banks(0), 0);
    assert_eq!(passes_to_banks(1), 0);
    assert_eq!(passes_to_banks(2), 1);
    assert_eq!(passes_to_banks(4), 3);
    assert_eq!(passes_to_banks(8), 7);

    assert!(engine_fields(0).is_empty());
    assert!(engine_fields(1).is_empty());
    assert!(matches!(engine_fields(2).get("loop_passes"), Some(Value::Int(2))));
    assert!(matches!(engine_fields(4).get("loop_passes"), Some(Value::Int(4))));
}

#[test]
fn exact_legacy_name_wins_over_combined_suffixes() {
    // The detected name can end in a modifier even when --model-id is shorter.
    let mut o = loop_opts(4, 4);
    o.looped_names = Some(looped_names(SERVED, "crucible-abliterated"));
    let body = r#"{"model":"crucible-abliterated-looped","prompt":"hi"}"#;
    for available in [true, false] {
        o.ablate_available = available;
        let req = validate(body, "completion", &o).unwrap();
        assert_eq!((req.ablate, req.loop_passes), (false, 2));
    }
}

#[test]
fn explicit_one_pass_agrees_with_the_one_pass_alias() {
    let o = loop_opts(4, 4);
    for id in ["crucible-loop-t1", "crucible-looped-t1", "crucible-loop-t1-ablit"] {
        let body = format!(r#"{{"model":"{id}","prompt":"hi","crucible_loop_passes":1}}"#);
        let req = validate(&body, "completion", &o).unwrap();
        assert_eq!(req.loop_passes, 0);
        assert_eq!(req.ablate, id.ends_with("-ablit"));
    }
}

#[test]
fn suffixes_apply_after_the_complete_served_id() {
    let mut o = loop_opts(4, 4);
    o.model = "family-prime-loop-ablit".into();
    let base = validate(r#"{"model":"family-prime-loop-ablit","prompt":"hi"}"#, "completion", &o).unwrap();
    assert_eq!((base.ablate, base.loop_passes), (false, 0));
    let both = validate(r#"{"model":"family-prime-loop-ablit-loop-ablit","prompt":"hi"}"#, "completion", &o).unwrap();
    assert_eq!((both.ablate, both.loop_passes), (true, 2));
    let unavailable = validate(r#"{"model":"family-prime-loop-ablit-prime","prompt":"hi"}"#, "completion", &o);
    assert_eq!(api_err(unavailable).status, 400);
    let unavailable_legacy = validate(r#"{"model":"family-prime-loop-ablit-canon","prompt":"hi"}"#, "completion", &o);
    assert_eq!(api_err(unavailable_legacy).status, 400);
}

#[test]
fn validate_request_accepts_looped_modes_and_orthogonality() {
    let o = loop_opts(4, 3);

    // Minimal -looped alias selects T=2.
    let r = validate(r#"{"model":"crucible-looped","prompt":"hi","max_tokens":8}"#, "completion", &o).unwrap();
    assert_eq!(r.loop_passes, 2);
    assert!(!r.ablate);

    // Secondary model-name alias also works.
    let r = validate(r#"{"model":"qwen3.8-flash-next-looped","prompt":"hi","max_tokens":8}"#, "completion", &o)
        .unwrap();
    assert_eq!(r.loop_passes, 2);
    assert!(!r.ablate);

    // Explicit boolean enables T=2.
    let r = validate(r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop":true}"#, "completion", &o)
        .unwrap();
    assert_eq!(r.loop_passes, 2);

    // Explicit pass count works alone or with alias/bool.
    let r =
        validate(r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":4}"#, "completion", &o)
            .unwrap();
    assert_eq!(r.loop_passes, 4);

    let r = validate(
        r#"{"model":"crucible-looped","prompt":"hi","max_tokens":8,"crucible_loop_passes":3}"#,
        "completion",
        &o,
    )
    .unwrap();
    assert_eq!(r.loop_passes, 3);

    // Stock values 0 and 1 normalize to 0 (no wire field).
    let r0 =
        validate(r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":0}"#, "completion", &o)
            .unwrap();
    let r1 =
        validate(r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":1}"#, "completion", &o)
            .unwrap();
    assert_eq!(r0.loop_passes, 0);
    assert_eq!(r1.loop_passes, 0);

    // Orthogonality with ablation in both directions.
    let combo1 = validate(
        r#"{"model":"crucible-abliterated","prompt":"hi","max_tokens":8,"crucible_loop_passes":4}"#,
        "completion",
        &o,
    )
    .unwrap();
    assert!(combo1.ablate);
    assert_eq!(combo1.loop_passes, 4);

    let combo2 = validate(
        r#"{"model":"crucible-looped","prompt":"hi","max_tokens":8,"crucible_ablate":true}"#,
        "completion",
        &o,
    )
    .unwrap();
    assert!(combo2.ablate);
    assert_eq!(combo2.loop_passes, 2);
}

#[test]
fn validate_request_rejects_looped_conflicts_and_limits() {
    let o = loop_opts(4, 3);

    // Alias + crucible_loop: false.
    let e = api_err(validate(
        r#"{"model":"crucible-looped","prompt":"hi","max_tokens":8,"crucible_loop":false}"#,
        "completion",
        &o,
    ));
    assert_eq!((e.status, e.param.as_deref()), (400, Some("crucible_loop")));

    // Alias + passes < 2.
    let e = api_err(validate(
        r#"{"model":"crucible-looped","prompt":"hi","max_tokens":8,"crucible_loop_passes":1}"#,
        "completion",
        &o,
    ));
    assert_eq!((e.status, e.param.as_deref()), (400, Some("crucible_loop_passes")));

    // crucible_loop: true + passes < 2.
    let e = api_err(validate(
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop":true,"crucible_loop_passes":0}"#,
        "completion",
        &o,
    ));
    assert_eq!((e.status, e.param.as_deref()), (400, Some("crucible_loop_passes")));

    // crucible_loop: false + passes >= 2.
    let e = api_err(validate(
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop":false,"crucible_loop_passes":3}"#,
        "completion",
        &o,
    ));
    assert_eq!((e.status, e.param.as_deref()), (400, Some("crucible_loop_passes")));

    // Bad types and out-of-range passes.
    for body in [
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":9}"#,
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":-1}"#,
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":"2"}"#,
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":true}"#,
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":null}"#,
    ] {
        let e = api_err(validate(body, "completion", &o));
        assert_eq!((e.status, e.param.as_deref()), (400, Some("crucible_loop_passes")), "body={body}");
    }

    // Exceeds loop_max_passes.
    let e = api_err(validate(
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":5}"#,
        "completion",
        &o,
    ));
    assert_eq!((e.status, e.param.as_deref()), (400, Some("crucible_loop_passes")));
    assert!(e.message.contains("engine limit of 4 passes"));

    // Exceeds configured bank pool (max_passes=8, banks=2 -> T=4 needs 3 banks > 2).
    let small_pool = loop_opts(8, 2);
    let e = api_err(validate(
        r#"{"model":"crucible","prompt":"hi","max_tokens":8,"crucible_loop_passes":4}"#,
        "completion",
        &small_pool,
    ));
    assert_eq!((e.status, e.param.as_deref()), (400, Some("crucible_loop_passes")));
    assert!(e.message.contains("pool of 2"));

    // Engine has no loop request mode.
    let mut unavail = loop_opts(4, 3);
    unavail.loop_available = false;
    let e = api_err(validate(r#"{"model":"crucible-looped","prompt":"hi","max_tokens":8}"#, "completion", &unavail));
    assert_eq!((e.status, e.param.as_deref()), (400, Some("model")));
    assert_eq!(e.message, looped::NO_REQUEST_MODE);
}

#[test]
fn messages_and_responses_apis_forward_crucible_loop_and_ablate_fields() {
    let msg_body = j(r#"{
        "model": "crucible",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
        "crucible_ablate": true,
        "crucible_loop": true,
        "crucible_loop_passes": 3
    }"#);
    let chat = messages_api::chat_body(&msg_body).expect("messages chat_body");
    assert!(matches!(chat.get("crucible_ablate"), Some(Value::Bool(true))));
    assert!(matches!(chat.get("crucible_loop"), Some(Value::Bool(true))));
    assert!(matches!(chat.get("crucible_loop_passes"), Some(Value::Int(3))));

    // /v1/messages/count_tokens accepts the same generation body with crucible_* fields.
    let count_chat = crucible_server::anthropic::chat_body(&msg_body).expect("anthropic count_tokens chat_body");
    assert!(count_chat.get("messages").is_some());

    let resp_body = j(r#"{
        "model": "crucible",
        "input": "hi",
        "crucible_ablate": true,
        "crucible_loop": true,
        "crucible_loop_passes": 4
    }"#);
    let chat = responses_api::chat_body(&resp_body).expect("responses chat_body");
    assert!(matches!(chat.get("crucible_ablate"), Some(Value::Bool(true))));
    assert!(matches!(chat.get("crucible_loop"), Some(Value::Bool(true))));
    assert!(matches!(chat.get("crucible_loop_passes"), Some(Value::Int(4))));
}

#[test]
fn ready_validation_and_build_job_enforce_loop_capabilities() {
    let mut cfg = EngineConfig { context: 65536, ..EngineConfig::default() };
    let ready = j(r#"{"event":"ready","context":65536,"loop_request":1,"loop_max_passes":4,"loop_pass_banks":3,"loop_ctx":16384}"#);
    validate_ready_base(&mut cfg, &ready).expect("valid ready");
    assert!(cfg.loop_request);
    assert_eq!(cfg.loop_max_passes, 4);
    assert_eq!(cfg.loop_pass_banks, 3);
    assert_eq!(cfg.loop_ctx, 16384);

    // Invalid ready values are rejected.
    let mut bad_cfg = EngineConfig { context: 65536, ..EngineConfig::default() };
    let bad_banks = j(r#"{"event":"ready","context":65536,"loop_request":1,"loop_max_passes":4,"loop_pass_banks":99}"#);
    assert!(validate_ready_base(&mut bad_cfg, &bad_banks).is_err());

    let shared = Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default()));

    // Stock request uses full context and emits NO loop_passes key.
    let stock_req = Request::new("completion", "crucible", 100, 0);
    let stock_job = build_job(&shared, &vec![1; 20000], &stock_req, &SubmitOptions::new()).expect("stock fits 65536");
    assert!(stock_job.payload.get("loop_passes").is_none());

    // Looped request enforces loop_ctx (16384 < 20000 + 100 - 1).
    let mut loop_req = Request::new("completion", "crucible", 100, 0);
    loop_req.loop_passes = 3;
    let err = match build_job(&shared, &vec![1; 20000], &loop_req, &SubmitOptions::new()) {
        Ok(_) => panic!("expected loop_ctx error"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("16384"), "got {err}");

    // Looped request inside loop_ctx emits loop_passes: 3.
    let loop_job = build_job(&shared, &vec![1; 1000], &loop_req, &SubmitOptions::new()).expect("loop fits loop_ctx");
    assert!(matches!(loop_job.payload.get("loop_passes"), Some(Value::Int(3))));
    assert_eq!(loop_job.loop_passes(), 3);
    assert_eq!(loop_job.loop_banks_needed(), 2);
}

struct StubBackend {
    context: i64,
    loop_request: bool,
    loop_max_passes: i64,
    loop_pass_banks: i64,
    loop_ctx: i64,
}

impl Backend for StubBackend {
    fn submit(&self, _ids: &[i64], _request: &Request, _options: &Dict) -> Res<JobRef> {
        unreachable!("unused in fit tests")
    }
    fn context(&self) -> Value {
        Value::Int(self.context)
    }
    fn loop_request(&self) -> bool {
        self.loop_request
    }
    fn loop_max_passes(&self) -> i64 {
        self.loop_max_passes
    }
    fn loop_pass_banks(&self) -> i64 {
        self.loop_pass_banks
    }
    fn loop_ctx(&self) -> i64 {
        self.loop_ctx
    }
}

struct StubTok;
impl Tokenizer for StubTok {
    fn has(&self, _name: &str) -> bool {
        false
    }
    fn flag(&self, _name: &str) -> bool {
        false
    }
    fn encode(&self, _request: &Request) -> Res<Vec<i64>> {
        Ok(vec![1, 2, 3])
    }
    fn encode_images(&self, _request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        Ok((vec![1], vec![]))
    }
    fn render_chat(&self, _request: &Request) -> Res<String> {
        Ok(String::new())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _stream: &StreamState, _token: i64) -> Res<String> {
        Ok(String::new())
    }
    fn decode(&self, _ids: &[i64]) -> Res<String> {
        Ok(String::new())
    }
}

/// H2 regression: Service.fit, Service.fit_reserve, and Service.fits must enforce loop_ctx for looped requests.
#[test]
fn service_fit_and_fits_enforce_loop_ctx() {
    let backend = Arc::new(StubBackend {
        context: 262144,
        loop_request: true,
        loop_max_passes: 4,
        loop_pass_banks: 3,
        loop_ctx: 65536,
    });
    let mut opt = ServiceOptions { clamp_max_tokens: true, ..ServiceOptions::default() };
    opt.defaults.max_tokens = MaxDefault::All;
    let svc = Service::new(backend, Arc::new(StubTok), opt, None, None, Arc::new(StderrLog));

    // Stock request fits at 200K prompt.
    let mut stock = Request::new("completion", "crucible", 1024, 0);
    stock.max_tokens_all = true;
    let fitted_stock = svc.fit(&stock, 60000).unwrap();
    assert_eq!(fitted_stock.max_tokens, 262144 - 60000 + 1);
    assert!(svc.fits(&vec![1; 70000], &Request::new("completion", "crucible", 100, 0)));

    // Looped request clamps to loop_ctx (65536) in fit() and fails fits() above 65536.
    let mut looped_all = Request::new("completion", "crucible", 262144, 0);
    looped_all.max_tokens_all = true;
    looped_all.loop_passes = 2;
    let fitted_loop = svc.fit(&looped_all, 60000).unwrap();
    assert_eq!(fitted_loop.max_tokens, 65536 - 60000 + 1);

    let mut looped_fixed = Request::new("completion", "crucible", 10000, 0);
    looped_fixed.loop_passes = 2;
    let clamped = svc.fit(&looped_fixed, 60000).unwrap();
    assert_eq!(clamped.max_tokens, 65536 - 60000 + 1);
    assert!(svc.fits(&vec![1; 60000], &clamped));
    assert!(!svc.fits(&vec![1; 60000], &looped_fixed));
    assert!(!svc.fits(&vec![1; 70000], &Request { loop_passes: 2, ..Request::new("completion", "crucible", 1, 0) }));
}

struct DummyLink;
impl EngineLink for DummyLink {
    fn send(&self, _line: &str) -> SchedResult<()> {
        Ok(())
    }
    fn recv(&self, _timeout: f64) -> Option<Value> {
        None
    }
    fn pid(&self) -> Option<u32> {
        None
    }
    fn poll(&self) -> Option<i64> {
        None
    }
    fn wait(&self, _timeout: f64) -> Option<i64> {
        None
    }
    fn shutdown(&self, _flush_seconds: f64, _sink: &dyn crucible_server::sched::lines::LineSink) -> SchedResult<()> {
        Ok(())
    }
    fn join_reader(&self, _timeout: f64) -> bool {
        true
    }
}

fn make_job(prompt_len: usize, max_tokens: i64, loop_passes: i64, after: Option<Arc<SchedJob>>) -> Arc<SchedJob> {
    let mut payload = crucible_server::dict! {
        "ids" => crucible_server::pyval::ints(&vec![1; prompt_len]),
        "max_tokens" => max_tokens,
    };
    if loop_passes >= 2 {
        payload.insert("loop_passes".into(), Value::Int(loop_passes));
    }
    let mut parts = JobParts::new(payload, 0.0);
    parts.after = after;
    SchedJob::from_parts(parts)
}

type OpenedLog = Arc<Mutex<Vec<(usize, i64)>>>;
type PendingOpen = Arc<Mutex<Option<(Arc<SchedJob>, i64)>>>;

fn make_batch(slots: usize, ctx: i64, loop_pass_banks: i64) -> (Batch, OpenedLog) {
    let cfg = EngineConfig {
        context: ctx,
        loop_request: loop_pass_banks > 0,
        loop_max_passes: if loop_pass_banks > 0 { 4 } else { 0 },
        loop_pass_banks,
        ..EngineConfig::default()
    };
    let shared = Arc::new(Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default())));
    let mut batch = Batch::new(shared, Arc::new(DummyLink));
    batch.streams = slots as i64;
    batch.free_contexts = vec![ctx; slots];
    batch.expected_contexts = vec![ctx; slots];
    let opened = Arc::new(Mutex::new(Vec::<(usize, i64)>::new()));
    let opened_ref = opened.clone();
    // Custom open_stub mimics Batch::open accounting without IPC so we can test admission logic directly.
    batch.open_stub = Some(Box::new(move |job: &Arc<SchedJob>, slot_context: i64| {
        opened_ref.lock().unwrap().push((job.key(), slot_context));
        true
    }));
    (batch, opened)
}

fn insert_active(batch: &mut Batch, id: u64, job: Arc<SchedJob>, slot_context: i64) {
    let pos = batch.free_contexts.iter().position(|c| *c == slot_context).expect("free slot");
    batch.free_contexts.remove(pos);
    let mut entry = LiveRequest::new(job);
    entry.slot_context = slot_context;
    batch.active.insert(id, entry);
}

/// Stock turns bypass a bank-blocked looped head; looped turns stay FIFO so T=4 never starves behind T=2.
#[test]
fn pooled_admission_stock_bypasses_and_looped_stays_fifo() {
    let (mut batch, opened) = make_batch(4, 1024, 3);
    // Active T=3 job holds 2 of 3 banks -> 1 bank free.
    let active_t3 = make_job(16, 16, 3, None);
    insert_active(&mut batch, 1, active_t3, 1024);
    assert_eq!(batch.free_loop_banks(), 1);

    // Waiting: [T=4 (needs 3), T=2 (needs 1), Stock (needs 0)].
    let wait_t4 = make_job(16, 16, 4, None);
    let wait_t2 = make_job(16, 16, 2, None);
    let wait_stock = make_job(16, 16, 0, None);
    batch.waiting.push_back(wait_t4.clone());
    batch.waiting.push_back(wait_t2.clone());
    batch.waiting.push_back(wait_stock.clone());

    // First admit: T=4 blocked (needs 3 > 1), T=2 blocked behind T=4 (FIFO!), Stock bypasses and opens!
    assert!(batch.admit().unwrap());
    assert_eq!(opened.lock().unwrap().len(), 1);
    assert_eq!(opened.lock().unwrap()[0].0, wait_stock.key());
    assert_eq!(batch.waiting.len(), 2);

    // Second admit: neither T=4 nor T=2 can open while T=3 still holds 2 banks.
    assert!(!batch.admit().unwrap());
    assert_eq!(opened.lock().unwrap().len(), 1);

    // Release active T=3 -> all 3 banks free -> T=4 opens first!
    batch.release(1).unwrap();
    assert_eq!(batch.free_loop_banks(), 3);
    assert!(batch.admit().unwrap());
    assert_eq!(opened.lock().unwrap().len(), 2);
    assert_eq!(opened.lock().unwrap()[1].0, wait_t4.key());
}

/// H1 regression: kept think-cap continuations reserve their pass banks so waiting looped turns cannot steal them.
#[test]
fn kept_looped_continuation_reserves_pass_banks() {
    let (mut batch, opened) = make_batch(4, 1024, 2);
    // Active T=2 holds 1 bank, and a kept T=2 (first job waiting on think-cap continuation) reserves 1 bank -> 0 free!
    let active_t2 = make_job(16, 16, 2, None);
    insert_active(&mut batch, 1, active_t2, 1024);

    let kept_first = make_job(16, 16, 2, None);
    let follow = make_job(20, 16, 2, Some(kept_first.clone()));
    // Pop one slot from free_contexts for the kept entry.
    batch.free_contexts.pop();
    batch.kept.insert(kept_first.key(), (kept_first.clone(), 1024, crucible_server::pyval::monotonic()));
    assert_eq!(batch.free_loop_banks(), 0);

    // Unrelated waiting T=2 cannot steal the kept bank while kept_first is waiting for follow.
    let newcomer = make_job(16, 16, 2, None);
    batch.waiting.push_back(newcomer.clone());
    assert!(!batch.admit().unwrap());
    assert!(opened.lock().unwrap().is_empty());

    // Now follow arrives in waiting -> admit_successor admits follow first!
    batch.waiting.push_back(follow.clone());
    assert!(batch.admit().unwrap());
    assert_eq!(opened.lock().unwrap().len(), 1);
    assert_eq!(opened.lock().unwrap()[0].0, follow.key());
    assert!(batch.kept.is_empty());
}

/// 600-step randomized property/fuzz test for pooled pass-bank admission:
/// verifies bank conservation, non-oversubscription, kept reservations, and zero starvation.
#[test]
fn pooled_admission_randomized_property_fuzz() {
    let mut rng: u64 = 0x5eed_cafe_beef_1234;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let slots = 4usize;
    let banks = 4i64;
    let cfg = EngineConfig {
        context: 1024,
        loop_request: true,
        loop_max_passes: 4,
        loop_pass_banks: banks,
        ..EngineConfig::default()
    };
    let shared = Arc::new(Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default())));
    let mut batch = Batch::new(shared, Arc::new(DummyLink));
    batch.streams = slots as i64;
    batch.free_contexts = vec![1024; slots];
    batch.expected_contexts = vec![1024; slots];
    let pending_open: PendingOpen = Arc::new(Mutex::new(None));
    let po_ref = pending_open.clone();
    batch.open_stub = Some(Box::new(move |job: &Arc<SchedJob>, slot_ctx: i64| {
        *po_ref.lock().unwrap() = Some((job.clone(), slot_ctx));
        true
    }));

    let mut next_id = 1u64;
    let mut created_non_cancelled = 0usize;
    let mut completed = 0usize;
    let mut kept_followers: VecDeque<Arc<SchedJob>> = VecDeque::new();

    for step in 0..600 {
        // Enqueue new random requests during first 450 steps, then drain to verify zero starvation.
        if step < 450 && batch.waiting.len() < 12 {
            let roll = next_u64() % 10;
            let passes = match roll {
                0..=3 => 0,
                4..=6 => 2,
                7..=8 => 3,
                _ => 4,
            };
            let job = make_job(16, 16, passes, None);
            created_non_cancelled += 1;
            batch.waiting.push_back(job);
        }

        // Occasionally enqueue a queued follower for a kept slot.
        if let Some(follow) = kept_followers.pop_front() {
            batch.waiting.push_back(follow);
        }

        // Occasionally cancel a random waiting non-continuation job.
        if step < 450 && !batch.waiting.is_empty() && next_u64() % 11 == 0 {
            let idx = (next_u64() as usize) % batch.waiting.len();
            if batch.waiting[idx].after.is_none() && !batch.waiting[idx].is_cancelled() {
                batch.waiting[idx].cancel_job();
                created_non_cancelled -= 1;
            }
        }

        // Drive admission as long as progress is made.
        while batch.admit().unwrap() {
            if let Some((job, slot_ctx)) = pending_open.lock().unwrap().take() {
                let id = next_id;
                next_id += 1;
                insert_active(&mut batch, id, job, slot_ctx);
            }
            // Check invariants after EVERY admission!
            let active_banks: i64 = batch.active.values().map(|e| e.job.loop_banks_needed()).sum();
            let kept_banks: i64 = batch.kept.values().map(|(f, _, _)| f.loop_banks_needed()).sum();
            assert!(
                active_banks + kept_banks <= banks,
                "step {step}: oversubscribed banks: active={active_banks} kept={kept_banks} pool={banks}"
            );
            assert_eq!(batch.free_loop_banks(), banks - active_banks - kept_banks);
            assert_eq!(batch.active.len() + batch.kept.len() + batch.free_contexts.len(), slots);
        }

        // Finish or think-cap-keep one active request.
        if !batch.active.is_empty() && (step >= 450 || next_u64() % 2 == 0) {
            let keys: Vec<u64> = batch.active.keys().copied().collect();
            let pick = keys[(next_u64() as usize) % keys.len()];
            let is_continuation = batch.active[&pick].job.after.is_some();
            if step < 420 && !is_continuation && next_u64() % 5 == 0 {
                // Simulate think-cap close -> kept slot + continuation follower.
                let entry = batch.active.shift_remove(&pick).unwrap();
                let passes = entry.job.loop_passes();
                let follow = make_job(24, 16, passes, Some(entry.job.clone()));
                batch.kept.insert(entry.job.key(), (entry.job.clone(), entry.slot_context, crucible_server::pyval::monotonic()));
                kept_followers.push_back(follow);
            } else {
                batch.release(pick).unwrap();
                completed += 1;
            }
        }
    }

    // Drain any remaining kept/waiting/active jobs.
    while let Some(follow) = kept_followers.pop_front() {
        batch.waiting.push_back(follow);
    }
    for _ in 0..200 {
        while batch.admit().unwrap() {
            if let Some((job, slot_ctx)) = pending_open.lock().unwrap().take() {
                let id = next_id;
                next_id += 1;
                insert_active(&mut batch, id, job, slot_ctx);
            }
        }
        let keys: Vec<u64> = batch.active.keys().copied().collect();
        for id in keys {
            batch.release(id).unwrap();
            completed += 1;
        }
        if batch.active.is_empty() && batch.waiting.is_empty() && batch.kept.is_empty() {
            break;
        }
    }

    assert!(batch.active.is_empty(), "active not empty");
    assert!(batch.waiting.is_empty(), "waiting not empty (starvation!)");
    assert!(batch.kept.is_empty(), "kept not empty");
    assert_eq!(batch.free_loop_banks(), banks);
    assert_eq!(batch.free_contexts.len(), slots);
    assert_eq!(completed, created_non_cancelled);
}

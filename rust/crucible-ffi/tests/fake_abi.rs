//! crucible-ffi against the CPU fake engine (engine/ffi/fake_backend.h). The fake's token rule is ported here so the
//! tests know the exact tokens; batching and speculation must never change them.
//! With the `engine` feature (the real archive) the fake library is not linked, so these tests do not build.
#![cfg(all(feature = "static-fake", not(feature = "engine")))]
use crucible_ffi::{sys, Engine, Event, LoadConfig, OpenRequest, PrefillRows, SessionConfig, Status, Stop};
use std::collections::BTreeMap;

const VOCAB: i32 = 1000;
const EOS: i32 = 2;
const END_OF_TURN: i32 = 3;

fn prompt_hash(ids: &[i32]) -> u64 {
    let mut hash: u64 = 1469598103934665603;
    for &id in ids {
        hash ^= id as u32 as u64;
        hash = hash.wrapping_mul(1099511628211);
    }
    hash
}

fn next_token(hash: u64, last: i32, count: u64, seed: u64, sampled: bool) -> i32 {
    let mut x = hash
        .wrapping_add(31u64.wrapping_mul(count))
        .wrapping_add(7u64.wrapping_mul(last as u32 as u64))
        .wrapping_add(if sampled { seed.wrapping_mul(2654435761) } else { 0 });
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 32;
    (x % VOCAB as u64) as i32
}

fn expected(ids: &[i32], max_tokens: i32, stops: &[i32]) -> Vec<i32> {
    let hash = prompt_hash(ids);
    let mut out = Vec::new();
    let mut last = *ids.last().unwrap();
    for count in 0..max_tokens as u64 {
        let token = next_token(hash, last, count, 0, false);
        out.push(token);
        if stops.contains(&token) {
            break;
        }
        last = token;
    }
    out
}

fn load(checkpoint: &str, context: i32) -> Engine {
    Engine::load(&LoadConfig::new(checkpoint, context)).expect("load")
}

fn tokens(events: &[Event], id: u64) -> Vec<i32> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Token { request_id, token, .. } if *request_id == id => Some(*token),
            _ => None,
        })
        .collect()
}

fn done(events: &[Event], id: u64) -> bool {
    events.iter().any(|e| matches!(e, Event::Done { request_id, .. } if *request_id == id))
}

fn run_solo(session: &mut crucible_ffi::Session<'_>, id: u64, request: &OpenRequest) -> Vec<Event> {
    let mut events = session.open(id, request).expect("open");
    while tokens(&events, id).is_empty() && !done(&events, id) {
        events.extend(session.prefill(id).expect("prefill"));
    }
    while !done(&events, id) {
        session.settle().expect("settle");
        events.extend(session.step(&[id]).expect("step"));
    }
    events
}

#[test]
fn abi_version_and_struct_layout_match_the_c_header() {
    assert_eq!(unsafe { sys::crucible_abi_version() }, sys::CRUCIBLE_ABI_VERSION);
    use std::mem::{offset_of, size_of};
    let rust = [
        size_of::<sys::crucible_load_cfg_t>(),
        offset_of!(sys::crucible_load_cfg_t, checkpoint),
        offset_of!(sys::crucible_load_cfg_t, mtp_window),
        offset_of!(sys::crucible_load_cfg_t, reserved),
        size_of::<sys::crucible_engine_info_t>(),
        offset_of!(sys::crucible_engine_info_t, is_fake),
        size_of::<sys::crucible_session_cfg_t>(),
        offset_of!(sys::crucible_session_cfg_t, fit),
        size_of::<sys::crucible_session_info_t>(),
        offset_of!(sys::crucible_session_info_t, pass_rows),
        size_of::<sys::crucible_open_req_t>(),
        offset_of!(sys::crucible_open_req_t, ids),
        offset_of!(sys::crucible_open_req_t, n_ids),
        offset_of!(sys::crucible_open_req_t, max_tokens),
        offset_of!(sys::crucible_open_req_t, stop_ids),
        offset_of!(sys::crucible_open_req_t, n_stop_ids),
        offset_of!(sys::crucible_open_req_t, temperature),
        offset_of!(sys::crucible_open_req_t, seed),
        offset_of!(sys::crucible_open_req_t, repetition_penalty),
        size_of::<sys::crucible_event_t>(),
        offset_of!(sys::crucible_event_t, request_id),
        offset_of!(sys::crucible_event_t, token),
        offset_of!(sys::crucible_event_t, prompt_tokens),
        offset_of!(sys::crucible_event_t, slot_context),
        offset_of!(sys::crucible_event_t, prefill_seconds),
        offset_of!(sys::crucible_event_t, has_draft),
        offset_of!(sys::crucible_event_t, draft_steps),
        offset_of!(sys::crucible_event_t, message),
        size_of::<sys::crucible_serve_cfg_t>(),
        offset_of!(sys::crucible_serve_cfg_t, checkpoint),
        offset_of!(sys::crucible_serve_cfg_t, args),
        offset_of!(sys::crucible_serve_cfg_t, n_args),
        size_of::<sys::crucible_plugin_v1_t>(),
        offset_of!(sys::crucible_plugin_v1_t, abi_version),
        offset_of!(sys::crucible_plugin_v1_t, family_name),
        offset_of!(sys::crucible_plugin_v1_t, build_info),
        offset_of!(sys::crucible_plugin_v1_t, c_abi_version),
        offset_of!(sys::crucible_plugin_v1_t, last_error),
        offset_of!(sys::crucible_plugin_v1_t, serve_start),
        offset_of!(sys::crucible_plugin_v1_t, serve_command),
        offset_of!(sys::crucible_plugin_v1_t, serve_stop),
        offset_of!(sys::crucible_plugin_v1_t, session_free),
    ];
    extern "C" {
        static crucible_layout_probe: [usize; 42];
        static crucible_layout_probe_len: usize;
    }
    let (c, len) = unsafe { (crucible_layout_probe, crucible_layout_probe_len) };
    assert_eq!(len, rust.len());
    assert_eq!(c, rust);
}

#[test]
fn load_errors_carry_status_and_message() {
    let error = Engine::load(&LoadConfig::new("fake:load_error", 64)).err().expect("load must fail");
    assert_eq!(error.status, Status::Engine);
    assert!(error.message.contains("fake load error"), "{}", error.message);
    let error = Engine::load(&LoadConfig::new("/models/real", 64)).err().unwrap();
    assert_eq!(error.status, Status::InvalidArgument);
    let error = Engine::load(&LoadConfig::new("fake\0x", 64)).err().unwrap();
    assert_eq!(error.status, Status::InvalidArgument);
    let mut config = LoadConfig::new("fake", 0);
    assert_eq!(Engine::load(&config).err().unwrap().status, Status::InvalidArgument);
    config.context = 64;
    config.prefill_rows = PrefillRows::Rows(5000);
    assert_eq!(Engine::load(&config).err().unwrap().status, Status::InvalidArgument);
}

#[test]
fn info_and_one_session_per_engine() {
    let engine = load("fake", 2048);
    let info = engine.info().unwrap();
    assert_eq!((info.vocab, info.context, info.eos, info.is_fake), (VOCAB, 2048, EOS, true));
    let session = engine.session(&SessionConfig::new(2)).unwrap();
    assert_eq!(session.info().unwrap().slots, 2);
    assert_eq!(engine.session(&SessionConfig::new(1)).err().unwrap().status, Status::Busy);
    drop(session);
    let mut config = SessionConfig::new(1);
    config.cache_mib = 8;
    assert_eq!(engine.session(&config).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(engine.session(&SessionConfig::new(17)).err().unwrap().status, Status::InvalidArgument);
    // The serve slots are set up once per load.
    assert_eq!(engine.session(&SessionConfig::new(16)).err().unwrap().status, Status::Busy);
    // A fresh engine accepts 12 and 16 slots cleanly (review H2).
    for slots in [12, 16] {
        let e16 = load("fake", 2048);
        let s16 = e16.session(&SessionConfig::new(slots)).unwrap();
        assert_eq!(s16.info().unwrap().slots, slots);
    }
}

#[test]
fn greedy_request_runs_to_done_and_close_is_idempotent() {
    let engine = load("fake", 512);
    let mut session = engine.session(&SessionConfig::new(2)).unwrap();
    let ids: Vec<i32> = (5..15).collect();
    let request = OpenRequest::greedy(ids.clone(), 12);
    let events = run_solo(&mut session, 1, &request);
    assert!(matches!(events[0], Event::Opened { request_id: 1, slot_context: 512, .. }));
    assert_eq!(tokens(&events, 1), expected(&ids, 12, &[]));
    let finished = events.iter().find_map(|e| match e {
        Event::Done { prompt_tokens, completion_tokens, stopped, draft, .. } => {
            Some((*prompt_tokens, *completion_tokens, *stopped, draft.is_some()))
        }
        _ => None,
    });
    assert_eq!(finished, Some((10, 12, false, false)));
    session.close(1).unwrap();
    session.close(1).unwrap();
    session.close(77).unwrap();
    session.open(2, &request).unwrap();
    session.close(2).unwrap();
    let error = session.step(&[2]).err().unwrap();
    assert_eq!(error.status, Status::InvalidArgument);
    assert_eq!(tokens(&run_solo(&mut session, 3, &request), 3), expected(&ids, 12, &[]));
}

#[test]
fn stop_lists_and_default_stop() {
    let engine = load("fake", 4096);
    let mut session = engine.session(&SessionConfig::new(1)).unwrap();
    let ids = vec![40, 41, 42];
    let plain = expected(&ids, 10, &[]);
    let mut request = OpenRequest::greedy(ids.clone(), 10);
    request.stop = Stop::List(vec![plain[2]]);
    let events = run_solo(&mut session, 1, &request);
    assert_eq!(tokens(&events, 1), plain[..3].to_vec());
    assert!(events.iter().any(|e| matches!(e, Event::Done { stopped: true, .. })));
    request.stop = Stop::Default;
    assert_eq!(tokens(&run_solo(&mut session, 2, &request), 2), expected(&ids, 10, &[EOS, END_OF_TURN]));
}

#[test]
fn bad_arguments_leave_the_session_usable() {
    let engine = load("fake", 64);
    let mut session = engine.session(&SessionConfig::new(1)).unwrap();
    let good = OpenRequest::greedy(vec![1, 2, 3], 4);
    let mut bad = good.clone();
    bad.ids.clear();
    assert_eq!(session.open(1, &bad).err().unwrap().status, Status::InvalidArgument);
    bad = good.clone();
    bad.ids.push(VOCAB);
    assert_eq!(session.open(1, &bad).err().unwrap().status, Status::InvalidArgument);
    bad = good.clone();
    bad.max_tokens = 62;
    assert_eq!(session.open(1, &bad).err().unwrap().status, Status::InvalidArgument);
    bad = good.clone();
    bad.sampling.temperature = f64::NAN;
    assert_eq!(session.open(1, &bad).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(session.open(0, &good).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(session.step(&[]).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(session.verify_step(&[]).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(session.step(&[1; 17]).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(session.step(&[1, 1]).err().unwrap().status, Status::InvalidArgument);
    session.open(1, &good).unwrap();
    assert_eq!(session.open(2, &good).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(session.step(&[1]).err().unwrap().status, Status::InvalidArgument); // still in prefill
    let mut events = session.prefill(1).unwrap();
    while !done(&events, 1) {
        events.extend(session.step(&[1]).unwrap());
    }
    assert_eq!(tokens(&events, 1), expected(&[1, 2, 3], 4, &[]));
}

#[test]
fn device_failure_poisons_the_session_until_a_new_load() {
    let request = OpenRequest::greedy(vec![1, 2, 3], 5);
    {
        let engine = load("fake:fail_op=2", 4096);
        let mut session = engine.session(&SessionConfig::new(1)).unwrap();
        session.open(1, &request).unwrap();
        session.prefill(1).unwrap();
        let error = session.step(&[1]).err().unwrap();
        assert_eq!(error.status, Status::Poisoned);
        assert!(error.message.contains("fake device failure"), "{}", error.message);
        assert_eq!(session.step(&[1]).err().unwrap().status, Status::Poisoned);
        assert_eq!(session.close(1).err().unwrap().status, Status::Poisoned);
    }
    let engine = load("fake", 4096);
    let mut session = engine.session(&SessionConfig::new(1)).unwrap();
    assert_eq!(tokens(&run_solo(&mut session, 2, &request), 2), expected(&[1, 2, 3], 5, &[]));
}

#[test]
fn request_error_event_ends_only_that_request() {
    let engine = load("fake:error_token=777", 4096);
    let mut session = engine.session(&SessionConfig::new(2)).unwrap();
    session.open(1, &OpenRequest::greedy(vec![1, 777, 3], 4)).unwrap();
    let events = session.prefill(1).unwrap();
    assert!(events.iter().any(|e| matches!(e, Event::Error { request_id: 1, message, .. } if message.contains("777"))));
    session.close(1).unwrap();
    let good = OpenRequest::greedy(vec![1, 2, 3], 4);
    assert_eq!(tokens(&run_solo(&mut session, 2, &good), 2), expected(&[1, 2, 3], 4, &[]));
}

#[test]
fn interleaved_prefill_reports_pass_ends() {
    let engine = load("fake", 4096);
    let mut session = engine.session(&SessionConfig::new(2)).unwrap();
    session.open(1, &OpenRequest::greedy(vec![1, 2], 20)).unwrap();
    session.prefill(1).unwrap();
    session.open(2, &OpenRequest::greedy(vec![4; 12], 3)).unwrap();
    assert_eq!(session.prefill_interleaved(2, &[2], 2).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(session.prefill_interleaved(2, &[1], 0).err().unwrap().status, Status::InvalidArgument);
    // No decoders: a plain prefill chunk (4 of 12 IDs, no events).
    assert!(session.prefill_interleaved(2, &[], 2).unwrap().is_empty());
    // One chunk with one verify pass: the decoder's token, then the pass end, and no event of request 2.
    let events = session.prefill_interleaved(2, &[1], 2).unwrap();
    assert_eq!(events.len(), 2, "{events:?}");
    assert!(matches!(events[0], Event::Token { request_id: 1, .. }));
    assert!(matches!(events[1], Event::PartEnd));
}

#[test]
fn copy_logits_reads_the_last_pass() {
    let engine = load("fake", 4096);
    let mut session = engine.session(&SessionConfig::new(1)).unwrap();
    let events = run_solo(&mut session, 1, &OpenRequest::greedy(vec![8, 8], 3));
    let last = *tokens(&events, 1).last().unwrap();
    let mut row = vec![0f32; VOCAB as usize];
    engine.copy_logits(0, 1, &mut row).unwrap();
    for v in (0..VOCAB).step_by(97) {
        let want = ((last as u32 * 131 + v as u32 * 7) % 97) as f32 / 97.0 - 0.5;
        assert_eq!(row[v as usize], want);
    }
    let mut short = vec![0f32; VOCAB as usize - 1];
    assert_eq!(engine.copy_logits(0, 1, &mut short).err().unwrap().status, Status::InvalidArgument);
    assert_eq!(engine.copy_logits(16, 1, &mut row).err().unwrap().status, Status::InvalidArgument);
}

#[test]
fn wrong_thread_is_refused() {
    let engine = load("fake", 4096);
    let raw = engine.as_ptr() as usize;
    let (rc, message) = std::thread::spawn(move || {
        let mut info = sys::crucible_engine_info_t {
            struct_size: std::mem::size_of::<sys::crucible_engine_info_t>() as u32,
            ..Default::default()
        };
        let rc = unsafe { sys::crucible_engine_get_info(raw as *const sys::crucible_engine_t, &mut info) };
        (rc, crucible_ffi::last_error())
    })
    .join()
    .unwrap();
    assert_eq!(rc, sys::CRUCIBLE_E_WRONG_THREAD);
    assert!(message.contains("thread"), "{message}");
    assert!(engine.info().is_ok());
}

/// A small xorshift generator: the property test needs no crate.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Property: under random admission, random batches of plain steps, packed verify passes, spec steps, closes and
/// interleaved prefills, every finished request's tokens equal its solo tokens, and no call fails.
#[test]
fn random_schedules_keep_every_request_exact() {
    let (mut finished, mut spec_finished, mut part_ends) = (0, 0, 0);
    for seed in 1..=40u64 {
        let engine = load("fake", 4096);
        let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15));
        let slots = 1 + rng.below(8) as i32;
        let mut session = engine.session(&SessionConfig::new(slots)).unwrap();
        let mut want: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
        let mut got: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
        let mut waiting: Vec<u64> = Vec::new(); // in prefill
        let mut decoding: BTreeMap<u64, bool> = BTreeMap::new(); // id -> speculative
        let mut speculative: BTreeMap<u64, bool> = BTreeMap::new();
        let mut next_id = 1u64;
        for _ in 0..200 {
            let busy = waiting.len() + decoding.len();
            let mut events = Vec::new();
            match rng.below(6) {
                0 if busy < slots as usize => {
                    let n = 1 + rng.below(12) as usize;
                    let ids: Vec<i32> = (0..n).map(|_| rng.below(VOCAB as u64) as i32).collect();
                    let max_tokens = 1 + rng.below(20) as i32;
                    let spec = if rng.below(2) == 0 { 0 } else { 1 + rng.below(7) as i32 };
                    let request = OpenRequest { spec, ..OpenRequest::greedy(ids.clone(), max_tokens) };
                    events = session.open(next_id, &request).unwrap();
                    want.insert(next_id, expected(&ids, max_tokens, &[]));
                    speculative.insert(next_id, spec > 0 && max_tokens > 1);
                    waiting.push(next_id);
                    next_id += 1;
                }
                1 if !waiting.is_empty() => {
                    let id = waiting[rng.below(waiting.len() as u64) as usize];
                    let decoders: Vec<u64> = decoding.keys().copied().take(rng.below(3) as usize).collect();
                    events = if decoders.is_empty() {
                        session.prefill(id).unwrap()
                    } else {
                        session.prefill_interleaved(id, &decoders, 1 + rng.below(47) as i32).unwrap()
                    };
                }
                2 => {
                    let plain: Vec<u64> = decoding.iter().filter(|(_, s)| !**s).map(|(id, _)| *id).collect();
                    if !plain.is_empty() {
                        events = session.step(&plain).unwrap();
                    }
                }
                3 if !decoding.is_empty() => {
                    let ids: Vec<u64> = decoding.keys().copied().collect();
                    events = session.verify_step(&ids).unwrap();
                }
                4 => {
                    if let Some((&id, _)) = decoding.iter().find(|(_, s)| **s) {
                        events = session.spec_step(id).unwrap();
                    }
                }
                5 if busy > 0 && rng.below(4) == 0 => {
                    let all: Vec<u64> = waiting.iter().chain(decoding.keys()).copied().collect();
                    let id = all[rng.below(all.len() as u64) as usize];
                    session.close(id).unwrap();
                    waiting.retain(|w| *w != id);
                    decoding.remove(&id);
                }
                _ => {}
            }
            for event in &events {
                match event {
                    Event::Token { request_id, token, .. } => {
                        got.entry(*request_id).or_default().push(*token);
                        if let Some(pos) = waiting.iter().position(|w| w == request_id) {
                            // The first token: the request leaves prefill and decodes with its own step kind.
                            waiting.remove(pos);
                            decoding.insert(*request_id, speculative[request_id]);
                        }
                    }
                    Event::Done { request_id, draft, .. } => {
                        finished += 1;
                        spec_finished += usize::from(draft.is_some());
                        decoding.remove(request_id);
                        waiting.retain(|w| w != request_id);
                        assert_eq!(got.get(request_id), want.get(request_id), "seed {seed} request {request_id}");
                    }
                    Event::Error { message, .. } => panic!("unexpected error event: {message}"),
                    Event::PartEnd => part_ends += 1,
                    _ => {}
                }
            }
            session.settle().unwrap();
        }
        // Prefixes of unfinished requests are exact too.
        for (id, toks) in &got {
            assert_eq!(toks[..], want[id][..toks.len()], "seed {seed} request {id}");
        }
    }
    // The schedules must reach every kind of step, or the property says nothing.
    assert!(finished > 200 && spec_finished > 50 && part_ends > 20, "{finished} {spec_finished} {part_ends}");
}

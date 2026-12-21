//! The engine can pause the newest lease before or after it publishes verified tokens.
//! The client and the next PD routing decision must see one continuous turn.
use super::Router;
use crate::sched::job::{JobParts, SchedJob};
use crate::sched::lines::int_of;
use crate::sched::payload::Payload;
use crate::sched::testkit::{collect_done, d, job, same, scripted, Scripted};
use crucible_chat::Value;
use proptest::prelude::*;
use std::sync::Arc;

const PROMPT: [i64; 5] = [9, 10, 2, 3, 88];

fn boundary(op: &str) -> Value {
    Value::Dict(crate::dict! {"event" => "batch_end", "op" => op})
}

fn lease(s: &Scripted, id: i64, cached: i64) {
    s.link.push([
        Value::Dict(crate::dict! {"event" => "opened", "request_id" => id, "slot_generation" => id,
        "slot_context" => 128i64, "cached_tokens" => cached}),
        boundary("open"),
    ]);
}

fn setup() -> (Scripted, Arc<SchedJob>) {
    let mut s = scripted();
    Arc::get_mut(&mut s.batch.shared).unwrap().pd = Some(Box::new(Router::default()));
    s.batch.shared.config_mut().tool_match_ready = true;
    s.batch.shared.config_mut().model.arch = "nemochonk".into();
    s.batch.shared.config_mut().think_moe_start_ready = true;
    s.batch.free_contexts = vec![128; 3];
    s.batch.slot_lru.configure_slots(&[128; 3], 0.0);
    let fields = d(r#"{"max_tokens":20,"spec":3,"in_thinking":1,"think_end_id":35,"think_moe_top_k":12,
        "output_sampling":{"temperature":0.6},"tool_sampling":{"temperature":0.0},
        "tool_start_ids":[9,10],"tool_end_ids":[2,3],"cache_control":"auto"}"#);
    let payload = Payload::prepare(fields, &PROMPT).0;
    let mut parts = JobParts::new(payload.fields, 0.0);
    parts.turn.insert("think_open".into(), Value::Bool(true));
    parts.markers[0] = 35;
    parts.tool_seqs = Some((vec![9, 10], vec![2, 3]));
    (s, SchedJob::with_prompt(parts, payload.prompt))
}

fn check_slots(s: &Scripted, active: usize) {
    assert_eq!(s.batch.active.len(), active);
    assert_eq!(s.batch.slot_lru.busy_count(), active);
    assert_eq!(s.batch.free_contexts, vec![128; 3 - active]);
    assert_eq!(s.batch.shared.pending_tokens(), 0);
}

fn check_reopen(s: &Scripted, generated: &[i64]) {
    let commands = s.link.commands();
    let req = commands.last().unwrap().get("request").unwrap();
    let number = |key| int_of(req.get(key)).unwrap_or(0);
    let ids: Vec<_> = req.get("ids").unwrap().as_list().unwrap().iter().map(|v| int_of(Some(v)).unwrap()).collect();
    assert_eq!(ids, [PROMPT.as_slice(), generated].concat());
    assert_eq!(number("max_tokens"), 20 - generated.len() as i64);
    assert!(req.get("pd_ticket").is_none() && req.get("pd_full_logits").is_none());
    assert_eq!(number("think_moe_top_k"), 12);
    assert_eq!(number("think_moe_start"), PROMPT.len() as i64);
    assert!(same(req.get("output_sampling"), r#"{"temperature":0.6}"#));
    assert!(same(req.get("tool_sampling"), r#"{"temperature":0.0}"#));
    let close = generated.iter().position(|&t| t == 35);
    assert_eq!(number("in_thinking"), i64::from(close.is_none()));
    assert_eq!(number("think_moe_end"), close.map_or(0, |n| 5 + n as i64));
    let output = close.map_or(&[][..], |n| &generated[n + 1..]);
    let mut tool = false;
    for pair in output.windows(2) {
        if pair == [9, 10] {
            tool = true;
        }
        if pair == [2, 3] {
            tool = false;
        }
    }
    assert_eq!(number("in_tool_call"), i64::from(tool));
    assert_eq!(number("tool_match_len"), i64::from(output.last() == Some(&if tool { 2 } else { 9 })));
}

fn emit(s: &mut Scripted, id: i64, tokens: &[i64], pause: bool) {
    let op = if s.batch.active[&(id as u64)].ready { "verify_step" } else { "prefill" };
    for &token in tokens {
        s.link.push([Value::Dict(crate::dict! {"event" => "token", "request_id" => id,
        "slot_generation" => id, "id" => token})]);
    }
    if pause {
        s.link.push([Value::Dict(crate::dict! {"event" => "paused", "request_id" => id,
        "slot_generation" => id, "reason" => "kv_pool_lifo"})]);
    }
    if op == "prefill" && !pause {
        let cursor = s.batch.active[&(id as u64)].effective_prompt_len();
        s.link.push([Value::Dict(crate::dict! {"event" => "batch_end", "op" => op, "cursor" => cursor})]);
    } else {
        s.link.push([boundary(op)]);
    }
    if op == "prefill" {
        s.batch.prefill(id as u64).unwrap();
    } else {
        s.batch.command(crate::dict! {"op" => op, "request_ids" => crate::pyval::ints(&[id])}, None).unwrap();
    }
}

fn run(turns: [usize; 2], tokens: &[i64], cancel: bool, cached: i64) -> (Scripted, Arc<SchedJob>, Vec<i64>) {
    let (mut s, target) = setup();
    let peers = [job(r#"{"ids":[1],"max_tokens":4}"#), job(r#"{"ids":[2],"max_tokens":4}"#)];
    for (i, j) in peers.iter().chain([&target]).enumerate() {
        lease(&s, i as i64 + 1, if i == 2 { cached } else { 0 });
        assert!(s.batch.open(j, 128).unwrap());
        check_slots(&s, i + 1);
    }
    let mut generated = vec![];
    for (i, (peer, n)) in peers.iter().zip(turns).enumerate() {
        let id = 3 + i as i64;
        let span = &tokens[generated.len()..generated.len() + n];
        emit(&mut s, id, &span[..n.min(1)], n <= 1);
        if n > 1 {
            check_slots(&s, 3 - i);
            emit(&mut s, id, &span[1..], true);
        }
        generated.extend_from_slice(span);
        assert_eq!(s.batch.paused[0].generated_tokens, generated);
        check_slots(&s, 2 - i);
        assert!(!s.batch.admit().unwrap());
        peer.cancel_job();
        s.link.push([boundary("close")]);
        assert!(s.batch.cancelled().unwrap());
        check_slots(&s, 1 - i);
        if cancel && i == 1 {
            target.cancel_job();
            assert!(s.batch.admit().unwrap());
            assert!(s.batch.paused.is_empty());
            check_slots(&s, 0);
            return (s, target, generated);
        }
        let tail = if i == 0 { cached % 3 } else { 0 };
        lease(&s, id + 1, 5 + generated.len() as i64 - tail);
        assert!(s.batch.admit().unwrap());
        check_slots(&s, 2 - i);
        check_reopen(&s, &generated);
        assert_eq!(s.batch.active[&(id as u64 + 1)].prefilled, 5 + generated.len() as i64 - tail);
    }
    let prompt_len = 5 + generated.len() as i64;
    s.link.push([
        Value::Dict(crate::dict! {"event" => "token", "request_id" => 5i64, "slot_generation" => 5i64, "id" => 91i64}),
        Value::Dict(crate::dict! {"event" => "done", "request_id" => 5i64, "slot_generation" => 5i64,
        "prompt_tokens" => prompt_len, "completion_tokens" => 1i64, "finish_reason" => "length", "pool_limit" => true,
        "cached_tokens" => prompt_len, "cache_hit" => true, "prefill_tokens" => 0i64,
        "cache_class" => "replay", "session_replay" => true, "replay_rows" => 1i64}),
        Value::Dict(crate::dict! {"event" => "batch_end", "op" => "prefill", "cursor" => prompt_len}),
    ]);
    s.batch.prefill(5).unwrap();
    check_slots(&s, 0);
    generated.push(91);
    (s, target, generated)
}

// Router::prepare_job overrides auto with refresh only for a confirmed handoff.
// Local requests with phase policies are not eligible for this path.
#[test]
fn consumed_snapshot_restores_local_cache_policy() {
    for (ticket, expected) in [(true, "auto"), (false, "refresh")] {
        let mut s = scripted();
        s.batch.free_contexts = vec![128];
        let mut fields = d(r#"{"cache_control":"refresh","max_tokens":8,"spec":3}"#);
        if ticket {
            fields.insert("pd_ticket".into(), Value::str("a".repeat(64)));
        }
        let payload = Payload::prepare(fields, &PROMPT).0;
        let j = SchedJob::with_prompt(JobParts::new(payload.fields, 0.0), payload.prompt);
        lease(&s, 1, if ticket { 5 } else { 0 });
        assert!(s.batch.open(&j, 128).unwrap());
        emit(&mut s, 1, &[44], false);
        emit(&mut s, 1, &[45, 46], true);
        lease(&s, 2, 0);
        assert!(s.batch.admit().unwrap());
        let cmds = s.link.commands();
        let req = cmds.last().unwrap().get("request").unwrap();
        assert!(req.get("pd_ticket").is_none());
        assert_eq!(req.get("cache_control").and_then(Value::as_str), Some(expected));
        assert_eq!(int_of(req.get("max_tokens")), Some(5));
        assert_eq!(int_of(req.get("penalty_prompt")), Some(5));
    }
}

#[test]
fn successful_retry_unblocks_the_next_waiter() {
    let (mut s, target) = setup();
    let peer = job(r#"{"ids":[1],"max_tokens":4}"#);
    lease(&s, 1, 0);
    assert!(s.batch.open(&peer, 128).unwrap());
    lease(&s, 2, 2);
    assert!(s.batch.open(&target, 128).unwrap());
    emit(&mut s, 2, &[35], true);
    peer.cancel_job();
    s.link.push([boundary("close")]);
    assert!(s.batch.cancelled().unwrap());
    let next = job(r#"{"ids":[3],"max_tokens":4}"#);
    s.batch.shared.add_pending(next.ids_len());
    s.batch.waiting.push_back(next.clone());
    // All leases have closed, but disk writes can still hold the pages for one attempt.
    s.link.push([
        Value::Dict(crate::dict! {"event" => "error", "error" => "kv_pool_busy: spilling", "recoverable" => true}),
        boundary("open"),
    ]);
    assert!(!s.batch.admit().unwrap());
    assert!(s.batch.kv_pool_blocked && s.batch.paused.len() == 1);
    lease(&s, 4, 5);
    assert!(s.batch.admit().unwrap());
    assert!(s.batch.running(&target));
    lease(&s, 5, 0);
    assert!(s.batch.admit().unwrap(), "successful resume left admission blocked");
    assert!(s.batch.running(&next));
    check_slots(&s, 2);
}

#[test]
fn cancel_after_twin_copy_charges_only_computed_rows() {
    for resume in [false, true] {
        let (mut s, target) = setup();
        lease(&s, 1, 0);
        assert!(s.batch.open(&target, 128).unwrap());
        if resume {
            emit(&mut s, 1, &[35], true);
            lease(&s, 2, 0);
            assert!(s.batch.admit().unwrap());
        }
        s.link.push([Value::Dict(crate::dict! {"event" => "batch_end", "op" => "prefill",
        "restored" => 2i64, "cursor" => 4i64})]);
        s.batch.prefill(if resume { 2 } else { 1 }).unwrap();
        target.cancel_job();
        s.link.push([boundary("close")]);
        assert!(s.batch.cancelled().unwrap());
        assert_eq!(int_of(target.turn_get("cancel_prefill_tokens").as_ref()), Some(2));
        check_slots(&s, 0);
    }
}

#[test]
fn cancelled_replay_charges_only_computed_rows() {
    let (mut s, target) = setup();
    lease(&s, 1, 1);
    assert!(s.batch.open(&target, 128).unwrap());
    emit(&mut s, 1, &[35], true);
    lease(&s, 2, 3);
    assert!(s.batch.admit().unwrap());
    s.link.push([Value::Dict(crate::dict! {"event" => "batch_end", "op" => "prefill", "cursor" => 5i64})]);
    s.batch.prefill(2).unwrap();
    target.cancel_job();
    s.link.push([boundary("close")]);
    assert!(s.batch.cancelled().unwrap());
    check_slots(&s, 0);
    assert_eq!(int_of(target.turn_get("cancel_prefill_tokens").as_ref()), Some(2));
    assert_eq!(int_of(target.turn_get("opened_cached").as_ref()), Some(1));
}

#[test]
fn pd_hint_includes_tokens_before_each_pause() {
    let (s, _, generated) = run([2, 2], &[35, 9, 10, 42], false, 3);
    let next = [PROMPT.as_slice(), &generated, &[99]].concat();
    assert_eq!(s.batch.shared.pd.as_ref().unwrap().new_tokens(&next, None), 1);
}

#[test]
fn prefill_pause_keeps_first_cache_count() {
    let (_, target, _) = run([0, 1], &[35], false, 3);
    assert_eq!(int_of(target.turn_get("opened_cached").as_ref()), Some(3));
}

#[test]
fn resumed_done_excludes_replayed_rows() {
    let (_, target, _) = run([1, 2], &[35, 9, 10], false, 0);
    let (_, done) = collect_done(&target);
    assert_eq!(int_of(done.get("cached_tokens")), Some(0));
    assert_eq!(int_of(done.get("prefill_tokens")), Some(5));
    assert!(same(done.get("cache_hit"), "false"));
    assert!(done.get("session_replay").is_none() && done.get("replay_rows").is_none());
    assert!(done.get("cache_class").is_none());
}

proptest! {
    #![proptest_config(ProptestConfig {failure_persistence: None, ..ProptestConfig::default()})]
    #[test]
    fn repeated_pause_preserves_turn(steps in prop::array::uniform2(0usize..=5),
        tokens in prop::collection::vec(prop::sample::select(vec![35i64, 9, 10, 2, 3, 42]), 10),
        cancel in any::<bool>(), cached in 0i64..=5) {
        let (s, target, generated) = run(steps, &tokens, cancel, cached);
        assert_eq!(int_of(target.turn_get("opened_cached").as_ref()), Some(cached));
        let count = |key| int_of(target.turn_get(key).as_ref()).unwrap_or(0) as usize;
        let thinking = generated.iter().position(|&id| id == 35).map_or(generated.len(), |n| n + 1);
        assert_eq!(count("think_tokens"), thinking);
        assert_eq!(count("answer_tokens") + count("tool_tokens"), generated.len() - thinking);
        if !cancel {
            let (seen, done) = collect_done(&target);
            assert_eq!(seen, generated);
            assert_eq!(int_of(done.get("prompt_tokens")), Some(5));
            assert_eq!(int_of(done.get("cached_tokens")), Some(cached));
            let next = [PROMPT.as_slice(), &generated, &[99]].concat();
            assert_eq!(s.batch.shared.pd.as_ref().unwrap().new_tokens(&next, None), 1);
        }
    }
}

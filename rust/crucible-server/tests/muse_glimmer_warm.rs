//! Exercise the scheduler, plugin owner, prefix cache and drafter in one process (issue #431).
#![allow(clippy::result_large_err)]
use crucible_chat::{Dict, Value};
use crucible_server::cli::plugin_link::PluginServeLineLink;
use crucible_server::request::Request;
use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crucible_server::sched::lines::int_of;
use crucible_server::traits::Backend;
use std::path::PathBuf;

const SHARED: usize = 148;
const LONG: usize = 117_290;

fn turn(backend: &BatchedEngineBackend, ids: &[i64], cached: usize) {
    let mut req = Request::new("completions", "muse_glimmer", 4, 3);
    req.ignore_eos = true;
    let job = backend.submit(ids, &req, &Dict::new()).expect("submit");
    for n in 0..=req.max_tokens {
        let event = job.next_event(1200.0).unwrap().expect("token or done");
        if n < req.max_tokens {
            assert_eq!(event.get("event").and_then(Value::as_str), Some("token"), "{event:?}");
        } else {
            assert_eq!(event.get("event").and_then(Value::as_str), Some("done"), "{event:?}");
            assert_eq!(int_of(event.get("cached_tokens")), Some(cached as i64));
            assert_eq!(int_of(event.get("prompt_tokens")), Some(ids.len() as i64));
        }
    }
    let record = job.turn();
    let chunks = record.get("prefill_chunks").and_then(Value::as_list).expect("pass history");
    let mut position = cached as i64;
    for chunk in chunks {
        let rows = int_of(chunk.as_list().unwrap().get(2)).expect("reported rows");
        assert!((1..=backend.prefill_rows.unwrap()).contains(&rows));
        position += rows;
    }
    assert_eq!(position, ids.len() as i64);
    if ids.len() == LONG {
        eprintln!("restored {cached}, completed {position} in {} commands", chunks.len());
    }
}

#[test]
#[ignore = "requires gfx1151, MUSE_PLUGIN, MUSE_CHECKPOINT and MUSE_DFLASH"]
fn warm_partial_hit_then_long_prefill() {
    let plugin = PathBuf::from(std::env::var_os("MUSE_PLUGIN").unwrap());
    let opts = BatchOptions {
        executable: plugin.to_str().unwrap().into(),
        checkpoint: std::env::var("MUSE_CHECKPOINT").unwrap(),
        engine_options: vec!["--dflash".into(), std::env::var("MUSE_DFLASH").unwrap()],
        context: 262_144,
        streams: 1,
        prefill: Some(0),
        conversation_cache_mib: 2048,
        lookup: 0,
        ..BatchOptions::default()
    };
    let backend = BatchedEngineBackend::start_with_link(opts, move |argv, _, shared| {
        Ok(PluginServeLineLink::start(&plugin, Some("muse_glimmer"), argv, shared)?)
    })
    .unwrap();
    let mut ids: Vec<i64> = (0..=SHARED as i64).map(|i| i + 100).collect();
    for i in 0..512 {
        // The last token differs on every turn, including the long one. Keep the restore off the pass grid.
        ids[SHARED] = 1000 + i;
        turn(&backend, &ids, if i == 0 { 0 } else { SHARED });
        if (i + 1) % 64 == 0 {
            eprintln!("completed {} warm turns", i + 1);
        }
    }
    ids.truncate(SHARED);
    ids.extend((SHARED..LONG).map(|i| 2000 + (i % 4093) as i64));
    turn(&backend, &ids, SHARED);
    turn(&backend, &[51, 52, 53], 0);
    backend.close().unwrap();
    assert_eq!(backend.link.poll(), Some(0));
}

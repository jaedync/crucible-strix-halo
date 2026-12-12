use super::e1_common::{fakes::*, j, opts, validate};
use super::engine::Engine;
use super::{body, tokenizer, Quiet, ALLOCS};
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_server::conn::Conn;
use crucible_server::error::Res;
use crucible_server::response::CompletionResponse;
use crucible_server::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
use crucible_server::sched::batch::Batch;
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::link::{parse_event_line, EngineLink};
use crucible_server::service::{Service, ServiceOptions};
use crucible_server::traits::Tokenizer;
use crucible_server::wire::Wire;
use crucible_server::Value;
use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Discard;
impl Conn for Discard {
    fn send_response(&mut self, _: u16) {}
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Res<()> {
        black_box(data);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        unreachable!()
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, _: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

fn thread_cpu() -> u64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes to the live timespec, without retaining a pointer.
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

fn measure(name: &str, n: usize, mut f: impl FnMut()) {
    f();
    let before = ALLOCS.get();
    let cpu = thread_cpu();
    let start = Instant::now();
    for _ in 0..n {
        f();
    }
    let ns = start.elapsed().as_nanos() as f64 / n as f64;
    let alloc = (ALLOCS.get() - before) as f64 / n as f64;
    let cpu_ns = (thread_cpu() - cpu) as f64 / n as f64;
    println!("MICRO {name} ns={ns:.2} alloc={alloc:.3} cpu_ns={cpu_ns:.2}");
}

#[test]
fn warm_text_frames_allocate_nothing() {
    let (service, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), ServiceOptions::default());
    let request = validate(&body(1, 128), "chat", &opts("crucible")).unwrap();
    let mut out = CompletionResponse::new(&service, &request, &[], None).unwrap();
    let mut wire = Wire {
        conn: Box::new(Discard),
        response_started: false,
        close_connection: false,
        last_write: 0.,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(Quiet),
        canary: false,
    };
    out.reasoning(&mut wire, "\"é\n", Some(123)).unwrap();
    let before = ALLOCS.get();
    for token in 1..100 {
        out.content(&mut wire, "\"é\n", Some(token)).unwrap();
    }
    assert_eq!(ALLOCS.get() - before, 0);
}

#[test]
fn byte_stream_matches_complete_decodes_and_avoids_prefix_redecodes() {
    use proptest::prelude::*;
    let tok = tokenizer();
    let mut runner = proptest::test_runner::TestRunner::default();
    let id = prop::sample::select(vec![0i64, 1, 2, 3, 4, 5, 248058, 248069, 999]);
    runner
        .run(&prop::collection::vec(id, 1..64), |ids| {
            let stream = tok.stream().unwrap();
            let mut sent = String::new();
            for (i, &token) in ids.iter().enumerate() {
                let all = tok.decode(&ids[..=i]).unwrap();
                let delta = tok.step(&stream, token).unwrap();
                if all.ends_with('\u{fffd}') {
                    prop_assert!(delta.is_empty());
                } else {
                    sent.push_str(&delta);
                    prop_assert_eq!(&sent, &all);
                }
            }
            Ok(())
        })
        .unwrap();
    let stream = tok.stream().unwrap();
    let before = ALLOCS.get();
    for _ in 0..100 {
        assert!(tok.step(&stream, 4).unwrap().is_empty());
        assert_eq!(tok.step(&stream, 5).unwrap(), "é");
    }
    assert!(ALLOCS.get() - before <= 600);
}

fn shared() -> Arc<Shared> {
    let config = EngineConfig { context: 2_000_000, engine_line_bytes: Some(16 << 20), ..EngineConfig::default() };
    Arc::new(Shared::new(config, Arc::new(SystemClock), Arc::new(Quiet)))
}

#[test]
#[ignore = "host codec timing"]
fn codecs() {
    let tokenizer = Arc::new(tokenizer());
    let service = Service::new(
        Arc::new(FakeBackend::new(Value::Int(32768))),
        tokenizer.clone(),
        ServiceOptions::default(),
        None,
        None,
        Arc::new(Quiet),
    );
    let mut request = validate(&body(512, 16384), "chat", &opts("crucible")).unwrap();
    let mut wire = Wire {
        conn: Box::new(Discard),
        response_started: false,
        close_connection: false,
        last_write: 0.,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(Quiet),
        canary: false,
    };
    let mut out = CompletionResponse::new(&service, &request, &[], None).unwrap();
    measure("sse", 50000, || out.content(&mut wire, black_box(" a\n\"é"), Some(23)).unwrap());
    measure("token", 12000, || out.token(&mut wire, &service, 0, Value::Null).unwrap());
    request.enable_thinking = true;
    let mut out = CompletionResponse::new(&service, &request, &[], None).unwrap();
    measure("thinking", 12000, || out.token(&mut wire, &service, 1, Value::Null).unwrap());
    let stream = tokenizer.stream().unwrap();
    measure("utf8_pair", 20000, || {
        assert!(tokenizer.step(&stream, 4).unwrap().is_empty());
        assert_eq!(tokenizer.step(&stream, 5).unwrap(), "é");
    });
    measure("encode_prefix", 150, || {
        let ids = tokenizer.encode(&request).unwrap();
        black_box(tokenizer.cache_prefix_tokens(&request, &ids).unwrap());
        black_box(tokenizer.shared_prefix_tokens(&request, &ids).unwrap());
    });
    measure("event_json", 50000, || {
        black_box(
            parse_event_line(black_box(br#"{"event":"token","request_id":16,"slot_generation":75,"id":513}"#)).unwrap(),
        );
    });
    let mut constrained = request.clone();
    constrained.constraint = Some(j(r#"{"kind":"json_schema","spec":"{}"}"#));
    let state = shared();
    state.config_mut().constraint_ready = true;
    let ids = vec![321; 1024];
    measure("constrained_1024", 1000, || {
        black_box(build_job(&state, &ids, &constrained, &SubmitOptions::new()).unwrap());
    });
    let policy = ToolRequest {
        tools: vec![j(
            r#"{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}"#,
        )],
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    };
    measure("tool_call", 1000, || {
        let mut parser = ToolOutput::new(Flavor::Checkpoint, policy.clone(), true, false).unwrap();
        for part in [
            "<tool_call>\n",
            "<function=read>\n",
            "<parameter=path>\n",
            "file",
            ".py",
            "\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ] {
            black_box(parser.feed(part).unwrap());
            black_box(parser.take_deltas());
        }
        assert_eq!(parser.finish("stop").unwrap().2, "tool_calls");
    });
}

#[test]
#[ignore = "long context timing"]
fn admission() {
    let request = validate(&body(2, 64), "chat", &opts("crucible")).unwrap();
    let shared = shared();
    for size in [1024, 262144, 1000000] {
        let ids: Vec<_> = (0..size).map(|i| (i * 73) % 248000).collect();
        let mut other = ids.clone();
        *other.last_mut().unwrap() = -1;
        measure(&format!("prefix_{size}"), 32_000_000 / ids.len(), || {
            assert_eq!(crucible_server::tool_tail::shared(black_box(&ids), black_box(&other)), ids.len() - 1);
        });
        measure(&format!("build_{size}"), 4_000_000 / ids.len(), || {
            black_box(build_job(&shared, &ids, &request, &SubmitOptions::new()).unwrap());
        });
    }
}

#[test]
#[ignore = "scheduler timing"]
fn schedule() {
    let request = validate(&body(2, 16384), "chat", &opts("crucible")).unwrap();
    for c in [1, 12, 16] {
        let shared = shared();
        let engine = Arc::new(Engine::new(Duration::ZERO));
        engine.recv(0.).unwrap();
        let mut batch = Batch::new(shared.clone(), engine);
        batch.streams = 16;
        batch.free_contexts = vec![32768; c];
        for i in 0..c {
            let job = build_job(&shared, &[1, 2], &request, &SubmitOptions::new()).unwrap();
            batch.open(&job, 32768).unwrap();
            batch.prefill((i + 1) as u64).unwrap();
            job.events.get_nowait().unwrap();
        }
        let job = batch.active[&1].job.clone();
        measure(&format!("stamp_{c}"), 10000, || {
            black_box(shared.stamp(&job, Value::Dict(crucible_server::dict! {"event"=>"token", "id"=>12i64})));
        });
        measure(&format!("step_{c}"), 10000 / c, || {
            assert!(batch.work_once().unwrap());
            for entry in batch.active.values() {
                black_box(entry.job.events.get_nowait().unwrap());
            }
        });
    }
}

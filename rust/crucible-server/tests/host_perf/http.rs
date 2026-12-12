use super::engine::{Engine, STREAMS};
use super::{body, tokenizer, Quiet};
use crucible_server::listener::Server;
use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crucible_server::service::{Service, ServiceOptions};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{atomic::Ordering, Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

fn stream(addr: SocketAddr, barrier: &Barrier, tokens: usize, cancel: bool) -> (Instant, Vec<Instant>) {
    let body = body(512, tokens);
    let request = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    let mut arrivals = Vec::with_capacity(tokens);
    barrier.wait();
    let start = Instant::now();
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    socket.write_all(request.as_bytes()).unwrap();
    let mut input = BufReader::new(socket);
    let mut line = String::with_capacity(512);
    input.read_line(&mut line).unwrap();
    if !line.contains(" 200 ") {
        use std::io::Read;
        input.read_to_string(&mut line).unwrap();
        panic!("{line}");
    }
    let mut done = false;
    let mut length = false;
    loop {
        line.clear();
        if input.read_line(&mut line).unwrap() == 0 {
            break;
        }
        if line.contains(r#""token_id":"#) {
            let now = Instant::now();
            assert!(!done && !length);
            let (text, id) = if arrivals.len().is_multiple_of(2) {
                (r#""content": "a""#, "\"token_id\": 0")
            } else {
                (r#""content": "b""#, "\"token_id\": 1")
            };
            assert!(line.contains(text) && line.contains(id), "{line}");
            arrivals.push(now);
            if cancel {
                return (start, arrivals);
            }
        } else if line.contains(r#""finish_reason": "length""#) {
            assert!(!length);
            length = true;
        } else if line == "data: [DONE]\n" {
            assert!(length && !done);
            done = true;
        }
    }
    assert!(done);
    assert_eq!(arrivals.len(), tokens);
    (start, arrivals)
}

fn percentiles(times: &mut [Duration]) -> [u128; 3] {
    times.sort_unstable();
    [50, 95, 99].map(|p| times[(p * times.len()).div_ceil(100) - 1].as_nanos())
}

fn waves(addr: SocketAddr, c: usize, paced: bool) {
    let (waves, n) = if paced { (4, 48) } else { (20, 192) };
    let (mut first, mut between) = (vec![], vec![]);
    let mut elapsed = Duration::ZERO;
    let mut decode = Duration::ZERO;
    for i in 0..=waves {
        let barrier = Barrier::new(c);
        let results: Vec<_> = thread::scope(|scope| {
            let jobs: Vec<_> = (0..c).map(|_| scope.spawn(|| stream(addr, &barrier, n, false))).collect();
            jobs.into_iter().map(|job| job.join().unwrap()).collect()
        });
        if i == 0 {
            continue;
        }
        let last = results.iter().map(|(_, t)| t[n - 1]).max().unwrap();
        elapsed += last - results.iter().map(|(s, _)| *s).min().unwrap();
        decode += last - results.iter().map(|(_, t)| t[0]).min().unwrap();
        for (start, t) in results {
            first.push(t[0] - start);
            between.extend(t.windows(2).map(|w| w[1] - w[0]));
        }
    }
    let rate = (waves * c * n) as f64 / elapsed.as_secs_f64();
    let decode_rate = (waves * c * (n - 1)) as f64 / decode.as_secs_f64();
    println!(
        "HTTP paced={paced} c={c} samples={} ttft_ns={:?} gap_ns={:?} tok_s={rate:.1} decode_s={decode_rate:.1}",
        first.len(),
        percentiles(&mut first),
        percentiles(&mut between)
    );
}

#[allow(clippy::result_large_err)] // start_with_link requires the scheduler's unboxed error.
fn with_server(step: Duration, f: impl FnOnce(SocketAddr) + std::panic::UnwindSafe) {
    let options = BatchOptions { streams: STREAMS, sink: Some(Arc::new(Quiet)), ..BatchOptions::default() };
    let backend =
        BatchedEngineBackend::start_with_link(options, move |_, _, _| Ok(Arc::new(Engine::new(step)))).unwrap();
    let service =
        Service::new(backend.clone(), Arc::new(tokenizer()), ServiceOptions::default(), None, None, Arc::new(Quiet));
    let server = Server::new(Arc::new(service));
    let socket = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = socket.local_addr().unwrap();
    thread::scope(|scope| {
        scope.spawn(|| server.serve(socket));
        let result = std::panic::catch_unwind(|| f(addr));
        server.stop.store(true, Ordering::SeqCst);
        backend.close().unwrap();
        result.unwrap();
        assert!(backend.fatal_text().is_none());
        assert_eq!(backend.pending_tokens(), 0);
    });
}

#[test]
fn client_disconnects_do_not_terminate_other_streams_or_occupy_the_next_wave() {
    with_server(Duration::ZERO, |addr| {
        for mixed in [true, false] {
            let barrier = Barrier::new(16);
            thread::scope(|scope| {
                for i in 0..16 {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        stream(addr, barrier, 128, mixed && i % 2 == 0);
                    });
                }
            });
        }
    });
}

fn run(step: Duration) {
    with_server(step, |addr| {
        for c in [1, 12, 16] {
            println!("WAVE c={c} paced={}", !step.is_zero());
            waves(addr, c, !step.is_zero());
        }
    });
}

#[test]
#[ignore = "local HTTP timing"]
fn http_sse() {
    run(Duration::ZERO);
    run(Duration::from_millis(4));
}

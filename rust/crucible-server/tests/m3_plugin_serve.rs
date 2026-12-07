//! M3a end-to-end tests for the unified `crucible` binary and `PluginServeLineLink` (`dlopen` `libcrucible_fake.so`).
#![allow(clippy::result_large_err)]
use crucible_chat::{Dict, Value};
use crucible_server::cli::plugin_link::PluginServeLineLink;
use crucible_server::listener::Server;
use crucible_server::request::Request;
use crucible_server::sched::backend::{os_environ, Shared};
use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crucible_server::sched::lines::CaptureSink;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, JobRef, StreamState, Tokenizer};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn find_fake_plugin_so() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let build_dir = exe
        .ancestors()
        .find_map(|p| {
            if p.file_name().and_then(|n| n.to_str()) == Some("build") && p.is_dir() {
                Some(p.to_path_buf())
            } else if p.join("build").is_dir() {
                Some(p.join("build"))
            } else {
                None
            }
        })
        .expect("locate target build dir");
    let mut found: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&build_dir).expect("read target/debug/build").flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("crucible-ffi") {
            let direct = p.join("out/libcrucible_fake.so");
            if direct.is_file() {
                found.push(direct);
            }
            if let Ok(sub) = std::fs::read_dir(&p) {
                for s in sub.flatten() {
                    let nested = s.path().join("out/libcrucible_fake.so");
                    if nested.is_file() {
                        found.push(nested);
                    }
                }
            }
        }
    }
    found
        .into_iter()
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .unwrap_or_else(|| panic!("libcrucible_fake.so not found under {}", build_dir.display()))
}

struct NullLog;
impl Log for NullLog {
    fn emit(&self, _line: &str) {}
    fn stderr(&self, _text: &str) {}
}

struct SimpleTokenizer;
impl Tokenizer for SimpleTokenizer {
    fn has(&self, _name: &str) -> bool {
        false
    }
    fn flag(&self, _name: &str) -> bool {
        false
    }
    fn encode(&self, _request: &Request) -> crucible_server::error::Res<Vec<i64>> {
        Ok(vec![1, 2, 3])
    }
    fn encode_images(&self, request: &Request) -> crucible_server::error::Res<(Vec<i64>, Vec<i64>)> {
        Ok((self.encode(request)?, vec![]))
    }
    fn render_chat(&self, _request: &Request) -> crucible_server::error::Res<String> {
        Ok(String::new())
    }
    fn stream(&self) -> crucible_server::error::Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _stream: &StreamState, token: i64) -> crucible_server::error::Res<String> {
        Ok(format!("t{token} "))
    }
    fn decode(&self, ids: &[i64]) -> crucible_server::error::Res<String> {
        Ok(ids.iter().map(|t| format!("t{t} ")).collect())
    }
}

struct BackendArc(Arc<BatchedEngineBackend>);
impl Backend for BackendArc {
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> crucible_server::error::Res<JobRef> {
        self.0.submit(ids, request, options)
    }
    fn has_continue_job(&self) -> bool {
        self.0.has_continue_job()
    }
    fn continue_job(
        &self,
        first: &JobRef,
        ids: &[i64],
        request: &Request,
        options: &Dict,
    ) -> crucible_server::error::Res<JobRef> {
        self.0.continue_job(first, ids, request, options)
    }
    fn context(&self) -> Value {
        self.0.context()
    }
    fn session_counts(&self) -> Option<Value> {
        self.0.session_counts()
    }
    fn fatal(&self) -> Value {
        self.0.fatal()
    }
    fn model_vocab(&self) -> crucible_server::error::Res<i64> {
        self.0.model_vocab()
    }
    fn model_info_vocab(&self) -> i64 {
        self.0.model_info_vocab()
    }
}

fn http_req(port: u16, raw: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(15))).expect("timeout");
    stream.write_all(raw.as_bytes()).expect("write");
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    let status =
        buf.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
    (status, buf)
}

#[test]
fn plugin_serve_line_link_serves_http_completions_and_health() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fake_so = find_fake_plugin_so();
    let script = repo_root().join("server/tests/fake_batch_engine.py");
    let py = std::env::var("CRUCIBLE_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
    let saved = std::env::var("FAKE_SERVE_COMMAND").ok();
    std::env::set_var("FAKE_SERVE_COMMAND", format!("{py} {}", script.display()));

    let mut opts = BatchOptions {
        executable: fake_so.to_string_lossy().into_owned(),
        checkpoint: "unused".into(),
        context: 128,
        streams: 2,
        sink: Some(Arc::new(CaptureSink::default())),
        environ: Some(os_environ()),
        ..BatchOptions::default()
    };
    opts.lookup = 0;
    let fake_so_start = fake_so.clone();
    let backend = BatchedEngineBackend::start_with_link(opts, move |argv, _env, shared: Arc<Shared>| {
        Ok(PluginServeLineLink::start(&fake_so_start, Some("qwen4"), argv, shared)?)
    })
    .expect("start BatchedEngineBackend over PluginServeLineLink");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    let svc = Arc::new(Service::new(
        Arc::new(BackendArc(backend.clone())),
        Arc::new(SimpleTokenizer),
        ServiceOptions { model: "crucible".into(), ..ServiceOptions::default() },
        None,
        None,
        Arc::new(NullLog),
    ));
    let server = Server::new(svc);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));

    let (hs, hbody) =
        http_req(port, &format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"));
    assert_eq!(hs, 200, "health={hbody}");

    let body = r#"{"model":"crucible","prompt":"hi","max_tokens":3,"spec":0,"stream":false}"#;
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (cs, cbody) = http_req(port, &req);
    assert_eq!(cs, 200, "completion={cbody}");
    assert!(cbody.contains("\"choices\""), "cbody={cbody}");

    server.stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    backend.close().expect("close backend");
    thread.join().expect("join server");

    match saved {
        Some(v) => std::env::set_var("FAKE_SERVE_COMMAND", v),
        None => std::env::remove_var("FAKE_SERVE_COMMAND"),
    }
}

#[test]
fn unified_crucible_binary_reports_version_and_help() {
    let bin = env!("CARGO_BIN_EXE_crucible");
    let out = Command::new(bin)
        .arg("--version")
        .env("CRUCIBLE_ROOT", "/nonexistent-crucible-root")
        .output()
        .expect("run crucible --version");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.starts_with("crucible ") && !text.contains("unknown"), "version={text:?}");

    let help = Command::new(bin).arg("--help").output().expect("run crucible --help");
    assert!(help.status.success());
    let htxt = String::from_utf8_lossy(&help.stdout);
    assert!(htxt.contains("serve CHECKPOINT") && htxt.contains("setup") && htxt.contains("pull"));

    let check = Command::new(bin).args(["setup", "--check"]).output().expect("run crucible setup --check");
    assert!(check.status.success(), "stderr={}", String::from_utf8_lossy(&check.stderr));
    let ctxt = String::from_utf8_lossy(&check.stdout);
    assert!(ctxt.contains("Host memory:") && ctxt.contains("Pinned fallback runtime: ROCm 10.1"), "out={ctxt}");

    let dir = std::env::temp_dir().join(format!("crucible-m3b-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pull = Command::new(bin)
        .args(["pull", "--offline", "org/nonexistent-m3b-model"])
        .env("HF_HUB_CACHE", &dir)
        .output()
        .expect("run crucible pull --offline");
    assert!(!pull.status.success());
    assert!(String::from_utf8_lossy(&pull.stderr).contains("--offline"));

    let q4 = dir.join("q4-exl3");
    std::fs::create_dir_all(&q4).unwrap();
    std::fs::write(q4.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(
        q4.join("model.safetensors.index.json"),
        r#"{"weight_map":{"mtp.fc_hidden.trellis":"s1.safetensors"}}"#,
    )
    .unwrap();
    let serve_off = Command::new(bin)
        .args(["serve", "--offline", q4.to_str().unwrap()])
        .output()
        .expect("run crucible serve --offline");
    assert!(!serve_off.status.success());
    let serr = String::from_utf8_lossy(&serve_off.stderr);
    assert!(serr.contains("--offline") && serr.contains("fetch-mtp"), "stderr={serr}");
    let _ = std::fs::remove_dir_all(&dir);
}

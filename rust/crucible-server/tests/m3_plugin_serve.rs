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

#[path = "common/fake_plugin.rs"]
mod fake_plugin;
use fake_plugin::find_fake_plugin_so;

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
    let script = repo_root().join("tests/fake_batch_engine.py");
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

mod e1_common;

#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with params.json and tekken.json"]
fn nemochonk_http_chat_matches_the_v15_tool_prompt_and_routes_real_ids() {
    use crucible_server::cli::native_tokenizer::NativeTokenizer;
    use e1_common::fakes::{FakeBackend, QueueJob, Submit};
    let root = PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    let tokenizer = Arc::new(NativeTokenizer::load(&root, "text").unwrap());
    // mistral-common 2.0.0rc1, from_openai. The fake model only supplies generated IDs.
    let expected = [
        1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 23563, 1588, 1418,
        8490, 1557, 29130, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 62551, 11686, 6, 36, 3745, 69242, 1322,
        7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 21424, 4,
    ];
    // Four ordinary byte tokens produce one Unicode scalar in a reasoning block.
    let generated = [34i64, 1240, 1159, 1144, 1172, 35, 21424, 9, 23563, 32, 3745, 1120, 1557, 1032, 1049, 1125, 2];
    let backend = Arc::new(FakeBackend::new(Value::Int(512)));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let options = ServiceOptions { model: "nano".into(), default_thinking: true, ..Default::default() };
    let service = Arc::new(Service::new(backend.clone(), tokenizer, options, None, None, Arc::new(NullLog)));
    let server = Server::new(service);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));
    let ask = |body: &str| {
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        http_req(port, &req)
    };
    for field in [
        r#""reasoning_effort":"turbo""#,
        r#""think_moe_top_k":0"#,
        r#""think_moe_top_k":33"#,
        r#""think_moe_alpha_norm":true"#,
    ] {
        let (status, _) = ask(&format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],{field}}}"#));
        assert_eq!(status, 400, "{field}");
    }
    assert!(backend.submissions.lock().unwrap().is_empty());
    for stream in [false, true] {
        let mut events: Vec<_> =
            generated.iter().map(|&id| Value::Dict(crucible_server::dict! {"event" => "token", "id" => id})).collect();
        events.push(Value::Dict(crucible_server::dict! {"event" => "done", "finish_reason" => "stop", "prompt_tokens" => expected.len(), "completion_tokens" => generated.len()}));
        *backend.submit.lock().unwrap() = Some(Submit::Job(QueueJob::new(events)));
        let body = r#"{"messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"max","tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object"}}}],"stream":false,"max_tokens":30,"spec":0}"#.replace("false", &stream.to_string());
        let (status, response) = ask(&body);
        assert_eq!(status, 200, "{response}");
        let submissions = backend.submissions.lock().unwrap();
        assert_eq!(submissions.last().unwrap().0, expected);
        if !stream {
            assert!(response.contains(r#""reasoning_tokens": 4"#), "{response}");
        }
        for needle in ["reasoning_content", r#"\ud83d\udc2c"#, "Hello", "tool_calls", "run", r#"{\"x\":1}"#] {
            assert!(response.contains(needle), "missing {needle}: {response}");
        }
        assert!(!response.contains("[THINK]") && !response.contains("[ARGS]"));
        assert_eq!(response.contains("[DONE]"), stream);
    }
    server.stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    thread.join().unwrap();
}

#[test]
fn offline_pull_checks_assets_before_reporting_a_snapshot() {
    let dir = std::env::temp_dir().join(format!("crucible-offline-assets-{}", std::process::id()));
    let commit = "b".repeat(40);
    let snap = dir.join("models--Qwen--Qwen4-35B-A3B/snapshots").join(&commit);
    std::fs::create_dir_all(&snap).unwrap();
    let config = r#"{"model_type":"qwen4_moe","hidden_size":2048}"#;
    std::fs::write(snap.join("config.json"), format!("{config:3831}")).unwrap();
    let pull = || {
        Command::new(env!("CARGO_BIN_EXE_crucible"))
            .args(["pull", "--offline", &format!("Qwen/Qwen4-35B-A3B@{commit}")])
            .env("HF_HUB_CACHE", &dir)
            .output()
            .unwrap()
    };
    let incomplete = pull();
    let error = String::from_utf8_lossy(&incomplete.stderr);
    assert_eq!(incomplete.status.code(), Some(1), "{error}");
    assert!(error.contains("--offline") && error.contains("weight") && error.contains("tokenizer"), "{error}");
    std::fs::write(snap.join("model.safetensors"), b"weights").unwrap();
    assert!(!pull().status.success());
    std::fs::create_dir(snap.join("tokenizer-compat")).unwrap();
    std::fs::write(snap.join("tokenizer-compat/tokenizer.json"), b"{}").unwrap();
    let complete = pull();
    assert!(complete.status.success(), "{}", String::from_utf8_lossy(&complete.stderr));
    assert_eq!(String::from_utf8_lossy(&complete.stdout).trim(), snap.to_str().unwrap());
    std::fs::remove_dir_all(dir).unwrap();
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
    assert!(
        htxt.contains("serve CHECKPOINT")
            && htxt.contains("models")
            && htxt.contains("list")
            && htxt.contains("setup")
            && htxt.contains("pull")
            && htxt.contains("update")
    );

    let models_json = Command::new(bin).args(["models", "--json"]).output().expect("run crucible models --json");
    assert!(models_json.status.success(), "stderr={}", String::from_utf8_lossy(&models_json.stderr));
    let mtxt = String::from_utf8_lossy(&models_json.stdout);
    assert!(mtxt.contains("\"alias\": \"qwen4\"") && mtxt.contains("\"alias\": \"deepseek\""), "out={mtxt}");

    let upd_help = Command::new(bin).args(["update", "--help"]).output().expect("run crucible update --help");
    assert!(upd_help.status.success());
    assert!(String::from_utf8_lossy(&upd_help.stdout).contains("--check"));

    let check = Command::new(bin).args(["setup", "--check"]).output().expect("run crucible setup --check");
    assert!(check.status.success(), "stderr={}", String::from_utf8_lossy(&check.stderr));
    let ctxt = String::from_utf8_lossy(&check.stdout);
    use crucible_server::cli::rocm_setup::{parse_pin, EMBEDDED_RUNTIME_PIN_JSON};
    let pin = parse_pin(EMBEDDED_RUNTIME_PIN_JSON).unwrap();
    let expected = format!("Pinned fallback runtime: ROCm {} (HIP {}, {} files)", pin.rocm, pin.hip, pin.members.len());
    assert!(ctxt.contains("Host memory:") && ctxt.contains(&expected), "out={ctxt}");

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

    // H7-R2: `crucible pull` resolves both short alias and `<org>/<repo>` even when matching folders exist in cwd.
    let cwd_trap = dir.join("cwd-trap");
    std::fs::create_dir_all(cwd_trap.join("qwen4")).unwrap();
    std::fs::create_dir_all(cwd_trap.join("ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw")).unwrap();
    for spec in ["qwen4", "ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw"] {
        let out = Command::new(bin)
            .args(["pull", "--offline", spec])
            .current_dir(&cwd_trap)
            .env("HF_HUB_CACHE", &dir)
            .output()
            .expect("run crucible pull in cwd with matching dir");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "expected offline cache miss (exit 1), got exit {:?}, stderr={stderr}", out.status.code());
        assert!(stderr.contains("--offline") && !stderr.contains("invalid model alias"), "stderr={stderr}");
    }

    // L-R2-1: `crucible setup --dry-run --model bad-alias` validates the alias even when no ROCm is installed.
    let bad_setup = Command::new(bin)
        .args(["setup", "--dry-run", "--model", "nonexistent-alias-xyz"])
        .env("HOME", &dir)
        .output()
        .expect("run crucible setup --dry-run --model");
    assert_eq!(bad_setup.status.code(), Some(2), "stderr={}", String::from_utf8_lossy(&bad_setup.stderr));

    let q4 = dir.join("q4-exl3");
    std::fs::create_dir_all(&q4).unwrap();
    std::fs::write(q4.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(
        q4.join("model.safetensors.index.json"),
        r#"{"weight_map":{"mtp.fc_hidden.trellis":"s1.safetensors"}}"#,
    )
    .unwrap();
    let fetch_off = Command::new(bin)
        .args(["fetch-mtp", "--offline", "--revision", "1207", q4.to_str().unwrap()])
        .output()
        .expect("run crucible fetch-mtp --offline");
    assert!(!fetch_off.status.success());
    let ferr = String::from_utf8_lossy(&fetch_off.stderr);
    assert!(ferr.contains("--offline"), "stderr={ferr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn serve_fails_fast_on_invalid_temp_env_and_setup_warns() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let bin = env!("CARGO_BIN_EXE_crucible");
    let srv_bin = env!("CARGO_BIN_EXE_crucible-server");

    let bad_serve = Command::new(bin)
        .args(["serve", "/nonexistent-ckpt"])
        .env("TEMP", "1.0")
        .env_remove("TMP")
        .env_remove("TMPDIR")
        .output()
        .expect("run crucible serve with TEMP=1.0");
    assert_eq!(bad_serve.status.code(), Some(2));
    let serr = String::from_utf8_lossy(&bad_serve.stderr);
    assert!(serr.contains("TEMP=\"1.0\""), "stderr={serr}");
    assert!(serr.contains("hipStreamCreateWithFlags"), "stderr={serr}");
    assert!(serr.contains("unset TEMP"), "stderr={serr}");

    // Direct crucible-server must also exit 2 (not panic with 101) on non-UTF-8 TEMP bytes (H2 regression).
    let non_utf8_srv = Command::new(srv_bin)
        .args(["serve", "/nonexistent-ckpt"])
        .env("TEMP", OsStr::from_bytes(b"\xff"))
        .env_remove("TMP")
        .env_remove("TMPDIR")
        .output()
        .expect("run crucible-server with non-UTF-8 TEMP");
    assert_eq!(non_utf8_srv.status.code(), Some(2), "stderr={}", String::from_utf8_lossy(&non_utf8_srv.stderr));
    let nerr = String::from_utf8_lossy(&non_utf8_srv.stderr);
    assert!(nerr.contains("TEMP=") && nerr.contains("unset TEMP"), "stderr={nerr}");

    // Full and abbreviated --help / --version flags still succeed with invalid TEMP (M1 regression).
    for flag in ["--help", "--hel", "--version", "--ver"] {
        let out = Command::new(bin)
            .args(["serve", flag])
            .env("TEMP", "1.0")
            .env_remove("TMP")
            .env_remove("TMPDIR")
            .output()
            .expect("run crucible serve help/version with TEMP=1.0");
        assert!(out.status.success(), "flag={flag} stderr={}", String::from_utf8_lossy(&out.stderr));
    }

    let setup_warn = Command::new(bin)
        .args(["setup", "--check"])
        .env("TEMP", "1.0")
        .env_remove("TMP")
        .env_remove("TMPDIR")
        .output()
        .expect("run crucible setup --check with TEMP=1.0");
    assert!(setup_warn.status.success());
    let werr = String::from_utf8_lossy(&setup_warn.stderr);
    assert!(werr.contains("warning:") && werr.contains("TEMP=\"1.0\""), "stderr={werr}");

    let dir = std::env::temp_dir().join(format!("crucible-temp-env-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _guard = Cleanup(dir.clone());
    let file = dir.join("plain_file");
    std::fs::write(&file, b"x").unwrap();
    let file_serve = Command::new(bin)
        .args(["serve", "/nonexistent-ckpt"])
        .env_remove("TEMP")
        .env_remove("TMPDIR")
        .env("TMP", &file)
        .output()
        .expect("run crucible serve with file TMP");
    assert_eq!(file_serve.status.code(), Some(2));
    let ferr = String::from_utf8_lossy(&file_serve.stderr);
    assert!(ferr.contains("TMP=") && ferr.contains("not a directory") && ferr.contains("unset TMP"), "stderr={ferr}");
}

//! Issue #43 tests: default served `--model-id` derives from detected `--model-name`,
//! explicit `--model-id` overrides cleanly, and `"crucible"` remains accepted for
//! backwards compatibility when `--model-id` is omitted.
#![allow(clippy::result_large_err)]
use crucible_chat::{pyjson, Dict, Value};
use crucible_server::cli::defaults::PyDefaults;
use crucible_server::cli::ip::Ip;
use crucible_server::cli::memory_fit::{Holder, MemoryFit};
use crucible_server::cli::run;
use crucible_server::cli::sd_notify::{Fatal, Fault, LogFn, WatchTarget};
use crucible_server::cli::startup::{Call, Flow, Startup, Stream, A, R};
use crucible_server::error::Res;
use crucible_server::listener::Server;
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobRef, SamplingLimits, StreamState, Tokenizer};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[path = "default_model_id/sampling.rs"]
mod sampling;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(label: &str) -> PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("crucible-issue43-{}-{label}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct DummyWatch;
impl WatchTarget for DummyWatch {
    fn fatal(&self) -> Result<Fatal, Fault> {
        Ok(Fatal::default())
    }
    fn ping_op(&self) -> Result<bool, Fault> {
        Ok(true)
    }
    fn awaiting(&self) -> Result<bool, Fault> {
        Ok(false)
    }
    fn process_state(&self) -> Result<Option<String>, Fault> {
        Ok(Some("S".into()))
    }
    fn last_event_at(&self) -> Result<f64, Fault> {
        Ok(0.0)
    }
    fn session_counts(&self) -> Result<(String, String), Fault> {
        Ok(("0".into(), "1".into()))
    }
    fn exit_code(&self, _wait: f64) -> Option<i64> {
        None
    }
    fn server_port(&self) -> Option<String> {
        Some("8790".into())
    }
    fn http_alive_at(&self) -> Result<Option<f64>, Fault> {
        Ok(None)
    }
    fn shutdown(&self) -> Result<(), Fault> {
        Ok(())
    }
}

struct RecordingStartup {
    argv: Vec<String>,
    root: PathBuf,
    stderr: String,
    defaults: PyDefaults,
    service_call: Option<Call<u64>>,
    next_obj: u64,
}

impl RecordingStartup {
    fn new(argv: Vec<String>, root: PathBuf) -> Self {
        Self { argv, root, stderr: String::new(), defaults: PyDefaults::default(), service_call: None, next_obj: 1 }
    }
    fn alloc(&mut self) -> u64 {
        let id = self.next_obj;
        self.next_obj += 1;
        id
    }
    fn service_model_id(&self) -> Option<String> {
        match self.service_call.as_ref()?.args.get(2) {
            Some(A::V(Value::Str(s))) => Some(s.clone()),
            _ => None,
        }
    }
    fn service_model_name(&self) -> Option<String> {
        match self.service_call.as_ref()?.get("model_name") {
            Some(A::V(Value::Str(s))) => Some(s.clone()),
            _ => None,
        }
    }
    fn service_model_aliases(&self) -> Vec<String> {
        match self.service_call.as_ref().and_then(|c| c.get("model_aliases")) {
            Some(A::Tuple(items)) => items
                .iter()
                .filter_map(|a| match a {
                    A::V(Value::Str(s)) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            _ => vec![],
        }
    }
}

impl Startup for RecordingStartup {
    type Obj = u64;
    fn argv(&self) -> Vec<String> {
        self.argv.clone()
    }
    fn prog(&self) -> String {
        "crucible-server".into()
    }
    fn columns(&self) -> usize {
        80
    }
    fn pid(&self) -> i64 {
        1234
    }
    fn cwd(&self) -> PathBuf {
        self.root.clone()
    }
    fn uid(&self) -> u32 {
        1000
    }
    fn root(&self) -> PathBuf {
        self.root.clone()
    }
    fn env(&self, _name: &str) -> Option<String> {
        None
    }
    fn env_pop(&mut self, _name: &str) -> Option<String> {
        None
    }
    fn env_set(&mut self, _name: &str, _value: &str) {}
    fn write(&mut self, stream: Stream, text: &str) {
        if stream == Stream::Stderr {
            self.stderr.push_str(text);
        }
    }
    fn log(&self) -> LogFn {
        Arc::new(|_| {})
    }
    fn container_markers(&mut self) -> Vec<String> {
        vec![]
    }
    fn tower_fault(&mut self, _checkpoint: &str) -> R<Option<String>> {
        Ok(None)
    }
    fn set_log_engine_text(&mut self, _on: bool) -> R<()> {
        Ok(())
    }
    fn install_stop(&mut self) -> R<u64> {
        Ok(self.alloc())
    }
    fn restore_stop(&mut self, _old: &u64) -> R<()> {
        Ok(())
    }
    fn draft_capture(&mut self, _call: Call<u64>) -> R<u64> {
        Ok(self.alloc())
    }
    fn capture_mode(&mut self, _capture: &u64) -> R<String> {
        Ok("counts".into())
    }
    fn tokenizer(&mut self, _call: Call<u64>) -> R<u64> {
        Ok(self.alloc())
    }
    fn serial_backend(&mut self, _call: Call<u64>) -> R<u64> {
        Ok(self.alloc())
    }
    fn batched_backend(&mut self, _call: Call<u64>) -> R<u64> {
        Ok(self.alloc())
    }
    fn set_attr(&mut self, _obj: &u64, _name: &str, _value: Value) -> R<()> {
        Ok(())
    }
    fn vision_settings(&mut self, _call: Call<u64>, _family: &str) -> R<u64> {
        Ok(self.alloc())
    }
    fn server_defaults(&mut self, defaults: &PyDefaults) -> R<u64> {
        self.defaults = defaults.clone();
        Ok(self.alloc())
    }
    fn key_gate(&mut self, _digest: [u8; 32]) -> R<u64> {
        Ok(self.alloc())
    }
    fn service(&mut self, call: Call<u64>) -> R<u64> {
        self.service_call = Some(call);
        Ok(self.alloc())
    }
    fn handler_for(&mut self, _service: &u64) -> R<u64> {
        Ok(self.alloc())
    }
    fn bind_server(&mut self, _host: Ip, _port: i64, _handler: &u64) -> R<u64> {
        Ok(self.alloc())
    }
    fn backend_vocab(&mut self, _backend: &u64) -> R<i64> {
        Ok(180_000)
    }
    fn backend_output_sampling_ready(&mut self, _backend: &u64) -> R<bool> {
        Ok(true)
    }
    fn backend_fit(&mut self, _backend: &u64) -> R<Option<MemoryFit>> {
        Ok(None)
    }
    fn memory_holders_now(&mut self, _backend: &u64) -> R<Option<Vec<Holder>>> {
        Ok(None)
    }
    fn session_facts(&mut self, _backend: &u64) -> R<(Option<i64>, Option<i64>)> {
        Ok((Some(1), Some(262144)))
    }
    fn update_check(&mut self, _version: &str, _label: &str, _disabled: bool) -> R<()> {
        Ok(())
    }
    fn watch_target(&mut self, _backend: &u64, _server: &u64) -> Arc<dyn WatchTarget> {
        Arc::new(DummyWatch)
    }
    fn advertised_models(&mut self, _service: &u64) -> R<Vec<String>> {
        let id = self.service_model_id().unwrap_or_default();
        Ok(vec![id.clone(), format!("{id}-prime"), format!("{id}-ablit"), format!("{id}-prime-ablit")])
    }
    fn serve_forever(&mut self, _server: &u64) -> R<()> {
        Ok(())
    }
    fn server_close(&mut self, _server: &u64) -> R<()> {
        Ok(())
    }
    fn close(&mut self, _obj: &u64) -> R<()> {
        Ok(())
    }
}

fn run_startup(ckpt: &Path, extra_args: &[&str]) -> (Flow, RecordingStartup) {
    let mut argv = vec!["crucible-server".to_string(), ckpt.to_string_lossy().into_owned()];
    argv.extend(extra_args.iter().map(|s| s.to_string()));
    let mut s = RecordingStartup::new(argv, ckpt.parent().unwrap().to_path_buf());
    let flow = run::main(&mut s);
    (flow, s)
}

#[test]
fn default_model_id_tracks_detected_model_name_across_families() {
    struct FamilyCase {
        tag: &'static str,
        cfg: Option<&'static str>,
        want_id: &'static str,
        want_name: &'static str,
        want_aliases: &'static [&'static str],
    }
    let cases = [
        FamilyCase {
            tag: "flashnext",
            cfg: Some(r#"{"model_type":"qwen4_exp","hidden_size":2560}"#),
            want_id: "qwen3.8-flash-next",
            want_name: "qwen3.8-flash-next",
            want_aliases: &["crucible", "flash-next"],
        },
        FamilyCase {
            tag: "qwen4-moe",
            cfg: Some(r#"{"model_type":"qwen4_moe","hidden_size":2048}"#),
            want_id: "qwen4-35b-a3b",
            want_name: "qwen4-35b-a3b",
            want_aliases: &["crucible", "qwen4"],
        },
        FamilyCase {
            tag: "qwen4-dense",
            cfg: Some(
                r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":4,"intermediate_size":12288,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"max_position_embeddings":524288}}"#,
            ),
            want_id: "qwen4-27b",
            want_name: "qwen4-27b",
            want_aliases: &["crucible"],
        },
        FamilyCase {
            tag: "glm5next",
            cfg: Some(r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text"}}"#),
            want_id: "glm-5.3-flash",
            want_name: "glm-5.3-flash",
            want_aliases: &["crucible", "glm5"],
        },
        FamilyCase {
            tag: "inkling2",
            cfg: Some(r#"{"model_type":"inkling2_loop","text_config":{"model_type":"inkling2_loop_text"}}"#),
            want_id: "inkling2-mini",
            want_name: "inkling2-mini",
            want_aliases: &["crucible", "inkling2"],
        },
        FamilyCase {
            tag: "deepseekv41",
            cfg: Some(r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#),
            want_id: "deepseek-v4.1-flash",
            want_name: "deepseek-v4.1-flash",
            want_aliases: &["crucible", "deepseek"],
        },
        FamilyCase {
            tag: "hy4",
            cfg: Some(r#"{"model_type":"hy_v4_flash","vocab_size":120832}"#),
            want_id: "hy4-flash",
            want_name: "hy4-flash",
            want_aliases: &["crucible"],
        },
        FamilyCase { tag: "unknown", cfg: None, want_id: "crucible", want_name: "", want_aliases: &[] },
    ];

    for c in cases {
        let dir = scratch_dir(c.tag);
        if let Some(json) = c.cfg {
            fs::write(dir.join("config.json"), json).unwrap();
        }
        let (flow, rec) = run_startup(&dir, &["--no-update-check"]);
        assert_eq!(flow, Flow::Return(0), "{}: stderr={}", c.tag, rec.stderr);
        assert_eq!(rec.service_model_id().as_deref(), Some(c.want_id), "{}: wrong model_id", c.tag);
        assert_eq!(rec.service_model_name().as_deref(), Some(c.want_name), "{}: wrong model_name", c.tag);
        let want_vec: Vec<String> = c.want_aliases.iter().map(|s| s.to_string()).collect();
        assert_eq!(rec.service_model_aliases(), want_vec, "{}: wrong model_aliases", c.tag);
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn explicit_model_id_and_model_name_overrides() {
    let dir = scratch_dir("overrides");
    fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();

    // Explicit --model-id overrides detected model_name and disables the implicit "crucible" alias.
    let (flow, rec) = run_startup(&dir, &["--model-id", "my-custom-id", "--no-update-check"]);
    assert_eq!(flow, Flow::Return(0), "stderr={}", rec.stderr);
    assert_eq!(rec.service_model_id().as_deref(), Some("my-custom-id"));
    assert_eq!(rec.service_model_name().as_deref(), Some("qwen4-35b-a3b"));
    assert!(rec.service_model_aliases().is_empty());

    // Explicit --model-id crucible stays "crucible" even when Qwen4 is detected.
    let (flow, rec) = run_startup(&dir, &["--model-id", "crucible", "--no-update-check"]);
    assert_eq!(flow, Flow::Return(0), "stderr={}", rec.stderr);
    assert_eq!(rec.service_model_id().as_deref(), Some("crucible"));
    assert_eq!(rec.service_model_name().as_deref(), Some("qwen4-35b-a3b"));
    assert!(rec.service_model_aliases().is_empty());

    // Explicit --model-name without --model-id drives the default model_id and keeps "crucible" alias.
    let (flow, rec) = run_startup(&dir, &["--model-name", "my-family", "--no-update-check"]);
    assert_eq!(flow, Flow::Return(0), "stderr={}", rec.stderr);
    assert_eq!(rec.service_model_id().as_deref(), Some("my-family"));
    assert_eq!(rec.service_model_name().as_deref(), Some("my-family"));
    assert_eq!(rec.service_model_aliases(), vec!["crucible".to_string(), "qwen4".into()]);

    // A display name of another family does not add the alias of that family.
    let (flow, rec) = run_startup(&dir, &["--model-name", "nemochonk", "--no-update-check"]);
    assert_eq!(flow, Flow::Return(0), "stderr={}", rec.stderr);
    assert_eq!(rec.service_model_aliases(), vec!["crucible".to_string(), "qwen4".into()]);

    // A display name equal to the alias is the primary ID, so it is not an alias too.
    let (flow, rec) = run_startup(&dir, &["--model-name", "qwen4", "--no-update-check"]);
    assert_eq!(flow, Flow::Return(0), "stderr={}", rec.stderr);
    assert_eq!(rec.service_model_id().as_deref(), Some("qwen4"));
    assert_eq!(rec.service_model_aliases(), vec!["crucible".to_string()]);

    // Explicit empty --model-id "" is still rejected.
    let (flow, rec) = run_startup(&dir, &["--model-id", "", "--no-update-check"]);
    assert_eq!(flow, Flow::Exit(2));
    assert!(rec.stderr.contains("--model-id must contain 1 to 200 characters"), "stderr={}", rec.stderr);

    // Overlong --model-name (>200 chars) fails with the --model-name error.
    let long_name = "a".repeat(201);
    let (flow, rec) = run_startup(&dir, &["--model-name", &long_name, "--no-update-check"]);
    assert_eq!(flow, Flow::Exit(2));
    assert!(rec.stderr.contains("--model-name must contain at most 200 characters"), "stderr={}", rec.stderr);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_ready_lines_name_the_address_and_then_each_advertised_model() {
    let dir = scratch_dir("ready");
    fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let (flow, rec) = run_startup(&dir, &["--no-update-check"]);
    assert_eq!(flow, Flow::Return(0), "stderr={}", rec.stderr);
    let lines: Vec<&str> = rec.stderr.lines().collect();
    let ready = lines.iter().position(|l| l.starts_with("Crucible is ready at http://127.0.0.1:8790/v1")).unwrap();
    assert_eq!(
        lines[ready + 1],
        "Models: qwen4-35b-a3b, qwen4-35b-a3b-prime, qwen4-35b-a3b-ablit, qwen4-35b-a3b-prime-ablit"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---- Live HTTP server tests across /v1/models, Chat, Completions, Responses, Anthropic Messages ----

struct NullLog;
impl Log for NullLog {
    fn emit(&self, _line: &str) {}
    fn stderr(&self, _text: &str) {}
}

struct StubJob {
    events: Mutex<Vec<Value>>,
    turn: Value,
}

impl Job for StubJob {
    fn next_event(&self, _timeout: f64) -> Res<Option<Value>> {
        let mut g = self.events.lock().unwrap();
        if g.is_empty() { Ok(None) } else { Ok(Some(g.remove(0))) }
    }
    fn cancel(&self) {}
    fn turn(&self) -> Value {
        self.turn.clone()
    }
}

#[derive(Default)]
struct StubBackend {
    arch: Option<&'static str>,
    ablate: bool,
    loop_req: bool,
    last_models: Mutex<Vec<(String, bool, i64)>>,
}

impl Backend for StubBackend {
    fn submit(&self, ids: &[i64], request: &Request, _options: &Dict) -> Res<JobRef> {
        self.last_models.lock().unwrap().push((request.model.clone(), request.ablate, request.loop_passes));
        let mut tok = Dict::new();
        tok.insert("event".into(), Value::str("token"));
        tok.insert("id".into(), Value::Int(10));
        let mut done = Dict::new();
        done.insert("event".into(), Value::str("done"));
        done.insert("prompt_tokens".into(), Value::Int(ids.len() as i64));
        done.insert("completion_tokens".into(), Value::Int(1));
        done.insert("finish_reason".into(), Value::str("stop"));
        Ok(Arc::new(StubJob {
            events: Mutex::new(vec![Value::Dict(tok), Value::Dict(done)]),
            turn: Value::Dict(Dict::new()),
        }))
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
    fn session_counts(&self) -> Option<Value> {
        None
    }
    fn fatal(&self) -> Value {
        Value::Null
    }
    fn output_sampling_ready(&self) -> bool {
        self.arch.is_some()
    }
    fn sampling_limits(&self) -> SamplingLimits {
        let think_moe_top_k_max = if self.arch.is_some() { 32 } else { 0 };
        SamplingLimits { arch: self.arch.map(Into::into), think_moe_top_k_max, ..Default::default() }
    }
    fn ablate_request(&self) -> bool {
        self.ablate
    }
    fn loop_request(&self) -> bool {
        self.loop_req
    }
    fn loop_max_passes(&self) -> i64 {
        if self.loop_req { 4 } else { 0 }
    }
    fn loop_pass_banks(&self) -> i64 {
        if self.loop_req { 4 } else { 0 }
    }
    fn loop_ctx(&self) -> i64 {
        if self.loop_req {
            1024
        } else {
            0
        }
    }
    fn model_vocab(&self) -> Res<i64> {
        Ok(248320)
    }
    fn model_info_vocab(&self) -> i64 {
        248320
    }
}

struct StubTokenizer;
impl Tokenizer for StubTokenizer {
    fn think_end_id(&self) -> Value {
        Value::Int(35)
    }
    fn has(&self, _name: &str) -> bool {
        false
    }
    fn flag(&self, _name: &str) -> bool {
        false
    }
    fn encode(&self, _request: &Request) -> Res<Vec<i64>> {
        Ok(vec![1, 2, 3])
    }
    fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        Ok((self.encode(request)?, vec![]))
    }
    fn render_chat(&self, _request: &Request) -> Res<String> {
        Ok("user:hi".into())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _stream: &StreamState, _token: i64) -> Res<String> {
        Ok("ok".into())
    }
    fn decode(&self, _ids: &[i64]) -> Res<String> {
        Ok("ok".into())
    }
}

fn http_json(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(10))).expect("timeout");
    let raw = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
    };
    stream.write_all(raw.as_bytes()).expect("write");
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    let status =
        buf.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
    let body_text = buf.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    let json = pyjson::loads(body_text).unwrap_or_else(|e| panic!("invalid JSON ({status}): {e}: {body_text}"));
    (status, json)
}

#[test]
fn the_nemochonk_alias_takes_the_prime_modes_on_each_route() {
    let id = "nemochonk-nano-95b-a7b-preview";
    let backend = Arc::new(StubBackend { arch: Some("nemochonk"), ablate: true, ..Default::default() });
    let mut opt = ServiceOptions { model: id.into(), model_name: id.into(), ..ServiceOptions::default() };
    opt.model_aliases = vec!["crucible".into(), "nemochonk".into()];
    let svc = Arc::new(Service::new(backend.clone(), Arc::new(StubTokenizer), opt, None, None, Arc::new(NullLog)));
    let modes = ["", "-ablit", "-prime", "-prime-ablit"];
    assert_eq!(svc.advertised_models(), modes.map(|mode| format!("{id}{mode}")));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    let server = Server::new(svc);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));
    for (route, fields) in [
        ("/v1/chat/completions", r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#),
        ("/v1/responses", r#""input":"hi","max_output_tokens":4"#),
        ("/v1/messages", r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#),
    ] {
        for mode in ["", "-prime", "-canon", "-ablit", "-prime-ablit"] {
            let body = format!(r#"{{"model":"nemochonk{mode}",{fields}}}"#);
            let (st, resp) = http_json(port, "POST", route, Some(&body));
            assert_eq!(st, 200, "{route} {mode}: {resp:?}");
            let ablate = backend.last_models.lock().unwrap().last().unwrap().1;
            assert_eq!(ablate, mode.ends_with("-ablit"), "{route} {mode}");
        }
        let (st, _) = http_json(port, "POST", route, Some(&format!(r#"{{"model":"qwen4-prime",{fields}}}"#)));
        assert_eq!(st, 404, "{route}");
    }
    server.stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    thread.join().expect("join server");
}

#[test]
fn http_v1_models_and_crucible_backwards_compat_across_all_endpoints() {
    let backend = Arc::new(StubBackend { ablate: true, loop_req: true, ..Default::default() });
    let mut opt = ServiceOptions {
        model: "qwen4-35b-a3b".into(),
        model_name: "qwen4-35b-a3b".into(),
        ..ServiceOptions::default()
    };
    opt.model_aliases = vec!["crucible".into(), "qwen4".into()];
    let svc = Arc::new(Service::new(backend.clone(), Arc::new(StubTokenizer), opt, None, None, Arc::new(NullLog)));
    let banner = svc.advertised_models();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    let server = Server::new(svc);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));

    // GET /v1/models lists qwen4-35b-a3b (plus ablated/looped), NOT "crucible".
    let (st, models) = http_json(port, "GET", "/v1/models", None);
    assert_eq!(st, 200);
    let entries = models.get("data").and_then(Value::as_list).unwrap();
    let ids: Vec<_> = entries.iter().map(|e| e.get("id").and_then(Value::as_str).unwrap()).collect();
    assert_eq!(ids, vec!["qwen4-35b-a3b", "qwen4-35b-a3b-ablit", "qwen4-35b-a3b-loop", "qwen4-35b-a3b-loop-ablit"]);
    assert_eq!(ids, banner, "the ready line and /v1/models name the same models");
    for (entry, expected) in entries.iter().zip([4096, 4096, 1024, 1024]) {
        for key in ["max_model_len", "context_length"] {
            assert!(matches!(entry.get(key), Some(Value::Int(n)) if *n == expected), "{entry:?}");
        }
    }

    // Chat Completions: detected ID, legacy "crucible", omitted model all succeed; unknown gets 404.
    for (payload, want_model) in [
        (
            r#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#,
            "qwen4-35b-a3b",
        ),
        (r#"{"model":"crucible","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#, "qwen4-35b-a3b"),
        (r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#, "qwen4-35b-a3b"),
    ] {
        let (st, resp) = http_json(port, "POST", "/v1/chat/completions", Some(payload));
        assert_eq!(st, 200, "payload={payload} resp={resp:?}");
        assert_eq!(resp.get("model").and_then(Value::as_str), Some(want_model));
    }
    let (st, err) = http_json(
        port,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"other","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#),
    );
    assert_eq!(st, 404, "err={err:?}");

    // The catalog alias of the loaded family works on each route. The alias of another family or pack gets 404.
    let routes = [
        ("/v1/chat/completions", r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#),
        ("/v1/completions", r#""prompt":"hi","max_tokens":4"#),
        ("/v1/responses", r#""input":"hi","max_output_tokens":4"#),
        ("/v1/messages", r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#),
        ("/v1/messages/count_tokens", r#""messages":[{"role":"user","content":"hi"}]"#),
    ];
    for (route, fields) in routes {
        for name in ["qwen4", "qwen4-ablit", "qwen4-loop", "qwen4-loop-ablit", "qwen4-abliterated"] {
            let (st, resp) = http_json(port, "POST", route, Some(&format!(r#"{{"model":"{name}",{fields}}}"#)));
            assert_eq!(st, 200, "{route} {name}: {resp:?}");
        }
        for name in ["nemochonk", "nemochonk-prime", "flash-next", "glm5-ablit", "deepseek", "inkling2", "qwen4-5.05", "qwen4x", "QWEN4"] {
            let (st, resp) = http_json(port, "POST", route, Some(&format!(r#"{{"model":"{name}",{fields}}}"#)));
            assert_eq!(st, 404, "{route} {name}: {resp:?}");
        }
        // This engine has no verified prime recipe: a known family with an inactive mode is a 400, not a 404.
        let (st, resp) = http_json(port, "POST", route, Some(&format!(r#"{{"model":"qwen4-prime",{fields}}}"#)));
        assert_eq!(st, 400, "{route}: {resp:?}");
    }
    let seen = backend.last_models.lock().unwrap().clone();
    assert!(seen.contains(&("qwen4-ablit".into(), true, 0)) && seen.contains(&("qwen4-loop-ablit".into(), true, 2)));
    assert!(!seen.iter().any(|(name, ..)| name == "qwen4"), "the bare alias reports the primary ID: {seen:?}");

    // OpenAI Responses API: detected ID, legacy "crucible", omitted model all succeed; unknown gets 404.
    for (payload, want_model) in [
        (r#"{"model":"qwen4-35b-a3b","input":"hi","max_output_tokens":4}"#, "qwen4-35b-a3b"),
        (r#"{"model":"crucible","input":"hi","max_output_tokens":4}"#, "qwen4-35b-a3b"),
        (r#"{"input":"hi","max_output_tokens":4}"#, "qwen4-35b-a3b"),
    ] {
        let (st, resp) = http_json(port, "POST", "/v1/responses", Some(payload));
        assert_eq!(st, 200, "payload={payload} resp={resp:?}");
        assert_eq!(resp.get("model").and_then(Value::as_str), Some(want_model));
    }
    let (st, _) = http_json(port, "POST", "/v1/responses", Some(r#"{"model":"other","input":"hi"}"#));
    assert_eq!(st, 404);

    // Anthropic Messages API + count_tokens: detected ID and legacy "crucible" both succeed; unknown gets 404.
    for (payload, want_model) in [
        (r#"{"model":"qwen4-35b-a3b","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#, "qwen4-35b-a3b"),
        (r#"{"model":"crucible","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#, "qwen4-35b-a3b"),
        (r#"{"max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#, "qwen4-35b-a3b"),
    ] {
        let (st, resp) = http_json(port, "POST", "/v1/messages", Some(payload));
        assert_eq!(st, 200, "payload={payload} resp={resp:?}");
        assert_eq!(resp.get("model").and_then(Value::as_str), Some(want_model));
    }
    let (st, _) = http_json(
        port,
        "POST",
        "/v1/messages",
        Some(r#"{"model":"other","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#),
    );
    assert_eq!(st, 404);

    let (st, cnt) = http_json(
        port,
        "POST",
        "/v1/messages/count_tokens",
        Some(r#"{"model":"crucible","messages":[{"role":"user","content":"hi"}]}"#),
    );
    assert_eq!(st, 200, "cnt={cnt:?}");

    let combined = "qwen4-35b-a3b-loop-ablit";
    let (st, reply) = http_json(
        port,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"qwen4-35b-a3b-loop-ablit","prompt":"hi","max_tokens":4}"#),
    );
    assert_eq!(st, 200, "{reply:?}");
    assert!(backend.last_models.lock().unwrap().iter().any(|(name, a, n)| name == combined && *a && *n == 2));

    // Legacy "crucible-abliterated" and "crucible-looped" aliases still activate ablated/looped modes.
    let (st, _) = http_json(
        port,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"crucible-abliterated","prompt":"hi","max_tokens":4}"#),
    );
    assert_eq!(st, 200);
    let (st, _) = http_json(
        port,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"crucible-looped","prompt":"hi","max_tokens":4}"#),
    );
    assert_eq!(st, 200);

    let seen: HashMap<String, (bool, i64)> =
        backend.last_models.lock().unwrap().iter().map(|(m, a, l)| (m.clone(), (*a, *l))).collect();
    assert_eq!(seen.get("crucible-abliterated"), Some(&(true, 0)));
    assert_eq!(seen.get("crucible-looped"), Some(&(false, 2)));

    server.stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    thread.join().expect("join server");
}

#[test]
fn explicit_model_id_rejects_unaliased_crucible_with_404() {
    let backend = Arc::new(StubBackend::default());
    let opt = ServiceOptions {
        model: "my-custom-id".into(),
        model_name: "qwen4-35b-a3b".into(),
        vision: Some(Value::Dict(Dict::new())),
        ..ServiceOptions::default()
    };
    let svc = Arc::new(Service::new(backend, Arc::new(StubTokenizer), opt, None, None, Arc::new(NullLog)));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    let server = Server::new(svc);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));

    let (st, models) = http_json(port, "GET", "/v1/models", None);
    assert_eq!(st, 200);
    let ids: Vec<String> = models
        .get("data")
        .and_then(Value::as_list)
        .unwrap()
        .iter()
        .filter_map(|e| e.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    assert_eq!(ids, vec!["my-custom-id"]);
    let caps = models.get("data").unwrap().as_list().unwrap()[0].get("capabilities").unwrap();
    assert!(matches!(caps.get("vision"), Some(Value::Bool(true))));
    assert!(matches!(caps.get("prime"), Some(Value::Bool(false))));
    assert!(matches!(caps.get("canon"), Some(Value::Bool(false))));
    assert!(matches!(caps.get("think_moe_top_k"), Some(Value::Bool(false))));

    let (st, _) = http_json(
        port,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"my-custom-id","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#),
    );
    assert_eq!(st, 200);

    let (st, err) = http_json(
        port,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"crucible","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#),
    );
    assert_eq!(st, 404, "err={err:?}");

    server.stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    thread.join().expect("join server");
}

#[test]
fn crucible_ablated_and_looped_aliases_report_400_on_stock_only_engine_and_zero_config_preserves_flag() {
    use crucible_server::cli::zero_config::scan_serve_argv;

    let argv: Vec<String> =
        ["crucible", "--model-id", "custom-id", "/models/qwen4"].iter().map(|s| s.to_string()).collect();
    let (filtered, ckpt_idx, _) = scan_serve_argv(&argv);
    assert_eq!(ckpt_idx, Some(3));
    assert_eq!(filtered[3], "/models/qwen4");

    let backend = Arc::new(StubBackend::default());
    let mut opt = ServiceOptions {
        model: "qwen3.8-flash-next".into(),
        model_name: "qwen3.8-flash-next".into(),
        ..ServiceOptions::default()
    };
    opt.model_aliases = vec!["crucible".into()];
    let svc = Arc::new(Service::new(backend, Arc::new(StubTokenizer), opt, None, None, Arc::new(NullLog)));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    let server = Server::new(svc);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));

    let (st, err) = http_json(
        port,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"crucible-abliterated","prompt":"hi","max_tokens":4}"#),
    );
    assert_eq!(st, 400, "err={err:?}");

    let (st, err) = http_json(
        port,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"crucible-looped","prompt":"hi","max_tokens":4}"#),
    );
    assert_eq!(st, 400, "err={err:?}");

    server.stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    thread.join().expect("join server");
}

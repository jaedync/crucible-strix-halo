//! Mirrors the helper tests of server/tests/test_ngram_notice.py, test_raw_start_defaults.py
//! (conversation_cache_notice), test_client_request_id_header.py (the resolver) and test_host_flag.py (listen_url).
use super::*;
use crate::cli::defaults::PyDefaults;
use crate::cli::formats;
use crate::cli::memory_fit;
use crate::cli::startup::{Call, R};
use crate::rope::ROPE_NATIVE_POSITIONS;

mod family_golden;

#[test]
fn replay_off_and_glm_prefix_reuse_skip_tool_tail_jobs_by_default() {
    assert_eq!(extend_tool_tails(None, 0, true), Ok(false));
    assert_eq!(extend_tool_tails(None, 1, false), Ok(false));
    assert_eq!(extend_tool_tails(Some(1), 1, false), Ok(true));
    assert_eq!(extend_tool_tails(None, 1, true), Ok(true));
    assert_eq!(extend_tool_tails(Some(0), 1, true), Ok(false));
    assert!(extend_tool_tails(Some(1), 0, false).is_err());
}

#[test]
fn ngram_notice_follows_ple_host() {
    let expected = "WARNING: the n-gram table uses GPU memory because CRUCIBLE_PLE_HOST is not 1. This can leave too \
                    little memory for the model and its sessions. Set CRUCIBLE_PLE_HOST=1 before you start the server \
                    to keep the table on the host.";
    assert_eq!(ngram_notice(None), Some(expected));
    assert_eq!(ngram_notice(Some("0")), Some(expected));
    assert_eq!(ngram_notice(Some("1")), None);
}

#[test]
fn the_notice_does_not_call_zero_the_default() {
    let line = conversation_cache_notice(0).unwrap();
    assert!(!line.contains("the default)"));
    assert!(line.contains("--conversation-cache-mib 2048 --host-reserve-mib 11264"));
    assert_eq!(conversation_cache_notice(32), None);
    assert_eq!(CTX_DEFAULT, ROPE_NATIVE_POSITIONS);
}

#[test]
fn the_request_id_header_resolver() {
    assert_eq!(resolve_client_request_id_header(None, None).unwrap(), "X-Client-Request-Id");
    assert_eq!(resolve_client_request_id_header(None, Some("")).unwrap(), "X-Client-Request-Id");
    assert_eq!(resolve_client_request_id_header(Some("X-Trace"), Some("X-Other")).unwrap(), "X-Trace");
    assert_eq!(resolve_client_request_id_header(None, Some("X-Other")).unwrap(), "X-Other");
    let e = resolve_client_request_id_header(Some("a b"), None).unwrap_err();
    assert_eq!(e, "--client-request-id-header: 'a b' is not a header name (1 to 64 letters, digits or hyphens)");
    assert!(resolve_client_request_id_header(Some(""), Some("X-Ok")).is_err());
    let e = resolve_client_request_id_header(None, Some("Authorization")).unwrap_err();
    assert!(e.starts_with("CRUCIBLE_CLIENT_REQUEST_ID_HEADER: 'Authorization' carries a credential"));
}

#[test]
fn listen_url_brackets_ipv6() {
    assert_eq!(listen_url(super::super::ip::ip_address("::1").unwrap(), 8790), "http://[::1]:8790/v1");
    assert_eq!(listen_url(super::super::ip::ip_address("127.0.0.1").unwrap(), 80), "http://127.0.0.1:80/v1");
}

/// A scratch folder for the tests of tests/test_version.py (removed on drop).
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("crucible-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn git(root: &Path, args: &[&str]) -> String {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .env_clear()
        .envs([
            ("GIT_AUTHOR_NAME", "t"),
            ("GIT_AUTHOR_EMAIL", "t@t"),
            ("GIT_COMMITTER_NAME", "t"),
            ("GIT_COMMITTER_EMAIL", "t@t"),
            ("PATH", "/usr/bin:/bin"),
            ("GIT_CONFIG_NOSYSTEM", "1"),
        ])
        .env("HOME", root)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn checkout(root: &Path) -> PathBuf {
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("VERSION"), "0.22.2\n").unwrap();
    git(root, &["init", "-q"]);
    git(root, &["add", "VERSION"]);
    git(root, &["commit", "-q", "-m", "x"]);
    root.to_path_buf()
}

fn commit(root: &Path) -> String {
    crate::version::git_commit(root).unwrap()
}

/// tests/test_version.py test_a_tree_without_git_is_the_release_of_its_version_file
#[test]
fn a_tree_without_git_is_the_release_of_its_version_file() {
    let s = Scratch::new("plain");
    std::fs::write(s.0.join("VERSION"), "0.22.2\n").unwrap();
    assert_eq!(build_label(&s.0), "v0.22.2");
}

/// tests/test_version.py test_a_checkout_of_the_release_tag_is_the_release (plain and annotated)
#[test]
fn a_checkout_of_the_release_tag_is_the_release() {
    for (i, annotated) in [false, true].into_iter().enumerate() {
        let s = Scratch::new(&format!("tag{i}"));
        let root = checkout(&s.0);
        if annotated {
            git(&root, &["tag", "-a", "-m", "v0.22.2", "v0.22.2"]);
        } else {
            git(&root, &["tag", "v0.22.2"]);
        }
        assert_eq!(build_label(&root), "v0.22.2");
    }
}

/// tests/test_version.py test_a_checkout_that_is_not_the_release_tag_is_a_development_build
#[test]
fn a_checkout_that_is_not_the_release_tag_is_a_development_build() {
    let s = Scratch::new("dev");
    let root = checkout(&s.0);
    assert_eq!(build_label(&root), format!("development build {}, based on v0.22.2", commit(&root)));
    git(&root, &["tag", "v0.22.2"]);
    git(&root, &["commit", "-q", "--allow-empty", "-m", "after the release"]);
    assert_eq!(build_label(&root), format!("development build {}, based on v0.22.2", commit(&root)));
}

/// tests/test_version.py test_a_tag_of_another_version_does_not_make_a_release
#[test]
fn a_tag_of_another_version_does_not_make_a_release() {
    let s = Scratch::new("other");
    let root = checkout(&s.0);
    git(&root, &["tag", "v0.22.1"]);
    assert!(build_label(&root).starts_with("development build "));
}

/// tests/test_version.py test_the_startup_line_of_a_release_and_of_a_development_build
#[test]
fn the_startup_line_of_a_release_and_of_a_development_build() {
    let s = Scratch::new("line");
    std::fs::write(s.0.join("VERSION"), "0.22.2\n").unwrap();
    assert_eq!(startup_line(&s.0), "Crucible v0.22.2");
    let root = checkout(&s.0.join("c"));
    git(&root, &["tag", "v0.22.2"]);
    assert_eq!(startup_line(&root), format!("Crucible v0.22.2 ({})", commit(&root)));
    git(&root, &["commit", "-q", "--allow-empty", "-m", "after the release"]);
    assert_eq!(startup_line(&root), format!("Crucible development build {}, based on v0.22.2", commit(&root)));
}

#[test]
fn g_format() {
    for (x, want) in [
        (30.0, "30"),
        (3.5, "3.5"),
        (0.25, "0.25"),
        (1e-05, "1e-05"),
        (1234567.0, "1.23457e+06"),
        (100000.0, "100000"),
    ] {
        assert_eq!(py_g(x), want);
    }
}

#[test]
fn mtp_policy_reaches_the_http_payload_and_keeps_request_overrides() {
    use crate::api::{validate_request, ValidateOptions};
    use crate::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
    use crate::sched::{clock::SystemClock, lines::CaptureSink};
    use crucible_chat::Value;

    let dir = Scratch::new("mtp-window");
    let shared = Shared::new(
        EngineConfig { context: 262144, ..Default::default() },
        Arc::new(SystemClock),
        Arc::new(CaptureSink::default()),
    );
    for (model, flag, expected) in [
        ("qwen4_moe", None, 0),
        ("qwen4_moe", Some(4096), 4096),
        ("qwen4_moe", Some(0), 0),
        ("qwen4_exp", None, 4096),
        ("qwen4_exp", Some(0), 0),
    ] {
        let config = format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#);
        std::fs::write(dir.0.join("config.json"), config).unwrap();
        let mut argv = vec!["crucible-server".into(), dir.0.to_string_lossy().into_owned()];
        if let Some(n) = flag {
            argv.extend(["--mtp-window".into(), n.to_string()]);
        }
        let mut startup = super::super::native::NativeStartup::new(argv.clone());
        let parser = super::super::options::parser("crucible-server", "test", 80);
        let mut args = Args(parser.parse_args(&argv[1..]).unwrap());
        hy4_start(&mut Main { s: &mut startup, parser }, &mut args).unwrap();
        let mut options = ValidateOptions::new("crucible");
        options.default_mtp_prefix = args.int("mtp_window").unwrap();
        for prefix in [None, Some(0), Some(512), Some(4096)] {
            let mut body = crate::dict! {"prompt" => "x", "max_tokens" => 8};
            if let Some(n) = prefix {
                body.insert("mtp_prefix".into(), Value::Int(n));
            }
            let request = validate_request(&Value::Dict(body), "completion", &options).unwrap();
            let job = build_job(&shared, &[1], &request, &SubmitOptions::new()).unwrap();
            assert!(matches!(job.payload["mtp_prefix"], Value::Int(n) if n == prefix.unwrap_or(expected)),
                "{model} {flag:?}: {:?}", job.payload["mtp_prefix"]);
        }
    }
}

#[test]
fn inkling_prefill_matches_the_grid_checked_at_ready() {
    let s = Scratch::new("inkling-grid");
    std::fs::write(s.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
    let cases = [(16, 2048, 1024), (24, 4096, 682), (8, 4096, 4096), (32, 0, 0), (16, 4097, 4097)];
    for (k, prefill, reported) in cases {
        let argv = vec![
            "crucible-server".to_owned(),
            s.0.to_string_lossy().into_owned(),
            format!("--moe-top-k={k}"),
            format!("--prefill={prefill}"),
        ];
        let mut startup = super::super::native::NativeStartup::new(argv.clone());
        let parser = super::super::options::parser("crucible-server", "test", 80);
        let mut args = Args(parser.parse_args(&argv[1..]).unwrap());
        let mut m = Main { s: &mut startup, parser };
        assert_eq!(hy4_start(&mut m, &mut args).unwrap().model, FamilyId::Inkling);
        assert_eq!(args.int("prefill"), Some(reported));
    }
}

#[test]
fn hy4_start_selects_qwen4_27b_and_native_positions() {
    let s = Scratch::new("qwen4-dense-start");
    std::fs::write(
        s.0.join("config.json"),
        r#"{
            "model_type": "qwen4",
            "text_config": {
                "model_type": "qwen4_text",
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "intermediate_size": 12288,
                "indexer_n_heads": 16,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 256,
                "max_position_embeddings": 524288
            }
        }"#,
    )
    .unwrap();
    let argv = vec!["crucible-server".into(), s.0.to_string_lossy().into_owned()];
    let mut startup = super::super::native::NativeStartup::new(argv.clone());
    let parser = super::super::options::parser("crucible-server", "0.42.13", 80);
    let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
    let mut m = Main { s: &mut startup, parser };
    let family = hy4_start(&mut m, &mut args).expect("hy4_start");
    assert_eq!(family.model, FamilyId::Qwen4Dense);
    assert_eq!(family.native_positions, 524288);
    assert_eq!(args.int("mtp_window"), Some(0));
    assert_eq!(args.str("model_name").as_deref(), Some(formats::QWEN4_DENSE_MODEL_NAME));
    assert!(args.str("engine").unwrap().ends_with(formats::QWEN4_ENGINE_NAME));
}

#[test]
fn hy4_start_accepts_omitted_mtp_window_default() {
    let s = Scratch::new("hy4-mtp-default");
    std::fs::write(s.0.join("config.json"), r#"{"model_type": "hy_v4_flash"}"#).unwrap();
    std::fs::write(s.0.join("generation_config.json"), r#"{"temperature": 0.6, "top_p": 0.9, "top_k": 40}"#)
        .unwrap();
    let argv = vec!["crucible-server".into(), s.0.to_string_lossy().into_owned()];
    let mut startup = super::super::native::NativeStartup::new(argv.clone());
    let parser = super::super::options::parser("crucible-server", "0.44.0", 80);
    let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
    let mut m = Main { s: &mut startup, parser };
    let family = hy4_start(&mut m, &mut args).expect("hy4_start must accept omitted --mtp-window");
    assert_eq!(family.model, FamilyId::Hy4);
}

#[test]
fn inkling_accepts_dflash_for_batch_plugin_only() {
    let s = Scratch::new("inkling-dflash");
    std::fs::write(s.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006,"text_config":{"model_type":"inkling2_loop_text","model_max_length":1048576,"hidden_size":2304,"num_hidden_layers":24,"num_key_value_heads":8,"head_dim":128,"sliding_window_size":1024,"sconv_kernel_size":4,"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#).unwrap();
    let ckpt = s.0.to_string_lossy().into_owned();
    for serial in [false, true] {
        let mut argv = vec!["crucible-server".into(), ckpt.clone(), "--dflash".into(), ckpt.clone()];
        if serial {
            argv.push("--serial".into());
        }
        let mut startup = super::super::native::NativeStartup::new(argv.clone());
        let parser = super::super::options::parser("crucible-server", "0.44.13", 80);
        let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
        let mut m = Main { s: &mut startup, parser };
        let result = hy4_start(&mut m, &mut args);
        if serial {
            assert!(result.is_err());
        } else {
            assert_eq!(result.expect("DFlash 2 plugin").model, FamilyId::Inkling);
            assert_eq!(args.str("dflash").as_deref(), Some(ckpt.as_str()));
        }
    }
}

#[test]
fn hy4_start_rejects_kv_cache_dtype_q8_on_unsupported_families() {
    let cases: &[(&str, &str, Option<&str>)] = &[
        (
            "glm5next-q8-reject",
            r#"{"model_type":"glm5_next","hidden_size":2048,"num_hidden_layers":4,"max_position_embeddings":202752}"#,
            None,
        ),
        (
            "inkling2-q8-reject",
            r#"{"model_type":"inkling2_loop","eos_token_id":200006,"text_config":{"model_type":"inkling2_loop_text","model_max_length":1048576,"hidden_size":2304,"num_hidden_layers":24,"num_key_value_heads":8,"head_dim":128,"sliding_window_size":1024,"sconv_kernel_size":4,"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#,
            None,
        ),
        (
            "qwen4-dense-q8-reject",
            r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":4,"intermediate_size":12288,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"max_position_embeddings":524288}}"#,
            None,
        ),
        (
            "hy4-q8-reject",
            r#"{"model_type":"hy_v4_flash"}"#,
            Some(r#"{"temperature":0.6,"top_p":0.9,"top_k":40}"#),
        ),
    ];
    for &(name, cfg, gen_cfg) in cases {
        let s = Scratch::new(name);
        std::fs::write(s.0.join("config.json"), cfg).unwrap();
        if let Some(g) = gen_cfg {
            std::fs::write(s.0.join("generation_config.json"), g).unwrap();
        }
        for dt in ["q8", "q8-q4_1"] {
            let argv = vec![
                "crucible-server".into(),
                s.0.to_string_lossy().into_owned(),
                "--kv-cache-dtype".into(),
                dt.into(),
            ];
            let mut startup = super::super::native::NativeStartup::new(argv.clone());
            let parser = super::super::options::parser("crucible-server", "0.44.13", 80);
            let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
            let mut m = Main { s: &mut startup, parser };
            assert!(
                hy4_start(&mut m, &mut args).is_err(),
                "{name}: expected --kv-cache-dtype {dt} to be rejected"
            );
        }
        // Same config with fp16 must succeed.
        let argv_fp16 = vec![
            "crucible-server".into(),
            s.0.to_string_lossy().into_owned(),
            "--kv-cache-dtype".into(),
            "fp16".into(),
        ];
        let mut startup2 = super::super::native::NativeStartup::new(argv_fp16.clone());
        let parser2 = super::super::options::parser("crucible-server", "0.44.13", 80);
        let mut args2 = Args(parser2.parse_args(&argv_fp16[1..]).expect("parse"));
        let mut m2 = Main { s: &mut startup2, parser: parser2 };
        assert!(
            hy4_start(&mut m2, &mut args2).is_ok(),
            "{name}: expected --kv-cache-dtype fp16 to succeed"
        );
    }
    // Supported families (Qwen4 MoE and Flash-Next) accept --kv-cache-dtype q8.
    let s_q4 = Scratch::new("qwen4-moe-q8-ok");
    std::fs::write(s_q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let argv = vec![
        "crucible-server".into(),
        s_q4.0.to_string_lossy().into_owned(),
        "--kv-cache-dtype".into(),
        "q8".into(),
    ];
    let mut startup = super::super::native::NativeStartup::new(argv.clone());
    let parser = super::super::options::parser("crucible-server", "0.44.13", 80);
    let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
    let mut m = Main { s: &mut startup, parser };
    let fam = hy4_start(&mut m, &mut args).expect("qwen4 moe must accept --kv-cache-dtype q8");
    assert_eq!(fam.model, FamilyId::Qwen4Moe);
    let argv_q4 = vec![
        "crucible-server".into(),
        s_q4.0.to_string_lossy().into_owned(),
        "--kv-cache-dtype".into(),
        "q8-q4_1".into(),
    ];
    let mut startup_q4 = super::super::native::NativeStartup::new(argv_q4.clone());
    let parser_q4 = super::super::options::parser("crucible-server", "0.44.13", 80);
    let mut args_q4 = Args(parser_q4.parse_args(&argv_q4[1..]).expect("parse"));
    let mut m_q4 = Main { s: &mut startup_q4, parser: parser_q4 };
    let fam_q4 = hy4_start(&mut m_q4, &mut args_q4).expect("qwen4 moe must accept --kv-cache-dtype q8-q4_1");
    assert_eq!(fam_q4.model, FamilyId::Qwen4Moe);
}

#[test]
fn prompt_cache_ram_margin_gib_rejects_serial_and_out_of_range() {
    let s = Scratch::new("prompt-cache-margin-cli");
    std::fs::write(s.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let ckpt = s.0.to_string_lossy().into_owned();
    for bad_args in [
        vec!["crucible-server".into(), ckpt.clone(), "--serial".into(), "--prompt-cache-ram-margin-gib".into(), "14".into()],
        vec!["crucible-server".into(), ckpt.clone(), "--prompt-cache-ram-margin-gib".into(), "-1".into()],
        vec!["crucible-server".into(), ckpt.clone(), "--prompt-cache-ram-margin-gib".into(), "129".into()],
    ] {
        let mut startup = super::super::native::NativeStartup::new(bad_args);
        let flow = main(&mut startup);
        assert!(matches!(flow, Flow::Exit(2)), "expected exit 2, got {flow:?}");
    }
}

struct SpyWatch;
impl super::super::sd_notify::WatchTarget for SpyWatch {
    fn fatal(&self) -> Result<super::super::sd_notify::Fatal, super::super::sd_notify::Fault> {
        Ok(super::super::sd_notify::Fatal { truthy: false, text: String::new(), is_str: false })
    }
    fn ping_op(&self) -> Result<bool, super::super::sd_notify::Fault> { Ok(false) }
    fn awaiting(&self) -> Result<bool, super::super::sd_notify::Fault> { Ok(false) }
    fn process_state(&self) -> Result<Option<String>, super::super::sd_notify::Fault> { Ok(None) }
    fn last_event_at(&self) -> Result<f64, super::super::sd_notify::Fault> { Ok(0.0) }
    fn session_counts(&self) -> Result<(String, String), super::super::sd_notify::Fault> {
        Ok(("0".into(), "1".into()))
    }
    fn exit_code(&self, _seconds: f64) -> Option<i64> { None }
    fn server_port(&self) -> Option<String> { Some("8790".into()) }
    fn http_alive_at(&self) -> Result<Option<f64>, super::super::sd_notify::Fault> { Ok(None) }
    fn shutdown(&self) -> Result<(), super::super::sd_notify::Fault> { Ok(()) }
}

struct SpyStartup {
    argv: Vec<String>,
    stdout: String,
    stderr: String,
    stderr_only: String,
    stderr_is_tty: bool,
    stderr_columns: Option<usize>,
    stderr_at_tokenizer: Option<String>,
    engine_options: Vec<String>,
    updates_disabled: Option<bool>,
    answer_room: Option<i64>,
    thinking_loop_guard: Option<bool>,
    tool_loop_guard: Option<bool>,
    tool_call_retry: Option<bool>,
    cache_mib: Option<i64>,
    max_temp: Option<i64>,
    write_budget: Option<i64>,
    backend_log_prefix_cache: Option<bool>,
    backend_paged_kv_pool: Option<bool>,
    backend_step_width: Option<i64>,
    backend_context: Option<i64>,
    tokenizer_reuses_pieces: Option<bool>,
    tokenizer_system_prompt: Option<String>,
    backend_session_replay: Option<bool>,
    vision_family: Option<String>,
    vision_max_pixels: Option<i64>,
    service_has_vision: Option<bool>,
    service_max_body_mib: Option<i64>,
    service_extend_tool_tails: Option<bool>,
    service_allowed_hosts: Option<Option<crate::hosts::Allowed>>,
    uid: u32,
    container_markers: Vec<String>,
    host_memory: Option<super::super::uma_fit::HostMemory>,
    home: Option<String>,
    env_extra: std::collections::HashMap<String, String>,
    identity_flags: Option<Value>,
    serve_error: Option<crate::cli::startup::Raised>,
    closed_objs: Vec<&'static str>,
}

impl SpyStartup {
    fn new(argv: Vec<String>) -> Self {
        Self {
            argv,
            stdout: String::new(),
            stderr: String::new(),
            stderr_only: String::new(),
            stderr_is_tty: false,
            stderr_columns: None,
            stderr_at_tokenizer: None,
            engine_options: Vec::new(),
            updates_disabled: None,
            answer_room: None,
            thinking_loop_guard: None,
            tool_loop_guard: None,
            tool_call_retry: None,
            cache_mib: None,
            max_temp: None,
            write_budget: None,
            backend_log_prefix_cache: None,
            backend_paged_kv_pool: None,
            backend_step_width: None,
            backend_context: None,
            tokenizer_reuses_pieces: None,
            tokenizer_system_prompt: None,
            backend_session_replay: None,
            vision_family: None,
            vision_max_pixels: None,
            service_has_vision: None,
            service_max_body_mib: None,
            service_extend_tool_tails: None,
            service_allowed_hosts: None,
            uid: 1000,
            container_markers: Vec::new(),
            host_memory: None,
            home: None,
            env_extra: std::collections::HashMap::new(),
            identity_flags: None,
            serve_error: None,
            closed_objs: Vec::new(),
        }
    }

    fn with_host_memory(mut self, host: super::super::uma_fit::HostMemory) -> Self {
        self.host_memory = Some(host);
        self
    }

    fn with_home(mut self, home: String) -> Self {
        self.home = Some(home);
        self
    }

    fn with_env(mut self, key: &str, value: &str) -> Self {
        self.env_extra.insert(key.to_string(), value.to_string());
        self
    }

    fn with_container_markers(mut self, markers: Vec<String>) -> Self {
        self.container_markers = markers;
        self
    }
}

impl Startup for SpyStartup {
    type Obj = &'static str;
    fn argv(&self) -> Vec<String> { self.argv.clone() }
    fn prog(&self) -> String { "crucible serve".into() }
    fn columns(&self) -> usize { 80 }
    fn pid(&self) -> i64 { 1 }
    fn cwd(&self) -> PathBuf { std::env::temp_dir() }
    fn uid(&self) -> u32 { self.uid }
    fn root(&self) -> PathBuf { std::env::temp_dir() }
    fn env(&self, name: &str) -> Option<String> {
        if let Some(v) = self.env_extra.get(name) {
            return Some(v.clone());
        }
        if name == "HOME" { self.home.clone() } else { None }
    }
    fn env_pop(&mut self, name: &str) -> Option<String> { self.env_extra.remove(name) }
    fn env_set(&mut self, name: &str, value: &str) { self.env_extra.insert(name.into(), value.into()); }
    fn write(&mut self, stream: Stream, text: &str) {
        match stream {
            Stream::Stdout => self.stdout.push_str(text),
            Stream::Stderr => self.stderr_only.push_str(text),
        }
        self.stderr.push_str(text);
    }
    fn stderr_is_tty(&self) -> bool { self.stderr_is_tty }
    fn stderr_columns(&self) -> Option<usize> { self.stderr_columns }
    fn log(&self) -> super::super::sd_notify::LogFn { Arc::new(|_| {}) }
    fn host_memory(&self) -> Option<super::super::uma_fit::HostMemory> { self.host_memory.clone() }
    fn container_markers(&mut self) -> Vec<String> { self.container_markers.clone() }
    fn tower_fault(&mut self, checkpoint: &str) -> R<Option<String>> {
        Ok(formats::tower_fault(Path::new(checkpoint)).map(str::to_string))
    }
    fn set_log_engine_text(&mut self, _on: bool) -> R<()> { Ok(()) }
    fn install_stop(&mut self) -> R<Self::Obj> { Ok("stop") }
    fn restore_stop(&mut self, _old: &Self::Obj) -> R<()> { Ok(()) }
    fn draft_capture(&mut self, _call: Call<Self::Obj>) -> R<Self::Obj> { Ok("cap") }
    fn capture_mode(&mut self, _capture: &Self::Obj) -> R<String> { Ok("counts".into()) }
    fn tokenizer(&mut self, call: Call<Self::Obj>) -> R<Self::Obj> {
        self.stderr_at_tokenizer = Some(self.stderr_only.clone());
        self.tokenizer_reuses_pieces = Some(super::super::native_tokenizer::pieces::reuse_in(&call));
        if let Some(A::V(Value::Str(text))) = call.get("system_prompt") {
            self.tokenizer_system_prompt = Some(text.clone());
        }
        Ok("tok")
    }
    fn serial_backend(&mut self, call: Call<Self::Obj>) -> R<Self::Obj> { self.batched_backend(call) }
    fn batched_backend(&mut self, call: Call<Self::Obj>) -> R<Self::Obj> {
        let int = |v: Option<&A<Self::Obj>>| match v { Some(A::V(Value::Int(n))) => Some(*n), _ => None };
        self.backend_step_width = int(call.get("streams"));
        self.backend_context = int(call.args.get(2));
        self.cache_mib = int(call.get("conversation_cache_mib").or_else(|| call.args.get(3)));
        self.max_temp = int(call.get("state_disk_max_temp_c"));
        self.write_budget = int(call.get("state_write_gib_per_day"));
        if let Some(A::V(Value::Bool(v))) = call.get("log_prefix_cache") {
            self.backend_log_prefix_cache = Some(*v);
        }
        if let Some(A::V(Value::Bool(v))) = call.get("paged_kv_pool") {
            self.backend_paged_kv_pool = Some(*v);
        }
        if let Some(A::V(Value::Bool(v))) = call.get("session_replay") {
            self.backend_session_replay = Some(*v);
        }
        if let Some(A::Tuple(items)) = call.get("engine_options") {
            self.engine_options = items
                .iter()
                .filter_map(|a| match a {
                    A::V(Value::Str(s)) => Some(s.clone()),
                    _ => None,
                })
                .collect();
        }
        Ok("backend")
    }
    fn set_attr(&mut self, _obj: &Self::Obj, _name: &str, _value: Value) -> R<()> { Ok(()) }
    fn vision_settings(&mut self, call: Call<Self::Obj>, family: &str) -> R<Self::Obj> {
        self.vision_family = Some(family.to_string());
        if let Some(A::V(Value::Int(p))) = call.get("max_pixels") {
            self.vision_max_pixels = Some(*p);
        }
        Ok("vision")
    }
    fn server_defaults(&mut self, _defaults: &PyDefaults) -> R<Self::Obj> { Ok("defaults") }
    fn key_gate(&mut self, _digest: [u8; 32]) -> R<Self::Obj> { Ok("gate") }
    fn service(&mut self, call: Call<Self::Obj>) -> R<Self::Obj> {
        if let Some(A::V(Value::Int(v))) = call.get("thinking_answer_room") {
            self.answer_room = Some(*v);
        }
        if let Some(A::V(Value::Bool(v))) = call.get("thinking_loop_guard") {
            self.thinking_loop_guard = Some(*v);
        }
        if let Some(A::V(Value::Bool(v))) = call.get("tool_loop_guard") {
            self.tool_loop_guard = Some(*v);
        }
        if let Some(A::V(Value::Bool(v))) = call.get("tool_call_retry") {
            self.tool_call_retry = Some(*v);
        }
        self.service_has_vision = Some(matches!(call.get("vision"), Some(A::Obj("vision"))));
        if let Some(A::V(Value::Int(b))) = call.get("max_body_mib") {
            self.service_max_body_mib = Some(*b);
        }
        if let Some(A::V(Value::Bool(v))) = call.get("extend_tool_tails") {
            self.service_extend_tool_tails = Some(*v);
        }
        self.service_allowed_hosts = call.get("allowed_hosts").map(|arg| match arg {
            A::V(Value::Null) => None,
            A::Tuple(items) => Some(
                items
                    .iter()
                    .map(|entry| match entry {
                        A::Tuple(pair) if pair.len() == 2 => {
                            let host = match &pair[0] {
                                A::V(Value::Str(s)) => s.clone(),
                                other => panic!("unexpected allowed_hosts name: {other:?}"),
                            };
                            let port = match &pair[1] {
                                A::V(Value::Str(s)) => Some(s.clone()),
                                A::V(Value::Null) => None,
                                other => panic!("unexpected allowed_hosts port: {other:?}"),
                            };
                            (host, port)
                        }
                        other => panic!("unexpected allowed_hosts entry: {other:?}"),
                    })
                    .collect(),
            ),
            other => panic!("unexpected allowed_hosts arg: {other:?}"),
        });
        Ok("service")
    }
    fn set_identity(&mut self, _service: &Self::Obj, _checkpoint: &str, _load_seconds: f64, flags: Value) -> R<()> {
        self.identity_flags = Some(flags);
        Ok(())
    }
    fn handler_for(&mut self, _service: &Self::Obj) -> R<Self::Obj> { Ok("handler") }
    fn bind_server(&mut self, _host: Ip, _port: i64, _handler: &Self::Obj) -> R<Self::Obj> { Ok("server") }
    fn backend_fit(&mut self, _backend: &Self::Obj) -> R<Option<memory_fit::MemoryFit>> { Ok(None) }
    fn memory_holders_now(&mut self, _backend: &Self::Obj) -> R<Option<Vec<memory_fit::Holder>>> { Ok(None) }
    fn session_facts(&mut self, _backend: &Self::Obj) -> R<(Option<i64>, Option<i64>)> {
        Ok((self.backend_step_width, self.backend_context))
    }
    fn update_check(&mut self, _version: &str, _label: &str, disabled: bool) -> R<()> {
        self.updates_disabled = Some(disabled);
        Ok(())
    }
    fn watch_target(&mut self, _backend: &Self::Obj, _server: &Self::Obj) -> Arc<dyn super::super::sd_notify::WatchTarget> {
        Arc::new(SpyWatch)
    }
    fn serve_forever(&mut self, _server: &Self::Obj) -> R<()> {
        match self.serve_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn server_close(&mut self, _server: &Self::Obj) -> R<()> { Ok(()) }
    fn close(&mut self, obj: &Self::Obj) -> R<()> {
        self.closed_objs.push(*obj);
        Ok(())
    }
}

fn startup_options(extra: &[&str], env: &[(&str, &str)]) -> SpyStartup {
    let dir = Scratch::new(&format!("startup-options-{:?}", std::thread::current().id()));
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let mut argv = vec!["crucible".into(), dir.0.to_string_lossy().into_owned()];
    argv.extend(extra.iter().map(|s| s.to_string()));
    let mut spy = SpyStartup::new(argv);
    for &(k, v) in env {
        spy = spy.with_env(k, v);
    }
    assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
    spy
}

#[test]
fn opt_in_update_check() {
    for (flags, env, disabled) in [
        (vec![], vec![], true),
        (vec!["--update-check"], vec![], false),
        (vec![], vec![("CRUCIBLE_UPDATE_CHECK", "1")], false),
        (vec![], vec![("CRUCIBLE_UPDATE_CHECK", "0")], true),
        (vec!["--no-update-check"], vec![("CRUCIBLE_UPDATE_CHECK", "1")], true),
    ] {
        assert_eq!(startup_options(&flags, &env).updates_disabled, Some(disabled));
    }
}

#[test]
fn opt_in_answer_room() {
    assert_eq!(startup_options(&[], &[]).answer_room, None);
    assert_eq!(startup_options(&[], &[("CRUCIBLE_EXACT", "1")]).answer_room, Some(0));
    assert_eq!(startup_options(&["--thinking-answer-room", "0"], &[]).answer_room, Some(0));
    assert_eq!(startup_options(&["--thinking-answer-room", "128"], &[]).answer_room, Some(128));
    assert_eq!(startup_options(&["--thinking-answer-room", "auto"], &[]).answer_room, None);
    assert_eq!(startup_options(&["--thinking-answer-room", "auto"], &[("CRUCIBLE_EXACT", "1")]).answer_room, None);
}

#[test]
fn thinking_loop_guard_defaults_and_exact_bypass() {
    assert_eq!(startup_options(&[], &[]).thinking_loop_guard, Some(true));
    assert_eq!(startup_options(&["--thinking-loop-guard", "off"], &[]).thinking_loop_guard, Some(false));
    assert_eq!(startup_options(&["--thinking-loop-guard", "on"], &[]).thinking_loop_guard, Some(true));
    assert_eq!(startup_options(&[], &[("CRUCIBLE_EXACT", "1")]).thinking_loop_guard, Some(false));
    assert_eq!(
        startup_options(&["--thinking-loop-guard", "on"], &[("CRUCIBLE_EXACT", "1")]).thinking_loop_guard,
        Some(false)
    );
}

#[test]
fn tool_loop_guard_defaults_and_exact_bypass() {
    let guard = |args: &[&str], env: &[(&str, &str)]| startup_options(args, env).tool_loop_guard;
    let exact = [("CRUCIBLE_EXACT", "1")];
    assert_eq!(guard(&[], &[]), Some(true));
    assert_eq!(guard(&["--tool-loop-guard", "on"], &[]), Some(true));
    assert_eq!(guard(&["--tool-loop-guard", "off"], &[]), Some(false));
    assert_eq!(guard(&["--thinking-loop-guard", "off"], &[]), Some(true));
    assert_eq!(guard(&[], &exact), Some(false));
    assert_eq!(guard(&["--tool-loop-guard", "on"], &exact), Some(false));
}

#[test]
fn identity_reports_the_kv_cache_dtype_that_the_engine_reads() {
    let reported = |args: &[&str], env: &[(&str, &str)]| {
        let flags = startup_options(args, env).identity_flags.expect("the start gives the identity flags");
        flags.get("crucible_kv_cache_dtype").and_then(Value::as_str).map(str::to_string)
    };
    assert_eq!(reported(&[], &[]), None);
    for dtype in ["fp16", "q8", "q8-q4_1"] {
        assert_eq!(reported(&["--kv-cache-dtype", dtype], &[]).as_deref(), Some(dtype));
        assert_eq!(reported(&[], &[("CRUCIBLE_QSA_KV_QUANT", dtype)]).as_deref(), Some(dtype));
    }
    assert_eq!(reported(&["--kv-cache-dtype", "q8"], &[("CRUCIBLE_QSA_KV_QUANT", "fp16")]).as_deref(), Some("q8"));
}

#[test]
fn opt_in_tool_call_retry() {
    assert_eq!(startup_options(&[], &[]).tool_call_retry, Some(false));
    assert_eq!(startup_options(&["--tool-call-retry"], &[]).tool_call_retry, Some(true));
}

#[test]
fn opt_in_disk_limits_and_warning() {
    let disk = ["--state-dir", "/cache/states", "--state-disk-max-temp-c", "75", "--cache-idle-minutes", "0"];
    for (value, expected) in [("0", 0), ("300", 300), ("65536", 65536), ("uNLimiTed", -1)] {
        let mut flags = disk.to_vec();
        flags.extend(["--state-disk-write-gib-per-day", value]);
        let spy = startup_options(&flags, &[]);
        assert_eq!(spy.write_budget, Some(expected));
        assert_eq!(spy.max_temp, Some(75));
        assert_eq!(spy.stderr.matches("SSD daily write protection is disabled").count(), usize::from(expected == -1));
    }
    for (flag, value) in [("--state-disk-write-gib-per-day", "-1"), ("--state-disk-write-gib-per-day", "-0"),
        ("--state-disk-write-gib-per-day", "Unlimited!"), ("--state-disk-write-gib-per-day", "65537"),
        ("--state-disk-max-temp-c", "-1"), ("--state-disk-max-temp-c", "-0")] {
        let mut spy = SpyStartup::new(["crucible", "/ckpt", "--state-dir", "/cache/states", flag, value].map(String::from).to_vec());
        assert_eq!(main(&mut spy), Flow::Exit(2), "{}", spy.stderr);
        assert!(spy.stderr.contains(flag), "{}", spy.stderr);
    }
}

#[test]
fn opt_in_qsa_cache_layout() {
    assert_eq!(startup_options(&[], &[]).cache_mib, Some(0));
    assert_eq!(startup_options(&["--serial"], &[]).cache_mib, Some(2048));
    assert_eq!(startup_options(&[], &[("CRUCIBLE_LOOP_ADAPTER", "1")]).cache_mib, Some(2048));
    let short = ["--streams", "2", "--short-streams", "1", "--short-ctx", "32768"];
    assert_eq!(startup_options(&short, &[]).cache_mib, Some(2048));
    assert_eq!(startup_options(&["--conversation-cache-mib", "9700"], &[]).cache_mib, Some(9700));
}

#[test]
fn vision_default_on_no_vision_opt_out_and_body_floor_across_families() {
    // 1. Qwen4 MoE with vision_k6.safetensors: vision auto-enabled, 256 MiB body limit; --no-vision -> 16 MiB floor.
    let q4 = Scratch::new("spy-q4-vis");
    std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(q4.0.join("vision_k6.safetensors"), b"tower").unwrap();
    let q4_s = q4.0.to_string_lossy().into_owned();

    let mut spy_auto = SpyStartup::new(vec!["crucible".into(), q4_s.clone(), "--no-update-check".into()]);
    assert_eq!(main(&mut spy_auto), Flow::Return(0));
    assert!(spy_auto.engine_options.windows(2).any(|w| w == ["--vision", "1"]), "{:?}", spy_auto.engine_options);
    assert_eq!(spy_auto.vision_family.as_deref(), Some("qwen"));
    assert_eq!(spy_auto.service_has_vision, Some(true));
    assert_eq!(spy_auto.service_max_body_mib, Some(256));

    // Explicit --vision remains a valid flag with identical behavior.
    let mut spy_explicit =
        SpyStartup::new(vec!["crucible".into(), q4_s.clone(), "--vision".into(), "--no-update-check".into()]);
    assert_eq!(main(&mut spy_explicit), Flow::Return(0));
    assert_eq!(spy_explicit.service_has_vision, Some(true));
    assert_eq!(spy_explicit.service_max_body_mib, Some(256));

    // Auto-vision accepts --vision-max-pixels without explicit --vision.
    let mut spy_px = SpyStartup::new(vec![
        "crucible".into(),
        q4_s.clone(),
        "--vision-max-pixels".into(),
        "1000000".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut spy_px), Flow::Return(0));
    assert_eq!(spy_px.vision_max_pixels, Some(1_000_000));

    // --no-vision opts out cleanly and sets the text-only body floor to 16 MiB.
    let mut spy_off = SpyStartup::new(vec![
        "crucible".into(),
        q4_s.clone(),
        "--no-vision".into(),
        "--ctx".into(),
        "32768".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut spy_off), Flow::Return(0));
    assert!(!spy_off.engine_options.iter().any(|s| s == "--vision"), "{:?}", spy_off.engine_options);
    assert_eq!(spy_off.service_has_vision, Some(false));
    assert_eq!(spy_off.service_max_body_mib, Some(16));

    // --no-vision rejects --vision-max-pixels and --max-body-mib > 64.
    let mut spy_bad_px = SpyStartup::new(vec![
        "crucible".into(),
        q4_s.clone(),
        "--no-vision".into(),
        "--vision-max-pixels".into(),
        "1000000".into(),
    ]);
    assert_eq!(main(&mut spy_bad_px), Flow::Exit(2));
    let mut spy_bad_body = SpyStartup::new(vec![
        "crucible".into(),
        q4_s.clone(),
        "--no-vision".into(),
        "--max-body-mib".into(),
        "65".into(),
    ]);
    assert_eq!(main(&mut spy_bad_body), Flow::Exit(2));

    // 2. Inkling 2 Mini and Hy4: silent text-only by default (16 MiB body floor); explicit --vision fails closed.
    let ink = Scratch::new("spy-ink");
    std::fs::write(ink.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
    let ink_s = ink.0.to_string_lossy().into_owned();
    let mut spy_ink = SpyStartup::new(vec!["crucible".into(), ink_s.clone(), "--no-update-check".into()]);
    assert_eq!(main(&mut spy_ink), Flow::Return(0));
    assert_eq!(spy_ink.service_has_vision, Some(false));
    assert_eq!(spy_ink.service_max_body_mib, Some(16));
    assert!(!spy_ink.stderr.contains("vision off"), "{}", spy_ink.stderr);
    let mut spy_ink_vis = SpyStartup::new(vec!["crucible".into(), ink_s, "--vision".into()]);
    assert_eq!(main(&mut spy_ink_vis), Flow::Exit(2));
    assert!(spy_ink_vis.stderr.contains("text-only"), "{}", spy_ink_vis.stderr);

    let hy = Scratch::new("spy-hy4");
    std::fs::write(hy.0.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
    std::fs::write(hy.0.join("generation_config.json"), r#"{"temperature":0.9,"top_p":1,"top_k":-1}"#).unwrap();
    let hy_s = hy.0.to_string_lossy().into_owned();
    let mut spy_hy = SpyStartup::new(vec!["crucible".into(), hy_s.clone(), "--no-update-check".into()]);
    assert_eq!(main(&mut spy_hy), Flow::Return(0));
    assert_eq!(spy_hy.service_has_vision, Some(false));
    assert_eq!(spy_hy.service_max_body_mib, Some(16));
    assert!(!spy_hy.stderr.contains("vision off"), "{}", spy_hy.stderr);
    let mut spy_hy_vis = SpyStartup::new(vec!["crucible".into(), hy_s, "--vision".into()]);
    assert_eq!(main(&mut spy_hy_vis), Flow::Exit(2));

    // 3. GLM-5.3-Flash and DeepSeek-V4.1-Flash with vision_config auto-enable vision with 256 MiB body limit.
    let glm = Scratch::new("spy-glm");
    std::fs::write(
        glm.0.join("config.json"),
        r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#,
    )
    .unwrap();
    let mut spy_glm = SpyStartup::new(vec!["crucible".into(), glm.0.to_string_lossy().into_owned(), "--no-update-check".into()]);
    assert_eq!(main(&mut spy_glm), Flow::Return(0));
    assert_eq!(spy_glm.vision_family.as_deref(), Some("glm5next"));
    assert_eq!(spy_glm.service_has_vision, Some(true));
    assert_eq!(spy_glm.service_max_body_mib, Some(256));

    let dsv = Scratch::new("spy-dsv");
    std::fs::write(dsv.0.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
    let mut spy_dsv = SpyStartup::new(vec!["crucible".into(), dsv.0.to_string_lossy().into_owned(), "--no-update-check".into()]);
    assert_eq!(main(&mut spy_dsv), Flow::Return(0));
    assert_eq!(spy_dsv.vision_family.as_deref(), Some("deepseekv41"));
    assert_eq!(spy_dsv.service_has_vision, Some(true));
    assert_eq!(spy_dsv.service_max_body_mib, Some(256));
}

#[test]
fn muse_vision_is_explicit_and_requires_batch_mode() {
    let dir = Scratch::new("muse-vision");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"muse_glimmer","text_config":{},
        "vision_config":{"model_type":"muse_glimmer_vision","patch_size":14,"merge_size":2}}"#).unwrap();
    let path = dir.0.to_string_lossy().into_owned();
    assert_eq!(crate::vision::tower_fault(&dir.0), None);
    assert!(formats::has_runnable_vision_tower(&dir.0));
    assert!(crate::cli::catalog::detect_modifiers(&dir.0, "muse_glimmer").iter().any(|s| s == "--vision"));
    for (flags, enabled) in [(vec![], false), (vec!["--no-vision"], false), (vec!["--vision"], true)] {
        let mut argv = vec!["crucible".into(), path.clone(), "--no-update-check".into(), "--streams".into(), "1".into()];
        argv.extend(flags.into_iter().map(String::from));
        let mut spy = SpyStartup::new(argv);
        assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
        assert_eq!(spy.service_has_vision, Some(enabled));
        assert_eq!(spy.engine_options.windows(2).any(|a| a == ["--vision", "1"]), enabled);
        if enabled {
            assert_eq!(spy.vision_family.as_deref(), Some("muse_glimmer"));
            assert_eq!(spy.vision_max_pixels, Some(4096 * 28 * 28));
        }
    }
    let mut serial = SpyStartup::new(vec!["crucible".into(), path, "--serial".into(), "--vision".into()]);
    assert_eq!(main(&mut serial), Flow::Exit(2));
    assert!(serial.stderr.contains("--streams"), "{}", serial.stderr);
    std::fs::write(dir.0.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    assert_eq!(formats::tower_fault(&dir.0), Some(crate::vision::MUSE_GLIMMER_TOWER_MISSING));
}

#[test]
fn dsv41_expert_stream_options_forward_resolved_store_and_trace() {
    let s = Scratch::new("spy-dsv41-expert");
    std::fs::write(
        s.0.join("config.json"),
        r#"{"model_type":"deepseek_v41","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128}"#,
    )
    .unwrap();
    std::fs::write(s.0.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    let cfg = formats::deepseekv41_config(&s.0).unwrap();
    super::super::uma_fit::write_dsv41_test_sidecar(&s.0, &s.0.join("sidecar"), &cfg, 512);
    let ckpt = s.0.to_string_lossy().into_owned();

    // Relative store path: m.fs anchors it at the process cwd and forwards the resolved path.
    let rel = format!("{}/sidecar", s.0.file_name().unwrap().to_string_lossy());
    let expected_rel = std::env::temp_dir().join(&rel).to_string_lossy().into_owned();
    let mut spy = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--dsv41-expert-cache".into(),
        "512".into(),
        "--dsv41-expert-store".into(),
        rel,
        "--dsv41-expert-trace".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
    assert!(spy.engine_options.windows(2).any(|w| w == ["--dsv41-expert-cache", "512"]), "{:?}", spy.engine_options);
    assert!(
        spy.engine_options.windows(2).any(|w| w[0] == "--dsv41-expert-store" && w[1] == expected_rel),
        "{:?}",
        spy.engine_options
    );
    assert!(spy.engine_options.iter().any(|x| x == "--dsv41-expert-trace"), "{:?}", spy.engine_options);
    let fp_pos = spy
        .engine_options
        .iter()
        .position(|x| x == "--dsv41-expert-fingerprint")
        .expect("verified source fingerprint forwarded to plugin");
    assert_eq!(spy.engine_options[fp_pos + 1].len(), 64);

    // Tilde expansion uses HOME (m.expanduser) before m.fs and validation.
    let mut spy_home = SpyStartup::new(vec![
        "crucible".into(),
        ckpt,
        "--dsv41-expert-cache".into(),
        "512".into(),
        "--dsv41-expert-store".into(),
        "~/sidecar".into(),
        "--no-update-check".into(),
    ])
    .with_home(s.0.to_string_lossy().into_owned());
    assert_eq!(main(&mut spy_home), Flow::Return(0), "{}", spy_home.stderr);
    let expected_home = s.0.join("sidecar").to_string_lossy().into_owned();
    assert!(
        spy_home.engine_options.windows(2).any(|w| w[0] == "--dsv41-expert-store" && w[1] == expected_home),
        "{:?}",
        spy_home.engine_options
    );
}

fn dsv41_stream_fixture(s: &Scratch) -> formats::DeepseekV41Config {
    std::fs::write(
        s.0.join("config.json"),
        r#"{"model_type":"deepseek_v41","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128}"#,
    )
    .unwrap();
    std::fs::write(
        s.0.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.layers.0.ffn.experts.0.w1.weight":"model.safetensors","model.layers.0.attn_norm.weight":"model.safetensors"}}"#,
    )
    .unwrap();
    let header = r#"{"model.layers.0.ffn.experts.0.w1.weight":{"dtype":"BF16","shape":[128,128]},"model.layers.0.attn_norm.weight":{"dtype":"BF16","shape":[128]}}"#;
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend_from_slice(header.as_bytes());
    shard.extend([0, 0]);
    std::fs::write(s.0.join("model.safetensors"), shard).unwrap();
    formats::deepseekv41_config(&s.0).unwrap()
}

#[test]
fn dsv41_zero_config_hashes_once_per_startup() {
    use super::super::uma_fit::{self, HostMemory, MemoryClass};
    use super::super::zero_config;
    let s = Scratch::new("spy-dsv41-single-pass");
    let cfg = dsv41_stream_fixture(&s);
    let store = s.0.join("sidecar");
    uma_fit::write_dsv41_test_sidecar(&s.0, &store, &cfg, 512);
    let expected = uma_fit::dsv41_checkpoint_fingerprint(&s.0);
    let host = HostMemory {
        mem_total_kb: Some(512 << 20),
        mem_available_kb: Some(512 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let argv = vec![
        "crucible".into(),
        s.0.display().to_string(),
        "--dsv41-expert-cache".into(),
        "512".into(),
        "--dsv41-expert-store".into(),
        store.display().to_string(),
        "--no-update-check".into(),
    ];
    let prepare = || zero_config::prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default());
    uma_fit::DSV41_HASH_CALLS.set(0);
    let prepared = prepare().unwrap();
    // Auto-fit must not cache a source digest. Writes through a live shared mapping
    // can change the bytes without changing any of the file timestamps.
    assert_eq!(uma_fit::DSV41_HASH_CALLS.get(), 0);
    let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host.clone());
    assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
    assert_eq!(uma_fit::DSV41_HASH_CALLS.get(), 1);
    assert!(spy.engine_options.windows(2).any(|w| w == ["--dsv41-expert-fingerprint", &expected]));

    // Same-length in-place changes between auto-fit and admission must invalidate the sidecar.
    let stale = prepare().unwrap();
    let path = s.0.join("model.safetensors");
    let mut bytes = std::fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(path, bytes).unwrap();
    let mut spy = SpyStartup::new(stale.argv).with_host_memory(host.clone());
    assert_eq!(main(&mut spy), Flow::Exit(2));
    assert!(spy.stderr.contains("does not match the checkpoint"), "{}", spy.stderr);
    assert!(spy.engine_options.is_empty());
    assert_eq!(uma_fit::DSV41_HASH_CALLS.get(), 2);
}

#[test]
fn direct_text_startup_enforces_uma_fit_and_default_store_strips_trailing_slash() {
    use super::super::uma_fit::{self, HostMemory, MemoryClass};
    let s = Scratch::new("spy-dsv41-text-uma");
    let cfg = dsv41_stream_fixture(&s);
    // Place the sidecar at the default sibling path; --dsv41-expert-store is omitted.
    let sidecar = std::path::PathBuf::from(format!("{}-expert-sidecar", s.0.to_string_lossy()));
    let _ = std::fs::remove_dir_all(&sidecar);
    uma_fit::write_dsv41_test_sidecar(&s.0, &sidecar, &cfg, 512);
    let ckpt = format!("{}/", s.0.to_string_lossy());

    let host = HostMemory {
        mem_total_kb: Some((110u64 << 30) / 1024),
        mem_available_kb: Some((110u64 << 30) / 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    // A 256 GiB streaming cache exceeds 110 GiB available RAM and must be refused even text-only.
    let mut spy = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--dsv41-expert-cache".into(),
        "262144".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(host);
    assert_eq!(main(&mut spy), Flow::Exit(2), "{}", spy.stderr);
    assert!(spy.stderr.contains("UMA memory fit refused"), "{}", spy.stderr);
    assert!(!spy.engine_options.iter().any(|o| o == "--dsv41-expert-store"), "{:?}", spy.engine_options);

    // The same trailing-slash checkpoint and 512 MiB cache pass with a generous host.
    let host = HostMemory {
        mem_total_kb: Some((512u64 << 30) / 1024),
        mem_available_kb: Some((512u64 << 30) / 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let mut spy_ok = SpyStartup::new(vec![
        "crucible".into(),
        ckpt,
        "--dsv41-expert-cache".into(),
        "512".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(host);
    assert_eq!(main(&mut spy_ok), Flow::Return(0), "{}", spy_ok.stderr);
    let _ = std::fs::remove_dir_all(&sidecar);
}

#[test]
fn kv_shrink_options_reach_the_engine_and_reject_invalid_values() {
    let q4 = Scratch::new("spy-kv-shrink");
    std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let spy = |extra: &[&str]| {
        let mut argv = vec!["crucible".into(), q4.0.to_string_lossy().into_owned(), "--no-update-check".into()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        SpyStartup::new(argv)
    };
    let idle = "--kv-idle-shrink-seconds";
    let floor = "--kv-min-segments";
    let cold = "--kv-cold-max-idle-seconds";
    let mut defaults = spy(&[]);
    assert_eq!(main(&mut defaults), Flow::Return(0));
    assert!(!defaults.engine_options.iter().any(|s| s == idle || s == floor || s == cold));
    let mut looped = spy(&[idle, "0"]).with_env("CRUCIBLE_LOOP_ADAPTER", "adapter");
    assert_ne!(main(&mut looped), Flow::Return(0));
    assert!(looped.stderr.contains("require a paged KV pool"));
    let mut auto = spy(&[floor, "0"]);
    assert_eq!(main(&mut auto), Flow::Return(0));
    assert_eq!(auto.engine_options, defaults.engine_options);
    for negative_zero in ["-0", "-0.0"] {
        let mut custom = spy(&[idle, negative_zero]);
        assert_eq!(main(&mut custom), Flow::Return(0), "{}", custom.stderr);
        assert!(custom.engine_options.windows(2).any(|w| w == [idle, "0"]), "{:?}", custom.engine_options);
    }
    for seconds in ["0", "3.25"] {
        let mut custom = spy(&[idle, seconds, floor, "4"]);
        assert_eq!(main(&mut custom), Flow::Return(0));
        assert!(custom.engine_options.windows(2).any(|w| w == [idle, seconds]));
        assert!(custom.engine_options.windows(2).any(|w| w == [floor, "4"]));
    }
    let mut aged = spy(&[cold, "600"]);
    assert_eq!(main(&mut aged), Flow::Return(0), "{}", aged.stderr);
    assert!(aged.engine_options.windows(2).any(|w| w == [cold, "600"]), "{:?}", aged.engine_options);
    // 0 is the default and stays out of the command line of older plugins.
    let mut off = spy(&[cold, "0", idle, "0"]);
    assert_eq!(main(&mut off), Flow::Return(0), "{}", off.stderr);
    assert!(!off.engine_options.iter().any(|s| s == cold));
    let mut no_contraction = spy(&[cold, "600", idle, "0"]);
    assert_ne!(main(&mut no_contraction), Flow::Return(0));
    assert!(no_contraction.stderr.contains("needs idle contraction"), "{}", no_contraction.stderr);
    for bad in [
        [cold, "-1"],
        [cold, "nan"],
        [idle, "-1"],
        [idle, "nan"],
        [idle, "inf"],
        [idle, "1e999"],
        [floor, "-1"],
        [floor, "4294967296"],
    ] {
        let mut invalid = spy(&bad);
        assert_ne!(main(&mut invalid), Flow::Return(0), "{bad:?}");
        assert!(invalid.engine_options.is_empty());
    }
}

#[test]
fn serial_glm_rejects_paged_kv_controls() {
    let glm = Scratch::new("spy-serial-glm");
    std::fs::write(glm.0.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    for (flag, value) in
        [("--kv-idle-shrink-seconds", "0"), ("--kv-cold-max-idle-seconds", "600"), ("--kv-min-segments", "1")]
    {
        let mut spy = SpyStartup::new(vec![
            "crucible".into(), glm.0.to_string_lossy().into_owned(), "--no-update-check".into(),
            "--serial".into(), flag.into(), value.into(),
        ]);
        assert_ne!(main(&mut spy), Flow::Return(0));
        assert!(spy.stderr.contains("require a paged KV pool"), "{}", spy.stderr);
    }
}

#[test]
fn memory_reserve_gib_sets_both_reserves_and_respects_specific_overrides() {
    let q4 = Scratch::new("spy-mem-res");
    std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let q4_s = q4.0.to_string_lossy().into_owned();

    let mut s1 = SpyStartup::new(vec![
        "crucible".into(),
        q4_s.clone(),
        "--memory-reserve-gib".into(),
        "12".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut s1), Flow::Return(0));
    assert!(s1.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "12288"]), "{:?}", s1.engine_options);
    assert!(s1.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]), "{:?}", s1.engine_options);

    // Specific --host-reserve-mib / --admission-reserve-mib override --memory-reserve-gib individually.
    let mut s2 = SpyStartup::new(vec![
        "crucible".into(),
        q4_s.clone(),
        "--memory-reserve-gib".into(),
        "12".into(),
        "--host-reserve-mib".into(),
        "10240".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut s2), Flow::Return(0));
    assert!(s2.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "10240"]), "{:?}", s2.engine_options);
    assert!(s2.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]), "{:?}", s2.engine_options);

    let mut s3 = SpyStartup::new(vec![
        "crucible".into(),
        q4_s.clone(),
        "--memory-reserve-gib".into(),
        "12".into(),
        "--conversation-cache-mib".into(),
        "0".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut s3), Flow::Return(0));
    assert!(s3.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "12288"]), "{:?}", s3.engine_options);
    assert!(s3.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]), "{:?}", s3.engine_options);

    // Out-of-range and --serial are rejected cleanly.
    for bad in [
        vec!["crucible".into(), q4_s.clone(), "--memory-reserve-gib".into(), "0".into()],
        vec!["crucible".into(), q4_s.clone(), "--memory-reserve-gib".into(), "129".into()],
        vec!["crucible".into(), q4_s, "--serial".into(), "--memory-reserve-gib".into(), "8".into()],
    ] {
        let mut sb = SpyStartup::new(bad);
        assert_eq!(main(&mut sb), Flow::Exit(2));
    }
}

fn qsa_checkpoint(tag: &str, model: &str, weights_gib: u64) -> Scratch {
    let dir = Scratch::new(tag);
    let config = format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#);
    std::fs::write(dir.0.join("config.json"), config).unwrap();
    let index = format!(r#"{{"metadata":{{"total_size":{}}}}}"#, weights_gib << 30);
    std::fs::write(dir.0.join("model.safetensors.index.json"), index).unwrap();
    std::fs::File::create(dir.0.join("ngram_embedding.safetensors")).unwrap().set_len(10 << 30).unwrap();
    std::fs::write(dir.0.join("vision_k6.safetensors"), [0; 4096]).unwrap();
    dir
}

#[test]
fn lora_direct_start_checks_the_same_memory_boundary_and_requires_valid_files_without_a_probe() {
    use crate::cli::moe_fit::MoeFit;
    use crate::cli::uma_fit::{self, HostMemory, MemoryClass, QsaLayout};
    let dir = crate::testkit::TestDir::checkpoint("lora-direct", FamilyId::FlashNext);
    dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":21474836480}}"#);
    let adapter = dir.0.join("adapter");
    std::fs::create_dir(&adapter).unwrap();
    let flag = format!("--lora={}", adapter.display());
    let args = ["crucible-server", dir.0.to_str().unwrap(), "--no-update-check", "--no-vision", "--ctx=8192",
        "--mtp-window=0", "--prefill=0", "--conversation-cache-mib=2048", "--host-reserve-mib=8192"].map(String::from);
    let mut invalid = SpyStartup::new(args.to_vec());
    invalid.argv.push(flag.clone());
    assert_eq!(main(&mut invalid), Flow::Exit(2));
    assert!(invalid.stderr.contains("--lora"));
    uma_fit::lora_tests::write_gate(&adapter, false);
    let base = MoeFit::resolve(None, Some(0), false);
    let (fp, storage, moe) = uma_fit::measure_checkpoint_for_run(&dir.0, 0, None, base, false, None).unwrap();
    for serial in [false, true] {
        let layout = QsaLayout { streams: 1, ctx: 8192, reserve_mib: 8192, cache_mib: 2048,
            static_backend: serial, ..Default::default() };
        let bytes = layout.budget(&dir.0, &fp, storage, moe).total();
        let host = HostMemory { mem_total_kb: Some(128 << 20), mem_available_kb: Some(120 << 20),
            hard_cap_kb: Some(bytes.div_ceil(1024)), kfd_gfx: vec![], class: MemoryClass::Full128G };
        let mut argv = args.to_vec();
        if serial { argv.push("--serial".into()); }
        let mut stock = SpyStartup::new(argv.clone()).with_host_memory(host.clone());
        assert_eq!(main(&mut stock), Flow::Return(0), "{}", stock.stderr);
        argv.push(flag.clone());
        let mut adapted = SpyStartup::new(argv).with_host_memory(host);
        assert_eq!(main(&mut adapted), Flow::Exit(2), "{}", adapted.stderr);
        assert!(adapted.stderr.contains("UMA memory fit"), "{}", adapted.stderr);
    }
}

#[test]
fn opt_in_unknown_family_keeps_a_valid_preflight_layout() {
    use super::super::uma_fit::{HostMemory, MemoryClass};
    let dir = qsa_checkpoint("fallback", "qwen3_next", 20);
    let host = HostMemory {
        mem_total_kb: Some(94 << 20), mem_available_kb: None, hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Mid96G,
    };
    replay_qsa(&dir.0, &host, &["--no-vision"]).unwrap();
}

fn replay_qsa(dir: &Path, host: &super::super::uma_fit::HostMemory, extra: &[&str]) -> Result<(), String> {
    let mut argv = ["crucible", "--offline", "--no-state-dir", dir.to_str().unwrap()].map(String::from).to_vec();
    argv.extend(extra.iter().map(|s| s.to_string()));
    let prepared = super::super::zero_config::prepare_serve_with(
        &argv, Some("1"), host, &Default::default(), &Default::default(),
    )?;
    let mut spy = SpyStartup::new(prepared.argv).with_env("CRUCIBLE_PLE_HOST", "1").with_host_memory(host.clone());
    assert_eq!(main(&mut spy), Flow::Return(0), "{:?}: {}", spy.argv, spy.stderr);
    Ok(())
}

proptest::proptest! {
    #[test]
    fn qsa_replay_admitted_layouts_across_host_and_device_limits(
        flash: bool, weights in 16u64..=92, total in 88u64..=128, free in 20u64..=128,
        cap in proptest::option::of(20u64..=128), vision: bool,
        streams in proptest::prop_oneof![1i64..=16, 17i64..=65536],
        ctx in 4096..=262_144i64, reserve in 1..=20i64, floor in 0..=32u64,
    ) {
        use super::super::uma_fit::{classify_mem_kb, HostMemory};
        let model = if flash { "qwen4_exp" } else { "qwen4_moe" };
        let dir = qsa_checkpoint("qsa-replay-grid", model, weights);
        let total = Some(total << 20);
        let host = HostMemory {
            mem_total_kb: total, mem_available_kb: Some(free << 20), hard_cap_kb: cap.map(|gib| gib << 20),
            kfd_gfx: vec![], class: classify_mem_kb(total),
        };
        let result = replay_qsa(&dir.0, &host, &[
            if vision { "--vision" } else { "--no-vision" }, &format!("--streams={streams}"),
            &format!("--ctx={ctx}"), &format!("--admission-reserve-mib={}", reserve * 1024),
            &format!("--kv-min-segments={floor}"),
        ]);
        if let Err(error) = result {
            proptest::prop_assert!(error.contains("UMA memory fit"), "{}", error);
        }
    }
}

#[test]
fn qsa_replay_flash_next_128g() {
    use super::super::uma_fit::{HostMemory, MemoryClass};
    let host = HostMemory {
        mem_total_kb: Some(131_156_768), mem_available_kb: Some(120 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    for weights in 90..=92 {
        let dir = qsa_checkpoint("flash-next", "qwen4_exp", weights);
        replay_qsa(&dir.0, &host, &[]).unwrap();
    }
}

#[test]
fn qsa_replay_flash_next_96g() {
    use super::super::uma_fit::{HostMemory, MemoryClass};
    let host = HostMemory {
        mem_total_kb: Some(93 << 20), mem_available_kb: Some(88 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Mid96G,
    };
    let dir = qsa_checkpoint("flash-next-96g", "qwen4_exp", 70);
    replay_qsa(&dir.0, &host, &[]).unwrap();
}

#[test]
fn dflash_and_no_ple_qsa_replay_match_both_phases_in_run_main() {
    use super::super::uma_fit::{HostMemory, MemoryClass};

    // Repro 1 (R2-H1): 96 GB Inkling 2 with --dflash and no --conversation-cache-mib must not self-refuse in run::main.
    let ink = Scratch::new("inkling-dflash-replay-96g");
    std::fs::write(ink.0.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
    std::fs::write(ink.0.join("model.safetensors.index.json"), format!(r#"{{"metadata":{{"total_size":{}}}}}"#, 14u64 << 30)).unwrap();
    let host_96 = HostMemory {
        mem_total_kb: Some(93 << 20), mem_available_kb: Some(88 << 20),
        hard_cap_kb: None, kfd_gfx: vec!["gfx1151".into()], class: MemoryClass::Mid96G,
    };
    let ink_s = ink.0.to_str().unwrap();
    for streams in ["1", "2"] {
        let argv = [
            "crucible",
            "--offline",
            "--no-state-dir",
            ink_s,
            "--dflash",
            ink_s,
            "--dflash-tree",
            "--streams",
            streams,
        ]
        .map(String::from);
        let prepared = super::super::zero_config::prepare_serve_with(
            &argv,
            None,
            &host_96,
            &Default::default(),
            &Default::default(),
        )
        .unwrap();
        let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host_96.clone());
        let flow = main(&mut spy);
        assert_eq!(flow, Flow::Return(0), "{}", spy.stderr);
        assert_eq!(spy.backend_step_width, Some(1));
        assert!(spy.engine_options.iter().any(|o| o == "--dflash-tree"));
    }
    let argv = ["crucible", "--offline", "--no-state-dir", ink_s, "--dflash", ink_s].map(String::from);
    let prepared = super::super::zero_config::prepare_serve_with(&argv, None, &host_96, &Default::default(), &Default::default()).unwrap();
    assert!(prepared.argv.iter().any(|a| a == "--conversation-cache-mib"), "{:?}", prepared.argv);
    let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host_96.clone());
    assert_eq!(main(&mut spy), Flow::Return(0), "{:?}: {}", spy.argv, spy.stderr);

    // Repro 3 (R2-H1): busy 96 GB Qwen4 MoE with --dflash and no --conversation-cache-mib must not self-refuse in run::main.
    let q4 = qsa_checkpoint("qwen4-dflash-replay-busy-96g", "qwen4_moe", 24);
    let host_busy_96 = HostMemory {
        mem_total_kb: Some(93 << 20), mem_available_kb: Some(42 << 20),
        hard_cap_kb: None, kfd_gfx: vec!["gfx1151".into()], class: MemoryClass::Mid96G,
    };
    let q4_s = q4.0.to_str().unwrap();
    replay_qsa(&q4.0, &host_busy_96, &["--dflash", q4_s]).unwrap();

    // Repro M1: 128 GB qwen4_exp 93 GiB without a PLE sidecar must step down cleanly instead of over-committing 2 full + 2 short.
    let fn_no_ple = Scratch::new("flash-next-93g-no-ple");
    std::fs::write(fn_no_ple.0.join("config.json"), r#"{"model_type":"qwen4_exp","hidden_size":2048}"#).unwrap();
    std::fs::write(
        fn_no_ple.0.join("model.safetensors.index.json"),
        format!(r#"{{"metadata":{{"total_size":{}}}}}"#, 93u64 << 30),
    ).unwrap();
    let host_128 = HostMemory {
        mem_total_kb: Some(131_156_768), mem_available_kb: Some(120 << 20),
        hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    replay_qsa(&fn_no_ple.0, &host_128, &[]).unwrap();
}

#[test]
fn qsa_replay_colocated_vision() {
    use super::super::uma_fit::{HostMemory, MemoryClass};
    let host = HostMemory {
        mem_total_kb: Some(128 << 20), mem_available_kb: Some(55 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    let dir = qsa_checkpoint("colocated-55", "qwen4_moe", 20);
    replay_qsa(&dir.0, &host, &["--streams=3", "--ctx=524288", "--vision", "--fit=off",
        "--admission-reserve-mib=20480"]).unwrap();
}

#[test]
fn qsa_replay_hard_caps_limit_cache_and_reject_oversized_text() {
    use super::super::uma_fit;
    let dir = qsa_checkpoint("qsa-hard-cap", "qwen4_moe", 27);
    let root = &dir.0;
    std::fs::write(root.join("meminfo"), "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\n").unwrap();
    let group = root.join("fs/cgroup");
    let dev = root.join("class/drm/card0/device");
    for path in [root.join("self"), group.clone(), dev.clone()] {
        std::fs::create_dir_all(path).unwrap();
    }
    std::fs::write(root.join("self/cgroup"), "0::/\n").unwrap();
    for (max, gtt) in [(60u64, 90u64), (90, 60)] {
        std::fs::write(group.join("memory.max"), (max << 30).to_string()).unwrap();
        std::fs::write(group.join("memory.current"), (10u64 << 30).to_string()).unwrap();
        std::fs::write(dev.join("mem_info_gtt_total"), (gtt << 30).to_string()).unwrap();
        std::fs::write(dev.join("mem_info_gtt_used"), (10u64 << 30).to_string()).unwrap();
        let host = uma_fit::probe_host(root, root);
        // At 50 GiB, the joined prefill copy can force a narrower step. Keep the context.
        replay_qsa(root, &host, &["--streams=65536", "--ctx=262144"]).unwrap();
        replay_qsa(root, &host, &["--streams=2", "--ctx=262144", "--mtp-window=4096"]).unwrap();
        if crate::cli::stage_fit::uses_paged_cut(None) {
            let err = replay_qsa(root, &host, &["--streams=2", "--ctx=262144"]).unwrap_err();
            assert!(err.contains("50.0 GiB budget"), "{err}");
        }
        let err = replay_qsa(root, &host, &["--no-vision", "--conversation-cache-mib=16384"]).unwrap_err();
        assert!(err.contains("50.0 GiB budget"), "{err}");
        assert_eq!(uma_fit::effective_budget_bytes(&host), Some(50 << 30));
    }
}

#[test]
fn qsa_pool_admits_colocated_vision_but_static_slots_exceed_budget() {
    use super::super::uma_fit::{HostMemory, MemoryClass};
    let dir = Scratch::new("qsa-colocated");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    // The synthetic EXL3 index from #210 lets this test compare both backends without loading weights.
    std::fs::write(
        dir.0.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":16299065344},"weight_map":{"model.language_model.layers.0.linear_attn.in_proj_qkv.trellis":"model.safetensors"}}"#,
    ).unwrap();
    std::fs::write(dir.0.join("vision_k6.safetensors"), [0; 4096]).unwrap();
    std::fs::write(dir.0.join("ngram_embedding.safetensors"), [0; 64]).unwrap();
    let serve = |fit: &str, available: u64| {
        let argv = [
            "crucible-server", dir.0.to_str().unwrap(), "--ctx", "524288", "--streams", "3", "--vision",
            "--conversation-cache-mib", "9700", "--host-reserve-mib", "14336", "--fit", fit, "--no-update-check",
        ];
        SpyStartup::new(argv.map(String::from).to_vec()).with_env("CRUCIBLE_PLE_HOST", "1").with_host_memory(HostMemory {
            mem_total_kb: Some(128 << 20), mem_available_kb: Some(available << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Full128G,
        })
    };
    // Exact mode uses the FP32 indexer pool and omits the EXL3 head screen.
    let narrow = std::env::var("CRUCIBLE_SPEC_SPAN").as_deref() == Ok("8");
    let (paged_need, static_need) = if std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1") {
        (if narrow { "needs 54.6 GiB" } else { "needs 54.7 GiB" }, "needs 75.9 GiB")
    } else {
        let cut = crate::cli::stage_fit::uses_paged_cut(None);
        (if narrow && !cut { "needs 54.4 GiB" } else { "needs 54.5 GiB" }, "needs 75.0 GiB")
    };
    for fit in ["off", "auto"] {
        let mut spy = serve(fit, 64);
        assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
        assert_eq!(spy.service_has_vision, Some(true));
        let mut tight = serve(fit, 49);
        assert_eq!(main(&mut tight), Flow::Exit(2));
        for part in [paged_need, "weights", "shared KV pool (1x ctx)", "cache 9700 MiB", "reserve 14336 MiB"] {
            assert!(tight.stderr.contains(part), "{}", tight.stderr);
        }
    }
    let mut fixed = serve("off", 64).with_env("CRUCIBLE_LOOP_ADAPTER", "adapter");
    assert_eq!(main(&mut fixed), Flow::Exit(2));
    assert!(fixed.stderr.contains(static_need) && fixed.stderr.contains("static KV"), "{}", fixed.stderr);
}

#[test]
fn qsa_serial_and_short_slots_keep_static_kv_across_families() {
    use super::super::uma_fit::{HostMemory, MemoryClass};
    let dir = Scratch::new("qsa-backends");
    std::fs::write(dir.0.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":21474836480}}"#).unwrap();
    std::fs::write(dir.0.join("vision_k6.safetensors"), [0; 4096]).unwrap();
    let serve = |extra: &[&str], gib: u64| {
        let mut argv = vec!["crucible-server", dir.0.to_str().unwrap(), "--ctx", "524288", "--vision", "--no-update-check"];
        argv.extend_from_slice(extra);
        SpyStartup::new(argv.into_iter().map(String::from).collect()).with_host_memory(HostMemory {
            mem_total_kb: Some(gib << 20), mem_available_kb: None, hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Small,
        })
    };
    for config in [
        r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
        r#"{"model_type":"qwen4_exp","hidden_size":2560}"#,
        r#"{"model_type":"qwen4","num_hidden_layers":40,"indexer_head_dim":256}"#,
    ] {
        std::fs::write(dir.0.join("config.json"), config).unwrap();
        let mut paged = serve(&["--streams", "3", "--conversation-cache-mib", "9700", "--host-reserve-mib", "14336"], 68);
        assert_eq!(main(&mut paged), Flow::Return(0), "{config}: {}", paged.stderr);
        let mut short = serve(&["--streams", "3", "--short-streams", "1", "--short-ctx", "262144",
            "--conversation-cache-mib", "9700", "--host-reserve-mib", "14336"], 68);
        let mut serial = serve(&["--serial"], 32);
        for fixed in [&mut short, &mut serial] {
            assert_eq!(main(fixed), Flow::Exit(2), "{config}: {}", fixed.stderr);
            assert!(fixed.stderr.contains("static KV"), "{config}: {}", fixed.stderr);
        }
    }
}

#[test]
fn direct_run_main_degrades_auto_vision_across_non_nemochonk_families_and_serial() {
    use super::super::moe_fit::MoeFit;
    use super::super::uma_fit::{self, HostMemory, MemoryClass};
    let host_kb = |bytes: u64, class: MemoryClass| HostMemory {
        mem_total_kb: Some(bytes / 1024),
        mem_available_kb: Some(bytes / 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class,
    };

    // 1. Qwen4 MoE (batch + --serial): degrades gracefully on tight host, refuses explicit --vision / vision flags,
    //    and refuses without VISION_DEGRADED_NOTE when even text-only overflows.
    let q4 = Scratch::new("h2-q4");
    std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(q4.0.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
    std::fs::write(q4.0.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
    let q4_s = q4.0.to_string_lossy().into_owned();
    let (fp_txt, st_txt, moe_txt) = uma_fit::measure_checkpoint_for_run(
        &q4.0,
        crate::request::default_mtp_window(true),
        None,
        MoeFit::resolve(None, None, false),
        false,
        None,
    )
    .unwrap();
    let text_need_1 = uma_fit::QsaLayout {
        streams: 1, ctx: 262_144, cache_mib: 2048, reserve_mib: 8192, ..Default::default()
    }.budget(&q4.0, &fp_txt, st_txt, moe_txt).total();
    let tight_q4 = host_kb(text_need_1 + (64 << 20), MemoryClass::Small);
    let mut spy_q4 = SpyStartup::new(vec![
        "crucible-server".into(),
        q4_s.clone(),
        "--streams".into(),
        "1".into(),
        "--ctx".into(),
        "262144".into(),
        "--conversation-cache-mib".into(),
        "2048".into(),
        "--host-reserve-mib".into(),
        "8192".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(tight_q4.clone());
    assert_eq!(main(&mut spy_q4), Flow::Return(0));
    assert_eq!(spy_q4.service_has_vision, Some(false));
    assert!(spy_q4.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_q4.stderr);

    // One 262144-token stream already budgets 16 segments. The 17th exceeds the 64 MiB margin.
    let mut floor_args = spy_q4.argv.clone();
    floor_args.extend(["--kv-min-segments".into(), "17".into()]);
    let mut floor = SpyStartup::new(floor_args).with_host_memory(tight_q4.clone());
    assert_ne!(main(&mut floor), Flow::Return(0));
    assert!(floor.stderr.contains("UMA memory fit"), "{}", floor.stderr);

    // --serial mode also degrades auto-vision on tight UMA.
    let text_need_serial = uma_fit::QsaLayout {
        streams: 1, ctx: 262_144, static_backend: true, reserve_mib: 6144, cache_mib: 2048, ..Default::default()
    }.budget(&q4.0, &fp_txt, st_txt, moe_txt).total();
    let tight_serial = host_kb(text_need_serial + (64 << 20), MemoryClass::Small);
    let mut spy_ser = SpyStartup::new(vec![
        "crucible-server".into(),
        q4_s.clone(),
        "--serial".into(),
        "--ctx".into(),
        "262144".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(tight_serial);
    assert_eq!(main(&mut spy_ser), Flow::Return(0));
    assert_eq!(spy_ser.service_has_vision, Some(false));
    assert!(spy_ser.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_ser.stderr);

    // Explicit --vision, --vision-max-pixels, and --max-body-mib 128 fail closed with NO VISION_DEGRADED_NOTE (H1 + M1).
    for extra in [
        vec!["--vision"],
        vec!["--vision-max-pixels", "1000000"],
        vec!["--max-body-mib", "128"],
    ] {
        let mut argv = vec![
            "crucible-server",
            &q4_s,
            "--streams",
            "1",
            "--ctx",
            "262144",
            "--conversation-cache-mib",
            "2048",
            "--host-reserve-mib",
            "8192",
            "--no-update-check",
        ];
        argv.extend(extra);
        let mut spy_fail = SpyStartup::new(argv.into_iter().map(String::from).collect())
            .with_host_memory(tight_q4.clone());
        assert_eq!(main(&mut spy_fail), Flow::Exit(2));
        assert!(!spy_fail.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_fail.stderr);
    }

    // Impossible host (even text-only does not fit): fails closed with NO VISION_DEGRADED_NOTE (M2).
    let tiny = host_kb(16u64 << 30, MemoryClass::Small);
    let mut spy_tiny = SpyStartup::new(vec![
        "crucible-server".into(),
        q4_s,
        "--streams".into(),
        "1".into(),
        "--ctx".into(),
        "262144".into(),
        "--conversation-cache-mib".into(),
        "2048".into(),
        "--host-reserve-mib".into(),
        "8192".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(tiny);
    assert_eq!(main(&mut spy_tiny), Flow::Exit(2));
    assert!(!spy_tiny.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_tiny.stderr);

    // 2. Flash-Next direct start degrades auto-vision on tight host.
    let fn_dir = Scratch::new("h2-fn");
    std::fs::write(fn_dir.0.join("config.json"), r#"{"model_type":"qwen4_exp","hidden_size":2560}"#).unwrap();
    std::fs::write(fn_dir.0.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#)
        .unwrap();
    std::fs::write(fn_dir.0.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
    let (fp_fn, st_fn, moe_fn) = uma_fit::measure_checkpoint_for_run(
        &fn_dir.0,
        crate::request::default_mtp_window(false),
        None,
        MoeFit::resolve(None, None, false),
        false,
        None,
    )
    .unwrap();
    let fn_need = uma_fit::QsaLayout {
        streams: 1, ctx: 262_144, cache_mib: 2048, reserve_mib: 8192, ..Default::default()
    }.budget(&fn_dir.0, &fp_fn, st_fn, moe_fn).total();
    let mut spy_fn = SpyStartup::new(vec![
        "crucible-server".into(),
        fn_dir.0.to_string_lossy().into_owned(),
        "--streams".into(),
        "1".into(),
        "--ctx".into(),
        "262144".into(),
        "--conversation-cache-mib".into(),
        "2048".into(),
        "--host-reserve-mib".into(),
        "8192".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(host_kb(fn_need + (64 << 20), MemoryClass::Small));
    assert_eq!(main(&mut spy_fn), Flow::Return(0));
    assert_eq!(spy_fn.service_has_vision, Some(false));
    assert!(spy_fn.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_fn.stderr);

    // 3. GLM-5.3-Flash direct start degrades auto-vision when 2x524K fits text-only but not vision.
    let glm = Scratch::new("h2-glm");
    std::fs::write(
        glm.0.join("config.json"),
        r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#,
    )
    .unwrap();
    std::fs::write(
        glm.0.join("model.safetensors.index.json"),
        format!(
            r#"{{"metadata":{{"total_size":{}}},"weight_map":{{"model.embed_tokens.weight":"missing.safetensors","model.visual.patch_embed.proj.weight":"missing.safetensors"}}}}"#,
            101_300_000_000u64
        ),
    )
    .unwrap();
    let glm_cfg = formats::glm5next_config(&glm.0).unwrap();
    let glm_text_need = memory_fit::glm5next_layout_fits_uma(
        u64::MAX,
        101_300_000_000u64,
        (uma_fit::reserve_mib_for_class(MemoryClass::Full128G) as u64) << 20,
        &glm_cfg,
        2,
        524_288,
        0,
        0,
        2048,
        memory_fit::GlmRun { prefill: 0, mtp: true, vision: false, ..Default::default() },
    )
    .unwrap();
    let mut spy_glm = SpyStartup::new(vec![
        "crucible-server".into(),
        glm.0.to_string_lossy().into_owned(),
        "--streams".into(),
        "2".into(),
        "--ctx".into(),
        "524288".into(),
        "--conversation-cache-mib".into(),
        "2048".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(host_kb(glm_text_need + (64 << 20), MemoryClass::Full128G));
    assert_eq!(main(&mut spy_glm), Flow::Return(0));
    assert_eq!(spy_glm.service_has_vision, Some(false));
    assert!(spy_glm.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_glm.stderr);

    // 4. DeepSeek-V4.1-Flash direct start degrades auto-vision on tight host where text-only fits.
    let dsv = Scratch::new("h2-dsv");
    std::fs::write(dsv.0.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
    std::fs::write(
        dsv.0.join("model.safetensors.index.json"),
        format!(
            r#"{{"metadata":{{"total_size":{}}},"weight_map":{{"model.embed_tokens.weight":"missing.safetensors","vision.patch_embed.proj.weight":"missing.safetensors"}}}}"#,
            108u64 << 30
        ),
    )
    .unwrap();
    let dsv_cfg = formats::deepseekv41_config(&dsv.0).unwrap();
    let dsv_text_need = memory_fit::deepseekv41_layout_fits_uma_with_vision(
        u64::MAX,
        108u64 << 30,
        6144u64 << 20,
        &dsv_cfg,
        2,
        262_144,
        0,
        0,
        2048,
        0,
        true,
        false,
    )
    .unwrap();
    let mut spy_dsv = SpyStartup::new(vec![
        "crucible-server".into(),
        dsv.0.to_string_lossy().into_owned(),
        "--streams".into(),
        "2".into(),
        "--ctx".into(),
        "262144".into(),
        "--conversation-cache-mib".into(),
        "2048".into(),
        "--no-update-check".into(),
    ])
    .with_host_memory(host_kb(dsv_text_need + (64 << 20), MemoryClass::Full128G));
    assert_eq!(main(&mut spy_dsv), Flow::Return(0));
    assert_eq!(spy_dsv.service_has_vision, Some(false));
    assert!(spy_dsv.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_dsv.stderr);

    // A single segment holds one 256K DeepSeek context. An explicit floor of one frees 222.5 MiB.
    let mut single = spy_dsv.argv.clone();
    single.extend(["--kv-min-segments".into(), "1".into(), "--no-vision".into()]);
    let mut single = SpyStartup::new(single)
        .with_host_memory(host_kb(dsv_text_need - (128 << 20), MemoryClass::Full128G));
    assert_eq!(main(&mut single), Flow::Return(0), "{}", single.stderr);

    // Both fits include the context floor already. One more segment exceeds the 64 MiB margin.
    for (mut spy, segments) in [(spy_glm, "17"), (spy_dsv, "3")] {
        spy.argv.extend(["--kv-min-segments".into(), segments.into()]);
        spy.stderr.clear();
        assert_ne!(main(&mut spy), Flow::Return(0));
        assert!(spy.stderr.contains("UMA memory fit"), "{}", spy.stderr);
    }
}

#[test]
fn deepseekv41_host_reserve_allowed_with_zero_cache_and_injected_on_stepdown() {
    use super::super::uma_fit::{HostMemory, MemoryClass};
    use super::super::zero_config;

    let dsv = Scratch::new("r3-h1-dsv");
    std::fs::write(dsv.0.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
    let weights_tight: u64 = 112u64 << 30; // Fits 1 x 1M at cache=0 (~121.5 GiB <= 121.6 GiB), exceeds at cache=1024
    std::fs::write(
        dsv.0.join("model.safetensors.index.json"),
        format!(
            r#"{{"metadata":{{"total_size":{weights_tight}}},"weight_map":{{"model.embed_tokens.weight":"missing.safetensors"}}}}"#,
        ),
    )
    .unwrap();

    // Repro A: explicit --streams 1 --ctx 1048576 --host-reserve-mib 6144 when cache steps down to 0.
    let host = HostMemory {
        mem_total_kb: Some(128 * 1024 * 1024),
        mem_available_kb: Some(124_500 * 1024),
        hard_cap_kb: None,
        class: MemoryClass::Full128G,
        kfd_gfx: vec![],
    };
    let argv_a = vec![
        "crucible-server".into(),
        dsv.0.to_string_lossy().into_owned(),
        "--streams".into(),
        "1".into(),
        "--ctx".into(),
        "1048576".into(),
        "--host-reserve-mib".into(),
        "6144".into(),
        "--no-update-check".into(),
    ];
    let hf_opts = super::super::hf_hub::HfOptions { offline: true, ..Default::default() };
    let mtp_opts = super::super::mtp_fetch::MtpFetchOptions { offline: true, ..Default::default() };
    let prep_a = zero_config::prepare_serve_with(&argv_a, None, &host, &hf_opts, &mtp_opts).unwrap();
    assert!(prep_a.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep_a.argv);
    let mut spy_a = SpyStartup::new(prep_a.argv.clone()).with_host_memory(host.clone());
    assert_eq!(main(&mut spy_a), Flow::Return(0), "stderr={}", spy_a.stderr);
    assert!(
        spy_a.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "6144"]),
        "{:?}",
        spy_a.engine_options
    );

    // Repro B: without explicit --host-reserve-mib, step-down to cache=0 must still inject --host-reserve-mib 6144.
    let argv_b = vec![
        "crucible-server".into(),
        dsv.0.to_string_lossy().into_owned(),
        "--streams".into(),
        "1".into(),
        "--ctx".into(),
        "1048576".into(),
        "--no-update-check".into(),
    ];
    let prep_b = zero_config::prepare_serve_with(&argv_b, None, &host, &hf_opts, &mtp_opts).unwrap();
    assert!(prep_b.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep_b.argv);
    assert!(prep_b.argv.windows(2).any(|w| w == ["--host-reserve-mib", "6144"]), "{:?}", prep_b.argv);
    let mut spy_b = SpyStartup::new(prep_b.argv.clone()).with_host_memory(host);
    assert_eq!(main(&mut spy_b), Flow::Return(0), "stderr={}", spy_b.stderr);
    assert!(
        spy_b.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "6144"]),
        "{:?}",
        spy_b.engine_options
    );
}

#[test]
fn log_prefix_cache_wires_from_cli_flag_and_env_var() {
    let dir = Scratch::new("spy-pfx-log");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();

    // Default off.
    let mut spy_off = SpyStartup::new(vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()]);
    assert_eq!(main(&mut spy_off), Flow::Return(0), "stderr={}", spy_off.stderr);
    assert_eq!(spy_off.backend_log_prefix_cache, Some(false));

    // CLI --log-prefix-cache enables batch backend logging.
    let mut spy_flag = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--log-prefix-cache".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut spy_flag), Flow::Return(0), "stderr={}", spy_flag.stderr);
    assert_eq!(spy_flag.backend_log_prefix_cache, Some(true));

    // Env var CRUCIBLE_LOG_PREFIX_CACHE=1 enables logging without CLI flag.
    let mut spy_env = SpyStartup::new(vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()])
        .with_env("CRUCIBLE_LOG_PREFIX_CACHE", "1");
    assert_eq!(main(&mut spy_env), Flow::Return(0), "stderr={}", spy_env.stderr);
    assert_eq!(spy_env.backend_log_prefix_cache, Some(true));

    // Env var CRUCIBLE_LOG_PREFIX_CACHE=0 keeps logging off.
    let mut spy_env_off = SpyStartup::new(vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()])
        .with_env("CRUCIBLE_LOG_PREFIX_CACHE", "0");
    assert_eq!(main(&mut spy_env_off), Flow::Return(0), "stderr={}", spy_env_off.stderr);
    assert_eq!(spy_env_off.backend_log_prefix_cache, Some(false));

    // Serial mode forwards --log-prefix-cache too.
    let mut spy_serial = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--serial".into(),
        "--log-prefix-cache".into(),
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut spy_serial), Flow::Return(0), "stderr={}", spy_serial.stderr);
    assert_eq!(spy_serial.backend_log_prefix_cache, Some(true));

    // Zero-config wrapper treats --log-prefix-cache as a boolean flag before the positional checkpoint.
    let (scanned, ckpt_idx, _) = super::super::zero_config::scan_serve_argv(&[
        "crucible".into(),
        "--log-prefix-cache".into(),
        ckpt,
    ]);
    assert_eq!(ckpt_idx, Some(2), "scanned={scanned:?}");
}

#[test]
fn deepseek_and_glm_zero_cache_thread_paged_kv_pool_to_batch_backend() {
    for (name, cfg) in [
        ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#),
        ("glm5", r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text"}}"#),
    ] {
        let dir = Scratch::new(&format!("paged-zero-{name}"));
        std::fs::write(dir.0.join("config.json"), cfg).unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();
        let sd = dir.0.join("states").to_string_lossy().into_owned();
        for extra in [
            vec!["--conversation-cache-mib".into(), "0".into()],
            vec![
                "--conversation-cache-mib".into(),
                "0".into(),
                "--host-reserve-mib".into(),
                "6144".into(),
                "--state-dir".into(),
                sd.clone(),
            ],
        ] {
            let mut argv = vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()];
            argv.extend(extra);
            let mut spy = SpyStartup::new(argv);
            assert_eq!(main(&mut spy), Flow::Return(0), "{name} stderr={}", spy.stderr);
            assert_eq!(spy.cache_mib, Some(0), "{name}");
            assert_eq!(spy.backend_paged_kv_pool, Some(true), "{name}");
            assert_eq!(spy.backend_session_replay, Some(true), "{name}");
            assert!(
                !spy.stderr.contains("NOTICE: the conversation cache is off"),
                "{name} must suppress conversation_cache_notice: {}",
                spy.stderr
            );
        }
        let mut opts = crate::sched::batch_backend::BatchOptions {
            checkpoint: ckpt,
            context: 65536,
            conversation_cache_mib: 0,
            session_replay: true,
            state_dir: Some(sd),
            paged_kv_pool: false,
            ..Default::default()
        };
        assert!(crate::sched::batch_backend::plan(&opts).is_err(), "{name} must reject without paged_kv_pool");
        opts.paged_kv_pool = true;
        let plan = crate::sched::batch_backend::plan(&opts).expect("paged_kv_pool must accept zero cache");
        assert!(
            plan.engine_options.windows(2).any(|w| w == ["--session-replay", "1"]),
            "{:?}",
            plan.engine_options
        );
    }
    // NemoChonk keeps has_cache_at_zero = false (matching nemochonk_serve.cc:122) and rejects
    // --conversation-cache-mib 0 --session-replay 1.
    assert!(!FamilyId::NemoChonk.caps().has_cache_at_zero);
    let nemo_opts = crate::sched::batch_backend::BatchOptions {
        checkpoint: "nemo".into(),
        context: 65536,
        conversation_cache_mib: 0,
        session_replay: true,
        paged_kv_pool: FamilyId::NemoChonk.caps().has_cache_at_zero,
        ..Default::default()
    };
    assert!(crate::sched::batch_backend::plan(&nemo_opts).is_err());

    // End-to-end DeepSeek-V4.1 explicit --ctx 1048576 --state-dir through zero_config -> run::main.
    let dsv = Scratch::new("dsv41-1m-e2e");
    std::fs::write(
        dsv.0.join("config.json"),
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#,
    )
    .unwrap();
    std::fs::write(
        dsv.0.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":122782000000}}"#,
    )
    .unwrap();
    let sd = dsv.0.join("states");
    let host_128 = super::super::uma_fit::HostMemory {
        mem_total_kb: Some(125 << 20),
        mem_available_kb: Some((124 << 20) + (512 << 10)),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: super::super::uma_fit::MemoryClass::Full128G,
    };
    let raw_argv = [
        "crucible", "--offline", "--no-auto-mtp", "--no-update-check",
        dsv.0.to_str().unwrap(), "--ctx", "1048576", "--state-dir", sd.to_str().unwrap(),
    ]
    .map(String::from);
    let prep = super::super::zero_config::prepare_serve_with(
        &raw_argv,
        None,
        &host_128,
        &Default::default(),
        &Default::default(),
    )
    .expect("prepare_serve_with must succeed for DeepSeek-V4.1 1M with --state-dir");
    let mut spy = SpyStartup::new(prep.argv);
    assert_eq!(main(&mut spy), Flow::Return(0), "run::main e2e failed: {}", spy.stderr);
    assert_eq!(spy.cache_mib, Some(0));
    assert_eq!(spy.backend_paged_kv_pool, Some(true));
    assert_eq!(spy.backend_session_replay, Some(true));
}

#[test]
fn the_tokenizer_reuses_pieces_where_the_engine_can_continue_a_conversation() {
    const QWEN4: &str = r#"{"model_type":"qwen4_moe","hidden_size":2048}"#;
    const DSV41: &str = r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#;
    const GLM5: &str = r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text"}}"#;
    const MUSE: &str = r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#;
    const INKLING: &str = r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#;
    let off: &[&str] = &["--conversation-cache-mib", "0"];
    // (family, config, options, the paged pool is on without host snapshots, pieces)
    for (tag, cfg, extra, pool_only, pieces) in [
        ("flashnext", r#"{"model_type":"qwen4_exp"}"#, &[] as &[&str], true, true),
        ("qwen4", QWEN4, &[], true, true),
        ("qwen4-serial", QWEN4, &["--serial"], false, true),
        ("qwen4-serial-off", QWEN4, &["--serial", "--conversation-cache-mib", "0"], false, false),
        ("dsv41", DSV41, off, true, true),
        ("glm5", GLM5, off, true, true),
        ("muse", MUSE, &[], false, true),
        ("muse-off", MUSE, off, true, true),
        ("inkling", INKLING, &[], false, true),
        ("inkling-off", INKLING, off, true, true),
        ("hy4", r#"{"model_type":"hy_v4_flash"}"#, &[], false, false),
    ] {
        let dir = Scratch::new(&format!("pieces-{tag}"));
        std::fs::write(dir.0.join("config.json"), cfg).unwrap();
        let mut argv = vec!["crucible".into(), dir.0.to_string_lossy().into_owned(), "--no-update-check".into()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        let mut spy = SpyStartup::new(argv);
        assert_eq!(main(&mut spy), Flow::Return(0), "{tag}: {}", spy.stderr);
        assert_eq!(spy.cache_mib == Some(0) && spy.backend_paged_kv_pool == Some(true), pool_only, "{tag}");
        assert_eq!(spy.tokenizer_reuses_pieces, Some(pieces), "{tag}");
    }
}

#[test]
fn dflash_width_flags_require_linear_drafting_and_reach_the_matching_plugin() {
    let dir = Scratch::new("dflash-width");
    let ckpt = dir.0.to_str().unwrap();
    let run = |extra: &[&str], expected| {
        let mut argv = vec!["crucible".into(), ckpt.into(), "--no-update-check".into(), "--streams".into(), "4".into()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        let mut spy = SpyStartup::new(argv);
        assert_eq!(main(&mut spy), expected, "{}", spy.stderr);
        if expected == Flow::Exit(2) {
            let flag = if extra.contains(&"--dflash-ragged") { "--dflash-ragged" } else { "--dflash-adaptive" };
            assert!(spy.stderr.contains(flag), "{}", spy.stderr);
        } else {
            for flag in ["--dflash-adaptive", "--dflash-ragged"] {
                assert_eq!(spy.engine_options.iter().any(|o| o == flag), extra.contains(&flag), "{flag}");
            }
        }
    };
    let config = dir.0.join("config.json");
    std::fs::write(&config, r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#).unwrap();
    run(&["--dflash", ckpt], Flow::Return(0));
    let adaptive = ["--dflash", ckpt, "--dflash-adaptive"];
    let ragged = ["--dflash", ckpt, "--dflash-ragged"];
    run(&ragged, Flow::Exit(2));
    run(&adaptive, Flow::Return(0));
    run(&["--dflash-adaptive"], Flow::Exit(2));
    run(&["--dflash", ckpt, "--dflash-tree", "--dflash-adaptive"], Flow::Exit(2));
    std::fs::write(&config, r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
    run(&adaptive, Flow::Exit(2));
    run(&["--dflash", ckpt], Flow::Return(0));
    run(&ragged, Flow::Return(0));
    run(&["--dflash-ragged"], Flow::Exit(2));
    run(&["--dflash", ckpt, "--dflash-tree", "--dflash-ragged"], Flow::Exit(2));
    run(&["--dflash", ckpt, "--dflash-adaptive", "--dflash-ragged"], Flow::Exit(2));
}

#[test]
fn muse_glimmer_dflash_tree_caps_streams_at_8() {
    let dir = Scratch::new("mg-dflash-tree-cap");
    std::fs::write(
        dir.0.join("config.json"),
        r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#,
    )
    .unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();
    let mut spy_ok = SpyStartup::new(vec![
        "crucible".into(), ckpt.clone(), "--no-update-check".into(),
        "--dflash".into(), ckpt.clone(), "--dflash-tree".into(), "--streams".into(), "8".into(),
    ]);
    assert_eq!(main(&mut spy_ok), Flow::Return(0), "stderr={}", spy_ok.stderr);

    let mut oversized = SpyStartup::new(vec![
        "crucible".into(), ckpt.clone(), "--no-update-check".into(),
        "--dflash".into(), ckpt, "--dflash-tree".into(), "--streams".into(), "9".into(),
    ]);
    assert_eq!(main(&mut oversized), Flow::Return(0), "{}", oversized.stderr);
    assert_eq!(oversized.backend_step_width, Some(1));
}

#[test]
fn hy4_accepts_mtp_window_zero_and_rejects_nonzero() {
    let dir = Scratch::new("hy4-mtp-zero");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
    std::fs::write(dir.0.join("generation_config.json"), r#"{"temperature":0.9,"top_p":1}"#).unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();

    let mut spy_zero = SpyStartup::new(vec![
        "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--mtp-window".into(), "0".into(),
    ]);
    assert_eq!(main(&mut spy_zero), Flow::Return(0), "Hy4 must accept --mtp-window 0: {}", spy_zero.stderr);

    let mut spy_nonzero = SpyStartup::new(vec![
        "crucible".into(), ckpt, "--no-update-check".into(), "--mtp-window".into(), "16".into(),
    ]);
    assert_eq!(main(&mut spy_nonzero), Flow::Exit(2), "Hy4 must reject --mtp-window 16");
}

#[test]
fn table_driven_flag_validation_moe_ablate_dflash_and_ple_notice() {
    let cases: &[(&str, &str, bool, bool, bool)] = &[
        // (tag, config.json, supports_moe_override, supports_ablate, supports_dflash)
        ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, true, true, true),
        ("flashnext", r#"{"model_type":"qwen4_exp"}"#, true, true, false),
        ("glm", r#"{"model_type":"glm5_next"}"#, true, true, false),
        ("inkling", r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#, true, true, true),
        ("muse", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#, false, false, true),
        ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#, false, false, false),
        ("qwen4_dense", r#"{"model_type":"qwen4"}"#, false, false, false),
        ("hy4", r#"{"model_type":"hy_v4_flash"}"#, false, false, false),
    ];
    for &(tag, cfg, moe_ok, ablate_ok, dflash_ok) in cases {
        let dir = Scratch::new(&format!("tbl-flags-{tag}"));
        std::fs::write(dir.0.join("config.json"), cfg).unwrap();
        let sidecar = dir.0.join("ablate.safetensors");
        std::fs::write(&sidecar, b"stub").unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();
        let ablate_s = sidecar.to_string_lossy().into_owned();

        // --moe-top-k 4 and --moe-alpha-norm
        for extra in [vec!["--moe-top-k", "4"], vec!["--moe-alpha-norm"]] {
            let mut argv = vec!["crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into()];
            argv.extend(extra.iter().map(|s| s.to_string()));
            let mut spy = SpyStartup::new(argv);
            let flow = main(&mut spy);
            if moe_ok {
                assert_eq!(flow, Flow::Return(0), "{tag} {extra:?} should pass: {}", spy.stderr);
            } else {
                assert_eq!(flow, Flow::Exit(2), "{tag} {extra:?} should be rejected");
            }
        }

        // --ablate
        let mut spy_ab = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
            "--ablate".into(), ablate_s,
        ]);
        let flow_ab = main(&mut spy_ab);
        if ablate_ok {
            assert_eq!(flow_ab, Flow::Return(0), "{tag} --ablate should pass: {}", spy_ab.stderr);
        } else {
            assert_eq!(flow_ab, Flow::Exit(2), "{tag} --ablate should be rejected");
        }

        // --dflash error string lists all three supported families when unsupported
        if !dflash_ok {
            let mut spy_df = SpyStartup::new(vec![
                "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
                "--dflash".into(), ckpt.clone(),
            ]);
            assert_eq!(main(&mut spy_df), Flow::Exit(2), "{tag} --dflash should be rejected");
            for name in ["Qwen4-35B-A3B", "Inkling 2 Mini", "Muse-Glimmer-1.5-30B"] {
                assert!(spy_df.stderr.contains(name), "{tag} --dflash error missing {name}: {}", spy_df.stderr);
            }
        }
    }

    // NemoChonk flag validation via validate_family_flags (no 60 GB snapshot required):
    let parser = super::super::options::parser("crucible", "test", 80);
    let parse = |extra: &[&str]| {
        let mut argv = vec!["ckpt".to_string()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        Args(parser.parse_args(&argv).unwrap())
    };
    assert!(validate_family_flags(FamilyId::NemoChonk, &parse(&["--moe-top-k", "4"])).is_err());
    assert!(validate_family_flags(FamilyId::NemoChonk, &parse(&["--moe-alpha-norm"])).is_err());
    assert!(validate_family_flags(FamilyId::NemoChonk, &parse(&["--ablate", "/tmp/x"])).is_ok());

    // ngram_notice_for_family: only FlashNext and Qwen4Moe have a PLE table.
    for family in FamilyId::ALL {
        let expected_some = matches!(family, FamilyId::FlashNext | FamilyId::Qwen4Moe);
        assert_eq!(
            ngram_notice_for_family(None, !family.caps().has_ple_table).is_some(),
            expected_some,
            "{family:?}"
        );
    }
}

#[test]
fn admission_reserve_mib_forwards_only_to_supporting_backends() {
    let cases: &[(&str, &str, bool)] = &[
        ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, true),
        ("qwen4_dense", r#"{"model_type":"qwen4"}"#, true),
        ("flashnext", r#"{"model_type":"qwen4_exp"}"#, true),
        ("muse", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#, true),
        ("glm", r#"{"model_type":"glm5_next"}"#, false),
        ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#, false),
        ("inkling", r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#, false),
    ];
    for &(tag, cfg, expect_forwarded) in cases {
        let dir = Scratch::new(&format!("adm-res-fwd-{tag}"));
        std::fs::write(dir.0.join("config.json"), cfg).unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();
        for extra in [&["--memory-reserve-gib", "12"][..], &["--admission-reserve-mib", "12288"][..]] {
            let mut argv = vec!["crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into()];
            argv.extend(extra.iter().map(|s| s.to_string()));
            let mut spy = SpyStartup::new(argv);
            assert_eq!(main(&mut spy), Flow::Return(0), "{tag} {extra:?} failed: {}", spy.stderr);
            let forwarded = spy.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]);
            assert_eq!(
                forwarded, expect_forwarded,
                "{tag} {extra:?}: engine_options={:?}",
                spy.engine_options
            );
        }
    }
}

#[test]
fn system_prompt_file_loads_trims_expands_user_and_reaches_the_tokenizer() {
    let dir = Scratch::new("system-prompt-cli");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.0.join("prompt.txt"), "  \n\tRULE ONE\n  ").unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();
    let mut spy = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--no-update-check".into(),
        "--no-vision".into(),
        "--system-prompt-file".into(),
        "~/prompt.txt".into(),
    ])
    .with_home(dir.0.to_string_lossy().into_owned());
    assert_eq!(main(&mut spy), Flow::Return(0), "stderr={}", spy.stderr);
    assert_eq!(spy.tokenizer_system_prompt.as_deref(), Some("RULE ONE"));
    assert!(spy.stderr.contains("System prompt file: on"), "stderr={}", spy.stderr);

    // A regular file of the maximum size is accepted; defaults leave the tokenizer argument empty.
    let max_file = dir.0.join("max.txt");
    std::fs::write(&max_file, vec![b'a'; SYSTEM_PROMPT_FILE_MAX as usize]).unwrap();
    let mut spy = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--no-update-check".into(),
        "--no-vision".into(),
        "--system-prompt-file".into(),
        max_file.to_string_lossy().into_owned(),
    ]);
    assert_eq!(main(&mut spy), Flow::Return(0), "stderr={}", spy.stderr);
    assert_eq!(spy.tokenizer_system_prompt.as_deref().map(str::len), Some(SYSTEM_PROMPT_FILE_MAX as usize));

    let mut spy = SpyStartup::new(vec![
        "crucible".into(),
        ckpt,
        "--no-update-check".into(),
        "--no-vision".into(),
    ]);
    assert_eq!(main(&mut spy), Flow::Return(0), "stderr={}", spy.stderr);
    assert_eq!(spy.tokenizer_system_prompt, None);
    assert!(!spy.stderr.contains("System prompt file: on"), "stderr={}", spy.stderr);
}

#[test]
fn system_prompt_file_rejects_bad_files_before_start() {
    let dir = Scratch::new("system-prompt-bad");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();
    let run = |path: &str| {
        let mut spy = SpyStartup::new(vec![
            "crucible".into(),
            ckpt.clone(),
            "--no-update-check".into(),
            "--no-vision".into(),
            "--system-prompt-file".into(),
            path.into(),
        ]);
        let flow = main(&mut spy);
        (flow, spy.stderr)
    };
    let empty = dir.0.join("empty.txt");
    std::fs::write(&empty, b"").unwrap();
    let blank = dir.0.join("blank.txt");
    std::fs::write(&blank, " \t\n ").unwrap();
    let big = dir.0.join("big.txt");
    std::fs::write(&big, vec![b'a'; SYSTEM_PROMPT_FILE_MAX as usize + 1]).unwrap();
    let bad_utf8 = dir.0.join("bad.txt");
    std::fs::write(&bad_utf8, [0xff, 0xfe]).unwrap();
    let valid = dir.0.join("valid.txt");
    std::fs::write(&valid, b"RULE").unwrap();
    let link = dir.0.join("link.txt");
    std::os::unix::fs::symlink(&valid, &link).unwrap();
    for (name, path) in [
        ("missing", dir.0.join("missing.txt")),
        ("directory", dir.0.clone()),
        ("empty", empty),
        ("whitespace", blank),
        ("oversized", big),
        ("non-utf8", bad_utf8),
        ("non-regular", PathBuf::from("/dev/null")),
        ("symlink", link),
    ] {
        let path = path.to_string_lossy().into_owned();
        let (flow, stderr) = run(&path);
        assert_eq!(flow, Flow::Exit(2), "{name}: {stderr}");
        assert!(stderr.contains("--system-prompt-file"), "{name}: {stderr}");
    }
}

#[test]
fn identity_flags_emits_safe_scalars_only_and_never_leaks_paths_or_secrets() {
    let mut plan = Plan {
        serial: false,
        systemd: false,
        stall: 50,
        checkpoint: "/secret/user/checkpoint/dir".into(),
        engine: "/secret/user/engine/bin".into(),
        ctx: 32768,
        conversation_cache_mib: 2048,
        prefill: Some(2048),
        session_replay: 1,
        engine_options: vec![
            "--dflash".into(),
            "/secret/dflash/model".into(),
            "--dflash-tree".into(),
            "--lora=/secret/lora/adapter.safetensors".into(),
        ],
        lookup: 7,
        streams: 4,
        short_streams: 0,
        short_ctx: 0,
        packed_op: "auto".into(),
        slot_resume: None,
        slot_checkpoints: None,
        prefill_interleave: 0,
        interleave_min_rows: 1024,
        state_dir: Some("/secret/state/dir".into()),
        disk_gib: Some(20),
        probation: None,
        per_day: None,
        max_temp: None,
        paged_kv_pool: true,
        prefill_checkpoint_interval: 4096,
        delay: None,
        cache_idle: None,
        mtp_window: 4096,
        fit: "auto".into(),
        draft_stats: false,
        log_prefix_cache: false,
        content_special_tokens: "escape".into(),
        model_id: "qwen4-35b-a3b".into(),
        model_name: "qwen4-35b-a3b".into(),
        model_aliases: vec![],
        clamp_max_tokens: false,
        default_thinking: true,
        max_body_mib: 1,
        room: Some(1024),
        max_thinking: None,
        min_thinking: 256,
        stream_tool_calls: true,
        end_of_turn_guard: true,
        thinking_loop_guard: true,
        tool_loop_guard: true,
        tool_call_retry: false,
        max_requests_per_client: 0,
        allowed_hosts: Some(vec![("private-proxy.internal".into(), Some("8443".into()))]),
        request_id_header: "X-Client-Request-Id".into(),
        rope_reserve: None,
        rope_word: None,
        lenient_fields: true,
        extend_tool_tails: true,
        host: Ip::V4(u32::from_be_bytes([127, 0, 0, 1])),
        port: 8790,
        api_key_file: Some("/secret/api_key.txt".into()),
        open_in_container: false,
        no_update_check: true,
        system_prompt: Some("RULE".into()),
    };
    let env = |k: &str| match k {
        "CRUCIBLE_EXACT" => Some("1".into()),
        "CRUCIBLE_MOE_TOP_K" => Some("12".into()),
        "CRUCIBLE_MOE_ALPHA_NORM" => Some("1".into()),
        "CRUCIBLE_QSA_KV_QUANT" => Some("q8-q4_1".into()),
        "CRUCIBLE_PLE_HOST" => Some("1".into()),
        "CRUCIBLE_ABLATE" => Some("/secret/ablate.bin".into()),
        "CRUCIBLE_NEMO_TRUNK" => Some("/secret/trunk/dir".into()),
        "CRUCIBLE_PD_CONFIG" => Some("/secret/pd.json".into()),
        _ => None,
    };
    let flags = plan.identity_flags(true, true, true, env);
    let serialized = crucible_chat::pyjson::dumps(&flags);
    for forbidden in [
        "/secret/",
        "private-proxy.internal",
        "api_key.txt",
        "ablate.bin",
        "trunk/dir",
        "pd.json",
        "adapter.safetensors",
        "dflash/model",
        "RULE",
    ] {
        assert!(!serialized.contains(forbidden), "leaked {forbidden} in {serialized}");
    }
    assert!(matches!(flags.get("system_prompt_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("dflash_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("dflash_tree"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("lora_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("state_dir_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("allowed_hosts_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("api_key_required"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("crucible_exact"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("tool_loop_guard"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("crucible_moe_top_k"), Some(Value::Int(12))));
    assert!(matches!(flags.get("crucible_kv_cache_dtype"), Some(Value::Str(s)) if s == "q8-q4_1"));
    assert!(matches!(flags.get("crucible_ablate_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("crucible_nemo_trunk_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("crucible_pd_config_enabled"), Some(Value::Bool(true))));
    assert!(matches!(flags.get("prefill_checkpoint_interval"), Some(Value::Int(4096))));

    for (flag, key) in [("--dflash-adaptive", "dflash_adaptive"), ("--dflash-ragged", "dflash_ragged")] {
        plan.engine_options = vec!["--dflash".into(), "/draft".into(), flag.into()];
        let fast = plan.identity_flags(false, false, false, |_| None);
        let exact = plan.identity_flags(false, false, false, env);
        assert!(matches!(fast.get(key), Some(Value::Bool(true))));
        assert!(matches!(exact.get(key), Some(Value::Bool(false))));
    }
}

#[test]
fn prefill_checkpoint_interval_cli_validation_and_forwarding() {
    let paged_cases: &[(&str, &str)] = &[
        ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#),
        ("flashnext", r#"{"model_type":"qwen4_exp"}"#),
        ("glm", r#"{"model_type":"glm5_next"}"#),
        ("inkling", r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#),
        ("muse", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#),
        ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#),
    ];
    for &(tag, cfg) in paged_cases {
        let dir = Scratch::new(&format!("pf-ckpt-{tag}"));
        std::fs::write(dir.0.join("config.json"), cfg).unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();

        // Valid positive multiple of 64 forwards --prefill-checkpoint-interval 4096 and stays paged.
        let mut spy = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
            "--prefill-checkpoint-interval".into(), "4096".into(),
        ]);
        assert_eq!(main(&mut spy), Flow::Return(0), "{tag} failed: {}", spy.stderr);
        assert!(
            spy.engine_options.windows(2).any(|w| w == ["--prefill-checkpoint-interval", "4096"]),
            "{tag} missing forwarded flag: {:?}",
            spy.engine_options
        );

        // Default (0) omits the flag.
        let mut spy0 = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
        ]);
        assert_eq!(main(&mut spy0), Flow::Return(0), "{tag} default failed: {}", spy0.stderr);
        assert!(!spy0.engine_options.iter().any(|a| a == "--prefill-checkpoint-interval"));

        // Non-64 multiple fails closed.
        let mut spy_bad = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
            "--prefill-checkpoint-interval".into(), "100".into(),
        ]);
        assert_eq!(main(&mut spy_bad), Flow::Exit(2), "{tag} non-64 should fail");

        // CRUCIBLE_EXACT=1 fails closed.
        let mut spy_exact = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
            "--prefill-checkpoint-interval".into(), "4096".into(),
        ])
        .with_env("CRUCIBLE_EXACT", "1");
        assert_eq!(main(&mut spy_exact), Flow::Exit(2), "{tag} CRUCIBLE_EXACT=1 should fail");
        assert!(spy_exact.stderr.contains("CRUCIBLE_EXACT=1"), "{}", spy_exact.stderr);

        // --serial fails closed.
        let mut spy_ser = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
            "--serial".into(), "--prefill-checkpoint-interval".into(), "4096".into(),
        ]);
        assert_eq!(main(&mut spy_ser), Flow::Exit(2), "{tag} --serial should fail");
    }

    // QSA split streams (--short-streams 1) disables unified paged KV and rejects positive interval.
    let qwen_dir = Scratch::new("pf-ckpt-qsa-split");
    std::fs::write(qwen_dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let mut spy_split = SpyStartup::new(vec![
        "crucible".into(), qwen_dir.0.to_string_lossy().into_owned(),
        "--no-update-check".into(), "--no-vision".into(),
        "--streams".into(), "2".into(), "--short-streams".into(), "1".into(),
        "--prefill-checkpoint-interval".into(), "4096".into(),
    ]);
    assert_eq!(main(&mut spy_split), Flow::Exit(2), "split QSA should fail");

}

#[test]
fn plugin_families_skip_extend_tool_tails_by_default_and_inkling_defaults_cache_and_replay_on() {
    use super::super::uma_fit::{HostMemory, MemoryClass};

    let host_128 = HostMemory {
        mem_total_kb: Some(125 << 20),
        mem_available_kb: Some(120 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };

    // All plugin families with cache_tail=false keep extend_tool_tails off by default
    // and still allow explicit --extend-tool-tails 1 when session replay is active.
    assert_eq!(extend_tool_tails(None, 1, FamilyId::NemoChonk.caps().default_extend_tool_tails), Ok(false));
    assert_eq!(extend_tool_tails(Some(1), 1, FamilyId::NemoChonk.caps().default_extend_tool_tails), Ok(true));

    for (tag, cfg) in [
        ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#),
        ("glm", r#"{"model_type":"glm5_next"}"#),
        ("muse", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#),
        ("inkling", r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#),
    ] {
        let dir = Scratch::new(&format!("plugin-tail-{tag}"));
        std::fs::write(dir.0.join("config.json"), cfg).unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();

        let argv = ["crucible", "--offline", "--no-state-dir", "--no-vision", &ckpt].map(String::from);
        let prepared = super::super::zero_config::prepare_serve_with(
            &argv,
            None,
            &host_128,
            &Default::default(),
            &Default::default(),
        )
        .unwrap();
        let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host_128.clone());
        assert_eq!(main(&mut spy), Flow::Return(0), "{tag} default failed: {}", spy.stderr);
        assert_eq!(spy.service_extend_tool_tails, Some(false), "{tag} must disable extend_tool_tails by default");
        if tag == "inkling" {
            assert_eq!(spy.cache_mib, Some(OTHER_BATCH_CACHE_MIB), "Inkling 128 GB default conversation cache");
            assert_eq!(spy.backend_session_replay, Some(true), "a conversation cache turns session_replay on");
        }

        // Explicit --extend-tool-tails 1 remains supported whenever a conversation cache / replay is active.
        let explicit_argv =
            ["crucible", "--offline", "--no-state-dir", "--no-vision", &ckpt, "--extend-tool-tails", "1"]
                .map(String::from);
        let prepared_on = super::super::zero_config::prepare_serve_with(
            &explicit_argv,
            None,
            &host_128,
            &Default::default(),
            &Default::default(),
        )
        .unwrap();
        let mut spy_on = SpyStartup::new(prepared_on.argv).with_host_memory(host_128.clone());
        assert_eq!(main(&mut spy_on), Flow::Return(0), "{tag} explicit --extend-tool-tails 1 failed: {}", spy_on.stderr);
        assert_eq!(spy_on.service_extend_tool_tails, Some(true), "{tag} must honor explicit --extend-tool-tails 1");
    }

    // The paged pool remains active at zero, but Inkling needs a host checkpoint for replay.
    let ink = Scratch::new("inkling-no-auto-fit-cache");
    std::fs::write(ink.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
    let ink_s = ink.0.to_string_lossy().into_owned();
    for (explicit, mib) in [(None, OTHER_BATCH_CACHE_MIB), (Some("0"), 0)] {
        let mut argv = ["crucible", "--offline", "--no-state-dir", "--no-auto-fit", &ink_s].map(String::from).to_vec();
        argv.extend(explicit.iter().flat_map(|v| ["--conversation-cache-mib".to_string(), v.to_string()]));
        let prepared = super::super::zero_config::prepare_serve_with(
            &argv,
            None,
            &host_128,
            &Default::default(),
            &Default::default(),
        )
        .unwrap();
        let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host_128.clone());
        assert_eq!(main(&mut spy), Flow::Return(0), "inkling --no-auto-fit failed: {}", spy.stderr);
        assert_eq!(spy.cache_mib, Some(mib));
        assert_eq!(spy.backend_session_replay, Some(mib != 0));
        assert_eq!(spy.service_extend_tool_tails, Some(false));
    }
}

#[test]
fn direct_crucible_server_inkling_start_defaults_cache_and_replay_on() {
    // Direct `crucible-server serve <inkling>` bypasses zero_config::prepare_serve_with.
    let ink = Scratch::new("direct-inkling-cache");
    std::fs::write(ink.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
    let ink_s = ink.0.to_string_lossy().into_owned();
    let mut spy = SpyStartup::new(vec!["crucible".into(), ink_s, "--no-update-check".into()]);
    assert_eq!(main(&mut spy), Flow::Return(0), "direct inkling start failed: {}", spy.stderr);
    assert_eq!(spy.cache_mib, Some(OTHER_BATCH_CACHE_MIB));
    assert_eq!(spy.backend_session_replay, Some(true));
    assert_eq!(spy.service_extend_tool_tails, Some(false), "direct Inkling start must keep extend_tool_tails off");
}

#[test]
fn extend_tool_tails_defaults_off_on_unified_paged_kv_and_respects_overrides() {
    let qsa_cases: &[(&str, &str)] = &[
        ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#),
        ("qwen4_dense", r#"{"model_type":"qwen4","hidden_size":2048}"#),
        ("flashnext", r#"{"model_type":"qwen4_exp"}"#),
    ];
    for &(tag, cfg) in qsa_cases {
        let dir = Scratch::new(&format!("ext-tool-tails-{tag}"));
        std::fs::write(dir.0.join("config.json"), cfg).unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();

        // Default unified paged KV: session replay stays on, extend_tool_tails defaults off.
        let mut spy_default = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
        ]);
        assert_eq!(main(&mut spy_default), Flow::Return(0), "{tag} default failed: {}", spy_default.stderr);
        assert_eq!(spy_default.backend_paged_kv_pool, Some(true), "{tag} expected paged KV");
        assert_eq!(spy_default.backend_session_replay, Some(true), "{tag} expected session replay");
        assert_eq!(
            spy_default.service_extend_tool_tails,
            Some(false),
            "{tag} unified paged KV must default extend_tool_tails off"
        );

        // Explicit --extend-tool-tails 1 still works as an opt-in override on unified paged KV.
        let mut spy_opt_in = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
            "--extend-tool-tails".into(), "1".into(),
        ]);
        assert_eq!(main(&mut spy_opt_in), Flow::Return(0), "{tag} opt-in failed: {}", spy_opt_in.stderr);
        assert_eq!(spy_opt_in.backend_paged_kv_pool, Some(true), "{tag} opt-in expected paged KV");
        assert_eq!(
            spy_opt_in.service_extend_tool_tails,
            Some(true),
            "{tag} explicit --extend-tool-tails 1 must override unified paged default"
        );
    }

    // Unpaged QSA cache (--short-streams > 0 with --conversation-cache-mib > 0) keeps extend_tool_tails on by default.
    let unpaged_dir = Scratch::new("ext-tool-tails-qsa-unpaged");
    std::fs::write(unpaged_dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let ckpt = unpaged_dir.0.to_string_lossy().into_owned();

    let mut spy_unpaged = SpyStartup::new(vec![
        "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
        "--streams".into(), "2".into(), "--short-streams".into(), "1".into(),
        "--short-ctx".into(), "4096".into(), "--conversation-cache-mib".into(), "2048".into(),
    ]);
    assert_eq!(main(&mut spy_unpaged), Flow::Return(0), "unpaged default failed: {}", spy_unpaged.stderr);
    assert_eq!(spy_unpaged.backend_paged_kv_pool, Some(false));
    assert_eq!(spy_unpaged.backend_session_replay, Some(true));
    assert_eq!(
        spy_unpaged.service_extend_tool_tails,
        Some(true),
        "unpaged QSA cache must keep extend_tool_tails enabled by default"
    );

    let mut spy_unpaged_off = SpyStartup::new(vec![
        "crucible".into(), ckpt, "--no-update-check".into(), "--no-vision".into(),
        "--streams".into(), "2".into(), "--short-streams".into(), "1".into(),
        "--short-ctx".into(), "4096".into(), "--conversation-cache-mib".into(), "2048".into(),
        "--extend-tool-tails".into(), "0".into(),
    ]);
    assert_eq!(main(&mut spy_unpaged_off), Flow::Return(0), "unpaged off failed: {}", spy_unpaged_off.stderr);
    assert_eq!(spy_unpaged_off.service_extend_tool_tails, Some(false));
}

#[test]
fn uma_cli_01_serve_forever_panic_exits_nonzero_and_closes_backend() {
    let dir = Scratch::new("uma-cli-01-accept-panic");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let mut spy = SpyStartup::new(vec![
        "crucible".into(),
        dir.0.to_string_lossy().into_owned(),
        "--no-update-check".into(),
    ]);
    spy.serve_error = Some(crate::cli::startup::Raised::native(
        "RuntimeError",
        "the HTTP listener thread panicked",
    ));
    assert_eq!(main(&mut spy), Flow::Return(1), "stderr={}", spy.stderr);
    assert!(spy.stderr.contains("the HTTP listener thread panicked"), "stderr={}", spy.stderr);
    assert!(spy.closed_objs.contains(&"backend"), "backend must close on listener panic: {:?}", spy.closed_objs);
}

#[test]
fn serve_emits_5d_banner_to_stderr_before_engine_launch_on_tty() {
    let dir = Scratch::new("banner-tty");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();

    let mut spy = SpyStartup::new(vec![
        "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
    ]);
    spy.stderr_is_tty = true;
    spy.stderr_columns = Some(100);
    assert_eq!(main(&mut spy), Flow::Return(0), "stderr={}", spy.stderr);
    assert!(spy.stdout.is_empty(), "banner must never pollute stdout: {:?}", spy.stdout);
    let before_tok = spy.stderr_at_tokenizer.as_deref().expect("tokenizer must run");
    assert!(before_tok.contains(crate::cli::banner::TERMINAL_ANS), "banner must precede engine load");

    // Non-TTY never prints the banner.
    let mut piped = SpyStartup::new(vec![
        "crucible".into(), ckpt, "--no-update-check".into(), "--no-vision".into(),
    ]);
    assert_eq!(main(&mut piped), Flow::Return(0), "stderr={}", piped.stderr);
    assert!(piped.stdout.is_empty());
    assert!(!piped.stderr_only.contains("C R U C I B L E"));
}

#[test]
fn serve_banner_respects_no_color_term_dumb_narrow_width_and_no_banner_env() {
    let dir = Scratch::new("banner-env");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();
    let argv = vec!["crucible".into(), ckpt, "--no-update-check".into(), "--no-vision".into()];

    let mut nc = SpyStartup::new(argv.clone()).with_env("NO_COLOR", "1");
    nc.stderr_is_tty = true;
    nc.stderr_columns = Some(100);
    assert_eq!(main(&mut nc), Flow::Return(0));
    assert!(nc.stdout.is_empty());
    assert!(nc.stderr_only.contains(crate::cli::banner::TERMINAL_TXT));
    assert!(!nc.stderr_only.contains('\x1b'));

    let mut dumb = SpyStartup::new(argv.clone()).with_env("TERM", "dumb");
    dumb.stderr_is_tty = true;
    dumb.stderr_columns = Some(100);
    assert_eq!(main(&mut dumb), Flow::Return(0));
    assert!(dumb.stderr_only.contains(crate::cli::banner::TERMINAL_TXT));
    assert!(!dumb.stderr_only.contains('\x1b'));

    let mut narrow = SpyStartup::new(argv.clone()).with_env("COLUMNS", "60");
    narrow.stderr_is_tty = true;
    narrow.stderr_columns = Some(120);
    assert_eq!(main(&mut narrow), Flow::Return(0));
    assert!(narrow.stderr_only.contains(crate::cli::banner::MARK_TXT));
    assert!(!narrow.stderr_only.contains(crate::cli::banner::TERMINAL_ANS));

    let mut suppressed = SpyStartup::new(argv).with_env(crate::cli::banner::NO_BANNER_ENV, "1");
    suppressed.stderr_is_tty = true;
    suppressed.stderr_columns = Some(100);
    assert_eq!(main(&mut suppressed), Flow::Return(0));
    assert!(!suppressed.stderr_only.contains("C R U C I B L E"));
}

#[test]
fn serve_never_emits_banner_on_help_version_or_systemd() {
    let dir = Scratch::new("banner-skip");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let ckpt = dir.0.to_string_lossy().into_owned();

    for flag in ["--help", "--version"] {
        let mut spy = SpyStartup::new(vec!["crucible".into(), flag.into()]);
        spy.stderr_is_tty = true;
        spy.stderr_columns = Some(100);
        assert_eq!(main(&mut spy), Flow::Exit(0));
        assert!(spy.stderr_only.is_empty(), "{flag} must not emit banner to stderr");
        assert!(!spy.stdout.contains("C R U C I B L E"), "{flag} must not emit banner to stdout");
    }

    let sock_path = dir.0.join("notify.sock");
    let _sock = std::os::unix::net::UnixDatagram::bind(&sock_path).unwrap();
    let mut systemd = SpyStartup::new(vec![
        "crucible".into(), ckpt, "--systemd".into(), "--no-update-check".into(), "--no-vision".into(),
    ])
    .with_env("NOTIFY_SOCKET", &sock_path.to_string_lossy());
    systemd.stderr_is_tty = true;
    systemd.stderr_columns = Some(100);
    assert_eq!(main(&mut systemd), Flow::Return(0), "stderr={}", systemd.stderr);
    assert!(systemd.stderr_at_tokenizer.is_some(), "--systemd test must reach serve()");
    assert!(!systemd.stderr_only.contains("C R U C I B L E"), "--systemd must skip interactive banner");
}

#[test]
fn container_open_bind_without_key_keeps_loopback_host_allowlist() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let dir = Scratch::new("ci-h1-container-hosts");
    std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let marker = dir.0.join(".dockerenv");
    std::fs::write(&marker, "").unwrap();
    let key_path = dir.0.join("api-key");
    std::fs::write(&key_path, format!("{}\n", "k".repeat(32))).unwrap();
    std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    let key_uid = std::fs::metadata(&key_path).unwrap().uid();

    let ckpt = dir.0.to_string_lossy().into_owned();
    let markers = vec![marker.to_string_lossy().into_owned()];
    let want_loopback: crate::hosts::Allowed =
        vec![("localhost".into(), None), ("127.0.0.1".into(), None), ("[::1]".into(), None)];

    for bind_host in ["0.0.0.0", "::"] {
        let mut spy = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--host".into(), bind_host.into(),
            "--no-update-check".into(), "--no-vision".into(),
        ])
        .with_env(crate::cli::api_key::CONTAINER_SWITCH, "1")
        .with_container_markers(markers.clone());
        assert_eq!(main(&mut spy), Flow::Return(0), "{bind_host}: {}", spy.stderr);
        assert_eq!(spy.service_allowed_hosts, Some(Some(want_loopback.clone())), "{bind_host}");
        let allowed = spy.service_allowed_hosts.as_ref().unwrap().as_deref();
        for good in ["localhost:8790", "127.0.0.1:8790", "[::1]:8790"] {
            assert!(crate::hosts::host_allowed(Some(good), allowed), "{bind_host} {good}");
        }
        for bad in [Some("attacker.example:8790"), Some("127.0.0.1.attacker.example"), None] {
            assert!(!crate::hosts::host_allowed(bad, allowed), "{bind_host} {bad:?}");
        }
        assert!(spy.stderr.contains("Host check: only localhost, 127.0.0.1, [::1]"), "{}", spy.stderr);
        assert!(!spy.stderr.contains("Host check: off"), "{}", spy.stderr);
    }

    let mut custom = SpyStartup::new(vec![
        "crucible".into(), ckpt.clone(), "--host".into(), "0.0.0.0".into(),
        "--allowed-host".into(), "proxy.internal,localhost".into(),
        "--no-update-check".into(), "--no-vision".into(),
    ])
    .with_env(crate::cli::api_key::CONTAINER_SWITCH, "1")
    .with_container_markers(markers.clone());
    assert_eq!(main(&mut custom), Flow::Return(0), "{}", custom.stderr);
    assert_eq!(
        custom.service_allowed_hosts,
        Some(Some(vec![("proxy.internal".into(), None), ("localhost".into(), None)])),
    );

    let mut keyed = SpyStartup::new(vec![
        "crucible".into(), ckpt, "--host".into(), "0.0.0.0".into(),
        "--api-key-file".into(), key_path.to_string_lossy().into_owned(),
        "--no-update-check".into(), "--no-vision".into(),
    ])
    .with_env(crate::cli::api_key::CONTAINER_SWITCH, "1")
    .with_container_markers(markers);
    keyed.uid = key_uid;
    assert_eq!(main(&mut keyed), Flow::Return(0), "{}", keyed.stderr);
    assert_eq!(keyed.service_allowed_hosts, Some(None));
    assert!(keyed.stderr.contains("Host check: off (any Host)"), "{}", keyed.stderr);
}

#[test]
fn dsv41_draft_overlay_forwards_options_and_enforces_preflight() {
    let s = Scratch::new("spy-dsv41-overlay");
    std::fs::write(
        s.0.join("config.json"),
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128,"num_nextn_predict_layers":3}}"#,
    )
    .unwrap();
    std::fs::write(s.0.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    let overlay = s.0.join("dspark_overlay.safetensors");
    std::fs::write(&overlay, b"placeholder").unwrap();
    let ckpt = s.0.to_string_lossy().into_owned();
    let sha_upper = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
    let sha_lower = sha_upper.to_ascii_lowercase();

    let mut spy = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--draft-overlay".into(),
        "~/dspark_overlay.safetensors".into(),
        "--draft-overlay-sha256".into(),
        sha_upper.into(),
        "--no-update-check".into(),
    ])
    .with_home(ckpt.clone());
    assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
    let expected_path = overlay.to_string_lossy().into_owned();
    assert!(
        spy.engine_options.windows(2).any(|w| w[0] == "--draft-overlay" && w[1] == expected_path),
        "{:?}",
        spy.engine_options
    );
    assert!(
        spy.engine_options.windows(2).any(|w| w[0] == "--draft-overlay-sha256" && w[1] == sha_lower),
        "{:?}",
        spy.engine_options
    );

    // Exact mode permits --draft-overlay for DeepSeek-V4.1 and forwards both overlay flags.
    let mut spy_exact = SpyStartup::new(vec![
        "crucible".into(),
        ckpt.clone(),
        "--draft-overlay".into(),
        expected_path.clone(),
        "--draft-overlay-sha256".into(),
        sha_upper.into(),
        "--no-update-check".into(),
    ])
    .with_env("CRUCIBLE_EXACT", "1");
    assert_eq!(main(&mut spy_exact), Flow::Return(0), "{}", spy_exact.stderr);
    assert!(
        spy_exact.engine_options.windows(2).any(|w| w[0] == "--draft-overlay" && w[1] == expected_path),
        "{:?}",
        spy_exact.engine_options
    );
    assert!(
        spy_exact.engine_options.windows(2).any(|w| w[0] == "--draft-overlay-sha256" && w[1] == sha_lower),
        "{:?}",
        spy_exact.engine_options
    );

    // NemoChonk keeps exact-mode refusal for --draft-overlay.
    let nemo = Scratch::new("spy-nemo-overlay-exact");
    std::fs::write(
        nemo.0.join("params.json"),
        r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#,
    )
    .unwrap();
    std::fs::write(
        nemo.0.join("tekken.json"),
        r#"{"config":{"default_vocab_size":262144},"vocab":[],"special_tokens":[]}"#,
    )
    .unwrap();
    let mut spy_nemo_exact = SpyStartup::new(vec![
        "crucible".into(),
        nemo.0.to_string_lossy().into_owned(),
        "--draft-overlay".into(),
        expected_path.clone(),
        "--no-update-check".into(),
    ])
    .with_env("CRUCIBLE_EXACT", "1");
    assert_eq!(main(&mut spy_nemo_exact), Flow::Exit(2));
    assert!(spy_nemo_exact.stderr.contains("exact"), "{}", spy_nemo_exact.stderr);

    // --mtp-window 0 disables --draft-overlay.
    let mut spy_mtp0 = SpyStartup::new(vec![
        "crucible".into(),
        ckpt,
        "--mtp-window".into(),
        "0".into(),
        "--draft-overlay".into(),
        expected_path,
        "--no-update-check".into(),
    ]);
    assert_eq!(main(&mut spy_mtp0), Flow::Exit(2));
    assert!(spy_mtp0.stderr.contains("--mtp-window 0"), "{}", spy_mtp0.stderr);
}

#[test]
fn nemochonk_flash_start_options_name_the_sidecar_files_and_disable_a_missing_draft() {
    use crate::cli::nemochonk::flash::tests::{host, parse, write_draft, write_pack, write_tower, PackKind};
    use crate::cli::argparse::Arg;
    use crate::cli::nemochonk::{flash, preflight};
    let dir = write_pack("start", PackKind::Cglab);
    let start = |flags: &[&str]| {
        let mut args = parse(&dir.0, flags);
        args.set("mtp_window", Arg::Int(4096));
        args.set("model_name", Arg::Str("nemochonk-nano-95b-a7b-preview".into()));
        let sidecars = preflight(&dir.0, &args, &host(128, 124)).unwrap().flash.unwrap();
        let parser = options::parser("crucible", "test", 80);
        let mut spy = SpyStartup::new(vec!["crucible".into()]);
        let engine = family_init::set_flash_options(&mut Main { s: &mut spy, parser }, &mut args, &sidecars);
        (engine, args, spy.stderr + &spy.stdout)
    };
    let (engine, args, _) = start(&[]);
    assert_eq!(engine, ["--no-mtp"]);
    assert_eq!(args.int("mtp_window"), Some(0));
    assert_eq!(args.str("model_name").as_deref(), Some(flash::MODEL_NAME));

    let (mtp, tower) = (dir.0.join("draft.st"), dir.0.join(flash::TOWER_FILE));
    write_draft(&mtp);
    write_tower(&tower);
    let (mtp, tower) = (mtp.to_str().unwrap(), tower.to_str().unwrap());
    let (engine, args, _) = start(&["--mtp", mtp]);
    assert_eq!(engine, ["--mtp", mtp, "--vision-tower", tower]);
    assert_eq!(args.int("mtp_window"), Some(4096));
    // The vision setup reads the path of a tower that the search found.
    assert_eq!(args.str("vision_tower").as_deref(), Some(tower));
}

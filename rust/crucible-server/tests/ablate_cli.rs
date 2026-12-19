//! CLI wiring and fail-closed validation tests for `--ablate <path>` and `--ablate-mode request|all`.
use crucible_server::cli::argparse::Arg;
use crucible_server::cli::native::NativeStartup;
use crucible_server::cli::options::parser;
use crucible_server::cli::run;
use crucible_server::cli::startup::Flow;
use crucible_server::cli::zero_config::scan_serve_argv;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static COUNTER: AtomicU64 = AtomicU64::new(0);
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("crucible_ablate_cli_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_minimal_tokenizer(dir: &Path) {
    fs::write(
        dir.join("tokenizer.json"),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[
            {"id":248044,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248045,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248046,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248058,"content":"<tool_call>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248059,"content":"</tool_call>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248068,"content":"<think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248069,"content":"</think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        ],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":{"a":0,"b":1,"<|endoftext|>":248044,"<|im_start|>":248045,"<|im_end|>":248046,"<tool_call>":248058,"</tool_call>":248059,"<think>":248068,"</think>":248069},"merges":[]}}"#,
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token":"<|endoftext|>","chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"}"#,
    )
    .unwrap();
}

#[test]
fn parser_and_zero_config_accept_ablate_flags() {
    let p = parser("crucible-server", "0.48.1", 80);

    let default_args = p.parse_args(&["/ckpt".into()]).expect("default");
    assert!(matches!(default_args.get("ablate"), Some(Arg::None)));
    assert!(matches!(default_args.get("ablate_mode"), Some(Arg::None)));

    let req_args = p
        .parse_args(&["/ckpt".into(), "--ablate".into(), "/sidecar/abliteration_edit.safetensors".into()])
        .expect("ablate path");
    assert_eq!(req_args.get("ablate").and_then(Arg::str), Some("/sidecar/abliteration_edit.safetensors"));
    assert!(matches!(req_args.get("ablate_mode"), Some(Arg::None)));

    let mode_req = p
        .parse_args(&[
            "/ckpt".into(),
            "--ablate".into(),
            "/sidecar/edit.safetensors".into(),
            "--ablate-mode".into(),
            "request".into(),
        ])
        .expect("mode request");
    assert_eq!(mode_req.get("ablate_mode").and_then(Arg::str), Some("request"));

    let mode_all = p
        .parse_args(&[
            "/ckpt".into(),
            "--ablate".into(),
            "/sidecar/edit.safetensors".into(),
            "--ablate-mode".into(),
            "all".into(),
        ])
        .expect("mode all");
    assert_eq!(mode_all.get("ablate_mode").and_then(Arg::str), Some("all"));

    assert!(p.parse_args(&["/ckpt".into(), "--ablate-mode".into(), "invalid".into()]).is_err());

    // zero_config::scan_serve_argv must treat both flags as taking a value, never as the checkpoint.
    let argv: Vec<String> = [
        "crucible",
        "--ablate",
        "/sidecar/edit.safetensors",
        "--ablate-mode",
        "request",
        "/models/nemochonk",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (filtered, ckpt_idx, _) = scan_serve_argv(&argv);
    assert_eq!(ckpt_idx, Some(5));
    assert_eq!(filtered[5], "/models/nemochonk");

    let argv_eq: Vec<String> = [
        "crucible",
        "--ablate=/sidecar/edit.safetensors",
        "--ablate-mode=all",
        "/models/nemochonk",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (filtered_eq, ckpt_idx_eq, _) = scan_serve_argv(&argv_eq);
    assert_eq!(ckpt_idx_eq, Some(3));
    assert_eq!(filtered_eq[3], "/models/nemochonk");
}

#[test]
fn cli_rejects_missing_ablate_file_orphan_mode_and_unsupported_families() {
    let _guard = ENV_LOCK.lock().unwrap();
    unsafe {
        std::env::remove_var("CRUCIBLE_ABLATE");
        std::env::remove_var("CRUCIBLE_ABLATE_MODE");
    }

    let s = Scratch::new("reject");
    let sidecar = s.0.join("edit.safetensors");
    fs::write(&sidecar, b"placeholder").unwrap();

    let flash_ckpt = s.0.join("flash");
    fs::create_dir_all(&flash_ckpt).unwrap();
    fs::write(flash_ckpt.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();

    // Missing file -> exit 2.
    let missing = s.0.join("does_not_exist.safetensors");
    let argv_missing: Vec<String> = [
        "crucible-server",
        flash_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--ablate",
        missing.to_str().unwrap(),
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st = NativeStartup::new(argv_missing);
    assert_eq!(run::main(&mut st), Flow::Exit(2));

    // Directory instead of file -> exit 2.
    let argv_dir: Vec<String> = [
        "crucible-server",
        flash_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--ablate",
        s.0.to_str().unwrap(),
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st_dir = NativeStartup::new(argv_dir);
    assert_eq!(run::main(&mut st_dir), Flow::Exit(2));

    // --ablate-mode without --ablate or CRUCIBLE_ABLATE -> exit 2.
    let argv_orphan: Vec<String> = [
        "crucible-server",
        flash_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--ablate-mode",
        "request",
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st_orphan = NativeStartup::new(argv_orphan);
    assert_eq!(run::main(&mut st_orphan), Flow::Exit(2));

    // Unsupported family (Hy4) -> exit 2.
    let hy4_ckpt = s.0.join("hy4");
    fs::create_dir_all(&hy4_ckpt).unwrap();
    fs::write(hy4_ckpt.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
    let argv_hy4: Vec<String> = [
        "crucible-server",
        hy4_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--ablate",
        sidecar.to_str().unwrap(),
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st_hy4 = NativeStartup::new(argv_hy4);
    assert_eq!(run::main(&mut st_hy4), Flow::Exit(2));

    // Unsupported family (DeepSeek-V4.1) -> exit 2.
    let ds_ckpt = s.0.join("deepseek");
    fs::create_dir_all(&ds_ckpt).unwrap();
    fs::write(
        ds_ckpt.join("config.json"),
        r#"{"model_type":"deepseek_v41","max_position_embeddings":163840}"#,
    )
    .unwrap();
    let argv_ds: Vec<String> = [
        "crucible-server",
        ds_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--ablate",
        sidecar.to_str().unwrap(),
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st_ds = NativeStartup::new(argv_ds);
    assert_eq!(run::main(&mut st_ds), Flow::Exit(2));
}

#[test]
fn cli_maps_ablate_flags_to_engine_env_and_preserves_env_backward_compat() {
    let _guard = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("forward");
    let sidecar = s.0.join("abliteration_edit.safetensors");
    fs::write(&sidecar, b"dummy").unwrap();

    let ckpt = s.0.join("flash_ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
    write_minimal_tokenizer(&ckpt);

    let env_log = s.0.join("env.txt");
    let fake_engine = s.0.join("fake_engine.sh");
    fs::write(
        &fake_engine,
        format!(
            "#!/bin/sh\nprintf 'ABLATE=%s\\nMODE=%s\\n' \"$CRUCIBLE_ABLATE\" \"$CRUCIBLE_ABLATE_MODE\" > \"{}\"\nexit 2\n",
            env_log.to_str().unwrap()
        ),
    )
    .unwrap();
    let mut perms = fs::metadata(&fake_engine).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_engine, perms).unwrap();

    let run_case = |extra: &[&str]| -> String {
        let _ = fs::remove_file(&env_log);
        let mut argv: Vec<String> = vec![
            "crucible-server".into(),
            ckpt.to_str().unwrap().into(),
            "--engine".into(),
            fake_engine.to_str().unwrap().into(),
            "--no-update-check".into(),
        ];
        argv.extend(extra.iter().map(|x| (*x).to_string()));
        let mut st = NativeStartup::new(argv);
        let _ = run::main(&mut st);
        fs::read_to_string(&env_log).expect("fake engine must have run")
    };

    // 1. --ablate PATH defaults to CRUCIBLE_ABLATE_MODE=request.
    unsafe {
        std::env::remove_var("CRUCIBLE_ABLATE");
        std::env::remove_var("CRUCIBLE_ABLATE_MODE");
    }
    let out_req = run_case(&["--ablate", sidecar.to_str().unwrap()]);
    assert_eq!(out_req, format!("ABLATE={}\nMODE=request\n", sidecar.to_str().unwrap()));

    // 2. --ablate PATH --ablate-mode all clears CRUCIBLE_ABLATE_MODE (process-wide).
    let out_all = run_case(&["--ablate", sidecar.to_str().unwrap(), "--ablate-mode", "all"]);
    assert_eq!(out_all, format!("ABLATE={}\nMODE=\n", sidecar.to_str().unwrap()));

    // 3. Env-only backward compatibility: CRUCIBLE_ABLATE without CRUCIBLE_ABLATE_MODE stays process-wide.
    unsafe {
        std::env::set_var("CRUCIBLE_ABLATE", sidecar.to_str().unwrap());
        std::env::remove_var("CRUCIBLE_ABLATE_MODE");
    }
    let out_env_all = run_case(&[]);
    assert_eq!(out_env_all, format!("ABLATE={}\nMODE=\n", sidecar.to_str().unwrap()));

    // 4. Env-only backward compatibility: CRUCIBLE_ABLATE + CRUCIBLE_ABLATE_MODE=request stays request.
    unsafe {
        std::env::set_var("CRUCIBLE_ABLATE", sidecar.to_str().unwrap());
        std::env::set_var("CRUCIBLE_ABLATE_MODE", "request");
    }
    let out_env_req = run_case(&[]);
    assert_eq!(out_env_req, format!("ABLATE={}\nMODE=request\n", sidecar.to_str().unwrap()));

    // Cleanup env.
    unsafe {
        std::env::remove_var("CRUCIBLE_ABLATE");
        std::env::remove_var("CRUCIBLE_ABLATE_MODE");
    }
}

fn write_glm5next_tokenizer(dir: &Path) {
    fs::write(
        dir.join("chat_template.jinja"),
        "{{ reasoning_effort }}{% if add_generation_prompt %}<think>{% endif %}",
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        r#"{"model":{"type":"WordLevel","unk_token":"unknown","vocab":{
            "unknown":0,"plan":1,"OK":2,"low":3,"<|endoftext|>":154820,"<|user|>":154827,"<|observation|>":154829,
            "<|begin_of_image|>":154830,"<|end_of_image|>":154831,"<|image|>":154854,"<think>":154841,"</think>":154842}},
            "added_tokens":[
                {"id":154841,"content":"<think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                {"id":154842,"content":"</think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#,
    )
    .unwrap();
}

fn write_inkling2_tokenizer(dir: &Path) {
    let mut vocab = vec![r#""a":0,"b":1"#.to_string()];
    let mut added = Vec::new();
    for &(tok, id) in &crucible_chat::inkling2::SPECIAL_IDS {
        vocab.push(format!(r#""{tok}":{id}"#));
        added.push(format!(
            r#"{{"id":{id},"content":"{tok}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#
        ));
    }
    fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"post_processor":null,"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":{{{}}},"merges":[]}}}}"#,
            added.join(","),
            vocab.join(","),
        ),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token":"<|content_model_end_sampling|>","chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"}"#,
    )
    .unwrap();
}

#[test]
fn cli_supports_glm5_inkling2_qwen4_moe_and_rejects_qwen4_dense_with_exact_error() {
    let s = Scratch::new("families");
    let sidecar = s.0.join("abliteration_edit.safetensors");
    fs::write(&sidecar, b"dummy").unwrap();

    let bin = env!("CARGO_BIN_EXE_crucible-server");

    // 1. GLM-5.3-Flash, Inkling-2-Mini, and Qwen4 MoE must accept --ablate and forward CRUCIBLE_ABLATE + MODE=request.
    for (tag, cfg_json) in [
        ("glm5_next", r#"{"model_type":"glm5_next","max_position_embeddings":131072}"#),
        ("inkling2_loop", r#"{"model_type":"inkling2_loop","max_position_embeddings":131072}"#),
        ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#),
    ] {
        let ckpt = s.0.join(tag);
        fs::create_dir_all(&ckpt).unwrap();
        fs::write(ckpt.join("config.json"), cfg_json).unwrap();
        match tag {
            "glm5_next" => write_glm5next_tokenizer(&ckpt),
            "inkling2_loop" => write_inkling2_tokenizer(&ckpt),
            _ => write_minimal_tokenizer(&ckpt),
        }

        let env_log = s.0.join(format!("env_{tag}.txt"));
        let fake_engine = s.0.join(format!("fake_engine_{tag}.sh"));
        fs::write(
            &fake_engine,
            format!(
                "#!/bin/sh\nprintf 'ABLATE=%s\\nMODE=%s\\n' \"$CRUCIBLE_ABLATE\" \"$CRUCIBLE_ABLATE_MODE\" > \"{}\"\nexit 2\n",
                env_log.to_str().unwrap()
            ),
        )
        .unwrap();
        let mut perms = fs::metadata(&fake_engine).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_engine, perms).unwrap();

        let out = std::process::Command::new(bin)
            .env_remove("CRUCIBLE_ABLATE")
            .env_remove("CRUCIBLE_ABLATE_MODE")
            .args([
                "serve",
                ckpt.to_str().unwrap(),
                "--engine",
                fake_engine.to_str().unwrap(),
                "--no-update-check",
                "--no-vision",
                "--ablate",
                sidecar.to_str().unwrap(),
            ])
            .output()
            .expect("spawn crucible-server");
        let got = fs::read_to_string(&env_log).unwrap_or_else(|e| {
            panic!(
                "{tag}: fake engine did not run ({e}); status={:?}, stderr={}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            )
        });
        assert_eq!(got, format!("ABLATE={}\nMODE=request\n", sidecar.to_str().unwrap()), "{tag}");
    }

    // 2. Qwen4 dense must fail closed with the Qwen4 dense family name (not DeepSeek-V4.1).
    let q4d_ckpt = s.0.join("qwen4_dense");
    fs::create_dir_all(&q4d_ckpt).unwrap();
    fs::write(q4d_ckpt.join("config.json"), r#"{"model_type":"qwen4","max_position_embeddings":262144}"#).unwrap();
    let q4d_out = std::process::Command::new(bin)
        .env_remove("CRUCIBLE_ABLATE")
        .env_remove("CRUCIBLE_ABLATE_MODE")
        .args([
            "serve",
            q4d_ckpt.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--ablate",
            sidecar.to_str().unwrap(),
        ])
        .output()
        .expect("spawn crucible-server for qwen4_dense");
    assert_eq!(q4d_out.status.code(), Some(2));
    let q4d_err = String::from_utf8_lossy(&q4d_out.stderr);
    assert!(
        q4d_err.contains("--ablate is not supported for Qwen4 dense checkpoints"),
        "unexpected stderr: {q4d_err}"
    );
    assert!(!q4d_err.contains("DeepSeek-V4.1"), "wrong family in stderr: {q4d_err}");

    // 3. DeepSeek-V4.1 must fail closed with its own family name.
    let ds_ckpt = s.0.join("deepseek_v41");
    fs::create_dir_all(&ds_ckpt).unwrap();
    fs::write(ds_ckpt.join("config.json"), r#"{"model_type":"deepseek_v41","max_position_embeddings":163840}"#)
        .unwrap();
    let ds_out = std::process::Command::new(bin)
        .env_remove("CRUCIBLE_ABLATE")
        .env_remove("CRUCIBLE_ABLATE_MODE")
        .args([
            "serve",
            ds_ckpt.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--ablate",
            sidecar.to_str().unwrap(),
        ])
        .output()
        .expect("spawn crucible-server for deepseek_v41");
    assert_eq!(ds_out.status.code(), Some(2));
    let ds_err = String::from_utf8_lossy(&ds_out.stderr);
    assert!(
        ds_err.contains("--ablate is not supported for DeepSeek-V4.1 checkpoints"),
        "unexpected stderr: {ds_err}"
    );
}

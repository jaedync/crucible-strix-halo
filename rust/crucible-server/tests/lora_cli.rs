//! CLI wiring and fail-closed validation tests for startup LoRA adapters.
use crucible_server::cli::argparse::Arg;
use crucible_server::cli::native::NativeStartup;
use crucible_server::cli::options::parser;
use crucible_server::cli::run;
use crucible_server::cli::startup::Flow;
use crucible_server::cli::uma_fit::{HostMemory, MemoryClass};
use crucible_server::cli::zero_config::{prepare_serve_with, scan_serve_argv};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("crucible_lora_cli_{tag}_{}_{id}", std::process::id()));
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

fn adapter(dir: &Path, target: &str, input: u64, output: u64) {
    use std::io::Write;
    fs::create_dir_all(dir).unwrap();
    let module = target.rsplit('.').next().unwrap();
    fs::write(
        dir.join("adapter_config.json"),
        format!(r#"{{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":["{module}"]}}"#),
    )
    .unwrap();
    let a = 4 * input;
    let end = a + 4 * output;
    let header = format!(
        r#"{{
        "base_model.model.{target}.lora_A.default.weight":{{"dtype":"BF16","shape":[2,{input}],"data_offsets":[0,{a}]}},
        "base_model.model.{target}.lora_B.default.weight":{{"dtype":"BF16","shape":[{output},2],"data_offsets":[{a},{end}]}}
    }}"#
    );
    let mut file = fs::File::create(dir.join("adapter_model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + end).unwrap();
}

#[test]
fn lora_preflight_rejects_bad_adapters_before_launch_even_without_auto_fit() {
    let s = Scratch::new("preflight");
    let ckpt = s.0.join("flash");
    let dir = s.0.join("adapter");
    fs::create_dir_all(&ckpt).unwrap();
    fs::create_dir_all(&dir).unwrap();
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
    write_minimal_tokenizer(&ckpt);
    let marker = s.0.join("launched");
    let engine = s.0.join("engine");
    fs::write(&engine, format!("#!/bin/sh\n: > '{}'\nexit 1\n", marker.display())).unwrap();
    fs::set_permissions(&engine, fs::Permissions::from_mode(0o755)).unwrap();
    let host = HostMemory {
        mem_total_kb: None,
        mem_available_kb: None,
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Unknown,
    };
    let check = || {
        let mut argv = vec![
            "crucible".into(),
            ckpt.display().to_string(),
            "--no-update-check".into(),
            "--engine".into(),
            engine.display().to_string(),
            format!("--lora={}", dir.display()),
        ];
        assert_eq!(run::main(&mut NativeStartup::new(argv.clone())), Flow::Exit(2));
        assert!(!marker.exists());
        for flag in ["--no-auto-fit", "--serial"] {
            argv.push(flag.into());
            let err = prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default()).unwrap_err();
            assert!(err.contains("--lora"), "{err}");
            argv.pop();
        }
    };
    check();
    adapter(&dir, "model.layers.0.self_attn.o_proj", 6144, 2560); // GDN layer
    check();
    adapter(&dir, "model.layers.3.self_attn.o_proj", 4096, 2048); // wrong family
    check();
    adapter(&dir.join("peft"), "lm_head", 2560, 248320);
    fs::write(dir.join("adapter_config.json"), "{}").unwrap();
    check(); // Do not fall back to peft/ when root files are present.
}

#[test]
fn parser_and_zero_config_accept_lora_option() {
    let p = parser("crucible-server", "0.0.0", 80);
    let args = p.parse_args(&["/ckpt".into(), "--lora".into(), "/adapters/fix".into()]).expect("parsed ok");
    assert_eq!(args.get("lora").and_then(Arg::str), Some("/adapters/fix"));
    assert_eq!(args.get("checkpoint").and_then(Arg::str), Some("/ckpt"));

    let args_none = p.parse_args(&["/ckpt".into()]).expect("parsed ok");
    assert!(matches!(args_none.get("lora"), Some(Arg::None)));
    assert!(matches!(args_none.get("lora_scale"), Some(Arg::None)));
    let argv = ["crucible", "--lora-scale", "0.75", "--lora=/adapter", "/ckpt"].map(String::from);
    assert_eq!(scan_serve_argv(&argv).1, Some(4));
    let scaled = p.parse_args(&argv[1..]).unwrap();
    assert_eq!(scaled.get("lora_scale").and_then(Arg::float), Some(0.75));

    // zero_config::scan_serve_argv must treat `--lora` as taking a value, never as the checkpoint.
    let argv: Vec<String> = ["crucible", "--lora", "/adapters/fix", "/ckpt"].iter().map(|s| s.to_string()).collect();
    let (filtered, ckpt_idx, _) = scan_serve_argv(&argv);
    assert_eq!(ckpt_idx, Some(3));
    assert_eq!(filtered[3], "/ckpt");

    let argv_eq: Vec<String> = ["crucible", "--lora=/adapters/fix", "/ckpt"].iter().map(|s| s.to_string()).collect();
    let (filtered_eq, ckpt_idx_eq, _) = scan_serve_argv(&argv_eq);
    assert_eq!(ckpt_idx_eq, Some(2));
    assert_eq!(filtered_eq[2], "/ckpt");
}

#[test]
fn lora_scale_requires_a_nano_adapter_except_for_unit_scale() {
    let s = Scratch::new("scale");
    let ckpt = s.0.join("nano");
    fs::create_dir_all(&ckpt).unwrap();
    fs::write(ckpt.join("params.json"), r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},
        "moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#).unwrap();
    fs::write(ckpt.join("tekken.json"), "{}").unwrap();
    let lora_dir = s.0.join("adapter");
    adapter(&lora_dir, "layers.32.self_attn.q_proj", 3072, 4096);
    let host = HostMemory {
        mem_total_kb: Some(128 << 20), mem_available_kb: Some(32 << 20),
        hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    let prepare = |scale: &str, lora: bool| {
        let mut argv = vec!["crucible".into(), ckpt.display().to_string(), "--offline".into(),
            "--no-auto-fit".into(), "--no-auto-mtp".into(), format!("--lora-scale={scale}")];
        if lora {
            argv.push(format!("--lora={}", lora_dir.display()));
        }
        prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default())
    };
    assert!(prepare("1", false).unwrap_err().contains("requires --lora"));
    for scale in ["0", "-0", "-0.1", "NaN", "inf", "-inf", "1e400", "1e-100", "64.000001"] {
        let err = prepare(scale, true).unwrap_err();
        assert!(err.contains("--lora-scale"), "{scale}: {err}");
    }
    // A low memory limit makes successful header validation observable without model weights.
    for scale in ["1e-35", "0.625", "1", "64"] {
        let err = prepare(scale, true).unwrap_err();
        assert!(err.contains("UMA memory fit refused"), "{scale}: {err}");
    }
    fs::remove_file(ckpt.join("params.json")).unwrap();
    for (cfg, input, output) in [
        (r#"{"model_type":"qwen4_exp"}"#, 6144, 2560),
        (r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, 4096, 2048),
    ] {
        fs::write(ckpt.join("config.json"), cfg).unwrap();
        adapter(&lora_dir, "model.layers.3.self_attn.o_proj", input, output);
        let err = prepare("0.5", true).unwrap_err();
        assert!(err.contains("--lora-scale") && err.contains("Nano"), "{err}");
        prepare("1", true).unwrap();
    }
}

#[test]
fn cli_rejects_bad_lora_paths_and_unsupported_families() {
    let s = Scratch::new("rejects");
    let lora_dir = s.0.join("lora");
    fs::create_dir_all(&lora_dir).unwrap();

    let flash_ckpt = s.0.join("flash");
    fs::create_dir_all(&flash_ckpt).unwrap();
    fs::write(flash_ckpt.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();

    // Empty --lora "" must fail with exit 2 even though $PWD exists.
    let argv_empty: Vec<String> = [
        "crucible-server",
        flash_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--lora",
        "",
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st_empty = NativeStartup::new(argv_empty);
    assert_eq!(run::main(&mut st_empty), Flow::Exit(2));

    // Missing directory -> exit 2.
    let missing = s.0.join("does_not_exist");
    let argv: Vec<String> = [
        "crucible-server",
        flash_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--lora",
        missing.to_str().unwrap(),
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st = NativeStartup::new(argv);
    assert_eq!(run::main(&mut st), Flow::Exit(2));

    // Traversal ('..') -> exit 2.
    let trav = format!("{}/../lora", lora_dir.to_str().unwrap());
    let argv_trav: Vec<String> = [
        "crucible-server",
        flash_ckpt.to_str().unwrap(),
        "--no-update-check",
        "--lora",
        &trav,
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let mut st_trav = NativeStartup::new(argv_trav);
    assert_eq!(run::main(&mut st_trav), Flow::Exit(2));

    // Unsupported families: Qwen4 dense, GLM-5-Next, Inkling 2, Hy4-flash.
    let unsupported = [
        (
            "qwen4_dense",
            r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":4,"intermediate_size":12288,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"max_position_embeddings":524288}}"#,
        ),
        (
            "glm5next",
            r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text","hidden_size":2048,"num_hidden_layers":4,"max_position_embeddings":131072}}"#,
        ),
        (
            "inkling2",
            r#"{"model_type":"inkling2_loop","eos_token_id":200006,"text_config":{"model_type":"inkling2_loop_text","model_max_length":1048576,"hidden_size":2304,"num_hidden_layers":24,"num_key_value_heads":8,"head_dim":128,"sliding_window_size":1024,"sconv_kernel_size":4,"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#,
        ),
        ("hy4", r#"{"model_type":"hy_v4_flash","num_hidden_layers":4,"max_position_embeddings":65536}"#),
    ];
    for (name, cfg) in unsupported {
        let ckpt = s.0.join(name);
        fs::create_dir_all(&ckpt).unwrap();
        fs::write(ckpt.join("config.json"), cfg).unwrap();
        let argv_u: Vec<String> = [
            "crucible-server",
            ckpt.to_str().unwrap(),
            "--no-update-check",
            "--lora",
            lora_dir.to_str().unwrap(),
        ]
        .iter()
        .map(|x| x.to_string())
        .collect();
        let mut st_u = NativeStartup::new(argv_u);
        assert_eq!(run::main(&mut st_u), Flow::Exit(2), "expected exit 2 for {name}");
    }
}

#[test]
fn cli_forwards_lora_argument_to_engine_in_batched_and_serial_modes() {
    let s = Scratch::new("forward");
    let lora_dir = s.0.join("lora_adapter");
    adapter(&lora_dir.join("peft"), "model.language_model.layers.47.self_attn.o_proj", 6144, 2560);

    let ckpt = s.0.join("flash_ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
    write_minimal_tokenizer(&ckpt);

    // Fake engine executable that records its exact argv and exits cleanly with non-zero so startup stops fast.
    for (mode_name, extra_flag) in [("batched", None), ("serial", Some("--serial"))] {
        let log_file = s.0.join(format!("argv_{mode_name}.txt"));
        let fake_engine = s.0.join(format!("fake_engine_{mode_name}.sh"));
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\nexit 2\n",
            log_file.to_str().unwrap()
        );
        fs::write(&fake_engine, script).unwrap();
        let mut perms = fs::metadata(&fake_engine).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_engine, perms).unwrap();

        let mut argv: Vec<String> = vec![
            "crucible-server".into(),
            ckpt.to_str().unwrap().into(),
            "--engine".into(),
            fake_engine.to_str().unwrap().into(),
            "--no-update-check".into(),
            "--lora".into(),
            lora_dir.to_str().unwrap().into(),
            "--lora-scale=1".into(),
        ];
        if let Some(f) = extra_flag {
            argv.push(f.into());
        }
        let mut st = NativeStartup::new(argv);
        let flow = run::main(&mut st);
        assert_ne!(flow, Flow::Return(0), "{mode_name}: fake engine exited 2");

        let recorded = fs::read_to_string(&log_file).expect("fake engine must have run and written argv");
        let lines: Vec<&str> = recorded.lines().collect();
        assert!(!lines.contains(&"--lora-scale"));
        let pos = lines.iter().position(|&x| x == "--lora").expect("engine argv must include --lora");
        assert_eq!(lines.get(pos + 1).copied(), Some(lora_dir.to_str().unwrap()));
    }

    // The same engine transport must forward a DFlash2 checkpoint with a target-only cache.
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let recorder = s.0.join("fake_engine_batched.sh");
    adapter(&lora_dir, "model.layers.0.mlp.shared_expert.down_proj", 512, 2048);
    let argv = [
        "crucible-server",
        ckpt.to_str().unwrap(),
        "--no-update-check",
        "--engine",
        recorder.to_str().unwrap(),
        "--streams",
        "4",
        "--lora",
        lora_dir.to_str().unwrap(),
        "--dflash",
        ckpt.to_str().unwrap(),
        "--conversation-cache-mib",
        "1024",
        "--session-replay",
        "1",
    ];
    let mut st = NativeStartup::new(argv.map(str::to_owned).to_vec());
    let _ = run::main(&mut st);
    let recorded = fs::read_to_string(s.0.join("argv_batched.txt")).unwrap();
    let lines: Vec<_> = recorded.lines().collect();
    assert!(lines.windows(2).any(|w| w == ["--dflash", ckpt.to_str().unwrap()]));
    assert!(lines.windows(2).any(|w| w == ["--streams", "4"]));
    assert!(lines.windows(2).any(|w| w == ["--lora", lora_dir.to_str().unwrap()]));
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();

    // Without --lora, engine argv must not contain --lora at all.
    let log_none = s.0.join("argv_none.txt");
    let fake_none = s.0.join("fake_engine_none.sh");
    fs::write(&fake_none, format!("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\nexit 2\n", log_none.to_str().unwrap()))
        .unwrap();
    let mut perms = fs::metadata(&fake_none).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_none, perms).unwrap();
    let argv_none: Vec<String> = vec![
        "crucible-server".into(),
        ckpt.to_str().unwrap().into(),
        "--engine".into(),
        fake_none.to_str().unwrap().into(),
        "--no-update-check".into(),
    ];
    let mut st_none = NativeStartup::new(argv_none);
    let _ = run::main(&mut st_none);
    let recorded_none = fs::read_to_string(&log_none).expect("fake engine must have run without --lora");
    assert!(!recorded_none.lines().any(|x| x == "--lora"));
}

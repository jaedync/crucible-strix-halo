use super::*;
use crate::cli::family::FamilyId;
use crate::cli::formats;
use crate::cli::hf_hub::HfOptions;
use crate::cli::memory_fit;
use crate::cli::mtp_fetch::{self, MtpFetchOptions};
use crate::cli::options;
use crate::cli::run::CTX_DEFAULT;
use crate::cli::uma_fit::{self, HostMemory, MemoryClass};
use std::path::{Path, PathBuf};

#[test]
fn scan_serve_argv_matches_options_parser_and_handles_value_and_bool_flags() {
    let a1: Vec<String> = ["crucible", "--vision", "Qwen/Qwen4-35B-A3B-FP8"].iter().map(|s| s.to_string()).collect();
    let (f1, idx1, _) = scan_serve_argv(&a1);
    assert_eq!(idx1, Some(2));
    assert_eq!(f1[2], "Qwen/Qwen4-35B-A3B-FP8");

    let a2: Vec<String> =
        ["crucible", "--systemd", "--streams", "2", "/models/q4"].iter().map(|s| s.to_string()).collect();
    let (_, idx2, fl2) = scan_serve_argv(&a2);
    assert!(fl2.has_streams);
    assert_eq!(idx2, Some(4));

    // --lenient-fields and --extend-tool-tails take a value token; must not treat value as checkpoint.
    let a3: Vec<String> =
        ["crucible", "--lenient-fields", "off", "--extend-tool-tails", "0", "/models/q4"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    let (f3, idx3, _) = scan_serve_argv(&a3);
    assert_eq!(idx3, Some(5));
    assert_eq!(f3[5], "/models/q4");

    let a4: Vec<String> = ["crucible", "--version"].iter().map(|s| s.to_string()).collect();
    let (_, _, fl4) = scan_serve_argv(&a4);
    assert!(fl4.help_or_version);
}

#[test]
fn batch_moe_fit_reserves_phase_scratch_at_every_launch_width() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-moe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
    let checkpoint = dir.to_str().unwrap();
    let (fp, storage, moe) =
        uma_fit::measure_checkpoint_for_window(&dir, 4096, None, crate::cli::moe_fit::MoeFit::default());
    // One shared context and the native phase arena fit, with the 4 GiB wide-batch margin.
    let budget = uma_fit::QsaLayout {
        streams: 12, ctx: CTX_DEFAULT, reserve_mib: 11264, ..Default::default()
    }.budget(&dir, &fp, storage, moe).total() + (4096 << 20);
    let host = HostMemory {
        mem_total_kb: Some(budget.div_ceil(1024)),
        mem_available_kb: None,
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    for k in ["8", "16", "32"] {
        let argv =
            ["crucible", "--no-auto-mtp", "--mtp-window=4096", "--moe-top-k", k, checkpoint].map(String::from);
        let launch =
            prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        let streams: i64 = launch.argv.windows(2).find(|p| p[0] == "--streams").unwrap()[1].parse().unwrap();
        if k == "8" { assert_eq!(streams, 12); } else { assert!(streams < 12, "{:?}", launch.argv); }
        assert!(!launch.argv.iter().any(|s| s == "--short-streams"));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn mtp_window_changes_auto_fit_before_engine_start() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-window-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    // 60 GiB minus 11 GiB reserve, 4 GiB cushion, 2 GiB checkpoints, phase scratch and 30 GiB weights:
    // one shared pool and 12 bounded MTP windows fit, but 12 full windows do not.
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
    let host = HostMemory {
        mem_total_kb: Some(60 * 1024 * 1024),
        mem_available_kb: None,
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    for (args, streams) in [
        (vec![], "8"),
        (vec!["--mtp-window=4096"], "12"),
        (vec!["--kv-cache-dtype=q8", "--mtp-window=0"], "12"),
        (vec!["--kv-cache-dtype=q8", "--kv-cache-dtype=fp16"], "8"),
        (vec!["--mtp-win", "4_096"], "12"),
        (vec!["--mtp-window", "4096", "--mtp-window=0"], "8"),
    ] {
        let mut argv = vec!["crucible".to_owned(), "--no-auto-mtp".to_owned()];
        argv.extend(args.into_iter().map(str::to_owned));
        argv.push(dir.to_string_lossy().into_owned());
        let prepared = prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert!(prepared.argv.windows(2).any(|p| p == ["--streams", streams]), "{:?}", prepared.argv);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn paged_auto_fit_never_switches_to_static_short_slots() {
    let dir = std::env::temp_dir().join(format!("crucible-kv-fit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
    let host = HostMemory {
        mem_total_kb: Some(94 * 1024 * 1024),
        mem_available_kb: Some(76 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Mid96G,
    };
    let prepare = |extra: &[&str]| {
        let mut argv = vec!["crucible".into(), "--offline".into(), "--no-state-dir".into(), dir.to_string_lossy().into_owned()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap().argv
    };
    for option in [
        &[][..], &["--kv-idle-shrink-seconds", "0"], &["--kv-cold-max-idle-seconds", "600"], &["--kv-min-segments", "2"],
    ] {
        let args = prepare(option);
        assert!(!args.iter().any(|s| s == "--short-streams"), "{args:?}");
        assert!(args.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{args:?}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn prepare_serve_inserts_before_double_dash_and_respects_short_ctx_and_mtp_window_zero() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("ngram_embedding.safetensors"), vec![0u8; 64]).unwrap();

    let host_128 = HostMemory {
        mem_total_kb: Some(125 * 1024 * 1024),
        mem_available_kb: Some(120 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let argv: Vec<String> = ["crucible", "--", dir.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
    let prep = prepare_serve_with(&argv, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
    assert!(prep.set_ple_host);
    let dd_pos = prep.argv.iter().position(|a| a == "--").unwrap();
    let st_pos = prep.argv.iter().position(|a| a == "--streams").unwrap();
    assert!(st_pos < dd_pos, "injected flags must come before '--': {:?}", prep.argv);

    // On a small/tight host with explicit --short-ctx 131072, auto-fit must not inject a smaller --ctx.
    let host_small = HostMemory {
        mem_total_kb: Some(64 * 1024 * 1024),
        mem_available_kb: Some(60 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Small,
    };
    let argv_sc: Vec<String> = [
        "crucible",
        dir.to_str().unwrap(),
        "--streams",
        "2",
        "--short-streams",
        "1",
        "--short-ctx",
        "131072",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let prep_sc =
        prepare_serve_with(&argv_sc, Some("0"), &host_small, &HfOptions::default(), &MtpFetchOptions::default())
            .unwrap();
    assert!(!prep_sc.argv.iter().any(|a| a == "--ctx"), "must not lower --ctx below --short-ctx: {:?}", prep_sc.argv);

    // --mtp-window 0 warms full prompt and does NOT disable MTP auto-fetch; unrecognized MTP weights skip safely.
    let unk_norm: Vec<u8> = vec![0x42; mtp_fetch::MTP_NORM_DIM * 2];
    let norm_hdr = format!(
        "{{\"{}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        mtp_fetch::MTP_NORM_TENSOR_NAME,
        mtp_fetch::MTP_NORM_DIM,
        unk_norm.len()
    );
    let mut norm_blob = Vec::new();
    norm_blob.extend_from_slice(&(norm_hdr.len() as u64).to_le_bytes());
    norm_blob.extend_from_slice(norm_hdr.as_bytes());
    norm_blob.extend_from_slice(&unk_norm);
    std::fs::write(dir.join("s1.safetensors"), norm_blob).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"s1.safetensors","mtp.fc_hidden.trellis":"s1.safetensors"}}"#,
    )
    .unwrap();
    let argv_mtp0: Vec<String> =
        ["crucible", "--offline", dir.to_str().unwrap(), "--mtp-window", "0"].iter().map(|s| s.to_string()).collect();
    let prep_unk =
        prepare_serve_with(&argv_mtp0, Some("1"), &host_128, &HfOptions::default(), &MtpFetchOptions::default())
            .unwrap();
    assert!(
        prep_unk.notes.iter().any(|n| n.contains("unrecognized Qwen4 MTP weights")),
        "expected skip note for unrecognized MTP pack, got {:?}",
        prep_unk.notes
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn colocated_qwen_keeps_vision_cache_and_ple_reserve() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-colocated-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":21474836480}}"#).unwrap();
    std::fs::write(dir.join("ngram_embedding.safetensors"), [0; 64]).unwrap();
    std::fs::write(dir.join("vision_k6.safetensors"), [0; 4096]).unwrap();
    let host = HostMemory {
        mem_total_kb: Some(128 << 20), mem_available_kb: Some(64 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    let argv = ["crucible", "--offline", "--no-state-dir", dir.to_str().unwrap(), "--streams", "3",
        "--ctx", "524288", "--vision", "--fit", "off"].map(String::from);
    let prepare = |args: &[String]| prepare_serve_with(args, Some("1"), &host, &HfOptions::default(), &MtpFetchOptions::default());
    let prepared = prepare(&argv).unwrap();
    for pair in [["--streams", "3"], ["--conversation-cache-mib", "0"], ["--host-reserve-mib", "14336"]] {
        assert!(prepared.argv.windows(2).any(|w| w == pair), "{:?}", prepared.argv);
    }
    let mut raised = argv.to_vec();
    raised.extend(["--host-reserve-mib=8192".into(), "--prompt-cache-ram-margin-gib=16".into()]);
    let notes = prepare(&raised).unwrap().notes;
    assert!(notes.iter().any(|n| n.contains("--host-reserve-mib 16384")), "{notes:?}");
    let tight = HostMemory { mem_available_kb: Some(55 << 20), ..host.clone() };
    let below = HostMemory { mem_available_kb: Some(54 << 20), ..host.clone() };
    let prepare_reserved = |args: &[String]| {
        prepare_serve_with(args, Some("1"), &tight, &HfOptions::default(), &MtpFetchOptions::default())
    };
    let mut reserved = argv.to_vec();
    reserved.extend(["--admission-reserve-mib".into(), "20480".into()]);
    let refusal = prepare_serve_with(&reserved, Some("1"), &below, &Default::default(), &Default::default()).unwrap_err();
    assert!(refusal.contains("cache 2048 MiB"), "{refusal}");
    let admitted = prepare_reserved(&reserved).unwrap();
    let cache = |prep: &PreparedServe| {
        let pos = prep.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
        prep.argv[pos + 1].parse::<i64>().unwrap()
    };
    assert_eq!(cache(&admitted), 0, "{:?}", admitted.argv);
    reserved.extend(["--host-reserve-mib".into(), "14336".into()]);
    assert_eq!(cache(&prepare_reserved(&reserved).unwrap()), cache(&admitted));
    reserved.extend(["--conversation-cache-mib".into(), "9700".into()]);
    assert!(prepare_reserved(&reserved).unwrap_err().contains("cache 9700 MiB"));
    let mut large = argv.to_vec();
    large.extend(["--kv-min-segments".into(), "128".into()]);
    let err = prepare(&large).unwrap_err();
    assert!(err.contains("shared KV pool (segment floor)") && err.contains("cache 2048 MiB"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn opt_in_update_requires_a_bare_flag() {
    for arg in ["--update-check=false", "--update-check=0", "--update-check="] {
        let (_, _, flags) = scan_serve_argv(&["crucible", arg, "ckpt"].map(String::from));
        assert!(!flags.update_check, "{arg}");
    }
}

#[test]
fn opt_in_zero_idle_allows_glm_to_drop_the_host_cache() {
    let parser = options::parser("serve", "", 80);
    // --cache-idle-minutes 0 allows dropping cache even in serial mode, and batch mode allows --cache-probation 0.
    for extra in [&["--cache-idle-minutes", "0"][..], &["--serial", "--cache-idle-minutes", "0"][..], &["--cache-probation", "0"][..]] {
        let mut argv = vec!["model".to_string()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        let args = options::Args(parser.parse_args(&argv).unwrap());
        let mut rec = uma_fit::UmaDefaults {
            class: MemoryClass::Full128G, streams: 2, ctx: 262144, short_streams: 0, short_ctx: 0,
            conversation_cache_mib: 2048, host_reserve_mib: 11264,
        };
        assert!(step_down_paged_defaults(FamilyId::Glm, &mut rec, &args, |_, cache| cache == 0), "{extra:?}");
        assert_eq!(rec.conversation_cache_mib, 0, "{extra:?}");
    }
    // When !has_cache_at_zero (--serial), any explicit --cache-probation (0 or 1) requires a nonzero cache
    // so step_down_paged_defaults agrees with run.rs and batch_backend.rs.
    for prob in ["0", "1"] {
        let args = options::Args(
            parser
                .parse_args(&["model", "--serial", "--cache-probation", prob].map(String::from))
                .unwrap(),
        );
        let mut rec = uma_fit::UmaDefaults {
            class: MemoryClass::Full128G, streams: 2, ctx: 262144, short_streams: 0, short_ctx: 0,
            conversation_cache_mib: 2048, host_reserve_mib: 11264,
        };
        assert!(
            !step_down_paged_defaults(FamilyId::Glm, &mut rec, &args, |_, cache| cache == 0),
            "--serial --cache-probation {prob} must not drop cache to 0"
        );
    }
    // When --short-streams is omitted (parser defaults it to 0), rec.short_streams still bounds stream step-down.
    let omitted_short = options::Args(parser.parse_args(&["model".to_string()]).unwrap());
    let mut rec = uma_fit::UmaDefaults {
        class: MemoryClass::Full128G, streams: 4, ctx: 262144, short_streams: 2, short_ctx: 65536,
        conversation_cache_mib: 2048, host_reserve_mib: 11264,
    };
    assert!(
        !step_down_paged_defaults(FamilyId::Glm, &mut rec, &omitted_short, |streams, _| streams <= 2),
        "step_down_paged_defaults must not lower streams to <= rec.short_streams"
    );
}

#[test]
fn glm_paged_kv_steps_to_zero_cache_with_state_dir_and_keeps_host_reserve() {
    let parser = options::parser("serve", "", 80);
    let args = options::Args(
        parser
            .parse_args(
                &["model", "--state-dir", "/tmp/states", "--host-reserve-mib", "6144"].map(String::from),
            )
            .unwrap(),
    );
    let mut rec = uma_fit::UmaDefaults {
        class: MemoryClass::Full128G,
        streams: 2,
        ctx: 262144,
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: 2048,
        host_reserve_mib: 11264,
    };
    assert!(step_down_paged_defaults(FamilyId::Glm, &mut rec, &args, |_, cache| cache == 0));
    assert_eq!(rec.conversation_cache_mib, 0);

    // When GLM auto-fit chooses 0 MiB cache (tight 128 GB memory), --host-reserve-mib is still injected.
    let dir = std::env::temp_dir().join(format!("crucible-zc-glm-zero-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":109000000000}}"#)
        .unwrap();
    let host = HostMemory {
        mem_total_kb: Some(124 << 20),
        mem_available_kb: Some(117 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    let argv = ["crucible", "--offline", "--no-auto-mtp", "--state-dir", "/tmp/states", dir.to_str().unwrap()]
        .map(String::from);
    let prep = prepare_for_backend(&argv, None, &host, &Default::default(), &Default::default(), true).unwrap();
    assert!(prep.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep.argv);
    assert!(prep.argv.iter().any(|a| a == "--host-reserve-mib"), "{:?}", prep.argv);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn one_glm_stream_prefills_4096_rows_only_when_the_same_layout_still_fits() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-glm-prefill-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
    let prepare = |available_kb: u64, extra: &[&str]| {
        let host = HostMemory {
            mem_total_kb: Some(124 << 20), mem_available_kb: Some(available_kb), hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Full128G,
        };
        let mut argv = ["crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap()].map(String::from).to_vec();
        argv.extend(extra.iter().map(|s| s.to_string()));
        prepare_for_backend(&argv, None, &host, &Default::default(), &Default::default(), true)
    };
    let count = |prep: &PreparedServe, flag: &str| prep.argv.iter().filter(|a| *a == flag).count();
    let has = |prep: &PreparedServe, flag: &str, value: &str| prep.argv.windows(2).any(|w| w == [flag, value]);

    let roomy = prepare(120 << 20, &["--streams", "1"]).unwrap();
    assert!(has(&roomy, "--prefill", "4096"), "{:?}", roomy.argv);
    assert_eq!(count(&prepare(120 << 20, &["--streams", "2"]).unwrap(), "--prefill"), 0);
    // An explicit value stays the only one. Zero selects the engine default.
    for rows in ["0", "2048", "4096"] {
        let prep = prepare(120 << 20, &["--streams", "1", "--prefill", rows]).unwrap();
        assert!(has(&prep, "--prefill", rows) && count(&prep, "--prefill") == 1, "{:?}", prep.argv);
    }
    assert_eq!(count(&prepare(120 << 20, &["--streams", "1", "--ctx", "2048"]).unwrap(), "--prefill"), 0);

    // Find the least memory that starts this layout. The wide pass needs exactly its workspace on top.
    let layout = ["--streams", "1", "--ctx", "262144", "--conversation-cache-mib", "2048"];
    let least = |wide: bool| {
        let (mut low, mut high) = (0u64, 120 << 20);
        while low + 1 < high {
            let mid = (low + high) / 2;
            let ok = prepare(mid, &layout).is_ok_and(|p| !wide || count(&p, "--prefill") == 1);
            if ok { high = mid } else { low = mid }
        }
        high
    };
    let (narrow_kb, wide_kb) = (least(false), least(true));
    assert_eq!((wide_kb - narrow_kb) * 1024, 4_921_775_872 - 3_184_981_760);
    for flag in ["--streams", "--ctx", "--conversation-cache-mib"] {
        assert_eq!(count(&prepare(narrow_kb, &layout).unwrap(), flag), 1);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn exact_glm_keeps_the_engine_prefill() {
    let run = memory_fit::GlmRun { exact: true, ..Default::default() };
    assert_eq!(glm_prefill_default(run, 1, 262_144, |_| true), None);
    let run = memory_fit::GlmRun { exact: false, ..run };
    assert_eq!(glm_prefill_default(run, 1, 262_144, |_| true), Some(4096));
    assert_eq!(glm_prefill_default(run, 4, 262_144, |_| true), None);
    assert_eq!(glm_prefill_default(run, 1, 262_144, |_| false), None);
}

#[test]
fn opt_in_loop_adapter_prices_cache_before_stream_selection() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-loop-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
    let host = HostMemory {
        mem_total_kb: Some(94 << 20), mem_available_kb: None, hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Mid96G,
    };
    let argv = ["crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap()].map(String::from);
    let prep = prepare_for_backend(&argv, None, &host, &Default::default(), &Default::default(), true).unwrap();
    for pair in [["--streams", "3"], ["--short-streams", "1"], ["--conversation-cache-mib", "2048"]] {
        assert!(prep.argv.windows(2).any(|w| w == pair), "{:?}", prep.argv);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ple_margin_charges_the_slots_that_serve_will_start() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-layout-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("ngram_embedding.safetensors"), [0u8; 64]).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
    let host = HostMemory {
        mem_total_kb: Some(94 * 1024 * 1024),
        mem_available_kb: None,
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Mid96G,
    };
    // The recommendation includes a short slot, but --streams alone starts four full slots.
    // A 14 GiB reserve leaves 20 GiB for state, phase scratch and cache after 60 GiB of weights.
    let cache = |short: bool, window: &str| {
        let mut args = vec!["crucible", "--no-auto-mtp", dir.to_str().unwrap()];
        args.extend(["--streams", "4", "--mtp-window", window]);
        if short {
            args.extend(["--short-streams", "1", "--short-ctx", "65536"]);
        }
        let argv = args.into_iter().map(str::to_owned).collect::<Vec<_>>();
        let prep = prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        let pos = prep.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
        prep.argv[pos + 1].parse::<i64>().unwrap()
    };
    // ServeBytes charges 20,741,830,656 bytes with one short slot, or 19,211,008,000 with bounded MTP.
    // Charge 433,741,824 more bytes for phase routes (16384+3584 join room; +5,370,624 bytes = +5.12 MiB vs 16384+128).
    // Spans above eight double the pending GDN rows.
    let expected = match std::env::var("CRUCIBLE_SPEC_SPAN").as_deref() {
        Ok("8") => [0, 285, 1745],
        _ => [0, 255, 1715],
    };
    assert_eq!([cache(false, "0"), cache(true, "0"), cache(true, "4096")], expected);

    // A larger segment floor does not allocate separate host snapshots.
    let clamped = |floor: &str| {
        let argv = ["crucible", "--no-auto-mtp", dir.to_str().unwrap(), "--streams", "1", "--ctx", "262144",
            "--mtp-window", "0", "--host-reserve-mib", "24576", "--no-vision", "--kv-min-segments", floor]
            .map(String::from);
        let prep = prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        let pos = prep.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
        prep.argv[pos + 1].parse::<i64>().unwrap()
    };
    assert_eq!(clamped("0"), clamped("1"));
    assert_eq!((clamped("16"), clamped("17")), (0, 0));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ple_page_cache_ram_margin_applies_default_14_gib_and_respects_flags() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-ple-margin-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("ngram_embedding.safetensors"), vec![0u8; 64]).unwrap();
    // 74 GiB weights on 96 GiB UMA => tight RAM where 14 GiB PLE margin must clamp cache and raise reserve.
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":79456894976}}"#,
    )
    .unwrap();

    let host_96 = HostMemory {
        mem_total_kb: Some(94 * 1024 * 1024),
        mem_available_kb: Some(90 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Mid96G,
    };
    let argv_def: Vec<String> =
        ["crucible", "--no-auto-mtp", dir.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
    let prep_def =
        prepare_serve_with(&argv_def, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
    assert!(prep_def.set_ple_host);
    let cache_pos = prep_def.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
    let cache_val: i64 = prep_def.argv[cache_pos + 1].parse().unwrap();
    assert!(cache_val < 4096, "expected PLE 14 GiB margin to clamp cache below 4096 MiB, got {cache_val}");
    if cache_val > 0 {
        let res_pos = prep_def.argv.iter().position(|a| a == "--host-reserve-mib").unwrap();
        let res_val: i64 = prep_def.argv[res_pos + 1].parse().unwrap();
        assert_eq!(res_val, 14 * 1024);
    }

    // Opt-out with --prompt-cache-ram-margin-gib 0 keeps standard auto-fit cache/reserve.
    let argv_zero: Vec<String> = [
        "crucible",
        "--no-auto-mtp",
        "--prompt-cache-ram-margin-gib",
        "0",
        dir.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let prep_zero =
        prepare_serve_with(&argv_zero, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
    assert!(
        !prep_zero.notes.iter().any(|n| n.contains("PLE page-cache RAM margin")),
        "margin 0 must disable PLE margin guard: {:?}",
        prep_zero.notes
    );

    // Out-of-range margin fails cleanly.
    let argv_bad: Vec<String> = [
        "crucible",
        "--no-auto-mtp",
        "--prompt-cache-ram-margin-gib",
        "200",
        dir.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(
        prepare_serve_with(&argv_bad, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default()).is_err()
    );

    // Explicit --conversation-cache-mib 0 on a non-paged PLE model must not raise reserve or emit PLE margin note.
    let argv_no_cache: Vec<String> = [
        "crucible",
        "--no-auto-mtp",
        "--conversation-cache-mib",
        "0",
        dir.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let paged = prepare_serve_with(&argv_no_cache, None, &host_96, &Default::default(), &Default::default()).unwrap();
    assert!(paged.argv.windows(2).any(|w| w == ["--host-reserve-mib", "14336"]));
    assert!(!paged.argv.iter().any(|arg| arg == "--short-streams"));
    let unpaged = |argv: &[String], host: &HostMemory| {
        prepare_for_backend(argv, None, host, &Default::default(), &Default::default(), true).unwrap()
    };
    let prep_no_cache = unpaged(&argv_no_cache, &host_96);
    assert!(
        !prep_no_cache.notes.iter().any(|n| n.contains("PLE page-cache RAM margin")),
        "cache=0 non-paged PLE must not emit PLE margin note: {:?}",
        prep_no_cache.notes
    );
    assert!(
        !prep_no_cache.argv.iter().any(|a| a == "--host-reserve-mib"),
        "cache=0 non-paged PLE must not inject --host-reserve-mib: {:?}",
        prep_no_cache.argv
    );

    // Tight RAM that clamps default cache down to 0 on non-paged PLE must not raise reserve or refuse a fitting layout.
    let host_tight = HostMemory {
        mem_total_kb: Some(88 * 1024 * 1024),
        mem_available_kb: Some(86 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Mid96G,
    };
    let prep_tight = unpaged(&argv_def, &host_tight);
    let tight_cache_pos = prep_tight.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
    assert_eq!(prep_tight.argv[tight_cache_pos + 1], "0");
    assert!(
        !prep_tight.argv.iter().any(|a| a == "--host-reserve-mib"),
        "clamped cache=0 non-paged PLE must not inject --host-reserve-mib: {:?}",
        prep_tight.argv
    );
    for note in &prep_tight.notes {
        if note.contains("PLE page-cache RAM margin") {
            assert!(
                !note.contains("--host-reserve-mib"),
                "clamped cache=0 note must omit --host-reserve-mib: {note}"
            );
        }
    }

    // Explicit positive --conversation-cache-mib on non-paged PLE still raises host reserve and emits note.
    let argv_pos_cache: Vec<String> = [
        "crucible",
        "--no-auto-mtp",
        "--conversation-cache-mib",
        "1024",
        dir.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let prep_pos = unpaged(&argv_pos_cache, &host_96);
    let pos_res = prep_pos.argv.iter().position(|a| a == "--host-reserve-mib").unwrap();
    assert_eq!(prep_pos.argv[pos_res + 1], "14336");
    assert!(prep_pos.notes.iter().any(|n| n.contains("PLE page-cache RAM margin") && n.contains("--host-reserve-mib 14336")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn opt_in_state_dir_even_with_free_space() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-statedir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();

    let host_128 = HostMemory {
        mem_total_kb: Some(125 * 1024 * 1024),
        mem_available_kb: Some(120 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let argv = ["crucible", "--no-auto-mtp", dir.to_str().unwrap()].map(String::from);

    let p_500 = || Ok(StateDirProbe { path: PathBuf::from("/var/cache/crucible-test/states"), free_bytes: 500u64 << 30 });
    let prep = prepare_serve_with(&argv, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
    assert!(!prep.argv.iter().any(|a| a.starts_with("--state-")), "{:?}", prep.argv);
    assert!(prep.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep.argv);
    assert_eq!(decide_auto_state_dir(p_500()).unwrap().1, 64);
    assert!(decide_auto_state_dir(Ok(StateDirProbe { path: dir.clone(), free_bytes: 32u64 << 30 })).is_err());
    assert_eq!(unsuitable_state_fs_name(0x0102_1994), Some("tmpfs"));
    assert_eq!(unsuitable_state_fs_name(0x2fc1_2fc1), Some("ZFS"));
    assert_eq!(unsuitable_state_fs_name(0x0000_6969), Some("NFS"));
    assert_eq!(unsuitable_state_fs_name(0xEF53), None);

    // --no-state-dir opts out cleanly and is stripped from serve argv.
    let argv_no = ["crucible", "--no-auto-mtp", "--no-state-dir", dir.to_str().unwrap()].map(String::from);
    let prep_no = prepare_serve_with(&argv_no, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
    assert!(!prep_no.argv.iter().any(|a| a == "--state-dir" || a == "--no-state-dir"), "{:?}", prep_no.argv);

    // Explicit --state-dir is preserved without overriding.
    let argv_exp = ["crucible", "--no-auto-mtp", "--state-dir", "/mnt/nvme/states", dir.to_str().unwrap()].map(String::from);
    let prep_exp = prepare_serve_with(&argv_exp, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
    assert_eq!(prep_exp.argv.iter().filter(|a| a.as_str() == "--state-dir").count(), 1);

    // --offline appends --no-update-check so NativeStartup never contacts GitHub.
    let argv_off = ["crucible", "--no-auto-mtp", "--offline", dir.to_str().unwrap()].map(String::from);
    let prep_off = prepare_serve_with(&argv_off, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
    assert!(prep_off.argv.iter().any(|a| a == "--no-update-check"), "{:?}", prep_off.argv);

    // 8. H4: probe_live_state_dir rejects system dirs, symlink ancestors, and world-writable non-sticky parents;
    // Non-plain RoPE suppresses the setup suggestion.
    assert!(is_rope_non_plain(Some("auto:2")));
    assert!(is_rope_non_plain(Some("yarn:4")));
    assert!(!is_rope_non_plain(Some("plain")));
    assert!(!is_rope_non_plain(None));
    assert!(probe_live_state_dir(Path::new("/var/lib/crucible/states")).is_err());
    let probe_tmp = std::env::temp_dir().join(format!("crucible-zc-probe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&probe_tmp);
    let open_parent = probe_tmp.join("open");
    std::fs::create_dir_all(&open_parent).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&probe_tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::set_permissions(&open_parent, std::fs::Permissions::from_mode(0o777)).unwrap();
    assert!(probe_live_state_dir(&open_parent.join("states")).is_err());
    let sym_parent = probe_tmp.join("sym-parent");
    std::os::unix::fs::symlink(probe_tmp.join("missing-target"), &sym_parent).unwrap();
    assert!(probe_live_state_dir(&sym_parent.join("states")).is_err());
    // M-R2-2: reject '..' components, sticky leaf dir, and a regular file pretending to be an identity dir.
    assert!(probe_live_state_dir(&probe_tmp.join("x/../states")).is_err());
    let sticky_leaf = probe_tmp.join("sticky-leaf");
    std::fs::create_dir_all(&sticky_leaf).unwrap();
    std::fs::set_permissions(&sticky_leaf, std::fs::Permissions::from_mode(0o1700)).unwrap();
    assert!(probe_live_state_dir(&sticky_leaf).is_err());
    let bad_ident_leaf = probe_tmp.join("bad-ident-leaf");
    std::fs::create_dir_all(&bad_ident_leaf).unwrap();
    std::fs::set_permissions(&bad_ident_leaf, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::fs::write(bad_ident_leaf.join("0123456789abcdef-0123456789abcdef-0123456789abcdef"), b"not-a-dir").unwrap();
    assert!(probe_live_state_dir(&bad_ident_leaf).is_err());
    // Directory named `write-ledger` (must be regular file) is rejected.
    let bad_ledger_leaf = probe_tmp.join("bad-ledger-leaf");
    std::fs::create_dir_all(bad_ledger_leaf.join("write-ledger")).unwrap();
    std::fs::set_permissions(&bad_ledger_leaf, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert!(probe_live_state_dir(&bad_ledger_leaf).is_err());
    // M-R2-1: 0o775 parent owned by current user's primary group passes parent permission check
    // (fails only if /tmp is tmpfs, never with "writable by other users").
    let upg_parent = probe_tmp.join("upg-parent");
    std::fs::create_dir_all(&upg_parent).unwrap();
    std::fs::set_permissions(&upg_parent, std::fs::Permissions::from_mode(0o775)).unwrap();
    if let Err(err) = probe_live_state_dir(&upg_parent.join("states")) {
        assert!(!err.contains("writable by other users"), "UPG 0775 parent wrongly rejected: {err}");
    }
    let _ = std::fs::remove_dir_all(&probe_tmp);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn opt_in_setup_only_recommends_supported_disk_tiers() {
    for family in ["qwen4", "flashnext", "nemochonk", "glm5next", "deepseekv41", "inkling2", "muse_glimmer"] {
        assert!(suggest_state_dir(family, None));
        assert!(!suggest_state_dir(family, Some("yarn:2")));
    }
    assert!(!suggest_state_dir("hy4", None));
    assert!(!suggest_state_dir("unknown", None));
}

#[test]
fn opt_in_setup_requires_a_local_solid_state_device() {
    let root = std::env::temp_dir().join(format!("crucible-ssd-sys-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let sys = root.join("sys");
    let proc = root.join("proc");
    std::fs::create_dir_all(proc.join("self")).unwrap();
    let disk = sys.join("devices/pci0000:00/0000:01:00.0/nvme/nvme0/nvme0n1");
    std::fs::create_dir_all(sys.join("block")).unwrap();
    std::fs::create_dir_all(sys.join("class/block")).unwrap();
    std::os::unix::fs::symlink(&disk, sys.join("block/nvme0n1")).unwrap();
    std::fs::create_dir_all(disk.join("nvme0n1p1")).unwrap();
    std::os::unix::fs::symlink(disk.join("nvme0n1p1"), sys.join("class/block/nvme0n1p1")).unwrap();
    std::fs::create_dir_all(disk.join("queue")).unwrap();
    std::fs::create_dir_all(sys.join("dev/block")).unwrap();
    std::os::unix::fs::symlink(disk.join("nvme0n1p1"), sys.join("dev/block/259:1")).unwrap();
    std::fs::write(disk.join("nvme0n1p1/partition"), "1").unwrap();
    let dev = libc::makedev(259, 1);
    let check = |fs| local_ssd(&sys, &proc, dev, fs);
    assert!(!check(0xef53));
    for (value, expected) in [("0\n", true), ("1", false), ("?", false), ("0", true)] {
        std::fs::write(disk.join("queue/rotational"), value).unwrap();
        assert_eq!(check(0xef53), expected);
        for fs in [0x6969, 0xff53_4d42, 0x0102_1994, 0x794c_7630, 0] {
            assert!(!check(fs));
        }
    }
    // Btrfs subvolume with anonymous st_dev (0:25) resolves backing /dev/nvme0n1p1 through mountinfo.
    std::fs::write(
        proc.join("self/mountinfo"),
        "26 1 0:25 /@ / rw,relatime shared:1 - btrfs /dev/nvme0n1p1 rw,ssd\n",
    )
    .unwrap();
    std::fs::write(disk.join("queue/rotational"), "0\n").unwrap();
    assert!(local_ssd(&sys, &proc, libc::makedev(0, 25), 0x9123_683e));
    std::fs::write(disk.join("queue/rotational"), "1\n").unwrap();
    assert!(!local_ssd(&sys, &proc, libc::makedev(0, 25), 0x9123_683e));
    std::fs::write(disk.join("queue/rotational"), "0\n").unwrap();

    // Native Linux NVMe multipath (nvme_core.multipath=Y) backed by local PCIe controller passes;
    // nvme-fabrics controller under nvme-subsystem is rejected.
    let mp_ctrl = sys.join("devices/pci0000:00/0000:02:00.0/nvme/nvme2");
    let mp_subsys = sys.join("devices/virtual/nvme-subsystem/nvme-subsys2");
    let mp_ns = mp_subsys.join("nvme2n1");
    std::fs::create_dir_all(&mp_ctrl).unwrap();
    std::fs::create_dir_all(mp_ns.join("queue")).unwrap();
    std::fs::write(mp_ns.join("queue/rotational"), "0\n").unwrap();
    std::os::unix::fs::symlink(&mp_ctrl, mp_subsys.join("nvme2")).unwrap();
    std::os::unix::fs::symlink(&mp_ns, sys.join("dev/block/259:20")).unwrap();
    std::os::unix::fs::symlink(&mp_ns, sys.join("block/nvme2n1")).unwrap();
    assert!(local_ssd(&sys, &proc, libc::makedev(259, 20), 0xef53));

    let fab_ctrl = sys.join("devices/virtual/nvme-fabrics/ctl/nvme3");
    let fab_subsys = sys.join("devices/virtual/nvme-subsystem/nvme-subsys3");
    let fab_ns = fab_subsys.join("nvme3n1");
    std::fs::create_dir_all(&fab_ctrl).unwrap();
    std::fs::create_dir_all(fab_ns.join("queue")).unwrap();
    std::fs::write(fab_ns.join("queue/rotational"), "0\n").unwrap();
    std::os::unix::fs::symlink(&fab_ctrl, fab_subsys.join("nvme3")).unwrap();
    std::os::unix::fs::symlink(&fab_ns, sys.join("dev/block/259:30")).unwrap();
    std::os::unix::fs::symlink(&fab_ns, sys.join("block/nvme3n1")).unwrap();
    assert!(!local_ssd(&sys, &proc, libc::makedev(259, 30), 0xef53));

    assert!(!local_ssd(&sys, &proc, libc::makedev(8, 0), 0xef53));
    for (id, path, expected) in [
        (0, "pci0000:00/ata1/host1/block/sda", true),
        (1, "pci0000:00/virtio0/block/vda", false),
        (2, "virtual/block/loop0", false),
        (3, "virtual/nvme-fabrics/ctl/nvme1/nvme1n1", false),
    ] {
        let device = sys.join("devices").join(path);
        std::fs::create_dir_all(device.join("queue")).unwrap();
        std::fs::write(device.join("queue/rotational"), "0").unwrap();
        std::os::unix::fs::symlink(&device, sys.join("dev/block").join(format!("8:{id}"))).unwrap();
        std::os::unix::fs::symlink(&device, sys.join("block").join(device.file_name().unwrap())).unwrap();
        assert_eq!(local_ssd(&sys, &proc, libc::makedev(8, id), 0xef53), expected, "{path}");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn guided_setup_model_picker_and_gtt_nvme_checks() {
    let root = std::env::temp_dir().join(format!("crucible-zc-guided-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let proc_dir = root.join("proc");
    let sys_dir = root.join("sys");
    let cache_dir = root.join("hub");
    std::fs::create_dir_all(sys_dir.join("class/drm/card0/device")).unwrap();
    std::fs::create_dir_all(sys_dir.join("class/nvme/nvme0/hwmon/hwmon1")).unwrap();
    std::fs::create_dir_all(&proc_dir).unwrap();
    std::fs::create_dir_all(&cache_dir).unwrap();
    std::fs::write(sys_dir.join("class/drm/card0/device/mem_info_gtt_total"), "68719476736\n").unwrap();
    std::fs::write(proc_dir.join("cmdline"), "root=/dev/nvme0n1p2 quiet\n").unwrap();
    std::fs::write(sys_dir.join("class/nvme/nvme0/hwmon/hwmon1/temp1_input"), "52000\n").unwrap();

    let host_128 = HostMemory {
        mem_total_kb: Some(125 * 1024 * 1024),
        mem_available_kb: Some(120 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let gtt_msg = check_kernel_gtt(&proc_dir, &sys_dir, &host_128);
    assert!(gtt_msg.contains("amdgpu.gttsize=126976 ttm.pages_limit=32505856"), "{gtt_msg}");
    assert_eq!(read_nvme_max_temp_c(&sys_dir), Some(52));

    // Guided picker: pressing Enter chooses pick #1 (nemochonk on 128 GB) and invokes pull_fn.
    let mut out = Vec::new();
    let mut pulled = None;
    let chosen = run_guided_model_step(
        &GuidedModelOpts {
            host: &host_128,
            cache_dir: &cache_dir,
            explicit_model: None,
            is_tty: true,
            offline: false,
        },
        &mut std::io::Cursor::new(b"\n".as_slice()),
        &mut out,
        |spec| {
            pulled = Some(spec.repo_id());
            Ok(cache_dir.join("fake-snap"))
        },
    )
    .unwrap();
    assert_eq!(chosen.as_ref().map(|(a, _)| a.as_str()), Some("nemochonk"));
    assert_eq!(chosen.as_ref().map(|(_, p)| p.as_path()), Some(cache_dir.join("fake-snap").as_path()));
    assert_eq!(pulled.as_deref(), Some("mistralai/NemoChonk-Nano-95B-A7B-Preview"));
    let txt = String::from_utf8(out).unwrap();
    assert!(txt.contains("crucible serve nemochonk") && txt.contains("SSD KV cache: off by default"), "{txt}");

    // EOF on stdin (Ctrl-D) skips cleanly without downloading pick #1 (M4 regression).
    let mut out_eof = Vec::new();
    let mut pulled_eof = false;
    let chosen_eof = run_guided_model_step(
        &GuidedModelOpts {
            host: &host_128,
            cache_dir: &cache_dir,
            explicit_model: None,
            is_tty: true,
            offline: false,
        },
        &mut std::io::Cursor::new(b"".as_slice()),
        &mut out_eof,
        |_| {
            pulled_eof = true;
            Ok(cache_dir.join("never"))
        },
    )
    .unwrap();
    assert!(chosen_eof.is_none() && !pulled_eof);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn auto_vision_degrades_gracefully_on_tight_uma_and_memory_reserve_gib_guides_fit() {
    let root = std::env::temp_dir().join(format!("crucible-zc-autovis-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let hf = HfOptions { offline: true, ..HfOptions::default() };
    let mtp = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };

    // 1. Qwen4 MoE with vision_k6.safetensors: vision stays ON when UMA fits, degrades with one-line note when tight.
    let q4 = root.join("q4");
    std::fs::create_dir_all(&q4).unwrap();
    std::fs::write(q4.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    std::fs::write(q4.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
    std::fs::write(q4.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
    let q4_s = q4.to_string_lossy().into_owned();

    let host_128 = HostMemory {
        mem_total_kb: Some(125 * 1024 * 1024),
        mem_available_kb: Some(120 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let prep_ok = prepare_serve_with(
        &["crucible", "--no-auto-mtp", &q4_s].map(String::from),
        None,
        &host_128,
        &hf,
        &mtp,
    )
    .unwrap();
    assert!(!prep_ok.argv.iter().any(|a| a == "--no-vision"), "{:?}", prep_ok.argv);
    assert!(!prep_ok.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", prep_ok.notes);

    // Compute exact budget that fits text-only 2x256K + 2048 MiB cache + 8192 MiB reserve, NOT +448 MiB vision scratch.
    let (fp_txt, storage_txt, moe_txt) = uma_fit::measure_checkpoint_for_run(
        &q4,
        0,
        None,
        super::super::moe_fit::MoeFit::default(),
        false,
        None,
    )
    .unwrap();
    let text_need = uma_fit::QsaLayout {
        streams: 2, ctx: CTX_DEFAULT, cache_mib: 2048, reserve_mib: 8192, ..Default::default()
    }.budget(&q4, &fp_txt, storage_txt, moe_txt).total();
    let tight_host = HostMemory {
        mem_total_kb: Some((text_need + (64 << 20)) / 1024),
        mem_available_kb: Some((text_need + (64 << 20)) / 1024),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Small,
    };
    let prep_deg = prepare_serve_with(
        &[
            "crucible",
            "--no-auto-mtp",
            &q4_s,
            "--streams",
            "2",
            "--ctx",
            "262144",
            "--conversation-cache-mib",
            "2048",
            "--host-reserve-mib",
            "8192",
        ]
        .map(String::from),
        None,
        &tight_host,
        &hf,
        &mtp,
    )
    .unwrap();
    assert!(prep_deg.argv.iter().any(|a| a == "--no-vision"), "{:?}", prep_deg.argv);
    assert!(prep_deg.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", prep_deg.notes);

    let mut large_floor = prep_deg.argv.clone();
    large_floor.extend(["--kv-min-segments".into(), "128".into(), "--no-auto-mtp".into()]);
    let refused = prepare_serve_with(&large_floor, None, &tight_host, &hf, &mtp);
    assert!(matches!(refused, Err(ref msg) if msg.contains("UMA memory fit")));

    // Explicit --no-vision produces no degradation note and no duplicate flag.
    let prep_off = prepare_serve_with(
        &[
            "crucible",
            "--no-auto-mtp",
            &q4_s,
            "--no-vision",
            "--streams",
            "2",
            "--ctx",
            "262144",
            "--conversation-cache-mib",
            "2048",
            "--host-reserve-mib",
            "8192",
        ]
        .map(String::from),
        None,
        &tight_host,
        &hf,
        &mtp,
    )
    .unwrap();
    assert_eq!(prep_off.argv.iter().filter(|a| a.as_str() == "--no-vision").count(), 1);
    assert!(!prep_off.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE));

    // 2. --memory-reserve-gib guides auto-fit and avoids injecting conflicting --host-reserve-mib.
    let prep_res = prepare_serve_with(
        &["crucible", "--no-auto-mtp", &q4_s, "--memory-reserve-gib", "78"].map(String::from),
        None,
        &host_128,
        &hf,
        &mtp,
    )
    .unwrap();
    assert!(!prep_res.argv.iter().any(|a| a == "--host-reserve-mib"), "{:?}", prep_res.argv);
    let st_idx = prep_res.argv.iter().position(|a| a == "--streams").unwrap();
    let st_with_reserve: i64 = prep_res.argv[st_idx + 1].parse().unwrap();
    let st_idx_def = prep_ok.argv.iter().position(|a| a == "--streams").unwrap();
    let st_def: i64 = prep_ok.argv[st_idx_def + 1].parse().unwrap();
    assert!(st_with_reserve < st_def, "78 GiB reserve must reduce step width: {st_with_reserve} >= {st_def}");
    assert!(prep_res.argv.windows(2).any(|w| w == ["--ctx", "262144"]));

    // 3. Inkling 2 Mini: silent text-only by default; explicit --vision fails closed.
    let ink = root.join("ink");
    std::fs::create_dir_all(&ink).unwrap();
    std::fs::write(ink.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
    let ink_s = ink.to_string_lossy().into_owned();
    let prep_ink = prepare_serve_with(&["crucible", &ink_s].map(String::from), None, &host_128, &hf, &mtp).unwrap();
    assert!(!prep_ink.argv.iter().any(|a| a == "--no-vision"));
    assert!(!prep_ink.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE));
    let err_ink = prepare_serve_with(&["crucible", &ink_s, "--vision"].map(String::from), None, &host_128, &hf, &mtp)
        .unwrap_err();
    assert!(err_ink.contains("text-only"), "{err_ink}");

    // 4. Out-of-range --memory-reserve-gib fails cleanly in prepare_serve_with.
    assert!(prepare_serve_with(
        &["crucible", "--no-auto-mtp", &q4_s, "--memory-reserve-gib", "0"].map(String::from),
        None,
        &host_128,
        &hf,
        &mtp,
    )
    .is_err());

    // 5. H1 + M1 + M2 regressions:
    //    - Explicit --vision fails closed on tight_host (never skips UMA fit).
    let err_vis = prepare_serve_with(
        &[
            "crucible",
            "--no-auto-mtp",
            &q4_s,
            "--vision",
            "--streams",
            "2",
            "--ctx",
            "262144",
            "--conversation-cache-mib",
            "2048",
            "--host-reserve-mib",
            "8192",
        ]
        .map(String::from),
        None,
        &tight_host,
        &hf,
        &mtp,
    )
    .unwrap_err();
    assert!(err_vis.contains("UMA memory fit"), "{err_vis}");

    //    - M1: explicit --vision-max-pixels or --max-body-mib > 64 fails closed on tight_host without degrading.
    for extra in [vec!["--vision-max-pixels", "1000000"], vec!["--max-body-mib", "128"]] {
        let mut argv = vec![
            "crucible",
            "--no-auto-mtp",
            &q4_s,
            "--streams",
            "2",
            "--ctx",
            "262144",
            "--conversation-cache-mib",
            "2048",
            "--host-reserve-mib",
            "8192",
        ];
        argv.extend(extra);
        let err_req =
            prepare_serve_with(&argv.into_iter().map(String::from).collect::<Vec<_>>(), None, &tight_host, &hf, &mtp)
                .unwrap_err();
        assert!(err_req.contains("UMA memory fit"), "{err_req}");
    }

    //    - M2: when even text-only exceeds UMA, prepare_serve_with fails cleanly and never emits VISION_DEGRADED_NOTE.
    let impossible_host = HostMemory {
        mem_total_kb: Some(16 * 1024 * 1024),
        mem_available_kb: Some(16 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Small,
    };
    let err_txt = prepare_serve_with(
        &[
            "crucible",
            "--no-auto-mtp",
            &q4_s,
            "--streams",
            "2",
            "--ctx",
            "262144",
            "--conversation-cache-mib",
            "2048",
            "--host-reserve-mib",
            "8192",
        ]
        .map(String::from),
        None,
        &impossible_host,
        &hf,
        &mtp,
    )
    .unwrap_err();
    assert!(err_txt.contains("text-only layout"), "{err_txt}");

    // 6. M4 regression: Qwen4-27B Dense scales UMA fit by --ctx and --short-ctx instead of hardcoding slot_256k_bytes.
    let dense = root.join("q4-dense");
    std::fs::create_dir_all(&dense).unwrap();
    std::fs::write(
        dense.join("config.json"),
        r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":64,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"indexer_compress_ratio":4,"max_position_embeddings":524288}}"#,
    )
    .unwrap();
    std::fs::write(dense.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":21474836480}}"#).unwrap();
    std::fs::write(dense.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
    let dense_s = dense.to_string_lossy().into_owned();
    let (fp_d, st_d, moe_d) = uma_fit::measure_checkpoint_for_run(
        &dense,
        0,
        None,
        super::super::moe_fit::MoeFit::default(),
        true,
        None,
    )
    .unwrap();
    let dense_need = |ctx| uma_fit::QsaLayout {
        streams: 4, ctx, cache_mib: 2048, reserve_mib: 8192, vision: true, ..Default::default()
    }.budget(&dense, &fp_d, st_d, moe_d).total();
    let need_d_32k = dense_need(32_768);
    let need_d_524k = dense_need(524_288);
    assert!(need_d_524k > need_d_32k + (8u64 << 30));
    let mid_dense_host = HostMemory {
        mem_total_kb: Some((need_d_32k + (512 << 20)) / 1024),
        mem_available_kb: Some((need_d_32k + (512 << 20)) / 1024),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Small,
    };
    // 32K fits with explicit --vision; 524K refuses with explicit --vision.
    assert!(prepare_serve_with(
        &[
            "crucible", "--no-auto-mtp", &dense_s, "--vision", "--streams", "4", "--ctx", "32768",
            "--conversation-cache-mib", "2048", "--host-reserve-mib", "8192",
        ]
        .map(String::from),
        None,
        &mid_dense_host,
        &hf,
        &mtp,
    )
    .is_ok());
    assert!(prepare_serve_with(
        &[
            "crucible", "--no-auto-mtp", &dense_s, "--vision", "--streams", "4", "--ctx", "524288",
            "--conversation-cache-mib", "2048", "--host-reserve-mib", "8192",
        ]
        .map(String::from),
        None,
        &mid_dense_host,
        &hf,
        &mtp,
    )
    .is_err());

    // 7. L1 regression: --admission-reserve-mib guides UMA fit and explicit lower --admission-reserve-mib wins over --memory-reserve-gib.
    assert!(prepare_serve_with(
        &[
            "crucible", "--no-auto-mtp", &q4_s, "--vision", "--streams", "2", "--ctx", "262144",
            "--conversation-cache-mib", "2048", "--admission-reserve-mib", "16384",
        ]
        .map(String::from),
        None,
        &tight_host,
        &hf,
        &mtp,
    )
    .is_err());
    // With --memory-reserve-gib 16 and explicit lower --admission-reserve-mib 4096, vision fits tight_host.
    let prep_lower_adm = prepare_serve_with(
        &[
            "crucible", "--no-auto-mtp", &q4_s, "--vision", "--streams", "2", "--ctx", "262144",
            "--conversation-cache-mib", "2048", "--memory-reserve-gib", "16", "--admission-reserve-mib", "4096",
        ]
        .map(String::from),
        None,
        &tight_host,
        &hf,
        &mtp,
    );
    assert!(prep_lower_adm.is_ok(), "explicit lower --admission-reserve-mib must win: {prep_lower_adm:?}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn state_dir_accepts_kv_pages_v1_subdir_for_shared_state_root() {
    let dir = std::env::temp_dir().join(format!("crucible-zero-cfg-kv-pages-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kv_pages_v1")).unwrap();
    std::fs::write(dir.join("write-ledger"), b"20261218 0\n").unwrap();
    let uid = unsafe { libc::geteuid() };
    assert!(state_dir_has_no_foreign_files(&dir, uid).is_ok());
    // Still rejects unrelated foreign directories.
    std::fs::create_dir_all(dir.join("unrelated_dir")).unwrap();
    assert!(state_dir_has_no_foreign_files(&dir, uid).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dsv41_expert_store_path_resolves_relative_and_absolute() {
    assert_eq!(resolve_cli_path("").unwrap(), "");
    assert_eq!(
        resolve_cli_path("/tmp/./sidecar//").unwrap(),
        options::normalize_path("/tmp/sidecar")
    );
    let cwd = std::env::current_dir().unwrap();
    assert_eq!(
        resolve_cli_path("relative/sidecar").unwrap(),
        cwd.join("relative/sidecar").to_string_lossy()
    );
    let stream = uma_fit::resolve_dsv41_expert_stream(
        Some(512),
        None,
        false,
        std::path::Path::new("/tmp/ckpt/"),
    )
    .unwrap()
    .unwrap();
    assert_eq!(stream.store_dir, std::path::PathBuf::from("/tmp/ckpt-expert-sidecar"));
}

#[test]
fn muse_glimmer_prepare_serve_prices_a_shared_context_on_64g() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-mg-oversized-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let weights = 18u64 << 30;
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":52,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"vocab_size":202048,"sliding_window":2048,"max_position_embeddings":1048576}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!(r#"{{"metadata":{{"total_size":{weights}}}}}"#),
    )
    .unwrap();
    let host_64 = HostMemory {
        mem_total_kb: Some(61 << 20),
        mem_available_kb: Some(56 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Low64G,
    };
    let argv = [
        "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
        "--streams", "8", "--ctx", "1048576",
    ]
    .map(String::from);
    prepare_serve_with(&argv, None, &host_64, &Default::default(), &Default::default()).unwrap();
    let mut raised = argv.to_vec();
    raised.push("--kv-min-segments=256".into());
    let err = prepare_serve_with(&raised, None, &host_64, &Default::default(), &Default::default())
        .expect_err("256 shared segments exceed the budget");
    assert!(err.contains("Muse-Glimmer"), "err={err}");
    let bad = ["crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(), "--prefill=8192"].map(String::from);
    let err = prepare_serve_with(&bad, None, &host_64, &Default::default(), &Default::default()).unwrap_err();
    assert!(err.contains("--prefill") && err.contains("2048"), "err={err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_injects_mtp_window_and_steps_down_1m_with_state_dir() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-dsv41-stepdown-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#,
    )
    .unwrap();
    // ~114.35 GiB weights: fits 8x256K with 1024 MiB cache, needs cache=0 (and fewer streams if needed) for 1M.
    let weights = 122_782_000_000u64;
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!(r#"{{"metadata":{{"total_size":{weights}}}}}"#),
    )
    .unwrap();
    // 124.5 GiB available: 256K picks cache=1024 (~124.4 GiB), while explicit --ctx 1048576 adds +2 KV segments
    // (~445 MiB -> ~124.8 GiB) and must step implicit cache down to 0 (~123.8 GiB) via CacheFirst step-down.
    let host_128 = HostMemory {
        mem_total_kb: Some(125 << 20),
        mem_available_kb: Some((124 << 20) + (512 << 10)),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    let sd = dir.join("states");
    let argv = [
        "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
        "--ctx", "1048576", "--state-dir", sd.to_str().unwrap(),
    ]
    .map(String::from);
    let prep = prepare_serve_with(&argv, None, &host_128, &Default::default(), &Default::default())
        .expect("DeepSeek-V4.1 1M with --state-dir must step down cache to 0 and succeed");
    assert!(prep.argv.windows(2).any(|w| w == ["--mtp-window", "4096"]), "{:?}", prep.argv);
    assert!(prep.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep.argv);
    assert!(prep.argv.iter().any(|a| a == "--host-reserve-mib"), "{:?}", prep.argv);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glm_tight_memory_steps_down_streams_without_kv_delta() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-glm-tight-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text","max_position_embeddings":1048576,"num_nextn_predict_layers":1}}"#,
    )
    .unwrap();
    // ~105.2 GiB weights: 8x256K fits 124 GiB, while explicit --ctx 524288 (kv_delta == 0) exceeds 124 GiB
    // at 8 streams and must step down streams before refusing.
    let weights = 113_000_000_000u64;
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!(r#"{{"metadata":{{"total_size":{weights}}}}}"#),
    )
    .unwrap();
    let host_ample = HostMemory {
        mem_total_kb: Some(125 << 20),
        mem_available_kb: Some(124 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    // Explicit --ctx 524288 with kv_min_segments == 0 (kv_delta == 0) must step down streams/cache instead of refusing.
    let argv = [
        "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
        "--ctx", "524288",
    ]
    .map(String::from);
    let prep = prepare_serve_with(&argv, None, &host_ample, &Default::default(), &Default::default())
        .expect("GLM explicit --ctx 524288 with kv_delta==0 must step down streams/cache instead of refusing");
    let streams_pos = prep.argv.iter().position(|a| a == "--streams").unwrap();
    let streams: i64 = prep.argv[streams_pos + 1].parse().unwrap();
    assert!(streams < 8, "expected streams stepped down below 8, got {:?} (argv={:?})", streams, prep.argv);

    // Tighter memory with explicit --ctx 262144 (kv_delta == 0) also steps down streams cleanly.
    let host_tight = HostMemory {
        mem_total_kb: Some(125 << 20),
        mem_available_kb: Some(122 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    let argv_256 = [
        "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
        "--ctx", "262144",
    ]
    .map(String::from);
    let prep_256 = prepare_serve_with(&argv_256, None, &host_tight, &Default::default(), &Default::default())
        .expect("GLM explicit --ctx 262144 on tight memory must step down cleanly");
    let s256_pos = prep_256.argv.iter().position(|a| a == "--streams").unwrap();
    let s256: i64 = prep_256.argv[s256_pos + 1].parse().unwrap();
    assert!(s256 < 8, "expected streams stepped down below 8, got {:?} (argv={:?})", s256, prep_256.argv);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_prepare_serve_validates_draft_overlay_preflight() {
    let dir = std::env::temp_dir().join(format!("crucible-zc-dsv41-overlay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text","max_position_embeddings":1048576,"num_nextn_predict_layers":3}}"#,
    )
    .unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":21474836480},"weight_map":{}}"#)
        .unwrap();
    let overlay = dir.join("dspark_overlay.safetensors");
    std::fs::write(&overlay, b"placeholder").unwrap();
    let host = HostMemory {
        mem_total_kb: Some(125 << 20),
        mem_available_kb: Some(120 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let ok_argv = [
        "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
        "--draft-overlay", overlay.to_str().unwrap(),
        "--draft-overlay-sha256", sha,
    ]
    .map(String::from);
    let prep = prepare_serve_with(&ok_argv, None, &host, &Default::default(), &Default::default())
        .expect("valid DeepSeek-V4.1 overlay must pass zero_config preflight");
    assert!(prep.argv.iter().any(|a| a == "--draft-overlay"), "{:?}", prep.argv);

    let mtp0_argv = [
        "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
        "--mtp-window", "0", "--draft-overlay", overlay.to_str().unwrap(),
    ]
    .map(String::from);
    let mtp0_err = prepare_serve_with(&mtp0_argv, None, &host, &Default::default(), &Default::default())
        .expect_err("--mtp-window 0 with --draft-overlay must fail in zero_config");
    assert!(mtp0_err.contains("--mtp-window 0"), "{mtp0_err}");

    // Exact mode allows DeepSeek-V4.1 overlay preflight while keeping NemoChonk exact refusal.
    let dsv41_exact = crate::cli::run::validate_draft_overlay_preflight(
        crate::cli::family::FamilyId::DeepseekV41,
        &dir,
        Some(&overlay),
        true,
        Some(sha),
        Some(4096),
        true,
    );
    assert!(dsv41_exact.is_ok(), "{dsv41_exact:?}");
    let nemo_exact = crate::cli::run::validate_draft_overlay_preflight(
        crate::cli::family::FamilyId::NemoChonk,
        &dir,
        Some(&overlay),
        true,
        Some(sha),
        Some(4096),
        true,
    )
    .expect_err("NemoChonk must keep exact-mode refusal");
    assert!(nemo_exact.contains("exact"), "{nemo_exact}");

    let _ = std::fs::remove_dir_all(&dir);
}

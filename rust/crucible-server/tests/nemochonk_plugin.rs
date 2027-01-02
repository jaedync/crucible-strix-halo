//! CPU checks for NemoChonk Nano Preview. No GPU, model payload, or network needed.
use crucible_chat::{pyjson, template::model_family};
use crucible_server::cli::nemochonk::{admit, resident_bytes};
use crucible_server::cli::plugin_link::{checkpoint_family, find_plugin};
use crucible_server::cli::uma_fit::{classify_mem_kb, HostMemory};
use crucible_server::cli::{hf_hub, zero_config};
use crucible_server::sched::backend::{family_stop_ids, EngineConfig};
use crucible_server::sched::batch_backend::ReadyCheck;
use std::fs;
use std::path::PathBuf;

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("nano-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn host(gib: u64, free: u64) -> HostMemory {
    let total = Some(gib << 20);
    HostMemory {
        mem_total_kb: total,
        mem_available_kb: Some(free << 20),
        hard_cap_kb: None,
        class: classify_mem_kb(total),
        kfd_gfx: vec![],
    }
}

#[test]
fn only_historical_bundles_may_omit_the_nano_plugin() {
    use crucible_server::cli::self_update::parse_and_validate_manifest;
    let mut names = vec!["crucible".to_string()];
    for name in ["flashnext", "qwen4", "glm5next", "inkling2", "deepseekv41"] {
        names.push(format!("libcrucible_{name}.so"));
    }
    let manifest = |names: &[String], tag: &str| {
        let members = names
            .iter()
            .map(|n| format!(r#""{n}":{{"size":1,"sha256":"{}"}}"#, "1".repeat(64)))
            .collect::<Vec<_>>()
            .join(",");
        let commit = "0".repeat(40);
        let raw = format!(
            r#"{{"schema_version":2,"arch":"gfx1151","tag":"{tag}","rocm_series":"10.2","commit":"{commit}","build_info":{{"dirty":0,"commit":"{commit}"}},"members":{{{members}}}}}"#
        );
        parse_and_validate_manifest(raw.as_bytes(), tag)
    };
    for tag in ["v0.44.27", "v0.44.33", "v0.45.0", "v0.45.1"] {
        assert!(manifest(&names, tag).is_ok());
    }
    for tag in ["v0.44.26", "v0.44.34", "v0.45.2", "v0.46.0"] {
        assert!(manifest(&names, tag).is_err());
    }
    names.push("libcrucible_nemochonk.so".into());
    assert!(manifest(&names, "v0.46.0").is_ok());
    assert!(manifest(&names, "v0.45.2").is_err());
    names.push("libcrucible_muse_glimmer.so".into());
    assert!(manifest(&names, "v0.58.2").is_ok());
    assert!(manifest(&names, "v0.45.2").is_err());
    names.push("libcrucible_hy4flash.so".into());
    assert!(manifest(&names, "v0.45.2").is_ok());
}

#[test]
fn name_or_tekken_alone_never_selects_the_nano_plugin() {
    let dir = Scratch::new("nemochonk");
    fs::write(dir.0.join("tekken.json"), "{}").unwrap();
    fs::write(dir.0.join("params.json"), r#"{"dim":3072,"n_layers":72,"vocab_size":262144}"#).unwrap();
    assert_ne!(model_family(&dir.0), "nemochonk");
    fs::write(dir.0.join("params.json"), r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"converted":{"PackMxfp4RoutedExperts":true},"moe":{"num_experts":512}}"#).unwrap();
    assert_eq!(model_family(&dir.0), "nemochonk");
    assert_eq!(checkpoint_family(&dir.0), "nemochonk");
    assert_eq!(family_stop_ids(&dir.0), [2]);
    let plugin = dir.0.join("libcrucible_nemochonk.so");
    fs::write(&plugin, "").unwrap();
    assert_eq!(find_plugin(checkpoint_family(&dir.0), dir.0.to_str(), None), Some(plugin));
    assert!(hf_hub::check_snapshot(&dir.0).is_err());
    fs::remove_file(dir.0.join("tekken.json")).unwrap();
    assert_ne!(model_family(&dir.0), "nemochonk");
}

#[test]
fn admission_counts_the_draft_cache_even_when_speculation_is_off() {
    use crucible_server::cli::nemochonk::{admit_layout_for, parse_exact_env, resident_bytes_for, AdmissionMode};
    use std::ffi::OsStr;
    assert!(!parse_exact_env(None).unwrap());
    assert!(!parse_exact_env(Some(OsStr::new("0"))).unwrap());
    assert!(parse_exact_env(Some(OsStr::new("1"))).unwrap());
    for bad in ["", "2", "true", " 1", "01"] {
        assert!(parse_exact_env(Some(OsStr::new(bad))).is_err(), "expected error for CRUCIBLE_EXACT={bad:?}");
    }
    assert_eq!(resident_bytes_for(1 << 20, true, false).unwrap(), 68_845_745_408);
    assert_eq!(resident_bytes_for(1 << 20, false, false).unwrap(), 64_432_501_440);
    assert_eq!(resident_bytes_for(1 << 20, true, true).unwrap(), 72_738_624_768);
    assert_eq!(resident_bytes_for(1 << 20, false, true).unwrap(), 68_325_380_800);
    assert_eq!(resident_bytes_for(2, false, false).unwrap() - resident_bytes_for(1, false, false).unwrap(), 6_440);
    assert_eq!(resident_bytes(2).unwrap() - resident_bytes(1).unwrap(), 6_440);
    for bad in [0, -1, (1 << 20) + 1, i64::MAX] {
        assert!(resident_bytes(bad).is_err());
    }
    for gib in [96, 128] {
        admit(&host(gib, gib - 8), 1 << 20, 8192, 0).unwrap();
        assert!(admit(&host(gib, 54), 1 << 20, 8192, 0).is_err());
    }
    assert!(admit(&host(128, 128), 1, i64::MAX, 0).is_err());
    assert!(admit(&host(128, 128), 1, -1, 0).is_err());
    // An explicit lower host reserve is allowed. The plugin receives this value too.
    admit(&host(96, 66), 1 << 20, 1024, 0).unwrap();
    let packed_text = AdmissionMode { exact: false, vision: false };
    let exact_text = AdmissionMode { exact: true, vision: false };
    let packed_vision = AdmissionMode { exact: false, vision: true };
    // Exact mode refuses 66 GiB free with 1 GiB reserve + 2 GiB cache; default mode fits.
    assert!(admit_layout_for(&host(96, 66), 1 << 20, 1, false, 1024, 2048, exact_text).is_err());
    assert!(admit_layout_for(&host(96, 66), 1 << 20, 1, false, 1024, 2048, packed_text).is_ok());
    // Default mode with vision (+3.63 GiB) refuses 65 GiB free + 1 GiB reserve + 2 GiB cache and admits 68 GiB.
    assert!(admit_layout_for(&host(96, 65), 1 << 20, 1, false, 1024, 2048, packed_vision).is_err());
    assert!(admit_layout_for(&host(96, 68), 1 << 20, 1, false, 1024, 2048, packed_vision).is_ok());
    // Issue #143 part 3 + Unified dynamic paged KV: 8 x 212,992 on a 128 GB host (~115 GiB MemAvailable)
    // shares one pooled KV slab across streams without static per-slot KV duplication. Packed mode
    // (including 16K workspace + native_prefill=all) admits with a 55 GiB reserve while uncompressed
    // exact mode (CRUCIBLE_EXACT=1) refuses accurately.
    let host_128_55g = host(128, 115);
    assert!(admit_layout_for(&host_128_55g, 212_992, 8, true, 55 * 1024, 2048, packed_text).is_ok());
    assert!(admit_layout_for(&host_128_55g, 212_992, 8, true, 55 * 1024, 2048, exact_text).is_err());
}

#[test]
fn all_slots_share_weights_and_unified_kv_pool_with_o1_peer_state() {
    use crucible_server::cli::nemochonk::admit_layout;
    let mib = 1u64 << 20;
    for streams in 1..=16 {
        let ctx = (1 << 20) / streams;
        let extra = streams as u64 - 1;
        // Peer slots pay only O(1) GDP and rollback bank bytes; KV pages come from the unified pool.
        let base = resident_bytes(ctx).unwrap() + extra * (272 * mib);
        for resume in [false, true] {
            let prompt = if streams > 1 && resume { 32 * streams as u64 } else { 0 };
            let lookup = streams as u64 * (64 * ctx as u64 + mib);
            let overflow = streams as u64 * 412_160;
            let expected = base + (64 + prompt) * mib + lookup + overflow;
            let mut h = host(96, 80);
            // The incoming GDP checkpoint coexists with the cache until StoreGrid evicts a payload.
            let kb = (expected + (8192 + 2048) * mib + 31_666_176).div_ceil(1024);
            h.mem_available_kb = Some(kb);
            assert_eq!(admit_layout(&h, ctx, streams, resume, 8192, 2048).unwrap(), expected);
            h.mem_available_kb = Some(kb - 1);
            assert!(admit_layout(&h, ctx, streams, resume, 8192, 2048).is_err());
        }
    }
    for streams in [i64::MIN, -1, 0, 17, i64::MAX] {
        assert!(admit_layout(&host(128, 128), 1, streams, true, 1024, 0).is_err());
    }
    // 16 concurrent 1M-context sessions admit on a 128 GB host via unified paged KV sharing.
    assert!(admit_layout(&host(128, 118), 1 << 20, 16, true, 8192, 2048).is_ok());
    // Still refuses when available UMA cannot cover weights + minimum 1-context pool + O(1) peer banks.
    assert!(admit_layout(&host(96, 70), 1 << 20, 16, true, 8192, 2048).is_err());
}

#[test]
fn admission_excludes_cma_pages_and_fails_closed_on_bad_meminfo() {
    use crucible_server::cli::nemochonk::host_from_meminfo;
    let base = "MemTotal: 100663296 kB\nMemAvailable: 88080384 kB\n";
    admit(&host_from_meminfo(base).unwrap(), 1 << 20, 16384, 0).unwrap();
    let host = host_from_meminfo(&format!("{base}CmaFree: 9437184 kB\n")).unwrap();
    assert_eq!(host.mem_available_kb, Some(75 << 20));
    assert!(admit(&host, 1 << 20, 16384, 0).is_err());
    for bad in ["x kB", "9 KiB", "9 kB x", "18446744073709551615 kB"] {
        assert!(host_from_meminfo(&format!("{base}CmaFree: {bad}\n")).is_err());
    }
    assert!(host_from_meminfo("MemTotal: 10 kB").is_err());
    assert!(host_from_meminfo("MemAvailable: -1 kB").is_err());
}

#[test]
fn admission_credits_gpu_reclaim_pool_at_start() {
    use crucible_server::cli::nemochonk::host_from_meminfo;
    // Kernels 7.x list the freed-GPU-buffer pool (TTM page pool) as GPUReclaim. It is not part of MemAvailable, but the
    // next GPU allocation takes pages from it first, so a start right after another GPU process ended would be refused.
    // MemTotal 96 GiB, MemFree 10 GiB, Cached 2 GiB: 84 GiB are not accounted by any line.
    let base = "MemTotal: 100663296 kB\nMemFree: 10485760 kB\nMemAvailable: 41943040 kB\nCached: 2097152 kB\n";
    let before = host_from_meminfo(base).unwrap();
    assert_eq!(before.mem_available_kb, Some(40 << 20));
    assert!(admit(&before, 1 << 20, 12288, 0).is_err());
    let host = host_from_meminfo(&format!("{base}GPUActive: 1024 kB\nGPUReclaim: 41943040 kB\n")).unwrap();
    assert_eq!(host.mem_available_kb, Some(80 << 20));
    assert!(admit(&host, 1 << 20, 12288, 0).is_ok());
    // CMA is still subtracted.
    let host = host_from_meminfo(&format!("{base}CmaFree: 9437184 kB\nGPUReclaim: 41943040 kB\n")).unwrap();
    assert_eq!(host.mem_available_kb, Some(71 << 20));
    // The sum never exceeds MemTotal, and a counter above the unaccounted memory is cut to it (seen: 283 GiB on a 123 GiB host).
    let host = host_from_meminfo(&format!("{base}GPUReclaim: 296884436 kB\n")).unwrap();
    assert_eq!(host.mem_available_kb, Some(96 << 20));
    // A running GPU program shows a pool of 0: no credit. A kernel without the field, or without the lines that the rest
    // needs, behaves as before. A malformed GPUReclaim line fails closed like CmaFree.
    assert_eq!(host_from_meminfo(&format!("{base}GPUReclaim: 0 kB\n")).unwrap().mem_available_kb, before.mem_available_kb);
    let bare = "MemTotal: 100663296 kB\nMemAvailable: 41943040 kB\nGPUReclaim: 41943040 kB\n";
    assert_eq!(host_from_meminfo(bare).unwrap().mem_available_kb, Some(40 << 20));
    // A malformed or duplicate GPUReclaim line gives no credit, in every parser. Dropping an optional credit cannot
    // over-report memory.
    for bad in ["x kB", "9 KiB", "9 kB x", "-0 kB", "-18446744073600000000 kB", "+9 kB", "18446744073709551615 kB"] {
        assert_eq!(host_from_meminfo(&format!("{base}GPUReclaim: {bad}\n")).unwrap().mem_available_kb, before.mem_available_kb, "{bad}");
    }
    let twice = format!("{base}GPUReclaim: 41943040 kB\nGPUReclaim: 41943040 kB\n");
    assert_eq!(host_from_meminfo(&twice).unwrap().mem_available_kb, before.mem_available_kb);
    let spoof = format!("{base}GPUReclaim:extra 41943040 kB\n");
    assert_eq!(host_from_meminfo(&spoof).unwrap().mem_available_kb, before.mem_available_kb);
    // A line of the rest twice, MemTotal twice, or a rest line that is bad: no credit.
    for dup in ["Slab: 1 kB\nSlab: 1 kB\n", "Slab: x kB\n", "Zswap: 18446744073709551615 kB\n"] {
        let text = format!("{base}{dup}GPUReclaim: 41943040 kB\n");
        assert_eq!(host_from_meminfo(&text).unwrap().mem_available_kb, before.mem_available_kb, "{dup}");
    }
    // The reader itself refuses a MemTotal line twice.
    assert!(host_from_meminfo(&format!("{base}MemTotal: 100663296 kB\nGPUReclaim: 41943040 kB\n")).is_err());
    // Zswap or balloon memory lowers the credit, and a sum of huge lines does not wrap to 0.
    let zswap = format!("{base}Zswap: 31457280 kB\nBalloon: 31457280 kB\nGPUReclaim: 83886080 kB\n");
    assert_eq!(host_from_meminfo(&zswap).unwrap().mem_available_kb, Some((40 + 24) << 20));
    let wrap = "MemTotal: 100663296 kB\nMemFree: 0 kB\nMemAvailable: 41943040 kB\nCached: 9007199254740992 kB\n\
                VmallocUsed: 9007199254740992 kB\nGPUReclaim: 41943040 kB\n";
    assert_eq!(host_from_meminfo(wrap).unwrap().mem_available_kb, Some(40 << 20));
    // MemAvailable above MemTotal with CmaFree: the sum is cut to MemTotal, or stays at the base (98 GiB) if that is larger.
    let above = "MemTotal: 100663296 kB\nMemFree: 1 kB\nCached: 1 kB\nMemAvailable: 104857600 kB\nCmaFree: 2097152 kB\n\
                 GPUReclaim: 41943040 kB\n";
    assert_eq!(host_from_meminfo(above).unwrap().mem_available_kb, Some(98 << 20));
    let at = above.replace("MemAvailable: 104857600 kB", "MemAvailable: 83886080 kB");
    assert_eq!(host_from_meminfo(&at).unwrap().mem_available_kb, Some(96 << 20));
}

fn chat(extra: &str) -> Result<crucible_server::request::Request, String> {
    use crucible_server::api::{validate_request, ValidateOptions};
    let mut options = ValidateOptions::new("nano");
    options.default_thinking = true;
    options.vocab = 262144;
    options.call_form = Some("nemochonk".into());
    let body = format!(r#"{{"messages":[{{"role":"user","content":"Hello"}}]{extra}}}"#);
    validate_request(&pyjson::loads(&body).unwrap(), "chat", &options).map_err(|e| e.message)
}

#[test]
fn nano_thinking_route_replays_only_the_committed_prefix() {
    use crucible_chat::Value;
    use crucible_server::handler::continuation_request;
    use crucible_server::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
    use crucible_server::sched::clock::SystemClock;
    use crucible_server::sched::lines::CaptureSink;
    use std::sync::Arc;

    for bad in [r#", "think_moe_top_k":0"#, r#", "think_moe_top_k":33"#, r#", "think_moe_alpha_norm":false"#] {
        assert!(chat(bad).is_err());
    }
    let request = chat(r#", "think_moe_top_k":14, "think_moe_alpha_norm":true, "max_tokens":8"#).unwrap();
    let mut config = EngineConfig {
        context: 128,
        markers: [35, 9, 2],
        think_moe_top_k_max: 32,
        output_sampling_ready: true,
        tool_sampling_ready: true,
        ..Default::default()
    };
    config.model.arch = "nemochonk".into();
    let legacy = Shared::new(config.clone(), Arc::new(SystemClock), Arc::new(CaptureSink::default()));
    config.think_moe_start_ready = true;
    let engine = Shared::new(config, Arc::new(SystemClock), Arc::new(CaptureSink::default()));
    let opts = SubmitOptions::new();
    let ids = [1, 34, 6, 35, 34];
    let initial = build_job(&engine, &ids, &request, &opts).unwrap();
    assert!(matches!(initial.payload["in_thinking"], Value::Int(1)));
    assert!(matches!(initial.payload["think_end_id"], Value::Int(35)));
    assert!(matches!(initial.payload["think_moe_top_k"], Value::Int(14)));
    assert!(matches!(initial.payload["think_moe_alpha_norm"], Value::Int(1)));
    assert!(!initial.payload.contains_key("think_moe_start"));
    let follow = continuation_request(&request, 4, &ids, Some(false));
    let old = build_job(&legacy, &[1, 34, 6, 35, 34, 7, 35, 8], &follow, &opts).unwrap();
    assert!(!old.payload.contains_key("think_moe_start"));
    let replay = build_job(&engine, &[1, 34, 6, 35, 34, 7, 35, 8], &follow, &opts).unwrap();
    assert!(matches!(replay.payload["in_thinking"], Value::Int(0)));
    assert!(matches!(replay.payload.get("think_moe_start"), Some(Value::Int(5))));
    assert!(matches!(replay.payload["think_moe_end"], Value::Int(6)));
    let phased = chat(r#", "max_tokens":8, "think_moe_top_k":12, "output_sampling":{"temperature":0.6}, "tool_sampling":{"temperature":0}"#).unwrap();
    let initial = build_job(&engine, &[1, 3, 4], &phased, &opts).unwrap();
    engine.stamp(&initial, pyjson::loads(r#"{"event":"token","id":9}"#).unwrap());
    assert!(matches!(initial.turn_get("in_tool"), Some(Value::Bool(true))));
    assert!(matches!(initial.turn_get("think_open"), Some(Value::Bool(false))));
    let output_only = chat(r#", "max_tokens":8, "output_sampling":{"temperature":0.6}"#).unwrap();
    for (last, req) in [(4, &phased), (8, &phased), (4, &output_only)] {
        let resumed = continuation_request(req, 4, &[1, 3, 4], Some(true));
        let job = build_job(&engine, &[1, 3, 4, 34, 123, last], &resumed, &opts).unwrap();
        engine.stamp(&job, pyjson::loads(r#"{"event":"token","id":9}"#).unwrap());
        assert!(matches!(job.turn_get("think_open"), Some(Value::Bool(true))));
        assert!(matches!(job.payload.get("penalty_prompt"), Some(Value::Int(3))));
        assert_eq!(job.payload.contains_key("think_moe_start"), req.think_moe_top_k.is_some());
        assert!(!job.payload.contains_key("think_moe_end"));
    }
    let direct = continuation_request(&phased, 4, &[1, 3, 4], Some(false));
    let skipped = build_job(&engine, &[1, 3, 4, 9, 1234], &direct, &opts).unwrap();
    assert!(matches!(skipped.payload["think_moe_start"], Value::Int(3)));
    assert!(matches!(skipped.payload["think_moe_end"], Value::Int(3)));
    assert!(matches!(skipped.payload["in_tool_call"], Value::Int(1)));
    let follow = continuation_request(&phased, 4, &ids, Some(false));
    let tool = build_job(&engine, &[1, 34, 6, 35, 34, 9, 35, 9, 32], &follow, &opts).unwrap();
    for (key, expected) in [("think_moe_end", 6), ("in_tool_call", 1), ("tool_start_id", 9), ("tool_end_id", 2)] {
        assert!(matches!(tool.payload[key], Value::Int(n) if n == expected));
    }
}

#[test]
fn nano_router_bias_and_route_dump_enable_phase_tracking_and_continuations_on_stock_chat() {
    use crucible_chat::Value;
    use crucible_server::handler::continuation_request;
    use crucible_server::sched::backend::{build_job, validate_ready_base, EngineConfig, Shared, SubmitOptions};
    use crucible_server::sched::clock::SystemClock;
    use crucible_server::sched::lines::CaptureSink;
    use std::sync::Arc;

    let make_engine = |extra_ready: &str| {
        let mut config = EngineConfig {
            context: 128,
            stop_ids: vec![2],
            markers: [35, 9, 2],
            ..Default::default()
        };
        let ready = pyjson::loads(&format!(
            r#"{{"event":"ready","context":128,"output_sampling":1,"tool_sampling":1,"think_moe_start":1,"pause_id":1,"think_moe_top_k_max":32,{extra_ready}"model":{{"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072}}}}"#
        ))
        .unwrap();
        validate_ready_base(&mut config, &ready).unwrap();
        Shared::new(config, Arc::new(SystemClock), Arc::new(CaptureSink::default()))
    };

    let stock_req = chat(r#", "max_tokens":8"#).unwrap();
    assert!(
        stock_req.output_sampling.is_none()
            && stock_req.tool_sampling.is_none()
            && stock_req.think_moe_top_k.is_none()
    );
    let opts = SubmitOptions::new();
    let ids = [1, 3, 4];

    // Baseline without router_bias or route_dump: stock chat stays unphased.
    let plain_engine = make_engine("");
    let plain_job = build_job(&plain_engine, &ids, &stock_req, &opts).unwrap();
    assert!(!plain_job.payload.contains_key("in_thinking"));
    assert!(!plain_job.payload.contains_key("think_end_id"));

    // With route_dump advertised: stock chat sends in_thinking=1 + think_end_id=35, no think_moe_start.
    let dump_engine = make_engine(r#""route_dump":1,"#);
    let dump_job = build_job(&dump_engine, &ids, &stock_req, &opts).unwrap();
    assert!(matches!(dump_job.payload.get("in_thinking"), Some(Value::Int(1))));
    assert!(matches!(dump_job.payload.get("think_end_id"), Some(Value::Int(35))));
    assert!(!dump_job.payload.contains_key("think_moe_start"));

    // With router_bias advertised: stock chat sends in_thinking=1 + think_end_id=35.
    let bias_engine = make_engine(r#""router_bias":1,"#);
    let bias_job = build_job(&bias_engine, &ids, &stock_req, &opts).unwrap();
    assert!(matches!(bias_job.payload.get("in_thinking"), Some(Value::Int(1))));
    assert!(matches!(bias_job.payload.get("think_end_id"), Some(Value::Int(35))));
    assert!(!bias_job.payload.contains_key("think_moe_start"));

    // Think-cap continuation on stock chat (options.after = Some(bias_job)) emits think_moe_start and think_moe_end.
    let stock_cont_req = continuation_request(&stock_req, 4, &ids, Some(false));
    let mut cont_opts = SubmitOptions::new();
    cont_opts.after = Some(bias_job.clone());
    let stock_cont = build_job(&bias_engine, &[1, 3, 4, 34, 100, 35, 200], &stock_cont_req, &cont_opts).unwrap();
    assert!(matches!(stock_cont.payload.get("in_thinking"), Some(Value::Int(0))));
    assert!(matches!(stock_cont.payload.get("think_moe_start"), Some(Value::Int(3))));
    assert!(matches!(stock_cont.payload.get("think_moe_end"), Some(Value::Int(5))));

    // output_sampling continuation without think_moe_top_k under router_bias also emits think_moe_start and think_moe_end.
    let output_only = chat(r#", "max_tokens":8, "output_sampling":{"temperature":0.6}"#).unwrap();
    let open_cont = continuation_request(&output_only, 4, &ids, Some(true));
    let open_job = build_job(&bias_engine, &[1, 3, 4, 34, 100], &open_cont, &opts).unwrap();
    assert!(matches!(open_job.payload.get("in_thinking"), Some(Value::Int(1))));
    assert!(matches!(open_job.payload.get("think_moe_start"), Some(Value::Int(3))));
    assert!(!open_job.payload.contains_key("think_moe_end"));
    let closed_cont = continuation_request(&output_only, 4, &ids, Some(false));
    let closed_job = build_job(&bias_engine, &[1, 3, 4, 34, 100, 35, 200], &closed_cont, &opts).unwrap();
    assert!(matches!(closed_job.payload.get("in_thinking"), Some(Value::Int(0))));
    assert!(matches!(closed_job.payload.get("think_moe_start"), Some(Value::Int(3))));
    assert!(matches!(closed_job.payload.get("think_moe_end"), Some(Value::Int(5))));

    // Explicit null think_end_id fails closed when router_bias or route_dump requires thinking phase tracking.
    let mut missing_end = SubmitOptions::new();
    missing_end.think_end_id = Some(None);
    assert!(build_job(&bias_engine, &ids, &stock_req, &missing_end).is_err());
    assert!(build_job(&dump_engine, &ids, &stock_req, &missing_end).is_err());
}

#[test]
fn http_validation_maps_openai_efforts_to_v15_levels() {
    let default_req = chat("").unwrap();
    assert_eq!(default_req.reasoning_effort, "high");
    assert_eq!(default_req.effort_word.as_deref(), Some("high"));
    assert!(crucible_chat::nemochonk::prompt(
        &default_req.messages,
        &default_req.tools,
        default_req.effort_word.as_deref(),
        true,
    )
    .is_ok());
    for (input, expected) in [
        ("off", "low"),
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ] {
        let req = chat(&format!(r#", "reasoning_effort":"{input}""#)).unwrap();
        assert_eq!(req.reasoning_effort, expected);
        assert_eq!(req.effort_word.as_deref(), Some(expected));
        assert!(
            crucible_chat::nemochonk::prompt(&req.messages, &req.tools, req.effort_word.as_deref(), true).is_ok(),
            "nemochonk::prompt must accept normalized effort_word for input {input}"
        );
        let nested = chat(&format!(r#", "chat_template_kwargs":{{"reasoning_effort":"{input}"}}"#)).unwrap();
        assert_eq!(nested.reasoning_effort, expected);
        assert_eq!(nested.effort_word.as_deref(), Some(expected));
    }
    for bad in ["turbo", ""] {
        assert!(chat(&format!(r#", "reasoning_effort":"{bad}""#)).is_err());
    }
    assert!(chat(r#", "reasoning_effort":"max", "chat_template_kwargs":{"reasoning_effort":"xhigh"}"#).is_err());
    assert!(chat(r#", "reasoning_effort":"max", "chat_template_kwargs":{"reasoning_effort":"high"}"#).is_err());
    // NemoChonk accepts every thinking budget field: the budget closes the thought and the effort word stays.
    for field in crucible_server::api::BUDGET_FIELDS {
        let req = chat(&format!(r#", "{field}":1"#)).unwrap();
        assert_eq!(req.thinking_budget, Some(1), "{field}");
        assert_eq!(req.reasoning_effort, "high", "{field}");
        let nested = chat(&format!(r#", "chat_template_kwargs":{{"{field}":2}}"#)).unwrap();
        assert_eq!(nested.thinking_budget, Some(2), "{field}");
        assert_eq!(nested.reasoning_effort, "high", "{field}");
    }
    assert!(chat(r#", "draft_adapt":1"#).is_err());
    assert!(chat(r#", "logprobs":true, "max_tokens":1"#).is_err());
    {
        use crucible_server::api::{validate_request, ValidateOptions};
        let mut options = ValidateOptions::new("nano");
        options.vocab = 262144;
        options.call_form = Some("nemochonk".into());
        let body = pyjson::loads(r#"{"prompt":"Hello","logprobs":true,"top_logprobs":5,"max_tokens":1,"temperature":0}"#).unwrap();
        let lp = validate_request(&body, "completion", &options).unwrap();
        assert_eq!(lp.top_logprobs, 5);
    }
}

#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with params.json and tekken.json"]
fn native_chat_ids_stop_and_utf8_stream_match_tekken() {
    use crucible_server::cli::native_tokenizer::NativeTokenizer;
    use crucible_server::traits::Tokenizer;
    let root = PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    let t = NativeTokenizer::load(&root, "text").unwrap();
    assert!(t.flag("nemochonk"));
    assert_eq!(t.stop_ids().unwrap(), [2]);
    assert!(t.has("closed_think_ids"));
    assert_eq!(
        t.encode(&chat("").unwrap()).unwrap(),
        [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4]
    );
    let request = chat(r#", "tools":[{"type":"function","function":{"name":"run"}}]"#).unwrap();
    assert_eq!(
        t.encode(&request).unwrap(),
        [
            1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 23563, 1588,
            1418, 8490, 1557, 29130, 1418, 27766, 1557, 1426, 3500, 11686, 6, 36, 3745, 69242, 1322, 7435, 1719, 1449,
            1557, 1418, 34037, 23665, 37, 3, 21424, 4
        ]
    );
    let encoded = t.encode(&request).unwrap();
    assert!(t.has("shared_prefix_tokens"));
    assert!(matches!(t.shared_prefix_tokens(&request, &encoded).unwrap(), crucible_chat::Value::Int(41)));
    assert!(t.has("cache_prefix_tokens"));
    assert!(matches!(
        t.cache_prefix_tokens(&request, &encoded).unwrap(),
        crucible_chat::Value::Int(n) if n == encoded.len() as i64
    ));
    // The forced close is the budget sentence in ordinary IDs and one end marker, as in the native history.
    assert!(t.has("think_close_ids"));
    let close = t.think_close_ids().unwrap();
    let sentence = crucible_chat::thinking::QWEN_BUDGET_SENTENCE;
    assert_eq!(t.decode(&close).unwrap(), format!("\n\n{sentence}[/THINK]"));
    assert_eq!(close.last(), Some(&35));
    assert!(close[..close.len() - 1].iter().all(|id| *id >= 1000), "{close:?}");
    let ids = [34, 1240, 1159, 1144, 1172, 35, 21424, 2];
    let mut text = String::new();
    let stream = t.stream().unwrap();
    for id in ids {
        text.push_str(&t.step(&stream, id).unwrap());
    }
    assert_eq!(text, "[THINK]🐬[/THINK]Hello");
    assert_eq!(t.decode(&ids).unwrap(), text);
    // A call that the model wrote with no tools: the next prompt has the same IDs, also with a cache mark on the reply.
    let mut request = chat("").unwrap();
    let message = |role: &str, text: &str| {
        crucible_chat::Value::Dict(crucible_server::dict! {"role" => role, "content" => text})
    };
    request.messages = vec![message("user", &"Look at the log. ".repeat(40))];
    let mut state = t.encode(&request).unwrap();
    let ids = [21424, 9, 3745, 32, 1719, 2];
    let content = [21424, 3745, 1719].map(|id| t.decode(&[id]).unwrap()).concat();
    let reply = message("assistant", &content);
    // The response calls remember_output only for a tokenizer that has it.
    assert!(t.has("remember_output"));
    t.remember_output(&ids, &reply, false).unwrap();
    state.extend(&ids[..5]);
    request.messages.extend([reply, message("user", "Continue.")]);
    request.cache_breakpoints = vec![crucible_server::request::CacheBreakpoint::Message(1)];
    let next = t.encode(&request).unwrap();
    assert!(next.starts_with(&state), "{state:?}\n{next:?}");
    // The engine has a checkpoint at each 64 tokens.
    assert_eq!(t.cache_breakpoint_tokens(&request, &next).unwrap(), [(state.len() / 64 * 64) as i64]);
    request.cache_control = "bypass".into();
    assert!(!t.encode(&request).unwrap().contains(&9));
}

#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with params.json and tekken.json"]
fn stopped_plain_reply_cancels_ambiguous_tool_controls() {
    use crucible_chat::nemochonk::{Tekken, ARGS, EOS, TOOL_CALLS};
    use crucible_server::cli::native_tokenizer::NativeTokenizer;
    use crucible_server::traits::Tokenizer;
    let root = PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    let tok = NativeTokenizer::load(&root, "text").unwrap();
    let tekken = Tekken::load(&root).unwrap();
    let text = |s| tekken.encode(s).unwrap().into_iter().map(i64::from).collect::<Vec<_>>();
    let first =
        [vec![i64::from(TOOL_CALLS)], text("f"), vec![i64::from(ARGS)], text("{}"), vec![i64::from(EOS)]].concat();
    let reply = crucible_chat::Value::Dict(crucible_server::dict! {"role" => "assistant", "content" => "f{}"});
    let mut request = chat("").unwrap();
    request.messages.push(reply.clone());
    request.messages.push(crucible_chat::Value::Dict(crucible_server::dict! {"role" => "user", "content" => "Next"}));
    let plain = tok.encode(&request).unwrap();
    tok.remember_output(&first, &reply, false).unwrap();
    assert_ne!(tok.encode(&request).unwrap(), plain);
    // The client stop string removes the last character of an ordinary reply with the same visible bytes.
    tok.remember_output(&text("f{}!"), &reply, false).unwrap();
    assert_eq!(tok.encode(&request).unwrap(), plain);
}

/// Uses the production batch-v1 bridge linked to the synthetic C++ backend from test_serve.cc.
#[test]
#[ignore = "set NEMOCHONK_MOCK_PLUGIN to the CPU bridge fixture and NEMOCHONK_CHECKPOINT to a v15 checkpoint"]
fn batch_v1_serves_real_chat_ids_through_the_cpu_bridge() {
    use crucible_chat::{Dict, Value};
    use crucible_server::cli::native_tokenizer::NativeTokenizer;
    use crucible_server::cli::plugin_link::PluginServeLineLink;
    use crucible_server::sched::backend::{os_environ, Shared};
    use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
    use crucible_server::sched::lines::CaptureSink;
    use crucible_server::traits::{Backend, Tokenizer};
    use std::sync::Arc;
    let root = PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    let plugin = PathBuf::from(std::env::var_os("NEMOCHONK_MOCK_PLUGIN").unwrap());
    let tokenizer = NativeTokenizer::load(&root, "text").unwrap();
    let opts = BatchOptions {
        executable: plugin.display().to_string(),
        checkpoint: root.display().to_string(),
        context: 512,
        streams: 1,
        prefill: Some(0),
        lookup: 0,
        mtp_window: 4096,
        engine_options: vec!["--host-reserve-mib".into(), "8192".into()],
        sink: Some(Arc::new(CaptureSink::default())),
        environ: Some(os_environ()),
        ..BatchOptions::default()
    };
    #[expect(clippy::result_large_err, reason = "start_with_link requires the unboxed scheduler error type")]
    let backend = BatchedEngineBackend::start_with_link(opts, move |argv, _, shared: Arc<Shared>| {
        Ok(PluginServeLineLink::start(&plugin, Some("nemochonk"), argv, shared)?)
    })
    .unwrap();
    assert_eq!(backend.model_info_vocab(), 262144);
    assert_eq!(backend.sampling_limits().think_moe_top_k_max, 32);
    for (spec, width) in [(0, None), (3, None), (3, Some(12)), (0, Some(8))] {
        let mut request = chat(r#", "max_tokens":8, "reasoning_effort":"max", "tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object"}}}]"#).unwrap();
        request.spec = spec;
        request.think_moe_top_k = width;
        request.think_moe_alpha_norm = width.is_some();
        let ids = tokenizer.encode(&request).unwrap();
        assert!(ids.len() > 32 && ids.starts_with(&[1, 5]));
        let job = backend.submit(&ids, &request, &Dict::new()).unwrap();
        let mut tokens = Vec::new();
        loop {
            let event = job.next_event(15.0).unwrap().expect("event");
            match event.get("event").and_then(Value::as_str) {
                Some("token") => {
                    let Some(Value::Int(id)) = event.get("id") else { panic!("{event:?}") };
                    tokens.push(*id);
                }
                Some("done") => break,
                _ => panic!("unexpected event {event:?}"),
            }
        }
        assert_eq!(tokens.first(), Some(&1));
        assert_eq!(tokens.last(), Some(&2));
    }
    backend.close().unwrap();
}

#[test]
#[ignore = "set NEMOCHONK_MOCK_PLUGIN to the CPU bridge fixture and NEMOCHONK_CHECKPOINT to a v15 checkpoint"]
fn batch_v1_serves_mixed_lengths_on_eight_slots() {
    use crucible_chat::{Dict, Value};
    use crucible_server::cli::plugin_link::PluginServeLineLink;
    use crucible_server::sched::backend::{os_environ, Shared};
    use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
    use crucible_server::sched::lines::CaptureSink;
    use crucible_server::traits::Backend;
    use std::sync::Arc;
    let root = PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    let plugin = PathBuf::from(std::env::var_os("NEMOCHONK_MOCK_PLUGIN").unwrap());
    let opts = BatchOptions {
        executable: plugin.display().to_string(),
        checkpoint: root.display().to_string(),
        context: 4096,
        streams: 8,
        prefill: Some(16),
        prefill_interleave: 10,
        interleave_min_rows: 0,
        lookup: 0,
        mtp_window: 4096,
        sink: Some(Arc::new(CaptureSink::default())),
        environ: Some(os_environ()),
        ..BatchOptions::default()
    };
    #[expect(clippy::result_large_err, reason = "start_with_link requires the unboxed scheduler error type")]
    let backend = BatchedEngineBackend::start_with_link(opts, move |argv, _, shared: Arc<Shared>| {
        Ok(PluginServeLineLink::start(&plugin, Some("nemochonk"), argv, shared)?)
    })
    .unwrap();
    let jobs: Vec<_> = [32, 16, 80, 65, 2048, 1049, 300, 40]
        .into_iter()
        .enumerate()
        .map(|(i, rows)| {
            let mut request = chat(r#", "max_tokens":8"#).unwrap();
            request.spec = if i % 2 == 0 { 3 } else { 0 };
            backend.submit(&vec![7; rows], &request, &Dict::new()).unwrap()
        })
        .collect();
    for (i, job) in jobs.into_iter().enumerate() {
        let mut ids = Vec::new();
        loop {
            let event = job.next_event(15.0).unwrap().expect("event");
            match event.get("event").and_then(Value::as_str) {
                Some("token") => {
                    let Some(Value::Int(id)) = event.get("id") else { panic!("{event:?}") };
                    ids.push(*id);
                }
                Some("done") => break,
                _ => panic!("unexpected event {event:?}"),
            }
        }
        assert_eq!(ids.first(), Some(&1));
        if i % 2 == 0 {
            assert!(ids.len() == 8 || ids.last() == Some(&2));
        } else {
            assert_eq!(ids, [1, 2]);
        }
    }
    backend.close().unwrap();
}

#[test]
fn flash_rejects_lora_before_inspecting_adapter_or_loading_weights() {
    let root = Scratch::new("flash-lora");
    let pattern = crucible_chat::nemochonk::FLASH_PATTERN;
    let cfg = format!(r#"{{"model_type":"mistral_large5","hidden_size":5632,"vocab_size":262144,
        "hybrid_layer_pattern":"{pattern}","quantization_config":{{"quant_method":"exl3"}}}}"#);
    fs::write(root.0.join("config.json"), cfg).unwrap();
    fs::write(root.0.join("tekken.json"), "{}").unwrap();
    assert!(crucible_chat::nemochonk::is_flash(&root.0));
    for extra in [vec!["--lora=missing"], vec!["--lora=missing", "--lora-scale=1"], vec!["--lora-scale=0.5"]] {
        let mut argv = vec!["crucible".into(), root.0.display().to_string(), "--offline".into(), "--no-auto-fit".into()];
        argv.extend(extra.iter().map(ToString::to_string));
        let err = zero_config::prepare_serve_with(&argv, None, &host(128, 120), &Default::default(), &Default::default())
            .unwrap_err();
        assert!(err.contains("--lora") && (err.contains("Flash") || err.contains("requires --lora")), "{err}");
    }
}

#[test]
fn nano_lora_ready_preserves_scale_rank_and_zero_active_metadata() {
    let mut cfg = EngineConfig { context: 4096, stop_ids: vec![2], ..EngineConfig::default() };
    let mut check = ReadyCheck { streams: 1, expected_contexts: vec![4096], ..ReadyCheck::default() };
    for active in [0, 29] {
        let sha = "ab".repeat(32);
        let ready = format!(r#"{{"event":"ready","protocol":"batch-v1","streams":1,"context":4096,
            "prefill_rows":16,"slot_contexts":[4096],"lora_sha256":"{sha}","lora_rank":64,
            "lora_scale":0.125,"lora_registered_modules":29,"lora_active_modules":{active},"ablate_request":1,
            "model":{{"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072}}}}"#);
        check.validate(&mut cfg, &pyjson::loads(&ready).unwrap()).unwrap();
        let lora = cfg.lora.as_ref().unwrap();
        assert_eq!((lora.sha256, lora.rank, lora.scale), ([0xab; 32], 64, 0.125));
        assert_eq!((lora.active_modules, lora.registered_modules), (active, 29));
        assert!(cfg.ablate_request);
    }
}

#[test]
fn batch_v1_zero_prefill_selects_the_nano_grid() {
    let mut config = EngineConfig { context: 4096, stop_ids: vec![2], ..EngineConfig::default() };
    let mut check =
        ReadyCheck { streams: 1, expected_contexts: vec![4096], requested_prefill: Some(0), ..ReadyCheck::default() };
    let ready = r#"{"event":"ready","protocol":"batch-v1","streams":1,"context":4096,"prefill_rows":16,"slot_contexts":[4096],"model":{"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072}}"#;
    check.validate(&mut config, &pyjson::loads(ready).unwrap()).unwrap();
    assert!(check.validate(&mut config, &pyjson::loads(&ready.replace(":16,", ":64,")).unwrap()).is_err());
    assert!(check.validate(&mut config, &pyjson::loads(&ready.replace("262144", "262143")).unwrap()).is_err());
}

#[test]
fn batch_v1_checks_all_nano_slots_and_uses_the_native_pass_size() {
    for n in 2..=8 {
        for rows in [256, 512] {
            let mut config = EngineConfig { context: 4096, stop_ids: vec![2], ..EngineConfig::default() };
            let contexts = vec![4096; n];
            let mut check = ReadyCheck {
                streams: n as i64,
                expected_contexts: contexts.clone(),
                requested_prefill: Some(16),
                ..ReadyCheck::default()
            };
            let ready = format!(
                r#"{{"event":"ready","protocol":"batch-v1","streams":{n},"context":4096,"prefill_rows":{rows},"slot_contexts":{contexts:?},"prefill_interleave":true,"prefill_batch":true,"prefill_batch_rows":{rows},"model":{{"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072}}}}"#
            );
            check.validate(&mut config, &pyjson::loads(&ready).unwrap()).unwrap();
            assert_eq!(check.prefill_rows, Some(rows));
            assert_eq!(check.prefill_batch_rows, Some(rows));
            assert!(check.prefill_interleave && check.prefill_batch);
            assert!(check
                .validate(&mut config, &pyjson::loads(&ready.replace(&format!("{contexts:?}"), "[4096]")).unwrap())
                .is_err());
            assert!(check
                .validate(&mut config, &pyjson::loads(&ready.replace(&rows.to_string(), "257")).unwrap())
                .is_err());
        }
    }
}

#[test]
fn paged_stream_hints_reach_nano_preflight_without_reserving_more_memory() {
    let root = Scratch::new("nano-wide-cli");
    let params = r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},
        "moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#;
    fs::write(root.0.join("params.json"), params).unwrap();
    fs::write(root.0.join("tekken.json"), "{}").unwrap();
    let refusal = |extra: &[&str]| {
        let mut args = vec!["crucible".into(), root.0.to_string_lossy().into_owned(), "--offline".into()];
        args.extend(extra.iter().map(ToString::to_string));
        zero_config::prepare_serve_with(&args, None, &host(128, 32), &Default::default(), &Default::default()).unwrap_err()
    };
    let expected = refusal(&[]);
    assert!(expected.contains("shared KV pool") && !expected.contains("--streams"), "{expected}");
    assert_eq!(refusal(&["--streams=17"]), expected);
    assert_eq!(refusal(&["--streams", "65536", "--no-auto-fit"]), expected);
}

#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with all four shard headers and full logical sizes"]
fn pinned_headers_and_zero_config() {
    let root = PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    hf_hub::check_snapshot(&root).unwrap();
    // A correct logical file size is not proof of a compatible layout. Inject a bad first header.
    let bad = Scratch::new("wrong-layout");
    for name in ["params.json", "tekken.json", "consolidated.safetensors.index.json"] {
        std::os::unix::fs::symlink(root.join(name), bad.0.join(name)).unwrap();
    }
    let first = "consolidated-00001-of-00004.safetensors";
    fs::File::create(bad.0.join(first)).unwrap().set_len(19_998_636_842).unwrap();
    assert!(hf_hub::check_snapshot(&bad.0).unwrap_err().contains(first));
    let prepare = |mem: HostMemory, options: &[&str]| {
        let mut args = vec!["crucible".into(), root.to_string_lossy().to_string()];
        args.extend(options.iter().map(ToString::to_string));
        zero_config::prepare_serve_with(&args, None, &mem, &Default::default(), &Default::default())
    };
    for (gib, streams) in [(96, "4"), (128, "8")] {
        let opts = prepare(host(gib, gib - 8), &[]).unwrap();
        for pair in [["--streams", streams], ["--ctx", "1048576"], ["--conversation-cache-mib", "2048"]] {
            assert!(opts.argv.windows(2).any(|w| w == pair), "{:?}", opts.argv);
        }
    }
    // The unified KV pool shares pages instead of dividing the context across slots.
    for streams in ["2", "4", "8", "16", "17", "65536"] {
        let opts = prepare(host(96, 86), &["--streams", streams]).unwrap();
        assert!(opts.argv.windows(2).any(|w| w == ["--ctx", "1048576"]));
        assert_eq!(opts.argv.iter().filter(|s| s.as_str() == "--streams").count(), 1);
    }
    prepare(host(96, 86), &["--streams", "8", "--ctx", "1048576", "--no-auto-fit"]).unwrap();
    for opts in [["--ctx", "1048577"], ["--conversation-cache-mib", "131073"]] {
        assert!(prepare(host(128, 120), &opts).is_err(), "{opts:?}");
    }
    assert!(prepare(host(96, 40), &["--no-auto-fit"]).is_err());
    prepare(host(128, 120), &["--lookup", "7"]).unwrap();
    prepare(host(128, 120), &["--output-sampling-preset", "vendor-non-thinking"]).unwrap();
    let parser = crucible_server::cli::options::parser("crucible", "", 80);
    // For invalid parser choices, zero-config leaves the error to native serve.
    for (flag, value) in [("--lookup", "8"), ("--streams", "0")] {
        let invalid = [root.to_string_lossy().into_owned(), flag.into(), value.into()];
        assert!(parser.parse_args(&invalid).is_err());
    }
    let budget = prepare(host(128, 120), &["--max-thinking-tokens", "24576"]).unwrap();
    assert!(
        budget.argv.windows(2).any(|w| w == ["--max-thinking-tokens", "24576"]),
        "{:?}",
        budget.argv
    );
    prepare(host(128, 120), &["--slot-resume", "1", "--session-replay", "1", "--conversation-cache-mib", "256"])
        .unwrap();
    assert!(prepare(host(128, 120), &["--conversation-cache-mib", "65536"]).is_err());
    prepare(
        host(96, 86),
        &[
            "--no-auto-fit",
            "--ctx",
            "65536",
            "--streams",
            "1",
            "--prefill",
            "0",
            "--slot-resume",
            "0",
            "--fit",
            "off",
            "--host-reserve-mib",
            "8192",
            "--mtp-window",
            "0",
        ],
    )
    .unwrap();
}

#[test]
fn vision_resize_expand_prompt_and_admission() {
    use crucible_chat::nemochonk::{self, Segment};
    use crucible_server::cli::nemochonk::{
        admit_layout_with_vision, resident_bytes, resident_bytes_with_vision, VISION_WEIGHTS, VISION_WORKSPACE,
    };
    use crucible_server::vision::{expand_pads, nemochonk_resize, VisionImage, VisionSettings, NEMOCHONK_VISION};

    // Admission accounts for 3.34 GB vision weights + 528 MiB workspace only when vision is enabled.
    let base = resident_bytes(1 << 20).unwrap();
    let vis = resident_bytes_with_vision(1 << 20, true).unwrap();
    assert_eq!(vis - base, VISION_WEIGHTS + VISION_WORKSPACE);
    let mut h = host(128, 80);
    let mib = 1u64 << 20;
    let dev = admit_layout_with_vision(&h, 1 << 20, 1, true, 8192, 2048, true).unwrap();
    assert_eq!(dev, admit_layout_with_vision(&h, 1 << 20, 1, true, 8192, 2048, false).unwrap() + VISION_WEIGHTS + VISION_WORKSPACE);
    h.mem_available_kb = Some(((dev + (8192 + 2048) * mib) / 1024) - 1);
    assert!(admit_layout_with_vision(&h, 1 << 20, 1, true, 8192, 2048, true).is_err());

    // Resize matches mistral-common ImageEncoder._image_to_num_tokens.
    assert_eq!(nemochonk_resize(28, 28, NEMOCHONK_VISION.max_pixels).unwrap(), (28, 28));
    assert_eq!(nemochonk_resize(57, 29, NEMOCHONK_VISION.max_pixels).unwrap(), (84, 56));
    assert_eq!(nemochonk_resize(3080, 1540, NEMOCHONK_VISION.max_pixels).unwrap(), (1540, 784));
    assert_eq!(nemochonk_resize(2000, 2000, NEMOCHONK_VISION.max_pixels).unwrap(), (1540, 1540));

    // VisionSettings round-trip recognizes NEMOCHONK_VISION.
    let settings = VisionSettings { family: NEMOCHONK_VISION, reorder_tool_results: true, ..VisionSettings::default() };
    assert_eq!(VisionSettings::from_value(&settings.to_value()).unwrap(), settings);

    // Prompt framing emits Control(10) in exact part order for user and tool images.
    let msgs = pyjson::loads(
        r#"[{"role":"user","content":[{"type":"text","text":"Describe: "},{"type":"image"},{"type":"text","text":" in brief."}]}]"#,
    )
    .unwrap();
    let segs = nemochonk::prompt(msgs.as_list().unwrap(), &[], Some("high"), true).unwrap();
    assert!(segs.contains(&Segment::Control(nemochonk::IMAGE)));
    assert_eq!(
        nemochonk::render(&segs),
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Describe: [IMG] in brief.[/INST]"#
    );

    // Text part with explicit "type":"text" and "image":null must NOT be treated as an image.
    let text_with_null_image = pyjson::loads(
        r#"[{"role":"user","content":[{"type":"text","text":"x","image":null}]}]"#,
    )
    .unwrap();
    let segs_null = nemochonk::prompt(text_with_null_image.as_list().unwrap(), &[], Some("high"), true).unwrap();
    assert!(!segs_null.contains(&Segment::Control(nemochonk::IMAGE)));
    assert_eq!(
        nemochonk::render(&segs_null),
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]"#
    );

    // Catalog advertises vision modifier alongside MTP-3.
    let entry = crucible_server::cli::catalog::find_alias("nemochonk").unwrap();
    assert!(entry.modifiers.contains(&"vision"));

    // Expand one [IMG] placeholder for a 56x84 (2x3 merged) image -> [10,10,10,12, 10,10,10,13].
    let img = VisionImage {
        height: 56,
        width: 84,
        rgb: vec![0u8; 56 * 84 * 3].into(),
        digest: "0".repeat(64),
        unit: 28,
        row_end: true,
        downsample_ratio: 0,
    };
    assert_eq!(img.tokens(), 8);
    let ids = vec![1, 3, 1000, 10, 1001, 4];
    let (expanded, offsets) = expand_pads(&ids, &[img], &NEMOCHONK_VISION).unwrap();
    assert_eq!(offsets, vec![3]);
    assert_eq!(expanded, vec![1, 3, 1000, 10, 10, 10, 12, 10, 10, 10, 13, 1001, 4]);
}

#[test]
fn nemochonk_tool_choice_none_constrains_tool_tokens_when_compatible() {
    use crucible_chat::Value;
    use crucible_server::api::{validate_request, ValidateOptions};

    let validate_with = |extra: &str, call_form: Option<&str>, structured: bool| {
        let mut options = ValidateOptions::new("nano");
        options.default_thinking = true;
        options.vocab = 262144;
        options.call_form = call_form.map(str::to_owned);
        options.structured = structured;
        let body = format!(r#"{{"messages":[{{"role":"user","content":"Hello"}}]{extra}}}"#);
        validate_request(&pyjson::loads(&body).unwrap(), "chat", &options).map_err(|e| e.message)
    };

    // Plain chat without tools keeps constraint = None (preserves GPU Race and zero grammar overhead).
    let plain = validate_with("", Some("nemochonk"), true).unwrap();
    assert!(plain.constraint.is_none());

    // Explicit tool_choice: "none" (with or without tools) constrains away [TOOL_CALLS] (9) and [ARGS] (32).
    for extra in [
        r#", "tool_choice":"none""#,
        r#", "tools":[{"type":"function","function":{"name":"bash"}}], "tool_choice":"none""#,
    ] {
        let req = validate_with(extra, Some("nemochonk"), true).unwrap();
        let c = req.constraint.as_ref().expect("any_tokens constraint for tool_choice=none");
        assert_eq!(c.get("kind").and_then(Value::as_str), Some("structural_tag"));
        let spec = pyjson::loads(c.get("spec").and_then(Value::as_str).unwrap()).unwrap();
        let fmt = spec.get("format").unwrap();
        assert_eq!(fmt.get("type").and_then(Value::as_str), Some("any_tokens"));
        let excluded: Vec<i64> = fmt
            .get("exclude_tokens")
            .and_then(Value::as_list)
            .unwrap()
            .iter()
            .filter_map(|v| match v {
                Value::Int(i) => Some(*i),
                _ => None,
            })
            .collect();
        assert_eq!(excluded, vec![9, 32]);
    }

    // S2-F5: stop strings stay active alongside the NemoChonk tool-token exclusion mask.
    let with_stop = validate_with(r#", "tool_choice":"none", "stop":["DONE"]"#, Some("nemochonk"), true).unwrap();
    let expected_mask = crucible_server::structured::nemochonk::forbid_tool_tokens().unwrap();
    assert!(with_stop.constraint.as_ref().is_some_and(|c| crucible_chat::value::py_eq(c, &expected_mask)));
    assert_eq!(with_stop.stop, vec!["DONE"]);

    for (thinking, want_reasoning) in [(true, 1i64), (false, 0i64)] {
        let req = validate_with(
            &format!(r#", "tool_choice":"none", "enable_thinking":{thinking}"#),
            Some("nemochonk"),
            true,
        )
        .unwrap();
        let ec = crucible_server::structured::engine_constraint(&req).expect("engine_constraint");
        assert!(matches!(ec.get("reasoning"), Some(Value::Int(v)) if *v == want_reasoning));
    }

    let with_json =
        validate_with(r#", "tool_choice":"none", "response_format":{"type":"json_object"}"#, Some("nemochonk"), true)
            .unwrap();
    assert_eq!(with_json.constraint.as_ref().unwrap().get("kind").and_then(Value::as_str), Some("json_object"));

    let no_structured = validate_with(r#", "tool_choice":"none""#, Some("nemochonk"), false).unwrap();
    assert!(no_structured.constraint.is_none());

    let other_family = validate_with(r#", "tool_choice":"none""#, None, true).unwrap();
    assert!(other_family.constraint.is_none());
}

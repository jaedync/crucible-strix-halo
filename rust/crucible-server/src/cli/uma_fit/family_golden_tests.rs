//! Pins the UMA sizing of every [`FamilyId`]: measured footprints, budgets, default ladders and startup checks.
//!
//! The digests come from the code before the family policy table (980af4f). To find a changed value, set
//! `CRUCIBLE_UMA_GOLDEN_DIR` to a folder, run this test before and after the change, and compare the files.
use super::dsv41_sidecar::hex_digest;
use super::*;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const GIB: u64 = BYTES_PER_GIB;

struct Fixture(PathBuf);

impl Fixture {
    /// A checkpoint folder that `detect_family` reads as `family`. exl3: the index names EXL3 trunk tensors.
    fn new(family: FamilyId, weights_gib: u64, exl3: bool) -> Self {
        let tag = format!("crucible-uma-golden-{}-{family:?}-{weights_gib}-{exl3}", std::process::id());
        let dir = std::env::temp_dir().join(tag);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let config = match family {
            FamilyId::NemoChonk => {
                let params = r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#;
                fs::write(dir.join("params.json"), params).unwrap();
                fs::write(dir.join("tekken.json"), "{}").unwrap();
                None
            }
            FamilyId::DeepseekV41 => Some(r#"{"model_type":"deepseek_v41"}"#),
            FamilyId::Glm => Some(r#"{"model_type":"glm5_next"}"#),
            FamilyId::Inkling => Some(r#"{"model_type":"inkling2_loop"}"#),
            FamilyId::MuseGlimmer => Some(r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#),
            FamilyId::Hy4 => Some(r#"{"model_type":"hy_v4_flash"}"#),
            FamilyId::Qwen4Dense => Some(r#"{"model_type":"qwen4"}"#),
            FamilyId::Qwen4Moe => Some(r#"{"model_type":"qwen4_moe","hidden_size":2048}"#),
            FamilyId::FlashNext => Some(r#"{"model_type":"qwen4_exp","hidden_size":2560}"#),
            FamilyId::Unknown => Some(r#"{"model_type":"other"}"#),
        };
        if let Some(config) = config {
            fs::write(dir.join("config.json"), config).unwrap();
        }
        if weights_gib > 0 {
            let map = if exl3 {
                r#""model.language_model.layers.0.linear_attn.in_proj_qkv.trellis":"absent.safetensors","mtp.layers.0.x":"absent.safetensors","model.llm.unembed.trellis":"absent.safetensors""#
            } else {
                ""
            };
            let total = weights_gib * GIB;
            let index = format!(r#"{{"metadata":{{"total_size":{total}}},"weight_map":{{{map}}}}}"#);
            fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        }
        for (name, bytes) in [("ngram_embedding.safetensors", 7000), ("mtp4.safetensors", 500), ("vision_k6.safetensors", 300)] {
            fs::write(dir.join(name), vec![0u8; bytes]).unwrap();
        }
        Self(dir)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn hosts() -> Vec<HostMemory> {
    let mut out = vec![HostMemory {
        mem_total_kb: None,
        mem_available_kb: None,
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Unknown,
    }];
    for (total, free) in [(128, 126), (128, 90), (128, 40), (96, 92), (96, 50), (64, 60), (32, 30)] {
        let total = Some(total * KIB_PER_GIB);
        let class = classify_mem_kb(total);
        out.push(HostMemory {
            mem_total_kb: total,
            mem_available_kb: Some(free * KIB_PER_GIB),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class,
        });
    }
    out
}

fn measured(dir: &Path, window: i64, dtype: Option<&str>, vision: bool) -> (CheckpointFootprint, SlotStorage, MoeFit) {
    let kv_layout = KvCacheLayout::resolve(None, dtype);
    let modes = StorageModes { exact: false, pool: "auto", head_screen: "auto", vision, expert_stream: None };
    let (fp, storage, pack) = measure_storage(dir, true, window, modes, kv_layout, 8).unwrap();
    (fp, storage, MoeFit { pack, ..MoeFit::default() })
}

fn measure_lines(dir: &Path) -> String {
    let mut out = String::new();
    for window in [0, 4096] {
        for dtype in [None, Some("q8")] {
            for vision in [false, true] {
                let (fp, s, moe) = measured(dir, window, dtype, vision);
                out += &format!("{window} {dtype:?} {vision}: {fp:?}\n");
                out += &format!("  {:?} {} {} {} {:?}\n", s.kv_layout, s.pool_bf16, s.has_mtp, s.window, moe.pack);
                for (static_backend, short_streams, segments) in [(false, 0, 0), (false, 0, 40), (true, 0, 0), (false, 2, 0)] {
                    let layout = QsaLayout {
                        streams: 5, ctx: 200_000, short_streams, short_ctx: 32_768, static_backend,
                        kv_min_segments: segments, cache_mib: 100, reserve_mib: 200, ple_host_active: false, vision,
                    };
                    let need = layout.budget(dir, &fp, s, moe);
                    out += &format!("  {} {} {} {}\n", need.weights, need.state_and_scratch, need.kv, need.kv_label);
                }
            }
        }
    }
    out
}

fn ladder_lines(dir: &Path) -> String {
    let mut out = String::new();
    let (fp, _, moe) = measured(dir, 4096, None, true);
    for host in hosts() {
        out += &format!("{:?}: {:?} {:?}\n", host, budget_for_family(&host, fp.family), effective_budget_bytes(&host));
        for ple_host in [false, true] {
            out += &format!("  {ple_host}: {:?}\n", recommend_defaults(&host, &fp, ple_host));
            for (vision, reserve, cache) in [(false, None, 0), (true, Some(3000), 0), (true, None, 8192)] {
                let run = memory_fit::GlmRun { mtp: true, vision, ..Default::default() };
                let rec = recommend_with_run(&host, &fp, ple_host, run, moe, reserve, cache);
                out += &format!("  {ple_host} {vision} {reserve:?} {cache}: {rec:?}\n");
            }
        }
    }
    out
}

fn check_lines(dir: &Path) -> String {
    let mut out = String::new();
    let (fp, ..) = measured(dir, 4096, None, true);
    for ctx in [8192, 262_144, 1_048_576] {
        for segments in [0, 1, 5, 64] {
            out += &format!("floor {ctx} {segments}: {}\n", kv_floor_delta(&fp, ctx, segments));
        }
    }
    for host in hosts() {
        for (streams, ctx, short_streams) in [(1, 32_768, 0), (4, 262_144, 0), (8, 262_144, 3), (12, 1_048_576, 0)] {
            for (reserve_override_mib, kv_min_segments, static_backend) in [(None, 0, false), (Some(2048), 9, true)] {
                let req = ServeVisionCheck {
                    checkpoint: dir, host: &host, mtp_window: 4096, kv_cache_dtype: None, moe_base: MoeFit::default(),
                    ple_host_active: false, static_backend, streams, ctx, short_streams, short_ctx: 65_536,
                    cache_mib: 2048, reserve_override_mib, kv_min_segments, expert_stream: None,
                };
                for (kind, outcome) in [("vision", check_serve_vision_uma(&req)), ("text", check_serve_text_uma(&req))] {
                    let line = match outcome {
                        VisionUmaOutcome::Fit => "fit".to_string(),
                        VisionUmaOutcome::DegradeToText(msg) => format!("degrade {msg}"),
                        VisionUmaOutcome::Refuse(msg) => format!("refuse {msg}"),
                    };
                    out += &format!("{kind} {streams} {ctx} {short_streams} {kv_min_segments}: {line}\n");
                }
            }
        }
    }
    out
}

/// (family, measured sizes, default ladders, startup checks).
const GOLDEN: [(FamilyId, [&str; 3]); 10] = [
    (FamilyId::NemoChonk, ["337e9d4d695e4cdf", "ae53fe329169b481", "ccdb3f822834e838"]),
    (FamilyId::DeepseekV41, ["1ced35c31cddd77d", "c59af824fbfbf7a5", "6f21ea415e839dad"]),
    (FamilyId::Glm, ["a09ef0d118b6fb7c", "cc5d04f92b2343c2", "b8ceb78419a8abdb"]),
    (FamilyId::Inkling, ["aa62d5e3665660f6", "dfa70583453b9751", "6f893de7c6fffaa0"]),
    (FamilyId::MuseGlimmer, ["7cfc5f70ebe1a54e", "8cd06409d9b73b36", "7cc2e7531116a4b3"]),
    (FamilyId::Hy4, ["f59085ebdc272aa4", "ae82cf96541da5b8", "ccdb3f822834e838"]),
    (FamilyId::Qwen4Dense, ["98823e60bef2a302", "0a2115437cb30841", "5e939329e8828967"]),
    (FamilyId::Qwen4Moe, ["9bc4901430db5fe6", "7d42cbe38bb92901", "62b1c3c9d68c13b8"]),
    (FamilyId::FlashNext, ["d7acb63d3555b2c2", "fc32985dafcf6056", "2d0a95a6decfe64a"]),
    (FamilyId::Unknown, ["9d5cb30010680fea", "fc32985dafcf6056", "6aeb0fd6cd9ada27"]),
];

#[test]
fn every_family_keeps_its_uma_sizes_ladders_and_startup_checks() {
    assert_eq!(GOLDEN.map(|(family, _)| family), FamilyId::ALL);
    let mut changed = String::new();
    for (family, golden) in GOLDEN {
        let mut sections = [String::new(), String::new(), String::new()];
        for (weights, exl3) in [(0, false), (22, false), (22, true), (70, true), (108, false)] {
            let fixture = Fixture::new(family, weights, exl3);
            assert_eq!(detect_family(&fixture.0), family);
            for (section, lines) in sections.iter_mut().zip([measure_lines, ladder_lines, check_lines]) {
                *section += &format!("# {weights} GiB, exl3 {exl3}\n{}", lines(&fixture.0));
            }
        }
        if let Some(dir) = std::env::var_os("CRUCIBLE_UMA_GOLDEN_DIR") {
            for (name, section) in ["measure", "ladder", "check"].iter().zip(&sections) {
                fs::write(Path::new(&dir).join(format!("{family:?}-{name}.txt")), section).unwrap();
            }
        }
        let digests = sections.map(|text| hex_digest(&Sha256::digest(text.as_bytes()))[..16].to_string());
        if digests.iter().ne(golden.iter()) {
            changed += &format!("    (FamilyId::{family:?}, {digests:?}),\n");
        }
    }
    assert!(changed.is_empty(), "changed UMA outputs:\n{changed}");
}

/// Sizes with the storage modes that a serve command can set, and the errors of an expert stream.
fn mode_lines(dir: &Path) -> String {
    let mut out = String::new();
    let stream = resolve_dsv41_expert_stream(Some(512), None, false, dir).unwrap().unwrap();
    for (exact, pool, head_screen) in [(true, "auto", "auto"), (false, "1", "0"), (false, "0", "1")] {
        for expert_stream in [None, Some(&stream)] {
            for window in [0, 4096] {
                let modes = StorageModes { exact, pool, head_screen, vision: true, expert_stream };
                let kv_layout = KvCacheLayout::resolve(None, None);
                let result = match measure_storage(dir, true, window, modes, kv_layout, 8) {
                    Ok((fp, s, pack)) => format!(
                        "{fp:?} {:?} {} {} {} {pack:?}", s.kv_layout, s.pool_bf16, s.has_mtp, s.window
                    ),
                    Err(e) => format!("error {}", e.replace(&*dir.to_string_lossy(), "DIR")),
                };
                out += &format!("{exact} {pool} {head_screen} {} {window}: {result}\n", expert_stream.is_some());
            }
        }
    }
    out
}

/// Make the geometry of the config unreadable; the family stays readable.
fn damage_config(dir: &Path, family: FamilyId) {
    let path = dir.join("config.json");
    let Ok(config) = fs::read_to_string(&path) else { return };
    let mut bad = r#""num_hidden_layers":"bad","vocab_size":"bad""#.to_string();
    if family != FamilyId::Qwen4Moe {
        bad += r#","hidden_size":"bad""#;
    }
    let config = match family {
        FamilyId::MuseGlimmer => config.replace(r#""text_config":{"#, &format!(r#""text_config":{{{bad},"#)),
        FamilyId::FlashNext => config.replace(r#","hidden_size":2560"#, ""),
        _ => config,
    };
    fs::write(&path, config.replacen('{', &format!("{{{bad},"), 1)).unwrap();
    let parses = match family {
        FamilyId::DeepseekV41 => formats::deepseekv41_config(dir).is_ok(),
        FamilyId::Glm => formats::glm5next_config(dir).is_ok(),
        FamilyId::Inkling => formats::inkling2_config(dir).is_ok(),
        FamilyId::MuseGlimmer => formats::muse_glimmer_config(dir).is_ok(),
        FamilyId::Qwen4Dense => formats::qwen4_dense_config(dir).is_ok(),
        _ => false,
    };
    assert!(!parses, "{family:?}: the damaged config still parses");
}

/// (family, storage modes with a good config, all sections with an unreadable config).
const GOLDEN_EDGE: [(FamilyId, [&str; 2]); 10] = [
    (FamilyId::NemoChonk, ["256152105d57eb07", "6950fca7c94c3571"]),
    (FamilyId::DeepseekV41, ["3876581e6472546f", "1ccdf4479d30ac00"]),
    (FamilyId::Glm, ["0005942cabf8698e", "9e7d316ca06fc332"]),
    (FamilyId::Inkling, ["33d221d109ba3642", "e3047670d4afb637"]),
    (FamilyId::MuseGlimmer, ["54efc2ed4461ee08", "1f901e0efd22e9b6"]),
    (FamilyId::Hy4, ["787292856641f55b", "292e44fbf2eee434"]),
    (FamilyId::Qwen4Dense, ["0d57e982af3b2923", "357e6876d5aa4ca9"]),
    (FamilyId::Qwen4Moe, ["6745ede80de197bd", "23536b45a0d3c402"]),
    (FamilyId::FlashNext, ["0fcdd7488abc5726", "a684e3d653aba221"]),
    (FamilyId::Unknown, ["be0bf26ab0d88811", "30bdae9afffc4771"]),
];

#[test]
fn every_family_keeps_its_uma_modes_and_unreadable_config_fallbacks() {
    assert_eq!(GOLDEN_EDGE.map(|(family, _)| family), FamilyId::ALL);
    let mut changed = String::new();
    for (family, golden) in GOLDEN_EDGE {
        let mut sections = [String::new(), String::new()];
        for (weights, exl3) in [(22, false), (70, true)] {
            // 1 GiB apart from the other test: both tests run at the same time and name folders by size.
            let fixture = Fixture::new(family, weights + 1, exl3);
            let dir = fixture.0.as_path();
            sections[0] += &format!("# {weights} GiB, exl3 {exl3}\n{}", mode_lines(dir));
            damage_config(dir, family);
            assert_eq!(detect_family(dir), family);
            for lines in [mode_lines, measure_lines, ladder_lines, check_lines] {
                sections[1] += &format!("# {weights} GiB, exl3 {exl3}\n{}", lines(dir));
            }
        }
        if let Some(dir) = std::env::var_os("CRUCIBLE_UMA_GOLDEN_DIR") {
            for (name, section) in ["modes", "damaged"].iter().zip(&sections) {
                fs::write(Path::new(&dir).join(format!("{family:?}-{name}.txt")), section).unwrap();
            }
        }
        let digests = sections.map(|text| hex_digest(&Sha256::digest(text.as_bytes()))[..16].to_string());
        if digests.iter().ne(golden.iter()) {
            changed += &format!("    (FamilyId::{family:?}, {digests:?}),\n");
        }
    }
    assert!(changed.is_empty(), "changed UMA outputs:\n{changed}");
}

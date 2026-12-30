//! Pins the UMA sizing of every [`FamilyId`]: measured footprints, budgets, default ladders and startup checks.
//!
//! The baseline predates the family policy table (980af4f). The EXL3 screen now reserves 32 rows.
//! To find a changed value, set
//! `CRUCIBLE_UMA_GOLDEN_DIR` to a folder, run this test before and after the change, and compare the files.
use super::dsv41_sidecar::hex_digest;
use super::*;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const GIB: u64 = BYTES_PER_GIB;

// PlanArena (arena_plan.h): Honkware, vision, 4096 prefill rows, 1M resident tokens.
const HY4FLASH_PLAN: &str = "slots,draft_bytes,weights_bytes,slab_bytes,table_bytes,slot_bytes,rollback_bytes,overflow_bytes,page_staging_bytes,resident_bytes,workspace_bytes,uma_bytes,headroom_bytes
1,506159694,82838795462,16106127360,49344,17860352,442368,983040,983040,98965240966,2261991168,108148953990,29289999482
1,1704230480,84036866248,16106127360,49344,17860352,442368,983040,983040,100163311752,2261991168,109347024776,28091928696
4,506159694,82838795462,16106127360,49344,17860352,442368,3932160,983040,99023098246,2274154752,108218974854,29219978618
4,1704230480,84036866248,16106127360,49344,17860352,442368,3932160,983040,100221169032,2274154752,109417045640,28021907832
8,506159694,82838795462,16106127360,49344,17860352,442368,7864320,983040,99100241286,2290372864,108312336006,29126617466
8,1704230480,84036866248,16106127360,49344,17860352,442368,7864320,983040,100298312072,2290372864,109510406792,27928546680
16,506159694,82838795462,16106127360,49344,17860352,442368,15728640,983040,99254527366,2322809088,108499058310,28939895162
16,1704230480,84036866248,16106127360,49344,17860352,442368,15728640,983040,100452598152,2322809088,109697129096,27741824376";

#[test]
fn glm_vision_admission_matches_the_cpp_scratch_plan() {
    let cfg = formats::Glm5NextConfig::flash_53(true);
    let fit = |budget, vision| {
        let run = memory_fit::GlmRun { vision, ..Default::default() };
        memory_fit::glm5next_layout_fits_uma(budget, 48 * GIB, 0, &cfg, 4, 262_144, 0, 0, 0, run)
    };
    // Glm5NextVisionScratch at the limit of 5,349 merge tiles.
    let need = fit(u64::MAX, false).unwrap() + 1_139_294_208;
    assert_eq!(fit(need, true), Ok(need));
    assert_eq!(fit(need - 1, true), Err(need));
}

#[test]
fn hy4flash_matches_every_cpp_plan_column() {
    use memory_fit::hy4flash::{Arena, EXL3_DRAFT, HONKWARE, VISION};
    let rows: Vec<_> = HY4FLASH_PLAN.lines().skip(1).collect();
    assert_eq!(rows.len(), 8);
    for row in rows {
        let expected: Vec<u64> = row.split(',').map(|n| n.parse().unwrap()).collect();
        let (slots, draft) = (expected[0], expected[1]);
        let req = Arena {
            slots, context: 1 << 20, text: HONKWARE, vision: VISION, draft, ..Arena::default()
        };
        let plan = req.plan().unwrap();
        let actual = [req.slots, req.draft, plan.weights, plan.slab, plan.table, plan.slot, plan.rollback,
            plan.overflow, plan.page_staging, plan.resident, plan.workspace, plan.uma, req.budget - plan.uma];
        assert_eq!(actual.as_slice(), expected, "{row}");
        assert_eq!(plan.segments, 64);
        assert_eq!(plan.segment, 251_658_240);
        assert_eq!(plan.screen, 110_172_160);
        assert_eq!(plan.staging, 96 << 20);
        assert_eq!(plan.engram_gpu, 0);
        let pooled = Arena { context: 65_536, pooled: 1 << 20, ..req };
        assert_eq!(pooled.plan().unwrap(), plan);
        assert!(Arena { budget: plan.uma, ..req }.plan().is_ok());
        assert!(Arena { budget: plan.uma - 1, ..req }.plan().is_err());
    }
    let large = Arena { slots: 16, context: 262_144, draft: EXL3_DRAFT, ..Arena::default() };
    let shared = large.plan().unwrap();
    assert_eq!(shared.segments, 16);
    let raised = Arena { min_segments: 65, ..large }.plan().unwrap();
    assert_eq!(raised.uma - shared.uma, 49 * shared.segment);
    assert_eq!(Arena { pooled: 1 << 20, ..large }.plan().unwrap().segments, 64);
    assert!(Arena { pooled: 1 << 20, min_segments: 65, ..large }.plan().is_err());
}

#[test]
fn hy4flash_defaults_count_vision_once_at_the_one_million_token_boundary() {
    use memory_fit::hy4flash::Arena;
    let arena = Arena::default();
    assert_eq!(arena.plan().unwrap().uma, 108_148_953_990);
    // An empty conversation cache still keeps four turn checkpoints. A capture allocates the fifth.
    let budget = 108_148_953_990 + 5 * 17_766_424_u64;
    let layout = |draft, cache_mib| {
        Arena { draft, ..arena }.layout(1, 1 << 20, memory_fit::hy4flash::RESERVE_MIB, cache_mib, u64::MAX).plan().unwrap().uma
    };
    assert_eq!(layout(arena.draft, 0), budget);
    assert_eq!(layout(arena.draft, 1024) - budget, (1 << 30) - 4 * 17_766_424);
    let text_only = Arena { draft: 0, ..arena }.plan().unwrap().uma;
    assert_eq!(layout(0, 0) - text_only, 5 * 17_713_176);
    let (fp, ..) = measure_hy4flash(FamilyId::Hy4Flash, arena, 4096);
    // Host caps are in KiB. Test the two representable values around the exact byte cost.
    let mut host = HostMemory {
        mem_total_kb: Some(128 * KIB_PER_GIB), mem_available_kb: None, hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    for (cap, ctx) in [(budget.div_ceil(1024), 1_048_576), (budget / 1024, 524_288)] {
        host.hard_cap_kb = Some(cap);
        let rec = recommend_defaults(&host, &fp, false).unwrap();
        assert_eq!((rec.streams, rec.ctx), (1, ctx));
    }
}

#[test]
fn hy4flash_pack_weights_count_each_selected_component_once() {
    use crate::testkit::TestDir;
    use memory_fit::hy4flash::{BF16_DRAFT, EXL3_DRAFT, HONKWARE, VISION, XYLOLABS};
    use std::io::Write;
    let dir = TestDir::checkpoint("hy41-weights", FamilyId::Hy4Flash);
    let draft = dir.0.join("external.safetensors");
    let header = format!(r#"{{"model.dfly_layers.mtp_fusion.eh_proj.weight":{{"dtype":"BF16","data_offsets":[0,{BF16_DRAFT}]}}}}"#);
    let mut file = fs::File::create(&draft).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + BF16_DRAFT).unwrap();
    for (text, embedded) in [(XYLOLABS, 0), (HONKWARE, EXL3_DRAFT)] {
        let index = format!(r#"{{"metadata":{{"total_size":{}}},"weight_map":{{}}}}"#, text + VISION + embedded);
        dir.write("model.safetensors.index.json", &index);
        let measured = |window, path| formats::hy4flash_weights(&dir.0, window, path).unwrap();
        let local = measured(4096, None);
        assert_eq!((local.text, local.vision, local.draft), (text, VISION, embedded));
        let external = measured(4096, draft.to_str());
        assert_eq!(external.plan().unwrap().weights, text + VISION + BF16_DRAFT);
        assert_eq!(measured(0, None).plan().unwrap().weights, text + VISION);
    }
    file.set_len(8 + header.len() as u64).unwrap();
    assert!(formats::hy4flash_weights(&dir.0, 4096, draft.to_str()).is_err());
}

#[test]
fn hy4flash_rejects_integer_overflow_and_invalid_pool_geometry() {
    use memory_fit::hy4flash::Arena;
    let req = Arena::default();
    for bad in [Arena { slots: 0, ..req }, Arena { slots: 17, ..req }, Arena { context: 1_048_577, ..req },
        Arena { pooled: 16_777_217, ..req }, Arena { min_segments: 257, ..req }, Arena { cache: (256 << 20) + 1, ..req },
        Arena { reserve: u64::MAX, ..req }, Arena { text: u64::MAX, ..req }, Arena { vision: u64::MAX, ..req },
        Arena { draft: u64::MAX, ..req }, Arena { pps: 257, ..req }, Arena { prefill: 0, ..req }] {
        assert!(bad.plan().is_err(), "{bad:?}");
    }
    let compact = Arena { compact: true, compact_index: true, ..req }.plan().unwrap();
    assert_eq!(compact.page_staging, 529_152);
    assert_eq!(compact.overflow, 12 * (64 * 656 + 2304));
}

proptest::proptest! {
    #[test]
    fn hy4flash_rounds_pages_before_segments_and_forces_exact_storage(
        slots in 1u64..=16, context in 1u64..=1_048_576, shift in 0u32..=10,
        prefill in 1u64..=4096, draft in proptest::bool::ANY, pool in proptest::option::of(1u64..=4_194_304),
    ) {
        use memory_fit::hy4flash::{Arena, BF16_DRAFT};
        let pps = 1 << shift;
        let req = Arena { slots, context, prefill, pps, pooled: pool.unwrap_or(0),
            draft: if draft { BF16_DRAFT } else { 0 }, budget: u64::MAX, exact: true, ..Arena::default() };
        let pages = pool.unwrap_or(context).div_ceil(64);
        let segments = pages.div_ceil(pps);
        let plan = req.plan();
        proptest::prop_assert_eq!(plan.is_ok(), segments <= 256);
        if let Ok(plan) = plan {
            proptest::prop_assert_eq!(plan.slab, segments * pps * 983_040);
            proptest::prop_assert_eq!(plan.staging, prefill.max(slots * 8) * 24_576);
            proptest::prop_assert_eq!(plan.screen, 0);
            proptest::prop_assert_eq!(plan.rollback, if draft { 442_368 } else { 0 });
            let compact = Arena { compact: true, compact_index: true, ..req };
            proptest::prop_assert_eq!(compact.plan().unwrap(), plan);
        }
    }
}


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
            FamilyId::Hy4Flash => Some(include_str!("../../../../../tests/hy4flash/config.json")),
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
    let modes = StorageModes { exact: false, pool: "auto", head_screen: "auto", vision, expert_stream: None, draft_overlay: None };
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
                    cache_mib: 2048, reserve_override_mib, kv_min_segments, expert_stream: None, draft_overlay: None,
                };
                for (kind, outcome) in [("vision", check_serve_vision_uma(&req)), ("text", check_serve_text_uma(&req))] {
                    let line = match outcome {
                        VisionUmaOutcome::Fit => "fit".to_string(),
                        VisionUmaOutcome::DegradeToText(msg) => format!("degrade {msg}"),
                        VisionUmaOutcome::Refuse(msg) => format!("refuse {msg}"),
                    };
                    let line = line.replace(&*dir.to_string_lossy(), "DIR");
                    out += &format!("{kind} {streams} {ctx} {short_streams} {kv_min_segments}: {line}\n");
                }
            }
        }
    }
    out
}

/// (family, measured sizes, default ladders, startup checks).
const GOLDEN: [(FamilyId, [&str; 3]); 11] = [
    (FamilyId::NemoChonk, ["78f810c0ed764c52", "c64dc107195a4035", "ccdb3f822834e838"]),
    (FamilyId::DeepseekV41, ["f2cca0b7388d8022", "c59af824fbfbf7a5", "5eeef988a76034fa"]),
    (FamilyId::Glm, ["4a7f6c7e0f5203e3", "cc5d04f92b2343c2", "034cea145d858715"]),
    (FamilyId::Inkling, ["6e1c3858de377e0d", "93b8ea791d98ae90", "7ea241bdec646d2e"]),
    (FamilyId::MuseGlimmer, ["09e232b4ace71e16", "9ad82d840413c43c", "47e2dedd9553cf59"]),
    (FamilyId::Hy4Flash, ["0b80666e782890e5", "bd1aea3c2a32e3c4", "a46be9fdd3fc1c56"]),
    (FamilyId::Hy4, ["7fe59263a18f3e46", "ae82cf96541da5b8", "ccdb3f822834e838"]),
    (FamilyId::Qwen4Dense, ["eb28a0899bc9e167", "976fdc55a227d2f8", "891f3d7163ed12b5"]),
    (FamilyId::Qwen4Moe, ["499af065afacb03b", "46a6a1f56dcc43fa", "e9b474fb52c8111c"]),
    (FamilyId::FlashNext, ["8d111de780f86d2a", "2294db207a62296c", "4fa78991bf6a580a"]),
    (FamilyId::Unknown, ["993c33ca8fdb3aaa", "2294db207a62296c", "10dafea41ee77b0d"]),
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
                let modes = StorageModes { exact, pool, head_screen, vision: true, expert_stream, draft_overlay: None };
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
        FamilyId::Hy4Flash => config.replace("\"hidden_size\": 3072", "\"hidden_size\": 0"),
        FamilyId::MuseGlimmer => config.replace(r#""text_config":{"#, &format!(r#""text_config":{{{bad},"#)),
        FamilyId::FlashNext => config.replace(r#","hidden_size":2560"#, ""),
        _ => config,
    };
    fs::write(&path, config.replacen('{', &format!("{{{bad},"), 1)).unwrap();
    let parses = match family {
        FamilyId::DeepseekV41 => formats::deepseekv41_config(dir).is_ok(),
        FamilyId::Glm => formats::glm5next_config(dir).is_ok(),
        FamilyId::Inkling => formats::inkling2_config(dir).is_ok(),
        FamilyId::Hy4Flash => formats::hy4flash_config(dir).is_ok(),
        FamilyId::MuseGlimmer => formats::muse_glimmer_config(dir).is_ok(),
        FamilyId::Qwen4Dense => formats::qwen4_dense_config(dir).is_ok(),
        _ => false,
    };
    assert!(!parses, "{family:?}: the damaged config still parses");
}

/// (family, storage modes with a good config, all sections with an unreadable config).
const GOLDEN_EDGE: [(FamilyId, [&str; 2]); 11] = [
    (FamilyId::NemoChonk, ["256152105d57eb07", "88131631cec27b67"]),
    (FamilyId::DeepseekV41, ["3876581e6472546f", "b8fbf6da57575a72"]),
    // The fallback uses the stock vision plan when it cannot read the checkpoint geometry.
    (FamilyId::Glm, ["0005942cabf8698e", "df9c47a929417e77"]),
    (FamilyId::Inkling, ["42f8fcdbacf691e6", "9edbc720b02aca9c"]),
    (FamilyId::MuseGlimmer, ["2d1c2dafe6a8e8e7", "e2291790b0ac02ff"]),
    (FamilyId::Hy4Flash, ["4370134d0d90dbca", "dfba12da2544f87f"]),
    (FamilyId::Hy4, ["787292856641f55b", "6e201fed4b59c56f"]),
    (FamilyId::Qwen4Dense, ["0d57e982af3b2923", "f4f119e8ecf2edb6"]),
    (FamilyId::Qwen4Moe, ["365f741eba554d1d", "127f59d82ba67b95"]),
    (FamilyId::FlashNext, ["ca248179f7dcf85b", "e8f1765ba1708b65"]),
    (FamilyId::Unknown, ["be0bf26ab0d88811", "886fe99ca527880d"]),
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

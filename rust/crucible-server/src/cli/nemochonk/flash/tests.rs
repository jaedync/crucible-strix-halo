//! The fixtures are sparse files with the payload sizes of the real packs.
use super::*;
use crate::cli::family::detect_family;
use crate::cli::formats;
use crate::cli::nemochonk::{is_nano, preflight as start};
use crate::cli::uma_fit::classify_mem_kb;
use crate::testkit::TestDir;
use proptest::prelude::*;

const GIB: u64 = 1 << 30;
const MIA_TRUNK: u64 = 102_097_848_010;
const CGLAB_TRUNK: u64 = 94_647_013_530;
const DRAFT: u64 = 6_521_661_952;
const TOWER: u64 = 3_394_281_472;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::cli) enum PackKind {
    /// `mistral_large5` names, and the draft in the index.
    Mia,
    /// `nemochonk` names, without a draft.
    Cglab,
}

fn write_sparse(path: &Path, header: &str, payload: u64) {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    std::fs::write(path, &bytes).unwrap();
    std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(bytes.len() as u64 + payload).unwrap();
}

fn write_sidecar(path: &Path, tensors: &Tensors, payload: u64) {
    let mut offset = 0;
    let entries: Vec<String> = tensors
        .iter()
        .map(|(name, (dtype, shape))| {
            let start = offset;
            offset += shape.iter().product::<u64>()
                * if *dtype == "U8" {
                    1
                } else if *dtype == "BF16" {
                    2
                } else {
                    4
                };
            format!(r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{start},{offset}]}}"#)
        })
        .collect();
    write_sparse(path, &format!("{{{}}}", entries.join(",")), payload);
}

pub(in crate::cli) fn write_draft(path: &Path) {
    write_sidecar(path, &draft_tensors(), DRAFT);
}

pub(in crate::cli) fn write_tower(path: &Path) {
    write_sidecar(path, &tower_tensors(), TOWER);
}

fn config(kind: PackKind) -> String {
    let shared = format!(
        r#""hidden_size":5632,"vocab_size":262144,"hybrid_layer_pattern":"{}","max_position_embeddings":1048576,"num_attention_heads":32,"num_key_value_heads":1,"head_dim":256"#,
        crucible_chat::nemochonk::FLASH_PATTERN
    );
    let exl3 = r#""quantization_config":{"quant_method":"exl3","codebook":"mul1","out_scales":"auto"}"#;
    match kind {
        PackKind::Mia => format!(
            r#"{{"model_type":"mistral_large5",{shared},"index_head_dim":128,"linear_num_key_heads":40,"linear_num_value_heads":40,"linear_key_head_dim":128,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,"n_routed_experts":512,{exl3}}}"#
        ),
        PackKind::Cglab => format!(
            r#"{{"model_type":"nemochonk",{exl3},"text_config":{{{shared},"dsa_head_dim":128,"gdp_n_qk_heads":40,"gdp_n_v_heads":40,"gdp_qk_head_dim":128,"gdp_v_head_dim":64,"gdp_conv_kernel_size":4,"moe_num_experts":512}}}}"#
        ),
    }
}

pub(in crate::cli) fn write_pack(tag: &str, kind: PackKind) -> TestDir {
    let dir = TestDir::new(&format!("flash-{tag}-{kind:?}"));
    dir.write("tekken.json", "{}");
    dir.write("config.json", &config(kind));
    let shard = "model-00001-of-00001.safetensors";
    let (trunk, total, map) = match kind {
        PackKind::Mia => {
            write_draft(&dir.0.join(DRAFT_FILE));
            let map = format!(r#""tok_embeddings.weight":"{shard}","mtp_linear.weight":"{DRAFT_FILE}""#);
            (MIA_TRUNK, MIA_TRUNK + DRAFT, map)
        }
        PackKind::Cglab => {
            (CGLAB_TRUNK, CGLAB_TRUNK, format!(r#""model.language_model.embed_tokens.weight":"{shard}""#))
        }
    };
    write_sparse(&dir.0.join(shard), "{}", trunk);
    let index = format!(r#"{{"metadata":{{"total_size":{total}}},"weight_map":{{{map}}}}}"#);
    dir.write("model.safetensors.index.json", &index);
    dir
}

pub(in crate::cli) fn host(total_gib: u64, free_gib: u64) -> HostMemory {
    let total = Some(total_gib << 20);
    HostMemory {
        mem_total_kb: total,
        mem_available_kb: Some(free_gib << 20),
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: classify_mem_kb(total),
    }
}

pub(in crate::cli) fn parse(root: &Path, flags: &[&str]) -> Args {
    let mut argv = vec![root.to_string_lossy().into_owned()];
    argv.extend(flags.iter().map(|flag| flag.to_string()));
    Args(crate::cli::options::parser("crucible", "", 80).parse_args(&argv).unwrap())
}

fn plan(dir: &TestDir, flags: &[&str], free_gib: u64) -> Result<Layout, String> {
    start(&dir.0, &parse(&dir.0, flags), &host(128, free_gib))
}

fn engine_options(dir: &TestDir, flags: &[&str]) -> Vec<String> {
    let options = plan(dir, flags, 126).unwrap().flash.unwrap().engine_options();
    options.iter().map(|text| dir.redact(text)).collect()
}

#[test]
fn both_exl3_layouts_are_nemochonk_and_not_nano() {
    for kind in [PackKind::Mia, PackKind::Cglab] {
        let dir = write_pack("detect", kind);
        assert_eq!(detect_family(&dir.0), FamilyId::NemoChonk, "{kind:?}");
        assert_eq!(crucible_chat::template::model_family(&dir.0), "nemochonk");
        assert!(!is_nano(&dir.0) && super::super::is_flash(&dir.0));
        assert_eq!(crate::sched::backend::family_stop_ids(&dir.0), [2]);
        assert_eq!(crate::sched::backend::family_markers(&dir.0), [35, 9, 2]);
        check_snapshot(&dir.0).unwrap();
        crate::cli::hf_hub::check_snapshot(&dir.0).unwrap();

        // Each marker is necessary: another width, layer order or format is another model.
        let text = config(kind);
        for (from, to) in [("\"hidden_size\":5632", "\"hidden_size\":3072"), ("M-M-M*", "M-M*M-"), ("exl3", "gptq")] {
            assert!(text.contains(from), "{from}");
            dir.write("config.json", &text.replace(from, to));
            assert_ne!(detect_family(&dir.0), FamilyId::NemoChonk, "{kind:?} {to}");
        }
        dir.write("config.json", &text);
        std::fs::remove_file(dir.0.join("tekken.json")).unwrap();
        assert_ne!(detect_family(&dir.0), FamilyId::NemoChonk);
    }
}

#[test]
fn sidecar_schemas_have_the_published_sizes() {
    let dir = TestDir::new("flash-sidecars");
    let path = dir.0.join("file.safetensors");
    write_draft(&path);
    assert_eq!((draft_tensors().len(), sidecar_bytes(&path, "--mtp", &draft_tensors())), (2072, Ok(DRAFT)));
    write_tower(&path);
    assert_eq!((tower_tensors().len(), sidecar_bytes(&path, "--vision-tower", &tower_tensors())), (276, Ok(TOWER)));
    // A Nano tower has the same tensors with a 3072-wide adapter.
    let mut nano = tower_tensors();
    nano.insert("vision_language_adapter.w_out.weight".into(), ("BF16", vec![3072, 3072]));
    write_sidecar(&path, &nano, TOWER);
    let error = sidecar_bytes(&path, "--vision-tower", &tower_tensors()).unwrap_err();
    assert!(error.contains("w_out.weight is not BF16 [5632, 5632]"), "{error}");
    write_sidecar(&path, &tower_tensors(), TOWER - 2);
    assert!(sidecar_bytes(&path, "--vision-tower", &tower_tensors()).unwrap_err().contains("incomplete"));
    assert!(sidecar_bytes(&path, "--mtp", &draft_tensors()).unwrap_err().contains("missing tensor"));
}

#[test]
fn flash_rejects_invalid_sidecar_offsets() {
    let dir = TestDir::new("flash-offsets");
    let path = dir.0.join("test.safetensors");
    let expected = BTreeMap::from([("a".into(), ("U8", vec![2])), ("b".into(), ("U8", vec![2]))]);
    for (left, right, valid) in [
        ("[2,4]", "[0,2]", true),
        ("[0,2]", "[1,3]", false),
        ("[0,2]", "[3,5]", false),
        ("[0,1]", "[1,4]", false),
        ("[-1,1]", "[1,3]", false),
        ("[0,2]", "[2,4,5]", false),
    ] {
        let header = format!(
            r#"{{"a":{{"dtype":"U8","shape":[2],"data_offsets":{left}}},"b":{{"dtype":"U8","shape":[2],"data_offsets":{right}}}}}"#
        );
        write_sparse(&path, &header, 4);
        assert_eq!(sidecar_bytes(&path, "--mtp", &expected).is_ok(), valid, "{left} {right}");
    }
}

#[test]
fn flash_rejects_nano_ablation_options() {
    for flags in [["--ablate", "sidecar"], ["--ablate-mode", "request"]] {
        let args = parse(Path::new("flash"), &flags);
        assert!(check_flash_options(&args).unwrap_err().contains(flags[0]));
    }
}

#[test]
fn flash_prices_live_saved_and_three_shared_verification_banks() {
    let fixed = Fixed { reserve_mib: 0, min_segments: 0, resume: &|_| true };
    for streams in [1, 4, 16] {
        let plan = Plan { ctx: 65_536, streams, cache_mib: 512, vision: true };
        let pack = Pack { draft: DRAFT, tower: Some(("tower".into(), TOWER)), ..Pack::default() };
        let need = pack.price(plan, &fixed);
        let per_slot = 2 * 65_968_128 + 581_120 + (5 + if streams > 1 { 32 } else { 0 }) * MIB;
        assert_eq!(need.state_and_scratch, (2048 + 576 + 64) * MIB + 3 * 65_945_600 + streams as u64 * per_slot);
        assert_eq!(need.cache, 512 * MIB + 65_968_128);
    }
}

#[test]
fn state_and_page_sizes_match_the_engine_storage() {
    assert_eq!(GDP_BANK, 65_968_128);
    let pack = |draft| Pack { draft, ..Pack::default() };
    assert_eq!(pack(0).page_bytes(), 506_880 + 256);
    assert_eq!(pack(DRAFT).page_bytes(), 580_864 + 256);
}

#[test]
fn sidecar_files_reach_the_plugin_as_paths() {
    let mia = write_pack("argv", PackKind::Mia);
    let cglab = write_pack("argv", PackKind::Cglab);
    let files = TestDir::new("flash-files");
    let (mtp, tower) = (files.0.join("mtp.st"), files.0.join("tower.st"));
    write_draft(&mtp);
    write_tower(&tower);
    let (mtp, tower) = (mtp.to_str().unwrap(), tower.to_str().unwrap());

    assert_eq!(engine_options(&mia, &[]), [""; 0]);
    assert_eq!(engine_options(&mia, &["--mtp-window", "0"]), ["--no-mtp"]);
    assert_eq!(engine_options(&mia, &["--mtp", mtp]), ["--mtp", mtp]);
    assert_eq!(engine_options(&cglab, &[]), ["--no-mtp"]);
    let both = ["--mtp", mtp, "--vision-tower", tower];
    assert_eq!(engine_options(&cglab, &both), both);
    assert!(plan(&cglab, &both, 126).unwrap().vision);

    // The same files in the checkpoint folder need no option.
    write_draft(&cglab.0.join(DRAFT_FILE));
    write_tower(&cglab.0.join(TOWER_FILE));
    let found = ["--mtp", "DIR/model-mtp.safetensors", "--vision-tower", "DIR/vision-tower.safetensors"];
    assert_eq!(engine_options(&cglab, &[]), found);
    assert_eq!(engine_options(&cglab, &["--no-vision"]), found[..2]);
    assert_eq!(engine_options(&cglab, &["--mtp-window", "0", "--no-vision"]), ["--no-mtp"]);
    assert!(formats::has_runnable_vision_tower(&cglab.0) && !formats::has_runnable_vision_tower(&mia.0));
    assert_eq!(crate::vision::tower_fault(&cglab.0), None);
    assert_eq!(crate::vision::tower_fault(&mia.0), Some(NEMOCHONK_FLASH_TOWER_MISSING));
    assert_eq!(crate::cli::catalog::detect_modifiers(&cglab.0, "nemochonk"), ["-prime", "MTP", "--vision"]);
}

#[test]
fn layout_shrinks_with_the_free_memory_and_explicit_values_do_not() {
    let dir = write_pack("layout", PackKind::Cglab);
    write_draft(&dir.0.join(DRAFT_FILE));
    write_tower(&dir.0.join(TOWER_FILE));
    let shape = |flags: &[&str], free| plan(&dir, flags, free).map(|p| (p.ctx, p.streams, p.cache, p.vision));
    assert_eq!(shape(&[], 124), Ok((MAX_CONTEXT, 4, DEFAULT_CACHE_MIB, true)));
    let (ctx, ..) = shape(&[], 111).unwrap();
    assert!((65_536..MAX_CONTEXT).contains(&ctx), "{ctx}");
    // Auto vision gives way before the start fails. An explicit tower does not.
    let text_only = plan(&dir, &[], 107).unwrap();
    assert!(!text_only.vision && text_only.vision_degraded);
    assert!(shape(&["--vision"], 107).unwrap_err().contains("UMA memory fit refused"));
    let tower = dir.0.join(TOWER_FILE);
    assert!(shape(&["--vision-tower", tower.to_str().unwrap()], 107).is_err());
    let error = shape(&["--ctx", "1048576", "--streams", "16"], 111).unwrap_err();
    assert!(error.contains("--ctx 1048576") && error.contains("weights"), "{error}");
    assert!(error.contains("shared KV pool") && !error.contains("--streams"), "{error}");
    assert!(shape(&[], 90).is_err());

    // Mia with its draft and the tower must start on a 128 GB host.
    let mia = write_pack("layout", PackKind::Mia);
    write_tower(&mia.0.join(TOWER_FILE));
    let layout = plan(&mia, &[], 120).unwrap();
    assert!(layout.vision && layout.ctx >= 65_536, "{layout:?}");
    assert_eq!(layout.reserve, DEFAULT_RESERVE_MIB);
    assert_eq!(plan(&mia, &["--host-reserve-mib", "4096"], 120).unwrap().reserve, 4096);
}

#[test]
fn zero_config_preserves_the_flash_cache_and_reports_one_shared_pool() {
    let dir = write_pack("shared-pool", PackKind::Cglab);
    write_draft(&dir.0.join(DRAFT_FILE));
    write_tower(&dir.0.join(TOWER_FILE));
    let root = dir.0.to_str().unwrap();
    let argv = ["crucible", root, "--offline", "--streams=17"].map(String::from);
    let prepared = crate::cli::zero_config::prepare_serve_with(
        &argv,
        None,
        &host(128, 111),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    let expected = plan(&dir, &[], 111).unwrap();
    assert_eq!(expected.cache, SMALL_CACHE_MIB);
    assert!(!prepared.argv.iter().any(|arg| arg == "--streams=17"));
    for (flag, value) in
        [("--streams", expected.streams), ("--ctx", expected.ctx), ("--conversation-cache-mib", expected.cache)]
    {
        let value = value.to_string();
        assert!(prepared.argv.windows(2).any(|p| p[0] == flag && p[1] == value), "{:?}", prepared.argv);
    }
    let note = format!("NemoChonk Flash, {} context tokens, shared KV pool, vision on", expected.ctx);
    assert!(prepared.notes.iter().any(|line| line.contains(&note)), "{:?}", prepared.notes);
}

#[test]
fn unsupported_options_and_broken_packs_are_refused() {
    let dir = write_pack("refuse", PackKind::Mia);
    let path = dir.0.join(DRAFT_FILE);
    let mtp = path.to_str().unwrap();
    let refused = |flags: &[&str], why: &str| {
        let error = plan(&dir, flags, 126).unwrap_err();
        assert!(error.contains(why), "{flags:?}: {error}");
    };
    for flag in ["--dflash", "--draft-overlay", "--trunk"] {
        refused(&[flag, "/absent"], "is for NemoChonk Nano, not Flash");
    }
    refused(&["--dflash-tree"], "is for NemoChonk Nano, not Flash");
    refused(&["--mtp", mtp, "--mtp-window", "0"], "--mtp-window 0");
    refused(&["--vision-tower", mtp, "--no-vision"], "--no-vision");
    refused(&["--vision-tower", mtp], "missing tensor");
    refused(&["--vision"], "--vision-tower");
    refused(&["--vision-max-images", "2"], "--vision-tower");
    refused(&["--mtp", "/absent"], "/absent");
    refused(&["--ctx", "1048577"], "--ctx");
    refused(
        &["--streams", "2", "--short-streams", "1", "--short-ctx", "4096"],
        "does not support --short-streams or --short-ctx",
    );

    for (key, from, to) in [("codebook", "mul1", "other"), ("out_scales", "auto", "always")] {
        dir.write("config.json", &config(PackKind::Mia).replace(from, to));
        refused(&[], &format!("quantization_config.{key} is \"{to}\""));
    }
    dir.write("config.json", &config(PackKind::Mia));

    let shard = dir.0.join("model-00001-of-00001.safetensors");
    write_sparse(&shard, "{}", MAX_PAYLOAD + 1);
    refused(&[], "too large");
    write_sparse(&shard, "{}", MIA_TRUNK - 1);
    refused(&[], "payload bytes, not");
    assert!(check_snapshot(&dir.0).is_err());
    std::fs::remove_file(&shard).unwrap();
    refused(&[], "model-00001-of-00001.safetensors");
    let wrong = config(PackKind::Mia).replace("\"num_key_value_heads\":1", "\"num_key_value_heads\":2");
    dir.write("config.json", &wrong);
    refused(&[], "num_key_value_heads is 2, not 1");
}

#[test]
fn nano_refuses_the_flash_sidecars() {
    let dir = TestDir::checkpoint("flash-nano", FamilyId::NemoChonk);
    for flag in ["--mtp", "--vision-tower"] {
        let error = plan(&dir, &[flag, "/absent"], 126).unwrap_err();
        assert_eq!(error, format!("{flag} requires a NemoChonk Flash checkpoint, not Nano"));
    }
}

#[test]
fn default_draft_depth_is_three_or_zero_without_a_draft() {
    let dir = write_pack("depth", PackKind::Mia);
    for (flags, depth) in [(&["--streams", "1"][..], 3), (&["--streams", "4"], 3), (&["--mtp-window", "0"], 0)] {
        let settings = FamilyId::NemoChonk
            .defaults(&dir.0, &parse(&dir.0, flags), crate::cli::defaults::Field::Max)
            .unwrap()
            .native();
        assert_eq!((settings.spec, settings.max_spec), (depth, depth), "{flags:?}");
    }
}

/// Set NEMOCHONK_FLASH_PACKS to folders (separated by ':') with the real config, index and shard headers.
#[test]
#[ignore = "set NEMOCHONK_FLASH_PACKS to the real packs, or to sparse copies with the real headers"]
fn real_packs_have_the_expected_schema() {
    let packs = std::env::var("NEMOCHONK_FLASH_PACKS").expect("NEMOCHONK_FLASH_PACKS");
    for root in packs.split(':').map(Path::new) {
        assert_eq!(detect_family(root), FamilyId::NemoChonk, "{}", root.display());
        check_snapshot(root).unwrap();
        for free in [116, 120, 124] {
            let layout = start(root, &parse(root, &[]), &host(128, free))
                .map(|l| (l.ctx, l.streams, l.cache, l.device, l.flash));
            println!("{} free {free} GiB: {layout:?}", root.display());
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn the_search_returns_a_plan_that_fits_or_no_plan_fits(
        available in 80 * GIB..=128 * GIB, draft: bool, tower: bool, reserve_mib in 1024i64..=16384,
        min_segments in 0u64..=32, streams in prop::option::of(1i64..=16),
    ) {
        let pack = Pack {
            trunk: CGLAB_TRUNK,
            draft: if draft { DRAFT } else { 0 },
            mtp: None,
            tower: tower.then(|| ("tower".into(), TOWER)),
        };
        let flags: Vec<String> = streams.map(|n| format!("--streams={n}")).into_iter().collect();
        let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
        let vision = if tower { vec![true, false] } else { vec![false] };
        let search = Search::new(&parse(Path::new("flash"), &flags), &host(128, 128), vision);
        let resume = |cache| cache != 0;
        let fixed = Fixed { reserve_mib, min_segments, resume: &resume };
        match search.first_fit(&pack, &fixed, available) {
            Ok((plan, need)) => {
                prop_assert!(need.total() <= available);
                prop_assert_eq!(need.weights, CGLAB_TRUNK + pack.draft + if plan.vision { TOWER } else { 0 });
                let row = if draft { 7924 + 1156 } else { 7924 };
                prop_assert!(need.kv >= plan.ctx as u64 * row);
                prop_assert_eq!(streams.unwrap_or(plan.streams), plan.streams);
            }
            Err(_) => {
                let least = Plan { ctx: 65_536, cache_mib: SMALL_CACHE_MIB, streams: streams.unwrap_or(1), vision: false };
                prop_assert!(pack.price(least, &fixed).total() > available);
            }
        }
    }
}

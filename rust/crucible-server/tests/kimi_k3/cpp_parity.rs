//! The Rust planner and the C++ planner give the same numbers for the same cases.
//!
//! CPP_DIGEST is the SHA-256 of the C++ answers, one line for each case. When the C++ planner is in this tree, or when
//! CRUCIBLE_KIMI_K3_CPP_ROOT names a tree that has it, the test also builds cpp_probe.cc and compares each line.
use crate::fixture::*;
use crucible_server::kimi_k3::byte_plan::*;
use crucible_server::kimi_k3::config::parse_config;
use crucible_server::kimi_k3::geometry::{AttentionKind, Geometry, Schedule};
use crucible_server::kimi_k3::inventory::{count_tensors, for_each_tensor_spec};
use crucible_server::kimi_k3::Error;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const CPP_DIGEST: &str = "8a7a3b501a68880e5ed4b50f687f0fe36a9b8397aea6bcb4670900bf789ab3f8";
const PLANS: usize = 20_000;
const CONFIGS: usize = 6_000;
const INVENTORIES: usize = 24;
const GIB: u64 = 1 << 30;
const FORMATS: [ElementFormat; 3] = [ElementFormat::Fp32, ElementFormat::Bf16, ElementFormat::Fp8Scaled];

/// The integer fields in the order of the C++ probe. The real fields have no effect on a byte count.
fn dimensions(g: &mut Geometry) -> [&mut u32; 25] {
    [
        &mut g.hidden,
        &mut g.layers,
        &mut g.vocab,
        &mut g.max_positions,
        &mut g.dense_intermediate,
        &mut g.first_k_dense,
        &mut g.moe_layer_freq,
        &mut g.attn_res_block,
        &mut g.kda_heads,
        &mut g.kda_head_dim,
        &mut g.kda_conv_taps,
        &mut g.mla_heads,
        &mut g.q_rank,
        &mut g.kv_rank,
        &mut g.qk_nope_dim,
        &mut g.qk_extra_dim,
        &mut g.v_dim,
        &mut g.index_heads,
        &mut g.index_head_dim,
        &mut g.index_topk,
        &mut g.experts,
        &mut g.experts_per_token,
        &mut g.shared_experts,
        &mut g.latent_dim,
        &mut g.moe_intermediate,
    ]
}

fn words(values: impl IntoIterator<Item = u64>) -> String {
    values.into_iter().map(|value| value.to_string()).collect::<Vec<_>>().join(" ")
}

fn geometry_text(mut g: Geometry) -> String {
    words(dimensions(&mut g).into_iter().map(|value| u64::from(*value)))
}

/// A geometry and its layers: K is a KDA layer and G is a global layer.
#[derive(Clone)]
struct Model {
    geometry: Geometry,
    kinds: String,
}

impl Model {
    fn published(dsa: bool) -> Self {
        let geometry = published_geometry(dsa);
        Self { geometry, kinds: "KKKG".repeat(23) + "G" }
    }

    fn random(random: &mut Random) -> Self {
        let dsa = random.below(2) == 1;
        let mut geometry = if random.below(2) == 1 { published_geometry(dsa) } else { tiny_geometry(dsa) };
        for (at, value) in dimensions(&mut geometry).into_iter().enumerate() {
            if random.below(3) == 0 && !(17..20).contains(&at) {
                *value = random.up_to(300) as u32;
            }
        }
        geometry.layers = random.up_to(40) as u32;
        geometry.experts_per_token = random.up_to(geometry.experts.into()) as u32;
        let kinds = (0..geometry.layers).map(|_| *random.pick(&['K', 'K', 'K', 'G'])).collect();
        Self { geometry, kinds }
    }

    fn schedule(&self) -> Result<Schedule, Error> {
        let (kda, global): (Vec<u32>, Vec<u32>) =
            (1..=self.kinds.len() as u32).partition(|layer| self.kinds.as_bytes()[*layer as usize - 1] == b'K');
        Schedule::build(&self.geometry, &kda, &global, if self.geometry.has_dsa() { &global } else { &[] })
    }

    fn text(&self) -> String {
        format!("{} {}", geometry_text(self.geometry), self.kinds)
    }
}

struct PlanCase {
    model: Model,
    formats: [usize; 6],
    pages: PageLayout,
    fixed: FixedBytes,
    request: SlotRequest,
    limits: MemoryLimits,
    weights: u64,
    milli_bpw: u64,
}

impl PlanCase {
    /// One line of the published scenario on 128 GiB, with 16 GiB in reserve.
    fn scenario(milli_bpw: u64, context: u64) -> Self {
        let weights = 335_000_000_000;
        let total = weight_bytes_at_rate(weights, milli_bpw).unwrap();
        let limit = 128 * GIB;
        Self {
            model: Model::published(true),
            formats: [0, 0, 1, 1, 1, 0],
            pages: PageLayout::default(),
            fixed: FixedBytes {
                weights: Resident { total, largest_allocation: 163_840 * 7168 * 2 },
                host_reserve: 11 * GIB,
                conversation_cache: 2 * GIB,
                other_reserve: 3 * GIB,
                ..Default::default()
            },
            request: SlotRequest { context, ..Default::default() },
            limits: MemoryLimits { device_bytes: limit, host_available_bytes: limit, largest_allocation_bytes: limit },
            weights,
            milli_bpw,
        }
    }

    fn random(random: &mut Random) -> Self {
        let model = Model::random(random);
        let scale = *random.pick(&[1 << 16, 1 << 22, 1 << 30, 1 << 37]);
        let resident = |random: &mut Random| {
            let total = random.below(3) * random.up_to(scale);
            Resident { total, largest_allocation: if total == 0 { 0 } else { random.up_to(total) } }
        };
        let fixed = FixedBytes {
            weights: resident(random),
            media: resident(random),
            draft: resident(random),
            load_staging: random.below(scale),
            prefill_scratch: random.below(scale),
            host_reserve: random.below(scale),
            conversation_cache: random.below(scale),
            other_reserve: random.below(scale),
        };
        let context = random.up_to(model.geometry.max_positions.into());
        let request = SlotRequest {
            slots: random.up_to(9),
            context,
            live_rows: random.up_to(600),
            snapshots: random.below(5),
            min_context: random.up_to(context),
        };
        let limit = scale * random.up_to(64);
        let limits = MemoryLimits {
            device_bytes: limit + random.below(scale),
            host_available_bytes: limit + random.below(scale),
            largest_allocation_bytes: random.up_to(4) * limit / 2,
        };
        let pages = PageLayout {
            page_tokens: random.up_to(128),
            pages_per_segment: random.up_to(1024),
            min_segments: random.up_to(4),
        };
        let formats = [(); 6].map(|()| random.below(3) as usize);
        let (weights, milli_bpw) = (random.next() >> random.below(64), random.up_to(16_000));
        let mut case = Self { model, formats, pages, fixed, request, limits, weights, milli_bpw };
        // FP8 is not a format of the recurrent state, so it is only one of the faults below.
        for format in &mut case.formats[..2] {
            *format %= 2;
        }
        if random.below(4) == 0 {
            case.disturb(random);
        }
        case
    }

    /// One fault or one extreme value.
    fn disturb(&mut self, random: &mut Random) {
        let (g, int_max) = (&mut self.model.geometry, i32::MAX as u64);
        match random.below(20) {
            0 => *dimensions(g)[random.below(25) as usize] = 0,
            1 => self.formats[random.below(2) as usize] = 2,
            2 => self.pages.page_tokens = 0,
            3 => self.pages.pages_per_segment = 0,
            4 => self.pages.min_segments = 0,
            5 => self.request.slots = 0,
            6 => self.request.live_rows = 0,
            7 => (self.request.context, self.request.min_context) = (0, 0),
            8 => self.request.min_context = self.request.context + 1,
            9 => {
                self.request.context = u64::from(g.max_positions) + random.up_to(9);
                self.request.min_context = self.request.context;
            }
            10 => self.fixed.media.largest_allocation = self.fixed.media.total + 1,
            11 => self.fixed.draft = Resident { total: random.up_to(9), largest_allocation: 0 },
            12 => self.milli_bpw = 0,
            13 => self.request.live_rows = int_max,
            14 => self.request.snapshots = int_max,
            15 => (self.pages.page_tokens, self.pages.pages_per_segment) = (int_max, int_max),
            16 => self.pages.min_segments = int_max,
            17 => self.fixed.weights = Resident { total: u64::MAX - random.below(1 << 40), largest_allocation: 1 },
            18 => (g.kda_heads, g.kda_head_dim, g.kda_conv_taps) = (4, 1 << 24, 1 << 24),
            _ => self.limits.largest_allocation_bytes = random.below(1 << 20),
        }
    }

    fn line(&self) -> String {
        let (f, r, l) = (&self.fixed, &self.request, &self.limits);
        let resident = [f.weights, f.media, f.draft].map(|part| [part.total, part.largest_allocation]);
        let rest = self.formats.iter().map(|format| *format as u64).chain([
            self.pages.page_tokens,
            self.pages.pages_per_segment,
            self.pages.min_segments,
        ]);
        let rest = rest.chain(resident.into_iter().flatten()).chain([
            f.load_staging,
            f.prefill_scratch,
            f.host_reserve,
            f.conversation_cache,
            f.other_reserve,
            r.slots,
            r.context,
            r.live_rows,
            r.snapshots,
            r.min_context,
            l.device_bytes,
            l.host_available_bytes,
            l.largest_allocation_bytes,
            self.weights,
            self.milli_bpw,
        ]);
        format!("plan {} {}", self.model.text(), words(rest))
    }

    fn answer(&self) -> String {
        let g = &self.model.geometry;
        let schedule = match self.model.schedule() {
            Ok(schedule) => schedule,
            Err(error) => return outcome(Err(error)),
        };
        let [kda_state, conv_history, latent, extra_key, index_key, attn_res] = self.formats.map(|at| FORMATS[at]);
        let formats = StorageFormats { kda_state, conv_history, latent, extra_key, index_key, attn_res };
        let planner = Planner::new(g, &schedule, &formats, self.pages);
        let plan = |row: &dyn Fn(Planner) -> Result<Vec<u64>, Error>| planner.clone().and_then(row);
        let (fixed, request) = (&self.fixed, &self.request);
        let payload = StatePayload::new(g, &schedule, &formats).and_then(|p| {
            let sequence = p.sequence_bytes(request.context)?;
            Ok(vec![p.recurrent_bytes, p.global_bytes_per_token, p.attn_res_bytes_per_row, sequence])
        });
        [
            payload,
            weight_bytes_at_rate(self.weights, self.milli_bpw).map(|bytes| vec![bytes]),
            plan(&|planner| planner.paged_state(request.slots, request.context).map(|state| paged_row(&state))),
            plan(&|planner| planner.memory(fixed, request).map(|plan| memory_row(&plan))),
            plan(&|planner| planner.admit(fixed, request, &self.limits).map(|admission| admission_row(&admission))),
        ]
        .map(|result| outcome(result.map(words)))
        .join(" | ")
    }
}

fn paged_row(p: &PagedState) -> Vec<u64> {
    vec![
        p.page_bytes,
        p.segment_bytes,
        p.pages_per_slot,
        p.segments,
        p.pool_bytes,
        p.recurrent_slot_bytes,
        p.recurrent_bytes,
    ]
}

fn memory_row(m: &MemoryPlan) -> Vec<u64> {
    let rest = [
        m.attn_res_bytes,
        m.snapshot_bytes,
        m.load_peak_bytes,
        m.serve_peak_bytes,
        m.peak_bytes,
        m.largest_allocation_bytes,
    ];
    [paged_row(&m.state), rest.to_vec()].concat()
}

/// The C++ planner gives zero slots and zero context for a refusal.
fn admission_row(admission: &Admission) -> Vec<u64> {
    let (head, plan) = match admission {
        Admission::Granted { slots, context, reduced, plan } => ([1, (*reduced).into(), *slots, *context], plan),
        Admission::Refused { plan, .. } => ([0; 4], plan),
    };
    [head.to_vec(), memory_row(plan)].concat()
}

/// The values, or only the kind of the refusal: each language has its own error text.
fn outcome(result: Result<String, Error>) -> String {
    match result {
        Ok(values) => format!("ok {values}"),
        Err(Error::Overflow) => "overflow".into(),
        Err(Error::Invalid(_)) => "invalid".into(),
        Err(Error::Json(_)) => "json".into(),
    }
}

/// The digits of a number in the middle of two FP32 neighbours, or a little above it. FP64 cannot hold the difference.
fn near_fp32_midpoint(random: &mut Random) -> String {
    let low = f32::from_bits((1.0_f32.to_bits() + random.below(1 << 25) as u32) & !(1 << 31));
    let middle = (f64::from(low) + f64::from(low.next_up())) / 2.0;
    format!("{middle:.40}{}", random.below(2))
}

/// One or two changes of a small configuration: a field goes away, gets another value, or is added. Some cases also get
/// one wrong character.
fn random_config(random: &mut Random) -> String {
    const VALUES: &str = r#"0 -0 1 2 3 4 5 16 -1 7.0 1.5 0.1 -0.3 1e-3 1e-40 1e-60 1e39 2147483647 2147483648
        18446744073709551616 true false null [] {} [4,8,9] [9,4,8] [4,8] [1,2,3,5,6,7,9] [1,2,3,5,6,7,8] [4,9] [1,2.0]
        "situ" "layernorm" "noaux_tc" {"quant_method":"compressed-tensors","format":"mxfp4-pack-quantized"}
        1.0000000596046448 7.006492321624086e-46 1.0000000000000001 1.0 1e400 1e-400 0e400 5e-324 2e-324 1E+2 01 NaN
        "\u0073itu" "\ud800" "\ud83d\ude00" "\q" {"a":1,"a":1} {"a":1,"\u0061":1} [1,]"#;
    const EXTRA: &str = "n_routed_experts num_experts_per_tok n_shared_experts num_key_value_heads num_expert_group
        topk_group topk_method use_grouped_topk num_nextn_predict_layers tie_word_embeddings index_n_heads
        index_num_heads index_head_dim index_topk index_topk_freq index_rope_dim index_k_norm_type indexer_use_fp8
        index_skip_topk_offset layers dsa_config quantization_config vision_config new_field";
    let word =
        |random: &mut Random, words: &str| random.pick(&words.split_whitespace().collect::<Vec<_>>()).to_string();
    let value = |random: &mut Random| match random.below(20) {
        0 => {
            let depth = 26 + random.below(8) as usize;
            "[".repeat(depth) + &"]".repeat(depth)
        }
        _ => word(random, VALUES),
    };
    let pro = random.below(2) == 1;
    let mut config = tiny_config(pro);
    for _ in 0..random.up_to(2) {
        let section = match random.below(4) {
            0 => &mut config.top,
            1 => &mut config.linear,
            2 if !config.dsa.is_empty() => &mut config.dsa,
            _ => &mut config.text,
        };
        let keys: Vec<String> = section.keys().cloned().collect();
        let key = random.pick(&keys).clone();
        match random.below(8) {
            0 => drop(section.remove(&key)),
            1..3 => {
                let (name, value) = (word(random, EXTRA), value(random));
                // The C++ reader lists an index size of K3 as unread. This reader refuses it, so it is not a case.
                let size = ["index_num_heads", "index_n_heads", "index_head_dim", "index_topk"];
                if pro || !size.contains(&name.as_str()) {
                    section.insert(name, value);
                }
            }
            3 => drop(section.insert(key, value(random))),
            // A number close to the old one keeps more cases valid, and its digits test the rounding to FP32.
            _ if section[&key].parse::<f64>().is_ok_and(|_| section[&key].contains(['.', 'e'])) => {
                let sign = if section[&key].starts_with('-') { "-" } else { "" };
                let digits = match random.below(2) {
                    0 => near_fp32_midpoint(random),
                    _ => format!("{}.{:09}", random.below(99), random.below(1_000_000_000)),
                };
                section.insert(key, format!("{sign}{digits}"));
            }
            _ if section[&key].parse::<u32>().is_ok() => drop(section.insert(key, random.up_to(20).to_string())),
            _ => {}
        }
    }
    let mut json = config.json();
    if random.below(4) == 0 {
        let (at, other) = (random.below(json.len() as u64) as usize, random.pick(&b"{}[]\",:-+.eE07 tfn'"[..]));
        match random.below(3) {
            0 => drop(json.remove(at)),
            1 => json.insert(at, (*other).into()),
            _ => json.replace_range(at..=at, &char::from(*other).to_string()),
        }
    }
    json
}

fn config_answer(json: &str) -> String {
    outcome(parse_config(json).map(|d| {
        let g = d.geometry;
        let reals = [g.rms_eps, g.kda_gate_lower_bound, g.route_scale, g.situ_gate_cap, g.situ_up_cap];
        let flags = [g.renormalize_routes, g.has_dsa(), d.has_vision, d.mxfp4_experts];
        let values = reals.map(|value| value.to_bits().into()).into_iter().chain(flags.map(u64::from));
        let kinds = d.schedule.attention().iter().map(|kind| if *kind == AttentionKind::Kda { 'K' } else { 'G' });
        let mut out = format!("{} {} {}", geometry_text(g), words(values), kinds.collect::<String>());
        d.unrecognized_fields.iter().for_each(|name| out += &format!(" {name}"));
        out
    }))
}

/// The counts, and one FNV-1a hash of each name, role and shape in order.
fn inventory_answer(model: &Model) -> String {
    let answer = || {
        let mut d = parse_config(&tiny_config(model.geometry.has_dsa()).json())?;
        (d.geometry, d.schedule) = (model.geometry, model.schedule()?);
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |value: u64| hash = (hash ^ value).wrapping_mul(0x100_0000_01b3);
        for_each_tensor_spec(&d, |spec| {
            spec.name.bytes().for_each(|byte| mix(byte.into()));
            mix(spec.role as u64);
            for shape in std::iter::once(&spec.shape).chain(&spec.other_shapes) {
                shape.iter().for_each(|n| mix(*n));
                mix(0);
            }
            Ok(())
        })?;
        let counts = count_tensors(&d)?;
        Ok(words([counts.tensors, counts.dense_elements, counts.mxfp4_weights, hash]))
    };
    outcome(answer())
}

/// Each case as the input line of the probe and the answer of the Rust planner.
fn cases() -> Vec<(String, String)> {
    let mut random = Random::new(93);
    let rates = (2400..=4000).step_by(100).chain([4250]);
    let mut plans: Vec<PlanCase> =
        rates.flat_map(|rate| [1 << 17, 1 << 20].map(|context| PlanCase::scenario(rate, context))).collect();
    assert_eq!(plans.len(), 2 * 18);
    plans.extend((0..PLANS).map(|_| PlanCase::random(&mut random)));
    let mut out: Vec<(String, String)> = plans.iter().map(|case| (case.line(), case.answer())).collect();
    out.extend(
        (0..CONFIGS).map(|_| random_config(&mut random)).map(|json| (format!("config {json}"), config_answer(&json))),
    );
    let mut models = vec![Model::published(false), Model::published(true)];
    models.extend((0..INVENTORIES).map(|_| {
        let mut model = Model::random(&mut random);
        model.kinds.pop();
        model.kinds.push('G');
        (model.geometry.latent_dim, model.geometry.moe_intermediate) =
            (32 * random.up_to(9) as u32, 32 * random.up_to(9) as u32);
        model
    }));
    out.extend(models.iter().map(|model| (format!("specs {}", model.text()), inventory_answer(model))));
    out
}

fn cpp_root() -> Option<PathBuf> {
    let named = std::env::var_os("CRUCIBLE_KIMI_K3_CPP_ROOT").map(PathBuf::from);
    let here = || Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).filter(|root| has_planner(root));
    named.or_else(here)
}

fn has_planner(root: &Path) -> bool {
    root.join("engine/model/kimi_k3/byte_plan.h").is_file()
}

fn cpp_answers(root: &Path, cases: &[(String, String)]) -> Vec<String> {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("kimi-k3-parity-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (program, input) = (folder.join("probe"), folder.join("cases.txt"));
    let compiler = std::env::var_os("CXX").unwrap_or_else(|| "g++".into());
    // rust/test_sanitized.sh sets LD_PRELOAD=libasan.so for Rust binaries; clear it before spawning
    // the external C++ compiler (g++/cc1plus leaks intentionally under LSan) and the uninstrumented probe.
    let built = Command::new(compiler)
        .env_remove("LD_PRELOAD")
        .env_remove("ASAN_OPTIONS")
        .env_remove("LSAN_OPTIONS")
        .args(["-std=c++20", "-O1", "-I"])
        .arg(root)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kimi_k3/cpp_probe.cc"))
        .arg("-o")
        .arg(&program)
        .status()
        .unwrap();
    assert!(built.success(), "the C++ probe does not build");
    std::fs::write(&input, cases.iter().map(|(line, _)| format!("{line}\n")).collect::<String>()).unwrap();
    let stdin = Stdio::from(std::fs::File::open(&input).unwrap());
    let output = Command::new(&program)
        .env_remove("LD_PRELOAD")
        .env_remove("ASAN_OPTIONS")
        .env_remove("LSAN_OPTIONS")
        .stdin(stdin)
        .stderr(Stdio::inherit())
        .output()
        .unwrap();
    assert!(output.status.success(), "the C++ probe stopped: {}", output.status);
    std::fs::remove_dir_all(&folder).unwrap();
    String::from_utf8(output.stdout).unwrap().lines().map(str::to_string).collect()
}

fn digest<'a>(answers: impl Iterator<Item = &'a str>) -> String {
    let mut hash = Sha256::new();
    for answer in answers {
        hash.update(answer);
        hash.update("\n");
    }
    hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn the_rust_planner_agrees_with_the_cpp_planner() {
    let cases = cases();
    // The random cases must reach each kind of answer.
    for (prefix, answer, least) in [
        ("plan", "ok", 15_000),
        ("plan", "overflow", 500),
        ("plan", "invalid", 1000),
        ("plan", "| ok 1 0 ", 1000),
        ("plan", "| ok 1 1 ", 400),
        ("plan", "| ok 0 0 0 0 ", 1000),
        ("config", "ok", 1000),
        ("config", "invalid", 1000),
        ("config", "json", 800),
        ("specs", "ok", INVENTORIES + 2),
    ] {
        let found = cases.iter().filter(|(line, row)| line.starts_with(prefix) && row.contains(answer)).count();
        assert!(found >= least, "{found} {prefix} cases with the answer '{answer}'");
    }
    if let Some(root) = cpp_root() {
        let cpp = cpp_answers(&root, &cases);
        assert_eq!(cpp.len(), cases.len());
        for ((line, rust), cpp) in cases.iter().zip(&cpp) {
            assert_eq!(rust, cpp, "Rust on the left and C++ on the right for the case: {line}");
        }
        assert_eq!(digest(cpp.iter().map(String::as_str)), CPP_DIGEST, "the C++ planner changed: update CPP_DIGEST");
    }
    let rust = digest(cases.iter().map(|(_, answer)| answer.as_str()));
    assert_eq!(rust, CPP_DIGEST, "set CRUCIBLE_KIMI_K3_CPP_ROOT to compare each case with the C++ planner");
}

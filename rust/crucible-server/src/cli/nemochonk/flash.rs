//! Flash 422B admission. The two EXL3 packs use different tensor names and sizes, so the plan reads the payload from
//! the shard headers. The MTP draft and the Pixtral tower can come from files outside the pack.
#[cfg(test)]
use super::super::family::FamilyId;
use super::super::memory_fit::checkpoint_peak;
use super::super::mtp_fetch::{read_bounded_file, read_safetensors_header, MAX_INDEX_BYTES};
use super::super::options::{Args, VisionMode};
use super::super::stage_swap::WEIGHT_INDEX_JSON_LIMITS;
use super::super::uma_fit::{HostMemory, MemoryClass, UmaBudget};
use super::{Layout, DEFAULT_CACHE_MIB, MAX_CONTEXT, MIB, PAGES_PER_SEGMENT, PAGE_TOKENS};
use crate::vision::NEMOCHONK_FLASH_TOWER_MISSING;
use crucible_chat::fs_bounded::open_regular_file;
use crucible_chat::pyjson::{self, LoadOptions};
use crucible_chat::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const MODEL_NAME: &str = "nemochonk-flash-422b-a24b-preview";
/// The draft head predicts three tokens.
pub const MTP_DEPTH: i64 = 3;
pub const DRAFT_FILE: &str = "model-mtp.safetensors";
pub const TOWER_FILE: &str = "vision-tower.safetensors";

const WIDTH: u64 = 5632;
/// Weights take 88 to 105 GiB of a 128 GB host, so the default reserve is below the 12 GiB of the memory class.
const DEFAULT_RESERVE_MIB: i64 = 8192;
/// Contexts to try without --ctx. A context below one KV segment saves no pool memory.
const CONTEXTS: [i64; 5] = [MAX_CONTEXT, 524_288, 262_144, 131_072, 65_536];
const SMALL_CACHE_MIB: i64 = 512;
/// One recurrent state: 40 GDP layers of (40 heads x 128 x 64 + 3 x 28,160) floats, and the anchor row.
const GDP_BANK: u64 = 40 * (40 * 128 * 64 + 3 * 28_160) * 4 + WIDTH * 4;
/// The live state, and the saved state of a speculative window.
const BANKS_PER_SLOT: u64 = 2;
/// One verification panel holds three intermediate GDP states without the anchor.
const VERIFICATION: u64 = MTP_DEPTH as u64 * (GDP_BANK - WIDTH * 4);
/// FP8 K, V and index of the 12 sparse attention layers.
const TARGET_KV_ROW: u64 = 12 * (528 + 132);
/// BF16 K and V, and the FP8 index, of the draft layer.
const DRAFT_KV_ROW: u64 = 1024 + 132;
const BUDGET_BYTES_PER_TOKEN: u64 = 4;
/// The load staging, the tables, the scratch and the unused end of the last 512 MiB weight slab.
const WORKSPACE: u64 = 2048 * MIB;
const VISION_WORKSPACE: u64 = 576 * MIB;
const SHARED: u64 = 64 * MIB;
/// No pack of this model is near 1 TiB. The limit keeps the later sums within u64.
const MAX_PAYLOAD: u64 = 1 << 40;

/// The draft and tower files that a start loads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sidecars {
    /// False without a draft, or with `--mtp-window 0`.
    pub has_draft: bool,
    /// A draft that the index of the pack does not name.
    pub mtp: Option<String>,
    /// Set only when the plan loads the tower.
    pub vision_tower: Option<String>,
}

impl Sidecars {
    pub(in crate::cli) fn engine_options(&self) -> Vec<String> {
        let mut options = Vec::new();
        if !self.has_draft {
            options.push("--no-mtp".into());
        } else if let Some(path) = &self.mtp {
            options.extend(["--mtp".into(), path.clone()]);
        }
        if let Some(path) = &self.vision_tower {
            options.extend(["--vision-tower".into(), path.clone()]);
        }
        options
    }
}

type Tensors = BTreeMap<String, (&'static str, Vec<u64>)>;

/// The 2,072 tensors of the draft: BF16 matrices and MXFP4 experts.
fn draft_tensors() -> Tensors {
    let mut out = Tensors::new();
    let mut add = |name: &str, dtype, shape: &[u64]| out.insert(name.to_string(), (dtype, shape.to_vec()));
    for norm in ["mtp_norm", "mtp_norm_e", "mtp_norm_h", "mtp_layers.0.attention_norm", "mtp_layers.0.ffn_norm"] {
        add(&format!("{norm}.weight"), "BF16", &[WIDTH]);
    }
    add("mtp_linear.weight", "BF16", &[WIDTH, 2 * WIDTH]);
    for (name, shape) in [
        ("attention.indexer.k_norm.bias", &[128][..]),
        ("attention.indexer.k_norm.weight", &[128]),
        ("attention.indexer.q_input_norm.bias", &[WIDTH]),
        ("attention.indexer.q_input_norm.weight", &[WIDTH]),
        ("attention.indexer.weights_proj.weight", &[8, WIDTH]),
        ("attention.indexer.wk.weight", &[128, WIDTH]),
        ("attention.indexer.wq_b.weight", &[1024, WIDTH]),
        ("attention.wk.weight", &[256, WIDTH]),
        ("attention.wo.weight", &[WIDTH, 8192]),
        ("attention.wq.weight", &[8192, WIDTH]),
        ("attention.wv.weight", &[256, WIDTH]),
        ("gate.weight", &[512, WIDTH]),
        ("routed_expert_down_proj.weight", &[1536, WIDTH]),
        ("routed_expert_norm.weight", &[1536]),
        ("routed_expert_up_proj.weight", &[WIDTH, 1536]),
        ("shared_experts.w1.weight", &[7168, WIDTH]),
        ("shared_experts.w2.weight", &[WIDTH, 7168]),
    ] {
        add(&format!("mtp_layers.0.{name}"), "BF16", shape);
    }
    add("mtp_layers.0.router_biases", "F32", &[512]);
    for expert in 0..512 {
        for (matrix, rows, cols) in [("w1", 7168, 1536), ("w2", 1536, 7168)] {
            let name = format!("mtp_layers.0.experts.{expert}.{matrix}.weight");
            add(&name, "U8", &[rows, cols / 2]);
            add(&format!("{name}_scale"), "U8", &[rows, cols / 32]);
        }
    }
    out
}

/// The 276 tensors of the Pixtral tower. Only the adapter has the width of the text model.
fn tower_tensors() -> Tensors {
    let mut out = Tensors::new();
    let mut add = |name: &str, shape: &[u64]| out.insert(format!("{name}.weight"), ("BF16", shape.to_vec()));
    add("patch_merger.merging_layer", &[2048, 8192]);
    add("pre_mm_projector_norm", &[2048]);
    add("vision_encoder.ln_pre", &[2048]);
    add("vision_encoder.patch_conv", &[2048, 3, 14, 14]);
    add("vision_language_adapter.w_in", &[WIDTH, 2048]);
    add("vision_language_adapter.w_out", &[WIDTH, WIDTH]);
    for layer in 0..30 {
        let layer = format!("vision_encoder.transformer.layers.{layer}");
        for name in ["wk", "wo", "wq", "wv"] {
            add(&format!("{layer}.attention.{name}"), &[2048, 2048]);
        }
        for (name, shape) in [("w1", [6144, 2048]), ("w2", [2048, 6144]), ("w3", [6144, 2048])] {
            add(&format!("{layer}.feed_forward.{name}"), &shape);
        }
        add(&format!("{layer}.attention_norm"), &[2048]);
        add(&format!("{layer}.ffn_norm"), &[2048]);
    }
    out
}

/// The payload bytes of a sidecar that has exactly the EXPECTED tensors and all their data.
fn sidecar_bytes(path: &Path, flag: &str, expected: &Tensors) -> Result<u64, String> {
    let fault = |why: &str| format!("NemoChonk Flash {flag} {}: {why}", path.display());
    let payload = shard_payload(path).map_err(|why| fault(&why))?;
    let (_, header) = read_safetensors_header(path).ok_or_else(|| fault("invalid safetensors header"))?;
    let header = header.as_dict().ok_or_else(|| fault("invalid safetensors header"))?;
    let mut ranges = Vec::with_capacity(expected.len());
    for (name, (dtype, shape)) in expected {
        let tensor = header.get(name).ok_or_else(|| fault(&format!("missing tensor {name}")))?;
        let dims = tensor.get("shape").and_then(Value::as_list);
        let same = dims.is_some_and(|dims| {
            dims.len() == shape.len()
                && dims.iter().zip(shape).all(|(d, s)| matches!(d, Value::Int(d) if *d == *s as i64))
        });
        if !same || tensor.get("dtype").and_then(Value::as_str) != Some(dtype) {
            return Err(fault(&format!("{name} is not {dtype} {shape:?}")));
        }
        let width = match *dtype {
            "U8" => 1,
            "BF16" => 2,
            _ => 4,
        };
        let size = shape.iter().product::<u64>() * width;
        match tensor.get("data_offsets").and_then(Value::as_list) {
            Some([Value::Int(start), Value::Int(end)])
                if *start >= 0 && end.checked_sub(*start) == Some(size as i64) =>
            {
                ranges.push((*start as u64, *end as u64));
            }
            _ => return Err(fault(&format!("invalid data_offsets for {name}"))),
        }
    }
    ranges.sort_unstable();
    let mut bytes = 0;
    for (start, end) in ranges {
        if start != bytes {
            return Err(fault("overlap or gap in data_offsets"));
        }
        bytes = end;
    }
    if header.keys().filter(|name| *name != "__metadata__").count() != expected.len() {
        return Err(fault("the file has unexpected tensors"));
    }
    if payload != bytes {
        return Err(fault(&format!("incomplete file ({payload} of {bytes} payload bytes)")));
    }
    Ok(bytes)
}

/// The bytes after the header of one safetensors file.
fn shard_payload(path: &Path) -> Result<u64, String> {
    let (mut file, len) = open_regular_file(path).map_err(|e| e.to_string())?;
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix).map_err(|_| "truncated file")?;
    let header = u64::from_le_bytes(prefix);
    len.checked_sub(8).and_then(|rest| rest.checked_sub(header)).ok_or_else(|| "truncated file".into())
}

/// The shards that the index names.
struct Trunk {
    /// Without the draft and tower files.
    bytes: u64,
    /// The index has the draft tensors.
    bundled_draft: bool,
}

fn read_trunk(root: &Path) -> Result<Trunk, String> {
    let fault = |why: &str| format!("NemoChonk Flash model.safetensors.index.json: {why}");
    let raw = read_bounded_file(&root.join("model.safetensors.index.json"), MAX_INDEX_BYTES)
        .map_err(|e| fault(&e.to_string()))?;
    let raw = std::str::from_utf8(&raw).map_err(|_| fault("invalid UTF-8"))?;
    let index = pyjson::loads_with_limits(raw, LoadOptions::default(), WEIGHT_INDEX_JSON_LIMITS)
        .map_err(|e| fault(&e.to_string()))?;
    let map = index.get("weight_map").and_then(Value::as_dict).ok_or_else(|| fault("no weight_map"))?;
    if !["tok_embeddings.weight", "model.language_model.embed_tokens.weight"].iter().any(|k| map.contains_key(*k)) {
        return Err(fault("no token embedding"));
    }
    let mut shards = BTreeSet::new();
    for (tensor, shard) in map.iter() {
        let shard = shard.as_str().ok_or_else(|| fault("invalid shard name"))?;
        let plain = !shard.contains(['/', '\\']) && shard.ends_with(".safetensors");
        if !plain || tensor.starts_with("mtp_") != (shard == DRAFT_FILE) {
            return Err(fault(&format!("{tensor} is in the unexpected file {shard:?}")));
        }
        shards.insert(shard);
    }
    let (mut bytes, mut total) = (0u64, 0u64);
    for &shard in &shards {
        let payload = shard_payload(&root.join(shard)).map_err(|why| format!("NemoChonk Flash {shard}: {why}"))?;
        total = total
            .checked_add(payload)
            .filter(|sum| *sum <= MAX_PAYLOAD)
            .ok_or_else(|| fault("the shards are too large"))?;
        if shard != DRAFT_FILE && shard != TOWER_FILE {
            bytes += payload;
        }
    }
    // Both packs give the exact sum. A difference shows a partial download.
    match index.get("metadata").and_then(|m| m.get("total_size")) {
        Some(Value::Int(want)) if *want != total as i64 => {
            Err(fault(&format!("the shards have {total} payload bytes, not {want}")))
        }
        _ => Ok(Trunk { bytes, bundled_draft: shards.contains(DRAFT_FILE) }),
    }
}

pub fn has_draft(root: &Path) -> bool {
    super::is_flash(root) && root.join(DRAFT_FILE).is_file()
}

pub fn has_tower(root: &Path) -> bool {
    root.join(TOWER_FILE).is_file()
}

/// Check the pack without its weight data. The tokenizer loader checks tekken.json.
pub fn check_snapshot(root: &Path) -> Result<(), String> {
    Pack::read(root, None, true)?;
    if has_tower(root) {
        sidecar_bytes(&root.join(TOWER_FILE), "--vision-tower", &tower_tensors())?;
    }
    Ok(())
}

/// The bytes of one start, before the layout is known.
#[derive(Clone, Debug, Default)]
struct Pack {
    trunk: u64,
    draft: u64,
    /// The draft file when the engine must get its path.
    mtp: Option<String>,
    tower: Option<(String, u64)>,
}

impl Pack {
    fn read(root: &Path, mtp: Option<PathBuf>, wants_draft: bool) -> Result<Self, String> {
        crucible_chat::nemochonk::check_flash_config(root)?;
        let trunk = read_trunk(root)?;
        let local = root.join(DRAFT_FILE);
        let external = mtp.or_else(|| (!trunk.bundled_draft && local.is_file()).then(|| local.clone()));
        let mut pack = Pack { trunk: trunk.bytes, ..Pack::default() };
        if wants_draft && (external.is_some() || trunk.bundled_draft) {
            pack.draft = sidecar_bytes(external.as_ref().unwrap_or(&local), "--mtp", &draft_tensors())?;
            pack.mtp = external.map(|path| path.to_string_lossy().into_owned());
        }
        Ok(pack)
    }

    fn page_bytes(&self) -> u64 {
        let draft = if self.draft > 0 { DRAFT_KV_ROW } else { 0 };
        PAGE_TOKENS * (TARGET_KV_ROW + draft + BUDGET_BYTES_PER_TOKEN)
    }

    fn price(&self, plan: Plan, fixed: &Fixed) -> UmaBudget {
        let Plan { ctx, cache_mib, streams, vision } = plan;
        let (ctx, n) = (ctx as u64, streams as u64);
        let segments = ctx.div_ceil(PAGE_TOKENS * PAGES_PER_SEGMENT).max(fixed.min_segments);
        // Each slot has its state banks, one overflow page, and the suffix index of prompt lookup.
        let slot = BANKS_PER_SLOT * GDP_BANK + self.page_bytes() + 64 * ctx + MIB;
        let resume = if n > 1 && (fixed.resume)(cache_mib) { 32 * MIB } else { 0 };
        let (tower, tower_workspace) =
            self.tower.as_ref().filter(|_| vision).map_or((0, 0), |(_, bytes)| (*bytes, VISION_WORKSPACE));
        UmaBudget {
            weights: self.trunk + self.draft + tower,
            state_and_scratch: WORKSPACE + tower_workspace + SHARED + VERIFICATION + n * (slot + resume),
            kv: segments * PAGES_PER_SEGMENT * self.page_bytes(),
            kv_label: "shared KV pool",
            cache: checkpoint_peak(cache_mib as u64 * MIB, GDP_BANK),
            reserve: fixed.reserve_mib as u64 * MIB,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    ctx: i64,
    cache_mib: i64,
    streams: i64,
    vision: bool,
}

/// The terms that the search does not change.
struct Fixed<'a> {
    reserve_mib: i64,
    min_segments: u64,
    resume: &'a dyn Fn(i64) -> bool,
}

/// The candidates of the search. An explicit option has one candidate, so it fits or the start fails.
struct Search {
    contexts: Vec<i64>,
    caches: Vec<i64>,
    streams: Vec<i64>,
    vision: Vec<bool>,
}

impl Search {
    fn new(args: &Args, host: &HostMemory, vision: Vec<bool>) -> Self {
        let streams: &[i64] = if host.class == MemoryClass::Full128G { &[4, 2, 1] } else { &[1] };
        let one_or = |key: &str, all: &[i64]| args.int(key).map_or_else(|| all.to_vec(), |value| vec![value]);
        Search {
            contexts: one_or("ctx", &CONTEXTS),
            caches: one_or("conversation_cache_mib", &[DEFAULT_CACHE_MIB, SMALL_CACHE_MIB]),
            streams: one_or("streams", streams),
            vision,
        }
    }

    /// The first plan that fits. Vision has priority, then the context, the cache and the streams.
    fn first_fit(&self, pack: &Pack, fixed: &Fixed, available: u64) -> Result<(Plan, UmaBudget), String> {
        let mut refusal = String::new();
        for &vision in &self.vision {
            for &ctx in &self.contexts {
                for &cache_mib in &self.caches {
                    for &streams in &self.streams {
                        let plan = Plan { ctx, cache_mib, streams, vision };
                        let need = pack.price(plan, fixed);
                        if need.total() <= available {
                            return Ok((plan, need));
                        }
                        let layout = format!("NemoChonk Flash UMA memory fit refused: --ctx {ctx}");
                        refusal = need.refusal(&layout, available);
                    }
                }
            }
        }
        Err(refusal)
    }
}

fn check_flash_options(args: &Args) -> Result<(), String> {
    if !args.get("lora").is_none() || !args.get("lora_scale").is_none() {
        return Err("NemoChonk Flash does not support --lora or --lora-scale".into());
    }
    for key in ["ablate", "ablate_mode", "dflash", "draft_overlay", "draft_overlay_sha256", "trunk"] {
        if args.str(key).is_some() {
            return Err(format!("--{} is for NemoChonk Nano, not Flash", key.replace('_', "-")));
        }
    }
    if args.flag("dflash_tree") {
        return Err("--dflash-tree is for NemoChonk Nano, not Flash".into());
    }
    if args.str("mtp").is_some() && args.int("mtp_window") == Some(0) {
        return Err("--mtp cannot be combined with --mtp-window 0".into());
    }
    if args.str("vision_tower").is_some() && VisionMode::from_args(args) == VisionMode::Off {
        return Err("--vision-tower cannot be combined with --no-vision".into());
    }
    if args.int("ctx").is_some_and(|ctx| !(1..=MAX_CONTEXT).contains(&ctx)) {
        return Err(format!("NemoChonk needs --ctx in 1..={MAX_CONTEXT}."));
    }
    let max_cache = super::super::run::MAX_CONVERSATION_CACHE_MIB;
    if args.int("conversation_cache_mib").is_some_and(|mib| !(0..=max_cache).contains(&mib)) {
        return Err("--conversation-cache-mib must be in [0,131072] MiB".into());
    }
    Ok(())
}

/// The tower to load and whether the start needs it.
fn find_tower(root: &Path, args: &Args) -> Result<(Option<PathBuf>, VisionMode), String> {
    let explicit = args.str("vision_tower").map(PathBuf::from);
    let mode = if explicit.is_some() { VisionMode::On } else { super::resolve_vision_mode(args) };
    if mode == VisionMode::Off {
        return Ok((None, mode));
    }
    let tower = explicit.or_else(|| has_tower(root).then(|| root.join(TOWER_FILE)));
    if tower.is_none() && mode == VisionMode::On {
        return Err(format!("--vision: {NEMOCHONK_FLASH_TOWER_MISSING}"));
    }
    Ok((tower, mode))
}

pub(super) fn preflight(root: &Path, args: &Args, host: &HostMemory) -> Result<Layout, String> {
    check_flash_options(args)?;
    let reserve = super::resolve_reserve(args, DEFAULT_RESERVE_MIB)?;
    let (_, _, min_segments) = args.kv_pool_controls()?;
    let (tower, mode) = find_tower(root, args)?;
    let mut pack = Pack::read(root, args.str("mtp").map(PathBuf::from), args.int("mtp_window") != Some(0))?;
    if let Some(path) = tower {
        let bytes = sidecar_bytes(&path, "--vision-tower", &tower_tensors())?;
        pack.tower = Some((path.to_string_lossy().into_owned(), bytes));
    }
    let vision = match (&pack.tower, mode) {
        (None, _) => vec![false],
        (Some(_), VisionMode::Auto) => vec![true, false],
        (Some(_), _) => vec![true],
    };
    let available = super::available_bytes(host)?;
    let resume = |cache_mib| super::resolve_resume(args, cache_mib);
    let fixed = Fixed { reserve_mib: reserve, min_segments, resume: &resume };
    let (plan, need) = Search::new(args, host, vision).first_fit(&pack, &fixed, available)?;
    Ok(Layout {
        ctx: plan.ctx,
        streams: plan.streams,
        reserve,
        device: need.device(),
        vision: plan.vision,
        vision_degraded: pack.tower.is_some() && !plan.vision,
        cache: plan.cache_mib,
        flash: Some(Sidecars {
            has_draft: pack.draft > 0,
            mtp: pack.mtp,
            vision_tower: pack.tower.filter(|_| plan.vision).map(|(path, _)| path),
        }),
    })
}

#[cfg(test)]
pub(in crate::cli) mod tests;

//! Hy4.1 shares a model type and chat format with Hy4, but not its checkpoint or plugin.
use super::json::{config_of_type, read_json};
use crate::cli::hf_hub;
use crate::cli::memory_fit::hy4flash::{
    Arena, BF16_DRAFT, DEFAULT_PPS, EXL3_DRAFT, HONKWARE, MAX_CTX, MAX_PREFILL, MAX_SLOTS, VISION, XYLOLABS,
};
use crate::cli::mtp_fetch::read_safetensors_header;
use crate::cli::options::Args;
use crucible_chat::{Dict, Value};
use std::collections::HashSet;
use std::path::Path;

const ARCH: &str = "HYV4FlashForConditionalGeneration";
const INDEX: &str = "model.safetensors.index.json";
const DRAFT: &str = "model.dfly_layers.";
const EXL3_FUSE: &str = "model.dfly_layers.mtp_fusion.eh_proj.trellis";
const BF16_FUSE: &str = "model.dfly_layers.mtp_fusion.eh_proj.weight";

pub(in crate::cli) fn hy4flash_schema(cfg: &Dict) -> bool {
    cfg.get("model_type").and_then(Value::as_str) == Some(super::HY4_MODEL_TYPE)
        && matches!(cfg.get("architectures").and_then(Value::as_list), Some([v]) if v.as_str() == Some(ARCH))
        && matches!(cfg.get("text_config"), Some(Value::Dict(_)))
        && matches!(cfg.get("vision_config"), Some(Value::Dict(_)))
        && cfg.keys().any(|k| k.starts_with("dfly_"))
}

pub(in crate::cli) fn is_hy4flash(dir: &Path) -> bool {
    matches!(read_json(&dir.join("config.json")), Ok(Value::Dict(cfg)) if hy4flash_schema(&cfg)) && !super::is_k4mc(dir)
}

pub(in crate::cli) struct Hy4FlashConfig {
    pub max_positions: i64,
    head_k: u64,
    text: u64,
}

fn check_geometry(cfg: &Dict, fields: &[(&str, i64)]) -> Result<(), String> {
    for &(key, expected) in fields {
        if !matches!(cfg.get(key), Some(Value::Int(n)) if *n == expected) {
            return Err(format!("Hy4.1-flash requires {key} = {expected}"));
        }
    }
    Ok(())
}

pub(in crate::cli) fn hy4flash_config(dir: &Path) -> Result<Hy4FlashConfig, String> {
    let cfg = config_of_type(dir, &[super::HY4_MODEL_TYPE], "a Hy4.1-flash")?;
    if !hy4flash_schema(&cfg) || super::is_k4mc(dir) {
        return Err("Expected a Hy4.1-flash checkpoint".into());
    }
    let text = cfg["text_config"].as_dict().ok_or("Invalid text_config")?;
    let vision = cfg["vision_config"].as_dict().ok_or("Invalid vision_config")?;
    check_geometry(
        text,
        &[
            ("hidden_size", 3072),
            ("num_hidden_layers", 42),
            ("vocab_size", 120832),
            ("max_position_embeddings", MAX_CTX as i64),
            ("kv_lora_rank", 512),
        ],
    )?;
    check_geometry(vision, &[("hidden_size", 1152), ("num_hidden_layers", 27), ("patch_size", 16)])?;
    check_geometry(&cfg, &[("dfly_block_size", 8), ("dfly_num_hidden_layers", 5), ("image_token_id", 120120)])?;
    let q = cfg
        .get("quantization_config")
        .and_then(Value::as_dict)
        .filter(|q| {
            q.get("quant_method").and_then(Value::as_str) == Some("exl3")
                && q.get("codebook").and_then(Value::as_str) == Some("mul1")
        })
        .ok_or("Hy4.1-flash requires an EXL3 mul1 checkpoint")?;
    let head_k = match q.get("head_bits") {
        Some(Value::Int(k @ 3..=8)) => *k as u64,
        Some(Value::Float(k)) if (3.0..=8.0).contains(k) && k.fract() == 0.0 => *k as u64,
        _ => return Err("Hy4.1-flash requires head_bits in 3..8".into()),
    };
    // Only a config-only estimate uses the published pack sizes. The loader checks each projection.
    let text = if matches!(q.get("bits"), Some(Value::Float(4.07))) { XYLOLABS } else { HONKWARE };
    Ok(Hy4FlashConfig { max_positions: MAX_CTX as i64, head_k, text })
}

pub(in crate::cli) fn hy4flash_has_draft(dir: &Path) -> bool {
    dir.join("mtp.safetensors").is_file()
        || read_json(&dir.join(INDEX)).is_ok_and(|v| {
            v.get("weight_map").and_then(Value::as_dict).is_some_and(|m| m.keys().any(|k| k.starts_with(DRAFT)))
        })
}

pub(in crate::cli) fn hy4flash_vision(dir: &Path) -> bool {
    if hy4flash_config(dir).is_err() {
        return false;
    }
    let index = dir.join(INDEX);
    !index.exists()
        || read_json(&index).is_ok_and(|v| {
            v.get("weight_map").and_then(Value::as_dict).is_some_and(|m| m.keys().any(|k| k.starts_with("vit.")))
        })
}

fn nonempty(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file() && m.len() != 0)
}

pub(in crate::cli) fn hy4flash_engram(dir: &Path, external: Option<&str>) -> Result<(), String> {
    if let Some(root) = external {
        for shard in [102, 72, 40, 1] {
            let name = format!("model-{shard:05}-of-00132.safetensors");
            if !nonempty(&Path::new(root).join(&name)) {
                return Err(format!("--engram-dir requires the BF16 shard {name}"));
            }
        }
    } else if dir.join("external_engram.json").symlink_metadata().is_ok() {
        let keys =
            [1, 11, 21, 31].map(|i| format!("model.layers.{i}.engram_layer.multi_head_embedding.embedding.weight"));
        if hf_hub::check_external_engram_manifest(dir, &HashSet::from(keys))? != 4 {
            return Err("Hy4.1-flash requires four distinct shards in external_engram.json".into());
        }
    } else if !nonempty(&dir.join("ngram_embedding.safetensors")) {
        return Err("Hy4.1-flash requires ngram_embedding.safetensors, external_engram.json or --engram-dir DIR".into());
    }
    Ok(())
}

#[derive(Default)]
struct Payload {
    text: u64,
    vision: u64,
    draft: u64,
}

impl Payload {
    // File lengths include the safetensors header. Count only tensor ranges, as ValidateWeights does.
    fn add_shard(&mut self, path: &Path, draft_only: bool) -> Result<(), String> {
        let bad = || format!("Invalid Hy4.1 safetensors shard: {}", path.display());
        if !nonempty(path) {
            return Err(bad());
        }
        let (len, header) = read_safetensors_header(path).ok_or_else(bad)?;
        let map = header.as_dict().ok_or_else(bad)?;
        let dense = map.contains_key(BF16_FUSE);
        if draft_only && !dense && !map.contains_key(EXL3_FUSE) {
            return Err("--mtp requires a DFly2-LC EXL3 or BF16 shard".into());
        }
        let size = path.metadata().map_err(|_| bad())?.len().checked_sub(8 + len).ok_or_else(bad)?;
        for (key, tensor) in map {
            if key == "__metadata__" {
                continue;
            }
            let Some([Value::Int(begin), Value::Int(end)]) = tensor.get("data_offsets").and_then(Value::as_list) else {
                return Err(bad());
            };
            if *begin < 0 || begin >= end || *end as u64 > size {
                return Err(bad());
            }
            let bytes = if key.starts_with(DRAFT) {
                &mut self.draft
            } else if draft_only {
                return Err(bad());
            } else if key.starts_with("vit.") {
                &mut self.vision
            } else {
                &mut self.text
            };
            *bytes = bytes.checked_add((end - begin) as u64).ok_or_else(bad)?;
        }
        if draft_only && dense && self.draft != BF16_DRAFT {
            return Err("Expected the full official BF16 DFly2-LC payload".into());
        }
        Ok(())
    }
}

fn pack_payload(dir: &Path, config: &Hy4FlashConfig) -> Result<Payload, String> {
    let default = Payload { text: config.text, vision: VISION, draft: 0 };
    if !dir.join(INDEX).exists() {
        return Ok(default);
    }
    let index = read_json(&dir.join(INDEX)).map_err(|_| "Invalid Hy4.1 weight index")?;
    let map = index.get("weight_map").and_then(Value::as_dict).ok_or("Missing Hy4.1 weight_map")?;
    let total = index.get("metadata").and_then(|m| m.get("total_size"));
    // Known payloads include the vision tower, and only Honkware indexes a draft.
    if matches!(total, Some(Value::Int(n)) if *n as u64 == XYLOLABS + VISION) {
        return Ok(Payload { text: XYLOLABS, ..default });
    }
    if matches!(total, Some(Value::Int(n)) if *n as u64 == HONKWARE + VISION + EXL3_DRAFT) {
        return Ok(Payload { text: HONKWARE, draft: EXL3_DRAFT, ..default });
    }
    if map.is_empty() {
        return Ok(default);
    }
    let mut payload = Payload::default();
    let mut seen = HashSet::new();
    for value in map.values() {
        let shard = value
            .as_str()
            .filter(|s| s.ends_with(".safetensors") && !s.contains('/') && !s.starts_with('.'))
            .ok_or("Invalid Hy4.1 shard name")?;
        if seen.insert(shard) {
            payload.add_shard(&dir.join(shard), false)?;
        }
    }
    Ok(payload)
}

pub(in crate::cli) fn hy4flash_weights(dir: &Path, window: i64, mtp: Option<&str>) -> Result<Arena, String> {
    let cfg = hy4flash_config(dir)?;
    let Payload { text, vision, mut draft } = pack_payload(dir, &cfg)?;
    let local = dir.join("mtp.safetensors");
    if window == 0 {
        draft = 0;
    } else if mtp.is_some() || (draft == 0 && local.is_file()) {
        let mut external = Payload::default();
        external.add_shard(mtp.map(Path::new).unwrap_or(&local), true).map_err(|e| format!("--mtp: {e}"))?;
        draft = external.draft;
    }
    Ok(Arena { text, vision, draft, head_k: cfg.head_k, ..Arena::default() })
}

pub(in crate::cli) fn hy4flash_window(dir: &Path, args: &Args) -> i64 {
    args.int("mtp_window").unwrap_or_else(
        || {
            if args.str("mtp").is_some() || hy4flash_has_draft(dir) {
                4096
            } else {
                0
            }
        },
    )
}

pub(in crate::cli) fn hy4flash_arena(dir: &Path, args: &Args, window: i64) -> Result<Arena, String> {
    let mtp = args.str("mtp");
    if mtp.is_some() && window == 0 {
        return Err("--mtp conflicts with --mtp-window 0".into());
    }
    hy4flash_engram(dir, args.str("engram_dir").as_deref())?;
    let mut arena = hy4flash_weights(dir, window, mtp.as_deref())?;
    if window != 0 && arena.draft == 0 {
        return Err("Hy4.1-flash needs --mtp FILE or mtp.safetensors. Set --mtp-window 0 to disable DFly2-LC.".into());
    }
    let streams = args.int("streams");
    arena.slots = streams.unwrap_or(1) as u64;
    arena.context = args.int("ctx").unwrap_or(MAX_CTX as i64) as u64;
    if !(1..=MAX_SLOTS).contains(&arena.slots) || !(1..=MAX_CTX).contains(&arena.context) {
        return Err("Hy4.1-flash requires --streams 1..16 and --ctx 1..1048576".into());
    }
    if args.int("short_streams").unwrap_or(0) != 0 || args.int("short_ctx").unwrap_or(0) != 0 {
        return Err("Hy4.1-flash uses equal slot contexts. Remove --short-streams and --short-ctx.".into());
    }
    arena.prefill = args.int("prefill").filter(|&n| n != 0).unwrap_or(MAX_PREFILL as i64) as u64;
    if !(1..=MAX_PREFILL).contains(&arena.prefill) {
        return Err("Hy4.1-flash requires --prefill 0..4096".into());
    }
    arena.pps = args.int("kv_pages_per_segment").unwrap_or(DEFAULT_PPS as i64) as u64;
    if !arena.pps.is_power_of_two() || arena.pps > 1024 {
        return Err("--kv-pages-per-segment must be a power of two from 1 to 1024".into());
    }
    arena.min_segments = args.kv_pool_controls()?.2;
    // Without --streams, the UMA planner derives the slot count and checks the final pool size.
    let pool_slots = if streams.is_some() { arena.slots } else { MAX_SLOTS };
    arena.pooled = match args.int("kv_pool_tokens") {
        Some(n) if n > 0 && n as u64 <= pool_slots * arena.context => n as u64,
        Some(_) => return Err("--kv-pool-tokens must be positive and at most streams × context".into()),
        None if args.str("state_dir").is_some()
            && args.int("state_disk_write_gib_per_day") != Some(0)
            && arena.slots * arena.context > MAX_CTX =>
        {
            MAX_CTX
        }
        None => 0,
    };
    arena.compact = matches!(args.str("kv_tier").as_deref(), Some("fp8" | "q8"));
    arena.compact_index = arena.compact;
    Ok(arena)
}

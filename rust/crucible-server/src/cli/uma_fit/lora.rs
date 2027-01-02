//! Startup bounds for engine/layers/peft_lora.h. Only the engine reads tensor data,
//! checks finiteness, skips zero pairs and computes the canonical digest.
use crate::cli::family::{FamilyId, LoraFormat};
use crate::cli::mtp_fetch::{open_regular_file, read_bounded_utf8};
use crate::sched::batch::PACKED_ROWS;
use crucible_chat::{pyjson, Dict, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

const CONFIG: &str = "adapter_config.json";
const WEIGHTS: &str = "adapter_model.safetensors";
const MAX_CONFIG: u64 = 1 << 20;
const MAX_HEADER: u64 = 16 << 20;
const MAX_WEIGHTS: u64 = 512 << 20;
const MAX_PATH: usize = 4096;
const PACKED: u64 = PACKED_ROWS as u64;

pub(in crate::cli) fn validate_path(raw: &str) -> Result<(), &'static str> {
    if raw.is_empty() {
        return Err("--lora requires a directory path");
    }
    if raw.len() > MAX_PATH || raw.chars().any(char::is_control) || raw.split('/').any(|c| c == "..") {
        return Err("--lora must be a valid directory path without '..' traversal components");
    }
    Ok(())
}

pub(in crate::cli) fn inspect(dir: &Path, family: FamilyId, scale: f32) -> Result<LoraFit, String> {
    debug_assert!(family.caps().lora_format.is_some());
    validate_path(&dir.to_string_lossy())?;
    // A partial root or dangling symlink takes precedence over a nested adapter, as in LoadPeftLora.
    let absent = |file| dir.join(file).symlink_metadata().is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
    let root = if absent(CONFIG) && absent(WEIGHTS) { dir.join("peft") } else { dir.to_owned() };
    let config = read_bounded_utf8(&root.join(CONFIG), MAX_CONFIG)
        .map_err(|_| "--lora requires a readable adapter_config.json of at most 1 MiB")?;
    let (file, size) = open_regular_file(&root.join(WEIGHTS))
        .map_err(|_| "--lora requires a readable adapter_model.safetensors file")?;
    from_reader(&config, file, size, family, scale).map_err(|e| format!("--lora: {e}"))
}

fn object(text: &str) -> Option<Dict> {
    let options =
        pyjson::LoadOptions { duplicates: pyjson::Duplicates::Refuse, finite_only: true, replace_surrogates: false };
    let limits = pyjson::LoadLimits::bounded(100_000, 32 << 20);
    match pyjson::loads_with_limits(text, options, limits).ok()? {
        Value::Dict(d) => Some(d),
        _ => None,
    }
}

struct Config {
    rank: u64,
    alpha: f64,
    rslora: bool,
    targets: BTreeSet<String>,
    ranks: BTreeMap<String, u64>,
    alphas: BTreeMap<String, f64>,
    layers: BTreeSet<i64>,
}

fn supported_option(key: &str, v: &Value) -> bool {
    if v.is_null() {
        return true;
    }
    match key {
        "bias" => v.as_str() == Some("none"),
        "use_rslora" => matches!(v, Value::Bool(_)),
        "fan_in_fan_out" | "use_dora" | "dora" | "use_qalora" | "lora_bias" | "use_alora" => {
            matches!(v, Value::Bool(false))
        }
        "loftq_config" | "eva_config" | "corda_config" | "megatron_config" | "arrow_config" | "bdlora_config" => {
            v.as_dict().is_some_and(Dict::is_empty)
        }
        "modules_to_save" | "target_parameters" | "layer_replication" | "alora_invocation_tokens" => {
            v.as_list().is_some_and(<[Value]>::is_empty)
        }
        "trainable_token_indices" => matches!(v, Value::List(_) | Value::Dict(_)) && !v.truthy(),
        "base_model_name_or_path" => v.as_str().is_none_or(|s| s.len() <= MAX_PATH),
        _ => true,
    }
}

fn one_or_many(v: &Value) -> &[Value] {
    v.as_list().unwrap_or_else(|| std::slice::from_ref(v))
}

fn parse_rank(value: &Value) -> Result<u64, &'static str> {
    match value {
        Value::Int(n @ 1..=256) => Ok(*n as u64),
        _ => Err("adapter rank must be an integer from 1 to 256"),
    }
}

fn parse_alpha(value: &Value) -> Result<f64, &'static str> {
    let n = match value {
        Value::Float(x) => *x,
        Value::Int(n) => *n as f64,
        _ => return Err("invalid LoRA alpha"),
    };
    if !n.is_finite() || n <= 0.0 {
        return Err("LoRA alpha must be finite and positive");
    }
    Ok(n)
}

fn check_scale(alpha: f64, rank: u64, rslora: bool) -> Result<(), &'static str> {
    let r = rank as f64;
    let scale = alpha / if rslora { r.sqrt() } else { r };
    if !scale.is_finite() || scale > f32::MAX as f64 || scale as f32 <= 0.0 {
        return Err("LoRA scale must be finite and positive in FP32");
    }
    Ok(())
}

fn pattern<T>(
    value: Option<&Value>,
    geom: LoraFormat,
    parse: fn(&Value) -> Result<T, &'static str>,
) -> Result<BTreeMap<String, T>, &'static str> {
    let mut out = BTreeMap::new();
    let Some(value) = value.filter(|v| !v.is_null()) else { return Ok(out) };
    let entries = value.as_dict().ok_or("invalid LoRA pattern")?;
    if geom != LoraFormat::NemoChonkNano && !entries.is_empty() {
        return Err("rank_pattern and alpha_pattern require NemoChonk Nano");
    }
    if entries.len() > 1024 {
        return Err("too many LoRA pattern keys");
    }
    for (key, v) in entries {
        out.insert(literal_name(key)?, parse(v)?);
    }
    Ok(out)
}

fn literal_name(name: &str) -> Result<String, &'static str> {
    if name.len() > MAX_PATH
        || !name.split('.').all(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'))
    {
        return Err("expected a literal LoRA module name");
    }
    Ok(name.to_owned())
}

// The loader resolves whole path components below base_model.model and
// refuses ambiguous overrides, even when both entries specify the same value.
fn suffixes(path: &str) -> impl Iterator<Item = &str> {
    std::iter::once(path).chain(path.match_indices('.').map(|(n, _)| &path[n + 1..]))
}

fn resolve<T: Copy>(map: &BTreeMap<String, T>, path: &str, default: T) -> Result<T, &'static str> {
    let mut matches = suffixes(path).filter_map(|key| map.get(key));
    let value = matches.next().copied().unwrap_or(default);
    if matches.next().is_some() {
        return Err("multiple LoRA pattern keys match one module");
    }
    Ok(value)
}

fn parse_config(text: &str, geom: LoraFormat) -> Result<Config, &'static str> {
    let d = object(text).ok_or("invalid adapter_config.json")?;
    if d.get("peft_type").and_then(Value::as_str) != Some("LORA") {
        return Err("adapter_config.json must specify peft_type LORA");
    }
    let targets = d.get("target_modules").map(one_or_many).unwrap_or_default();
    if !(1..=1024).contains(&targets.len())
        || !targets.iter().all(|v| matches!(v, Value::Str(s) if (1..=MAX_PATH).contains(&s.len())))
    {
        return Err("invalid target_modules in adapter_config.json");
    }
    if d.iter().any(|(key, v)| key.len() > 128 || !supported_option(key, v)) {
        return Err("unsupported LoRA option in adapter_config.json");
    }
    let rank = parse_rank(d.get("r").ok_or("missing adapter rank")?)?;
    let alpha = parse_alpha(d.get("lora_alpha").ok_or("missing lora_alpha")?)?;
    let rslora = matches!(d.get("use_rslora"), Some(Value::Bool(true)));
    check_scale(alpha, rank, rslora)?;
    let ranks = pattern(d.get("rank_pattern"), geom, parse_rank)?;
    let alphas = pattern(d.get("alpha_pattern"), geom, parse_alpha)?;
    let mut names = BTreeSet::new();
    if geom == LoraFormat::NemoChonkNano {
        for target in targets {
            names.insert(literal_name(target.as_str().ok_or("invalid target_modules")?)?);
        }
    }
    let mut layers = BTreeSet::new();
    if let Some(v) = d.get("layers_to_transform").filter(|v| !v.is_null()) {
        let selected = one_or_many(v);
        if !(1..=4096).contains(&selected.len()) {
            return Err("invalid layers_to_transform count");
        }
        for layer in selected {
            let Value::Int(n @ 0..=2_147_483_647) = layer else { return Err("invalid layers_to_transform index") };
            layers.insert(*n);
        }
    }
    Ok(Config { rank, alpha, rslora, targets: names, ranks, alphas, layers })
}

// Inverse of BlockOfLayer. Each mixer starts a logical PEFT block, and the
// following sublayer belongs to it only when it is a dense or MoE FFN.
pub(super) fn nano_sublayer(block: i64, module: &str) -> Option<(usize, u8)> {
    const PATTERN: &[u8; 72] = b"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    let (mixer, _) =
        PATTERN.iter().enumerate().filter(|&(_, &c)| matches!(c, b'M' | b'*')).nth(block.try_into().ok()?)?;
    if !module.starts_with("ffn.") {
        return Some((mixer, PATTERN[mixer]));
    }
    let kind = *PATTERN.get(mixer + 1)?;
    matches!(kind, b'E' | b'-').then_some((mixer + 1, kind))
}

impl LoraFormat {
    fn nano_dims(layer: i64, module: &str) -> Option<(u64, u64)> {
        let (_, kind) = nano_sublayer(layer, module)?;
        Some(match (kind, module) {
            (b'*', "self_attn.q_proj") => (3072, 4096),
            (b'*', "self_attn.k_proj" | "self_attn.v_proj") => (3072, 256),
            (b'*', "self_attn.o_proj") => (4096, 3072),
            (b'M', "self_attn.o_proj") => (1536, 3072),
            (b'E', "ffn.shared_w1") => (3072, 4096),
            (b'E', "ffn.shared_w2") => (4096, 3072),
            (b'E', "ffn.routed_expert_down_proj") => (3072, 768),
            (b'E', "ffn.routed_expert_up_proj") => (768, 3072),
            (b'-', "ffn.w1") => (3072, 12288),
            (b'-', "ffn.w2") => (12288, 3072),
            _ => return None,
        })
    }

    fn dims(self, layer: i64, module: &str) -> Option<(u64, u64)> {
        // engine/model/flashnext/geometry.h
        let (layers, h, heads, experts) = match self {
            Self::Qwen4Moe => (40, 2048, 32, 256),
            Self::FlashNext => (48, 2560, 48, 512),
            Self::NemoChonkNano => return Self::nano_dims(layer, module),
        };
        if layer >= layers {
            return None;
        }
        let width = heads * 128;
        let qsa = layer % 4 == 3;
        Some(match module {
            "lm_head" if layer == -1 => (h, 248_320),
            "linear_attn.in_proj_qkv" if !qsa => (h, 4096 + width),
            "linear_attn.in_proj_z" if !qsa => (h, width),
            "linear_attn.in_proj_a" | "linear_attn.in_proj_b" if !qsa => (h, heads),
            "linear_attn.out_proj" if !qsa => (width, h),
            "self_attn.q_proj" if qsa => (h, 2 * width),
            "self_attn.k_proj" | "self_attn.v_proj" if qsa => (h, 512),
            "self_attn.o_proj" if qsa => (width, h),
            "mlp.gate" => (h, experts),
            "mlp.shared_expert.gate_proj" | "mlp.shared_expert.up_proj" => (h, h / 4),
            "mlp.shared_expert.down_proj" => (h / 4, h),
            _ => return None,
        })
    }
}

fn layer_key(name: &str) -> Option<(i64, &str)> {
    if name.len() > MAX_PATH {
        return None;
    }
    let stem = name.strip_prefix("base_model.model.").unwrap_or(name);
    let stem = stem.strip_prefix("model.").unwrap_or(stem);
    let stem = stem.strip_prefix("language_model.").unwrap_or(stem);
    let (index, module) = stem.strip_prefix("layers.")?.split_once('.')?;
    let layer = index.parse::<i64>().ok()?;
    (layer >= 0 && layer.to_string() == index).then_some((layer, module))
}

fn tensor_key<'a>(name: &'a str, cfg: &Config) -> Option<(i64, &'a str, bool, &'a str)> {
    if name.len() > MAX_PATH {
        return None;
    }
    let name = name.strip_suffix(".default.weight").or_else(|| name.strip_suffix(".weight"))?;
    let (name, side) = name.rsplit_once(".lora_")?;
    let a = match side {
        "A" => true,
        "B" => false,
        _ => return None,
    };
    let stem = name.strip_prefix("base_model.model.").unwrap_or(name);
    if matches!(stem, "lm_head" | "language_model.lm_head") {
        return Some((-1, "lm_head", a, stem));
    }
    let (layer, module) = layer_key(name)?;
    if !cfg.layers.is_empty() && !cfg.layers.contains(&layer) {
        return None;
    }
    Some((layer, module, a, stem))
}

fn pair(meta: &Value, key: &str) -> Option<(u64, u64)> {
    let [Value::Int(x), Value::Int(y)] = meta.get(key)?.as_list()? else { return None };
    Some(((*x).try_into().ok()?, (*y).try_into().ok()?))
}

/// The estimate treats every registered pair as active. The host copies and the device
/// upload coexist in UMA. Qwen4 and Flash-Next also retain FP32 A on the host.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::cli) struct LoraFit {
    rank: u64,
    weights: u64,
    rotation: u64,
    gdn_delta: u64,
    shared_scratch: u64,
}

impl LoraFit {
    pub(super) fn lora_estimate_bytes(self, native: bool, room: u64) -> u64 {
        let rows = room.max(PACKED);
        let mut bytes = self.weights + self.gdn_delta + rows * self.rank * 4;
        if !native {
            bytes += self.rotation;
            if self.shared_scratch != 0 {
                bytes += self.shared_scratch + rows * 4;
            }
        }
        bytes
    }

    pub(in crate::cli) fn nano_bytes(self) -> u64 {
        // One shared FP32 intermediate and the raw input buffer for fused decode.
        self.weights + 4 * self.rank * 16_384 + self.shared_scratch
    }

    fn charge(&mut self, geom: LoraFormat, module: &str, a: bool, elements: u64, bf16: bool) {
        let (hidden, heads) = match geom {
            LoraFormat::Qwen4Moe => (2048, 32),
            LoraFormat::FlashNext => (2560, 48),
            LoraFormat::NemoChonkNano => {
                // BF16 A and B coexist on host and device during upload.
                self.weights += elements * 4;
                if matches!(module, "ffn.w1" | "ffn.shared_w1") {
                    self.shared_scratch = 192 * 1024;
                }
                return;
            }
        };
        // F16 expands to FP32. BF16 keeps its packed copy on each side of the upload.
        self.weights += elements * if bf16 { 4 } else { 8 };
        if a && bf16 {
            self.weights += elements * 4;
        }
        if a && matches!(module, "linear_attn.out_proj" | "self_attn.o_proj" | "mlp.shared_expert.down_proj") {
            // LoadPeftLora can hold a rotated FP32 A while it replaces the device A.
            self.rotation += elements * if bf16 { 6 } else { 4 };
        }
        // Each workspace is shared across all layers and streams. The header alone
        // cannot prove that a shared expert will use the fast path.
        if module.starts_with("mlp.shared_expert.") {
            self.shared_scratch = PACKED * (2 * hidden + 3 * (hidden / 4)) * 4;
        }
        if matches!(module, "linear_attn.in_proj_a" | "linear_attn.in_proj_b") {
            self.gdn_delta = PACKED * 2 * heads * 4;
        }
    }
}

pub(super) fn from_reader(
    config: &str,
    mut file: impl Read,
    size: u64,
    family: FamilyId,
    scale: f32,
) -> Result<LoraFit, &'static str> {
    let geom = family.caps().lora_format.ok_or("unsupported LoRA family")?;
    let cfg = parse_config(config, geom)?;
    if !(8..=MAX_WEIGHTS).contains(&size) {
        return Err("invalid adapter_model.safetensors size (maximum 512 MiB)");
    }
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix).map_err(|_| "missing safetensors header length")?;
    let len = u64::from_le_bytes(prefix);
    if !(1..=MAX_HEADER.min(size - 8)).contains(&len) {
        return Err("invalid safetensors header length");
    }
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes).map_err(|_| "truncated safetensors header")?;
    let header = std::str::from_utf8(&bytes).ok().and_then(object).ok_or("invalid safetensors header")?;
    measure(&header, size - 8 - len, &cfg, geom, scale)
}

fn measure(header: &Dict, payload: u64, cfg: &Config, geom: LoraFormat, scale: f32) -> Result<LoraFit, &'static str> {
    let mut fit = LoraFit::default();
    let mut seen = BTreeSet::new();
    let mut paths = BTreeMap::new();
    let mut registered = BTreeSet::new();
    let mut spans = Vec::new();
    for (name, meta) in header {
        if name == "__metadata__" {
            continue;
        }
        let (layer, module, a, path) = tensor_key(name, cfg).ok_or("unsupported LoRA tensor name or layer")?;
        if !seen.insert((layer, module, a)) {
            return Err("duplicate LoRA tensor");
        }
        let (input, output) = geom.dims(layer, module).ok_or("unsupported LoRA target for this layer")?;
        let rank = if geom == LoraFormat::NemoChonkNano {
            if meta.get("dtype").and_then(Value::as_str) != Some("BF16") {
                return Err("NemoChonk LoRA tensors must be BF16");
            }
            if paths.insert((layer, module), path).is_some_and(|prior| prior != path) {
                return Err("LoRA pair uses inconsistent module paths");
            }
            if !suffixes(path).any(|name| cfg.targets.contains(name)) {
                return Err("LoRA tensor is not listed in target_modules");
            }
            registered.extend(suffixes(path));
            let rank = resolve(&cfg.ranks, path, cfg.rank)?;
            let alpha = resolve(&cfg.alphas, path, cfg.alpha)?;
            let r = rank as f64;
            let effective = f64::from(scale) * alpha / if cfg.rslora { r.sqrt() } else { r };
            if !(effective as f32).is_normal() || effective <= 0.0 {
                return Err("effective Nano LoRA scale outside the FP32 range");
            }
            rank
        } else {
            cfg.rank
        };
        fit.rank = fit.rank.max(rank);
        let dims = if a { (rank, input) } else { (output, rank) };
        if pair(meta, "shape") != Some(dims) {
            return Err("LoRA tensor shape does not match the model or rank");
        }
        let dtype = meta.get("dtype").and_then(Value::as_str);
        let width = match dtype {
            Some("BF16" | "F16") => 2,
            Some("F32") => 4,
            _ => return Err("LoRA tensor dtype must be BF16, F16 or F32"),
        };
        // Only the bounded rank and the compile-time model dimensions enter the product.
        let elements = dims.0 * dims.1;
        let (start, end) = pair(meta, "data_offsets").ok_or("invalid LoRA tensor offsets")?;
        if end > payload || end.checked_sub(start) != Some(elements * width) {
            return Err("LoRA tensor size or offsets do not match the payload");
        }
        spans.push((start, end));
        fit.charge(geom, module, a, elements, dtype == Some("BF16"));
    }
    if seen.is_empty() || seen.iter().any(|&(layer, module, a)| !seen.contains(&(layer, module, !a))) {
        return Err("expected complete LoRA A/B pairs");
    }
    if cfg.ranks.keys().chain(cfg.alphas.keys()).chain(&cfg.targets).any(|key| !registered.contains(key.as_str())) {
        return Err("LoRA pattern or target does not match a registered pair");
    }
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err("overlapping LoRA tensors");
    }
    if geom == LoraFormat::NemoChonkNano {
        let covered: u64 = spans.iter().map(|&(s, e)| e - s).sum();
        if covered != payload {
            return Err("adapter_model.safetensors has bytes that belong to no tensor");
        }
    }
    Ok(fit)
}

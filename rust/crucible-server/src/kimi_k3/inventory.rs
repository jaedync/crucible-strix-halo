//! The tensor names, shapes and storage that a pack must have, and a check of shard headers against them. The names
//! follow the Apache-2.0 loaders that `docs/THIRD_PARTY.md` credits.
use super::checked_bytes::{product, sum};
use super::config::Descriptor;
use super::geometry::{AttentionKind, Geometry, MlpKind};
use super::Error;
use std::borrow::Cow;
use std::collections::hash_map::{Entry, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorRole {
    Dense,
    Mxfp4Codes,
    Mxfp4Scales,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub role: TensorRole,
    pub shape: Vec<u64>,
    /// Equal content with another axis or a padded tail.
    pub other_shapes: Vec<Vec<u64>>,
}

/// Input values that share one exponent byte.
const MXFP4_GROUP: u64 = 32;
/// The packed codes and the scales of w1, w2 and w3.
const TENSORS_PER_EXPERT: u64 = 6;
/// More than eight times the count of K3. A geometry that is valid can ask for 412 billion, which would take hours.
const MAX_EXPERT_TENSORS: u64 = 1 << 22;

struct SpecWriter<F> {
    emit: F,
}

impl<F: FnMut(TensorSpec) -> Result<(), Error>> SpecWriter<F> {
    fn tensor(&mut self, name: String, role: TensorRole, shape: &[u64]) -> Result<(), Error> {
        (self.emit)(TensorSpec { name, role, shape: shape.to_vec(), other_shapes: Vec::new() })
    }

    fn dense(&mut self, at: &str, name: &str, shape: &[u64]) -> Result<(), Error> {
        self.tensor(format!("{at}{name}"), TensorRole::Dense, shape)
    }

    fn dense_or(&mut self, at: &str, name: &str, shape: &[u64], other_shapes: Vec<Vec<u64>>) -> Result<(), Error> {
        let name = format!("{at}{name}");
        (self.emit)(TensorSpec { name, role: TensorRole::Dense, shape: shape.to_vec(), other_shapes })
    }

    fn glu(&mut self, at: &str, input: u64, middle: u64) -> Result<(), Error> {
        self.dense(at, "gate_proj.weight", &[middle, input])?;
        self.dense(at, "up_proj.weight", &[middle, input])?;
        self.dense(at, "down_proj.weight", &[input, middle])
    }

    fn kda(&mut self, at: &str, g: &Geometry) -> Result<(), Error> {
        let [hidden, heads, d, taps] = [g.hidden, g.kda_heads, g.kda_head_dim, g.kda_conv_taps].map(u64::from);
        let width = heads * d;
        for name in ["q_proj.weight", "k_proj.weight", "v_proj.weight", "g_proj.weight"] {
            self.dense(at, name, &[width, hidden])?;
        }
        self.dense(at, "b_proj.weight", &[heads, hidden])?;
        self.dense(at, "f_a_proj.weight", &[d, hidden])?;
        self.dense(at, "f_b_proj.weight", &[width, d])?;
        self.dense(at, "o_proj.weight", &[hidden, width])?;
        for name in ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"] {
            self.dense_or(at, name, &[width, taps], vec![vec![width, 1, taps]])?;
        }
        // One value for each head. Some packs pad the row to the head dimension or keep the broadcast axes.
        let mut a_log_forms = vec![vec![1, 1, heads, 1]];
        if d > heads {
            a_log_forms.push(vec![d]);
        }
        self.dense_or(at, "A_log", &[heads], a_log_forms)?;
        self.dense(at, "dt_bias", &[width])?;
        self.dense(at, "o_norm.weight", &[d])
    }

    fn mla(&mut self, at: &str, g: &Geometry) -> Result<(), Error> {
        let [hidden, heads, v, q_rank, kv_rank] = [g.hidden, g.mla_heads, g.v_dim, g.q_rank, g.kv_rank].map(u64::from);
        let [nope, extra] = [g.qk_nope_dim, g.qk_extra_dim].map(u64::from);
        self.dense(at, "q_a_proj.weight", &[q_rank, hidden])?;
        self.dense(at, "q_a_layernorm.weight", &[q_rank])?;
        self.dense(at, "q_b_proj.weight", &[heads * (nope + extra), q_rank])?;
        self.dense(at, "kv_a_proj_with_mqa.weight", &[kv_rank + extra, hidden])?;
        self.dense(at, "kv_a_layernorm.weight", &[kv_rank])?;
        self.dense(at, "kv_b_proj.weight", &[heads * (nope + v), kv_rank])?;
        self.dense(at, "g_proj.weight", &[heads * v, hidden])?;
        self.dense(at, "o_proj.weight", &[hidden, heads * v])?;
        if !g.has_dsa() {
            return Ok(());
        }
        let [index_heads, d] = [g.index_heads, g.index_head_dim].map(u64::from);
        self.dense(at, "indexer.wq_b.weight", &[index_heads * d, q_rank])?;
        self.dense(at, "indexer.wk.weight", &[d, hidden])?;
        self.dense(at, "indexer.weights_proj.weight", &[index_heads, hidden])?;
        self.dense(at, "indexer.k_norm.weight", &[d])?;
        self.dense(at, "indexer.k_norm.bias", &[d])
    }

    fn moe(&mut self, at: &str, g: &Geometry) -> Result<(), Error> {
        let [hidden, experts, latent, middle] = [g.hidden, g.experts, g.latent_dim, g.moe_intermediate].map(u64::from);
        self.dense(at, "gate.weight", &[experts, hidden])?;
        self.dense(at, "gate.e_score_correction_bias", &[experts])?;
        self.glu(&format!("{at}shared_experts."), hidden, middle * u64::from(g.shared_experts))?;
        self.dense(at, "routed_expert_down_proj.weight", &[latent, hidden])?;
        self.dense(at, "routed_expert_norm.weight", &[latent])?;
        self.dense(at, "routed_expert_up_proj.weight", &[hidden, latent])?;
        for expert in 0..experts {
            // w1 is the gate, w2 the way back to the latent space and w3 the linear branch.
            for (part, rows, cols) in [(1, middle, latent), (2, latent, middle), (3, middle, latent)] {
                let name = format!("{at}experts.{expert}.w{part}");
                self.tensor(format!("{name}.weight_packed"), TensorRole::Mxfp4Codes, &[rows, cols / 2])?;
                self.tensor(format!("{name}.weight_scale"), TensorRole::Mxfp4Scales, &[rows, cols / MXFP4_GROUP])?;
            }
        }
        Ok(())
    }
}

/// Gives each text tensor of the pack to `emit`. K3 has about 500,000 of them, so no list is built.
pub fn for_each_tensor_spec(d: &Descriptor, emit: impl FnMut(TensorSpec) -> Result<(), Error>) -> Result<(), Error> {
    d.validate()?;
    let g = &d.geometry;
    if !d.mxfp4_experts {
        return Err(Error::invalid("inventory", "the routed experts must be MXFP4"));
    }
    if [g.latent_dim, g.moe_intermediate].iter().any(|width| !u64::from(*width).is_multiple_of(MXFP4_GROUP)) {
        return Err(Error::invalid("inventory", "MXFP4 needs expert widths that are multiples of 32"));
    }
    let expert_tensors = product(&[g.moe_layers() as u64, g.experts.into(), TENSORS_PER_EXPERT])?;
    if expert_tensors > MAX_EXPERT_TENSORS {
        let why = format_args!("{expert_tensors} expert tensors are more than the limit of {MAX_EXPERT_TENSORS}");
        return Err(Error::invalid("inventory", why));
    }
    let mut out = SpecWriter { emit };
    let model = "language_model.model.";
    let [hidden, vocab] = [g.hidden, g.vocab].map(u64::from);
    out.dense(model, "embed_tokens.weight", &[vocab, hidden])?;
    for (l, attention) in (0..g.layers).zip(d.schedule.attention()) {
        let layer = format!("{model}layers.{l}.");
        for norm in ["input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"] {
            out.dense(&layer, &format!("{norm}.weight"), &[hidden])?;
        }
        out.dense(&layer, "self_attention_res_proj.weight", &[1, hidden])?;
        out.dense(&layer, "mlp_res_proj.weight", &[1, hidden])?;
        let at = format!("{layer}self_attn.");
        match attention {
            AttentionKind::Kda => out.kda(&at, g)?,
            AttentionKind::GatedMla | AttentionKind::GatedDsa => out.mla(&at, g)?,
        }
        match g.mlp_kind(l) {
            MlpKind::Dense => out.glu(&format!("{layer}mlp."), hidden, g.dense_intermediate.into())?,
            MlpKind::LatentMoe => out.moe(&format!("{layer}block_sparse_moe."), g)?,
        }
    }
    out.dense(model, "output_attn_res_norm.weight", &[hidden])?;
    out.dense(model, "output_attn_res_proj.weight", &[1, hidden])?;
    out.dense(model, "norm.weight", &[hidden])?;
    out.dense("language_model.", "lm_head.weight", &[vocab, hidden])
}

/// What the configuration alone says about a pack, before any shard is read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TensorCounts {
    pub tensors: u64,
    /// Elements of the tensors that are not MXFP4. The configuration does not give their dtype.
    pub dense_elements: u64,
    /// Logical weights, two in each code byte.
    pub mxfp4_weights: u64,
    /// Codes and scales.
    pub mxfp4_bytes: u64,
}

impl TensorCounts {
    fn add(&mut self, role: TensorRole, elements: u64) -> Result<(), Error> {
        self.tensors += 1;
        if role == TensorRole::Dense {
            self.dense_elements = sum(&[self.dense_elements, elements])?;
            return Ok(());
        }
        self.mxfp4_bytes = sum(&[self.mxfp4_bytes, elements])?;
        if role == TensorRole::Mxfp4Codes {
            self.mxfp4_weights = sum(&[self.mxfp4_weights, product(&[2, elements])?])?;
        }
        Ok(())
    }
}

pub fn count_tensors(d: &Descriptor) -> Result<TensorCounts, Error> {
    let mut counts = TensorCounts::default();
    for_each_tensor_spec(d, |spec| counts.add(spec.role, product(&spec.shape)?))?;
    Ok(counts)
}

/// One entry of a safetensors shard header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorHeader {
    pub name: String,
    pub dtype: String,
    pub shard: String,
    pub shape: Vec<u64>,
    /// The byte range inside the data part of the shard.
    pub begin: u64,
    pub end: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InventorySummary {
    /// All tensors, with the media tensors.
    pub tensors: u64,
    pub payload_bytes: u64,
    pub mxfp4_weights: u64,
    /// Elements of the text tensors that are not MXFP4.
    pub dense_elements: u64,
    /// Present, and not checked against a shape.
    pub media_tensors: u64,
    pub media_bytes: u64,
    pub largest_tensor_bytes: u64,
    pub largest_shard_bytes: u64,
}

fn refuse<T>(name: &str, why: impl std::fmt::Display) -> Result<T, Error> {
    Err(Error::invalid("inventory", format_args!("{name} {why}")))
}

fn checked_payload(h: &TensorHeader) -> Result<u64, Error> {
    let width = match h.dtype.as_str() {
        "U8" | "I8" | "BOOL" => 1,
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F32" | "I32" | "U32" => 4,
        "F64" | "I64" | "U64" => 8,
        other => return refuse(&h.name, format_args!("has the unknown dtype {other}")),
    };
    if h.shape.contains(&0) {
        return refuse(&h.name, "has a shape with a dimension below 1");
    }
    let bytes = product(&[product(&h.shape)?, width])?;
    if h.end.checked_sub(h.begin) != Some(bytes) {
        return refuse(&h.name, "has a byte range that does not match its shape");
    }
    Ok(bytes)
}

fn check_spec(spec: &TensorSpec, h: &TensorHeader) -> Result<(), Error> {
    let fits = match spec.role {
        TensorRole::Dense => matches!(h.dtype.as_str(), "BF16" | "F16" | "F32"),
        TensorRole::Mxfp4Codes | TensorRole::Mxfp4Scales => h.dtype == "U8",
    };
    if !fits {
        return refuse(&h.name, format_args!("has the unsupported dtype {}", h.dtype));
    }
    if h.shape != spec.shape && !spec.other_shapes.contains(&h.shape) {
        return refuse(&h.name, "has a shape that does not match the configuration");
    }
    Ok(())
}

/// The ranges of a shard start at zero and leave no hole, as the safetensors format requires. So the sum of the payloads
/// is also the size that the data part of the file must have.
fn require_packed_shards(headers: &[TensorHeader]) -> Result<(), Error> {
    let mut order: Vec<&TensorHeader> = headers.iter().collect();
    order.sort_by(|a, b| (&a.shard, a.begin).cmp(&(&b.shard, b.begin)));
    let mut before: Option<&TensorHeader> = None;
    for h in order {
        let previous = before.filter(|previous| previous.shard == h.shard);
        let want = previous.map_or(0, |previous| previous.end);
        if h.begin > want {
            return refuse(&h.name, format_args!("comes after a gap in shard {}", h.shard));
        }
        if let Some(previous) = previous.filter(|_| h.begin < want) {
            return refuse(&h.name, format_args!("overlaps {}", previous.name));
        }
        before = Some(h);
    }
    Ok(())
}

/// Some packs leave out the inner "model." of a layer name. The pinned loaders read both forms.
fn canonical_name(name: &str) -> Cow<'_, str> {
    match name.strip_prefix("language_model.layers.") {
        Some(rest) => Cow::Owned(format!("language_model.model.layers.{rest}")),
        None => Cow::Borrowed(name),
    }
}

/// Checks that the headers hold each text tensor once with the right shape, storage and byte range, and nothing unknown.
/// Vision and projector tensors are only counted: a caller must refuse media until that path has its own parity test.
pub fn validate_inventory(d: &Descriptor, headers: &[TensorHeader]) -> Result<InventorySummary, Error> {
    let mut summary = InventorySummary { tensors: headers.len() as u64, ..Default::default() };
    let mut unmatched: HashMap<Cow<str>, &TensorHeader> = HashMap::with_capacity(headers.len());
    let mut shard_bytes: HashMap<&str, u64> = HashMap::new();
    for h in headers {
        match unmatched.entry(canonical_name(&h.name)) {
            Entry::Occupied(_) => return refuse(&h.name, "is listed twice"),
            Entry::Vacant(slot) => slot.insert(h),
        };
        let bytes = checked_payload(h)?;
        summary.payload_bytes = sum(&[summary.payload_bytes, bytes])?;
        summary.largest_tensor_bytes = summary.largest_tensor_bytes.max(bytes);
        *shard_bytes.entry(&h.shard).or_default() += bytes; // at most payload_bytes
    }
    summary.largest_shard_bytes = shard_bytes.into_values().max().unwrap_or(0);
    require_packed_shards(headers)?;

    let mut text = TensorCounts::default();
    let mut missing = None;
    for_each_tensor_spec(d, |spec| {
        let Some(h) = unmatched.remove(spec.name.as_str()) else {
            missing.get_or_insert(spec.name);
            return Ok(());
        };
        check_spec(&spec, h)?;
        text.add(spec.role, product(&h.shape)?)
    })?;
    summary.mxfp4_weights = text.mxfp4_weights;
    summary.dense_elements = text.dense_elements;

    // In the order of the headers, so that the same input names the same tensor.
    for h in headers.iter().filter(|h| unmatched.contains_key(&canonical_name(&h.name))) {
        if !h.name.starts_with("vision_tower.") && !h.name.starts_with("mm_projector.") {
            return refuse(&h.name, "is not in the inventory");
        }
        summary.media_tensors += 1;
        summary.media_bytes += h.end - h.begin; // at most payload_bytes
    }
    match missing {
        Some(name) => refuse(&name, "has no header"),
        None => Ok(summary),
    }
}

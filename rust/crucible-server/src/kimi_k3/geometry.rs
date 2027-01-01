//! Text geometry and the layer schedule.
//!
//! All values come from a checkpoint configuration. A field that stays zero is refused, so a default can never pass as
//! an observed value.
use super::Error;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Geometry {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub max_positions: u32,
    pub rms_eps: f32,
    pub dense_intermediate: u32,
    pub first_k_dense: u32,
    pub moe_layer_freq: u32,
    /// Layers in one Attention Residual block.
    pub attn_res_block: u32,
    pub kda_heads: u32,
    pub kda_head_dim: u32,
    pub kda_conv_taps: u32,
    /// The smallest log decay of one token: negative.
    pub kda_gate_lower_bound: f32,
    pub mla_heads: u32,
    pub q_rank: u32,
    pub kv_rank: u32,
    pub qk_nope_dim: u32,
    /// Key channels that come from the hidden row and skip the latent space.
    pub qk_extra_dim: u32,
    pub v_dim: u32,
    /// The token index of K3.1. All three index fields are zero in K3, where the global layers read all earlier tokens.
    pub index_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub experts: u32,
    pub experts_per_token: u32,
    pub shared_experts: u32,
    pub latent_dim: u32,
    pub moe_intermediate: u32,
    pub renormalize_routes: bool,
    pub route_scale: f32,
    pub situ_gate_cap: f32,
    pub situ_up_cap: f32,
}

const MAX_LAYERS: u32 = 4096;
const MAX_DIMENSION: u32 = 1 << 24;
/// The limit for a product of two dimensions.
const MAX_WIDTH: u64 = 1 << 26;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpKind {
    Dense,
    LatentMoe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKind {
    Kda,
    GatedMla,
    GatedDsa,
}

fn in_range(name: &str, value: u64, low: u64, high: u64) -> Result<(), Error> {
    if (low..=high).contains(&value) {
        return Ok(());
    }
    Err(Error::invalid("geometry", format_args!("{name} = {value} is not in {low}..{high}")))
}

impl Geometry {
    pub fn has_dsa(&self) -> bool {
        self.index_heads > 0
    }

    /// The MLP kind of a zero-based layer. It does not depend on the attention kind.
    pub fn mlp_kind(&self, layer: u32) -> MlpKind {
        if layer >= self.first_k_dense && layer.is_multiple_of(self.moe_layer_freq) {
            MlpKind::LatentMoe
        } else {
            MlpKind::Dense
        }
    }

    pub fn moe_layers(&self) -> usize {
        (0..self.layers).filter(|layer| self.mlp_kind(*layer) == MlpKind::LatentMoe).count()
    }

    /// The Attention Residual sources at the output: each closed block sum, the embedding row and the open sum.
    pub(super) fn attn_res_rows(&self) -> u64 {
        u64::from((self.layers - 1) / self.attn_res_block) + 2
    }

    fn global_kind(&self) -> AttentionKind {
        if self.has_dsa() {
            AttentionKind::GatedDsa
        } else {
            AttentionKind::GatedMla
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        in_range("layers", self.layers.into(), 1, MAX_LAYERS.into())?;
        for (name, value) in [
            ("hidden", self.hidden),
            ("vocab", self.vocab),
            ("max_positions", self.max_positions),
            ("dense_intermediate", self.dense_intermediate),
            ("moe_layer_freq", self.moe_layer_freq),
            ("attn_res_block", self.attn_res_block),
            ("kda_heads", self.kda_heads),
            ("kda_head_dim", self.kda_head_dim),
            ("kda_conv_taps", self.kda_conv_taps),
            ("mla_heads", self.mla_heads),
            ("q_rank", self.q_rank),
            ("kv_rank", self.kv_rank),
            ("qk_nope_dim", self.qk_nope_dim),
            ("qk_extra_dim", self.qk_extra_dim),
            ("v_dim", self.v_dim),
            ("experts", self.experts),
            ("shared_experts", self.shared_experts),
            ("latent_dim", self.latent_dim),
            ("moe_intermediate", self.moe_intermediate),
        ] {
            in_range(name, value.into(), 1, MAX_DIMENSION.into())?;
        }
        in_range("first_k_dense", self.first_k_dense.into(), 0, MAX_LAYERS.into())?;
        in_range("experts_per_token", self.experts_per_token.into(), 1, self.experts.into())?;
        let index = [self.index_heads, self.index_head_dim, self.index_topk];
        if index.contains(&0) && index != [0; 3] {
            let why = "index_heads, index_head_dim and index_topk must be all zero or all positive";
            return Err(Error::invalid("geometry", why));
        }
        self.validate_widths()?;
        self.validate_reals()
    }

    fn validate_widths(&self) -> Result<(), Error> {
        let qk_dim = u64::from(self.qk_nope_dim) + u64::from(self.qk_extra_dim);
        for (name, a, b) in [
            ("kda_heads x kda_head_dim", self.kda_heads, self.kda_head_dim.into()),
            ("mla_heads x v_dim", self.mla_heads, self.v_dim.into()),
            ("mla_heads x (qk_nope_dim + qk_extra_dim)", self.mla_heads, qk_dim),
            ("index_heads x index_head_dim", self.index_heads, self.index_head_dim.into()),
            ("shared_experts x moe_intermediate", self.shared_experts, self.moe_intermediate.into()),
        ] {
            in_range(name, u64::from(a) * b, 0, MAX_WIDTH)?;
        }
        Ok(())
    }

    fn validate_reals(&self) -> Result<(), Error> {
        for (name, value) in [
            ("rms_eps", self.rms_eps),
            ("route_scale", self.route_scale),
            ("situ_gate_cap", self.situ_gate_cap),
            ("situ_up_cap", self.situ_up_cap),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(Error::invalid("geometry", format_args!("{name} must be finite and positive")));
            }
        }
        if !(self.kda_gate_lower_bound.is_finite() && self.kda_gate_lower_bound < 0.0) {
            return Err(Error::invalid("geometry", "kda_gate_lower_bound must be finite and negative"));
        }
        Ok(())
    }
}

/// The attention kind of each zero-based layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    attention: Vec<AttentionKind>,
}

impl Schedule {
    /// Reads the one-based lists of a checkpoint. They are the only source of the schedule: a rule such as "each fourth
    /// layer" misses the last global layer. `dsa_layers` is empty for K3 and equal to `global_layers` for K3.1.
    pub fn build(g: &Geometry, kda_layers: &[u32], global_layers: &[u32], dsa_layers: &[u32]) -> Result<Self, Error> {
        g.validate()?;
        let refuse = |why: String| Err(Error::invalid("schedule", why));
        if !g.has_dsa() && !dsa_layers.is_empty() {
            return refuse("DSA layers without an index geometry".into());
        }
        if g.has_dsa() && sorted(dsa_layers) != sorted(global_layers) {
            return refuse("the DSA layers must equal the global layers".into());
        }
        let mut attention = vec![None; g.layers as usize];
        let listed = kda_layers.iter().map(|layer| (*layer, AttentionKind::Kda));
        for (layer, kind) in listed.chain(global_layers.iter().map(|layer| (*layer, g.global_kind()))) {
            let slot = (layer as usize).checked_sub(1).and_then(|at| attention.get_mut(at));
            match slot {
                None => return refuse(format!("layer {layer} is not in 1..{}", g.layers)),
                Some(Some(_)) => return refuse(format!("layer {layer} is listed twice")),
                Some(empty) => *empty = Some(kind),
            }
        }
        if let Some(gap) = attention.iter().position(Option::is_none) {
            return refuse(format!("layer {} has no attention kind", gap + 1));
        }
        Ok(Self { attention: attention.into_iter().flatten().collect() })
    }

    pub fn attention(&self) -> &[AttentionKind] {
        &self.attention
    }

    pub fn kda_layers(&self) -> usize {
        self.attention.iter().filter(|kind| **kind == AttentionKind::Kda).count()
    }

    pub fn global_layers(&self) -> usize {
        self.attention.len() - self.kda_layers()
    }

    /// Checks the geometry, and that this schedule was not built for another one.
    pub fn require_matches(&self, g: &Geometry) -> Result<(), Error> {
        g.validate()?;
        let known = |kind: &AttentionKind| *kind == AttentionKind::Kda || *kind == g.global_kind();
        if self.attention.len() == g.layers as usize && self.attention.iter().all(known) {
            return Ok(());
        }
        Err(Error::invalid("schedule", "the schedule does not match the geometry"))
    }
}

fn sorted(layers: &[u32]) -> Vec<u32> {
    let mut layers = layers.to_vec();
    layers.sort_unstable();
    layers
}

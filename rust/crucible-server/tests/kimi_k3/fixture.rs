//! Synthetic geometry and configurations. No value here comes from a model package.
use crucible_server::kimi_k3::geometry::{Geometry, Schedule};
use std::collections::BTreeMap;

/// The text of a refusal. An accepted value fails the test.
pub fn refusal<T: std::fmt::Debug>(result: Result<T, crucible_server::kimi_k3::Error>) -> String {
    match result {
        Ok(value) => panic!("accepted {value:?}"),
        Err(error) => error.to_string(),
    }
}

/// A refusal must name its cause.
macro_rules! assert_refuses {
    ($result:expr, $needle:expr) => {{
        let (text, needle) = ($crate::fixture::refusal($result), $needle);
        assert!(text.contains(needle), "refused with '{text}', expected '{needle}'");
    }};
}

/// Nine layers with the K3 form of schedule: groups of three KDA layers and one global layer, then one more global
/// layer that a stride of four does not reach.
pub const TINY_KDA: [u32; 6] = [1, 2, 3, 5, 6, 7];
pub const TINY_GLOBAL: [u32; 3] = [4, 8, 9];

pub fn tiny_geometry(dsa: bool) -> Geometry {
    Geometry {
        hidden: 16,
        layers: 9,
        vocab: 11,
        max_positions: 4096,
        rms_eps: 1e-3,
        dense_intermediate: 10,
        first_k_dense: 1,
        moe_layer_freq: 1,
        attn_res_block: 4,
        kda_heads: 3,
        kda_head_dim: 4,
        kda_conv_taps: 4,
        kda_gate_lower_bound: -5.0,
        mla_heads: 2,
        q_rank: 6,
        kv_rank: 5,
        qk_nope_dim: 4,
        qk_extra_dim: 3,
        v_dim: 5,
        index_heads: if dsa { 2 } else { 0 },
        index_head_dim: if dsa { 4 } else { 0 },
        index_topk: if dsa { 5 } else { 0 },
        experts: 12,
        experts_per_token: 3,
        shared_experts: 2,
        latent_dim: 8,
        moe_intermediate: 6,
        renormalize_routes: true,
        route_scale: 1.5,
        situ_gate_cap: 4.0,
        situ_up_cap: 25.0,
    }
}

pub fn schedule(g: &Geometry, kda: &[u32], global: &[u32]) -> Schedule {
    Schedule::build(g, kda, global, if g.has_dsa() { global } else { &[] }).unwrap()
}

pub fn tiny_schedule(g: &Geometry) -> Schedule {
    schedule(g, &TINY_KDA, &TINY_GLOBAL)
}

/// The published K3 dimensions of arXiv 2607.24653 (Table 1). The paper does not state the dense MLP width, so that
/// value is synthetic.
pub fn published_geometry(dsa: bool) -> Geometry {
    Geometry {
        hidden: 7168,
        layers: 93,
        vocab: 163_840,
        max_positions: 1 << 20,
        rms_eps: 1e-5,
        dense_intermediate: 16_384,
        attn_res_block: 12,
        kda_heads: 96,
        kda_head_dim: 128,
        mla_heads: 96,
        q_rank: 1536,
        kv_rank: 512,
        qk_nope_dim: 128,
        qk_extra_dim: 64,
        v_dim: 128,
        index_heads: if dsa { 32 } else { 0 },
        index_head_dim: if dsa { 128 } else { 0 },
        index_topk: if dsa { 2048 } else { 0 },
        experts: 896,
        experts_per_token: 16,
        latent_dim: 3584,
        moe_intermediate: 3072,
        route_scale: 1.0,
        ..tiny_geometry(dsa)
    }
}

pub fn published_schedule(g: &Geometry) -> Schedule {
    let (global, kda): (Vec<u32>, Vec<u32>) = (1..=g.layers).partition(|l| l % 4 == 0 || *l == g.layers);
    schedule(g, &kda, &global)
}

/// One object of a configuration: each value is JSON text.
pub type Fields = BTreeMap<String, String>;

fn object(fields: &Fields) -> String {
    let entries: Vec<String> = fields.iter().map(|(key, value)| format!("\"{key}\":{value}")).collect();
    format!("{{{}}}", entries.join(","))
}

fn fields(entries: &[(&str, &str)]) -> Fields {
    entries.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect()
}

#[derive(Clone)]
pub struct ConfigText {
    pub top: Fields,
    pub text: Fields,
    pub linear: Fields,
    pub dsa: Fields,
}

impl ConfigText {
    pub fn json(&self) -> String {
        let (mut text, mut top) = (self.text.clone(), self.top.clone());
        text.insert("linear_attn_config".into(), object(&self.linear));
        if !self.dsa.is_empty() {
            text.insert("dsa_config".into(), object(&self.dsa));
        }
        top.insert("text_config".into(), object(&text));
        object(&top)
    }
}

pub const MXFP4_PACK: &str = r#"{"quant_method":"compressed-tensors","format":"mxfp4-pack-quantized"}"#;

/// The configuration of [tiny_geometry] and [tiny_schedule].
pub fn tiny_config(pro: bool) -> ConfigText {
    let name = if pro { "K31" } else { "K3" };
    let top = fields(&[
        ("model_type", &format!("\"kimi_{}\"", name.to_lowercase())),
        ("architectures", &format!("[\"Kimi{name}ForConditionalGeneration\"]")),
        ("quantization_config", MXFP4_PACK),
    ]);
    let text = fields(&[
        ("hidden_size", "16"),
        ("num_hidden_layers", "9"),
        ("vocab_size", "11"),
        ("max_position_embeddings", "4096"),
        ("rms_norm_eps", "1e-03"),
        ("intermediate_size", "10"),
        ("first_k_dense_replace", "1"),
        ("moe_layer_freq", "1"),
        ("attn_res_block_size", "4"),
        ("num_attention_heads", "2"),
        ("q_lora_rank", "6"),
        ("kv_lora_rank", "5"),
        ("qk_nope_head_dim", "4"),
        ("qk_rope_head_dim", "3"),
        ("v_head_dim", "5"),
        ("mla_use_nope", "true"),
        ("mla_use_output_gate", "true"),
        ("num_experts", "12"),
        ("num_experts_per_token", "3"),
        ("num_shared_experts", "2"),
        ("routed_expert_hidden_size", "8"),
        ("moe_intermediate_size", "6"),
        ("moe_renormalize", "true"),
        ("moe_router_activation_func", "\"sigmoid\""),
        ("routed_scaling_factor", "1.5"),
        ("latent_moe_use_norm", "true"),
        ("hidden_act", "\"situ\""),
        ("activation_situ_beta", "4"),
        ("activation_situ_linear_beta", "25.0"),
    ]);
    let linear = fields(&[
        ("kda_layers", "[1,2,3,5,6,7]"),
        ("full_attn_layers", "[4,8,9]"),
        ("num_heads", "3"),
        ("head_dim", "4"),
        ("short_conv_kernel_size", "4"),
        ("gate_lower_bound", "-5.0"),
        ("use_full_rank_gate", "true"),
    ]);
    let dsa = fields(&[
        ("dsa_layers", "[4,8,9]"),
        ("index_topk", "5"),
        ("index_num_heads", "2"),
        ("index_head_dim", "4"),
        ("index_topk_freq", "1"),
        ("index_rope_dim", "0"),
        ("index_k_norm_type", "\"layernorm\""),
    ]);
    ConfigText { top, text, linear, dsa: if pro { dsa } else { Fields::new() } }
}

/// A fixed sequence (xorshift64), so that the C++ planner can get the same cases.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A value in 1..=n.
    pub fn up_to(&mut self, n: u64) -> u64 {
        1 + self.below(n)
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

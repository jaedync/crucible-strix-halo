//! Reads a `config.json` of Kimi K3 or K3.1. Each field that selects arithmetic must be present and known.
use super::geometry::{AttentionKind, Geometry, Schedule};
use super::json_fields::{identical, Fields};
use super::Error;
use crucible_chat::pyjson::{loads_with, Duplicates, LoadOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    K3,
    K31,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Descriptor {
    pub variant: Variant,
    pub geometry: Geometry,
    pub schedule: Schedule,
    pub has_vision: bool,
    /// The routed experts are packed MXFP4. No other expert format has an inventory.
    pub mxfp4_experts: bool,
    /// Text fields that the reader does not use. A release check must explain each name.
    pub unrecognized_fields: Vec<String>,
}

impl Descriptor {
    /// What must agree in each descriptor, from a file or from a caller.
    pub fn validate(&self) -> Result<(), Error> {
        self.schedule.require_matches(&self.geometry)?;
        if self.geometry.has_dsa() != (self.variant == Variant::K31) {
            return Err(Error::invalid("descriptor", "K3.1 needs a token index and K3 has none"));
        }
        if self.schedule.attention().last() == Some(&AttentionKind::Kda) {
            return Err(Error::invalid("descriptor", "the last layer must be global"));
        }
        Ok(())
    }
}

pub fn parse_config(json: &str) -> Result<Descriptor, Error> {
    let options = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };
    let root = loads_with(json, options).map_err(|error| Error::Json(error.to_string()))?;
    if root.as_dict().is_none() {
        return Err(Error::invalid("config", "the file is not an object"));
    }
    let mut top = Fields::new(&root, "")?;
    let variant = read_variant(&mut top)?;
    let has_vision = top.find(&["vision_config"])?.is_some();
    let mut text = Fields::new(top.require(&["text_config"])?, "text_config")?;
    let mut geometry = Geometry::default();
    read_text_dimensions(&mut text, &mut geometry)?;
    read_moe(&mut text, &mut geometry)?;
    let (kda_layers, global_layers) = read_linear_attention(&mut text, &mut geometry)?;
    let dsa_layers = match variant {
        Variant::K31 => read_indexer(&mut top, &mut text, &mut geometry)?,
        Variant::K3 if text.find(&["dsa_config"])?.is_some() => {
            return Err(text.refusal("dsa_config", "is not a field of kimi_k3"));
        }
        Variant::K3 => Vec::new(),
    };
    let mxfp4_experts = read_quantization(&mut top, &mut text)?;
    let schedule = Schedule::build(&geometry, &kda_layers, &global_layers, &dsa_layers)?;
    let unrecognized_fields = text.unread_names();
    let descriptor = Descriptor { variant, geometry, schedule, has_vision, mxfp4_experts, unrecognized_fields };
    descriptor.validate()?;
    Ok(descriptor)
}

fn read_variant(top: &mut Fields) -> Result<Variant, Error> {
    let (variant, class) = match top.require(&["model_type"])?.as_str() {
        Some("kimi_k3") => (Variant::K3, "KimiK3ForConditionalGeneration"),
        Some("kimi_k31") => (Variant::K31, "KimiK31ForConditionalGeneration"),
        _ => return Err(top.refusal("model_type", "must be kimi_k3 or kimi_k31")),
    };
    match top.require(&["architectures"])?.as_list() {
        Some([name]) if name.as_str() == Some(class) => Ok(variant),
        _ => Err(top.refusal("architectures", format_args!("must be [{class}]"))),
    }
}

fn read_text_dimensions(text: &mut Fields, g: &mut Geometry) -> Result<(), Error> {
    g.hidden = text.int(&["hidden_size"])?;
    g.layers = text.int(&["num_hidden_layers"])?;
    g.vocab = text.int(&["vocab_size"])?;
    g.max_positions = text.int(&["max_position_embeddings"])?;
    g.rms_eps = text.real("rms_norm_eps")?;
    g.dense_intermediate = text.int(&["intermediate_size"])?;
    g.first_k_dense = text.int(&["first_k_dense_replace"])?;
    g.moe_layer_freq = text.int(&["moe_layer_freq"])?;
    g.attn_res_block = text.int(&["attn_res_block_size"])?;
    g.mla_heads = text.int(&["num_attention_heads"])?;
    text.allow_only_int("num_key_value_heads", g.mla_heads)?;
    g.q_rank = text.int(&["q_lora_rank"])?;
    g.kv_rank = text.int(&["kv_lora_rank"])?;
    g.qk_nope_dim = text.int(&["qk_nope_head_dim"])?;
    // K3 keeps the older name and applies no rotation.
    g.qk_extra_dim = text.int(&["qk_rope_head_dim"])?;
    g.v_dim = text.int(&["v_head_dim"])?;
    text.require_true("mla_use_nope")?;
    text.require_true("mla_use_output_gate")?;
    text.require_text("hidden_act", "situ")?;
    g.situ_gate_cap = text.real("activation_situ_beta")?;
    g.situ_up_cap = text.real("activation_situ_linear_beta")?;
    text.allow_only_int("num_nextn_predict_layers", 0)?;
    if text.find(&["tie_word_embeddings"])?.is_some() && text.boolean("tie_word_embeddings")? {
        return Err(text.refusal("tie_word_embeddings", "must be false"));
    }
    Ok(())
}

fn read_moe(text: &mut Fields, g: &mut Geometry) -> Result<(), Error> {
    g.experts = text.int(&["num_experts", "n_routed_experts"])?;
    g.experts_per_token = text.int(&["num_experts_per_token", "num_experts_per_tok"])?;
    g.shared_experts = text.int(&["num_shared_experts", "n_shared_experts"])?;
    g.latent_dim = text.int(&["routed_expert_hidden_size"])?;
    g.moe_intermediate = text.int(&["moe_intermediate_size"])?;
    g.renormalize_routes = text.boolean("moe_renormalize")?;
    g.route_scale = text.real("routed_scaling_factor")?;
    text.require_text("moe_router_activation_func", "sigmoid")?;
    text.require_true("latent_moe_use_norm")?;
    text.allow_only_int("num_expert_group", 1)?;
    text.allow_only_int("topk_group", 1)?;
    // One group of all experts is the plain top-k.
    text.ignore(&["use_grouped_topk"]);
    text.allow_only_text("topk_method", "noaux_tc")
}

/// Gives the KDA layers and the global layers.
fn read_linear_attention(text: &mut Fields, g: &mut Geometry) -> Result<(Vec<u32>, Vec<u32>), Error> {
    let mut linear = Fields::new(text.require(&["linear_attn_config"])?, "text_config.linear_attn_config")?;
    let layers = (linear.ints(&["kda_layers"])?, linear.ints(&["full_attn_layers"])?);
    g.kda_heads = linear.int(&["num_heads"])?;
    g.kda_head_dim = linear.int(&["head_dim"])?;
    g.kda_conv_taps = linear.int(&["short_conv_kernel_size"])?;
    g.kda_gate_lower_bound = linear.real("gate_lower_bound")?;
    linear.require_true("use_full_rank_gate")?;
    linear.refuse_unread()?;
    Ok(layers)
}

/// Gives the indexed layers.
fn read_indexer(top: &mut Fields, text: &mut Fields, g: &mut Geometry) -> Result<Vec<u32>, Error> {
    let mut dsa = Fields::new(text.require(&["dsa_config"])?, "text_config.dsa_config")?;
    g.index_heads = dsa.int(&["index_num_heads", "index_n_heads"])?;
    g.index_head_dim = dsa.int(&["index_head_dim"])?;
    g.index_topk = dsa.int(&["index_topk"])?;
    // Zero means "no index" in the geometry, and a K3.1 pack without an index would run as dense attention.
    for (name, value) in
        [("index_num_heads", g.index_heads), ("index_head_dim", g.index_head_dim), ("index_topk", g.index_topk)]
    {
        if value == 0 {
            return Err(dsa.refusal(name, "must be positive"));
        }
    }
    dsa.require_int("index_topk_freq", 1)?;
    dsa.require_int("index_rope_dim", 0)?;
    dsa.require_text("index_k_norm_type", "layernorm")?;
    // A storage hint, and an offset that has no effect at the frequency 1.
    dsa.ignore(&["indexer_use_fp8", "index_skip_topk_offset"]);
    let layers = dsa.ints(&["dsa_layers", "layers"])?;
    dsa.refuse_unread()?;
    require_equal_copies(top, g)?;
    require_equal_copies(text, g)?;
    Ok(layers)
}

/// Some loaders keep copies of the index fields beside `dsa_config` or at the top level. A copy must agree.
fn require_equal_copies(fields: &mut Fields, g: &Geometry) -> Result<(), Error> {
    fields.allow_only_int("index_num_heads", g.index_heads)?;
    fields.allow_only_int("index_n_heads", g.index_heads)?;
    fields.allow_only_int("index_head_dim", g.index_head_dim)?;
    fields.allow_only_int("index_topk", g.index_topk)?;
    fields.allow_only_int("index_topk_freq", 1)?;
    fields.allow_only_int("index_rope_dim", 0)?;
    fields.allow_only_text("index_k_norm_type", "layernorm")
}

/// True for packed MXFP4 experts, and false for a file without quantization.
fn read_quantization(top: &mut Fields, text: &mut Fields) -> Result<bool, Error> {
    let name = "quantization_config";
    let (outer, inner) = (top.find(&[name])?, text.find(&[name])?);
    let Some(config) = outer.or(inner) else { return Ok(false) };
    if inner.is_some_and(|inner| !identical(config, inner)) {
        return Err(text.refusal(name, "is not equal to the top-level field"));
    }
    let mut quantization = Fields::new(config, name)?;
    quantization.require_text("quant_method", "compressed-tensors")?;
    quantization.require_text("format", "mxfp4-pack-quantized")?;
    Ok(true)
}

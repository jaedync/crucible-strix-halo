//! Tensor names, shapes and counts, and the check of shard headers against them.
use crate::fixture::*;
use crucible_server::kimi_k3::config::{parse_config, Descriptor};
use crucible_server::kimi_k3::geometry::{Geometry, Schedule};
use crucible_server::kimi_k3::inventory::*;
use crucible_server::kimi_k3::Error;
use std::collections::BTreeMap;

/// A small pack. MXFP4 puts 32 input values in one group, so the expert widths are multiples of 32.
pub fn pack(dsa: bool) -> Descriptor {
    let mut d = parse_config(&tiny_config(dsa).json()).unwrap();
    d.geometry = Geometry { latent_dim: 64, moe_intermediate: 32, ..d.geometry };
    d
}

pub fn published(dsa: bool) -> Descriptor {
    let geometry = published_geometry(dsa);
    Descriptor { schedule: published_schedule(&geometry), geometry, ..pack(dsa) }
}

fn dtype_bytes(dtype: &str) -> u64 {
    match dtype {
        "U8" | "I8" => 1,
        "BF16" => 2,
        "F32" => 4,
        _ => 1,
    }
}

/// Gives each tensor the next byte range of its shard.
fn repack(all: &mut [TensorHeader]) {
    let mut at: BTreeMap<String, u64> = BTreeMap::new();
    for h in all {
        let next = at.entry(h.shard.clone()).or_default();
        h.begin = *next;
        *next += h.shape.iter().product::<u64>() * dtype_bytes(&h.dtype);
        h.end = *next;
    }
}

/// Headers that match the descriptor, back to back in shards of 100 tensors.
fn headers(d: &Descriptor) -> Vec<TensorHeader> {
    let mut out = Vec::new();
    for_each_tensor_spec(d, |spec| {
        let dtype = if spec.role == TensorRole::Dense { "BF16" } else { "U8" };
        let shard = format!("s{}", out.len() / 100);
        out.push(TensorHeader { name: spec.name, dtype: dtype.into(), shard, shape: spec.shape, begin: 0, end: 0 });
        Ok(())
    })
    .unwrap();
    repack(&mut out);
    out
}

fn find<'a>(all: &'a mut [TensorHeader], suffix: &str) -> &'a mut TensorHeader {
    all.iter_mut().find(|h| h.name.ends_with(suffix)).unwrap_or_else(|| panic!("the fixture has no tensor {suffix}"))
}

/// The result after a change that keeps the byte ranges.
fn damaged(edit: impl FnOnce(&mut Vec<TensorHeader>)) -> Result<InventorySummary, Error> {
    let d = pack(true);
    let mut all = headers(&d);
    edit(&mut all);
    validate_inventory(&d, &all)
}

/// The result after a change, with new byte ranges.
fn edited(edit: impl FnOnce(&mut Vec<TensorHeader>)) -> Result<InventorySummary, Error> {
    damaged(|all| {
        edit(all);
        repack(all);
    })
}

#[test]
fn matching_headers_give_the_counts_of_the_configuration() {
    for dsa in [false, true] {
        let d = pack(dsa);
        let all = headers(&d);
        let sum = validate_inventory(&d, &all).unwrap();
        let counts = count_tensors(&d).unwrap();
        assert_eq!(sum.tensors, all.len() as u64);
        assert_eq!(sum.payload_bytes, all.iter().map(|h| h.end - h.begin).sum::<u64>());
        assert_eq!(sum.mxfp4_weights, 8 * 12 * 3 * 64 * 32);
        assert_eq!(counts.tensors, sum.tensors);
        assert_eq!((counts.mxfp4_weights, counts.dense_elements), (sum.mxfp4_weights, sum.dense_elements));
        // Half a byte for each weight and one scale byte for each 32 weights.
        assert_eq!(counts.mxfp4_bytes, sum.mxfp4_weights / 2 + sum.mxfp4_weights / 32);
        assert_eq!(sum.payload_bytes, counts.mxfp4_bytes + 2 * counts.dense_elements);
        let shard = |name: &str| all.iter().filter(|h| h.shard == name).map(|h| h.end).max().unwrap_or(0);
        let shards = (0..all.len().div_ceil(100)).map(|n| shard(&format!("s{n}")));
        assert_eq!(Some(sum.largest_shard_bytes), shards.max());
        assert_eq!(Some(sum.largest_tensor_bytes), all.iter().map(|h| h.end - h.begin).max());
        assert_eq!((sum.media_tensors, sum.media_bytes), (0, 0));
    }
}

/// Two published counts that the inventory must reproduce from shapes alone.
#[test]
fn the_published_counts_follow_from_the_shapes() {
    let (k3, k31) = (count_tensors(&published(false)).unwrap(), count_tensors(&published(true)).unwrap());
    assert_eq!(k3.mxfp4_weights, 2_722_740_830_208);
    assert_eq!(k31.mxfp4_weights, k3.mxfp4_weights);
    assert_eq!(k31.dense_elements - k3.dense_elements, 57_358_410_752 - 57_179_884_544);
    assert_eq!(k31.tensors - k3.tensors, 24 * 5);
}

#[test]
fn a_missing_or_unknown_tensor_is_refused() {
    for name in [
        "layers.3.block_sparse_moe.experts.7.w3.weight_scale",
        "layers.0.self_attn.g_proj.weight",
        "layers.8.self_attn.indexer.k_norm.bias",
        "output_attn_res_proj.weight",
        "lm_head.weight",
    ] {
        assert_refuses!(edited(|all| all.retain(|h| !h.name.ends_with(name))), &format!("{name} has no header"));
    }
    let low_rank_gate = "language_model.model.layers.0.self_attn.g_a_proj.weight";
    let renamed = edited(|all| find(all, "layers.0.self_attn.g_proj.weight").name = low_rank_gate.into());
    assert_refuses!(renamed, "g_a_proj.weight is not in the inventory");
    let extra = |name: &str| {
        let name = name.to_string();
        edited(|all| all.push(TensorHeader { name, ..all[0].clone() }))
    };
    assert_refuses!(extra("language_model.model.layers.9.input_layernorm.weight"), "is not in the inventory");
    assert_refuses!(extra("language_model.model.embed_tokens.weight"), "is listed twice");
}

#[test]
fn a_wrong_storage_or_shape_is_refused() {
    let dtype = |name: &str, dtype: &str| edited(|all| find(all, name).dtype = dtype.into());
    assert_refuses!(dtype("w1.weight_packed", "I8"), "has the unsupported dtype I8");
    assert_refuses!(dtype("w1.weight_scale", "F32"), "has the unsupported dtype F32");
    assert_refuses!(dtype("q_a_proj.weight", "U8"), "has the unsupported dtype U8");
    assert_refuses!(dtype("q_a_proj.weight", "F8_E4M3"), "has the unknown dtype F8_E4M3");
    assert!(dtype("q_a_proj.weight", "F32").is_ok());
    let shape = |name: &str, shape: &[u64]| edited(|all| find(all, name).shape = shape.to_vec());
    assert_refuses!(shape("q_a_proj.weight", &[16, 6]), "a shape that does not match the configuration");
    assert_refuses!(shape("q_a_proj.weight", &[6, 16, 1]), "a shape that does not match the configuration");
    assert_refuses!(shape("q_a_proj.weight", &[0, 16]), "a dimension below 1");
    // A_log has one value for each head. Some packs keep the broadcast axes, or pad the row to the head dimension.
    assert!(shape("layers.0.self_attn.A_log", &[4]).is_ok());
    assert!(shape("layers.0.self_attn.A_log", &[1, 1, 3, 1]).is_ok());
    assert_refuses!(shape("layers.0.self_attn.A_log", &[12]), "shape");
    assert!(shape("q_conv1d.weight", &[12, 1, 4]).is_ok());
    assert_refuses!(shape("q_conv1d.weight", &[12, 4, 1]), "shape");
}

/// The tail of A_log exists only when the head dimension is larger than the head count.
#[test]
fn a_short_head_dimension_gives_no_padded_form() {
    let mut d = pack(false);
    (d.geometry.kda_heads, d.geometry.kda_head_dim) = (4, 3);
    for_each_tensor_spec(&d, |spec| {
        if spec.name.ends_with("A_log") {
            assert_eq!((spec.shape, spec.other_shapes), (vec![4], vec![vec![1, 1, 4, 1]]));
        }
        Ok(())
    })
    .unwrap();
}

/// A shard has no holes, so the last range also gives the size that the shard file must have.
#[test]
fn a_byte_range_that_does_not_pack_is_refused() {
    assert_refuses!(damaged(|all| find(all, "q_a_proj.weight").end += 2), "byte range");
    let swapped = damaged(|all| {
        let h = find(all, "q_a_proj.weight");
        (h.begin, h.end) = (h.end, h.begin);
    });
    assert_refuses!(swapped, "byte range");
    let moved = |n: usize, to: fn(u64) -> u64| {
        damaged(|all| {
            let h = &mut all[n];
            let bytes = h.end - h.begin;
            h.begin = to(h.begin);
            h.end = h.begin + bytes;
        })
    };
    assert_refuses!(moved(1, |begin| begin - 2), "overlaps language_model.model.embed_tokens.weight");
    assert_refuses!(moved(99, |begin| begin + 2), "after a gap in shard s0");
    assert_refuses!(moved(99, |_| u64::MAX - (1 << 20)), "after a gap in shard s0");
    assert_refuses!(damaged(|all| drop(all.remove(0))), "after a gap in shard s0");
    let huge = damaged(|all| {
        all.push(TensorHeader { name: "vision_tower.a".into(), shape: vec![1 << 62, 8], ..all[0].clone() })
    });
    assert_eq!(huge, Err(Error::Overflow));
}

#[test]
fn a_layer_name_without_the_inner_prefix_is_the_same_tensor() {
    let short = |name: &str| name.replace("language_model.model.layers.", "language_model.layers.");
    let sum = edited(|all| all.iter_mut().for_each(|h| h.name = short(&h.name))).unwrap();
    assert_eq!(sum, validate_inventory(&pack(true), &headers(&pack(true))).unwrap());
    let both = edited(|all| {
        let h = find(all, "layers.0.input_layernorm.weight").clone();
        all.push(TensorHeader { name: short(&h.name), ..h });
    });
    assert_refuses!(both, "is listed twice");
}

#[test]
fn media_tensors_are_only_counted() {
    let text = validate_inventory(&pack(true), &headers(&pack(true))).unwrap();
    let media = edited(|all| {
        for name in ["vision_tower.patch_embed.proj.weight", "mm_projector.linear_1.weight"] {
            let (name, shard) = (name.into(), "v".into());
            all.push(TensorHeader { name, shard, dtype: "BF16".into(), shape: vec![3, 5], begin: 0, end: 0 });
        }
    });
    let want = InventorySummary {
        tensors: text.tensors + 2,
        payload_bytes: text.payload_bytes + 60,
        media_tensors: 2,
        media_bytes: 60,
        ..text
    };
    assert_eq!(media.unwrap(), want);
}

#[test]
fn an_inventory_needs_mxfp4_experts_and_a_consistent_descriptor() {
    // The headers are good for the descriptor before the change, so only the descriptor can be the cause.
    let good = headers(&pack(false));
    let refuses = |edit: fn(&mut Descriptor), why: &str| {
        let mut d = pack(false);
        edit(&mut d);
        assert_refuses!(count_tensors(&d), why);
        assert_refuses!(validate_inventory(&d, &good), why);
    };
    refuses(|d| d.mxfp4_experts = false, "the routed experts must be MXFP4");
    refuses(|d| d.geometry.moe_intermediate = 48, "multiples of 32");
    refuses(|d| d.geometry.latent_dim = 48, "multiples of 32");
    refuses(|d| d.geometry.hidden = 0, "hidden = 0");
    refuses(|d| d.schedule = schedule(&d.geometry, &[1, 2, 3, 5, 6, 7, 9], &[4, 8]), "must be global");
}

/// The largest allowed geometry has 412 billion expert tensors. The refusal comes before the first tensor.
#[test]
fn an_inventory_past_the_tensor_limit_is_refused_at_once() {
    let first = |layers: u32, experts: u32| {
        let mut d = pack(false);
        d.geometry = Geometry { layers, first_k_dense: 0, experts, ..d.geometry };
        d.schedule = Schedule::build(&d.geometry, &[], &(1..=layers).collect::<Vec<_>>(), &[]).unwrap();
        for_each_tensor_spec(&d, |spec| Err(Error::Invalid(spec.name)))
    };
    assert_refuses!(first(1, 699_050), "embed_tokens");
    assert_refuses!(first(1, 699_051), "4194306 expert tensors are more than the limit of 4194304");
    assert_refuses!(first(4096, 1 << 24), "412316860416 expert tensors are more than the limit of 4194304");
}

/// Each size is in its range, and only the logical weight count is past 64 bits: the payload is half as many bytes.
#[test]
fn a_weight_count_past_64_bits_is_refused() {
    let count = |experts: u32| {
        let mut d = pack(false);
        let wide = 1 << 24;
        d.geometry =
            Geometry { layers: 1, first_k_dense: 0, latent_dim: wide, moe_intermediate: wide, experts, ..d.geometry };
        d.schedule = Schedule::build(&d.geometry, &[], &[1], &[]).unwrap();
        let counts = count_tensors(&d).map(|c| c.mxfp4_weights);
        assert_eq!(validate_inventory(&d, &headers(&d)).map(|s| s.mxfp4_weights), counts);
        counts
    };
    assert_eq!(count(21_845), Ok((3 * 21_845) << 48));
    assert_eq!(count(21_846), Err(Error::Overflow));
}

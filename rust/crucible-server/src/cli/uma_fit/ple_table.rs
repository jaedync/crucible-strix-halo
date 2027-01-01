//! The PLE n-gram table of a checkpoint that keeps it in the indexed model shards (Qwen4 FP8).
use crate::cli::mtp_fetch::read_safetensors_header;
use crucible_chat::Value;
use std::fs;
use std::path::Path;

/// True for the PLE n-gram table rows that `CRUCIBLE_PLE_HOST=1` keeps out of GPU memory: one `weight` or `trellis`
/// tensor, or `shard_<n>` tensors. The engine loads the other `ngram_embedding` tensors in both modes.
pub(super) fn is_ple_table_tensor(key: &str) -> bool {
    let Some((_, tensor)) = key.split_once(".ple.ple_embedding.ngram_embedding.") else { return false };
    let kind = match tensor.strip_prefix("shard_").and_then(|rest| rest.split_once('.')) {
        Some((shard, kind)) if !shard.is_empty() && shard.bytes().all(|b| b.is_ascii_digit()) => kind,
        _ => tensor,
    };
    matches!(kind, "weight" | "trellis")
}

/// The bytes of the PLE table tensors `keys` in the shard at `path`. `None` when the header does not give them.
pub(super) fn ple_table_bytes(path: &Path, keys: &[&str]) -> Option<u64> {
    let (header_bytes, header) = read_safetensors_header(path)?;
    let payload = fs::metadata(path).ok()?.len().checked_sub(8 + header_bytes)?;
    let mut total = 0u64;
    for key in keys {
        let [Value::Int(start), Value::Int(end)] = header.get(key)?.get("data_offsets")?.as_list()? else {
            return None;
        };
        if *start < 0 || end < start || *end as u64 > payload {
            return None;
        }
        total = total.checked_add((end - start) as u64)?;
    }
    (total <= payload).then_some(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_table_tensors_are_the_rows_only() {
        let key = |tensor| format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.{tensor}");
        for tensor in ["weight", "trellis", "shard_0.weight", "shard_127.trellis"] {
            assert!(is_ple_table_tensor(&key(tensor)), "{tensor}");
        }
        for tensor in ["weight_scale", "head_bias", "layer_multipliers", "shard_.weight", "shard_x.weight"] {
            assert!(!is_ple_table_tensor(&key(tensor)), "{tensor}");
        }
        assert!(!is_ple_table_tensor("model.language_model.layers.1.ple.key_proj.weight"));
    }
}

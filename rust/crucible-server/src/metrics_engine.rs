//! Re-exports the canonical engine error allowlist from `sched::engine_messages` (RA-14).
//!
//! Only the engine's own fixed serve messages are logged directly; any other text logs as "other".
pub use crate::sched::engine_messages::{loggable, KNOWN, PREFIXES};

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_chat::Value;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prefixed_engine_errors_require_a_complete_identifier(
            prefix in prop::sample::select(&PREFIXES),
            suffix in "[a-zA-Z0-9_]{0,43}",
            extra in prop::sample::select(&["", "-", " ", "水", "\n"]),
        ) {
            let input = format!("{prefix}{suffix}{extra}");
            let accepted = extra.is_empty()
                && (1..=40).contains(&suffix.len())
                && !suffix.starts_with(|c: char| c.is_ascii_digit());
            prop_assert_eq!(loggable(Some(&input)), if accepted { input.as_str() } else { "other" });
            let line = crate::metrics::engine_error_line(&Value::Null, "op", Some(&input), false, false);
            let record =
                crucible_chat::pyjson::loads(line.strip_prefix("crucible_engine_error ").unwrap()).unwrap();
            prop_assert_eq!(record.get("error_sha256").is_some(), !accepted);
            prop_assert!(record.get("text").is_none());
        }
    }

    #[test]
    fn known_texts_are_sorted() {
        assert!(KNOWN.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn metrics_engine_allowlist_matches_canonical_engine_messages() {
        assert_eq!(KNOWN.as_slice(), crate::sched::engine_messages::KNOWN.as_slice());
        assert_eq!(PREFIXES.as_slice(), crate::sched::engine_messages::PREFIXES.as_slice());
        let newer = "kv_pool_busy: unified KV pool active pages full";
        assert_eq!(loggable(Some(newer)), newer);
    }

    #[test]
    fn loggable_keeps_fixed_texts_and_names() {
        for text in ["--dflash is only supported on Qwen4 GPU builds", "batched --dflash requires a single target pass"] {
            assert_eq!(loggable(Some(text)), text);
        }
        let phase_error = "top_logprobs is not supported with phase sampling";
        assert_eq!(loggable(Some(phase_error)), phase_error);
        assert_eq!(loggable(Some("vision is not enabled")), "vision is not enabled");
        assert_eq!(loggable(Some("duplicate request field: max_tokens")), "duplicate request field: max_tokens");
        assert_eq!(
            loggable(Some("prefill_batch must contain one to sixteen active requests")),
            "prefill_batch must contain one to sixteen active requests"
        );
        assert_eq!(
            loggable(Some("engine returned wrong prefill_batch width")),
            "engine returned wrong prefill_batch width"
        );
        assert_eq!(
            loggable(Some("PD prompt MTP warmup exceeds slot MTP capacity")),
            "PD prompt MTP warmup exceeds slot MTP capacity"
        );
        let built = "context must be an integer in [1,524288] (a context above 262144 needs CRUCIBLE_ROPE_MODE=yarn:F or auto:F with 262144*F >= ctx)";
        assert_eq!(loggable(Some(built)), built);
        assert_eq!(loggable(Some("context must be an integer in [1,1048576] (a context above 262144 needs CRUCIBLE_ROPE_MODE=yarn:F or auto:F with 262144*F >= ctx)")), "other");
    }

    #[test]
    fn loggable_drops_numbers_and_unknown_texts() {
        assert_eq!(loggable(Some("duplicate request field: 248069")), "other");
        assert_eq!(loggable(Some("duplicate request field: ")), "other");
        assert_eq!(loggable(Some(&format!("duplicate request field: {}", "a".repeat(41)))), "other");
        assert_eq!(loggable(Some("token 5 is bad")), "other");
        assert_eq!(loggable(None), "other");
    }
}

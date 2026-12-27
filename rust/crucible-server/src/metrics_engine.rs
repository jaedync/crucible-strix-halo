//! server/engine_messages.py loggable: the engine error texts that the server may log (RA-14). Any other text is
//! logged as "other".
//!
//! KNOWN is generated from the Python module (sorted, so a binary search finds a text); the unit test
//! known_texts_are_sorted keeps it searchable.

/// PREFIXES: serve messages that the engine completes with a protocol field name or a HIP error name.
pub const PREFIXES: [&str; 3] =
    ["duplicate request field: ", "MTP cache allocation failed: ", "MTP cache initialization failed: "];

/// KNOWN: the engine's fixed serve messages (sorted; generated from server/engine_messages.py v0.42.11).
pub const KNOWN: [&str; 369] = [
    "--dflash is only supported on Qwen4 GPU builds",
    "--kv-cold-max-idle-seconds must be finite and nonnegative",
    "--kv-cold-max-idle-seconds needs idle contraction (--kv-idle-shrink-seconds above 0)",
    "--kv-idle-shrink-seconds must be finite and nonnegative",
    "--kv-min-segments must be in [0,256]",
    "--pd-native send requires --session-replay 0 or a state directory with slot resume and checkpoints disabled",
    "--prefill-checkpoint-interval cannot be enabled under CRUCIBLE_EXACT=1",
    "--prefill-checkpoint-interval must be 0 or a positive multiple of 64 (up to 1048576)",
    "--prefill-checkpoint-interval requires batched paged-KV mode (--streams N)",
    "--prefill-checkpoint-interval requires unified paged KV",
    "BindSlotLoopBanks: bank ID out of range",
    "BindSlotLoopBanks: no such stream",
    "CRUCIBLE_COMPACT_STATE must be 0 or 1",
    "CRUCIBLE_PACKED_ROWS must be 8 to 32",
    "CRUCIBLE_ROPE_MODE=yarn:F or auto:F keeps states out of the disk tier: remove --state-dir",
    "CRUCIBLE_STATE_CACHE needs 0, 4, or 6",
    "CRUCIBLE_STATIC_CACHE needs 0 or 4",
    "ConfigurePagedKvPool requires Engine constructed with paged_kv=true",
    "DetachSlotLoopBanks: no such stream",
    "MTP cache is absent; restart prompt warmup before a nonzero MTP position",
    "MtpLeadWait: the lead is not the latest",
    "PD export requires single-request prefill",
    "PD prompt MTP warmup exceeds slot MTP capacity",
    "PD prompt exceeds reserved capacity",
    "PD prompt has incompatible MTP history",
    "PD queue is disabled",
    "PD requires a ticket and receiver refresh",
    "PD requires settled MTP pairs and final carry",
    "PD reservation exceeds receiver limits",
    "PD speculation requires native MTP",
    "PD supports single-policy text only; sampling requires --pd-sampled and speculation requires --pd-mtp",
    "PD ticket already consumed",
    "PD ticket missing or wrong prompt",
    "QSA cache allocation failed; reduce context or stream count",
    "QSA cache context is out of range",
    "SetStreamAddons: no such stream",
    "SetStreamLoop: no such stream",
    "SetStreamRope: no such stream",
    "StreamRope: no such stream",
    "Truncate cannot cross committed recurrent state",
    "Truncate cannot grow token history",
    "USB4 group fenced",
    "a RoPE mode change needs an empty sequence",
    "a constrained request has no top_logprobs",
    "a frontier copy must restore the donor point",
    "a header copy must restore the donor point",
    "a pre-end cut needs core parts of more than 8 rows",
    "a prefill cut needs device copies",
    "a request can contain at most 256 images",
    "a twin copy must restore the donor point",
    "ablate must be 0 or 1",
    "ablate needs an engine started with CRUCIBLE_ABLATE_MODE=request",
    "addon identifier list exceeds 64 entries",
    "admission-reserve-mib must be an integer in [1024,1048576]",
    "all sequence slots are in use",
    "an MTP lead needs CRUCIBLE_DRAFT_CHAIN lead, a scored call and the q block head",
    "an image above 4096 tokens is not supported",
    "an image buffer could not be allocated",
    "an image file could not be opened",
    "an image file does not match its digest",
    "an image file is not a regular file of height * width * 3 bytes",
    "an image file is shorter than height * width * 3 bytes",
    "an image needs offset, height, width, digest, and path",
    "batch cache budget must fit 0..131072 MiB",
    "batch capacities must match stream state",
    "batch capture needs a committed frontier with target state or full MTP rows",
    "batch command exceeds sixteen rows",
    "batch integer option has an invalid value",
    "batch list has too many streams",
    "batch list is empty",
    "batch needs one token per stream and a supported row count",
    "batch op must be open, append, prefill, prefill_batch, step, verify_step, spec_step, stage, ping, kv_pool_status, kv_pool_release, or close",
    "batch options need values",
    "batch prefill rows exceed the supported range",
    "batch slots must be in [1,16]",
    "batch speculation is not supported yet; use --spec 0",
    "batch speculation needs draft_head 64k, draft_adapt 0, and draft_q > 0",
    "batch step contains a duplicate or inactive request",
    "batch step must contain one to sixteen active requests",
    "batch stream ID is out of range",
    "batch stream IDs must be unique",
    "batch stream context is full",
    "batch streams must be in [1,16]",
    "batch token ID is out of range",
    "batch token IDs must be in [0, 248320)",
    "batch token list has an empty field",
    "batch worker state is uncertain; restart the worker",
    "batched --dflash requires a single target pass",
    "cache-idle-minutes must be in [0,10080]",
    "cache-probation must be 0 or 1",
    "cache_breakpoints entries must be nonnegative 32-bit integers",
    "cache_breakpoints exceeds 16 entries",
    "cache_breakpoints must be inside the prompt",
    "cache_control must be auto, bypass, or refresh",
    "cache_prefix_tokens must be inside the prompt",
    "cache_tail must be auto or guard",
    "cannot read available host memory; batch admission is disabled",
    "close and prefill require a positive request ID",
    "commit must retain at least one row and cannot exceed the forward row count",
    "constraint implicit must be 0 or 1",
    "constraint kind must be json_schema, json_object or structural_tag",
    "constraint reasoning must be 0 or 1",
    "constraint require_answer must be 0 or 1",
    "constraint_busy: the grammar compile queue is full (kCompileQueue = 8)",
    "constraint_compile: the compiled grammar does not load",
    "constraint_compile: the grammar compiler stopped on this schema",
    "constraint_compile: the grammar has no matcher",
    "constraint_compile: the grammar helper does not run",
    "constraint_compile: the schema does not compile to a grammar",
    "constraint_compile: the structural tag does not compile",
    "constraint_dead_end: the grammar has no legal token",
    "constraint_from needs a constraint and must be inside the prompt",
    "constraint_from: the output start is past the prompt",
    "constraint_kind: kind must be json_schema, json_object or structural_tag",
    "constraint_limit: the compiled grammar exceeds kMaxGrammarBytes = 128 MiB",
    "constraint_limit: the grammar compile exceeds kHelperDeadlineMs = 5000",
    "constraint_limit: the grammar compile exceeds kHelperMemoryBytes = 2 GiB",
    "constraint_pending: the grammar is not compiled yet",
    "constraint_replay: the output so far breaks the constraint",
    "constraint_replay: the output so far is complete",
    "constraint_scoring: a constrained request has no top_logprobs",
    "constraint_spec: json_object takes no spec",
    "constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB",
    "constraint_stop: a constrained request must stop on the grammar's stop token",
    "constraint_unsupported: structured output needs the batch worker",
    "constraint_unsupported: this engine has no structured output",
    "constraint_vocab: a token ID is out of range",
    "constraint_vocab: an added token ID is out of range",
    "constraint_vocab: bad vocabulary size or stop token",
    "constraint_vocab: no model vocabulary",
    "constraint_vocab: reasoning requires </think> token",
    "constraint_vocab: the library refused the vocabulary",
    "constraint_vocab: the tokenizer file does not open",
    "constraint_vocab: the tokenizer file is not JSON",
    "conversation-cache-exact-retry must be 0 or 1",
    "core parts need more than 8 rows",
    "decode_checkpoint_interval must be 0 or a multiple of 64",
    "decode_checkpoint_interval requires unified paged KV",
    "dflash requires a directory path",
    "distribution has no finite positive mass",
    "draft selection must contain comma-separated integers",
    "draft-adapt must be 0 or 1",
    "draft-blocks file could not be read",
    "draft-blocks file is empty",
    "draft-blocks file is larger than 64 KiB",
    "draft-blocks file must be a regular file",
    "draft-blocks must be an absolute file path",
    "draft-blocks needs sorted unique block IDs in the vocabulary",
    "draft_adapt must be 0 or 1",
    "draft_adapt must be 0 or 1; 1 requires the 64k head",
    "draft_detail must be 0 or 1",
    "draft_head must be full or 64k",
    "draft_q must be finite and in [0,1]",
    "dry_allowed_length must be in [1, 64]",
    "dry_base must be in [1, 4]",
    "dry_min_distinct must be in [1, 64]",
    "dry_min_matches must be in [1, 4]",
    "dry_multiplier must be in [0, 10]",
    "dry_penalty_cap must be in [0, 64]",
    "dry_range must be in [0, 8192]",
    "duplicate batch command field",
    "duplicate batch option",
    "duplicate constraint field",
    "duplicate serve option",
    "duplicate thinking_dry field",
    "each batch prompt and output must fit --ctx",
    "empty logits or mismatched token mapping",
    "empty or mismatched distribution",
    "engine returned an invalid token ID",
    "engine returned no prompt prediction",
    "engine returned the wrong batch width",
    "engine returned the wrong verify width",
    "engine returned wrong prefill_batch width",
    "every image token must be the image pad ID",
    "fit must be auto or off",
    "forward length overflow",
    "frequency_penalty must be in [-2, 2]",
    "grouped proposal count does not match",
    "head policy needs positive tokens and finite time",
    "host-reserve-mib must be an integer in [1024,131072]",
    "image digest must be 64 hex characters",
    "image integer out of range",
    "image path must be absolute and at most 4096 bytes",
    "image sides must be multiples of 32 within 4194304 pixels",
    "images must be ordered, disjoint, and inside the prompt",
    "incorrect shortlist packet width",
    "interleaved prefill cannot decode its own request",
    "interleaved prefill needs a layer interval and a sink",
    "interleaved prefill requires its request ID, other unique decoders, and every",
    "invalid PD reservation fields",
    "invalid PD reservation mtp",
    "invalid PD reservation rows",
    "invalid PD ticket",
    "invalid batch context or stream count",
    "invalid batch request sampling, token IDs, or context bounds",
    "invalid batch size, chunk, output count, or context (maximum 1048576)",
    "invalid conversation snapshot admission",
    "invalid conversation snapshot position",
    "invalid distribution IDs or weights",
    "invalid generation number",
    "invalid generation request; check prompt IDs, output length, chunk, spec, and context",
    "invalid paged prefix retained state",
    "invalid sampled draft head",
    "invalid sampled generation request; check sampling, IDs, lengths, and context",
    "invalid sampling logit count",
    "invalid sampling logit rows",
    "invalid tool delimiter prefix length",
    "invalid verification limits",
    "kv_pool_release takes only target_segments",
    "kv_pool_status takes no fields",
    "lookup history does not match the emitted tokens",
    "lookup minimum must be positive",
    "loop pass banks are busy; wait for an active looped request to finish",
    "loop_passes exceeds available loop pass banks",
    "loop_passes must be in [0, 8]",
    "loop_passes value is not supported by this engine",
    "looped prompt and max_tokens exceed the configured loop_ctx limit",
    "lora requires a directory path",
    "max_rows_per_bucket must be >= 0",
    "min_p must be in [0, 1]",
    "missing paired MTP state for PD resume",
    "model logits have no finite value",
    "mtp-window must be in [0,262144]",
    "mtp_prefix must be in [0,262144]",
    "multi-token tool delimiters are not supported by this engine",
    "native PD is disabled",
    "native PD requires a conversation cache",
    "negative token mapping",
    "nested verification pass",
    "no encoder work is pending",
    "no free sequence slot holds this request; retry after a close",
    "nonempty prompt and positive max_tokens must fit the configured context",
    "nonfinite model logits",
    "not enough device memory for the MTP cache at start; reduce --ctx, or stop other programs that use memory",
    "not enough device memory for the MTP cache at start; reduce --streams or --ctx, or stop other programs that use memory",
    "not enough device memory for the MTP cache; reduce the context, or use --spec 0 in gen",
    "open requires a positive request ID and an explicit spec request",
    "packed verify rows must be 8 to 32",
    "paged KV max_slots must be in [1,16]",
    "penalized request without a penalty history",
    "penalty history has no such output token",
    "penalty prompt boundary is outside the IDs",
    "penalty token is outside the logits row",
    "penalty token is outside the vocabulary",
    "penalty_prompt must be -1 or a prompt length",
    "ping takes no fields",
    "prefill cut buffer is too small",
    "prefill cut needs a position after its window start",
    "prefill interval must be 1 to 47 layers",
    "prefill_batch contains a duplicate or non-prefilling request",
    "prefill_batch must contain one to sixteen active requests",
    "prefix cache restored the whole prompt",
    "presence_penalty must be in [-2, 2]",
    "prompt and max_tokens exceed the RoPE mode limit of this engine",
    "prompt token IDs must be in [0,248320)",
    "proposal has no draft probability",
    "repetition_penalty must be in [0.01, 2]",
    "replay must equal the retained pending prefix from the previous forward",
    "request ID must be unique and positive",
    "request ablate/loop_passes fields disagree with request.addons",
    "request exceeds the serve JSON-line limit",
    "request integer exceeds the supported range",
    "request is not active",
    "request is not waiting for prefill",
    "rope must be plain, yarn2 or yarn4 and hold the request in a mode of this engine",
    "sequence slot generation limit reached; restart the worker",
    "serve cache and prefill settings exceed their supported ranges",
    "serve options must contain complete numeric values",
    "serve options need a value after each switch",
    "session replay needs --conversation-cache-mib",
    "session replay needs a generated tail with target state or full MTP rows",
    "session-replay must be 0 or 1",
    "shared_prefix_tokens must be inside the prompt",
    "short slots must be allocated after the full-context slots",
    "short slots need 1..slots-1 slots and a context below the full context",
    "short streams need 1..streams-1 slots and a short context below --ctx",
    "slot capacity below its class",
    "slot checkpoint buffer is too small",
    "slot frontier resume needs a grid point with no pending rows",
    "slot resume must keep the resident tail",
    "slot-checkpoints must be 0 or 1",
    "slot-resume must be 0 or 1",
    "snapshot MTP position needs an allocated MTP cache",
    "snapshot byte range",
    "snapshot cache layout or MTP presence changed",
    "snapshot needs an owned stream and request stacks",
    "snapshot overlaps the new MTP warmup window",
    "snapshot raw cache layout changed",
    "snapshot spans do not cover the snapshot bytes",
    "snapshot state layout changed",
    "snapshot target logit shape changed",
    "spec must be in [0,8)",
    "spec step returned no tokens",
    "spec_step needs an active speculative request after prefill",
    "specify either tool_start_id/tool_end_id or tool_start_ids/tool_end_ids, not both",
    "speculative acceptance returned no tokens",
    "speculative draft state does not match the emitted tokens",
    "speculative proposal does not fit its row cap",
    "stage position must be at most 4096",
    "stage read must be 0 or 1",
    "stage requires a request and no request ID",
    "state disk: cannot read the engine binary",
    "state-dir must be an absolute directory path",
    "state-dir needs --session-replay 1 and a conversation cache",
    "state-disk-fork must be 0 or 1",
    "state-disk-fork needs --state-dir",
    "state-disk-gib must be in [1,65536]",
    "state-disk-gib, state-disk-write-gib-per-day and state-disk-write-delay-ms need --state-dir",
    "state-disk-ladder must be 0 or 1",
    "state-disk-ladder needs --state-dir",
    "state-disk-max-temp-c must be a non-negative integer",
    "state-disk-max-temp-c needs --state-dir",
    "state-disk-write-delay-ms must be in [0,60000]",
    "state-disk-write-gib-per-day must be in [0,65536] or unlimited",
    "static layout byte count overflow",
    "static layout geometry is invalid",
    "static layout is empty",
    "std::bad_alloc",
    "step, verify_step, and prefill_batch require unique positive request IDs",
    "stop IDs must be in [0,248320)",
    "target_segments must be in [0,256]",
    "temperature must be finite and nonnegative",
    "tenant must be 64 hex characters",
    "the EXL3 output projection of the layer has no input scale (suh)",
    "the extended ablation sites do not combine with CRUCIBLE_LOOP_ADAPTER",
    "the request's RoPE mode does not match its state tenant",
    "the request's addons do not match its state tenant",
    "this engine does not support the requested addons",
    "this engine runs packed verify passes of at most 8 rows",
    "this engine runs without the vision tower; start serve with --vision 1",
    "this engine serves no LoRA or steering addons",
    "this engine serves no YaRN requests",
    "this engine serves no ablated requests",
    "this engine serves no looped requests",
    "this engine serves no named ablate_id addons",
    "this engine serves no named loop_id addons",
    "this worker decodes a speculative request only with spec_step",
    "this worker has no packed verification",
    "token integer exceeds the supported range",
    "tool token delimiter sequences must have 1 to 16 token IDs",
    "tool_sampling requires distinct tool delimiter sequences",
    "top_k must be in [0, vocabulary]",
    "top_logprobs is not supported with phase sampling",
    "top_logprobs must be 0 to 20 and needs max_tokens 1 and temperature 0",
    "top_p must be in [0, 1]",
    "unknown batch command field",
    "unknown constraint field; check the serve protocol documentation",
    "unknown image field",
    "unknown request field; check the serve protocol documentation",
    "unknown serve option",
    "unknown thinking_dry field; check the serve protocol documentation",
    "unsupported batch option",
    "unsupported raw cache layout",
    "use one prompt source; --batch-list sets the stream count",
    "verification prefix changed after validation",
    "verification requires native stack layout",
    "verification span exceeds its request context",
    "verification spans exceed the row limits",
    "verification streams must be valid and distinct",
    "verification token is out of range",
    "verify pass returned too few rows",
    "verify step contains a duplicate or inactive request",
    "verify step must contain one to sixteen active requests",
    "vision is not enabled",
    "vision must be 0 or 1",
    "vision scratch accounting",
    "vision slice 0 needs the pixels",
    "vision slice out of range",
    "zero-prefix rollback is unsupported; retain at least one verification row",
];

/// BUILT: texts that the engine builds from a closed set of values (rope_mode.h CheckRopeContext).
fn is_built(text: &str) -> bool {
    const HINT: &str = " (a context above 262144 needs CRUCIBLE_ROPE_MODE=yarn:F or auto:F with 262144*F >= ctx)";
    ["serve context", "context"].iter().any(|what| {
        [(262144, 2), (524288, 2), (1048576, 1)].iter().any(|(cap, hints)| {
            ["", HINT][..*hints].iter().any(|hint| text == format!("{what} must be an integer in [1,{cap}]{hint}"))
        })
    })
}

/// _SUFFIX: [A-Za-z_][A-Za-z0-9_]{0,39}, a name, never a number such as a token ID.
fn is_name(text: &str) -> bool {
    let bytes = text.as_bytes();
    (1..=40).contains(&bytes.len())
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

/// loggable(text): the text when the engine's fixed set has it, else "other". None stands for a value that is not a
/// str.
pub fn loggable(text: Option<&str>) -> &str {
    let Some(text) = text else { return "other" };
    if KNOWN.binary_search(&text).is_ok() || is_built(text) {
        return text;
    }
    if PREFIXES.iter().any(|prefix| text.strip_prefix(prefix).is_some_and(is_name)) {
        return text;
    }
    "other"
}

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

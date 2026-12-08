//! Per-request looped-layer names, validation limits, and pooled pass-bank helpers.
use crate::dict;
use crucible_chat::Dict;

pub const LOOPED_SUFFIX: &str = "-looped";
pub const REQUEST_FIELD: &str = "crucible_loop";
pub const PASSES_FIELD: &str = "crucible_loop_passes";
pub const ENGINE_FIELD: &str = "loop_passes";
pub const READY_FIELD: &str = "loop_request";
pub const READY_MAX_PASSES_FIELD: &str = "loop_max_passes";
pub const READY_PASS_BANKS_FIELD: &str = "loop_pass_banks";
pub const READY_CTX_FIELD: &str = "loop_ctx";
pub const DEFAULT_LOOP_PASSES: i64 = 2;
pub const MAX_LOOP_PASSES: i64 = 8;
pub const MAX_LOOP_PASS_BANKS: i64 = 56;
pub const MIN_LOOP_CTX: i64 = 128;
pub const MAX_LOOP_CTX: i64 = 1048576;
pub const NO_REQUEST_MODE: &str = "The looped mode needs an engine that serves looped requests on demand \
(CRUCIBLE_LOOP_ADAPTER=...,mode=request). This engine serves the stock model only.";

/// Extra pass banks leased by a request with `loop_passes` total passes.
/// Stock (0 or 1 pass) leases 0 banks; T >= 2 leases T - 1 extra pass banks.
pub fn passes_to_banks(loop_passes: i64) -> i64 {
    if loop_passes >= DEFAULT_LOOP_PASSES {
        loop_passes - 1
    } else {
        0
    }
}

/// Minimal convenience `-looped` aliases (orthogonal to `-abliterated` and `crucible_ablate`).
pub fn looped_names(model: &str, model_name: &str) -> Vec<String> {
    let mut names = vec![format!("{model}{LOOPED_SUFFIX}")];
    if !model_name.is_empty() && model_name != model {
        names.push(format!("{model_name}{LOOPED_SUFFIX}"));
    }
    names
}

/// Engine wire fields for one request's loop count; stock requests emit nothing so payloads stay byte-identical.
pub fn engine_fields(loop_passes: i64) -> Dict {
    if loop_passes >= DEFAULT_LOOP_PASSES {
        dict! { ENGINE_FIELD => loop_passes }
    } else {
        Dict::new()
    }
}

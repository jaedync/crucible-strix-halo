//! server/ablation.py: per-request ablation names and fields.
pub const ABLATED_SUFFIX: &str = "-abliterated";
pub const REQUEST_FIELD: &str = "crucible_ablate";
pub const ENGINE_FIELD: &str = "ablate";
pub const READY_FIELD: &str = "ablate_request";
pub const NO_REQUEST_MODE: &str = "The ablated mode needs an engine that serves ablated requests on demand \
(CRUCIBLE_ABLATE_MODE=request). This engine serves the stock model only.";

pub fn ablated_names(model: &str, model_name: &str) -> Vec<String> {
    let mut names = vec![format!("{model}{ABLATED_SUFFIX}")];
    if !model_name.is_empty() && model_name != model {
        names.push(format!("{model_name}{ABLATED_SUFFIX}"));
    }
    names
}

//! Resolve explicit cache markers before submitting the first job of a turn.
use super::{ints, Dict, Request, Res, Service};
use std::time::Instant;

/// A lookup can run without finding any usable offsets. Only a skipped lookup has no duration.
pub(super) fn resolve(
    service: &Service,
    request: &Request,
    prompt_ids: &[i64],
    options: &mut Dict,
) -> Res<Option<f64>> {
    if request.cache_breakpoints.is_empty()
        || request.cache_control == "bypass"
        || !service.tokenizer.has("cache_breakpoint_tokens")
    {
        return Ok(None);
    }
    let start = Instant::now();
    let offsets = service.tokenizer.cache_breakpoint_tokens(request, prompt_ids)?;
    let seconds = start.elapsed().as_secs_f64();
    if !offsets.is_empty() {
        options.insert("cache_breakpoints".into(), ints(&offsets));
    }
    Ok(Some(seconds))
}

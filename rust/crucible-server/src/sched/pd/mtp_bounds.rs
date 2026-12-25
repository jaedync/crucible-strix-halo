//! MTP warmup capacity bounds shared by PD routing and producer payload validation.
//! Mirrors `MtpSlotRows` and `PdMtpWarmupFits` in `engine/runtime/draft_warmup.h` and `engine/serve/batch_mtp_history.h`.

pub(super) fn parse_cli_usize(options: &[String], flag: &str) -> Option<usize> {
    let prefix = format!("{flag}=");
    let mut value = None;
    let mut i = 0;
    while i < options.len() {
        if options[i] == flag {
            if let Some(next) = options.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                value = Some(next);
            }
            i += 2;
        } else if let Some(rest) = options[i].strip_prefix(&prefix) {
            if let Ok(parsed) = rest.parse::<usize>() {
                value = Some(parsed);
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    value
}

pub(super) fn mtp_slot_rows(context: usize, window: usize) -> usize {
    const OUTPUT_ROWS: usize = 32_768 + 256;
    let max_window = crate::api::MAX_MTP_WINDOW as usize;
    if window == 0 {
        context
    } else {
        context.min(window.saturating_add(OUTPUT_ROWS.min(max_window.saturating_sub(window))))
    }
}

pub(super) fn mtp_warmup_span(prompt_rows: usize, mtp_prefix: i64) -> usize {
    let limit = usize::try_from(mtp_prefix).unwrap_or(0);
    if limit > 0 && prompt_rows > limit { limit } else { prompt_rows }
}

pub(super) fn mtp_warmup_fits(prompt_rows: usize, mtp_prefix: i64, mtp_rows: Option<usize>) -> bool {
    if !(0..=crate::api::MAX_MTP_WINDOW).contains(&mtp_prefix) {
        return false;
    }
    match mtp_rows {
        Some(rows) => rows > 0 && mtp_warmup_span(prompt_rows, mtp_prefix) <= rows,
        None => true,
    }
}

pub(super) fn router_mtp_rows(mtp_enabled: bool, options: &[String]) -> Option<usize> {
    if !mtp_enabled {
        return None;
    }
    let ctx = parse_cli_usize(options, "--ctx");
    let window = parse_cli_usize(options, "--mtp-window");
    match (ctx, window) {
        (Some(c), Some(w)) => Some(mtp_slot_rows(c, w)),
        (None, Some(w)) if w > 0 => Some(mtp_slot_rows(crate::api::MAX_MTP_WINDOW as usize, w)),
        (Some(c), None) => Some(c),
        _ => None,
    }
}

pub(super) fn producer_mtp_rows(ready_ctx: Option<usize>, args: &[String], default_window: usize) -> Option<usize> {
    let ctx = ready_ctx.or_else(|| parse_cli_usize(args, "--ctx"));
    let window = parse_cli_usize(args, "--mtp-window").unwrap_or(default_window);
    match (ctx, window) {
        (Some(c), w) => Some(mtp_slot_rows(c, w)),
        (None, 0) => None,
        (None, w) => Some(mtp_slot_rows(crate::api::MAX_MTP_WINDOW as usize, w)),
    }
}

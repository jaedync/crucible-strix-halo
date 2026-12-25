//! server/metrics.py: the crucible_turn line of a turn (finalize, turn_line, request_line) and its field groups
//! (_cache_fields, struct_fields, _miss_reason, _drop_unequal_classes, _closed_classes).
//!
//! A turn is the dict of the backend's job (new_turn and the worker's counters), an event the engine's dict (done,
//! opened). Both keep the Python dict form, because the HTTP path reads them from the backend as they are.
//!
//! Where metrics.py lets a TypeError of a malformed counter out of request_line or turn_line (a value that no backend
//! writes), the port takes the value as missing and still writes the line.
use crate::metrics::client_value;
use crate::metrics_draft::draft_fields;
use crate::metrics_load::load_fields;
use crate::metrics_py::{
    add, eq, get, in_words, is_count, is_int, is_number, is_true, item, list_of, max2, mul, round4, span, sub, sum, Py,
    PyErr,
};
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::qwen4::py_str;
use crucible_chat::thinking::ThinkCap;
use crucible_chat::{Dict, Value};

/// CACHE_INT_FIELDS: cache visibility from the engine's done event (batch serve).
pub const CACHE_INT_FIELDS: [&str; 21] = [
    "cache_saved_tokens",
    "cache_tail_tokens",
    "cache_entries",
    "cache_bytes",
    "cache_evictions",
    "host_free_mib",
    "slot_context",
    "cache_pinned_bytes",
    // Board 364: the state nearest to a miss and how much of it the prompt repeats.
    "closest_shared_tokens",
    // Board 426: per-tier lookups, hits and reused tokens (slot, host, disk), cumulative.
    "cache_slot_lookups",
    "cache_slot_hits",
    "cache_slot_tokens",
    "cache_host_lookups",
    "cache_host_hits",
    "cache_host_tokens",
    "cache_disk_lookups",
    "cache_disk_hits",
    "cache_disk_tokens",
    // Y2: YaRN opens and Way A crossings, cumulative.
    "rope_yarn_opens",
    "rope_crossings",
    "rope_crossing_tokens",
];
/// ROPE_WORDS
pub const ROPE_WORDS: [&str; 3] = ["plain", "yarn2", "yarn4"];
/// MISS_REASONS: the engine's fixed miss causes plus ssd_read_failed.
pub const MISS_REASONS: [&str; 16] = [
    "none",
    "bypass",
    "too_short",
    "new",
    "diverged",
    "evicted",
    "not_saved",
    "above_limit",
    "above_prompt",
    "off_grid",
    "schedule",
    "rows",
    "tail",
    "empty",
    "unknown",
    "ssd_read_failed",
];
/// CLOSEST_OUTCOMES
pub const CLOSEST_OUTCOMES: [&str; 3] = ["all", "prompt_differs", "reply_differs"];
/// LEDGER_INT_FIELDS: the miss ledger's numbers (start plan B1a).
pub const LEDGER_INT_FIELDS: [&str; 4] =
    ["best_shared_tokens", "disk_shared_tokens", "resume_gap_tokens", "slots_durable"];
/// LEDGER_WORDS: the miss ledger's closed word sets, in the order of the Python dict.
pub const LEDGER_WORDS: [(&str, &[&str]); 4] = [
    ("best_tier", &["slot", "point", "host", "disk", "lost", "none"]),
    (
        "lost_cause",
        &["none", "new", "handover", "evict", "idle", "budget", "spill", "stop", "switch", "undo", "unknown"],
    ),
    ("resume_tier", &["slot", "point", "host", "disk", "block", "none"]),
    ("resume_point", &["frontier", "pre", "start", "end", "grid", "header", "tail", "none"]),
];
/// STRUCT_FIELDS: the done event's constraint counters.
pub const STRUCT_FIELDS: [&str; 6] = ["tokens", "refusals", "cut_drafts", "fallback_us", "compile_us", "cache_hit"];
/// CLASS_KEYS
pub const CLASS_KEYS: [&str; 3] = ["think_tokens", "tool_tokens", "answer_tokens"];

/// finalize(turn, event): usage.crucible_metrics. A metrics fault must not stop the worker, so it yields None.
pub fn finalize(turn: &Dict, event: &Dict) -> Option<Dict> {
    // Isolate a bad measurement so strict replies and turn logs retain the other fields.
    let mut fields = finalize_fields(turn, event).ok()?;
    for value in fields.values_mut() {
        if !crate::metrics::finite(value) {
            *value = Value::Null;
        }
    }
    Some(fields)
}

/// _finalize
fn finalize_fields(turn: &Dict, event: &Dict) -> Py<Dict> {
    let cached = event.get("cached_tokens");
    let mut label = Value::Null;
    if is_int(cached) {
        let cached = cached.unwrap_or(&Value::Null);
        label = if eq(cached, &Value::Int(0)) {
            Value::str("miss")
        } else {
            let class = event.get("cache_class").cloned().unwrap_or(Value::str("session"));
            Value::Str(format!("hit_{}", py_str(&class)))
        };
        // G15: the restored state is the previous turn's decode-time tail, not a bulk prompt state.
        if cached.truthy() && is_true(event, "session_replay") {
            label = Value::str("hit_replay");
        }
    }
    let restore = event.get("restore_seconds");
    let mut prefill =
        if item(turn, "chunk_count")?.truthy() { item(turn, "prefill_sum")?.clone() } else { Value::Null };
    if prefill.is_null() && is_number(event.get("prefill_seconds")) {
        prefill = Value::Float(crate::metrics_py::as_float(&get(event, "prefill_seconds"))?);
    }
    let times = ["t_submit", "t_admit", "t_first_gpu", "t_prefill_end", "t_first_token", "t_done"];
    let mut fields = Dict::new();
    fields.insert("request_id".into(), item(turn, "request_id")?.clone());
    fields.insert("session_label".into(), label);
    fields.insert("queued".into(), item(turn, "queued")?.clone());
    for key in times {
        fields.insert(key.into(), item(turn, key)?.clone());
    }
    let t = |key: &str| fields.get(key).cloned();
    let queue = span(t("t_first_gpu").as_ref(), t("t_submit").as_ref())?;
    let post_prefill = span(t("t_first_token").as_ref(), t("t_prefill_end").as_ref())?;
    // Everything from t_first_gpu to t_prefill_end that is not a prefill chunk: the open command and other sessions'
    // chunks and steps. TTFT = queue + prefill + between_chunks + post_prefill.
    let gpu_span = span(t("t_prefill_end").as_ref(), t("t_first_gpu").as_ref())?;
    let between = if prefill.is_null() || gpu_span.is_null() {
        Value::Null
    } else {
        let end = sub(&get(&fields, "t_prefill_end"), &get(&fields, "t_first_gpu"))?;
        max2(Value::Float(0.0), sub(&end, &prefill)?)?
    };
    fields.insert("queue_s".into(), queue);
    fields.insert("restore_s".into(), if is_number(restore) { get(event, "restore_seconds") } else { Value::Null });
    fields.insert("prefill_s".into(), prefill);
    fields.insert("post_prefill_s".into(), post_prefill);
    fields.insert("between_chunks_s".into(), between);
    fields.insert("restored_tokens".into(), if is_int(cached) { get(event, "cached_tokens") } else { Value::Null });
    let prefill_tokens = if is_int(event.get("prefill_tokens")) { get(event, "prefill_tokens") } else { Value::Null };
    fields.insert("prefill_tokens".into(), prefill_tokens);
    fields.insert("prompt_tokens".into(), get(event, "prompt_tokens"));
    fields.insert("completion_tokens".into(), get(event, "completion_tokens"));
    let chunks = list_of(item(turn, "prefill_chunks")?)?
        .iter()
        .map(|chunk| list_of(chunk).map(Value::List))
        .collect::<Py<Vec<Value>>>()?;
    fields.insert("prefill_chunks".into(), Value::List(chunks));
    fields.insert("prefill_chunk_count".into(), item(turn, "chunk_count")?.clone());
    let memory = match event.get("memory") {
        Some(m @ Value::Dict(_)) => m.clone(),
        _ => Value::Null,
    };
    fields.insert("memory".into(), memory);
    Ok(fields)
}

/// type(value) in (int, float) and not isinstance(value, bool) and value >= 0: float(value).
fn non_negative_float(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Int(i)) if *i >= 0 => Some(*i as f64),
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => Some(*f),
        Some(Value::Big(b)) if !b.starts_with('-') => b.parse::<f64>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

/// _cache_fields(event): the cache fields of the done event. A word outside its closed set is dropped.
pub fn cache_fields(event: &Dict) -> Dict {
    let mut fields = Dict::new();
    for key in CACHE_INT_FIELDS {
        if is_int(event.get(key)) {
            fields.insert(key.into(), get(event, key));
        }
    }
    if let Some(Value::Str(s)) = event.get("cache_save_refused") {
        fields.insert("cache_save_refused".into(), Value::str(s));
    }
    // The miss diagnosis (board 364): a closed set of words, so no request text can reach the line.
    let words: [(&str, &[&str]); 3] =
        [("miss_reason", &MISS_REASONS), ("rope", &ROPE_WORDS), ("closest_outcome", &CLOSEST_OUTCOMES)];
    for (key, set) in words {
        if in_words(event.get(key), set) == Ok(true) {
            fields.insert(key.into(), get(event, key));
        }
    }
    for key in LEDGER_INT_FIELDS {
        if is_count(event.get(key)) {
            fields.insert(key.into(), get(event, key));
        }
    }
    for (key, set) in LEDGER_WORDS {
        if in_words(event.get(key), set) == Ok(true) {
            fields.insert(key.into(), get(event, key));
        }
    }
    // restore_s: the time from the open to the state in the slot; handover_drain_s: the time that the open waited
    // for the disk writer.
    for (source, key) in
        [("restore_seconds", "restore_s"), ("handover_drain_s", "handover_drain_s"), ("closest_age_s", "closest_age_s")]
    {
        if let Some(f) = non_negative_float(event.get(source)) {
            fields.insert(key.into(), Value::Float(f));
        }
    }
    // A count from the opened event comes with no cache class (request_line): replay_hit is then unknown, not false.
    if is_int(event.get("cached_tokens")) && !event.get("cache_class_unknown").is_some_and(Value::truthy) {
        let hit = get(event, "cached_tokens").truthy() && is_true(event, "session_replay");
        fields.insert("replay_hit".into(), Value::Bool(hit));
    }
    // slot_resume: no host restore; checkpoint_resume: an in-slot checkpoint; frontier_copy: a copy of another
    // slot's Frontier point; end_resume: the whole prompt from an End point with outputs.
    for key in ["slot_resume", "checkpoint_resume", "frontier_copy", "end_resume"] {
        if is_true(event, key) {
            fields.insert(key.into(), Value::Bool(true));
        }
    }
    fields
}

/// struct_fields(event): struct_* fields of a constrained job's done event; {} for any other event.
pub fn struct_fields(event: &Dict) -> Dict {
    let mut fields = Dict::new();
    if let Some(Value::Dict(counts)) = event.get("constraint") {
        for key in STRUCT_FIELDS {
            if is_count(counts.get(key)) {
                fields.insert(format!("struct_{key}"), get(counts, key));
            }
        }
    }
    fields
}

/// _miss_reason(fields): ssd_read_failed wins for a turn that cached nothing after a failed disk read.
fn miss_reason(fields: &mut Dict) {
    if fields.contains_key("miss_reason")
        && fields.get("cached_tokens").is_some_and(|v| eq(v, &Value::Int(0)))
        && fields.get("state_disk").and_then(Value::as_str) == Some("failed")
    {
        fields.insert("miss_reason".into(), Value::str("ssd_read_failed"));
    }
}

/// _drop_unequal_classes(fields): leave the token classes out when they do not sum to completion_tokens.
fn drop_unequal_classes(fields: &mut Dict) {
    let total = fields.get("completion_tokens");
    let zero = Value::Int(0);
    let equal = is_int(total)
        && sum(CLASS_KEYS.iter().map(|key| fields.get(*key).unwrap_or(&zero)))
            .is_ok_and(|classes| eq(&classes, total.unwrap_or(&zero)));
    if !equal {
        for key in CLASS_KEYS {
            fields.shift_remove(key);
        }
    }
}

/// json.dumps({key: _round(value) ...}, allow_nan=False)
pub(crate) fn dumps_rounded(fields: &Dict) -> Option<String> {
    let rounded: Dict = fields.iter().map(|(k, v)| (k.clone(), round4(v))).collect();
    let options = DumpOptions { allow_nan: false, ..DumpOptions::python(true) };
    pyjson::dumps_with(&Value::Dict(rounded), &options).ok()
}

/// turn_line(summary, event, draft, load): one stderr line per finished turn for log collectors (the gateway).
/// draft: draft_fields() of the turn's jobs. load: load_fields() of the turn's jobs.
pub fn turn_line(summary: Option<&Dict>, event: &Dict, draft: Option<&Dict>, load: Option<&Dict>) -> String {
    let empty = Dict::new();
    let summary = summary.unwrap_or(&empty);
    let (first, submit, done) = (summary.get("t_first_token"), summary.get("t_submit"), summary.get("t_done"));
    let mut fields = Dict::new();
    fields.insert("request_id".into(), get(summary, "request_id"));
    fields.insert("prompt_tokens".into(), get(event, "prompt_tokens"));
    fields.insert("cached_tokens".into(), get(event, "cached_tokens"));
    fields.insert("prefill_tokens".into(), get(summary, "prefill_tokens"));
    fields.insert("completion_tokens".into(), get(event, "completion_tokens"));
    fields.insert("queue_s".into(), get(summary, "queue_s"));
    fields.insert("prefill_s".into(), get(summary, "prefill_s"));
    fields.insert("decode_s".into(), span(done, first).unwrap_or(Value::Null));
    fields.insert("ttft_s".into(), span(first, submit).unwrap_or(Value::Null));
    fields.insert("finish".into(), get(event, "finish_reason"));
    fields.insert("session_label".into(), get(summary, "session_label"));
    fields.extend(cache_fields(event));
    fields.extend(struct_fields(event));
    if let Some(draft) = draft {
        fields.extend(draft.clone());
    }
    if let Some(load) = load.filter(|load| !load.is_empty()) {
        fields.extend(load.clone());
    }
    miss_reason(&mut fields);
    drop_unequal_classes(&mut fields);
    match dumps_rounded(&fields) {
        Some(text) => format!("crucible_turn {text}"),
        // A log line must never stop the worker.
        None => {
            let mut short = Dict::new();
            short.insert("request_id".into(), crate::metrics::log_id(fields.get("request_id")));
            short.insert("error".into(), Value::str("unloggable metrics"));
            client_value(&mut short, fields.get("client_request_id"));
            format!("crucible_turn {}", crate::pyval::dumps_log(&Value::Dict(short)))
        }
    }
}

/// _opened(turn): the restore that the batch engine named in the job's opened event, or None (serial backend).
fn opened(turn: &Dict) -> Value {
    if is_int(turn.get("opened_cached")) {
        get(turn, "opened_cached")
    } else {
        Value::Null
    }
}

/// _chunk_rows(turn): the prompt rows that the job's chunks prefilled, or None when a chunk record is missing.
/// (A chunk shorter than three items raises IndexError in Python; here it is a missing record.)
fn chunk_rows(turn: &Dict) -> Value {
    let chunks: &[Value] = match turn.get("prefill_chunks") {
        Some(Value::List(items)) => items,
        _ => &[],
    };
    let count = turn.get("chunk_count");
    let rows: Option<Vec<&Value>> = chunks.iter().map(|c| c.as_list().and_then(|c| c.get(2))).collect();
    match (count, rows) {
        (Some(n), Some(rows))
            if n.truthy() && eq(n, &Value::Int(chunks.len() as i64)) && rows.iter().all(|r| is_int(Some(r))) =>
        {
            sum(rows).unwrap_or(Value::Null)
        }
        _ => Value::Null,
    }
}

/// _closed_classes: token classes of a closed think turn (the first job's tokens up to the close and the text the
/// server wrote are thinking; the continuation's tool call tokens are its own; the rest is answer).
fn closed_classes(first: &Dict, cont: &Dict, closed_at: i64, forced: i64, total: i64) -> Dict {
    let mut fields = Dict::new();
    if ![first, cont].iter().any(|t| t.contains_key("think_tokens") || t.contains_key("answer_tokens")) {
        return fields;
    }
    let Some(think) = closed_at.checked_add(forced) else { return fields };
    let tool = match cont.get("tool_tokens") {
        None => 0,
        Some(Value::Int(n)) => *n,
        Some(Value::Bool(b)) => i64::from(*b),
        Some(_) => return fields,
    };
    if !(0..=total).contains(&think) || !(0..=total - think).contains(&tool) {
        return fields;
    }
    fields.insert("think_tokens".into(), Value::Int(think));
    fields.insert("tool_tokens".into(), Value::Int(tool));
    fields.insert("answer_tokens".into(), Value::Int(total - think - tool));
    fields
}

/// A draft_live or event value as an event dict: None for a falsy value, an AttributeError for any other non-dict.
fn as_event(v: Option<&Value>) -> Py<Option<&Dict>> {
    match v {
        Some(Value::Dict(d)) => Ok(Some(d)),
        Some(other) if other.truthy() => Err(PyErr),
        _ => Ok(None),
    }
}

/// draft_fields of request_line's parts, None for a malformed counter.
fn turn_draft(parts: &[(&Dict, Option<&Value>)]) -> Option<Dict> {
    let events: Py<Vec<(Option<&Dict>, Option<&Dict>)>> =
        parts.iter().map(|(turn, event)| as_event(*event).map(|e| (Some(*turn), e))).collect();
    events.and_then(|parts| draft_fields(&parts)).ok().flatten()
}

/// request_line(first_turn, event, closed, cont_turn, cont_event): the crucible_turn line of a request whose think
/// block the server closed, or that the server logs itself.
///
/// Counts and finish are what the client sees, so the gateway joins the line to its row. The first job's times give
/// queue, prefill and TTFT. The continuation's own figures go in cont_* fields. cont: Some((cont_turn, closed,
/// cont_event)) for a closed think turn.
pub fn request_line(first: &Dict, event: &Dict, cont: Option<(&Dict, &ThinkCap, &Dict)>) -> String {
    let Some((cont_turn, closed, cont_event)) = cont else {
        let summary = finalize(first, event);
        let load = load_fields(&[first]);
        if event.get("event").and_then(Value::as_str) != Some("done") {
            // #92 LOW: the server cancelled the job before its done event (no room after the think cap, or a stop
            // string). Its opened event and its chunks still name the restore and the rows it prefilled.
            let mut summary = summary.unwrap_or_default();
            summary.insert("prefill_tokens".into(), chunk_rows(first));
            let mut event = event.clone();
            event.insert("cached_tokens".into(), opened(first));
            event.insert("cache_class_unknown".into(), Value::Bool(true));
            // Its last step counters (note_token) stand in for the done event's.
            let draft = turn_draft(&[(first, first.get("draft_live"))]);
            let line = turn_line(Some(&summary), &event, draft.as_ref(), Some(&load));
            let mut extra = Dict::new();
            if event.contains_key("think_closed_at") {
                extra.insert("think_closed_at".into(), get(&event, "think_closed_at"));
                extra.insert("think_closed_by".into(), get(&event, "think_closed_by"));
                extra.extend(written_counts(&event));
            }
            return if extra.is_empty() { line } else { merge_line(&line, extra).unwrap_or(line) };
        }
        let done = Value::Dict(event.clone());
        let draft = turn_draft(&[(first, Some(&done))]);
        return turn_line(summary.as_ref(), event, draft.as_ref(), Some(&load));
    };
    let mut fields = finalize(first, &Dict::new()).unwrap_or_default();
    fields.insert("prefill_tokens".into(), chunk_rows(first));
    fields.insert("t_done".into(), get(cont_turn, "t_done"));
    // The first job is cancelled before its done event: the cache after the turn is the continuation's report.
    let mut merged = event.clone();
    for key in CACHE_INT_FIELDS.iter().chain(&["cache_save_refused", "constraint"]) {
        if let Some(v) = cont_event.get(*key) {
            merged.insert((*key).into(), v.clone());
        }
    }
    merged.insert("cached_tokens".into(), opened(first));
    merged.insert("cache_class_unknown".into(), Value::Bool(true));
    let cont_value = Value::Dict(cont_event.clone());
    let draft = turn_draft(&[(first, first.get("draft_live")), (cont_turn, Some(&cont_value))]);
    let line = turn_line(Some(&fields), &merged, draft.as_ref(), Some(&load_fields(&[first, cont_turn])));
    let cont = finalize(cont_turn, cont_event).unwrap_or_default();
    let cont_span = span(cont_turn.get("t_first_token"), cont_turn.get("t_submit")).unwrap_or(Value::Null);
    let mut extra = Dict::new();
    extra.insert("think_closed_at".into(), Value::Int(closed.tokens));
    extra.insert("think_closed_by".into(), Value::str(closed.by));
    extra.insert("cont_request_id".into(), get(cont_turn, "request_id"));
    extra.insert("cont_prompt_tokens".into(), get(cont_event, "prompt_tokens"));
    extra.insert("cont_cached_tokens".into(), get(cont_event, "cached_tokens"));
    extra.insert("cont_prefill_tokens".into(), get(&cont, "prefill_tokens"));
    extra.insert("cont_completion_tokens".into(), get(cont_event, "completion_tokens"));
    let cont_ms =
        if cont_span.is_null() { Value::Null } else { mul(&Value::Int(1000), &cont_span).unwrap_or(Value::Null) };
    extra.insert("cont_ms".into(), cont_ms);
    // completion_tokens is what the client got: the first job's tokens, the close text that the server wrote at once,
    // and the continuation's tokens. decode_s spans the whole turn, so the engine's rate is generated_tokens / decode_s.
    let written = written_counts(event);
    if let (Some(Value::Int(total)), Some(Value::Int(forced))) =
        (event.get("completion_tokens"), written.get("forced_tokens"))
    {
        // The handler counted the text of each close. A reply can have more than one.
        if event.get("classes_known").is_some_and(Value::truthy) {
            extra.extend(closed_classes(first, cont_turn, closed.tokens, *forced, *total));
        }
        extra.extend(written);
    } else if let (Some(Value::Int(total)), Some(after_close @ Value::Int(_))) =
        (event.get("completion_tokens"), cont_event.get("completion_tokens"))
    {
        if let Ok(Value::Int(generated)) = add(&Value::Int(closed.tokens), after_close) {
            if (0..=*total).contains(&generated) {
                extra.insert("generated_tokens".into(), Value::Int(generated));
                extra.insert("forced_tokens".into(), Value::Int(total - generated));
                extra.extend(closed_classes(first, cont_turn, closed.tokens, total - generated, *total));
            }
        }
    }
    merge_line(&line, extra).unwrap_or(line)
}

/// generated_tokens and forced_tokens from the handler's own count of the text that it wrote; empty without the count.
fn written_counts(event: &Dict) -> Dict {
    match (event.get("completion_tokens"), event.get("forced_tokens")) {
        (Some(Value::Int(total)), Some(Value::Int(forced))) if (0..=*total).contains(forced) => crate::dict! {
            "generated_tokens" => total - forced, "forced_tokens" => *forced
        },
        _ => Dict::new(),
    }
}

/// json.loads(line.split(" ", 1)[1]) | extra, dumped again; None when Python raises TypeError or ValueError.
fn merge_line(line: &str, extra: Dict) -> Option<String> {
    let (_, text) = line.split_once(' ')?;
    let Ok(Value::Dict(mut merged)) = pyjson::loads(text) else { return None };
    merged.extend(extra.iter().map(|(k, v)| (k.clone(), round4(v))));
    let options = DumpOptions { allow_nan: false, ..DumpOptions::python(true) };
    pyjson::dumps_with(&Value::Dict(merged), &options).ok().map(|text| format!("crucible_turn {text}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn continuation_conserves_generated_and_forced_tokens(
            before in 0i64..1000,
            forced in 0i64..10,
            tools in 0i64..100,
            answer in 0i64..500,
        ) {
            let mut first = crate::metrics::new_turn_for(Value::Int(1));
            let mut cont = crate::metrics::new_turn_for(Value::Int(2));
            first.insert("think_tokens".into(), Value::Int(before));
            cont.insert("tool_tokens".into(), Value::Int(tools));
            let closed = ThinkCap { tokens: before, by: "budget" };
            let event = dict! {"completion_tokens" => before + forced + tools + answer};
            let next = dict! {"completion_tokens" => tools + answer};
            let line = request_line(&first, &event, Some((&cont, &closed, &next)));
            let v = pyjson::loads(line.strip_prefix("crucible_turn ").unwrap()).unwrap();
            for (key, expected) in [
                ("generated_tokens", before + tools + answer),
                ("forced_tokens", forced),
                ("think_tokens", before + forced),
                ("tool_tokens", tools),
                ("answer_tokens", answer),
                ("cont_request_id", 2),
            ] {
                prop_assert_eq!(crate::pyval::as_int(v.get(key)), Some(expected));
            }
        }

        #[test]
        fn chunk_times_preserve_gaps_and_rows(
            chunks in prop::collection::vec((0u16..10, 1u16..30,1i64..128), 1..12),
        ) {
            let mut turn = crate::metrics::new_turn();
            let (mut now, mut work, mut rows) = (0.0, 0.0, 0);
            turn.insert("t_first_gpu".into(), Value::Float(now));
            for (gap, duration, count) in chunks {
                let start = now + f64::from(gap);
                now = start + f64::from(duration);
                work += f64::from(duration);
                rows += count;
                crate::metrics::add_chunk(&mut turn, start, now, Some(count)).unwrap();
            }
            turn.insert("t_prefill_end".into(), Value::Float(now));
            let summary = finalize(&turn, &Dict::new()).unwrap();
            prop_assert_eq!(crate::pyval::as_f64(summary.get("prefill_s")), Some(work));
            prop_assert_eq!(crate::pyval::as_f64(summary.get("between_chunks_s")), Some(now - work));
            prop_assert_eq!(crate::pyval::as_int(Some(&chunk_rows(&turn))), Some(rows));
        }
    }

    /// The last job of a longer reply knows nothing about the jobs before it.
    #[test]
    fn the_handler_count_of_forced_tokens_wins_and_classes_need_two_jobs() {
        let first = dict! {"think_tokens" => 10};
        let cont = dict! {"tool_tokens" => 0, "answer_tokens" => 5};
        let closed = ThinkCap { tokens: 10, by: "loop_guard" };
        for known in [true, false] {
            let event = dict! {"completion_tokens" => 18, "forced_tokens" => 3, "classes_known" => known};
            let line = request_line(&first, &event, Some((&cont, &closed, &dict! {"completion_tokens" => 2})));
            let v = pyjson::loads(line.strip_prefix("crucible_turn ").unwrap()).unwrap();
            let int = |key: &str| crate::pyval::as_int(v.get(key));
            assert_eq!((int("generated_tokens"), int("forced_tokens")), (Some(15), Some(3)));
            let classes = (int("think_tokens"), int("answer_tokens"));
            assert_eq!(classes, if known { (Some(13), Some(5)) } else { (None, None) });
        }
    }

    #[test]
    fn invalid_closed_counts_cannot_overflow() {
        let first = dict! {"think_tokens" => 1};
        let turn = dict! {"tool_tokens" => i64::MAX};
        assert!(closed_classes(&first, &turn, 2, 0, 0).is_empty());
        assert!(closed_classes(&first, &turn, i64::MAX, 1, 1).is_empty());
    }

    #[test]
    fn cache_time_overflow_does_not_discard_valid_metrics() {
        let event = dict! {"restore_seconds" => f64::INFINITY, "cache_bytes" => 9};
        let line = turn_line(None, &event, None, None);
        assert!(line.contains(r#""cache_bytes": 9"#), "{line}");
        assert!(!line.contains("restore_s"));
    }

    #[test]
    fn bad_optional_memory_preserves_the_turn_identity() {
        let event = dict! {"memory" => dict! {"bytes" => f64::NAN}};
        let summary = finalize(&crate::metrics::new_turn_for(Value::Int(7)), &event).unwrap();
        assert!(summary["memory"].is_null());
        assert!(matches!(summary["request_id"], Value::Int(7)));
        crate::pyval::dumps_reply(&Value::Dict(summary)).unwrap();
    }

    #[test]
    fn invalid_timing_cannot_break_the_metrics_reply() {
        let event = dict! {"restore_seconds" => f64::INFINITY, "prefill_seconds" => f64::NAN};
        let fields = finalize(&crate::metrics::new_turn(), &event).unwrap();
        assert!(fields["prefill_s"].is_null());
        assert!(fields["restore_s"].is_null());
        crate::pyval::dumps_reply(&Value::Dict(fields)).unwrap();
    }
}

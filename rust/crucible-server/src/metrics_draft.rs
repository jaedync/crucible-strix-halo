//! server/metrics.py: the draft statistics of a turn (draft_fields, draft_position_fields, note_token) and the
//! crucible_decode lines (decode_line, final_decode_line, emit_turn) of the gateway's live drafts.
//! Counts only, never token IDs or text.
use crate::metrics::client_value;
use crate::metrics_py::{add, as_float, get, is_count, is_int, lt, min2, sub, sum, Py, PyErr};
use crate::metrics_turn::dumps_rounded;
use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};

/// ENGINE_DRAFT_FIELDS: the done event's counters of a speculative job.
pub const ENGINE_DRAFT_FIELDS: [&str; 3] = ["draft_proposed", "draft_accepted", "spec_steps"];
/// DRAFT_POSITIONS: draft positions K.
pub const DRAFT_POSITIONS: usize = 7;
/// DRAFT_LIST_FIELDS: counts by position 1..K and by draft length 0..K.
pub const DRAFT_LIST_FIELDS: [(&str, usize); 4] = [
    ("draft_pos_proposed", DRAFT_POSITIONS),
    ("draft_pos_tested", DRAFT_POSITIONS),
    ("draft_pos_accepted", DRAFT_POSITIONS),
    ("draft_len_hist", DRAFT_POSITIONS + 1),
];
/// DRAFT_RUN_BINS (engine/serve/draft_tally.h kDraftRunBins)
pub const DRAFT_RUN_BINS: usize = 9;
/// COPY_RUN_BINS: copy runs of the lookup rounds by length (engine/serve/draft_tally.h kCopyRunTop).
pub const COPY_RUN_BINS: usize = 6;
/// DRAFT_WIDE_LISTS: optional lists; an older engine does not write them.
pub const DRAFT_WIDE_LISTS: [(&str, usize); 5] = [
    ("draft_run_hist", DRAFT_RUN_BINS),
    ("draft_lookup_pos_proposed", DRAFT_POSITIONS),
    ("draft_lookup_pos_accepted", DRAFT_POSITIONS),
    ("draft_copy_run_hist", COPY_RUN_BINS),
    ("draft_copy_run_tokens", COPY_RUN_BINS),
];
/// DECODE_LINE_SECONDS: at most one live crucible_decode line a second for each decoding speculative turn.
pub const DECODE_LINE_SECONDS: f64 = 1.0;
/// DECODE_DRAFT_KEYS
pub const DECODE_DRAFT_KEYS: [&str; 3] = ["spec_rounds", "draft_proposed", "draft_accepted"];

/// _count_list(value, size): a list of size non-negative ints (a bool is not a count).
fn count_list(value: Option<&Value>, size: usize) -> bool {
    match value {
        Some(Value::List(items)) => items.len() == size && items.iter().all(|n| is_count(Some(n))),
        _ => false,
    }
}

/// The column sums of the named list of every event (zip(*lists)).
fn column_sums(events: &[&Dict], name: &str, size: usize) -> Py<Value> {
    let mut columns = Vec::with_capacity(size);
    for k in 0..size {
        let column: Vec<&Value> = events
            .iter()
            .map(|e| e.get(name).and_then(|l| l.as_list()).and_then(|l| l.get(k)))
            .collect::<Option<_>>()
            .ok_or(PyErr)?;
        columns.push(sum(column)?);
    }
    Ok(Value::List(columns))
}

/// Sum one complete set of fields across all jobs: either the full engine counters
/// or the verified acceptance positions and histogram. Never mix partial totals.
pub fn draft_position_fields(events: &[&Dict]) -> Dict {
    // A counter must never fail a request.
    position_fields(events).unwrap_or_default()
}

fn position_fields(events: &[&Dict]) -> Py<Dict> {
    let well_formed = |event: &&Dict| {
        DRAFT_LIST_FIELDS.iter().all(|(name, size)| count_list(event.get(*name), *size))
            && is_count(event.get("draft_passes"))
            && match event.get("draft_ms") {
                Some(Value::Int(n)) => (0..1_000_000_000_000).contains(n),
                Some(Value::Float(f)) => (0.0..1e12).contains(f),
                _ => false,
            }
    };
    if events.is_empty() {
        return Ok(Dict::new());
    }
    if !events.iter().all(well_formed) {
        // DSpark does not report rejected draft IDs, proposal depths or draft time.
        let mut fields = Dict::new();
        let accepted = [("draft_pos_accepted", DRAFT_POSITIONS), ("draft_accepted_hist", DRAFT_POSITIONS + 1)];
        if events.iter().all(|e| accepted.iter().all(|(key, n)| count_list(e.get(*key), *n))) {
            for (key, size) in accepted {
                fields.insert(key.into(), column_sums(events, key, size)?);
            }
        }
        return Ok(fields);
    }
    let mut fields = Dict::new();
    for (name, size) in DRAFT_LIST_FIELDS {
        fields.insert(name.into(), column_sums(events, name, size)?);
    }
    // The rounds whose drafts were lookup copies of the history: only when every event reports a count, so a sum
    // never mixes reported and missing jobs.
    if events.iter().all(|e| is_count(e.get("draft_lookup_rounds"))) {
        fields.insert("draft_lookup_rounds".into(), sum(events.iter().map(|e| &e["draft_lookup_rounds"]))?);
    }
    // Plan wide C: runs of full-accept rounds, and the lookup rounds by position. Each list on its own terms.
    for (name, size) in DRAFT_WIDE_LISTS {
        if events.iter().all(|e| count_list(e.get(name), size)) {
            fields.insert(name.into(), column_sums(events, name, size)?);
        }
    }
    fields.insert("draft_passes".into(), sum(events.iter().map(|e| &e["draft_passes"]))?);
    fields.insert("draft_ms".into(), Value::Float(as_float(&sum(events.iter().map(|e| &e["draft_ms"]))?)?));
    Ok(fields)
}

/// draft_fields(*parts): draft statistics of a turn from its jobs, (turn, done event or None) each, or None.
///
/// The engine's done event names a speculative job's counters (spec_steps, draft_proposed, draft_accepted). Without
/// them the batch worker's counts stand in: spec_rounds is the decode steps or passes that served the job, and
/// draft_accepted their tokens less one correction per round. The engine values count only when every job that
/// decoded reported them. A closed think turn's first job is cancelled before its done event: its last step counters
/// (note_token, draft_live) stand in. An Err is the TypeError that Python raises for a malformed counter.
pub fn draft_fields(parts: &[(Option<&Dict>, Option<&Dict>)]) -> Py<Option<Dict>> {
    let engine: Vec<bool> = parts
        .iter()
        .map(|(_, event)| event.is_some_and(|e| ENGINE_DRAFT_FIELDS.iter().all(|key| is_int(e.get(*key)))))
        .collect();
    let decoded = |turn: Option<&Dict>| turn.and_then(|t| t.get("spec_rounds")).is_some_and(Value::truthy);
    if engine.iter().any(|ok| *ok) && engine.iter().zip(parts).all(|(ok, (turn, _))| *ok || !decoded(*turn)) {
        let reported: Vec<&Dict> =
            engine.iter().zip(parts).filter(|(ok, _)| **ok).filter_map(|(_, (_, event))| *event).collect();
        let total = |key: &str| sum(reported.iter().map(|e| &e[key]));
        let mut fields = Dict::new();
        fields.insert("spec_rounds".into(), total("spec_steps")?);
        fields.insert("draft_accepted".into(), total("draft_accepted")?);
        fields.insert("draft_proposed".into(), total("draft_proposed")?);
        fields.extend(draft_position_fields(&reported));
        return Ok(Some(fields));
    }
    let counted: Vec<&Dict> = parts
        .iter()
        .filter_map(|(turn, _)| *turn)
        .filter(|turn| !turn.is_empty() && matches!(turn.get("spec_rounds"), Some(Value::Int(_) | Value::Big(_))))
        .collect();
    if counted.is_empty() {
        return Ok(None);
    }
    let rounds = sum(counted.iter().map(|t| &t["spec_rounds"]))?;
    let zero = Value::Int(0);
    let tokens = sum(counted.iter().map(|t| t.get("round_tokens").unwrap_or(&zero)))?;
    let accepted = sub(&tokens, &rounds)?;
    let mut fields = Dict::new();
    fields.insert("spec_rounds".into(), rounds);
    fields.insert("draft_accepted".into(), accepted);
    Ok(Some(fields))
}

/// note_token(turn, event): count one published token, and keep the cumulative draft counters that the first token
/// event of a speculative step carries (engine/serve/batch_session.h BatchStepDraftFields). Counters only.
pub fn note_token(turn: &mut Dict, event: &Dict) {
    if crate::metrics_load::increment(turn, "decode_tokens").is_err() {
        return; // A counter must never fail a request.
    }
    note_draft_counts(turn, event);
}

// A pressure pause can carry a final counter snapshot without a token.
pub(crate) fn note_draft_counts(turn: &mut Dict, event: &Dict) {
    if ENGINE_DRAFT_FIELDS.iter().all(|key| is_count(event.get(*key))) {
        let live: Dict = ENGINE_DRAFT_FIELDS.iter().map(|key| ((*key).to_string(), get(event, key))).collect();
        turn.insert("draft_live".into(), Value::Dict(live));
    }
}

/// _decode_text(fields): the crucible_decode line, or None when the values cannot be written.
fn decode_text(fields: &Dict) -> Option<String> {
    dumps_rounded(fields).map(|text| format!("crucible_decode {text}"))
}

/// A turn's draft_live as an event: None for a falsy value, an AttributeError for any other non-dict.
fn live(turn: &Dict) -> Py<Option<&Dict>> {
    match turn.get("draft_live") {
        Some(Value::Dict(d)) => Ok(Some(d)),
        Some(other) if other.truthy() => Err(PyErr),
        _ => Ok(None),
    }
}

/// True when the turn already holds the engine's live step counters. Those turns keep the draft-counter line.
pub fn has_live_drafts(turn: &Dict) -> bool {
    live(turn).ok().flatten().is_some_and(|d| ENGINE_DRAFT_FIELDS.iter().all(|key| is_count(d.get(*key))))
}

/// True when a live decode line may be written: the turn has a first token, no final line yet, and the
/// interval since the last matching line (or the first token) is at least `every`.
pub fn decode_line_due(owner: &Dict, live_drafts: bool, t: f64, every: f64) -> bool {
    if owner.get("decode_final").is_some_and(Value::truthy) {
        return false;
    }
    let start_value = get(owner, "t_first_token");
    if start_value.is_null() {
        return false;
    }
    let Ok(start) = as_float(&start_value) else { return false };
    let key = if live_drafts { "decode_line_t" } else { "decode_progress_t" };
    let last = owner.get(key).and_then(|v| as_float(v).ok()).unwrap_or(start);
    t - last >= every
}

/// Live decode progress for a turn that has no draft-counter line: plain decode, or an engine that does not
/// attach step counters to token events (NemoChonk). Fields: request_id, completion_tokens, elapsed_s, tok_s,
/// active_decoders. Counts only, never token IDs or text.
pub fn progress_decode_line(
    owner: &mut Dict,
    cont: Option<&Dict>,
    think_cap: Option<i64>,
    t: f64,
    every: f64,
    active_decoders: i64,
) -> Option<String> {
    progress_fields(owner, cont, think_cap, t, every, active_decoders).ok().flatten()
}

fn completion_count(owner: &Dict, cont: Option<&Dict>, think_cap: Option<i64>) -> Py<Value> {
    let zero = Value::Int(0);
    let mut done = match cont {
        None => owner.get("decode_tokens").unwrap_or(&zero).clone(),
        Some(turn) => {
            let first = owner.get("closed_count").or(owner.get("decode_tokens")).unwrap_or(&zero);
            add(first, turn.get("decode_tokens").unwrap_or(&zero))?
        }
    };
    if let Some(cap) = think_cap {
        done = min2(done, Value::Int(cap))?;
    }
    Ok(done)
}

fn progress_fields(
    owner: &mut Dict,
    cont: Option<&Dict>,
    think_cap: Option<i64>,
    t: f64,
    every: f64,
    active_decoders: i64,
) -> Py<Option<String>> {
    let start = get(owner, "t_first_token");
    let now = Value::Float(t);
    if owner.get("decode_final").is_some_and(Value::truthy)
        || start.is_null()
        || lt(&sub(&now, owner.get("decode_progress_t").unwrap_or(&start))?, &Value::Float(every))?
    {
        return Ok(None);
    }
    let done = completion_count(owner, cont, think_cap)?;
    if !is_count(Some(&done)) || !done.truthy() {
        return Ok(None);
    }
    let elapsed = sub(&now, &start)?;
    let elapsed_s = as_float(&elapsed).unwrap_or(0.0);
    if elapsed_s < 0.0 {
        return Ok(None);
    }
    let tokens = as_float(&done).unwrap_or(0.0);
    let tok_s = if elapsed_s > 0.0 { tokens / elapsed_s } else { 0.0 };
    let mut fields = Dict::new();
    fields.insert("request_id".into(), get(owner, "request_id"));
    fields.insert("completion_tokens".into(), done);
    fields.insert("elapsed_s".into(), elapsed);
    fields.insert("tok_s".into(), Value::Float(tok_s));
    fields.insert("active_decoders".into(), Value::Int(active_decoders.max(0)));
    client_value(&mut fields, owner.get("client_request_id"));
    let line = decode_text(&fields);
    if line.is_some() {
        owner.insert("decode_progress_t".into(), now);
    }
    Ok(line)
}

/// Last progress line of a turn that never wrote a draft-counter decode line.
pub fn final_progress_decode_line(turn_text: &str, owner: &Dict, active_decoders: i64) -> Option<String> {
    if owner.get("decode_final").is_some_and(Value::truthy) {
        return None;
    }
    if final_decode_line(turn_text, owner).is_some() {
        return None;
    }
    let text = turn_text.strip_prefix("crucible_turn ")?;
    let Ok(Value::Dict(fields)) = pyjson::loads(text) else { return None };
    let done = fields.get("completion_tokens")?;
    if !is_count(Some(done)) || !done.truthy() {
        return None;
    }
    let elapsed = fields.get("decode_s").cloned().unwrap_or(Value::Float(0.0));
    let elapsed_s = as_float(&elapsed).unwrap_or(0.0);
    if elapsed_s < 0.0 {
        return None;
    }
    let tokens = as_float(done).unwrap_or(0.0);
    let tok_s = if elapsed_s > 0.0 { tokens / elapsed_s } else { 0.0 };
    let mut line = Dict::new();
    line.insert("request_id".into(), get(&fields, "request_id"));
    line.insert("completion_tokens".into(), done.clone());
    line.insert("elapsed_s".into(), elapsed);
    line.insert("tok_s".into(), Value::Float(tok_s));
    line.insert("active_decoders".into(), Value::Int(active_decoders.max(0)));
    client_value(&mut line, fields.get("client_request_id"));
    decode_text(&line)
}

/// decode_line(job, t): the live crucible_decode line of a speculative turn after one of its decode steps, or None (no
/// speculation, no round yet, or less than DECODE_LINE_SECONDS since the turn's last line or its first token).
///
/// owner: the turn of the request's first job (job.after.turn, or job.turn for a job without after). cont: job.turn
/// of a think-cap continuation (job.after is set), else None. think_cap: job.think_cap. The continuation writes for its
/// first job: the same request_id and rate limit, the client's completion count (closed_count, then its own tokens),
/// and draft counts over both jobs, as request_line sums them. Sets owner["decode_line_t"] when it writes.
/// every: the module's DECODE_LINE_SECONDS (a test sets it lower, as the Python tests patch it).
pub fn decode_line(
    owner: &mut Dict,
    cont: Option<&Dict>,
    think_cap: Option<i64>,
    t: f64,
    every: f64,
) -> Option<String> {
    // A counter must never fail a request.
    decode_fields(owner, cont, think_cap, t, every).ok().flatten()
}

fn decode_fields(
    owner: &mut Dict,
    cont: Option<&Dict>,
    think_cap: Option<i64>,
    t: f64,
    every: f64,
) -> Py<Option<String>> {
    let start = get(owner, "t_first_token");
    let now = Value::Float(t);
    if !owner.get("speculative").is_some_and(Value::truthy)
        || owner.get("decode_final").is_some_and(Value::truthy)
        || start.is_null()
        || lt(&sub(&now, owner.get("decode_line_t").unwrap_or(&start))?, &Value::Float(every))?
    {
        return Ok(None); // decode_final: the final line is out (a stop string ends the client before its job)
    }
    let zero = Value::Int(0);
    let (draft, mut done) = match cont {
        None => {
            let draft = draft_fields(&[(Some(owner), live(owner)?)])?;
            (draft, owner.get("decode_tokens").unwrap_or(&zero).clone())
        }
        Some(turn) => {
            let draft = draft_fields(&[(Some(owner), live(owner)?), (Some(turn), live(turn)?)])?;
            let first = owner.get("closed_count").or(owner.get("decode_tokens")).unwrap_or(&zero);
            (draft, add(first, turn.get("decode_tokens").unwrap_or(&zero))?)
        }
    };
    if let Some(cap) = think_cap {
        done = min2(done, Value::Int(cap))?; // tokens past an armed cap are discarded, so the count stays monotonic
    }
    // A log parser needs draft_proposed: without the engine's step counters the turn writes no line.
    let Some(draft) = draft else { return Ok(None) };
    if !draft.get("spec_rounds").is_some_and(Value::truthy)
        || !draft.contains_key("draft_proposed")
        || !is_int(Some(&done))
    {
        return Ok(None);
    }
    let mut fields = Dict::new();
    fields.insert("request_id".into(), get(owner, "request_id"));
    fields.insert("completion_tokens".into(), done);
    for key in DECODE_DRAFT_KEYS {
        if let Some(v) = draft.get(key) {
            fields.insert(key.into(), v.clone());
        }
    }
    fields.insert("elapsed_s".into(), sub(&now, &start)?);
    client_value(&mut fields, owner.get("client_request_id"));
    let line = decode_text(&fields);
    if line.is_some() {
        owner.insert("decode_line_t".into(), now);
    }
    Ok(line)
}

/// final_decode_line(turn_text, owner): the last crucible_decode line of a speculative turn, with the values of its
/// crucible_turn line (decode_s is the elapsed time), or None for a turn without speculation, without a decode round
/// or without draft_proposed.
pub fn final_decode_line(turn_text: &str, owner: &Dict) -> Option<String> {
    if !owner.get("speculative").is_some_and(Value::truthy) {
        return None;
    }
    let text = turn_text.strip_prefix("crucible_turn ")?;
    let Ok(Value::Dict(fields)) = pyjson::loads(text) else { return None };
    match fields.get("spec_rounds") {
        Some(rounds @ (Value::Int(_) | Value::Big(_))) if rounds.truthy() && fields.contains_key("draft_proposed") => {}
        _ => return None,
    }
    let mut line = Dict::new();
    line.insert("request_id".into(), get(&fields, "request_id"));
    line.insert("completion_tokens".into(), get(&fields, "completion_tokens"));
    for key in DECODE_DRAFT_KEYS {
        if let Some(v) = fields.get(key) {
            line.insert(key.into(), v.clone());
        }
    }
    line.insert("elapsed_s".into(), get(&fields, "decode_s"));
    client_value(&mut line, fields.get("client_request_id"));
    decode_text(&line)
}

/// emit_turn(turn_text, owner): write a turn's crucible_turn line, after its final crucible_decode line. owner: the
/// turn's first job's turn; it gets decode_final, so no live line follows the final one.
pub fn emit_turn(turn_text: &str, owner: &mut Dict, emit: &mut dyn FnMut(&str)) {
    if let Some(decode) = final_decode_line(turn_text, owner) {
        owner.insert("decode_final".into(), Value::Bool(true));
        emit(&decode);
    }
    emit(turn_text);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn draft_columns_sum_only_complete_histograms(
            counts in prop::collection::vec(0i64..32, 1..6),
            index in 0usize..4,
        ) {
            let mut jobs: Vec<_> = counts
                .iter()
                .map(|&n| {
                    let mut fields = dict! {"draft_ms" => n as f64, "draft_passes" => n};
                    for (name, len) in DRAFT_LIST_FIELDS {
                        fields
                            .insert(name.into(), Value::List((0..len).map(|k| Value::Int(n + k as i64)).collect()));
                    }
                    fields
                })
                .collect();
            let combined = |jobs: &[Dict]| draft_position_fields(&jobs.iter().collect::<Vec<_>>());
            let fields = combined(&jobs);
            for (name, len) in DRAFT_LIST_FIELDS {
                let column = fields[name].as_list().unwrap();
                prop_assert_eq!(column.len(), len);
                for (k, cell) in column.iter().enumerate() {
                    prop_assert_eq!(
                        crate::pyval::as_int(Some(cell)),
                        Some(counts.iter().map(|n| n + k as i64).sum::<i64>())
                    );
                }
            }
            jobs[0].shift_remove(DRAFT_LIST_FIELDS[index].0);
            prop_assert!(combined(&jobs).is_empty());
        }

        #[test]
        fn decode_lines_obey_the_interval_and_final_state(
            ticks in prop::collection::vec(0u16..9, 1..18),
            cap in 1i64..12,
        ) {
            let mut owner = dict! {"speculative" => true, "t_first_token" => 0.0};
            let (mut last, mut now) = (0, 0);
            for (step, tick) in ticks.iter().enumerate() {
                now += tick;
                note_token(
                    &mut owner,
                    &dict! {"spec_steps" => step + 1, "draft_proposed" => 2 * step, "draft_accepted" => step},
                );
                let line = decode_line(&mut owner, None, Some(cap), f64::from(now) / 4.0, 1.0);
                prop_assert_eq!(line.is_some(), now - last >= 4);
                if let Some(line) = line {
                    last = now;
                    let body = pyjson::loads(line.strip_prefix("crucible_decode ").unwrap()).unwrap();
                    prop_assert_eq!(
                        crate::pyval::as_int(body.get("completion_tokens")),
                        Some(cap.min(step as i64 + 1))
                    );
                }
            }
            let mut lines = vec![];
            emit_turn(r#"crucible_turn {"spec_rounds":1,"draft_proposed":1}"#, &mut owner, &mut |s| {
                lines.push(s.to_owned())
            });
            prop_assert_eq!(lines.len(), 2);
            prop_assert!(lines[0].starts_with("crucible_decode "));
            prop_assert!(decode_line(&mut owner, None, None, 100.0, 1.0).is_none());
        }
    }

    #[test]
    fn progress_line_covers_plain_decode_without_draft_counters() {
        let mut owner = dict! {"request_id" => 3, "t_first_token" => 10.0, "decode_tokens" => 8};
        let line = progress_decode_line(&mut owner, None, None, 12.0, 1.0, 2).expect("a line");
        let body = pyjson::loads(line.strip_prefix("crucible_decode ").unwrap()).unwrap();
        assert_eq!(crate::pyval::as_int(body.get("request_id")), Some(3));
        assert_eq!(crate::pyval::as_int(body.get("completion_tokens")), Some(8));
        assert_eq!(crate::pyval::as_int(body.get("active_decoders")), Some(2));
        assert!(matches!(body.get("tok_s"), Some(Value::Float(v)) if (*v - 4.0).abs() < 1e-9));
        assert!(progress_decode_line(&mut owner, None, None, 12.5, 1.0, 2).is_none());
        assert!(progress_decode_line(&mut owner, None, None, 13.0, 1.0, 2).is_some());
    }

    #[test]
    fn final_progress_line_skips_a_turn_that_already_has_draft_counters() {
        let owner = dict! {"speculative" => true};
        let text = r#"crucible_turn {"request_id": 1, "completion_tokens": 10, "spec_rounds": 3, "draft_proposed": 9, "draft_accepted": 6, "decode_s": 2.0}"#;
        assert!(final_progress_decode_line(text, &owner, 1).is_none());
        let plain = dict! {};
        let text = r#"crucible_turn {"request_id": 4, "completion_tokens": 6, "decode_s": 1.5}"#;
        let line = final_progress_decode_line(text, &plain, 1).expect("a line");
        assert!(line.contains("\"tok_s\": 4.0") || line.contains("\"tok_s\":4.0") || line.contains("\"tok_s\": 4"));
        let negative = r#"crucible_turn {"request_id": 4, "completion_tokens": -2, "decode_s": 1.5}"#;
        assert!(final_progress_decode_line(negative, &plain, 1).is_none());
        let neg_elapsed = r#"crucible_turn {"request_id": 4, "completion_tokens": 6, "decode_s": -1.5}"#;
        assert!(final_progress_decode_line(neg_elapsed, &plain, 1).is_none());
    }

    #[test]
    fn progress_line_skips_negative_counts_and_elapsed() {
        let mut owner = dict! {"request_id" => 3, "t_first_token" => 10.0, "decode_tokens" => -4};
        assert!(progress_decode_line(&mut owner, None, None, 12.0, 1.0, 2).is_none());
        let mut owner = dict! {"request_id" => 3, "t_first_token" => 10.0, "decode_tokens" => 8};
        assert!(progress_decode_line(&mut owner, None, None, 9.0, 1.0, 2).is_none());
        assert!(decode_line_due(&owner, false, 12.0, 1.0));
        owner.insert("decode_progress_t".into(), Value::Float(12.0));
        assert!(!decode_line_due(&owner, false, 12.5, 1.0));
        assert!(decode_line_due(&owner, false, 13.0, 1.0));
    }

    #[test]
    fn failed_log_does_not_suppress_the_next_decode() {
        let mut owner = crate::dict! {"speculative" => true, "t_first_token" => 0.0};
        note_token(&mut owner, &crate::dict! {"spec_steps" => 1, "draft_proposed" => 2, "draft_accepted" => 1});
        assert!(decode_line(&mut owner, None, None, f64::INFINITY, 1.0).is_none());
        assert!(decode_line(&mut owner, None, None, 1.0, 1.0).is_some());
    }
}

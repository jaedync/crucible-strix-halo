//! server/metrics.py: the load fields of a turn (load_fields, _prefix_fields) and the worker's counters that feed
//! them (count_token, count_pass, file_id). Numbers and fixed words only (see server/tests/test_turn_fields.py).
use crate::metrics::client_value;
use crate::metrics_py::{add, div, fullmatch_class, get, in_words, is_count, is_float, is_hex, is_int, sum, Py};
use crucible_chat::{Dict, Value};
use std::io::Read;
use std::path::Path;

pub(crate) mod muse;

/// THINK_END_ID, TOOL_START_ID, TOOL_END_ID: token IDs of the checkpoint's markers (</think>, <tool_call>,
/// </tool_call>). Another model family has its own (hy4_format.MARKER_IDS).
pub const THINK_END_ID: i64 = 248069;
pub const TOOL_START_ID: i64 = 248058;
pub const TOOL_END_ID: i64 = 248059;
/// MARKERS: (think end, tool start, tool end).
pub const MARKERS: [i64; 3] = [THINK_END_ID, TOOL_START_ID, TOOL_END_ID];
/// ENGINE_ID_DIGITS
pub const ENGINE_ID_DIGITS: usize = 12;
/// TURN_COUNTS
pub const TURN_COUNTS: [&str; 3] = ["passes", "pass_decoders", "pass_rows"];
/// STAGE_STATES: server/batch_backend.py STAGE_STATES.
pub const STAGE_STATES: [&str; 4] = ["none", "reading", "ready", "failed"];
/// STAGE_WAIT_CAUSES: what a disk read waited for (stage_wait_cause).
pub const STAGE_WAIT_CAUSES: [&str; 4] = ["none", "room", "reader", "writer"];
/// PREFIX_HASH_KEYS
pub const PREFIX_HASH_KEYS: [&str; 2] = ["prefix_reasoning_hash", "prefix_tools_hash"];
/// PREFIX_COUNT_KEYS
pub const PREFIX_COUNT_KEYS: [&str; 3] = ["prefix_tool_count", "prefix_tools_end_tokens", "prefix_system_end_tokens"];
/// PREFIX_TOOL_CAP: server/prefix_marks.py TOOL_HASH_CAP.
pub const PREFIX_TOOL_CAP: usize = 64;

/// file_id(path): the first 12 hex digits of the sha256 of a file (the engine executable), or None when it cannot be
/// read.
pub fn file_id(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path).ok()?;
    let mut digest = Sha256::new();
    let mut block = vec![0u8; 1 << 20];
    loop {
        match file.read(&mut block) {
            Ok(0) => break,
            Ok(n) => digest.update(&block[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    let hex: String = digest.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Some(hex[..ENGINE_ID_DIGITS].to_string())
}

/// KMP prefix-match step for a short multi-token delimiter sequence (`len <= 16`).
pub fn advance_seq_match(pat: &[i64], mut matched: usize, token: i64) -> usize {
    if pat.is_empty() {
        return 0;
    }
    if matched > pat.len() {
        matched = pat.len();
    }
    if matched == 0 {
        return usize::from(token == pat[0]);
    }
    while matched > 0 && (matched >= pat.len() || pat[matched] != token) {
        let mut next = 0usize;
        for cand in (1..matched).rev() {
            if pat[..cand] == pat[matched - cand..matched] {
                next = cand;
                break;
            }
        }
        matched = next;
    }
    if matched < pat.len() && pat[matched] == token {
        matched += 1;
    }
    matched
}

/// Multi-token counterpart of `count_token` for families with multi-token DSML tool delimiters.
pub fn count_token_seqs(
    turn: &mut Dict,
    token_id: i64,
    think_end: i64,
    start_seq: &[i64],
    end_seq: &[i64],
    match_len: &mut usize,
) {
    let key = if turn.get("think_open").is_some_and(Value::truthy) {
        if token_id == think_end {
            turn.insert("think_open".into(), Value::Bool(false));
        }
        *match_len = 0;
        "think_tokens"
    } else if turn.get("in_tool").is_some_and(Value::truthy) {
        let next = advance_seq_match(end_seq, *match_len, token_id);
        if !end_seq.is_empty() && next == end_seq.len() {
            turn.insert("in_tool".into(), Value::Bool(false));
            *match_len = 0;
        } else {
            *match_len = next;
        }
        "tool_tokens"
    } else {
        let next = advance_seq_match(start_seq, *match_len, token_id);
        if !start_seq.is_empty() && next == start_seq.len() {
            turn.insert("in_tool".into(), Value::Bool(true));
            *match_len = 0;
            "tool_tokens"
        } else {
            *match_len = next;
            "answer_tokens"
        }
    };
    let _ = increment(turn, key);
}

/// count_token(turn, token_id, markers): count one generated token as thinking, tool call or answer. Counters only.
///
/// turn["think_open"] is True from the start of a job whose output begins inside a think block. The token that holds
/// the end tag still counts as thinking; a tool call runs from its start marker to its end marker.
pub fn count_token(turn: &mut Dict, token_id: i64, markers: [i64; 3]) {
    let [think_end, tool_start, tool_end] = markers;
    let key = if turn.get("think_open").is_some_and(Value::truthy) {
        if token_id == think_end {
            turn.insert("think_open".into(), Value::Bool(false));
        }
        "think_tokens"
    } else if turn.get("in_tool").is_some_and(Value::truthy) || token_id == tool_start {
        turn.insert("in_tool".into(), Value::Bool(token_id != tool_end));
        "tool_tokens"
    } else {
        "answer_tokens"
    };
    // A counter must never fail a request.
    let _ = increment(turn, key);
}

/// Keep the existing key on every step after the first.
pub(crate) fn increment(turn: &mut Dict, key: &str) -> Py<()> {
    if let Some(value) = turn.get_mut(key) {
        *value = add(value, &Value::Int(1))?;
    } else {
        turn.insert(key.into(), Value::Int(1));
    }
    Ok(())
}

/// count_pass(turn, decoders, rows): one decode pass that served the turn: how many decoders it held and how many
/// rows it asked for.
pub fn count_pass(turn: &mut Dict, decoders: i64, rows: i64) {
    // Update all three or none, including on a malformed counter or integer overflow.
    let counts = turn.get_disjoint_mut(TURN_COUNTS);
    let more = [1, decoders, rows];
    let mut next = [Value::Null, Value::Null, Value::Null];
    for (i, value) in counts.iter().enumerate() {
        let Ok(sum) = add(value.as_deref().unwrap_or(&Value::Int(0)), &Value::Int(more[i])) else { return };
        next[i] = sum;
    }
    if let [Some(a), Some(b), Some(c)] = counts {
        [*a, *b, *c] = next;
    } else {
        for (key, count) in TURN_COUNTS.into_iter().zip(next) {
            turn.insert(key.into(), count);
        }
    }
}

/// load_fields(turns): numbers about the engine and the load that a turn ran under, from its jobs' counters. A field
/// with no counter is left out. A bad counter leaves all of them out. A closed think turn's first job is first.
pub fn load_fields(turns: &[&Dict]) -> Dict {
    // A counter must never fail a request.
    load(turns).ok().filter(|fields| fields.values().all(crate::metrics::finite)).unwrap_or_default()
}

/// _load_fields
fn load(turns: &[&Dict]) -> Py<Dict> {
    let mut fields = Dict::new();
    client_value(&mut fields, turns.iter().find_map(|t| t.get("client_request_id")));
    if let Some(Value::Float(seconds)) = turns.first().and_then(|t| t.get("cache_breakpoint_s")) {
        fields.insert("cache_breakpoint_s".into(), Value::Float(*seconds));
    }
    let engine = turns.iter().find_map(|t| t.get("engine_id").and_then(Value::as_str));
    if let Some(engine) = engine.filter(|e| fullmatch_class(e, ENGINE_ID_DIGITS, ENGINE_ID_DIGITS, is_hex)) {
        fields.insert("engine_id".into(), Value::str(engine));
    }
    let zero = Value::Int(0);
    let total = |key: &str| sum(turns.iter().map(|t| t.get(key).unwrap_or(&zero)));
    let (passes, decoders, rows) = (total("passes")?, total("pass_decoders")?, total("pass_rows")?);
    if passes.truthy() {
        let (per_decoders, per_rows) = (div(&decoders, &passes)?, div(&rows, &passes)?);
        fields.insert("passes".into(), passes);
        fields.insert("decoders_per_pass".into(), per_decoders);
        fields.insert("rows_per_pass".into(), per_rows);
    }
    if turns.iter().any(|t| is_float(t.get("stall_s"))) {
        let zero = Value::Float(0.0);
        fields.insert("stall_s".into(), sum(turns.iter().map(|t| t.get("stall_s").unwrap_or(&zero)))?);
    }
    // The last stage reply of the turn's first job (server/batch_backend.py _staged): links a turn to its disk read
    // (R-20261017-08). Fixed words and numbers only.
    let staged =
        turns.iter().find(|t| t.get("state_disk").and_then(Value::as_str).is_some_and(|s| STAGE_STATES.contains(&s)));
    if let Some(staged) = staged {
        fields.insert("state_disk".into(), get(staged, "state_disk"));
        if is_float(staged.get("state_disk_wait_s")) {
            fields.insert("state_disk_wait_s".into(), get(staged, "state_disk_wait_s"));
        }
        if let Some(reason) = staged.get("state_disk_reason").and_then(Value::as_str) {
            let word = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_';
            if reason == "-" || fullmatch_class(reason, 1, 24, word) {
                fields.insert("state_disk_reason".into(), Value::str(reason));
            }
        }
        for key in ["state_disk_polls", "state_disk_tokens", "state_disk_tag", "state_disk_job"] {
            if is_int(staged.get(key)) {
                fields.insert(key.into(), get(staged, key));
            }
        }
        // Start plan B1a: the best disk state for the prompt, also when its read was refused, and what the read
        // waited for.
        if is_count(staged.get("stage_best_tokens")) {
            fields.insert("stage_best_tokens".into(), get(staged, "stage_best_tokens"));
        }
        if in_words(staged.get("stage_wait_cause"), &STAGE_WAIT_CAUSES)? {
            fields.insert("stage_wait_cause".into(), get(staged, "stage_wait_cause"));
        }
    }
    // The block length that the server gave the turn's first job (server/backend.py submit).
    let shared = turns.iter().find_map(|t| t.get("shared_prefix_tokens").filter(|v| is_int(Some(v))));
    if let Some(shared) = shared.filter(|v| is_count(Some(v))) {
        fields.insert("shared_prefix_tokens".into(), shared.clone());
    }
    fields.extend(prefix_fields(turns.iter().find_map(|t| t.get("prefix_marks"))));
    // The prompt rows that a cancelled prefill of this turn had computed (server/batch_backend.py _cancelled).
    let cancelled: Vec<&Value> =
        turns.iter().filter_map(|t| t.get("cancel_prefill_tokens")).filter(|v| is_int(Some(v))).collect();
    if !cancelled.is_empty() {
        fields.insert("cancel_prefill_tokens".into(), sum(cancelled)?);
    }
    // The request's max_tokens and whether it samples (temperature above 0), from the first job (plan wide B1).
    if let Some(first) = turns.first() {
        let sampled = matches!(first.get("sampled"), Some(Value::Int(0 | 1)));
        if is_count(first.get("max_tokens")) && sampled {
            fields.insert("max_tokens".into(), get(first, "max_tokens"));
            fields.insert("sampled".into(), get(first, "sampled"));
        }
    }
    let keys = ["think_tokens", "tool_tokens", "answer_tokens"];
    if turns.iter().any(|t| keys.iter().any(|k| t.contains_key(*k))) {
        for key in keys {
            fields.insert(key.into(), total(key)?);
        }
    }
    Ok(fields)
}

/// [0-9a-f]{10}: PREFIX_HASH
fn is_prefix_hash(v: &Value) -> bool {
    v.as_str().is_some_and(|s| fullmatch_class(s, 10, 10, is_hex))
}

/// _prefix_fields(marks): the prefix_* fields (server/prefix_marks.py) that are keyed hashes or counts; any other
/// value is left out.
fn prefix_fields(marks: Option<&Value>) -> Dict {
    let mut fields = Dict::new();
    let Some(Value::Dict(marks)) = marks else { return fields };
    for key in PREFIX_HASH_KEYS {
        if marks.get(key).is_some_and(is_prefix_hash) {
            fields.insert(key.into(), get(marks, key));
        }
    }
    for key in PREFIX_COUNT_KEYS {
        if is_count(marks.get(key)) {
            fields.insert(key.into(), get(marks, key));
        }
    }
    if let Some(Value::List(hashes)) = marks.get("prefix_tool_hashes") {
        if hashes.len() <= PREFIX_TOOL_CAP && hashes.iter().all(is_prefix_hash) {
            fields.insert("prefix_tool_hashes".into(), Value::List(hashes.clone()));
        }
    }
    fields
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn delimiter_progress_matches_longest_suffix(
            pattern in prop::collection::vec(0i64..3, 0..17),
            ids in prop::collection::vec(0i64..3, 0..48),
        ) {
            let mut matched = 0;
            for (k, token) in ids.iter().enumerate() {
                matched = advance_seq_match(&pattern, matched, *token);
                let want = (0..=pattern.len()).rev().find(|&n| ids[..=k].ends_with(&pattern[..n])).unwrap();
                prop_assert_eq!(matched, want);
            }
        }

        #[test]
        fn marker_encodings_count_every_token_once(
            ids in prop::collection::vec(0i64..5, 0..50),
            thinking in any::<bool>(),
        ) {
            let mut one = crate::dict! {"think_open" => thinking};
            let mut seq = one.clone();
            let mut matched = 0;
            for &id in &ids {
                count_token(&mut one, id, [1, 2, 3]);
                count_token_seqs(&mut seq, id, 1, &[2], &[3], &mut matched);
            }
            let counts =
                |d: &Dict| crate::metrics_turn::CLASS_KEYS.map(|key| crate::pyval::as_int(d.get(key)).unwrap_or(0));
            prop_assert_eq!(counts(&one), counts(&seq));
            prop_assert_eq!(counts(&one).into_iter().sum::<i64>(), ids.len() as i64);
        }

        #[test]
        fn pass_averages_use_the_combined_denominator(
            jobs in prop::collection::vec(prop::collection::vec((1i64..16,1i64..512), 0..8), 0..6),
        ) {
            let turns: Vec<_> = jobs
                .iter()
                .map(|job| {
                    let mut turn = Dict::new();
                    for &(d, r) in job {
                        count_pass(&mut turn, d, r);
                    }
                    turn
                })
                .collect();
            let fields = load_fields(&turns.iter().collect::<Vec<_>>());
            let n = jobs.iter().flatten().count();
            if n == 0 {
                prop_assert!(fields.is_empty());
            } else {
                prop_assert_eq!(crate::pyval::as_int(fields.get("passes")), Some(n as i64));
                let (d, r) = jobs.iter().flatten().fold((0, 0), |(a, b), (x, y)| (a + x, b + y));
                prop_assert_eq!(crate::pyval::as_f64(fields.get("decoders_per_pass")), Some(d as f64 / n as f64));
                prop_assert_eq!(crate::pyval::as_f64(fields.get("rows_per_pass")), Some(r as f64 / n as f64));
            }
        }
    }

    #[test]
    fn breakpoint_time_belongs_to_the_first_job_even_when_zero() {
        let first = crate::dict! {"cache_breakpoint_s" => 0.0};
        let cont = crate::dict! {"cache_breakpoint_s" => 0.5};
        assert_eq!(crate::pyval::as_f64(load_fields(&[&first, &cont]).get("cache_breakpoint_s")), Some(0.0));
        assert!(!load_fields(&[&Dict::new(), &cont]).contains_key("cache_breakpoint_s"));
    }

    #[test]
    fn invalid_times_cannot_poison_the_combined_load() {
        let fields = load_fields(&[&crate::dict! {"passes" => 1, "stall_s" => f64::INFINITY}]);
        assert!(fields.is_empty());
    }
}

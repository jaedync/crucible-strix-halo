//! Cache-breakpoint sentinel splicing, request-local piece memoization, and parallel probe dispatch (ANTHROPIC-02).
use crate::request::CacheBreakpoint;
use crucible_chat::content::EncodingCache;
use crucible_chat::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) const BREAKPOINT_SENTINEL: &str = "\u{2063}crucible-cache-bp-9f4e2a\u{2063}";

const PROBE_MEMO_MIN_BYTES: usize = 64;
const PROBE_MEMO_MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_PROBE_WORKERS: usize = 16;
const PARALLEL_SEG_MIN_BYTES: usize = 4096;

/// Single-flight entry inside one cache_breakpoint_tokens call.
/// claimed lets concurrent workers skip segments another thread is already tokenizing
/// instead of waiting in lockstep on the first shared prefix segment.
struct MemoEntry {
    claimed: AtomicBool,
    value: OnceLock<Result<Arc<[u32]>, String>>,
}

impl MemoEntry {
    fn new() -> Self {
        Self { claimed: AtomicBool::new(false), value: OnceLock::new() }
    }

    fn completed(&self) -> Option<Arc<[u32]>> {
        self.value.get().and_then(|res| res.as_ref().ok().cloned())
    }
}

/// Request-scoped deterministic piece memo that sits in front of the optional global PieceCache.
/// Dropped as soon as cache_breakpoint_tokens returns, so multimodal or one-off requests never
/// pollute the shared server FIFO while still avoiding redundant tokenization across probes.
pub(super) struct ProbePieceMemo<'a> {
    global: Option<&'a super::pieces::PieceCache>,
    entries: Mutex<[HashMap<Arc<str>, Arc<MemoEntry>>; 2]>,
    bytes: AtomicUsize,
    helper_budget: AtomicUsize,
}

impl<'a> ProbePieceMemo<'a> {
    pub(super) fn new(global: Option<&'a super::pieces::PieceCache>, outer_workers: usize) -> Self {
        let hw = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
        let cap = hw.min(MAX_PROBE_WORKERS);
        Self {
            global,
            entries: Mutex::new([HashMap::new(), HashMap::new()]),
            bytes: AtomicUsize::new(0),
            helper_budget: AtomicUsize::new(cap.saturating_sub(outer_workers.max(1))),
        }
    }

    fn take_helpers(&self, want: usize) -> usize {
        if want == 0 {
            return 0;
        }
        let mut cur = self.helper_budget.load(Ordering::Relaxed);
        while cur > 0 {
            let grant = cur.min(want);
            match self.helper_budget.compare_exchange_weak(
                cur,
                cur - grant,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return grant,
                Err(next) => cur = next,
            }
        }
        0
    }

    fn release_helpers(&self, count: usize) {
        if count > 0 {
            self.helper_budget.fetch_add(count, Ordering::Release);
        }
    }

    fn entry_for(&self, text: &str, special: bool) -> Option<Arc<MemoEntry>> {
        if text.len() < PROBE_MEMO_MIN_BYTES {
            return None;
        }
        let mode = usize::from(special);
        let mut maps = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = maps[mode].get(text) {
            return Some(Arc::clone(existing));
        }
        let prev = self.bytes.load(Ordering::Relaxed);
        if prev.saturating_add(text.len()) > PROBE_MEMO_MAX_BYTES {
            return None;
        }
        let entry = Arc::new(MemoEntry::new());
        self.bytes.fetch_add(text.len(), Ordering::Relaxed);
        maps[mode].insert(Arc::from(text), Arc::clone(&entry));
        Some(entry)
    }

    fn lookup_global_or_done(&self, text: &str, special: bool) -> Option<Arc<[u32]>> {
        if let Some(hit) = self.global.and_then(|c| c.get(text, special)) {
            return Some(hit);
        }
        if text.len() < PROBE_MEMO_MIN_BYTES {
            return None;
        }
        let maps = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        maps[usize::from(special)].get(text).and_then(|e| e.completed())
    }

    /// Encode a sequence of (text, special) segments with two-pass work stealing and emit each
    /// segment's token IDs in exact original order via on_segment.
    /// Pass 1 retains global or local memo hits directly and claims unclaimed segments so
    /// concurrent probe threads never stall in lockstep on shared prefix segments.
    pub(super) fn encode_segments_with<E>(
        &self,
        items: &[(&str, bool)],
        encode_one: impl Fn(&str, bool) -> Result<Vec<u32>, E> + Sync,
        map_err: impl Fn(String) -> E,
        mut on_segment: impl FnMut(usize, &[u32]),
    ) -> Result<(), E>
    where
        E: ToString,
    {
        enum SegmentSlot {
            Hit(Arc<[u32]>),
            Pending(Arc<MemoEntry>),
            Direct,
        }

        let mut slots: Vec<SegmentSlot> = Vec::with_capacity(items.len());
        let mut unclaimed: Vec<(&str, bool, Arc<MemoEntry>)> = Vec::new();
        let mut unclaimed_bytes = 0usize;
        for &(text, special) in items {
            if let Some(hit) = self.lookup_global_or_done(text, special) {
                slots.push(SegmentSlot::Hit(hit));
                continue;
            }
            if let Some(e) = self.entry_for(text, special) {
                if !e.claimed.swap(true, Ordering::AcqRel) {
                    unclaimed_bytes = unclaimed_bytes.saturating_add(text.len());
                    unclaimed.push((text, special, Arc::clone(&e)));
                }
                slots.push(SegmentSlot::Pending(e));
            } else {
                slots.push(SegmentSlot::Direct);
            }
        }

        let fill_one = |idx: usize| {
            let (text, special, ref e) = unclaimed[idx];
            let _ = e.value.get_or_init(|| {
                encode_one(text, special)
                    .map(|ids| {
                        if let Some(g) = self.global {
                            g.insert(text, special, &ids);
                        }
                        Arc::<[u32]>::from(ids)
                    })
                    .map_err(|err| err.to_string())
            });
        };
        if unclaimed.len() >= 2 && unclaimed_bytes >= PARALLEL_SEG_MIN_BYTES {
            let helpers = self.take_helpers(unclaimed.len() - 1);
            if helpers > 0 {
                run_parallel_tasks_with_workers(unclaimed.len(), helpers + 1, &fill_one);
                self.release_helpers(helpers);
            } else {
                for idx in 0..unclaimed.len() {
                    fill_one(idx);
                }
            }
        } else {
            for idx in 0..unclaimed.len() {
                fill_one(idx);
            }
        }

        for (idx, (&(text, special), slot)) in items.iter().zip(slots).enumerate() {
            match slot {
                SegmentSlot::Hit(ids) => on_segment(idx, &ids),
                SegmentSlot::Pending(e) => {
                    let res = e.value.get_or_init(|| {
                        encode_one(text, special)
                            .map(|ids| {
                                if let Some(g) = self.global {
                                    g.insert(text, special, &ids);
                                }
                                Arc::<[u32]>::from(ids)
                            })
                            .map_err(|err| err.to_string())
                    });
                    match res {
                        Ok(ids) => on_segment(idx, ids),
                        Err(msg) => return Err(map_err(msg.clone())),
                    }
                }
                SegmentSlot::Direct => {
                    let ids = encode_one(text, special)?;
                    if let Some(g) = self.global {
                        g.insert(text, special, &ids);
                    }
                    on_segment(idx, &ids);
                }
            }
        }
        Ok(())
    }

    /// Encode a sequence of (text, special) segments with two-pass work stealing and concatenate
    /// token IDs in exact original order.
    pub(super) fn encode_segments<E>(
        &self,
        items: &[(&str, bool)],
        encode_one: impl Fn(&str, bool) -> Result<Vec<u32>, E> + Sync,
        map_err: impl Fn(String) -> E,
    ) -> Result<Vec<i64>, E>
    where
        E: ToString,
    {
        let mut out = Vec::new();
        self.encode_segments_with(items, encode_one, map_err, |_, ids| {
            out.extend(ids.iter().copied().map(i64::from));
        })?;
        Ok(out)
    }
}

impl EncodingCache for ProbePieceMemo<'_> {
    fn lookup(&self, text: &str, special: bool) -> Option<Arc<[u32]>> {
        self.lookup_global_or_done(text, special)
    }

    fn remember(&self, text: &str, special: bool, ids: &[u32]) {
        if let Some(g) = self.global {
            g.insert(text, special, ids);
        }
        if let Some(entry) = self.entry_for(text, special) {
            entry.claimed.store(true, Ordering::Release);
            let _ = entry.value.set(Ok(Arc::from(ids)));
        }
    }
}

pub(super) fn probe_worker_count(task_count: usize) -> usize {
    if task_count <= 1 {
        return task_count;
    }
    let hw = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
    task_count.min(hw).min(MAX_PROBE_WORKERS)
}

fn run_parallel_tasks_with_workers(count: usize, workers: usize, run: &(impl Fn(usize) + Sync)) {
    if count == 0 {
        return;
    }
    if workers <= 1 || count == 1 {
        for idx in 0..count {
            run(idx);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    let drain = || loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= count {
            break;
        }
        run(idx);
    };
    std::thread::scope(|scope| {
        for _ in 1..workers {
            scope.spawn(drain);
        }
        drain();
    });
}

/// Run independent probe tasks across a bounded scoped thread pool (inline when count <= 1).
pub(super) fn run_parallel_tasks(count: usize, run: &(impl Fn(usize) + Sync)) {
    run_parallel_tasks_with_workers(count, probe_worker_count(count), run);
}

/// The result that renders first of those that the client sent after message msg_idx for the same calls.
pub(super) fn first_later_result(messages: &[Value], msg_idx: usize) -> Option<usize> {
    let is_result = |m: &Value| m.get("role").and_then(Value::as_str) == Some("tool");
    let turn = messages.get(..=msg_idx)?.iter().rposition(|m| !is_result(m))?;
    let calls = messages[turn].get("tool_calls").and_then(Value::as_list)?;
    let later: Vec<Option<&str>> = messages[msg_idx + 1..]
        .iter()
        .take_while(|m| is_result(m))
        .map(|m| m.get("tool_call_id").and_then(Value::as_str))
        .collect();
    let mut called = calls.iter().filter_map(|call| call.get("id").and_then(Value::as_str));
    called.find_map(|id| later.iter().position(|result| *result == Some(id))).map(|at| msg_idx + 1 + at)
}

/// Put the sentinel at the start of a message.
pub(super) fn splice_sentinel_at_start(messages: &[Value], msg_idx: usize) -> Option<Vec<Value>> {
    let mut probe_msgs = messages.to_vec();
    let Value::Dict(msg_dict) = probe_msgs.get_mut(msg_idx)? else {
        return None;
    };
    match msg_dict.get_mut("content") {
        Some(Value::Str(s)) => s.insert_str(0, BREAKPOINT_SENTINEL),
        Some(Value::List(parts)) => {
            parts.insert(0, Value::Dict(crate::dict! {"type" => "text", "text" => BREAKPOINT_SENTINEL}));
        }
        Some(slot @ Value::Null) => *slot = Value::str(BREAKPOINT_SENTINEL),
        None => {
            msg_dict.insert("content".into(), Value::str(BREAKPOINT_SENTINEL));
        }
        _ => return None,
    }
    Some(probe_msgs)
}

fn trim_trailing_text_parts(parts: &mut [Value]) {
    for part in parts.iter_mut().rev() {
        let Value::Dict(d) = part else { break };
        let Some(Value::Str(s)) = d.get_mut("text") else { break };
        let len = crucible_chat::pystr::rstrip(s).len();
        s.truncate(len);
        if !s.is_empty() {
            break;
        }
    }
}

/// Clone the full `messages` slice and splice `BREAKPOINT_SENTINEL` in place at the breakpoint target.
/// When `trim_end` is true, strip trailing whitespace at message boundaries so templates using `|trim`
/// or `rstrip` still align with the real prompt tokens.
pub(super) fn splice_breakpoint_in_place(
    messages: &[Value],
    bp: &CacheBreakpoint,
    trim_end: bool,
) -> Option<Vec<Value>> {
    match *bp {
        CacheBreakpoint::MessagePart { msg_idx, part_idx, text_byte_end } => {
            if msg_idx >= messages.len() {
                return None;
            }
            let mut probe_msgs = messages.to_vec();
            let Value::Dict(msg_dict) = &mut probe_msgs[msg_idx] else { return None };
            match msg_dict.get_mut("content") {
                Some(Value::Str(s)) => {
                    let end = text_byte_end?;
                    if end > s.len() || !s.is_char_boundary(end) {
                        return None;
                    }
                    let tail = &s[end..];
                    let at_end = trim_end && crucible_chat::pystr::strip(tail).is_empty();
                    let head = if at_end { crucible_chat::pystr::rstrip(&s[..end]) } else { &s[..end] };
                    let mut mutated = String::with_capacity(head.len() + BREAKPOINT_SENTINEL.len() + tail.len());
                    mutated.push_str(head);
                    mutated.push_str(BREAKPOINT_SENTINEL);
                    if !at_end {
                        mutated.push_str(tail);
                    }
                    *s = mutated;
                }
                Some(Value::List(parts)) => {
                    if part_idx >= parts.len() {
                        return None;
                    }
                    let tail_blank = trim_end
                        && parts[part_idx + 1..].iter().all(|p| {
                            p.get("text")
                                .and_then(Value::as_str)
                                .is_some_and(|t| crucible_chat::pystr::strip(t).is_empty())
                        });
                    if tail_blank {
                        parts.truncate(part_idx + 1);
                        trim_trailing_text_parts(parts);
                    }
                    parts.insert(
                        part_idx + 1,
                        Value::Dict(crate::dict! {"type" => "text", "text" => BREAKPOINT_SENTINEL}),
                    );
                }
                _ => return None,
            }
            Some(probe_msgs)
        }
        CacheBreakpoint::Message(msg_idx) => {
            if msg_idx + 1 >= messages.len() {
                return None;
            }
            let has_tool_calls = messages[msg_idx]
                .get("tool_calls")
                .and_then(Value::as_list)
                .is_some_and(|l| !l.is_empty());
            if has_tool_calls {
                return splice_sentinel_at_start(messages, msg_idx + 1);
            }
            let mut probe_msgs = messages.to_vec();
            let Value::Dict(msg_dict) = &mut probe_msgs[msg_idx] else { return None };
            match msg_dict.get_mut("content") {
                Some(Value::Str(s)) => {
                    if trim_end {
                        let len = crucible_chat::pystr::rstrip(s).len();
                        s.truncate(len);
                    }
                    s.push_str(BREAKPOINT_SENTINEL);
                }
                Some(Value::List(parts)) => {
                    if trim_end {
                        trim_trailing_text_parts(parts);
                    }
                    parts.push(Value::Dict(crate::dict! {"type" => "text", "text" => BREAKPOINT_SENTINEL}));
                }
                Some(slot @ Value::Null) => *slot = Value::str(BREAKPOINT_SENTINEL),
                None => {
                    msg_dict.insert("content".into(), Value::str(BREAKPOINT_SENTINEL));
                }
                _ => return None,
            }
            Some(probe_msgs)
        }
        CacheBreakpoint::Tool(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::native_tokenizer::pieces::PieceCache;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn probe_piece_memo_deduplicates_concurrent_work_and_restores_budget() {
        let global = PieceCache::default();
        let memo = ProbePieceMemo::new(Some(&global), 4);
        let initial_budget = memo.helper_budget.load(Ordering::Relaxed);
        let calls = Arc::new(AtomicUsize::new(0));
        let segs: Vec<String> = (0..12).map(|i| format!("segment_{i:02}_").repeat(32)).collect();
        let results: Vec<OnceLock<Vec<i64>>> = (0..8).map(|_| OnceLock::new()).collect();

        run_parallel_tasks(8, &|worker| {
            let items: Vec<(&str, bool)> = segs.iter().map(|s| (s.as_str(), worker % 2 == 0)).collect();
            let ids = memo
                .encode_segments(
                    &items,
                    |text, special| -> Result<Vec<u32>, String> {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok(vec![text.len() as u32, u32::from(special)])
                    },
                    |e| e,
                )
                .unwrap();
            let _ = results[worker].set(ids);
        });

        // 12 segments x 2 special modes = 24 unique keys; single-flight encodes each at most once.
        assert_eq!(calls.load(Ordering::Relaxed), 24);
        assert_eq!(memo.helper_budget.load(Ordering::Relaxed), initial_budget);
        for (w, cell) in results.iter().enumerate() {
            let expected: Vec<i64> = segs.iter().flat_map(|s| [s.len() as i64, i64::from(w % 2 == 0)]).collect();
            assert_eq!(cell.get().unwrap(), &expected);
        }
        // Global PieceCache was also populated for each unique segment.
        for s in &segs {
            assert_eq!(global.get(s, false).unwrap().as_ref(), &[s.len() as u32, 0]);
            assert_eq!(global.get(s, true).unwrap().as_ref(), &[s.len() as u32, 1]);
        }
    }

    #[test]
    fn probe_piece_memo_propagates_errors_and_implements_encoding_cache() {
        let memo = ProbePieceMemo::new(None, 1);
        let big = "a".repeat(128);
        let err = memo
            .encode_segments(
                &[(big.as_str(), false)],
                |_, _| -> Result<Vec<u32>, String> { Err("encode failed".into()) },
                |e| e,
            )
            .unwrap_err();
        assert_eq!(err, "encode failed");

        let key = "cached_piece_".repeat(10);
        assert!(memo.lookup(&key, true).is_none());
        memo.remember(&key, true, &[7, 8, 9]);
        assert_eq!(memo.lookup(&key, true).unwrap().as_ref(), &[7, 8, 9]);
        assert!(memo.lookup(&key, false).is_none());
    }

    #[test]
    fn probe_piece_memo_reuses_local_hits_without_global_cache() {
        let memo = ProbePieceMemo::new(None, 4);
        let calls = Arc::new(AtomicUsize::new(0));
        let segs: Vec<String> = (0..8).map(|i| format!("cold_seg_{i:02}_").repeat(16)).collect();
        let items: Vec<(&str, bool)> = segs.iter().map(|s| (s.as_str(), false)).collect();
        let expected: Vec<i64> = segs.iter().map(|s| s.len() as i64).collect();

        let first = memo
            .encode_segments(
                &items,
                |text, _| -> Result<Vec<u32>, String> {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(vec![text.len() as u32])
                },
                |e| e,
            )
            .unwrap();
        assert_eq!(first, expected);
        assert_eq!(calls.load(Ordering::Relaxed), segs.len());

        // Second pass (sequential and parallel) must reuse local memo hits without re-encoding.
        let second = memo
            .encode_segments(
                &items,
                |text, _| -> Result<Vec<u32>, String> {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(vec![text.len() as u32])
                },
                |e| e,
            )
            .unwrap();
        assert_eq!(second, expected);
        assert_eq!(calls.load(Ordering::Relaxed), segs.len());

        run_parallel_tasks(4, &|_| {
            let par = memo
                .encode_segments(
                    &items,
                    |text, _| -> Result<Vec<u32>, String> {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok(vec![text.len() as u32])
                    },
                    |e| e,
                )
                .unwrap();
            assert_eq!(par, expected);
        });
        assert_eq!(calls.load(Ordering::Relaxed), segs.len());
    }

    #[test]
    fn probe_piece_memo_reuses_64_to_127_byte_segments_with_global_cache() {
        let global = PieceCache::default();
        let memo = ProbePieceMemo::new(Some(&global), 4);
        let calls = Arc::new(AtomicUsize::new(0));
        // 80 bytes: >= PROBE_MEMO_MIN_BYTES (64) and < global PieceCache min (128).
        let segs: Vec<String> = (0..6).map(|i| format!("mid_{i:02}_").repeat(10) + "0123456789").collect();
        for s in &segs {
            assert!((64..128).contains(&s.len()), "expected 64..127 bytes, got {}", s.len());
        }
        let items: Vec<(&str, bool)> = segs.iter().map(|s| (s.as_str(), true)).collect();
        let expected: Vec<i64> = segs.iter().map(|s| s.len() as i64).collect();

        for _ in 0..3 {
            let ids = memo
                .encode_segments(
                    &items,
                    |text, _| -> Result<Vec<u32>, String> {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok(vec![text.len() as u32])
                    },
                    |e| e,
                )
                .unwrap();
            assert_eq!(ids, expected);
        }
        assert_eq!(calls.load(Ordering::Relaxed), segs.len());
    }
}


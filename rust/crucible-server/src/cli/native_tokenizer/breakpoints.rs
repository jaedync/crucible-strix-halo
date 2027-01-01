//! Cache-breakpoint sentinel splicing, request-local piece memoization, and parallel probe dispatch (ANTHROPIC-02).
use super::probe_chat::ProbeChat;
use crate::request::CacheBreakpoint;
use crucible_chat::content::EncodingCache;
use crucible_chat::exact_cache::SecretTextState;
use crucible_chat::{Dict, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) const BREAKPOINT_SENTINEL: &str = "\u{2063}crucible-cache-bp-9f4e2a\u{2063}";

const PROBE_MEMO_MIN_BYTES: usize = 64;
const PROBE_MEMO_MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_PROBE_WORKERS: usize = 16;
const PARALLEL_SEG_MIN_BYTES: usize = 4096;

/// One pass shares both the piece memo and the high-water reservation. At most one prompt's
/// worth of input can be inside the encoders, even when every probe misses the cache.
pub(super) struct ProbePass<'a> {
    pub(super) memo: Option<ProbePieceMemo<'a>>,
    input: Mutex<ProbeInput>,
    released: std::sync::Condvar,
}

struct ProbeInput {
    permit: crate::service::BytePermit<'static>,
    active: usize,
}

impl<'a> ProbePass<'a> {
    pub(super) fn new(input: &'static crate::service::ByteBudget, memo: Option<ProbePieceMemo<'a>>) -> Self {
        Self {
            memo,
            input: Mutex::new(ProbeInput { permit: input.empty_permit(), active: 0 }),
            released: std::sync::Condvar::new(),
        }
    }

    pub(super) fn claim(&self, bytes: usize) -> Option<ProbeSlot<'_>> {
        crate::service::check_prompt_bytes(bytes).ok()?;
        let mut input = self.input.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let total = input.active + bytes;
            if total <= crate::service::MAX_PROMPT_BYTES && input.permit.ensure(total as u64).is_ok() {
                input.active = total;
                return Some(ProbeSlot { pass: self, bytes });
            }
            // Wait only for this pass's other encoders. External contention must not block a request.
            if input.active == 0 {
                return None;
            }
            input = self.released.wait(input).unwrap_or_else(|e| e.into_inner());
        }
    }
}

pub(super) struct ProbeSlot<'a> {
    pass: &'a ProbePass<'a>,
    bytes: usize,
}

impl Drop for ProbeSlot<'_> {
    fn drop(&mut self) {
        let mut input = self.pass.input.lock().unwrap_or_else(|e| e.into_inner());
        input.active -= self.bytes;
        self.pass.released.notify_all();
    }
}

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

type MemoMap = HashMap<Arc<str>, Arc<MemoEntry>, SecretTextState>;

/// Request-scoped deterministic piece memo that sits in front of the optional global PieceCache.
/// Dropped as soon as cache_breakpoint_tokens returns, so multimodal or one-off requests never
/// pollute the shared server FIFO while still avoiding redundant tokenization across probes.
pub(super) struct ProbePieceMemo<'a> {
    global: Option<&'a super::pieces::PieceCache>,
    entries: Mutex<[MemoMap; 2]>,
    bytes: AtomicUsize,
    helper_budget: AtomicUsize,
}

impl<'a> ProbePieceMemo<'a> {
    pub(super) fn new(global: Option<&'a super::pieces::PieceCache>, outer_workers: usize) -> Self {
        let hw = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
        let cap = hw.min(MAX_PROBE_WORKERS);
        Self {
            global,
            entries: Mutex::default(),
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

/// The messages of a probe: a changed copy of one message, and the others borrowed.
fn with_message(messages: &[Value], msg_idx: usize, message: Dict) -> Vec<Cow<'_, Value>> {
    let mut probe: Vec<Cow<'_, Value>> = messages.iter().map(Cow::Borrowed).collect();
    probe[msg_idx] = Cow::Owned(Value::Dict(message));
    probe
}

/// Put the sentinel at the start of a message.
pub(super) fn splice_sentinel_at_start(messages: &[Value], msg_idx: usize) -> Option<Vec<Cow<'_, Value>>> {
    let mut msg_dict = messages.get(msg_idx)?.as_dict()?.clone();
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
    Some(with_message(messages, msg_idx, msg_dict))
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

/// Splice `BREAKPOINT_SENTINEL` in place at the breakpoint target, in a copy of the target message.
/// When `trim_end` is true, strip trailing whitespace at message boundaries so templates using `|trim`
/// or `rstrip` still align with the real prompt tokens.
pub(super) fn splice_breakpoint_in_place<'a>(
    messages: &'a [Value],
    bp: &CacheBreakpoint,
    trim_end: bool,
) -> Option<Vec<Cow<'a, Value>>> {
    match *bp {
        CacheBreakpoint::MessagePart { msg_idx, part_idx, text_byte_end } => {
            let mut msg_dict = messages.get(msg_idx)?.as_dict()?.clone();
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
            Some(with_message(messages, msg_idx, msg_dict))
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
            let mut msg_dict = messages[msg_idx].as_dict()?.clone();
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
            Some(with_message(messages, msg_idx, msg_dict))
        }
        CacheBreakpoint::Tool(_) => None,
    }
}


enum ProbeTask {
    ToolBase { bp_slot: usize, tool_idx: usize },
    ToolProbe { bp_slot: usize, tool_idx: usize },
    LastMessage { bp_slot: usize },
    ToolCallMessage { bp_slot: usize, msg_idx: usize, later_slot: Option<usize> },
    InPlace { bp_slot: usize },
    Later { later_slot: usize, at: usize },
}

struct BreakpointPlan {
    unique_bps: Vec<CacheBreakpoint>,
    tasks: Vec<ProbeTask>,
    later_targets: Vec<usize>,
    bp_later_slot: Vec<Option<usize>>,
}

struct BreakpointOutputs {
    tool_base: Vec<OnceLock<Option<Vec<i64>>>>,
    tool_probe: Vec<OnceLock<Option<Vec<i64>>>>,
    direct_pos: Vec<OnceLock<Option<usize>>>,
    in_place: Vec<OnceLock<Option<usize>>>,
    later: Vec<OnceLock<Option<usize>>>,
}

fn plan_breakpoint_tasks(request: &crate::request::Request, tools: &[Value]) -> BreakpointPlan {
    // Deduplicate identical breakpoints within the 16-entry cap while preserving original order.
    let mut unique_bps: Vec<CacheBreakpoint> = Vec::new();
    for bp in request.cache_breakpoints.iter().take(super::MAX_CACHE_BREAKPOINTS) {
        if !unique_bps.contains(bp) {
            unique_bps.push(bp.clone());
        }
    }

    let tools_enabled = request.tool_choice.as_str() != Some("none");
    let mut tasks: Vec<ProbeTask> = Vec::new();
    let mut later_targets: Vec<usize> = Vec::new();
    let mut bp_later_slot: Vec<Option<usize>> = vec![None; unique_bps.len()];

    let register_later = |at: usize, later_targets: &mut Vec<usize>, tasks: &mut Vec<ProbeTask>| -> usize {
        if let Some(slot) = later_targets.iter().position(|&x| x == at) {
            return slot;
        }
        let slot = later_targets.len();
        later_targets.push(at);
        tasks.push(ProbeTask::Later { later_slot: slot, at });
        slot
    };

    for (bp_slot, bp) in unique_bps.iter().enumerate() {
        match *bp {
            CacheBreakpoint::Tool(tool_idx) => {
                if tools_enabled && tool_idx < tools.len() {
                    tasks.push(ProbeTask::ToolBase { bp_slot, tool_idx });
                    tasks.push(ProbeTask::ToolProbe { bp_slot, tool_idx });
                }
            }
            CacheBreakpoint::MessagePart { msg_idx, .. } => {
                tasks.push(ProbeTask::InPlace { bp_slot });
                if let Some(at) = first_later_result(&request.messages, msg_idx) {
                    bp_later_slot[bp_slot] = Some(register_later(at, &mut later_targets, &mut tasks));
                }
            }
            CacheBreakpoint::Message(msg_idx) => {
                if msg_idx >= request.messages.len() {
                    continue;
                }
                if msg_idx + 1 == request.messages.len() {
                    tasks.push(ProbeTask::LastMessage { bp_slot });
                    continue;
                }
                let has_tool_calls = request.messages[msg_idx]
                    .get("tool_calls")
                    .and_then(Value::as_list)
                    .is_some_and(|l| !l.is_empty());
                if has_tool_calls {
                    let later_slot = first_later_result(&request.messages, msg_idx)
                        .map(|at| register_later(at, &mut later_targets, &mut tasks));
                    tasks.push(ProbeTask::ToolCallMessage { bp_slot, msg_idx, later_slot });
                } else {
                    tasks.push(ProbeTask::InPlace { bp_slot });
                    if let Some(at) = first_later_result(&request.messages, msg_idx) {
                        bp_later_slot[bp_slot] = Some(register_later(at, &mut later_targets, &mut tasks));
                    }
                }
            }
        }
    }

    BreakpointPlan { unique_bps, tasks, later_targets, bp_later_slot }
}

/// The count of the leading IDs that are equal. A block compares as one memory comparison.
fn common_prefix_len(a: &[i64], b: &[i64]) -> usize {
    const BLOCK_IDS: usize = 64;
    let (a_blocks, b_blocks) = (a.as_chunks::<BLOCK_IDS>().0, b.as_chunks::<BLOCK_IDS>().0);
    let equal = a_blocks.iter().zip(b_blocks).take_while(|(x, y)| x == y).count() * BLOCK_IDS;
    equal + a[equal..].iter().zip(&b[equal..]).take_while(|(x, y)| x == y).count()
}

/// Cut a rendered prompt at the only sentinel in it. text gives the text of a segment. None: the prompt does not have
/// exactly one sentinel.
pub(super) fn cut_at_sentinel<S>(
    segments: &mut Vec<S>,
    sentinel: &str,
    text: impl Fn(&S) -> Option<&str>,
    own_text: impl Fn(&mut S) -> Option<&mut String>,
) -> Option<()> {
    let mut found = None;
    for (idx, segment) in segments.iter().enumerate() {
        let Some(text) = text(segment) else { continue };
        let Some(pos) = text.find(sentinel) else { continue };
        if found.is_some() || text[pos + sentinel.len()..].contains(sentinel) {
            return None;
        }
        found = Some((idx, pos));
    }
    let (idx, pos) = found?;
    segments.truncate(idx + 1);
    if pos > 0 {
        own_text(&mut segments[idx])?.truncate(pos);
    } else {
        segments.pop();
    }
    Some(())
}

fn collect_breakpoint_offsets(
    ids: &[i64],
    image_spans: &[(usize, usize)],
    plan: &BreakpointPlan,
    outputs: &BreakpointOutputs,
) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::with_capacity(plan.unique_bps.len());
    for (bp_slot, bp) in plan.unique_bps.iter().enumerate() {
        let resolved_pos = match *bp {
            CacheBreakpoint::Tool(_) => {
                let base = outputs.tool_base[bp_slot].get().and_then(Option::as_deref);
                let probe = outputs.tool_probe[bp_slot].get().and_then(Option::as_deref);
                match (base, probe) {
                    (Some(base_ids), Some(probe_ids)) if base_ids != probe_ids => {
                        let tool_end = common_prefix_len(base_ids, probe_ids);
                        (tool_end > 0 && ids.starts_with(&base_ids[..tool_end])).then_some(tool_end)
                    }
                    _ => None,
                }
            }
            CacheBreakpoint::Message(_) if outputs.direct_pos[bp_slot].get().is_some() => {
                outputs.direct_pos[bp_slot].get().copied().flatten()
            }
            CacheBreakpoint::MessagePart { .. } | CacheBreakpoint::Message(_) => {
                let in_place = outputs.in_place[bp_slot].get().copied().flatten();
                let later = plan.bp_later_slot[bp_slot].and_then(|slot| outputs.later[slot].get().copied().flatten());
                [in_place, later].into_iter().flatten().min()
            }
        };
        if let Some(tok_pos) = resolved_pos.and_then(|pos| super::clamp_breakpoint_pos(pos, ids.len(), image_spans)) {
            out.push(tok_pos);
        }
    }
    out.sort_unstable();
    out.dedup();
    out.truncate(super::MAX_CACHE_BREAKPOINTS);
    out
}

impl super::NativeTokenizer {
    pub(super) fn encode_nemochonk_probe(
        &self,
        req: &crate::request::Request,
        tokenizer: &crucible_chat::nemochonk::Tekken,
        segs: &[crucible_chat::nemochonk::Segment],
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> crucible_chat::Result<Vec<i64>> {
        let Some(memo) = memo else {
            return super::PieceCache::encode_nemochonk(self.chat_cache(req), tokenizer, segs, super::has_surrogate);
        };
        let mut text_items: Vec<(&str, bool)> = Vec::new();
        let mut controls: Vec<(usize, i64)> = Vec::new();
        for seg in segs {
            match seg {
                crucible_chat::nemochonk::Segment::Control(id) if crucible_chat::nemochonk::is_control(*id) => {
                    controls.push((text_items.len(), i64::from(*id)));
                }
                crucible_chat::nemochonk::Segment::Control(_) => {
                    return Err(crucible_chat::Error::Tokenizer("unknown prompt control".into()));
                }
                crucible_chat::nemochonk::Segment::Text(text) => {
                    if super::has_surrogate(text) {
                        return Err(crucible_chat::Error::Value("Invalid Unicode in prompt.".into()));
                    }
                    for piece in super::pieces::nano_pieces(text) {
                        text_items.push((piece, false));
                    }
                }
            }
        }
        let mut ids = Vec::new();
        let mut ctrl_cursor = 0usize;
        memo.encode_segments_with(
            &text_items,
            |t, _| tokenizer.encode(t),
            crucible_chat::Error::Tokenizer,
            |piece_idx, part| {
                while let Some(&(pos, ctrl_id)) = controls.get(ctrl_cursor) {
                    if pos > piece_idx {
                        break;
                    }
                    ids.push(ctrl_id);
                    ctrl_cursor += 1;
                }
                ids.extend(part.iter().copied().map(i64::from));
            },
        )?;
        for &(_, ctrl_id) in &controls[ctrl_cursor..] {
            ids.push(ctrl_id);
        }
        Ok(ids)
    }

    pub(super) fn encode_qwen4_probe(
        &self,
        req: &crate::request::Request,
        segs: &[crucible_chat::qwen4::Segment],
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> crucible_chat::Result<Vec<i64>> {
        let super::Kind::Qwen4 { segment, .. } = &self.kind else { unreachable!() };
        let Some(memo) = memo else {
            return self.qwen4_ids(req, segs);
        };
        let items: Vec<(&str, bool)> = segs.iter().map(|s| (s.text.as_str(), s.allow_special)).collect();
        memo.encode_segments(&items, |t, sp| segment.tokenize_segment(t, sp), crucible_chat::Error::Tokenizer)
    }

    pub(super) fn encode_deepseekv41_probe(
        &self,
        req: &crate::request::Request,
        segs: &[crucible_chat::deepseekv41::Segment],
        memo: Option<&ProbePieceMemo<'_>>,
    ) -> crucible_chat::Result<Vec<i64>> {
        let super::Kind::DeepseekV41 { tokenizer } = &self.kind else { unreachable!() };
        let Some(memo) = memo else {
            return self.deepseekv41_ids(req, segs);
        };
        let items: Vec<(&str, bool)> = segs.iter().map(|s| (s.text.as_str(), s.allow_special)).collect();
        memo.encode_segments(&items, |t, sp| tokenizer.tokenize_segment(t, sp), crucible_chat::Error::Tokenizer)
    }

    fn verify_sentinel_probe(
        &self,
        request: &crate::request::Request,
        ids: &[i64],
        probe: Vec<Cow<'_, Value>>,
        pass: &ProbePass<'_>,
    ) -> Option<usize> {
        let prefix = self.encode_probe(request, &probe.into(), Some(BREAKPOINT_SENTINEL), pass)?;
        let common = common_prefix_len(&prefix, ids);
        (common >= prefix.len().saturating_sub(1)).then_some(common)
    }

    fn verify_in_place_breakpoint(
        &self,
        request: &crate::request::Request,
        ids: &[i64],
        bp: &CacheBreakpoint,
        pass: &ProbePass<'_>,
    ) -> Option<usize> {
        let messages = &request.messages;
        splice_breakpoint_in_place(messages, bp, false)
            .and_then(|probe| self.verify_sentinel_probe(request, ids, probe, pass))
            .or_else(|| {
                splice_breakpoint_in_place(messages, bp, true)
                    .and_then(|probe| self.verify_sentinel_probe(request, ids, probe, pass))
            })
    }

    /// Verified prefix length for a message or message-part breakpoint, falling back to trailing-whitespace
    /// trimming at message boundaries for templates that trim content (ANTHROPIC-02).
    #[cfg(test)]
    pub(super) fn verified_breakpoint_common(
        &self,
        request: &crate::request::Request,
        ids: &[i64],
        bp: &CacheBreakpoint,
    ) -> Option<usize> {
        let messages = &request.messages;
        let (CacheBreakpoint::Message(msg_idx) | CacheBreakpoint::MessagePart { msg_idx, .. }) = *bp else {
            return None;
        };
        let pass = ProbePass::new(self.input, None);
        let in_place = self.verify_in_place_breakpoint(request, ids, bp, &pass);
        let later = first_later_result(messages, msg_idx)
            .and_then(|at| splice_sentinel_at_start(messages, at))
            .and_then(|probe| self.verify_sentinel_probe(request, ids, probe, &pass));
        [in_place, later].into_iter().flatten().min()
    }

    fn tool_probe_messages(&self, request: &crate::request::Request) -> Vec<Value> {
        let mut probe_msgs = Vec::with_capacity(2);
        if let Some(first) = request.messages.first() {
            let role = first.get("role").and_then(Value::as_str);
            if role == Some("system") || (self.deepseekv41 && role == Some("developer")) {
                probe_msgs.push(first.clone());
            }
        }
        probe_msgs.push(Value::Dict(crate::dict! {"role" => "user", "content" => super::SHARED_SENTINEL}));
        probe_msgs
    }

    fn match_full_prefix_len(&self, ids: &[i64], prefix: &[i64]) -> Option<usize> {
        if ids.starts_with(prefix) {
            return Some(prefix.len());
        }
        if let Some((last, history)) = prefix.split_last() {
            if self.stop_ids.contains(last) && ids.starts_with(history) {
                return Some(history.len());
            }
        }
        None
    }

    fn execute_breakpoint_plan(
        &self,
        request: &crate::request::Request,
        ids: &[i64],
        tools: &[Value],
        plan: &BreakpointPlan,
        pass: &ProbePass<'_>,
    ) -> BreakpointOutputs {
        let tool_msgs = plan
            .tasks
            .iter()
            .any(|t| matches!(t, ProbeTask::ToolBase { .. } | ProbeTask::ToolProbe { .. }))
            .then(|| self.tool_probe_messages(request));

        let outputs = BreakpointOutputs {
            tool_base: (0..plan.unique_bps.len()).map(|_| OnceLock::new()).collect(),
            tool_probe: (0..plan.unique_bps.len()).map(|_| OnceLock::new()).collect(),
            direct_pos: (0..plan.unique_bps.len()).map(|_| OnceLock::new()).collect(),
            in_place: (0..plan.unique_bps.len()).map(|_| OnceLock::new()).collect(),
            later: (0..plan.later_targets.len()).map(|_| OnceLock::new()).collect(),
        };

        let eval_later = |later_slot: usize, at: usize| -> Option<usize> {
            *outputs.later[later_slot].get_or_init(|| {
                splice_sentinel_at_start(&request.messages, at)
                    .and_then(|probe| self.verify_sentinel_probe(request, ids, probe, pass))
            })
        };

        let exec_task = |task_idx: usize| match plan.tasks[task_idx] {
            ProbeTask::ToolBase { bp_slot, tool_idx } => {
                let probe_msgs = tool_msgs.as_deref().expect("tool probe messages");
                let chat = ProbeChat { tools: Some(&tools[..=tool_idx]), ..ProbeChat::of(probe_msgs) };
                let res = self.encode_probe(request, &chat, None, pass);
                let _ = outputs.tool_base[bp_slot].set(res);
            }
            ProbeTask::ToolProbe { bp_slot, tool_idx } => {
                let probe_msgs = tool_msgs.as_deref().expect("tool probe messages");
                let mut probe_tools = tools[..=tool_idx].to_vec();
                probe_tools.push(Value::Dict(crate::dict! {
                    "type" => "function",
                    "function" => crate::dict! {
                        "name" => super::BREAKPOINT_TOOL_NAME,
                        "description" => "",
                        "parameters" => crate::dict! {"type" => "object", "properties" => crucible_chat::Dict::new()},
                    }
                }));
                let chat = ProbeChat { tools: Some(&probe_tools), ..ProbeChat::of(probe_msgs) };
                let res = self.encode_probe(request, &chat, None, pass);
                let _ = outputs.tool_probe[bp_slot].set(res);
            }
            ProbeTask::LastMessage { bp_slot } => {
                let res = self
                    .encode_probe(request, &ProbeChat::of(&request.messages), None, pass)
                    .and_then(|prefix| self.match_full_prefix_len(ids, &prefix));
                let _ = outputs.direct_pos[bp_slot].set(res);
            }
            ProbeTask::ToolCallMessage { bp_slot, msg_idx, later_slot } => {
                let direct = self
                    .encode_probe(request, &ProbeChat::of(&request.messages[..=msg_idx]), None, pass)
                    .and_then(|prefix| self.match_full_prefix_len(ids, &prefix));
                if direct.is_some() {
                    let _ = outputs.direct_pos[bp_slot].set(direct);
                } else {
                    let in_place = self.verify_in_place_breakpoint(request, ids, &plan.unique_bps[bp_slot], pass);
                    let later = later_slot.and_then(|slot| eval_later(slot, plan.later_targets[slot]));
                    let _ = outputs.direct_pos[bp_slot].set([in_place, later].into_iter().flatten().min());
                }
            }
            ProbeTask::InPlace { bp_slot } => {
                let res = self.verify_in_place_breakpoint(request, ids, &plan.unique_bps[bp_slot], pass);
                let _ = outputs.in_place[bp_slot].set(res);
            }
            ProbeTask::Later { later_slot, at } => {
                let _ = eval_later(later_slot, at);
            }
        };

        // ContentEncoder (Kind::Hf) uses rayon encode_batch internally without cross-thread piece
        // claiming. When the global cache is inactive (cold or multimodal), prime ProbePieceMemo
        // with the longest probe once so remaining probes reuse its tokenized pieces in parallel.
        let prime_hf_idx = if matches!(self.kind, super::Kind::Hf { content: Some(_), .. })
            && pass.memo.is_some()
            && self.chat_cache(request).is_none()
            && plan.tasks.len() > 1
        {
            plan.tasks
                .iter()
                .position(|t| matches!(t, ProbeTask::LastMessage { .. }))
                .or_else(|| plan.tasks.iter().rposition(|t| matches!(t, ProbeTask::InPlace { .. })))
                .or(Some(0))
        } else {
            None
        };
        if let Some(prime) = prime_hf_idx {
            exec_task(prime);
            let rest: Vec<usize> = (0..plan.tasks.len()).filter(|&i| i != prime).collect();
            run_parallel_tasks(rest.len(), &|pos| exec_task(rest[pos]));
        } else {
            run_parallel_tasks(plan.tasks.len(), &exec_task);
        }
        outputs
    }

    pub(super) fn resolve_cache_breakpoints_parallel(
        &self,
        request: &crate::request::Request,
        ids: &[i64],
        image_spans: &[(usize, usize)],
    ) -> Vec<i64> {
        let tools = Self::tools_of(request);
        let plan = plan_breakpoint_tasks(request, tools);
        if plan.tasks.is_empty() {
            return Vec::new();
        }
        let outer_workers = probe_worker_count(plan.tasks.len());
        let memo =
            self.is_deterministic_tokenizer().then(|| ProbePieceMemo::new(self.chat_cache(request), outer_workers));
        let pass = ProbePass::new(self.input, memo);
        let outputs = self.execute_breakpoint_plan(request, ids, tools, &plan, &pass);
        collect_breakpoint_offsets(ids, image_spans, &plan, &outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::native_tokenizer::pieces::PieceCache;
    use proptest::prelude::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn overlapping_probes_leave_room_for_a_concurrent_prompt() {
        static INPUT: crate::service::ByteBudget = crate::service::ByteBudget::new(8 << 20, "test");
        let pass = ProbePass::new(&INPUT, None);
        let first = pass.claim(3 << 20).unwrap();
        let second = pass.claim(1 << 20).unwrap();
        std::thread::scope(|scope| {
            let next = scope.spawn(|| pass.claim(3 << 20).is_some());
            // An independent encoder can use the other half of the global budget throughout the pass.
            let _other = INPUT.reserve(4 << 20).unwrap();
            drop(first);
            assert!(next.join().unwrap());
            drop(second);
        });
        assert!(pass.claim((4 << 20) + 1).is_none());
        drop(pass);
        assert!(INPUT.reserve(8 << 20).is_ok());
    }

    proptest! {
        #[test]
        fn a_pass_reserves_its_peak_not_the_sum(sizes in prop::collection::vec(0usize..=128, 1..40)) {
            static INPUT: crate::service::ByteBudget = crate::service::ByteBudget::new(256, "test");
            let pass = ProbePass::new(&INPUT, None);
            let mut peak = 0;
            for size in sizes {
                let _slot = pass.claim(size).unwrap();
                peak = peak.max(size as u64);
                prop_assert!(INPUT.reserve(256 - peak).is_ok());
                prop_assert!(INPUT.reserve(257 - peak).is_err());
            }
            drop(pass);
            prop_assert!(INPUT.reserve(256).is_ok());
        }

        #[test]
        fn common_prefix_len_counts_the_equal_leading_ids(
            head in prop::collection::vec(0i64..3, 0..300),
            a in prop::collection::vec(0i64..3, 0..5),
            b in prop::collection::vec(0i64..3, 0..5),
        ) {
            let (a, b) = ([head.clone(), a].concat(), [head, b].concat());
            let expected = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
            prop_assert_eq!(common_prefix_len(&a, &b), expected);
        }

        #[test]
        fn cut_at_sentinel_keeps_the_text_before_the_only_sentinel(
            texts in prop::collection::vec(prop::collection::vec(prop::sample::select(&["a", "b", "#!"][..]), 0..4), 0..6),
        ) {
            let texts: Vec<String> = texts.iter().map(|parts| parts.concat()).collect();
            let mut cut = texts.clone();
            let found = cut_at_sentinel(&mut cut, "#!", |text| Some(text), |text| Some(text));
            // No text ends in a part of the sentinel, so the joined text has the same sentinels.
            let joined = texts.concat();
            prop_assert_eq!(found.is_some(), joined.matches("#!").count() == 1);
            if found.is_some() {
                prop_assert_eq!(cut.concat(), joined.split("#!").next().unwrap());
                prop_assert_eq!(&cut[..cut.len().saturating_sub(1)], &texts[..cut.len().saturating_sub(1)]);
            }
        }
    }

    #[test]
    fn a_splice_copies_only_the_message_that_it_changes() {
        let message = |text: &str| Value::Dict(crate::dict! {"role" => "user", "content" => text});
        let messages = [message("a"), message("b \n"), message("c")];
        let part = CacheBreakpoint::MessagePart { msg_idx: 1, part_idx: 0, text_byte_end: Some(1) };
        let probes = [
            (splice_breakpoint_in_place(&messages, &CacheBreakpoint::Message(1), false), format!("b \n{BREAKPOINT_SENTINEL}")),
            (splice_breakpoint_in_place(&messages, &CacheBreakpoint::Message(1), true), format!("b{BREAKPOINT_SENTINEL}")),
            (splice_breakpoint_in_place(&messages, &part, false), format!("b{BREAKPOINT_SENTINEL} \n")),
            (splice_sentinel_at_start(&messages, 1), format!("{BREAKPOINT_SENTINEL}b \n")),
        ];
        for (probe, text) in probes {
            let probe = probe.unwrap();
            assert!(matches!(probe[..], [Cow::Borrowed(_), Cow::Owned(_), Cow::Borrowed(_)]));
            assert_eq!(probe[1].get("content").and_then(Value::as_str), Some(text.as_str()));
        }
        assert!(splice_sentinel_at_start(&messages, 3).is_none());
        assert_eq!(messages[1].get("content").and_then(Value::as_str), Some("b \n"));
    }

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


//! A GLM or Nano snapshot becomes visible when the producer completes a pass. Defer the
//! consumer's open, not a slot: its ordinary cache lookup then sees the completed frontier.
mod images;

use super::batch::Batch;
use super::family_policy::PrefixAdmissionKind;
use super::job::SchedJob;
use super::lines::int_of;
use crucible_chat::Value;
use std::sync::Arc;

enum Ids<'a> {
    Compact(&'a [i64]),
    Raw(&'a [Value]),
}

impl Ids<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Compact(ids) => ids.len(),
            Self::Raw(ids) => ids.len(),
        }
    }

    fn token(&self, i: usize) -> Option<i64> {
        match self {
            Self::Compact(ids) => Some(ids[i]),
            Self::Raw(ids) => match ids[i] {
                Value::Int(id) => Some(id),
                _ => None,
            },
        }
    }
}

fn text(job: &SchedJob) -> Option<Ids<'_>> {
    let p = &job.payload.fields;
    // A pro wave shares a complete prompt through fork_from. A cut inferred from a
    // different wave would change the leader's launch boundaries but not its siblings'.
    if job.after.is_some()
        || p.contains_key("crucible_confidence")
        || p.contains_key("pd_ticket")
        // The worker does not advertise the phase-specific row cap or its grid origin.
        // A page-aligned cut can still split a route into a 1..8 row fragment.
        || (p.get("images").is_some_and(Value::truthy) && job.thinking_routes().is_some())
        || job.is_cancelled()
        || p.get("cache_control").is_some_and(|v| v.as_str() != Some("auto"))
    {
        return None;
    }
    // The last token supplies private logits, even when both prompts are identical.
    if let Some(prompt) = &job.payload.prompt {
        return Some(Ids::Compact(prompt.ids().split_last()?.1));
    }
    match p.get("ids") {
        Some(Value::List(ids)) => Some(Ids::Raw(ids.split_last()?.1)),
        _ => None,
    }
}

pub(super) fn common_rows(a: &SchedJob, b: &SchedJob, limit: usize, grid: usize) -> usize {
    // Each Batch has one loaded model, numerics mode, grid and cache. Compare the per-turn state here.
    if a.spec() != b.spec()
        || Batch::startup_lora(a) != Batch::startup_lora(b)
        || a.thinking_routes() != b.thinking_routes()
        || ["tenant", "mtp_prefix", "model", "exact", "ablate", "rope", "lora_ids", "steer_ids", "loop_passes"]
            .iter()
            .any(|key| match (a.payload.fields.get(*key), b.payload.fields.get(*key)) {
                (None, None) => false,
                (Some(a), Some(b)) => !crucible_chat::value::py_eq(a, b),
                _ => true,
            })
    {
        return 0;
    }
    let (Some(left), Some(right)) = (text(a), text(b)) else { return 0 };
    let (Some(a), Some(b)) = (images::spans(a, &left), images::spans(b, &right)) else { return 0 };
    let bound = images::common_bound(&a, &b, limit.min(left.len()).min(right.len()));
    if bound < grid {
        return 0;
    }
    let n = (0..bound).take_while(|&i| left.token(i).is_some_and(|id| right.token(i) == Some(id))).count();
    images::aligned(&a, n, grid)
}

// A short consumer must not resume with 1..8 rows on the small-row kernels, even when
// another consumer justified a deeper shared checkpoint. Match the QSA restore limit.
fn peer_cut(a: &SchedJob, b: &SchedJob, limit: usize, grid: usize, paged: bool) -> usize {
    let bound = if paged && b.payload.fields.get("images").is_some_and(Value::truthy) {
        limit.min(b.ids_len().saturating_sub(super::batch::SMALL_ROW_CHUNK + 1).max(0) as usize)
    } else {
        limit
    };
    let cut = common_rows(a, b, bound, grid);
    // The key of a page before the first image is text-only. Publishing a new cut there
    // could move a short text consumer onto small-row kernels. Only infer image-backed cuts.
    if paged && (images::before_first(a, cut) || images::before_first(b, cut)) {
        0
    } else {
        cut
    }
}

impl Batch {
    fn image_grid_ready(&self, grid: usize) -> bool {
        // The engine can rejoin the cold launch grid at a full page only for page-aligned steps.
        self.prefill_rows.is_none_or(|rows| rows > 0 && (rows as usize).is_multiple_of(grid))
    }

    // Look for an image whose first complete, portable boundary another queued turn can reuse.
    // The queue is already bounded. Limit the probe to the image and its next grid point;
    // plan_prefix chooses the longest safe cut after we remove the pioneer from the queue.
    pub(super) fn image_pioneer(&self, queue: &[Arc<SchedJob>]) -> Option<usize> {
        let grid = self.prefix_grid?;
        let policy = self.shared.config().policy().prefix_admission;
        let paged = grid >= 64 && policy == PrefixAdmissionKind::PagedQsa;
        if paged && !self.image_grid_ready(grid) {
            return None;
        }
        for (i, job) in queue.iter().enumerate() {
            let fields = &job.payload.fields;
            if !fields.contains_key("images")
                || paged && fields.get("exact").is_some_and(Value::truthy)
                || self.prefix_blocked(job)
            {
                continue;
            }
            let Some(ids) = text(job) else { continue };
            let Some(spans) = images::spans(job, &ids) else { continue };
            let Some(image) = spans.first() else { continue };
            let floor = images::first_cut(&spans, self.prefix_min_cut, grid);
            let cut = if policy == PrefixAdmissionKind::HostBoundaryOnly {
                let mark = int_of(fields.get("shared_prefix_tokens")).unwrap_or(0).max(0) as usize;
                if mark < floor.max(256) || mark > ids.len() {
                    continue;
                }
                mark
            } else {
                let limit = int_of(fields.get("cache_prefix_tokens")).filter(|&n| n > 0);
                let point = floor;
                if limit.is_some_and(|n| point > n as usize)
                    || point > ids.len().saturating_sub(if paged { super::batch::SMALL_ROW_CHUNK as usize } else { 0 })
                {
                    continue;
                }
                point
            };
            if queue[i + 1..].iter().any(|peer| {
                images::same_first(image, peer)
                    && !self.prefix_blocked(peer)
                    && peer_cut(job, peer, cut, grid, paged) == cut
            }) {
                return Some(i);
            }
        }
        None
    }

    pub(super) fn plan_prefix(&self, job: &SchedJob) -> (usize, Option<usize>) {
        let Some(grid) = self.prefix_grid else { return (0, None) };
        let Some(ids) = text(job) else { return (0, None) };
        let Some(spans) = images::spans(job, &ids) else { return (0, None) };
        let prefix = int_of(job.payload.fields.get("cache_prefix_tokens")).filter(|n| *n > 0);
        let admission = self.shared.config().policy().prefix_admission;
        if admission == PrefixAdmissionKind::HostBoundaryOnly {
            // Only the explicit system/tools boundary is available while the producer is busy.
            // A short settings header costs less than a pass. Do not serialize unrelated prompts on it.
            let shared = int_of(job.payload.fields.get("shared_prefix_tokens")).filter(|n| *n > 0);
            let floor = 256.max(self.prefix_min_cut as i64);
            let cut = shared.filter(|&n| n >= floor && n as usize <= ids.len()).unwrap_or(0);
            let safe = images::aligned(&spans, cut as usize, 1);
            return (if safe == cut as usize { safe } else { 0 }, None);
        }
        let paged_qwen4 = grid >= 64 && admission == PrefixAdmissionKind::PagedQsa;
        if paged_qwen4 && !spans.is_empty() && !self.image_grid_ready(grid) {
            return (0, None);
        }
        if paged_qwen4 && job.payload.fields.get("exact").is_some_and(Value::truthy) {
            return (0, None);
        }
        // Paged Qwen4/Flash-Next always leave > SMALL_ROW_CHUNK (8) trailing tokens (matching C++
        // PagedPrefillCut) so the final chunk stays on bulk prefill kernels instead of small-row decode.
        let tail_limit =
            if paged_qwen4 { ids.len().saturating_sub(super::batch::SMALL_ROW_CHUNK as usize) } else { ids.len() };
        let bound = prefix.map_or(tail_limit, |n| (n as usize).min(tail_limit));
        let stable = images::aligned(&spans, bound, grid);
        if stable == 0 {
            return (0, None);
        }
        // The tokenizer marks system/tools. Concurrent branches can also share the subsequent history.
        let marked = int_of(job.payload.fields.get("shared_prefix_tokens"))
            .filter(|&n| n > 0)
            .map_or(0, |n| images::aligned(&spans, stable.min(n as usize), grid));
        // Siblings that cannot fork read this prefix after the leader's prompt. A fork copies the slot, and a cut would
        // only change the prefill chunks of the leader.
        let siblings = self.siblings.iter().filter(|s| !s.leader().is_some_and(|leader| self.forks(&leader)));
        let peers = self.waiting.iter().chain(siblings);
        let cut = peers.map(|other| peer_cut(job, other, stable, grid, paged_qwen4)).max().unwrap_or(0);
        if cut > marked {
            if cut >= self.prefix_min_cut {
                (cut, Some(cut))
            } else {
                (0, None)
            }
        } else if marked >= self.prefix_min_cut {
            // A private frontier stays in the producer's slot until close. Only shared marks
            // can supply a portable snapshot while that slot is busy.
            (marked, None)
        } else {
            (0, None)
        }
    }

    // Locality probes must not install a wait for a job that admission has not visited.
    fn prefix_producer(&self, job: &SchedJob) -> Option<u64> {
        let grid = self.prefix_grid?;
        let paged = grid >= 64 && self.shared.config().policy().prefix_admission == PrefixAdmissionKind::PagedQsa;
        if paged && job.payload.fields.get("exact").is_some_and(Value::truthy) {
            return None;
        }
        // Request IDs never repeat. A cancelled producer disappears before the next admission pass.
        if let Some(&id) = self.prefix_waits.get(&job.key()) {
            if let Some(entry) = self.active.get(&id) {
                let waiting = !entry.ready && entry.prefilled < entry.prefix_cut as i64;
                return waiting.then_some(id);
            }
        }
        for (&id, entry) in &self.active {
            let cut = entry.prefix_cut;
            if cut > 0
                && !entry.ready
                && entry.prefilled < cut as i64
                && peer_cut(&entry.job, job, cut, grid, paged) == cut
            {
                return Some(id);
            }
        }
        None
    }

    pub(super) fn prefix_blocked(&self, job: &SchedJob) -> bool {
        self.prefix_producer(job).is_some()
    }

    pub(super) fn wait_for_prefix(&mut self, job: &Arc<SchedJob>) -> bool {
        let Some(id) = self.prefix_producer(job) else { return false };
        self.prefix_waits.insert(job.key(), id);
        true
    }
}

#[cfg(test)]
mod image_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyval::ints;
    use proptest::prelude::*;

    #[test]
    fn startup_lora_isolates_sessions_and_prefixes_without_changing_the_wire() {
        let make = |byte: u8, scale: f32, active: i64, ablate: i64| {
            let job = SchedJob::new(crate::dict! {"ids" => ints(&[1, 2, 3, 4, 5]), "ablate" => ablate});
            Batch::bind_lora(&job, &crate::traits::LoraIdentity {
                sha256: [byte; 32], scale, rank: 8, registered_modules: 1, active_modules: active,
            });
            assert!(!job.payload.fields.contains_key("startup_lora"));
            job
        };
        let stock = SchedJob::new(crate::dict! {"ids" => ints(&[1, 2, 3, 4, 5]), "ablate" => 0_i64});
        let inactive = make(1, 0.5, 0, 0);
        assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&inactive));
        assert_eq!(common_rows(&stock, &inactive, 4, 1), 4);
        // Host RuntimeDigest for the lowercase hex digest of [0xaa; 32].
        assert_eq!(
            Batch::startup_lora(&make(0xaa, 0.625, 1, 0)).as_deref(),
            Some("bf316acb59d4b70add748869dd380f2ed092fc17606fb3f3874b309b71ee17ed"),
        );
        let a = make(1, 1.0, 1, 0);
        let same = make(1, 1.0, 1, 0);
        assert_eq!(Batch::job_session_key(&a), Batch::job_session_key(&same));
        assert_eq!(common_rows(&a, &same, 4, 1), 4);
        for other in [stock, inactive, make(2, 1.0, 1, 0), make(1, 1.0_f32.next_up(), 1, 0), make(1, 1.0, 1, 1)] {
            assert_ne!(Batch::job_session_key(&a), Batch::job_session_key(&other));
            assert_eq!(common_rows(&a, &other, 4, 1), 0);
        }
    }

    #[test]
    fn incompatible_turns_never_wait_for_a_prefix() {
        let request = crate::dict! {"ids" => ints(&[1, 2, 3, 4, 5]), "max_tokens" => 1_i64};
        let a = SchedJob::new(request.clone());
        for (key, value) in [
            ("images", Value::List(vec![Value::Int(1)])),
            ("cache_control", Value::Str("refresh".into())),
            ("tenant", Value::Str("b".repeat(64))),
            ("model", Value::Str("other".into())),
            ("exact", Value::Bool(true)),
            ("spec", Value::Int(3)),
            ("mtp_prefix", Value::Int(32)),
            ("ablate", Value::Int(1)),
            ("rope", Value::Str("yarn:2".into())),
            ("lora_ids", Value::List(vec![Value::Int(1)])),
            ("steer_ids", Value::List(vec![Value::Int(2)])),
            ("loop_passes", Value::Int(2)),
        ] {
            let mut other = request.clone();
            other.insert(key.into(), value);
            assert_eq!(common_rows(&a, &SchedJob::new(other), 4, 2), 0, "{key}");
        }
    }

    #[test]
    fn a_routing_change_separates_slot_and_shared_prefix_keys() {
        let make = |k: i64, alpha: i64, thinking: i64| {
            let mut fields = crate::dict! {"ids" => ints(&[1, 2, 3, 4, 5]), "max_tokens" => 1_i64};
            if k != 0 {
                fields.insert("think_moe_top_k".into(), Value::Int(k));
                fields.insert("think_moe_alpha_norm".into(), Value::Int(alpha));
                fields.insert("in_thinking".into(), Value::Int(thinking));
            }
            SchedJob::new(fields)
        };
        let producer = make(16, 1, 1);
        for other in [make(0, 0, 0), make(8, 1, 1), make(16, 0, 1), make(16, 1, 0)] {
            assert_eq!(common_rows(&producer, &other, 4, 2), 0);
            assert_ne!(Batch::job_session_key(&producer), Batch::job_session_key(&other));
        }
        let closed = make(16, 1, 0);
        let mut resumed = closed.payload.clone();
        resumed.insert("think_moe_end".into(), Value::Int(2));
        let resumed = SchedJob::new(resumed);
        assert_eq!(common_rows(&closed, &resumed, 4, 2), 0);
        assert_ne!(Batch::job_session_key(&closed), Batch::job_session_key(&resumed));
        let same = make(16, 1, 1);
        assert_eq!(common_rows(&producer, &same, 4, 2), 4);
        assert_eq!(Batch::job_session_key(&producer), Batch::job_session_key(&same));
    }

    #[test]
    fn native_prefill_think_moe_start_shares_fresh_prompts_and_separates_resumed_routes() {
        let make = |k: i64, start: Option<i64>, end: Option<i64>| {
            let mut fields = crate::dict! {"ids" => ints(&[1, 2, 3, 4, 5]), "max_tokens" => 1_i64};
            if k != 0 {
                fields.insert("think_moe_top_k".into(), Value::Int(k));
                fields.insert("think_moe_alpha_norm".into(), Value::Int(0));
                fields.insert("in_thinking".into(), Value::Int(1));
            }
            if let Some(s) = start {
                fields.insert("think_moe_start".into(), Value::Int(s));
            }
            if let Some(e) = end {
                fields.insert("think_moe_end".into(), Value::Int(e));
            }
            SchedJob::new(fields)
        };
        let stock = make(0, None, None);
        let fresh_k14 = make(14, Some(5), None);
        let fresh_k12 = make(12, Some(5), None);
        // Fresh prompts with think_moe_start == prompt_len run native prefill and share prefixes + slot keys.
        assert_eq!(common_rows(&stock, &fresh_k14, 4, 2), 4);
        assert_eq!(common_rows(&fresh_k14, &fresh_k12, 4, 2), 4);
        assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&fresh_k14));
        assert_eq!(Batch::job_session_key(&fresh_k14), Batch::job_session_key(&fresh_k12));

        // Resumed prompts with think_moe_start < prompt_len alter the prompt suffix and stay isolated.
        let resumed_s3 = make(14, Some(3), None);
        let resumed_s2 = make(14, Some(2), None);
        assert_eq!(common_rows(&stock, &resumed_s3, 4, 2), 0);
        assert_eq!(common_rows(&fresh_k14, &resumed_s3, 4, 2), 0);
        assert_eq!(common_rows(&resumed_s3, &resumed_s2, 4, 2), 0);
        assert_ne!(Batch::job_session_key(&stock), Batch::job_session_key(&resumed_s3));
        assert_ne!(Batch::job_session_key(&resumed_s3), Batch::job_session_key(&resumed_s2));
        assert_eq!(common_rows(&resumed_s3, &make(14, Some(3), None), 4, 2), 4);

        // Malformed synthetic payload with 0 <= think_moe_end < think_moe_start == prompt_len stays isolated (L1).
        let malformed = make(14, Some(5), Some(2));
        assert_eq!(common_rows(&stock, &malformed, 4, 2), 0);
        assert_ne!(Batch::job_session_key(&stock), Batch::job_session_key(&malformed));

        // Router-bias resumed prompt without think_moe_top_k (think_moe_start < prompt_len) stays isolated too.
        let bias_resumed = make(0, Some(3), Some(4));
        assert_eq!(common_rows(&stock, &bias_resumed, 4, 2), 0);
        assert_ne!(Batch::job_session_key(&stock), Batch::job_session_key(&bias_resumed));
    }

    #[test]
    fn prefix_admission_plan_enables_paged_qwen4_with_zero_conversation_cache() {
        use super::super::batch_backend::prefix_admission_plan;
        // Auto-fit on Qwen4 with PLE margin sets conversation_cache_mib = 0 while kv_pool_op = true.
        for arch in ["qwen4_moe", "qwen4_exp", "qwen4_dense"] {
            assert_eq!(prefix_admission_plan(arch, 0, true, 8, Some(4096), false), (Some(64), 256), "{arch}");
            assert_eq!(prefix_admission_plan(arch, 2048, true, 8, Some(4096), false), (Some(64), 256), "{arch}");
            assert_eq!(prefix_admission_plan(arch, 2048, false, 8, Some(4096), false), (None, 0), "{arch}");
            assert_eq!(prefix_admission_plan(arch, 0, true, 1, Some(4096), false), (None, 0), "{arch}");
            // H2: CRUCIBLE_EXACT=1 disables off-grid prefix admission cuts on Qwen4/Flash-Next.
            assert_eq!(prefix_admission_plan(arch, 0, true, 8, Some(4096), true), (None, 0), "{arch} exact");
        }
        assert_eq!(prefix_admission_plan("glm5_next", 0, true, 4, Some(2048), false), (Some(2048), 0));
        assert_eq!(prefix_admission_plan("glm5_next", 0, false, 4, Some(2048), false), (None, 0));
        // H3: NemoChonk disables host checkpoints when conversation_cache_mib == 0, even though kv_pool=true.
        assert_eq!(prefix_admission_plan("nemochonk", 0, true, 4, Some(512), false), (None, 0));
        assert_eq!(prefix_admission_plan("nemochonk", 256, true, 4, Some(512), false), (Some(1), 256));
    }

    proptest! {
        #[test]
        fn shared_cut_stops_before_either_private_suffix(
            grid in 1usize..32, common in 0usize..128, extra in 0usize..48, bound in 0usize..192
        ) {
            let a = SchedJob::new(crate::dict! {"ids" => ints(&vec![1;common+extra])});
            let mut right = vec![1;common];
            right.push(2);
            let b = SchedJob::new(crate::dict! {"ids" => ints(&right)});
            let cut = common_rows(&a, &b, bound, grid);
            let expected = (0..=common.min(bound)).rev().find(|&i| i < common+extra && i%grid==0).unwrap_or(0);
            prop_assert_eq!(cut,expected);
            prop_assert_eq!(cut,common_rows(&b,&a,bound,grid));
        }
    }
}

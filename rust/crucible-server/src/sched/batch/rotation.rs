//! A paged engine can reassign a physical lane between two decode commands. Only committed
//! tokens belong to the client. Reopen them through the same path as a KV pressure pause.
use super::{id_value, Batch, LiveRequest, PausedJob};
use crate::sched::error::SchedResult;

// Count committed tokens rather than commands: a speculative pass can produce several tokens.
// A lease always gets through prefill, even when its prompt takes more than one pass.
const MIN_TURN: i64 = 8;
const MAX_TURN: i64 = 256;
const REPLAY_ROWS_PER_TOKEN: i64 = 1024;
const COLD_ROWS_PER_TOKEN: i64 = 64;
const MAX_COLD_TURN: i64 = 2048;

fn turn_tokens(e: &LiveRequest) -> i64 {
    // Amortize a cold replay on long contexts, but let a peer start before a long reply ends.
    let rows = e.effective_prompt_len();
    let target = (rows + REPLAY_ROWS_PER_TOKEN - 1) / REPLAY_ROWS_PER_TOKEN;
    let half_budget = (e.already_emitted + e.effective_max_tokens()) / 2;
    // Cache bypass and evictions can force the next open to replay the whole prompt. Scale
    // subsequent turns with the observed miss, not a cache policy guess. Keep the first turn short.
    let cold = if e.already_emitted > 0 { (rows - e.resumed_cached).max(0) } else { 0 };
    let recovery = (cold + COLD_ROWS_PER_TOKEN - 1) / COLD_ROWS_PER_TOKEN;
    target.min(MAX_TURN).max(recovery).min(half_budget).clamp(MIN_TURN, MAX_COLD_TURN)
}

impl Batch {
    pub(super) fn rotation_waits(&self, job: &PausedJob) -> bool {
        job.turn.is_some() && (job.paused_since.is_some() || self.kv_pool_blocked && !self.active.is_empty())
    }

    pub(super) fn needs_lease_end(&self, p: &PausedJob) -> bool {
        !self.active.is_empty() && self.completion_epoch <= p.paused_epoch
    }

    fn queued_needs(&mut self, now: f64) -> Vec<i64> {
        let mut needs = Vec::new();
        for i in 0..self.waiting.len() {
            let job = self.waiting[i].clone();
            if job.is_cancelled() {
                continue;
            }
            if job.after.as_ref().is_some_and(|after| self.running(after)) {
                break; // Admission stops here, even if a later job fits.
            }
            if self.compile_waits.get(&job.key()).is_some_and(|w| now < w.1) {
                continue;
            }
            // Like admission, prepared remote prompts bypass local prefix selection.
            let ready = match self.pd_retries.get_mut(&job.key()) {
                Some(retry) => retry.poll_prepared(),
                None => !self.wait_for_prefix(&job),
            };
            if ready {
                needs.push(job.ids_len() + job.max_tokens() - 1);
            }
        }
        needs
    }

    fn lane_victims(&mut self) -> Vec<u64> {
        let mut due = self
            .active
            .iter()
            .filter_map(|(&id, e)| {
                let due = e.count >= turn_tokens(e) || e.paused_since.is_some();
                (due && e.ready && e.held.is_none() && !self.holding(e) && !e.job.is_cancelled())
                    .then_some((e.slot_context, Some(id)))
            })
            .peekable();
        let Some(&(_, Some(first))) = due.peek() else { return Vec::new() };
        let now = self.mono();
        let mut needs = Vec::new();
        for p in &self.paused {
            if p.job.is_cancelled()
                || p.paused_since.is_some()
                || self.waits_at_cap(p)
                || self.compile_waits.get(&p.job.key()).is_some_and(|w| now < w.1)
            {
                continue;
            }
            let need = p.original_prompt_len + p.original_max_tokens - 1;
            // A queue cancellation can clear the capacity flag without releasing any pages.
            // One real close advances the epoch even if the free lane already fits this job.
            if self.needs_lease_end(p) && self.free_contexts.iter().any(|&context| context >= need) {
                return vec![first];
            }
            needs.push(need);
        }
        let mut lanes: Vec<_> = self
            .free_contexts
            .iter()
            .filter(|_| !self.kv_pool_blocked)
            .map(|&context| (context, None))
            .chain(due)
            .collect();
        needs.extend(self.queued_needs(now));
        let mut victims = Vec::new();
        for need in needs {
            if lanes.is_empty() {
                break;
            }
            // A free short lane cannot admit a long request. Preserve insertion order on ties.
            if let Some(i) = lanes.iter().position(|&(context, _)| context >= need) {
                victims.extend(lanes.remove(i).1);
            }
        }
        victims
    }

    pub(super) fn rotate_paged(&mut self) -> SchedResult<bool> {
        if !self.kv_pool_op || self.waiting.is_empty() && self.paused.is_empty() {
            return Ok(false);
        }
        let victims = self.lane_victims();
        for &id in &victims {
            self.command(crate::dict! {"op" => "close", "request_id" => id_value(id)}, None)?;
            self.arrivals += 1;
            self.park_lease(id, self.mono(), 0, Some(self.arrivals))?;
            self.lease_ended();
        }
        Ok(!victims.is_empty())
    }
}

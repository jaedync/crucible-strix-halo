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

    fn lane_victims(&self) -> Vec<u64> {
        let now = self.mono();
        let ready = |key| self.compile_waits.get(&key).is_none_or(|w| now >= w.1);
        let queued = self.waiting.iter().filter(|j| !j.is_cancelled() && ready(j.key()));
        let paused = self.paused.iter().filter(|p| {
            !p.job.is_cancelled() && p.paused_since.is_none() && !self.waits_at_cap(p) && ready(p.job.key())
        });
        let needs = paused
            .map(|p| p.original_prompt_len + p.original_max_tokens - 1)
            .chain(queued.map(|j| j.ids_len() + j.max_tokens() - 1));
        // A refused open needs pages even when there are unused lanes. A real close
        // returns pages before the next retry. Otherwise use free lanes before yielding.
        let mut lanes: Vec<_> =
            self.free_contexts.iter().filter(|_| !self.kv_pool_blocked).map(|&context| (context, None)).collect();
        for (&id, e) in &self.active {
            let due = e.count >= turn_tokens(e) || e.paused_since.is_some();
            if due && e.ready && e.held.is_none() && !self.holding(e) && !e.job.is_cancelled() {
                lanes.push((e.slot_context, Some(id)));
            }
        }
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

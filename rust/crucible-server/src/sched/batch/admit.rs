//! Queueing, arrival ordering, slot selection, request admission, pause/resume, cancellation, and PD retry.
use super::{
    as_id, id_value, key_error, protocol, Batch, LiveRequest, PausedAdmit, PausedJob, PdRetry, STAGE_POLL_SECONDS,
    WAITING_LIMIT,
};
use crate::sched::backend::{error_event, QUEUED_SECONDS};
use crate::sched::constraint;
use crate::sched::error::{SchedError, SchedResult};
use crate::sched::job::SchedJob;
use crate::sched::lines::{self, int_of};
use crate::sched::payload::Payload;
use crate::sched::slot_lru::SlotFinishReason;
use crate::sched::sync::lock;
use crucible_chat::Value;
use std::collections::VecDeque;
use std::sync::{mpsc, Arc};

enum CandidateOutcome {
    Skip,
    Wait,
    Done(bool),
    Open { slot_context: Option<i64>, prepared: Option<Box<Payload>> },
}

/// The rows that a slot must hold for a turn: the last token of the reply needs none.
fn tokens_needed(job: &SchedJob) -> i64 {
    job.ids_len() + job.max_tokens() - 1
}

impl PdRetry {
    // Poll before requesting a lane too. Keep a completed ticket until open consumes it.
    pub(super) fn poll_prepared(&mut self) -> bool {
        let Self::Preparing(rx) = self else { return true };
        let prepared = match rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return false,
            Err(mpsc::TryRecvError::Disconnected) => None,
        };
        *self = Self::Staging(prepared.map(Box::new));
        true
    }
}

impl Batch {
    /// server/batch_backend.py: _slot_for. The engine's rule: the smallest free slot that holds the prompt and every
    /// requested token. A kept slot is already closed in the engine, so opening a regular turn that fits a smaller
    /// kept slot would make the engine lease that kept slot instead of a larger free slot. Wait for the kept slot
    /// to clear first.
    pub fn slot_for(&self, job: &SchedJob) -> Option<i64> {
        self.slot_for_need(tokens_needed(job))
    }

    pub(super) fn slot_for_need(&self, need: i64) -> Option<i64> {
        let best = self.free_contexts.iter().copied().filter(|c| *c >= need).min()?;
        if self.kept.values().any(|(_, context, _)| need <= *context && *context < best) {
            return None;
        }
        Some(best)
    }

    fn take_waiting(&mut self, job: &Arc<SchedJob>) {
        if let Some(index) = self.waiting.iter().position(|j| Arc::ptr_eq(j, job)) {
            self.waiting.remove(index);
        }
    }

    /// Free pooled loop pass banks available for a new looped turn.
    /// Kept think-cap continuations reserve their pass banks until admitted, cancelled, or expired.
    pub fn free_loop_banks(&self) -> i64 {
        if self.loop_pass_banks <= 0 {
            return i64::MAX;
        }
        let active_used: i64 = self.active.values().map(|e| e.job.loop_banks_needed()).sum();
        let kept_used: i64 = self.kept.values().map(|(first, _, _)| first.loop_banks_needed()).sum();
        (self.loop_pass_banks - active_used - kept_used).max(0)
    }

    fn try_select_slot(&self, job: &Arc<SchedJob>, looped_blocked: &mut bool) -> Option<i64> {
        let need_banks = job.loop_banks_needed();
        if need_banks > 0 && (*looped_blocked || need_banks > self.free_loop_banks()) {
            *looped_blocked = true;
            return None;
        }
        self.slot_for(job).filter(|&slot| !self.paused_blocks_slot(slot, job.arrived()))
    }

    /// A job without a free slot does not wait on its disk read. That wait starts again with the next free slot.
    fn forget_slot_wait(&mut self, job: &Arc<SchedJob>) {
        if let Some(record) = self.staging.get_mut(&job.key()) {
            record.slot_from = None;
        }
    }

    fn try_admit_pd_retry(&mut self, job: &Arc<SchedJob>, looped_blocked: &mut bool) -> SchedResult<CandidateOutcome> {
        if self.compile_waits.get(&job.key()).is_some_and(|w| self.mono() < w.1) {
            return Ok(CandidateOutcome::Skip);
        }
        let Some(slot) = self.try_select_slot(job, looped_blocked) else {
            self.forget_slot_wait(job);
            return Ok(CandidateOutcome::Skip);
        };
        if !self.pd_retries.get_mut(&job.key()).expect("retry is owned by the worker").poll_prepared() {
            return Ok(CandidateOutcome::Skip);
        }
        let Some(PdRetry::Staging(ready)) = self.pd_retries.remove(&job.key()) else {
            unreachable!("the worker just prepared this ticket")
        };
        let prepared = ready.map(|p| *p);
        // The retry can observe a disconnect after our first check.
        // A failed attachment must not start a local read or prefill.
        if job.is_cancelled() || self.shared.closed.is_set() {
            self.take_waiting(job);
            self.shared.add_pending(-job.reserved_tokens());
            self.forget_job(job);
            return Ok(CandidateOutcome::Done(true));
        }
        if self.state_disk && job.ids_len() >= self.stage_min_tokens {
            let request = prepared.as_ref().unwrap_or(&job.payload);
            if !self.poll_stage(job, request, STAGE_POLL_SECONDS, true, 0, true)? {
                self.pd_retries.insert(job.key(), PdRetry::Staging(prepared.map(Box::new)));
                return Ok(CandidateOutcome::Wait);
            }
        }
        Ok(CandidateOutcome::Open { slot_context: Some(slot), prepared: prepared.map(Box::new) })
    }

    fn hot_slot_waiter_ready(
        &mut self,
        slot: i64,
        job: &Arc<SchedJob>,
        rest: &[Arc<SchedJob>],
        looped_blocked: bool,
    ) -> bool {
        if self.slot_lru.slots().is_empty() {
            return false;
        }
        let mono = self.mono();
        let sk = Self::job_session_key(job);
        let pfx = Self::job_prefix_tokens(job);
        let ptok = job.ids_len().max(0) as u64;
        if !self.slot_lru.would_evict_hot_large(slot, ptok, sk, &pfx, mono) {
            return false;
        }
        rest.iter().any(|other| {
            !other.is_cancelled()
                && !self.compile_waits.contains_key(&other.key())
                && other.after.as_ref().is_none_or(|a| !self.running(a))
                && (other.loop_banks_needed() == 0
                    || (!looped_blocked && other.loop_banks_needed() <= self.free_loop_banks()))
                && self.slot_for(other) == Some(slot)
                && !self.wait_for_prefix(other)
                && self.slot_lru.matches_hot_large_slot(
                    slot,
                    other.ids_len().max(0) as u64,
                    Self::job_session_key(other),
                    &Self::job_prefix_tokens(other),
                )
        })
    }

    fn evaluate_waiting_candidate(
        &mut self,
        idx: usize,
        job: &Arc<SchedJob>,
        snapshot: &[Arc<SchedJob>],
        looped_blocked: &mut bool,
        held_slots: &mut usize,
    ) -> SchedResult<CandidateOutcome> {
        // continue_job queues the continuation before it cancels the first job: wait for that close.
        if let Some(after) = &job.after {
            if !job.is_cancelled() && self.running(after) {
                return Ok(CandidateOutcome::Wait);
            }
        }
        if job.is_cancelled() {
            return Ok(CandidateOutcome::Open { slot_context: None, prepared: None });
        }
        if self.pd_retries.contains_key(&job.key()) {
            return self.try_admit_pd_retry(job, looped_blocked);
        }
        if let Some(wait) = self.compile_waits.get(&job.key()).copied() {
            // A turn whose grammar compiles opens again at its time; until then a later turn may take a free slot.
            // admit_successor opens the continuation that has the kept slot: the newest one of its first job.
            let keeps = job.after.as_ref().is_some_and(|first| {
                self.kept.contains_key(&first.key()) && first.successor().is_some_and(|newest| Arc::ptr_eq(&newest, job))
            });
            // An implicit grammar takes milliseconds, and a later turn can keep the slot for minutes: a slot stays free
            // for each such turn, and later turns can take only the other ones.
            let compiles = self.mono() < wait.1;
            if keeps || compiles && !job.has_implicit_constraint() {
                return Ok(CandidateOutcome::Skip);
            }
            return Ok(match self.try_select_slot(job, looped_blocked) {
                Some(_) if compiles => {
                    *held_slots += 1;
                    let need = tokens_needed(job);
                    let free = self.free_contexts.iter().filter(|context| **context >= need).count();
                    if free > *held_slots { CandidateOutcome::Skip } else { CandidateOutcome::Wait }
                }
                Some(slot) => CandidateOutcome::Open { slot_context: Some(slot), prepared: None },
                None => CandidateOutcome::Skip,
            });
        }
        let Some(slot) = self.try_select_slot(job, looped_blocked) else {
            self.forget_slot_wait(job);
            return Ok(CandidateOutcome::Skip);
        };
        // Size/heat-aware slot protection: if admitting this cold/helper job would evict a hot large
        // resident slot (>= 100K tokens, heat > 0) AND a queued returning turn of that hot session is
        // ready for the same slot class, let the hot session reclaim its slot first.
        if self.hot_slot_waiter_ready(slot, job, &snapshot[idx + 1..], *looped_blocked) {
            return Ok(CandidateOutcome::Skip);
        }
        if self.wait_for_prefix(job) {
            return Ok(CandidateOutcome::Skip);
        }
        // The disk read runs before the open, so the open restores from memory (FIFO: later turns wait too).
        let position = self.position(job);
        if self.state_disk && !self.staged(job, STAGE_POLL_SECONDS, true, position, true)? {
            return Ok(CandidateOutcome::Wait);
        }
        Ok(CandidateOutcome::Open { slot_context: Some(slot), prepared: None })
    }

    /// FIFO by arrival cohort. Within a cohort, prefer a ready image cluster or expert overlap.
    /// Stock turns (0 loop banks) bypass a bank-blocked looped head; looped turns stay FIFO behind the head looped
    /// turn so wide requests (such as T=4) never starve behind smaller T=2 turns.
    pub fn admit(&mut self) -> SchedResult<bool> {
        while self.waiting.len() < WAITING_LIMIT || (!self.kept.is_empty() && self.successors().is_empty()) {
            match self.shared.jobs.get_nowait() {
                Some(job) => self.accept(job),
                None => break,
            }
        }
        if !self.kept.is_empty() && self.admit_successor()? {
            return Ok(true);
        }
        // Cancelled turns behind a head that waits for its disk read leave here and give back their tokens.
        if self.sweep_cancelled() {
            return Ok(true);
        }
        // Resume LIFO-paused sessions ahead of brand-new waiting sessions as soon as pages free up.
        let first = self.waiting.front().map_or(u64::MAX, |job| job.arrived());
        match self.admit_paused(first)? {
            PausedAdmit::Admitted => return Ok(true),
            PausedAdmit::Busy => return Ok(false),
            PausedAdmit::None => {}
        }
        if self.state_disk {
            self.stage_ahead()?;
        }
        self.apply_pending_slot_outcomes();
        if self.kv_pool_blocked && !self.active.is_empty() {
            return Ok(false);
        }
        self.kv_pool_blocked = false;
        let mut looped_blocked = false;
        let mut held_slots = 0;
        let mut snapshot: Vec<Arc<SchedJob>> = self.waiting.iter().cloned().collect();
        self.prefer_locality(&mut snapshot);
        for (idx, job) in snapshot.iter().enumerate() {
            match self.evaluate_waiting_candidate(idx, job, &snapshot, &mut looped_blocked, &mut held_slots)? {
                CandidateOutcome::Skip => continue,
                CandidateOutcome::Wait => return Ok(false),
                CandidateOutcome::Done(result) => return Ok(result),
                CandidateOutcome::Open { slot_context, prepared } => {
                    if self.state_disk {
                        self.staging.remove(&job.key());
                        self.queued_polls.remove(&job.key());
                    }
                    self.take_waiting(job);
                    let Some(slot) = slot_context else {
                        self.shared.add_pending(-job.reserved_tokens());
                        self.forget_job(job);
                        return Ok(true);
                    };
                    return self.open_waiting(job, slot, prepared.map(|p| *p));
                }
            }
        }
        // A grammar or prefix wait can leave a lane free despite an earlier arrival.
        if first != u64::MAX && !self.free_contexts.is_empty() && self.paused.iter().any(|p| p.turn.is_some()) {
            return Ok(matches!(self.admit_paused(u64::MAX)?, PausedAdmit::Admitted));
        }
        Ok(false)
    }

    /// server/batch_backend.py: _sweep_cancelled. Remove the cancelled waiting and paused turns and give back their tokens.
    pub fn sweep_cancelled(&mut self) -> bool {
        let mut removed_any = false;
        let mut kept_paused = VecDeque::with_capacity(self.paused.len());
        while let Some(pj) = self.paused.pop_front() {
            if pj.job.is_cancelled() {
                self.forget_job(&pj.job);
                self.kv_pool_blocked = false;
                removed_any = true;
            } else {
                kept_paused.push_back(pj);
            }
        }
        self.paused = kept_paused;

        let cancelled: Vec<Arc<SchedJob>> = self.waiting.iter().filter(|j| j.is_cancelled()).cloned().collect();
        if cancelled.is_empty() {
            return removed_any;
        }
        self.waiting.retain(|j| !j.is_cancelled() || !cancelled.iter().any(|c| Arc::ptr_eq(c, j)));
        self.kv_pool_blocked = false;
        self.shared.add_pending(-cancelled.iter().map(|j| j.reserved_tokens()).sum::<i64>());
        for job in &cancelled {
            self.forget_job(job);
        }
        true
    }

    /// The preempted job got the last token below its think cap. Its client answers with a continuation, so a resume would
    /// decode past the cap. As in a held slot (append.rs), the wait ends after output_timeout or when the thought closed.
    pub(super) fn waits_at_cap(&self, pj: &PausedJob) -> bool {
        let generated = pj.generated_tokens.len() as i64;
        !pj.job.is_cancelled()
            && generated < pj.original_max_tokens
            && pj.job.think_cap_value() == Some(generated)
            && self.mono() - pj.paused_at < self.output_timeout
    }

    /// True if any resumable paused job can use `slot` (anti-starvation without blocking smaller slots or
    /// unrelated jobs behind a paused job waiting at its cap or in grammar compilation backoff). The backoff of an
    /// implicit grammar is short, so its job keeps its place.
    pub(in crate::sched) fn paused_blocks_slot(&self, slot: i64, arrival: u64) -> bool {
        let now = self.mono();
        self.paused.iter().any(|pj| {
            pj.turn.is_none_or(|t| t < arrival)
                && !self.rotation_waits(pj)
                && !pj.job.is_cancelled()
                && !self.waits_at_cap(pj)
                && (pj.job.has_implicit_constraint()
                    || !self.compile_waits.get(&pj.job.key()).is_some_and(|w| now < w.1))
                && pj.original_prompt_len + pj.original_max_tokens - 1 <= slot
        })
    }

    /// Pressure pauses keep the original ID order. Voluntary yields follow in turn order.
    pub(in crate::sched) fn insert_paused(&mut self, pj: PausedJob) {
        pj.job.show_waiting();
        let key = |p: &PausedJob| (p.turn, p.original_request_id);
        let later = |other: &PausedJob| key(other) > key(&pj);
        let pos = self.paused.iter().position(later).unwrap_or(self.paused.len());
        self.paused.insert(pos, pj);
    }

    /// Re-admit the oldest eligible LIFO-paused session as soon as an older session completes or a fitting slot opens.
    /// Scans in arrival order so a paused head waiting on `compile_waits` or a larger slot class never deadlocks a
    /// smaller free slot, while preserving strict FIFO among paused jobs competing for the same slot class.
    fn admit_paused(&mut self, before: u64) -> SchedResult<PausedAdmit> {
        let now = self.mono();
        let mut blocked_min_need: Option<i64> = None;
        let mut chosen: Option<(usize, i64)> = None;
        for (idx, pj) in self.paused.iter().enumerate() {
            if pj.job.is_cancelled() {
                let pj = self.paused.remove(idx).expect("checked index");
                self.forget_job(&pj.job);
                self.kv_pool_blocked = false;
                return Ok(PausedAdmit::Admitted);
            }
            if pj.turn.is_some_and(|turn| turn >= before) {
                break;
            }
            if self.waits_at_cap(pj) || self.rotation_waits(pj) {
                continue;
            }
            let need = pj.original_prompt_len + pj.original_max_tokens - 1;
            // Respect grammar compilation backoff if a resumed constrained job hit compile_pending (M1).
            if self.compile_waits.get(&pj.job.key()).is_some_and(|w| now < w.1) {
                if pj.job.has_implicit_constraint() {
                    blocked_min_need = Some(blocked_min_need.map_or(need, |m| m.min(need)));
                }
                continue;
            }
            let Some(slot_context) = self.slot_for_need(need) else {
                continue;
            };
            // Prevent thrash re-admission until at least one active session finishes/cancels or zero remain.
            if self.needs_lease_end(pj) {
                blocked_min_need = Some(blocked_min_need.map_or(need, |m| m.min(need)));
                continue;
            }
            if blocked_min_need.is_some_and(|min_need| slot_context >= min_need) {
                continue;
            }
            chosen = Some((idx, slot_context));
            break;
        }
        let Some((index, slot_context)) = chosen else {
            return Ok(PausedAdmit::None);
        };
        let pj = self.paused.remove(index).expect("checked index");
        let already = pj.generated_tokens.len() as i64;
        let remaining = pj.original_max_tokens - already;
        if remaining <= 0 {
            let mut done = crate::dict! {
                "event" => "done",
                "finish_reason" => "length",
                "prompt_tokens" => pj.original_prompt_len,
                "completion_tokens" => already,
                "slot_context" => slot_context,
            };
            Self::restore_prompt_counts(&pj.job, pj.original_prompt_len, &mut done);
            if self.shared.config().log_prefix_cache {
                let prompt_tokens = pj.original_prompt_len.max(0);
                let cached_tokens = int_of(done.get("cached_tokens")).unwrap_or(0);
                let cache_control = pj.job.wire_cache_control();
                let crid = pj.job.turn_get("client_request_id");
                let line = lines::prefix_cache_line(
                    &id_value(pj.original_request_id),
                    crid.as_ref(),
                    prompt_tokens,
                    cached_tokens,
                    None,
                    cache_control.as_deref(),
                );
                self.shared.emit(&line);
            }
            let stamped = self.shared.stamp(&pj.job, Value::Dict(done));
            self.deliver(&pj.job, stamped)?;
            self.forget_job(&pj.job);
            return Ok(PausedAdmit::Admitted);
        }
        let config = self.shared.config();
        let resumed_payload = pj
            .job
            .payload
            .with_resumed_tokens(
                &pj.generated_tokens,
                remaining,
                pj.original_prompt_len,
                int_of(pj.job.turn_get("optional_think_start").as_ref()),
                &config,
            )
            .with_pause_id(pj.paused_generation, &config);
        drop(config);
        let dropped = pj.job.constraint_dropped();
        let resumed_payload = if dropped { resumed_payload.without_constraint() } else { resumed_payload };
        self.open_resumed(pj, slot_context, resumed_payload)
    }

    /// The engine ID of the next open: the reserved one of the request, or a new one.
    fn next_engine_id(&mut self, reserved: Option<u64>) -> SchedResult<u64> {
        if self.next_id >= 1u128 << 64 {
            return protocol("The request ID limit was reached. Restart the worker.");
        }
        let id = reserved.unwrap_or_else(|| self.shared.claim_request_id(self.next_id as u64));
        self.next_id = self.next_id.max(u128::from(id) + 1);
        Ok(id)
    }

    fn open_resumed(&mut self, pj: PausedJob, slot_context: i64, resumed_payload: Payload) -> SchedResult<PausedAdmit> {
        let id = self.next_engine_id(None)?;
        let index = self.free_contexts.iter().position(|c| *c == slot_context).ok_or_else(|| SchedError::Other {
            kind: "ValueError".into(),
            at: "batch_backend.py: free_contexts.remove".into(),
        })?;
        self.free_contexts.remove(index);
        let already = pj.generated_tokens.len() as i64;
        // The siblings of a leader that paused in its prompt still wait to copy it (fork.rs).
        let children = if already == 0 { self.fork_children(&pj.job) } else { 0 };
        let mut entry = LiveRequest::new(pj.job.clone());
        entry.already_emitted = already;
        entry.original_prompt_len = pj.original_prompt_len;
        entry.resumed_prompt_len = Some(pj.original_prompt_len + already);
        entry.resumed_max_tokens = Some(pj.original_max_tokens - already);
        entry.pause_at = int_of(resumed_payload.fields.get("pause_at"));
        entry.generated_tokens = pj.generated_tokens.clone();
        entry.paused_count = pj.paused_count;
        entry.original_request_id = Some(pj.original_request_id);
        entry.paused_since = pj.paused_since;
        entry.admitted_at = self.mono();
        entry.slot_context = slot_context;
        pj.job.set_wire_cache_control(resumed_payload.fields.get("cache_control").and_then(Value::as_str));
        self.active.insert(id, entry);
        pj.job.show_admitted(0);
        self.resuming_job = Some(pj);
        self.sync_count();
        let mut payload = crate::dict! {"op" => "open", "request_id" => id_value(id)};
        if children != 0 {
            payload.insert("fork_children".into(), Value::Int(children as i64));
        }
        let prompt = resumed_payload.prompt.as_ref().filter(|_| self.command_stub.is_none());
        if prompt.is_none() {
            payload.insert("request".into(), Value::Dict((*resumed_payload).clone()));
        }
        self.run_command(payload, None, prompt)?;
        // A spill can finish after the last peer closes. A successful retry then
        // clears the capacity block without another completion to advance the epoch.
        if self.active.contains_key(&id) {
            self.kv_pool_blocked = false;
            return Ok(PausedAdmit::Admitted);
        }
        Ok(if self.kv_pool_blocked { PausedAdmit::Busy } else { PausedAdmit::Admitted })
    }

    /// server/batch_backend.py: _compile_pending. The engine refused the open because the grammar still compiles:
    /// the turn holds no slot meanwhile, goes back to its place in the line and opens again after
    /// COMPILE_POLL_SECONDS. Other turns may take the free slot. After COMPILE_WAIT_SECONDS it ends with
    /// COMPILE_TIMEOUT. A turn whose implicit grammar the engine refused, or did not compile in
    /// IMPLICIT_WAIT_SECONDS, opens again at once without it. So do the next such turns, until a grammar opens.
    pub(super) fn compile_pending(
        &mut self,
        id: u64,
        entry: LiveRequest,
        resumed: Option<PausedJob>,
    ) -> SchedResult<()> {
        let job = entry.job.clone();
        self.free_contexts.push(entry.slot_context);
        let now = self.mono();
        let first = self.compile_waits.get(&job.key()).map_or(now, |w| w.0);
        let slow = self.grammars_are_slow || now - first > constraint::IMPLICIT_WAIT_SECONDS;
        if slow && job.drop_implicit_constraint() {
            self.grammars_are_slow = true;
            let error = Value::str(constraint::PENDING_CODE);
            self.shared.emit(&lines::engine_error_line_now(&id_value(entry.shown_id(id)), "open", Some(&error), true));
        }
        let dropped = job.constraint_dropped();
        if now - first > constraint::COMPILE_WAIT_SECONDS && !dropped {
            self.deliver(&job, error_event(constraint::COMPILE_TIMEOUT))?;
            self.forget_job(&job);
            // As in release(): a request ended, and the slot can come from a closed first job.
            self.kv_pool_blocked = false;
            self.completion_epoch = self.completion_epoch.saturating_add(1);
            return Ok(());
        }
        let again = if dropped { now } else { now + constraint::COMPILE_POLL_SECONDS };
        self.compile_waits.insert(job.key(), (first, again));
        if let Some(pj) = resumed {
            // M1: Preserve paused resume state (already_emitted + generated_tokens) instead of downgrading to waiting.
            self.insert_paused(pj);
        } else {
            self.requeue(job);
        }
        Ok(())
    }

    /// server/batch_backend.py: _forget_job
    pub fn forget_job(&mut self, job: &Arc<SchedJob>) {
        job.set_held(false);
        if self.shared.pd.is_some() {
            lock(&job.pd_lease).take();
        }
        self.pd_retries.remove(&job.key());
        self.compile_waits.remove(&job.key());
        self.prefix_waits.remove(&job.key());
        if self.state_disk {
            self.staging.remove(&job.key());
            self.queued_polls.remove(&job.key());
        }
        self.shared.forget_job(job);
        self.sync_count();
    }

    /// server/batch_backend.py: _open
    fn open_waiting(&mut self, job: &Arc<SchedJob>, slot_context: i64, prepared: Option<Payload>) -> SchedResult<bool> {
        // A submitter can run while open waits on the engine. Keep the reservation until we know
        // whether the engine put this job back in the queue. Never hold the lock over I/O.
        let result = self.open_with(job, slot_context, prepared, None);
        if !self.waiting.iter().any(|waiting| Arc::ptr_eq(waiting, job)) {
            self.shared.add_pending(-job.reserved_tokens());
        }
        result
    }

    pub fn open(&mut self, job: &Arc<SchedJob>, slot_context: i64) -> SchedResult<bool> {
        self.open_with(job, slot_context, None, None)
    }

    fn handle_pd_after_open(&mut self, id: u64, job: &Arc<SchedJob>, slot_context: i64) -> SchedResult<()> {
        let Some(router) = &self.shared.pd else { return Ok(()) };
        let Some(entry) = self.active.get(&id) else { return Ok(()) };
        if let Some(lease) = lock(&job.pd_lease).take() {
            if entry.prefilled < job.ids_len() {
                self.emit(&format!("pd_duplicate rows={} cached={}", job.ids_len(), entry.prefilled));
            }
            lease.claim();
        }
        let threshold = job.pd_threshold.swap(0, std::sync::atomic::Ordering::Relaxed);
        let cached = entry.prefilled as usize;
        if threshold == 0 || (job.ids_len() as usize).saturating_sub(cached) < threshold || job.is_cancelled() {
            return Ok(());
        }
        let Some(task) = router.prepare_miss(job, cached) else { return Ok(()) };
        const MAX_PD_WORKERS: usize = 16;
        let workers = self.pd_workers.get_or_insert_with(|| Arc::new(()));
        // One permanent owner plus up to one permit per helper.
        if Arc::strong_count(workers) > MAX_PD_WORKERS {
            return Ok(()); // Saturated: keep the current local lease.
        }
        let permit = workers.clone();
        // Open reported fewer cached rows than the hint predicted. Close
        // before prefill, keeping job ownership, cancellation and the queue
        // reservation. Only the worker can reopen the job or touch a slot.
        self.command(crate::dict! {"op" => "close", "request_id" => id_value(id)}, None)?;
        self.active.shift_remove(&id);
        if self.last_prefill_id == Some(id) {
            self.last_prefill_id = None;
        }
        self.slot_lru.release_if_busy(id, SlotFinishReason::Cancelled, self.mono());
        self.free_contexts.push(slot_context);
        self.requeue(job.clone());
        let (tx, rx) = mpsc::channel();
        self.pd_retries.insert(job.key(), PdRetry::Preparing(rx));
        let job = job.clone();
        let shared = self.shared.clone();
        // A failed spawn disconnects the channel and falls back locally.
        let _ = std::thread::Builder::new().name("pd-retry".into()).spawn(move || {
            let _permit = permit;
            let mut gone = || job.is_cancelled() || shared.closed.is_set();
            let prepared = if gone() { None } else { task.run(&mut gone).ok().flatten() };
            let _ = tx.send(prepared);
            shared.work_ready.set();
        });
        self.sync_count();
        Ok(())
    }

    /// fork_from: the lease that this job copies (fork.rs).
    pub(in crate::sched) fn open_with(
        &mut self,
        job: &Arc<SchedJob>,
        slot_context: i64,
        prepared: Option<Payload>,
        fork_from: Option<u64>,
    ) -> SchedResult<bool> {
        if let Some(stub) = self.open_stub.as_mut() {
            return Ok(stub(job, slot_context));
        }
        let id = self.next_engine_id(job.take_unused_id())?;
        let index = self.free_contexts.iter().position(|c| *c == slot_context).ok_or_else(|| SchedError::Other {
            kind: "ValueError".into(),
            at: "batch_backend.py: free_contexts.remove".into(),
        })?;
        self.free_contexts.remove(index);
        self.prefix_waits.remove(&job.key());
        // A copied slot has the whole prompt, so no peer waits for a part of it.
        let (cut, upgraded_shared) = if fork_from.is_some() { (0, None) } else { self.plan_prefix(job) };
        let mut entry = LiveRequest::new(job.clone());
        entry.prefix_cut = cut;
        entry.admitted_at = self.mono();
        entry.slot_context = slot_context;
        self.apply_pending_slot_outcomes();
        self.active.insert(id, entry);
        job.show_admitted(0);
        let now = self.now();
        job.with_turn(|turn| {
            // A second open has another engine ID. The log lines keep the reserved ID, or else the ID of the first open.
            let request_id = job.request_id().or_else(|| as_id(turn.get("request_id"))).unwrap_or(id);
            turn.insert("request_id".into(), id_value(request_id));
            turn.insert("t_admit".into(), Value::Float(now));
            turn.insert("t_first_gpu".into(), Value::Float(now));
            let submit = turn.get("t_submit").and_then(|v| {
                lines::int_of(Some(v)).map(|i| i as f64).or(match v {
                    Value::Float(f) => Some(*f),
                    _ => None,
                })
            });
            turn.insert("queued".into(), Value::Bool(submit.is_some_and(|s| now - s > QUEUED_SECONDS)));
        });
        self.sync_count();
        let mut payload = crate::dict! {"op" => "open", "request_id" => id_value(id)};
        if let Some(leader) = fork_from {
            payload.insert("fork_from".into(), id_value(leader));
        }
        let children = self.fork_children(job);
        if children != 0 {
            payload.insert("fork_children".into(), Value::Int(children as i64));
        }
        let upgraded = if prepared.is_none() { upgraded_shared.map(|n| job.payload.with_shared_prefix(n)) } else { None };
        let request = prepared.as_ref().or(upgraded.as_ref()).unwrap_or(&job.payload);
        let bare = job.constraint_dropped().then(|| request.without_constraint());
        let request = bare.as_ref().unwrap_or(request);
        job.set_wire_cache_control(request.fields.get("cache_control").and_then(Value::as_str));
        let prompt = request.prompt.as_ref().filter(|_| self.command_stub.is_none());
        if prompt.is_none() {
            payload.insert("request".into(), Value::Dict((**request).clone()));
        }
        self.run_command(payload, None, prompt)?;
        if !self.active.contains_key(&id) {
            if let Some(p) = prepared {
                if self.waiting.iter().any(|w| Arc::ptr_eq(w, job)) {
                    self.pd_retries.insert(job.key(), PdRetry::Staging(Some(Box::new(p))));
                }
            }
            if self.kv_pool_blocked {
                // Requeued to waiting due to kv_pool_busy; yield so the worker loop sleeps instead of spinning.
                return Ok(false);
            }
        }
        self.handle_pd_after_open(id, job, slot_context)?;
        Ok(true)
    }

    /// server/batch_backend.py: _cancelled. Close the cancelled leases; a first job whose continuation is queued
    /// keeps its slot for it.
    pub fn cancelled(&mut self) -> SchedResult<bool> {
        let mut progress = false;
        let ids: Vec<u64> = self.active.keys().copied().collect();
        for request_id in ids {
            let Some(entry) = self.active.get(&request_id) else { continue };
            if !entry.job.is_cancelled() {
                continue;
            }
            let job = entry.job.clone();
            if !entry.ready {
                // Start plan B1a: the prompt rows that this prefill computed and nobody uses.
                let prefilled = entry.prefilled;
                job.with_turn(|turn| {
                    let opened = if entry.original_request_id.is_some() {
                        entry.resumed_cached
                    } else {
                        int_of(turn.get("opened_cached")).unwrap_or(0)
                    };
                    turn.insert("cancel_prefill_tokens".into(), Value::Int((prefilled - opened).max(0)));
                });
            }
            self.command(crate::dict! {"op" => "close", "request_id" => id_value(request_id)}, None)?;
            let follow = job.successor();
            match follow {
                Some(follow) if !follow.is_cancelled() && !self.running(&follow) => {
                    let entry = self
                        .active
                        .shift_remove(&request_id)
                        .ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
                    let now = self.mono();
                    self.slot_lru.finish_request(request_id, SlotFinishReason::Length, None, now);
                    self.forget_job(&job);
                    self.kept.insert(job.key(), (job.clone(), entry.slot_context, now));
                }
                _ => {
                    let now = self.mono();
                    self.slot_lru.finish_request(request_id, SlotFinishReason::Cancelled, None, now);
                    self.release(request_id)?;
                }
            }
            progress = true;
        }
        self.sync_count();
        Ok(progress)
    }

    /// server/batch_backend.py: _running
    pub fn running(&self, job: &Arc<SchedJob>) -> bool {
        self.active.values().any(|entry| Arc::ptr_eq(&entry.job, job))
    }

    /// server/batch_backend.py: _successors
    fn successors(&self) -> Vec<Arc<SchedJob>> {
        self.waiting
            .iter()
            .filter(|j| j.after.as_ref().is_some_and(|a| self.kept.contains_key(&a.key())))
            .cloned()
            .collect()
    }

    /// server/batch_backend.py: _admit_successor. Open the continuation of a kept slot first. A cancelled
    /// continuation, or one that never arrives within KEEP_SECONDS, frees the slot. A continuation whose grammar compiles
    /// has the limit of the compile instead: one long command of a peer takes more than KEEP_SECONDS.
    fn admit_successor(&mut self) -> SchedResult<bool> {
        let now = self.mono();
        // Admitting smaller kept classes first avoids a larger kept successor taking a smaller kept slot.
        let mut kept: Vec<(usize, Arc<SchedJob>, i64, f64)> =
            self.kept.iter().map(|(k, (first, slot, since))| (*k, first.clone(), *slot, *since)).collect();
        kept.sort_by_key(|(_, _, slot, _)| *slot);
        for (key, first, slot_context, since) in kept {
            // A successor that nobody holds any more can never open: it counts as cancelled.
            let follow = first.successor();
            let gone = follow.as_ref().is_none_or(|f| f.is_cancelled());
            let queued = follow.as_ref().is_some_and(|f| self.waiting.iter().any(|j| Arc::ptr_eq(j, f)));
            let short_of_banks = follow.as_ref().is_some_and(|f| {
                let reserved = first.loop_banks_needed().saturating_add(self.free_loop_banks());
                self.loop_pass_banks > 0 && f.loop_banks_needed() > reserved
            });
            // compile_pending ends this wait, so the client gets its error also when the pool is full.
            let compiles = queued && follow.as_ref().is_some_and(|f| self.compile_waits.contains_key(&f.key()));
            if gone || (now - since > self.keep_seconds && (!compiles || short_of_banks)) {
                self.kept.shift_remove(&key);
                self.free_contexts.push(slot_context);
                self.kv_pool_blocked = false;
                self.completion_epoch = self.completion_epoch.saturating_add(1);
                if let (true, true, Some(follow)) = (gone, queued, follow.as_ref()) {
                    self.take_waiting(follow);
                    self.shared.add_pending(-follow.ids_len());
                    self.forget_job(follow);
                }
                return Ok(true);
            }
            if let (true, Some(follow)) = (queued, follow) {
                if self.compile_waits.get(&follow.key()).is_some_and(|wait| now < wait.1) {
                    continue;
                }
                if short_of_banks {
                    continue;
                }
                let need = tokens_needed(&follow);
                let chosen = self
                    .free_contexts
                    .iter()
                    .copied()
                    .chain(self.kept.values().map(|(_, context, _)| *context))
                    .filter(|c| *c >= need)
                    .min();
                let Some(chosen) = chosen else {
                    self.kept.shift_remove(&key);
                    self.free_contexts.push(slot_context);
                    self.kv_pool_blocked = false;
                    self.completion_epoch = self.completion_epoch.saturating_add(1);
                    return Ok(true);
                };
                if chosen == slot_context || self.free_contexts.contains(&chosen) {
                    self.free_contexts.push(slot_context);
                } else {
                    // Engine FreeSlot picks a kept slot of another class. Its continuation gets slot_context, so it must
                    // fit there. If not, this one waits: the other can have a grammar that compiles.
                    let other = self.kept.values_mut().find(|(other, context, _)| {
                        *context == chosen && other.successor().is_none_or(|f| tokens_needed(&f) <= slot_context)
                    });
                    let Some((_, other_context, _)) = other else { continue };
                    *other_context = slot_context;
                    self.free_contexts.push(chosen);
                }
                self.kept.shift_remove(&key);
                self.take_waiting(&follow);
                let opened = self.open_waiting(&follow, chosen, None)?;
                self.keep_while_compiling(first, &follow, chosen);
                return Ok(opened);
            }
        }
        Ok(false)
    }

    /// The open of a continuation gave its slot back because the grammar compiles. Keep the slot for the next open: a full
    /// pool stops usual admission, and the client of this reply already has its first part.
    fn keep_while_compiling(&mut self, first: Arc<SchedJob>, follow: &Arc<SchedJob>, slot_context: i64) {
        if !self.compile_waits.contains_key(&follow.key()) {
            return;
        }
        if follow.is_cancelled() {
            // The client left during the open. The slot is free, as for a continuation that is gone.
            self.kv_pool_blocked = false;
            self.completion_epoch = self.completion_epoch.saturating_add(1);
            return;
        }
        if let Some(index) = self.free_contexts.iter().position(|context| *context == slot_context) {
            self.free_contexts.remove(index);
            self.kept.insert(first.key(), (first, slot_context, self.mono()));
        }
    }
}

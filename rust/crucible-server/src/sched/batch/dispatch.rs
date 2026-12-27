//! Round planning, prefill/decode step dispatch, prefill batching, and Nano tail burst coordination.
use super::{
    id_value, ids_value, protocol, Batch, LiveRequest, AR_DECODERS, CAP_HOLD_SECONDS, NANO_BURST_SECONDS,
    NANO_BURST_STEPS, NANO_CONTENDED_ROWS, NANO_FULL_ROWS, NANO_TAIL_TOKENS, SMALL_ROW_CHUNK,
};
use crate::sched::backend::{error_event, Shared, OUTPUT_TIMED_OUT};
use crate::sched::error::SchedResult;
use crate::sched::job::SchedJob;
use crate::sched::lines;
use crate::sched::prefill_adapt;
use crate::sched::scheduler::{
    choose_with, encoder_rows, interleave_passes, packed_mode, Action, ChooseOptions, PendingPrefill,
    BURST_SHORT_ROWS, ENCODER_SLICE_BAND,
};
use crate::sched::sync::lock;
use crucible_chat::Value;
use std::collections::VecDeque;
use std::sync::Arc;

impl Batch {
    fn check_output_room_parts(
        shared: &Shared,
        job: &Arc<SchedJob>,
        paused_since: &mut Option<f64>,
        room: usize,
        output_timeout: f64,
        now: f64,
    ) -> SchedResult<bool> {
        let events = &job.events;
        if events.qsize() + room <= events.maxsize() {
            *paused_since = None;
            return Ok(true);
        }
        if paused_since.is_none() {
            *paused_since = Some(now);
        } else if paused_since.is_some_and(|since| now - since >= output_timeout) {
            // At least one slot stays free while paused, so the terminal error needs no network wait.
            if !shared.try_deliver(job, error_event(OUTPUT_TIMED_OUT)) {
                return protocol("The batch output queue exceeded its reserved capacity.");
            }
            job.cancel_job();
        }
        Ok(false)
    }

    /// Enforce output_timeout across active (including held) and LIFO-paused consumers.
    /// Timed-out paused jobs are evicted immediately; timed-out active jobs are cancelled so the
    /// caller closes and removes them in the same `work_once` pass.
    pub fn expire_output_timeouts(&mut self) -> SchedResult<bool> {
        let now = self.mono();
        let pass_budget = self.pass_event_budget();
        let timeout = self.output_timeout;
        let mut expired = false;
        for entry in self.active.values_mut() {
            if entry.job.is_cancelled() {
                continue;
            }
            let room = if Self::speculative(entry) { pass_budget } else { 3 };
            let _ = Self::check_output_room_parts(&self.shared, &entry.job, &mut entry.paused_since, room, timeout, now)?;
            if entry.job.is_cancelled() {
                expired = true;
            }
        }
        let mut kept = VecDeque::with_capacity(self.paused.len());
        let mut forgot = Vec::new();
        while let Some(mut pj) = self.paused.pop_front() {
            if pj.job.is_cancelled() {
                kept.push_back(pj);
                continue;
            }
            let room = if Self::job_speculative(&pj.job) { pass_budget } else { 3 };
            let _ = Self::check_output_room_parts(&self.shared, &pj.job, &mut pj.paused_since, room, timeout, now)?;
            if pj.job.is_cancelled() {
                forgot.push(pj.job);
                expired = true;
            } else {
                kept.push_back(pj);
            }
        }
        self.paused = kept;
        if !forgot.is_empty() {
            self.kv_pool_blocked = false;
            for job in forgot {
                self.forget_job(&job);
            }
        }
        Ok(expired)
    }

    /// server/batch_backend.py: _ready. The ready decoders with output room; a paused client that stays full for
    /// output_timeout gets the terminal error and its job is cancelled.
    pub fn ready(&mut self) -> SchedResult<Vec<u64>> {
        let mut ready = Vec::with_capacity(self.active.len());
        let now = self.mono();
        let pass_budget = self.pass_event_budget();
        let timeout = self.output_timeout;
        for (&id, entry) in &mut self.active {
            if entry.job.is_cancelled() {
                continue;
            }
            // Room for one step's tokens plus done; a speculative step can publish up to pass_event_budget().
            let room = if Self::speculative(entry) { pass_budget } else { 3 };
            let has_room =
                Self::check_output_room_parts(&self.shared, &entry.job, &mut entry.paused_since, room, timeout, now)?;
            if has_room && entry.ready && entry.held.is_none() {
                ready.push(id);
            }
        }
        Ok(ready)
    }

    /// server/batch_backend.py: _pending_prefills
    pub fn pending_prefills(&self) -> Vec<PendingPrefill> {
        self.active
            .iter()
            .filter(|(_, entry)| {
                !entry.ready
                    && !entry.job.is_cancelled()
                    && entry.job.events.qsize() + 2 <= entry.job.events.maxsize()
            })
            .map(|(id, entry)| {
                let rem = entry.effective_prompt_len() - entry.prefilled + self.encoder_rows_of(entry);
                let init = entry.initial_prefill_rows.map_or(rem, |v| v.max(rem));
                PendingPrefill {
                    initial_remaining: init,
                    credit_s: entry.prefill_credit_s,
                    last_progress_at: entry.last_prefill_at,
                    progress_credit_s: entry.credit_since_prefill_s,
                    continuation: entry.job.after.is_some() || entry.already_emitted > 0,
                    ..PendingPrefill::new(*id, rem, entry.admitted_at)
                }
            })
            .collect()
    }

    /// server/batch_backend.py: _encoder_rows
    fn encoder_rows_of(&self, entry: &LiveRequest) -> i64 {
        if entry.vision_slices == 0 {
            return 0;
        }
        encoder_rows(entry.vision_slices, self.encoder_slice_seconds, self.prefill_rate)
    }

    /// server/batch_backend.py: _prefill. One prompt chunk (or one encoder slice), with the decoders that can decode
    /// inside it.
    pub fn prefill(&mut self, id: u64) -> SchedResult<()> {
        // A terminal reply releases its job immediately. Only these scalars feed the rate estimate.
        let (total, prefilled, head, vision_slices) = {
            let entry = self.entry(id)?;
            (entry.effective_prompt_len(), entry.prefilled, entry.restored, entry.vision_slices)
        };
        let mut rows = 0;
        if let Some(grid) = self.prefill_rows {
            // Rows 0 is the engine's small-row path, which uses kMaxRows chunks.
            let chunk = if grid == 0 { SMALL_ROW_CHUNK } else { grid };
            rows = chunk.min(total - prefilled).max(0);
        }
        let mut payload = crate::dict! {"op" => "prefill", "request_id" => id_value(id)};
        let decoders = self.interleave_decoders(id, rows)?;
        if !decoders.is_empty() {
            payload.insert("request_ids".into(), ids_value(&decoders));
            payload.insert("every".into(), Value::Int(self.interleave_every(prefilled)));
            // Only an interleaved chunk can shrink: without decoders the engine keeps its own grid.
            if let Some(cap) = self.adapted_chunk(prefilled) {
                payload.insert("rows".into(), Value::Int(cap));
                rows = rows.min(cap);
            }
        }
        self.prefill_cursor = None;
        self.prefill_copied = 0;
        // Decoders that this chunk holds back (not the ones that decode inside it): they wait for the whole chunk.
        let waiting: Vec<Arc<SchedJob>> = self
            .active
            .iter()
            .filter(|(other_id, other)| {
                **other_id != id && other.ready && !decoders.contains(other_id) && !other.job.is_cancelled()
            })
            .map(|(_, other)| other.job.clone())
            .collect();
        let (start, end) = self.command(payload, self.prefill_rows.map(|_| rows))?;
        let elapsed = end - start;
        for job in &waiting {
            job.with_turn(|turn| {
                let before = match turn.get("stall_s") {
                    Some(Value::Float(f)) => *f,
                    Some(Value::Int(i)) => *i as f64,
                    _ => 0.0,
                };
                turn.insert("stall_s".into(), Value::Float(before + elapsed));
            });
        }
        let measured = self.prefill_cursor.is_some();
        let alive = self.active.contains_key(&id);
        if let Some(cursor) = self.prefill_cursor {
            rows = cursor - prefilled - self.prefill_copied;
        } else if self.prefill_copied != 0 {
            rows = 0; // the copy already moved the progress (_copied_rows)
        } else if vision_slices != 0 {
            // A command without a cursor ran one encoder slice and no prompt row.
            if let Some(entry) = self.active.get_mut(&id) {
                entry.vision_slices -= 1;
            }
            rows = 0;
            // One slice, about 76 ms. A command with decoders attached or a failed slice is no slice time (review-vs).
            if elapsed > 0.0 && decoders.is_empty() && alive {
                let sample = elapsed.clamp(ENCODER_SLICE_BAND.0, ENCODER_SLICE_BAND.1);
                self.encoder_slice_seconds = 0.7 * self.encoder_slice_seconds + 0.3 * sample;
            }
        }
        if let Some(entry) = self.active.get_mut(&id) {
            entry.set_prefilled(entry.prefilled + rows);
            entry.restored = false;
            let (job, done, eff_total) = (entry.job.clone(), entry.prefilled, entry.effective_prompt_len());
            // Without an engine cursor, rows are scheduled prompt rows: a restored tail's head chunk runs fewer.
            let first_id = job.after.as_ref().map(|first| first.turn_get("request_id").unwrap_or(Value::Null));
            let chunk_rows = (measured || self.prefill_copied != 0 || vision_slices != 0).then_some(rows);
            let line =
                lines::prefill_line_with_rows(&lock(&job.turn), done, eff_total, end, first_id.as_ref(), chunk_rows);
            self.emit(&line);
        }
        // The rate feeds aging deadlines for bulk chunks. A small head chunk, or a head chunk of unknown size,
        // would skew it (an 8-row head counted as 4096 rows reads as 40K tok/s).
        let small = rows <= SMALL_ROW_CHUNK && self.prefill_rows.is_some_and(|r| r != 0);
        if alive && rows > 0 && elapsed > 0.0 && !small && (measured || !head) {
            self.prefill_rate = 0.7 * self.prefill_rate + 0.3 * (rows as f64 / elapsed).max(1.0);
        }
        Ok(())
    }

    // Measure decoder wait from the end of the round. If the round itself takes longer than
    // decode_max, timing from its start would make every next choice another decode.
    pub(super) fn finish_decode_round(&mut self, ids: impl IntoIterator<Item = u64>) {
        self.last_step = self.mono();
        for id in ids {
            if let Some(entry) = self.active.get_mut(&id) {
                entry.last_step = Some(self.last_step);
                entry.stepped = true;
            }
        }
    }

    /// server/batch_backend.py: _step_clock. The last step of the ready decoder that waited longest: decode_max
    /// counts from there (train 13 audit L2).
    pub fn step_clock(&self, ready: &[u64]) -> f64 {
        let clocks: Vec<f64> = ready.iter().filter_map(|id| self.active.get(id).and_then(|e| e.last_step)).collect();
        if clocks.is_empty() {
            return self.last_step;
        }
        clocks.into_iter().fold(f64::INFINITY, f64::min)
    }

    /// The adaptive floor in rows, 0 when the setting is off or the family is not NemoChonk.
    pub fn adapt_floor(&self) -> i64 {
        if self.prefill_adapt == 0 || !self.shared.config().policy().validates_nano_ready_layout {
            return 0;
        }
        self.prefill_adapt
    }

    fn interleave_every(&self, pos: i64) -> i64 {
        match self.adapt_floor() {
            0 => self.prefill_interleave,
            _ => prefill_adapt::interleave_every(self.prefill_interleave, pos),
        }
    }

    /// The smaller chunk for an interleaved prefill at prefix length `pos`, if the setting asks for one.
    fn adapted_chunk(&self, pos: i64) -> Option<i64> {
        let floor = self.adapt_floor();
        let grid = self.prefill_rows?;
        // Never below --interleave-min-rows: that would take the decoders out of the chunk.
        let least = (self.interleave_min_rows + 127) / 128 * 128;
        let rows = prefill_adapt::chunk_rows(grid, pos, floor).max(least).min(grid);
        (floor != 0 && rows < grid).then_some(rows)
    }

    /// server/batch_backend.py: _interleave_decoders. Ready decoders that can decode inside this chunk, each with
    /// output room for every pass of it.
    pub fn interleave_decoders(&mut self, id: u64, rows: i64) -> SchedResult<Vec<u64>> {
        if self.prefill_interleave == 0 || rows <= SMALL_ROW_CHUNK || rows < self.interleave_min_rows {
            return Ok(vec![]);
        }
        // Multi-pass layer-boundary interleave needs queue room for every pass of this chunk.
        // Only the legacy 512-row exact/fallback Nano grid runs a single pre-chunk verify pass.
        let nano_single_pass = self.shared.config().policy().single_pass_interleave(self.prefill_rows);
        let per_pass = self.pass_event_budget();
        let every = self.interleave_every(self.active.get(&id).map_or(0, |entry| entry.prefilled));
        let need = if nano_single_pass {
            per_pass
        } else {
            per_pass * interleave_passes(every, self.model_layers)
        };
        let ready = self.ready()?;
        let decoders: Vec<u64> = ready
            .into_iter()
            .filter(|r| *r != id)
            .filter(|r| {
                let events = &self.active[r].job.events;
                events.qsize() + need <= events.maxsize()
            })
            .take(SMALL_ROW_CHUNK as usize)
            .collect();
        Ok(decoders)
    }

    fn prefill_batch_eligible(&self, entry: &LiveRequest) -> Option<i64> {
        if entry.ready
            || entry.job.is_cancelled()
            || entry.prefilled != 0
            || entry.restored
            || entry.vision_slices != 0
            || entry.already_emitted > 0
            || entry.prefix_cut != 0
            || entry.job.after.is_some()
            // BatchSession runs routed prompts and non-stock addons in individual passes.
            || entry.job.thinking_routes().is_some()
            || entry.job.loop_passes() != 0
            || entry.job.payload.fields.get(crate::ablation::ENGINE_FIELD).is_some_and(Value::truthy)
            || entry.job.payload.fields.get("lora_ids").is_some_and(Value::truthy)
            || entry.job.payload.fields.get("steer_ids").is_some_and(Value::truthy)
            || entry.job.payload.fields.get("images").is_some_and(Value::truthy)
        {
            return None;
        }
        let rem = entry.effective_prompt_len() - entry.prefilled;
        (rem > SMALL_ROW_CHUNK && rem <= BURST_SHORT_ROWS).then_some(rem)
    }

    fn prefill_batch_budget(&self) -> Option<i64> {
        if !self.prefill_batch_op {
            return None;
        }
        let grid = self.prefill_rows.filter(|g| *g >= 64)?;
        Some(self.prefill_batch_rows.filter(|r| *r >= grid).unwrap_or_else(|| grid.min(4096)))
    }

    /// Packs short cold pending prefills starting with `target` into one engine prefill_batch command when at least
    /// two fit inside the engine's prefill launch row budget and no decode interleave is due.
    pub fn prefill_batch_candidates(&mut self, target: u64, pending: &[PendingPrefill]) -> SchedResult<Vec<u64>> {
        let Some(mut row_budget) = self.prefill_batch_budget() else { return Ok(vec![]) };
        let Some(target_rows) = self.active.get(&target).and_then(|e| self.prefill_batch_eligible(e)) else {
            return Ok(vec![]);
        };
        // A multi-slot prefill cannot run decode passes. Bound the whole command, even when a peer
        // has room for one step but not for all the passes of an interleaved chunk.
        if self.prefill_interleave != 0 && !self.ready()?.is_empty() {
            row_budget = row_budget.min(self.interleave_min_rows - 1);
        }
        if target_rows >= row_budget {
            return Ok(vec![]);
        }
        let slot_cap = (self.streams.max(1) as usize).min(32);
        let mut others: Vec<(i64, f64, u64)> = pending
            .iter()
            .filter(|item| item.request_id != target && !item.continuation)
            .filter_map(|item| {
                let rem = self.active.get(&item.request_id).and_then(|e| self.prefill_batch_eligible(e))?;
                Some((rem, item.admitted_at, item.request_id))
            })
            .collect();
        others.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
        let mut ids = vec![target];
        let mut total = target_rows;
        for (rem, _, id) in others {
            if ids.len() >= slot_cap {
                break;
            }
            if total + rem <= row_budget {
                ids.push(id);
                total += rem;
            }
        }
        if ids.len() < 2 { Ok(vec![]) } else { Ok(ids) }
    }

    /// Runs one multi-slot short-prefill batch command over `ids` (all single-chunk cold short prompts).
    pub fn prefill_batch(&mut self, ids: &[u64]) -> SchedResult<()> {
        let mut planned: Vec<(u64, i64)> = Vec::with_capacity(ids.len());
        let mut total_rows = 0i64;
        for &id in ids {
            let entry = self.entry(id)?;
            let rows = (entry.effective_prompt_len() - entry.prefilled).max(0);
            planned.push((id, rows));
            total_rows += rows;
        }
        let waiting: Vec<Arc<SchedJob>> = self
            .active
            .iter()
            .filter(|(other_id, other)| !ids.contains(other_id) && other.ready && !other.job.is_cancelled())
            .map(|(_, other)| other.job.clone())
            .collect();
        let payload = crate::dict! {"op" => "prefill_batch", "request_ids" => ids_value(ids)};
        let (start, end) = self.command(payload, Some(total_rows))?;
        let elapsed = end - start;
        for job in &waiting {
            job.with_turn(|turn| {
                let before = match turn.get("stall_s") {
                    Some(Value::Float(f)) => *f,
                    Some(Value::Int(i)) => *i as f64,
                    _ => 0.0,
                };
                turn.insert("stall_s".into(), Value::Float(before + elapsed));
            });
        }
        for (id, rows) in planned {
            if let Some(entry) = self.active.get_mut(&id) {
                entry.set_prefilled(entry.prefilled + rows);
                entry.restored = false;
                let (job, done, eff_total) = (entry.job.clone(), entry.prefilled, entry.effective_prompt_len());
                let first_id = job.after.as_ref().map(|first| first.turn_get("request_id").unwrap_or(Value::Null));
                let line =
                    lines::prefill_line_with_rows(&lock(&job.turn), done, eff_total, end, first_id.as_ref(), Some(rows));
                self.emit(&line);
            }
        }
        if total_rows > 0 && elapsed > 0.0 {
            self.prefill_rate = 0.7 * self.prefill_rate + 0.3 * (total_rows as f64 / elapsed).max(1.0);
        }
        Ok(())
    }

    // Let a short solo Nano decoder finish in a bounded burst so waiting long prompts can resume
    // uncontended 4096-row chunks, while rechecking cancellation, pauses, output room and new arrivals.
    fn nano_tail(&self, ready: &[u64], pending: &[PendingPrefill]) -> bool {
        let [id] = ready else { return false };
        if pending.is_empty()
            || self.prefill_interleave == 0
            || !matches!(self.prefill_rows, Some(NANO_CONTENDED_ROWS | 2048))
            || self.interleave_min_rows > self.prefill_rows.unwrap_or(0)
            || !self.shared.config().policy().supports_short_decoder_tail_burst
            // A decoder with a full output queue still keeps the engine on the contended grid.
            || self.active.iter().any(|(peer, entry)| peer != id && entry.ready && !entry.job.is_cancelled())
            || pending.iter().any(|p| p.continuation || p.remaining <= NANO_FULL_ROWS)
        {
            return false;
        }
        let entry = &self.active[id];
        (1..=NANO_TAIL_TOKENS).contains(&(entry.effective_max_tokens() - entry.count))
    }

    fn take_nano_step(&mut self, now: f64) -> bool {
        let (deadline, left) = self.nano_burst.get_or_insert((now + NANO_BURST_SECONDS, NANO_BURST_STEPS));
        if now >= *deadline || *left == 0 {
            return false;
        }
        *left -= 1;
        true
    }

    /// server/batch_backend.py: _schedule. One command: a prefill chunk or a decode step.
    pub fn schedule(&mut self) -> SchedResult<bool> {
        let mut ready = self.ready()?;
        let pending = self.pending_prefills();
        let burst_fresh = !ready.is_empty() && ready.iter().all(|id| !self.active[id].stepped);
        let burst_short_rows = self.prefill_rows.filter(|g| *g >= 64).map_or(0, |g| g.min(BURST_SHORT_ROWS));
        let options = ChooseOptions { burst_fresh, burst_short_rows, ..Default::default() };
        let now = self.mono();
        let nano_tail = self.nano_tail(&ready, &pending);
        // A slow step can exceed the normal decode deadline. The interleaved chunk already gives
        // this decoder a pass, so do not let that deadline postpone the chunk past the burst limit.
        // Slow clients can read in turns, so each round leaves out a decoder that comes back with an old clock. After a
        // round that a prompt waited for, the end of that round counts for all decoders: the prompt gets one chunk.
        let last_step = match (nano_tail, self.prompt_waited) {
            (true, _) => now,
            (_, true) => self.last_step,
            _ => self.step_clock(&ready),
        };
        let action = choose_with(now, &ready, &pending, last_step, self.prefill_rate, options);
        let Some(mut action) = action else { return Ok(false) };
        if let Action::Prefill(target) = action {
            if self.entry(target)?.job.after.is_none() && self.awaiting_continuation() {
                // A held chunk leaves the device to the ready decoders; the capped job does not step.
                ready.retain(|id| !self.holding(&self.active[id]));
                if ready.is_empty() {
                    return Ok(false);
                }
                action = Action::Step(ready);
            } else if nano_tail && self.take_nano_step(now) {
                action = Action::Step(ready);
            }
        }
        match action {
            Action::Prefill(target) => {
                self.nano_burst = None;
                self.prompt_waited = false;
                let batch = self.prefill_batch_candidates(target, &pending)?;
                if batch.len() >= 2 {
                    self.prefill_batch(&batch)?;
                } else {
                    self.prefill(target)?;
                }
            }
            Action::Step(target) => {
                let decoders =
                    self.active.values().filter(|e| e.ready && e.held.is_none() && !e.job.is_cancelled()).count();
                self.packed = packed_mode(self.packed, decoders, self.pack_enter);
                if self.packed {
                    let op = self.packed_op.clone();
                    self.command(crate::dict! {"op" => op, "request_ids" => ids_value(&target)}, None)?;
                } else {
                    // Plain decoders share one packed pass; each speculative decoder runs its own solo step.
                    let plain: Vec<u64> =
                        target.iter().copied().filter(|id| !Self::speculative(&self.active[id])).collect();
                    if !plain.is_empty() {
                        self.command(crate::dict! {"op" => "step", "request_ids" => ids_value(&plain)}, None)?;
                    }
                    for &id in &target {
                        if self.active.get(&id).is_some_and(Self::speculative) {
                            self.command(crate::dict! {"op" => "spec_step", "request_id" => id_value(id)}, None)?;
                        }
                    }
                }
                self.finish_decode_round(target);
                self.prompt_waited = !pending.is_empty();
            }
        }
        self.sync_count();
        Ok(true)
    }

    /// server/batch_backend.py: _awaiting_continuation
    pub fn awaiting_continuation(&self) -> bool {
        self.active.values().any(|e| self.holding(e))
    }

    /// server/batch_backend.py: _holding
    pub fn holding(&self, entry: &LiveRequest) -> bool {
        entry.capped_at.is_some_and(|c| self.mono() - c < CAP_HOLD_SECONDS) && entry.job.think_cap_value().is_some()
    }

    // Starting one cold prefill just before its peers arrive makes the rest wait
    // for that command. Once a decoder is ready, the interleave budget also limits
    // each subsequent batch. Bound the entire gather from the first admission.
    pub(in crate::sched) fn cold_burst_wait(&self) -> Option<f64> {
        const PROBE_SECONDS: f64 = 0.001;
        const BURST_SECONDS: f64 = 0.008;
        if self.streams <= AR_DECODERS
            || self.free_contexts.is_empty()
            || !self.waiting.is_empty()
            || !self.kept.is_empty()
            || self.shared.closed.is_set()
        {
            return None;
        }
        let first = self.active.first()?.1.admitted_at;
        let mut room = self.prefill_batch_budget()?;
        for entry in self.active.values() {
            room -= self.prefill_batch_eligible(entry)?;
        }
        if room <= SMALL_ROW_CHUNK {
            return None;
        }
        let limit = if self.active.len() == 1 { PROBE_SECONDS } else { BURST_SECONDS };
        let left = limit - (self.mono() - first);
        (left > 0.0).then_some(left)
    }
}

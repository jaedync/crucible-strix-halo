//! Engine event validation, KV-pool telemetry, round accounting, stream publication, and teardown.
use super::{
    as_id, id_value, is_true, key_error, protocol, str_of, Batch, LiveRequest, PausedJob, SPEC_SPAN_MAX, STEP_OPS,
};
use crate::sched::constraint;
use crate::sched::error::SchedResult;
use crate::sched::job::SchedJob;
use crate::sched::lines::{self, int_of};
use crate::sched::scheduler::encoder_rows;
use crate::sched::slot_lru::SlotFinishReason;
use crate::sched::sync::lock;
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use indexmap::{IndexMap, IndexSet};
use std::sync::Arc;

const PRIOR_SECONDS: [&str; 2] = ["prior_prefill_seconds", "prior_decode_seconds"];

impl Batch {
    /// Non-blocking refresh of live unified KV pool telemetry (`kv_pool_status` batch-v1 op).
    pub fn refresh_kv_pool(&mut self) -> SchedResult<()> {
        if !self.kv_pool_op {
            return Ok(());
        }
        self.link.send(r#"{"op":"kv_pool_status"}"#)?;
        let mut snapshot: Option<Dict> = None;
        loop {
            let reply = self.next()?;
            if !matches!(reply, Value::Dict(_)) {
                return protocol("The engine returned a non-object kv_pool_status reply.");
            }
            match str_of(&reply, "event") {
                Some("kv_pool") => {
                    if let Some(Value::Dict(d)) = reply.get("data").cloned() {
                        snapshot = Some(d);
                    } else {
                        return protocol("The engine returned an invalid kv_pool payload.");
                    }
                }
                Some("batch_end") if str_of(&reply, "op") == Some("kv_pool_status") => break,
                _ => return protocol("The engine returned an unexpected kv_pool_status reply."),
            }
        }
        if let Some(mut snap) = snapshot {
            self.merge_kv_pool_sessions(&mut snap);
            *lock(&self.shared.kv_pool_cache) = Some((self.mono(), snap));
            self.shared.kv_pool_ready.set();
        }
        Ok(())
    }

    fn merge_kv_pool_sessions(&self, snap: &mut Dict) {
        let Some(Value::Dict(sessions)) = snap.get_mut("sessions") else { return };
        sessions.insert("paused_count".into(), Value::Int(self.paused.len() as i64));
        sessions.insert("fifo_queue_depth".into(), Value::Int(self.waiting.len() as i64));
        let mono = self.mono();
        let Some(Value::List(items)) = sessions.get_mut("items") else { return };
        for item in items.iter_mut() {
            if let Value::Dict(d) = item {
                let id_num = d
                    .get("id")
                    .and_then(Value::as_str)
                    .and_then(|s| s.strip_prefix("req-"))
                    .and_then(|s| s.parse::<u64>().ok());
                if let Some((id, entry)) = id_num.and_then(|id| Some((id, self.active.get(&id)?))) {
                    d.insert("id".into(), Value::Str(format!("req-{}", entry.shown_id(id))));
                    d.insert("paused_count".into(), Value::Int(i64::from(entry.paused_count)));
                    if entry.already_emitted > 0 {
                        d.insert("prompt_tokens".into(), Value::Int(entry.original_prompt_len));
                        d.insert("generated_tokens".into(), Value::Int(entry.already_emitted + entry.count));
                    }
                }
            }
        }
        for pj in &self.paused {
            let wait_s = (mono - pj.paused_at).max(0.0);
            items.push(Value::Dict(crate::dict! {
                "id" => format!("req-{}", pj.original_request_id),
                "state" => "paused",
                "prompt_tokens" => pj.original_prompt_len,
                "generated_tokens" => pj.generated_tokens.len() as i64,
                "private_pages" => 0i64,
                "shared_prefix_pages" => 0i64,
                "spilled_pages" => 0i64,
                "age_s" => wait_s,
                "queue_wait_s" => wait_s,
                "paused_count" => i64::from(pj.paused_count),
            }));
        }
    }

    /// Run the queued segment releases (`kv_pool_release` batch-v1 op) and answer their HTTP handlers. True when one ran.
    pub(super) fn release_kv_pool(&mut self) -> SchedResult<bool> {
        if !self.kv_pool_release_op {
            return Ok(false);
        }
        // Take one release at a time, so that the queue limit counts the ones that still wait.
        let waiting = lock(&self.shared.kv_pool_releases).len();
        let mut released = false;
        for _ in 0..waiting {
            let Some(release) = lock(&self.shared.kv_pool_releases).pop_front() else {
                break;
            };
            if release.is_cancelled() {
                continue;
            }
            let _in_flight_guard = self.note_in_flight("kv_pool_release", self.mono(), |_| false);
            let target = i64::from(release.target_segments);
            self.send(&Value::Dict(crate::dict! {"op" => "kv_pool_release", "target_segments" => target}))?;
            let event = self.next()?;
            let data = match (str_of(&event, "event"), event.get("data")) {
                (Some("kv_pool_release"), Some(Value::Dict(data))) => data.clone(),
                _ => return protocol("The engine returned an unexpected kv_pool_release reply."),
            };
            let end = self.next()?;
            if str_of(&end, "event") != Some("batch_end") || str_of(&end, "op") != Some("kv_pool_release") {
                return protocol("The engine returned an unexpected kv_pool_release reply.");
            }
            released = true;
            // The handler may have timed out.
            let _ = release.reply.try_send(data);
        }
        Ok(released)
    }

    /// server/batch_backend.py: _validate_event
    pub fn validate_event(
        &self,
        event: &Value,
        op: &str,
        selected: &[u64],
        tokens: &mut IndexMap<u64, Vec<i64>>,
    ) -> SchedResult<()> {
        let kind = str_of(event, "event");
        let id = match as_id(event.get("request_id")) {
            Some(id) if selected.contains(&id) && self.active.contains_key(&id) => id,
            _ => return protocol("The engine returned an event for an unselected request."),
        };
        let entry = &self.active[&id];
        let Some(generation) = as_id(event.get("slot_generation")) else {
            return protocol("The engine returned an invalid sequence generation.");
        };
        if kind == Some("opened") {
            if op != "open"
                || entry.generation != 0
                || !event.get("slot_context").is_some_and(|c| py_eq(c, &Value::Int(entry.slot_context)))
            {
                return protocol("The engine returned an unexpected sequence lease.");
            }
        } else if generation != entry.generation {
            return protocol("The engine returned a stale sequence event.");
        } else if kind == Some("token") {
            let token = int_of(event.get("id"));
            let seen = tokens.entry(id).or_default();
            let invalid = !["step", "prefill", "prefill_batch", "spec_step", "verify_step"].contains(&op)
                || (!seen.is_empty() && !["spec_step", "verify_step"].contains(&op))
                || seen.len() >= SPEC_SPAN_MAX
                || !token.is_some_and(|t| (0..self.model_vocab).contains(&t))
                || entry.count + seen.len() as i64 >= entry.run_limit()
                || seen.last().is_some_and(|last| entry.job.is_stop(*last));
            if invalid {
                return protocol("The engine returned an invalid batch token.");
            }
            seen.push(token.unwrap_or_default());
        } else if kind == Some("done") {
            let seen = tokens.get(&id).map_or(&[][..], Vec::as_slice);
            let stopped = seen.last().is_some_and(|last| entry.job.is_stop(*last));
            let done = entry.count + seen.len() as i64;
            let pool_limit = is_true(event.get("pool_limit")) && !stopped && done <= entry.effective_max_tokens();
            let invalid = seen.is_empty()
                || int_of(event.get("prompt_tokens")) != Some(entry.effective_prompt_len())
                || int_of(event.get("completion_tokens")) != Some(done)
                || !(stopped || done == entry.effective_max_tokens() || pool_limit)
                || str_of(event, "finish_reason") != Some(if stopped { "stop" } else { "length" });
            if invalid {
                return protocol("The engine returned an invalid batch completion.");
            }
        } else {
            return protocol("The engine returned an unexpected batch event.");
        }
        Ok(())
    }

    /// server/batch_backend.py: _dead_end. A recoverable per-request failure (grammar dead end or
    /// decode-time unified KV pool exhaustion) in a command that publishes tokens.
    pub(super) fn dead_end(event: &Value, op: &str) -> bool {
        if !is_true(event.get("recoverable")) {
            return false;
        }
        let Some(error) = str_of(event, "error") else {
            return false;
        };
        if ["step", "spec_step", "verify_step", "prefill", "prefill_batch"].contains(&op)
            && error == constraint::DEAD_END_TEXT
        {
            return true;
        }
        ["step", "spec_step", "verify_step", "prefill"].contains(&op) && error.starts_with("kv_pool_busy:")
    }

    /// server/batch_backend.py: _check_dead
    pub(super) fn check_dead(&self, event: &Value, finished: &IndexSet<u64>, selected: &[u64]) -> SchedResult<u64> {
        match as_id(event.get("request_id")) {
            Some(id)
                if selected.contains(&id)
                    && !finished.contains(&id)
                    && self.active.get(&id).is_some_and(|e| {
                        event.get("slot_generation").is_some_and(|g| py_eq(g, &id_value(e.generation)))
                    }) =>
            {
                Ok(id)
            }
            _ => protocol("The engine returned an invalid dead end."),
        }
    }

    /// Validate a mid-generation LIFO pause event (may target a peer active slot not in `selected`).
    pub(super) fn check_paused(&self, event: &Value, finished: &IndexSet<u64>) -> SchedResult<u64> {
        match as_id(event.get("request_id")) {
            Some(id)
                if !finished.contains(&id)
                    && self.active.get(&id).is_some_and(|e| {
                        event.get("slot_generation").is_some_and(|g| py_eq(g, &id_value(e.generation)))
                    }) =>
            {
                Ok(id)
            }
            _ => protocol("The engine returned an invalid pause event."),
        }
    }

    /// A request stops at its pause: every token up to it came, and no stop token ended the request.
    pub(super) fn check_held(
        &self,
        event: &Value,
        selected: &[u64],
        tokens: &IndexMap<u64, Vec<i64>>,
    ) -> SchedResult<u64> {
        let id = self.check_dead(event, &IndexSet::new(), selected)?;
        let entry = self.entry(id)?;
        let seen = tokens.get(&id).map_or(&[][..], Vec::as_slice);
        let last = seen.last().copied();
        if entry.pause_at != Some(entry.count + seen.len() as i64) || last.is_none_or(|t| entry.job.is_stop(t)) {
            return protocol("The engine returned an invalid hold event.");
        }
        Ok(id)
    }

    /// server/batch_backend.py: _check_complete
    pub(super) fn check_complete(
        &self,
        op: &str,
        selected: &[u64],
        tokens: &IndexMap<u64, Vec<i64>>,
        outcomes: [&IndexSet<u64>; 5],
    ) -> SchedResult<()> {
        let [finished, dead, paused, pool_limited, held] = outcomes;
        // validate_event, check_dead, and check_paused already rejected invalid IDs.
        if (STEP_OPS.contains(&op) || op == "prefill_batch")
            && selected.iter().any(|id| !tokens.contains_key(id) && !dead.contains(id) && !paused.contains(id))
        {
            return protocol("The engine omitted a batch token.");
        }
        let mut terminal = 0;
        for (id, seen) in tokens {
            if dead.contains(id) || paused.contains(id) {
                continue;
            }
            let entry = self.entry(*id)?;
            let last = seen.last().copied().unwrap_or(-1);
            if entry.job.is_stop(last)
                || entry.count + seen.len() as i64 == entry.effective_max_tokens()
                || pool_limited.contains(id)
            {
                if !finished.contains(id) {
                    return protocol("The engine omitted a required completion event.");
                }
                terminal += 1;
            } else if (entry.pause_at == Some(entry.count + seen.len() as i64)) != held.contains(id) {
                return protocol("The engine omitted a required hold event.");
            }
        }
        if finished.len() != terminal {
            return protocol("The engine omitted a required completion event.");
        }
        Ok(())
    }

    /// server/batch_backend.py: _speculative
    pub(super) fn job_speculative(job: &SchedJob) -> bool {
        job.spec() > 0 && job.max_tokens() > 1
    }

    /// server/batch_backend.py: _speculative
    pub(super) fn speculative(entry: &LiveRequest) -> bool {
        Self::job_speculative(&entry.job)
    }

    /// server/batch_backend.py: _count_rounds. One decode round per request that a step or pass served.
    pub(in crate::sched) fn count_rounds(
        &mut self,
        tokens: &IndexMap<u64, Vec<i64>>,
        op: &str,
        reported_rows: Option<&Value>,
    ) -> SchedResult<Vec<(u64, Arc<SchedJob>)>> {
        let (reported, dfly, nano_dflash, nano_dflash_max_spec, tally) = {
            let cfg = self.shared.config();
            let policy = cfg.policy();
            let nr = reported_rows.is_some() && policy.uses_reported_decode_rows;
            let dfly = policy.packed_row_cap == crate::sched::family_policy::PackedRowCapPolicy::Dfly;
            let max_spec = if cfg.max_spec > 0 { cfg.max_spec } else { SPEC_SPAN_MAX as i64 - 1 };
            let tally = policy.tally_accepted_prefix.then_some(cfg.draft_detail);
            (nr, dfly, nr && !dfly && cfg.has_dflash, max_spec, tally)
        };
        // Mirror the native per-slot split of the 32-row target buffer.
        const NANO_ROWS: i64 = 32;
        let lookup_limit = NANO_ROWS / tokens.len().max(1) as i64 - 1;
        let asked: i64 = tokens
            .keys()
            .map(|id| match self.active.get(id) {
                Some(entry) if op != "step" && Self::speculative(entry) => {
                    let lookup = if reported { int_of(entry.job.payload.fields.get("lookup")).unwrap_or(0) } else { 0 };
                    // A single active Nano decoder can verify two lateral leaves (TreeRows(3..=5) = 1 + depth + 2)
                    // regardless of configured stream count. Multi-decoder passes cap MTP depth at 3.
                    // With DFlash2 active, C=1 allows up to max_spec (15) proposals and C>1 shares the 32-row buffer.
                    let depth = entry.job.spec();
                    if dfly {
                        return 1 + depth.max(lookup).clamp(0, super::DFLY_MAX_DRAFT);
                    }
                    let proposals = if nano_dflash {
                        if tokens.len() == 1 {
                            depth.min(nano_dflash_max_spec)
                        } else {
                            depth.min(lookup_limit.min(nano_dflash_max_spec))
                        }
                    } else {
                        match (reported, tokens.len(), depth) {
                            (true, 1, 3..=5) => depth + 2,
                            (true, _, _) => depth.min(3),
                            _ => depth,
                        }
                    };
                    1 + proposals.max(lookup.min(lookup_limit))
                }
                _ => 1,
            })
            .sum();
        // A lookup replaces the MTP chain. Rejected proposals use rows but emit no tokens.
        let rows = if reported {
            let emitted = tokens.values().map(|seen| seen.len() as i64).sum::<i64>();
            match int_of(reported_rows) {
                Some(rows) if (emitted..=asked).contains(&rows) => rows,
                _ => return protocol("The engine returned an invalid decode row count."),
            }
        } else {
            self.shared.config().policy().pass_row_cap(&self.packed_rows, tokens.len() as i64, self.streams).min(asked)
        };
        let mut stepped = Vec::new();
        for (id, seen) in tokens {
            let entry = self.entry_mut(*id)?;
            if let Some(detail) = tally.filter(|_| Self::speculative(entry) && op != "step") {
                entry.tally.get_or_insert_with(|| Box::new(super::draft_tally::DraftTally::new(detail))).round(seen);
            }
            let job = &entry.job;
            let log_decode = job.with_turn(|turn| {
                for (key, increment) in [("spec_rounds", 1), ("round_tokens", seen.len() as i64)] {
                    if let Some(value) = turn.get_mut(key) {
                        *value = Value::Int(int_of(Some(value)).unwrap_or(0) + increment);
                    } else {
                        turn.insert(key.into(), Value::Int(increment));
                    }
                }
                lines::count_pass(turn, tokens.len() as i64, rows);
                true
            });
            if log_decode {
                stepped.push((*id, job.clone()));
            }
        }
        Ok(stepped)
    }

    /// server/batch_backend.py: _decode_lines. The live crucible_decode lines after a step or pass.
    /// Speculative turns with engine step counters keep the draft-counter line. Every other decoding turn
    /// writes a progress line (tokens, elapsed time, tok/s, active decoders).
    pub(super) fn decode_lines(
        &self,
        stepped: &[(u64, Arc<SchedJob>)],
        finished: &IndexSet<u64>,
        dead: &IndexSet<u64>,
    ) {
        let mut t = None;
        let active_decoders = self.active.values().filter(|e| e.ready && !e.job.is_cancelled()).count() as i64;
        for (id, job) in stepped {
            if finished.contains(id) || dead.contains(id) || job.is_cancelled() {
                continue;
            }
            let owner = job.after.as_ref().unwrap_or(job);
            let now = *t.get_or_insert_with(|| self.now());
            let cap = job.think_cap_value();
            let speculative = owner.turn_get("speculative").is_some_and(|v| v.truthy())
                || job.turn_get("speculative").is_some_and(|v| v.truthy());
            let live_drafts = owner.with_turn(|o| lines::has_live_drafts(o))
                || (job.after.is_some() && job.with_turn(|c| lines::has_live_drafts(c)));
            let use_drafts = speculative && live_drafts;
            let due = owner.with_turn(|o| lines::decode_line_due(o, use_drafts, now, self.decode_line_seconds));
            if !due {
                continue;
            }
            let line = match &job.after {
                Some(first) => {
                    let cont = lock(&job.turn).clone();
                    first.with_turn(|o| {
                        if use_drafts {
                            lines::decode_line(o, Some(&cont), cap, now, self.decode_line_seconds)
                        } else {
                            lines::progress_decode_line(
                                o,
                                Some(&cont),
                                cap,
                                now,
                                self.decode_line_seconds,
                                active_decoders,
                            )
                        }
                    })
                }
                None => job.with_turn(|o| {
                    if use_drafts {
                        lines::decode_line(o, None, cap, now, self.decode_line_seconds)
                    } else {
                        lines::progress_decode_line(o, None, cap, now, self.decode_line_seconds, active_decoders)
                    }
                }),
            };
            if let Some(line) = line {
                self.emit(&line);
            }
        }
    }

    // The last engine lease reports the replay prompt, not the client's prompt. Only the
    // original opened count is known: the engine supplies the cache class at completion.
    pub(super) fn restore_prompt_counts(job: &SchedJob, prompt: i64, done: &mut Dict) {
        for key in ["cache_class", "session_replay", "replay_rows"] {
            done.shift_remove(key);
        }
        done.insert("cache_class_unknown".into(), Value::Bool(true));
        for (prior, key, alias) in
            [(PRIOR_SECONDS[0], "prefill_seconds", "prefill_s"), (PRIOR_SECONDS[1], "decode_seconds", "decode_s")]
        {
            if let Some(seconds) = crate::pyval::as_f64(job.turn_get(prior).as_ref()) {
                let current = crate::pyval::as_f64(done.get(key).or_else(|| done.get(alias))).unwrap_or(0.0);
                done.insert(key.into(), Value::Float(seconds + current));
            }
        }
        let cached = int_of(job.turn_get("opened_cached").as_ref()).unwrap_or(0);
        done.insert("cached_tokens".into(), Value::Int(cached));
        done.insert("cache_hit".into(), Value::Bool(cached > 0));
        done.insert("prefill_tokens".into(), Value::Int(prompt - cached));
    }

    fn publish_opened(&mut self, id: u64, event: &Value, mono: f64) -> SchedResult<()> {
        let entry = self.active.get_mut(&id).ok_or_else(|| key_error("batch_backend.py: self.active[id]"))?;
        // A pending grammar or refused open never takes a lease or evicts the previous resident.
        let job = &entry.job;
        job.set_session_key(id);
        let slot_context = entry.slot_context;
        let ids_len = job.ids_len().max(0) as u64;
        let session_key = Self::job_session_key(job);
        let prefix = Self::job_prefix_tokens(job);
        entry.slot_id =
            self.slot_lru.acquire_in_class_with_prefix(slot_context, id, session_key, ids_len, &prefix, mono);
        entry.generation = as_id(event.get("slot_generation")).unwrap_or_default();
        if let Some(cached) = int_of(event.get("cached_tokens")) {
            if (0..=entry.effective_prompt_len()).contains(&cached) {
                // A pause can precede the first token. Replay rows belong only to this lease.
                if entry.original_request_id.is_some() {
                    entry.resumed_cached = cached;
                } else {
                    entry.job.turn_set("opened_cached", Value::Int(cached));
                    if cached == entry.effective_prompt_len() && is_true(event.get("forked")) {
                        entry.job.turn_set("forked", Value::Bool(true));
                    }
                }
                entry.set_prefilled(cached);
                entry.restored = cached > 0;
            }
        }
        if let Some(slices) = int_of(event.get("vision_slices")) {
            if (0..=1 << 20).contains(&slices) && entry.job.payload.fields.get("images").is_some_and(Value::truthy) {
                entry.vision_slices = slices;
            }
        }
        let enc = if entry.vision_slices > 0 {
            encoder_rows(entry.vision_slices, self.encoder_slice_seconds, self.prefill_rate)
        } else {
            0
        };
        entry.initial_prefill_rows = Some((entry.effective_prompt_len() - entry.prefilled).max(0) + enc);
        Ok(())
    }

    fn publish_token(&mut self, id: u64, mut event: Value, mono: f64) -> SchedResult<()> {
        let (job, total_tokens) = {
            let entry = self.entry_mut(id)?;
            entry.ready = true;
            entry.count += 1;
            if let Value::Dict(fields) = &mut event {
                entry.include_prior_drafts(fields);
            }
            if let Some(token) = int_of(event.get("id")) {
                entry.generated_tokens.push(token);
            }
            if entry.last_step.is_none() {
                entry.last_step = Some(mono);
            }
            if entry.job.think_cap_value() == Some(entry.already_emitted + entry.count) {
                entry.capped_at = Some(mono);
            }
            (entry.job.clone(), (entry.effective_prompt_len() + entry.count).max(0) as u64)
        };
        self.slot_lru.record_progress(id, total_tokens, mono);
        let stamped = self.shared.stamp(&job, event);
        self.deliver(&job, stamped)
    }

    /// ended: the leases that end in this pass. The engine publishes them before it takes pages for the other rows, so
    /// their pages are gone too, and this job waits for a later end.
    fn publish_paused(&mut self, id: u64, mono: f64, ended: u64) -> SchedResult<()> {
        self.park_lease(id, mono, ended, None)
    }

    pub(super) fn park_lease(&mut self, id: u64, mono: f64, ended: u64, turn: Option<u64>) -> SchedResult<()> {
        let entry = self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
        if self.last_prefill_id == Some(id) {
            self.last_prefill_id = None;
        }
        // Rotation changes the physical owner, not the outcome of the conversation.
        let outcome = if turn.is_some() { SlotFinishReason::Length } else { SlotFinishReason::Cancelled };
        self.slot_lru.release_if_busy(id, outcome, mono);
        self.free_contexts.push(entry.slot_context);
        self.kv_pool_blocked = true;
        // The preemption took the slot of a hold too. An answer now opens a new request with a reservation.
        entry.job.set_held(false);
        let room = if Self::job_speculative(&entry.job) { self.pass_event_budget() } else { 3 };
        let paused_since = entry
            .paused_since
            .or_else(|| (entry.job.events.qsize() + room > entry.job.events.maxsize()).then_some(mono));
        entry.job.with_turn(|turn| {
            for (key, elapsed) in PRIOR_SECONDS.into_iter().zip(entry.lease_seconds) {
                if elapsed > 0.0 {
                    let before = crate::pyval::as_f64(turn.get(key)).unwrap_or(0.0);
                    turn.insert(key.into(), Value::Float(before + elapsed));
                }
            }
        });
        let orig_max = entry.already_emitted + entry.effective_max_tokens();
        let orig_id = entry.shown_id(id);
        let pj = PausedJob {
            job: entry.job,
            original_prompt_len: entry.original_prompt_len,
            original_max_tokens: orig_max,
            generated_tokens: entry.generated_tokens,
            paused_at: mono,
            paused_count: entry.paused_count.saturating_add(1),
            paused_epoch: self.completion_epoch.saturating_add(ended),
            turn,
            tally: entry.tally,
            original_request_id: orig_id,
            paused_generation: entry.generation,
            paused_since,
        };
        self.insert_paused(pj);
        self.sync_count();
        Ok(())
    }

    fn publish_error(&mut self, id: u64, event: &Value, mono: f64) -> SchedResult<()> {
        let job = self.entry(id)?.job.clone();
        self.slot_lru.finish_request(id, SlotFinishReason::Cancelled, None, mono);
        let message = if str_of(event, "error").is_some_and(|e| e.starts_with("kv_pool_busy:")) {
            "The unified KV pool reached capacity during decode. Retry once active requests finish."
        } else {
            constraint::DEAD_END
        };
        let error = crate::dict! {"event" => "error", "error" => message, "status" => 503i64};
        self.deliver(&job, Value::Dict(error))
    }

    fn publish_done(&mut self, id: u64, event: Value, mono: f64) -> SchedResult<()> {
        let tally = self.entry_mut(id)?.tally.take();
        let entry = self.entry(id)?;
        let job = entry.job.clone();
        let slot_context = entry.slot_context;
        let already_emitted = entry.already_emitted;
        let original_prompt_len = entry.original_prompt_len;
        let orig_id = entry.shown_id(id);
        let total_tokens = (entry.effective_prompt_len() + entry.count).max(0) as u64;
        let count = entry.count;
        let resumed = entry.original_request_id.is_some();
        let http_outcome = entry.http_outcome;
        let Value::Dict(mut done) = event else {
            return protocol("The engine returned a non-object batch event.");
        };
        entry.finish_lease_drafts(&mut done);
        // Save the private rows only on the job, never in a client event or turn log.
        if let Some(private) = tally.and_then(|t| t.finish(&mut done, job.spec())) {
            job.turn_set("draft_event", private);
        }
        if resumed {
            let engine_comp = int_of(done.get("completion_tokens")).unwrap_or(count);
            done.insert("prompt_tokens".into(), Value::Int(original_prompt_len));
            done.insert("completion_tokens".into(), Value::Int(already_emitted + engine_comp));
            Self::restore_prompt_counts(&job, original_prompt_len, &mut done);
        }
        if let Some(router) = &self.shared.pd {
            router.remember(&job, &entry.generated_tokens);
        }
        let finish_reason = done.get("finish_reason").and_then(Value::as_str);
        let outcome = http_outcome.unwrap_or_else(|| {
            let has_tool_calls = job.turn_get("tool_calls").is_some_and(|v| v.truthy());
            SlotFinishReason::from_finish_reason(finish_reason, has_tool_calls)
        });
        self.slot_lru.finish_request(id, outcome, Some(total_tokens), mono);
        done.insert("slot_context".into(), Value::Int(slot_context));
        let done_val = Value::Dict(done);
        if self.shared.config().log_prefix_cache {
            let prompt_tokens =
                int_of(done_val.get("prompt_tokens")).filter(|&p| p >= 0).unwrap_or(original_prompt_len);
            let raw_cached =
                int_of(done_val.get("cached_tokens")).or_else(|| int_of(job.turn_get("opened_cached").as_ref()));
            let cached_tokens = raw_cached.filter(|&c| c >= 0).map(|c| c.clamp(0, prompt_tokens)).unwrap_or(0);
            let restore_s = lines::restore_seconds_of(&done_val);
            let cache_control = job.wire_cache_control();
            let crid = job.turn_get("client_request_id");
            let line = lines::prefix_cache_line(
                &id_value(orig_id),
                crid.as_ref(),
                prompt_tokens,
                cached_tokens,
                restore_s,
                cache_control.as_deref(),
            );
            self.shared.emit(&line);
        }
        let stamped = self.shared.stamp(&job, done_val);
        self.deliver(&job, stamped)
    }

    /// server/batch_backend.py: _publish. Deliver one command's (or one pass's) events; release its finished and
    /// dead turns.
    pub(super) fn publish(
        &mut self,
        events: impl IntoIterator<Item = Value>,
        finished: &IndexSet<u64>,
        dead: &IndexSet<u64>,
    ) -> SchedResult<()> {
        let events: Vec<Value> = events.into_iter().collect();
        // The client thread can answer the last token at once, so it must find the hold already set.
        for event in events.iter().filter(|e| str_of(e, "event") == Some("held")) {
            if let Some(entry) = as_id(event.get("request_id")).and_then(|id| self.active.get(&id)) {
                entry.job.set_held(true);
            }
        }
        let mut ends: Vec<u64> = finished.iter().chain(dead.iter()).copied().collect();
        ends.sort_unstable();
        ends.dedup();
        let mut paused = false;
        let mut resume = IndexSet::new();
        for event in events {
            let id = as_id(event.get("request_id")).ok_or_else(|| key_error("batch_backend.py: _publish"))?;
            let kind = str_of(&event, "event").unwrap_or_default();
            let mono = self.mono();
            if !self.active.contains_key(&id) {
                return Err(key_error("batch_backend.py: self.active[id]"));
            }
            match kind {
                "opened" => self.publish_opened(id, &event, mono)?,
                "token" => self.publish_token(id, event, mono)?,
                "held" => {
                    let room = if Self::speculative(self.entry(id)?) { self.pass_event_budget() } else { 3 };
                    let entry = self.entry_mut(id)?;
                    entry.held = Some(mono);
                    if entry.paused_since.is_none() && entry.job.events.qsize() + room > entry.job.events.maxsize() {
                        entry.paused_since = Some(mono);
                    }
                }
                "paused" => {
                    if let Value::Dict(mut snapshot) = event {
                        let entry = self.entry(id)?;
                        entry.include_prior_drafts(&mut snapshot);
                        entry.job.with_turn(|turn| crate::metrics_draft::note_draft_counts(turn, &snapshot));
                    }
                    self.publish_paused(id, mono, ends.len() as u64)?;
                    paused = true;
                }
                "error"
                    if str_of(&event, "error") == Some(constraint::DEAD_END_TEXT)
                        && self.entry(id)?.job.drop_implicit_constraint() =>
                {
                    resume.insert(id);
                }
                "error" => self.publish_error(id, &event, mono)?,
                _ => self.publish_done(id, event, mono)?,
            }
        }
        for id in ends {
            if resume.contains(&id) {
                // The engine ended this lease, not the turn. Replay the committed prefix without the grammar.
                // Unlike pool pressure, this end frees capacity for an immediate resume, even with live peers.
                self.publish_paused(id, self.mono(), 0)?;
                self.lease_ended();
            } else {
                self.release(id)?;
            }
        }
        // The pool took a lease with the pages of these ends already free, so it stays full until a later end.
        self.kv_pool_blocked |= paused;
        Ok(())
    }

    /// server/batch_backend.py: _release
    pub fn release(&mut self, id: u64) -> SchedResult<()> {
        let entry = self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: _release"))?;
        if self.last_prefill_id == Some(id) {
            self.last_prefill_id = None;
        }
        self.slot_lru.release_if_busy(id, SlotFinishReason::Stop, self.mono());
        self.forget_job(&entry.job);
        self.free_contexts.push(entry.slot_context);
        self.lease_ended();
        Ok(())
    }

    pub(super) fn lease_ended(&mut self) {
        self.kv_pool_blocked = false;
        self.completion_epoch = self.completion_epoch.saturating_add(1);
    }
}

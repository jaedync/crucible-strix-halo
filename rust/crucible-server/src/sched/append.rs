//! The held slot of a think cap. The engine stops a request at the token of its cap (`pause_at`) and keeps the slot
//! open. The answer phase then goes on in that slot (the `append` op), so only the close tokens run as a prefill.
//! Every refusal leads to the usual path: close the slot, then open the continuation as a new request.
use super::backend::Shared;
use super::batch::{as_id, id_value, Batch, LiveRequest};
use super::constraint;
use super::error::{SchedError, SchedResult};
use super::job::SchedJob;
use super::lines::{self, int_of};
use super::sync::lock;
use crucible_chat::Value;
use std::sync::Arc;

fn protocol<T>(text: &str) -> SchedResult<T> {
    Err(SchedError::protocol(text))
}

impl LiveRequest {
    /// The engine token count that ends the current run of passes: the pause, or max_tokens.
    pub(super) fn run_limit(&self) -> i64 {
        self.pause_at.unwrap_or_else(|| self.effective_max_tokens())
    }

    /// The follow job sends the prompt and the output of this request, then more tokens, and needs the same slot.
    fn extended_by(&self, follow: &SchedJob) -> bool {
        let (Some(old), Some(new)) = (&self.job.payload.prompt, &follow.payload.prompt) else { return false };
        let (old, new) = (old.ids(), new.ids());
        let end = old.len() + self.generated_tokens.len();
        new.len() > end
            && new[..old.len()] == *old
            && new[old.len()..end] == self.generated_tokens[..]
            && follow.ids_len() + follow.max_tokens() - 1 <= self.slot_context
            && follow.loop_banks_needed() == self.job.loop_banks_needed()
    }
}

/// Queue the continuation of a held job for the worker. It uses the slot of that job, so it reserves no tokens.
pub(super) fn enqueue_append(shared: &Shared, job: &Arc<SchedJob>) -> SchedResult<()> {
    shared.own(job, || {
        lock(&shared.appends).push_back(job.clone());
        true
    })?;
    shared.work_ready.set();
    Ok(())
}

impl Batch {
    fn holder(&self, job: &Arc<SchedJob>) -> Option<u64> {
        self.active.iter().find(|(_, e)| e.held.is_some() && Arc::ptr_eq(&e.job, job)).map(|(id, _)| *id)
    }

    /// Serve the held slots: append the queued continuations, and let a request go on when its thinking already ended.
    pub(super) fn serve_held(&mut self) -> SchedResult<bool> {
        let mut progress = false;
        loop {
            // Take the lock for one entry only. HTTP threads push while the engine works.
            let Some(follow) = lock(&self.shared.appends).pop_front() else { break };
            progress = true;
            let Some(first) = follow.after.clone() else { continue };
            if follow.is_cancelled() {
                first.cancel_job();
                self.forget_job(&follow);
                continue;
            }
            let slot = self.holder(&first).filter(|id| !first.is_cancelled() && self.active[id].extended_by(&follow));
            if let Some(id) = slot {
                if self.append(id, &follow)? {
                    continue;
                }
            }
            // The first job closes with its state saved, and its slot waits for this successor.
            first.cancel_job();
            self.shared.add_pending(follow.reserved_tokens());
            self.stamp(&follow);
            self.waiting.push_back(follow);
        }
        let now = self.mono();
        let lift: Vec<u64> = self
            .active
            .iter()
            .filter(|(_, e)| !e.job.is_cancelled())
            // A handler that waits for a slow client does not answer the pause. Decode then goes on as it does without
            // a pause, and the output timeout of a full client queue bounds it.
            .filter(|(_, e)| {
                e.held.is_some_and(|at| e.job.think_cap_value().is_none() || now - at >= self.output_timeout)
            })
            .map(|(id, _)| *id)
            .collect();
        for id in lift {
            self.lift(id)?;
            progress = true;
        }
        Ok(progress)
    }

    /// Let a held request decode on to its max_tokens. No row runs.
    fn lift(&mut self, id: u64) -> SchedResult<()> {
        if self.append_command(id, None)?.is_some() {
            return protocol("The engine returned an unexpected sequence lease.");
        }
        let now = self.mono();
        if let Some(entry) = self.active.get_mut(&id) {
            entry.held = None;
            entry.pause_at = None;
            entry.last_step = Some(now);
            entry.job.set_held(false);
        }
        Ok(())
    }

    /// Give the slot of a held request to its continuation. False: the engine refused and changed nothing.
    fn append(&mut self, id: u64, follow: &Arc<SchedJob>) -> SchedResult<bool> {
        let start = self.now();
        let Some(cached) = self.append_command(id, Some(follow))? else { return Ok(false) };
        let mono = self.mono();
        let old = self.active.get(&id).ok_or_else(|| SchedError::protocol("The held request is gone."))?.clone();
        let mut entry = LiveRequest::new(follow.clone());
        entry.generation = old.generation;
        entry.slot_context = old.slot_context;
        entry.slot_id = old.slot_id;
        entry.admitted_at = mono;
        entry.prefilled = cached;
        entry.restored = true;
        entry.initial_prefill_rows = Some(follow.ids_len() - cached);
        self.active.insert(id, entry);
        self.slot_lru.record_progress(id, follow.ids_len().max(0) as u64, mono);
        follow.set_session_key(id);
        follow.set_wire_cache_control(follow.payload.fields.get("cache_control").and_then(Value::as_str));
        follow.with_turn(|turn| {
            turn.insert("request_id".into(), id_value(id));
            turn.insert("t_admit".into(), Value::Float(start));
            turn.insert("t_first_gpu".into(), Value::Float(start));
            turn.insert("queued".into(), Value::Bool(false));
            turn.insert("opened_cached".into(), Value::Int(cached));
        });
        // The slot has a new owner. The first job ends as it does after a close.
        old.job.cancel_job();
        self.forget_job(&old.job);
        Ok(true)
    }

    /// Send one append and read its answer. With a follow job: the live rows, or None after a refusal.
    fn append_command(&mut self, id: u64, follow: Option<&Arc<SchedJob>>) -> SchedResult<Option<i64>> {
        let started = self.mono();
        let start = self.now();
        let _guard = self.note_in_flight("append", started, |other| other == id);
        let mut line = format!(r#"{{"op":"append","request_id":{id}"#);
        if let Some(prompt) = follow.and_then(|f| f.payload.prompt.as_ref()) {
            line.push_str(r#","request":"#);
            line.push_str(prompt.line());
        }
        line.push('}');
        self.link.send_owned(line)?;
        let (generation, slot_context, live) = {
            let entry = &self.active[&id];
            (entry.generation, entry.slot_context, entry.effective_prompt_len() + entry.count - 1)
        };
        let (mut opened, mut refused) = (None, false);
        let engine_s = loop {
            let event = self.shared.next_event(self.link.as_ref())?;
            let kind = event.get("event").and_then(Value::as_str);
            match kind {
                Some("batch_end") => {
                    if event.get("op").and_then(Value::as_str) != Some("append") {
                        return protocol("The engine returned the wrong batch boundary.");
                    }
                    break match event.get("engine_s") {
                        Some(Value::Float(seconds)) => Some(*seconds),
                        _ => None,
                    };
                }
                Some("opened") if follow.is_some() && opened.is_none() && !refused => {
                    if as_id(event.get("request_id")) != Some(id)
                        || as_id(event.get("slot_generation")) != Some(generation)
                        || int_of(event.get("slot_context")) != Some(slot_context)
                        || int_of(event.get("cached_tokens")) != Some(live)
                    {
                        return protocol("The engine returned an unexpected sequence lease.");
                    }
                    opened = Some(live);
                }
                Some("error")
                    if follow.is_some()
                        && opened.is_none()
                        && !refused
                        && matches!(event.get("recoverable"), Some(Value::Bool(true))) =>
                {
                    refused = true;
                    let error = event.get("error");
                    // A grammar that compiles and a full pool are normal: the usual path waits for them.
                    let text = error.and_then(Value::as_str);
                    if !constraint::pending(text) && !text.is_some_and(|t| t.starts_with("kv_pool_busy:")) {
                        self.shared.emit(&lines::engine_error_line_now(&id_value(id), "append", error, true));
                    }
                }
                _ => return protocol("The engine rejected the batch command. Check its stderr log."),
            }
        };
        if follow.is_some() && opened.is_none() && !refused {
            return protocol("The engine omitted a sequence lease.");
        }
        self.trace(start, self.now(), "append", vec![id_value(id)], None, engine_s);
        Ok(opened)
    }
}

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
        let mut appends = lock(&shared.appends);
        let duplicate = job.after.as_ref().is_some_and(|first| {
            appends.iter().any(|queued| queued.after.as_ref().is_some_and(|other| Arc::ptr_eq(other, first)))
        });
        if appends.len() >= shared.jobs.maxsize() || duplicate {
            return false;
        }
        appends.push_back(job.clone());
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
            // The answer of an accepted request passes the pending-token and waiting-queue limits so a
            // refused append does not end the reply after its thought; its tokens still count toward pending.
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
        entry.stepped = old.stepped;
        entry.initial_prefill_rows = Some(follow.ids_len() - cached);
        self.active.insert(id, entry);
        follow.show_admitted(cached);
        self.slot_lru.record_progress(id, follow.ids_len().max(0) as u64, mono);
        follow.set_session_key(id);
        follow.set_wire_cache_control(follow.payload.fields.get("cache_control").and_then(Value::as_str));
        follow.with_turn(|turn| {
            turn.insert("request_id".into(), id_value(old.shown_id(id)));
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
        let bare = follow.and_then(|f| f.bare_payload());
        if let Some(prompt) = bare.as_ref().or(follow.map(|f| &f.payload)).and_then(|p| p.prompt.as_ref()) {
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
                        self.shared.emit(&lines::engine_error_line_now(&self.logged_id(id), "append", error, true));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched::batch::WAITING_LIMIT;
    use crate::sched::job::JobParts;
    use crate::sched::testkit::{job, scripted, v};

    fn follow_for(first: &Arc<SchedJob>, ids: &[i64], max_tokens: i64) -> Arc<SchedJob> {
        let fields = crate::dict! {"ids" => crate::pyval::ints(ids), "max_tokens" => max_tokens};
        let (payload, _) = crate::sched::payload::Payload::prepare(fields, ids);
        let mut parts = JobParts::new(payload.fields, 0.0);
        parts.after = Some(first.clone());
        SchedJob::with_prompt(parts, payload.prompt)
    }

    #[test]
    fn enqueue_append_rejects_full_queue_and_duplicate_first() {
        let s = scripted();
        let shared = &s.batch.shared;
        let first = job(r#"{"ids":[1,2],"max_tokens":4}"#);
        let f1 = follow_for(&first, &[1, 2, 3, 4], 4);
        enqueue_append(shared, &f1).expect("first continuation accepted");
        assert_eq!(shared.pending_tokens(), 0, "held appends reserve 0 pending tokens");

        // Duplicate continuation for the same first job must return 503.
        let dup = follow_for(&first, &[1, 2, 3, 5], 4);
        let err = enqueue_append(shared, &dup).unwrap_err();
        assert!(matches!(err, SchedError::Api(ref e) if e.status == 503), "expected 503 for dup, got {err:?}");

        // Fill appends up to shared.jobs.maxsize(), then the next distinct job must return 503.
        let max = shared.jobs.maxsize();
        while lock(&shared.appends).len() < max {
            let parent = job(r#"{"ids":[1,2],"max_tokens":4}"#);
            let child = follow_for(&parent, &[1, 2, 3, 4], 4);
            enqueue_append(shared, &child).unwrap();
        }
        let extra_parent = job(r#"{"ids":[1,2],"max_tokens":4}"#);
        let extra_child = follow_for(&extra_parent, &[1, 2, 3, 4], 4);
        let err = enqueue_append(shared, &extra_child).unwrap_err();
        assert!(matches!(err, SchedError::Api(ref e) if e.status == 503), "expected 503 at maxsize, got {err:?}");
        assert_eq!(shared.pending_tokens(), 0);
    }

    #[test]
    fn serve_held_fallback_passes_waiting_limit_and_admission_limit() {
        // Case 1: waiting queue is already at WAITING_LIMIT; the accepted continuation still falls back.
        let mut s = scripted();
        for _ in 0..WAITING_LIMIT {
            s.batch.waiting.push_back(job(r#"{"ids":[1],"max_tokens":2}"#));
        }
        let first = job(r#"{"ids":[1,2],"max_tokens":4}"#);
        let follow = follow_for(&first, &[1, 2, 3, 4], 4);
        enqueue_append(&s.batch.shared, &follow).unwrap();
        assert!(s.batch.serve_held().unwrap());
        assert_eq!(s.batch.waiting.len(), WAITING_LIMIT + 1);
        assert_eq!(s.batch.shared.pending_tokens(), 4);
        assert!(first.is_cancelled());
        assert!(!follow.is_cancelled());
        assert!(follow.events.get_timeout(0.0).is_none());
        assert!(lock(&s.batch.shared.owned).contains_key(&follow.key()));

        // Case 2: admission pending token budget has no room for follow; the continuation passes the limit.
        let mut s2 = scripted();
        lock(&s2.batch.shared.admission).limit = 5;
        lock(&s2.batch.shared.admission).pending = 3;
        let first2 = job(r#"{"ids":[1,2],"max_tokens":4}"#);
        let follow2 = follow_for(&first2, &[1, 2, 3, 4], 4); // 4 tokens > 2 remaining
        enqueue_append(&s2.batch.shared, &follow2).unwrap();
        assert!(s2.batch.serve_held().unwrap());
        assert_eq!(s2.batch.waiting.len(), 1);
        assert_eq!(s2.batch.shared.pending_tokens(), 7);
        assert!(first2.is_cancelled());
        assert!(!follow2.is_cancelled());
        assert!(follow2.events.get_timeout(0.0).is_none());
        assert!(lock(&s2.batch.shared.owned).contains_key(&follow2.key()));
    }

    #[test]
    fn append_preserves_old_stepped_flag() {
        let mut s = scripted();
        let (first_payload, _) =
            crate::sched::payload::Payload::prepare(crate::dict! {"ids" => crate::pyval::ints(&[1, 2]), "max_tokens" => 4_i64}, &[1, 2]);
        let first = SchedJob::with_prompt(JobParts::new(first_payload.fields, 0.0), first_payload.prompt);
        let mut entry = LiveRequest::new(first.clone());
        entry.generation = 7;
        entry.slot_context = 64;
        entry.held = Some(0.0);
        entry.stepped = true;
        entry.last_step = Some(1.5);
        entry.generated_tokens = vec![10, 11];
        entry.count = 2;
        s.batch.active.insert(1, entry);
        first.turn_set("request_id", id_value(5));

        let follow = follow_for(&first, &[1, 2, 10, 11, 99], 4);
        enqueue_append(&s.batch.shared, &follow).unwrap();
        s.link.respond(|_| {
            vec![
                v(r#"{"event":"opened","request_id":1,"slot_generation":7,"slot_context":64,"cached_tokens":3}"#),
                v(r#"{"event":"batch_end","op":"append"}"#),
            ]
        });
        assert!(s.batch.serve_held().unwrap());
        let live = &s.batch.active[&1];
        assert!(live.stepped, "Batch::append must preserve old.stepped");
        assert!(live.last_step.is_none(), "Batch::append must leave last_step as None");
        let shown = follow.turn_get("request_id");
        assert_eq!(as_id(shown.as_ref()), Some(5), "the answer has the ID that the request shows");
    }

    /// The output so far has no grammar, so the rest of the reply goes without the implicit one.
    #[test]
    fn append_goes_without_a_grammar_that_the_first_job_dropped() {
        let implicit = |ids: &[i64], after: Option<Arc<SchedJob>>| {
            let fields = crate::dict! {"ids" => crate::pyval::ints(ids), "max_tokens" => 4_i64,
                "constraint" => v(r#"{"kind": "structural_tag"}"#), "constraint_from" => 2_i64};
            let (payload, _) = crate::sched::payload::Payload::prepare(fields, ids);
            let mut parts = JobParts::new(payload.fields, 0.0);
            (parts.after, parts.implicit_constraint) = (after, true);
            SchedJob::with_prompt(parts, payload.prompt)
        };
        for dropped in [false, true] {
            let mut s = scripted();
            let first = implicit(&[1, 2], None);
            assert!(!dropped || first.drop_implicit_constraint());
            let mut entry = LiveRequest::new(first.clone());
            (entry.generation, entry.slot_context, entry.count) = (7, 64, 2);
            (entry.held, entry.generated_tokens) = (Some(0.0), vec![10, 11]);
            s.batch.active.insert(1, entry);
            enqueue_append(&s.batch.shared, &implicit(&[1, 2, 10, 11, 99], Some(first))).unwrap();
            s.link.respond(|_| {
                vec![
                    v(r#"{"event":"opened","request_id":1,"slot_generation":7,"slot_context":64,"cached_tokens":3}"#),
                    v(r#"{"event":"batch_end","op":"append"}"#),
                ]
            });
            assert!(s.batch.serve_held().unwrap());
            let commands = s.link.commands();
            let request = commands.last().and_then(|c| c.get("request")).expect("an append with a request");
            for field in ["constraint", "constraint_from"] {
                assert_eq!(request.get(field).is_none(), dropped, "{field}");
            }
        }
    }
}

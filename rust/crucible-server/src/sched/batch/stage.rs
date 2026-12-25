//! Disk-tier state staging, read-ahead polling, and stage wire replies.
use super::{
    key_error, protocol, str_of, Batch, StageRecord, StageReply, STAGE_AHEAD, STAGE_AHEAD_POLL_SECONDS,
    STAGE_COLD_TOKENS_PER_S, STAGE_NONE_POLL_SECONDS, STAGE_POLL_SECONDS, STAGE_REFRESH_SECONDS, STAGE_STATES,
    STAGE_WAIT_CAP_SECONDS, STAGE_WAIT_SECONDS,
};
use crate::sched::error::SchedResult;
use crate::sched::job::SchedJob;
use crate::sched::lines::{self, int_of};
use crate::sched::payload::Payload;
use crucible_chat::{Dict, Value};
use std::sync::Arc;

impl Batch {
    /// server/batch_backend.py: _stageable
    fn stageable(&self, job: &Arc<SchedJob>) -> bool {
        !self.pd_retries.contains_key(&job.key())
            && !job.is_cancelled()
            && job.payload.fields.get("cache_control").and_then(Value::as_str) == Some("auto")
            && job.ids_len() >= self.stage_min_tokens
    }

    /// server/batch_backend.py: _stage_ahead. Start the disk read of the turn next in line; the later long turns of
    /// the first STAGE_AHEAD poll only a read that they hold, and say that they wait (read=0).
    pub(super) fn stage_ahead(&mut self) -> SchedResult<()> {
        let mut position = 0;
        let now = self.mono();
        let head: Vec<Arc<SchedJob>> = self.waiting.iter().take(STAGE_AHEAD).cloned().collect();
        for job in head {
            if !self.stageable(&job) {
                continue;
            }
            let holds = self.staging.get(&job.key()).is_some_and(|r| r.state == "reading" || r.state == "ready");
            if position == 0 || holds {
                self.staged(&job, STAGE_AHEAD_POLL_SECONDS, false, position, position == 0)?;
            } else if now - self.queued_polls.get(&job.key()).copied().unwrap_or(-STAGE_REFRESH_SECONDS)
                >= STAGE_REFRESH_SECONDS
            {
                let tag = self.job_tag(&job);
                let reply = self.stage_request(&job.payload, position, false, tag)?;
                if reply.tag != 0 {
                    job.turn_set("state_disk_tag", Value::Int(reply.tag));
                }
                self.queued_polls.insert(job.key(), now);
            }
            position += 1;
        }
        Ok(())
    }

    /// server/batch_backend.py: _position. The turn's place among the waiting long turns.
    pub(in crate::sched) fn position(&self, job: &Arc<SchedJob>) -> i64 {
        let mut position = 0;
        for other in &self.waiting {
            if Arc::ptr_eq(other, job) {
                return position;
            }
            if self.stageable(other) {
                position += 1;
            }
        }
        position
    }

    /// server/batch_backend.py: _staged. True when the job may open: no disk read, a finished read, or a read that
    /// took too long.
    pub fn staged(
        &mut self,
        job: &Arc<SchedJob>,
        poll_seconds: f64,
        opening: bool,
        position: i64,
        read: bool,
    ) -> SchedResult<bool> {
        // Only probe a remote ticket at admission. The engine skips live
        // imports and stages a local disk prefix if the ticket expired.
        let ticket = opening && job.payload.fields.contains_key("pd_ticket") && job.ids_len() >= self.stage_min_tokens;
        if !ticket && !self.stageable(job) {
            return Ok(true);
        }
        self.poll_stage(job, &job.payload, poll_seconds, opening, position, read)
    }

    pub(super) fn poll_stage(
        &mut self,
        job: &Arc<SchedJob>,
        request: &Payload,
        poll_seconds: f64,
        opening: bool,
        position: i64,
        read: bool,
    ) -> SchedResult<bool> {
        let now = self.mono();
        let key = job.key();
        let none_poll = if opening { STAGE_POLL_SECONDS } else { STAGE_NONE_POLL_SECONDS };
        let due = match self.staging.get(&key) {
            None => true,
            Some(r) => {
                (r.state == "reading" && now - r.polled >= poll_seconds)
                    || (r.state == "ready" && now - r.polled >= STAGE_REFRESH_SECONDS)
                    || (r.state == "none" && now - r.polled >= none_poll)
            }
        };
        if due {
            let tag = self.job_tag(job);
            let reply = self.stage_request(request, position, read, tag)?;
            if let Some(best) = reply.best {
                job.turn_set("stage_best_tokens", Value::Int(best));
            }
            if let Some(wait) = &reply.wait {
                job.turn_set("stage_wait_cause", Value::str(wait));
            }
            let record = match self.staging.get_mut(&key) {
                None => {
                    let record = StageRecord {
                        state: reply.state.clone(),
                        since: now,
                        polled: now,
                        wait_from: now,
                        reason: reply.reason.clone(),
                        slot_from: None,
                    };
                    self.staging.insert(key, record);
                    &self.staging[&key]
                }
                Some(record) => {
                    // The engine dropped the ready read and reads it again: a new wait.
                    if reply.state == "reading"
                        && (record.state == "ready" || now - record.polled >= STAGE_REFRESH_SECONDS)
                    {
                        record.since = now;
                        record.wait_from = now;
                        record.slot_from = None;
                    }
                    // Card 546: a new reply reason is progress.
                    if reply.state != "reading" || record.state != "reading" || record.reason != reply.reason {
                        record.wait_from = now;
                    }
                    record.state = reply.state.clone();
                    record.polled = now;
                    record.reason = reply.reason.clone();
                    &*record
                }
            };
            let since = record.since;
            job.with_turn(|turn| {
                turn.insert("state_disk".into(), Value::str(&reply.state));
                turn.insert("state_disk_wait_s".into(), Value::Float(now - since));
                turn.insert("state_disk_reason".into(), Value::str(&reply.reason));
                let polls = int_of(turn.get("state_disk_polls")).unwrap_or(0);
                turn.insert("state_disk_polls".into(), Value::Int(polls + 1));
                turn.insert("state_disk_tokens".into(), Value::Int(reply.tokens));
                if reply.tag != 0 {
                    turn.insert("state_disk_tag".into(), Value::Int(reply.tag));
                }
            });
        }
        let bound = self.read_bound_of(job);
        let record = self.staging.get_mut(&key).ok_or_else(|| key_error("batch_backend.py: staging"))?;
        if opening && record.slot_from.is_none() && record.state == "reading" {
            record.slot_from = Some(now);
            record.wait_from = now;
        }
        if record.state != "reading" {
            return Ok(true);
        }
        if let Some(slot_from) = record.slot_from {
            return Ok(now - slot_from > bound);
        }
        Ok(now - record.wait_from > self.stage_wait_seconds)
    }

    /// server/batch_backend.py: _read_bound. How long a turn with a free slot waits for its read.
    pub fn read_bound(job: &SchedJob) -> f64 {
        let tokens = job.turn_get("state_disk_tokens").and_then(|v| int_of(Some(&v))).unwrap_or(0);
        STAGE_WAIT_CAP_SECONDS.min((2.0 * STAGE_WAIT_SECONDS).max(tokens as f64 / STAGE_COLD_TOKENS_PER_S))
    }

    fn read_bound_of(&self, job: &SchedJob) -> f64 {
        let tokens = job.turn_get("state_disk_tokens").and_then(|v| int_of(Some(&v))).unwrap_or(0);
        STAGE_WAIT_CAP_SECONDS.min((2.0 * self.stage_wait_seconds).max(tokens as f64 / self.stage_cold_tokens_per_s))
    }

    /// server/batch_backend.py: _job_tag. The turn's tag on the engine's stage lines; 0 without stage_job.
    pub(in crate::sched) fn job_tag(&mut self, job: &SchedJob) -> i64 {
        if !self.stage_job {
            return 0;
        }
        if let Some(tag) = job.turn_get("state_disk_job").and_then(|v| int_of(Some(&v))) {
            return tag;
        }
        self.stage_jobs += 1;
        job.turn_set("state_disk_job", Value::Int(self.stage_jobs));
        self.stage_jobs
    }

    fn stage_request(&mut self, request: &Payload, position: i64, read: bool, job: i64) -> SchedResult<StageReply> {
        use std::fmt::Write;
        if let Some(prompt) = request.prompt.as_ref().filter(|_| self.stage_stub.is_none()) {
            let mut line = String::with_capacity(prompt.line().len() + 128);
            write!(line, r#"{{"op":"stage","request":{}"#, prompt.line()).expect("string write");
            if position != 0 {
                write!(line, r#","position":{position}"#).expect("string write");
            }
            if !read {
                line.push_str(r#","read":0"#);
            }
            if job != 0 {
                write!(line, r#","job":{job}"#).expect("string write");
            }
            line.push('}');
            self.link.send_owned(line)?;
            return self.stage_reply();
        }
        self.stage(request, position, read, job)
    }

    /// server/batch_backend.py: _stage. One stage command (no device work).
    pub fn stage(&mut self, request: &Dict, position: i64, read: bool, job: i64) -> SchedResult<StageReply> {
        if let Some(stub) = self.stage_stub.as_mut() {
            return Ok(stub(request, position, read, job));
        }
        let mut command = crate::dict! {"op" => "stage", "request" => Value::Dict(request.clone())};
        if position != 0 {
            command.insert("position".into(), Value::Int(position));
        }
        if !read {
            command.insert("read".into(), Value::Int(0));
        }
        if job != 0 {
            command.insert("job".into(), Value::Int(job));
        }
        self.send(&Value::Dict(command))?;
        self.stage_reply()
    }

    fn stage_reply(&mut self) -> SchedResult<StageReply> {
        let mut staged: Option<StageReply> = None;
        loop {
            let event = self.next()?;
            if !matches!(event, Value::Dict(_)) {
                return protocol("The engine returned a non-object batch event.");
            }
            if str_of(&event, "event") == Some("batch_end") {
                return match (str_of(&event, "op"), staged) {
                    (Some("stage"), Some(reply)) => Ok(reply),
                    _ => protocol("The engine returned the wrong stage boundary."),
                };
            }
            let state = str_of(&event, "state").filter(|s| STAGE_STATES.contains(s));
            let tokens = int_of(event.get("tokens"));
            let (Some(state), Some(tokens), None, Some("staged")) =
                (state, tokens, staged.as_ref(), str_of(&event, "event"))
            else {
                return protocol("The engine returned an invalid stage event.");
            };
            let reason = match event.get("reason") {
                None => "-".to_string(),
                Some(Value::Str(r))
                    if r == "-"
                        || ((1..=24).contains(&r.len())
                            && r.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')) =>
                {
                    r.clone()
                }
                Some(_) => "other".to_string(),
            };
            let tag = match event.get("tag") {
                None => 0,
                v => match int_of(v) {
                    Some(t) if t >= 0 => t,
                    _ => return protocol("The engine returned an invalid stage event."),
                },
            };
            let best = match event.get("best") {
                None | Some(Value::Null) => None,
                v => match int_of(v) {
                    Some(b) if b >= 0 => Some(b),
                    _ => return protocol("The engine returned an invalid stage event."),
                },
            };
            let wait = str_of(&event, "wait").filter(|w| lines::STAGE_WAIT_CAUSES.contains(w)).map(String::from);
            staged = Some(StageReply { state: state.into(), reason, tokens, tag, best, wait });
        }
    }
}

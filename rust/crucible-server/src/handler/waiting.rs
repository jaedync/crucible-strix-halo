//! The wait for the next event of a job: how long it may take, and what the client gets meanwhile.
//!
//! A prompt of 1M tokens takes hours, so a fixed limit cannot tell a long prompt from a lost one. The engine reports the
//! prompt rows after each chunk (Job::progress), and new rows start the limit again. A request without a slot and a chunk
//! that never ends show no new rows, so both still end at the limit.
use super::*;
use crate::sched::engine_wait::deadline;
use crate::traits::{Job, JobPhase};
use std::collections::hash_map::{Entry, HashMap};

const KEEPALIVE: &[u8] = b": keepalive\n\n";

/// A job whose prompt runs now, and its rows.
#[derive(Clone, Copy, Debug)]
pub struct Prompt {
    /// The address of the job. It has one owner for the time of a wait.
    pub job: usize,
    pub rows: i64,
}

/// The rows of one prompt in a wait.
#[derive(Clone, Debug)]
struct Rows {
    /// The most rows.
    high: i64,
    /// The most rows of the runs that started again below `high`. A new run has no rows yet, so 0 is no progress.
    again: i64,
}

impl Rows {
    /// True for new rows. A prompt that lost its slot can run again from its first row, and that is progress once. A
    /// slot that the prompt loses again and again at the same row must not hold the request for ever.
    fn see(&mut self, rows: i64) -> bool {
        if rows > self.high {
            *self = Rows { high: rows, again: 0 };
            return true;
        }
        let new = rows < self.high && rows > self.again;
        if new {
            self.again = rows;
        }
        new
    }
}

/// The limit of one wait, and the prompts that start it again.
#[derive(Clone, Debug)]
pub(super) struct Limit {
    timeout: f64,
    /// The start of the wait, or the time of the last progress.
    since: f64,
    /// Each prompt has its own rows: two choices that cannot share a prompt run it one after the other.
    prompts: HashMap<usize, Rows>,
}

impl Limit {
    pub(super) fn new(now: f64, timeout: f64) -> Limit {
        Limit { timeout, since: now, prompts: HashMap::new() }
    }

    pub(super) fn see(&mut self, now: f64, prompt: Prompt) {
        let new = match self.prompts.entry(prompt.job) {
            // The prompt got its slot.
            Entry::Vacant(place) => {
                place.insert(Rows { high: prompt.rows, again: 0 });
                true
            }
            Entry::Occupied(mut rows) => rows.get_mut().see(prompt.rows),
        };
        if new {
            self.since = now;
        }
    }

    pub(super) fn deadline(&self, disk_progress_at: f64) -> f64 {
        deadline(self.since, self.timeout, disk_progress_at)
    }
}

/// What moves the deadline of a wait.
pub struct Progress<'a> {
    /// Backend::disk_progress_at: a silent engine reads the disk.
    pub disk_at: &'a dyn Fn() -> f64,
    /// The prompts that the job waits for.
    pub prompts: &'a dyn Fn() -> Vec<Prompt>,
}

impl Progress<'static> {
    /// A fixed limit.
    pub const NONE: Self = Progress { disk_at: &|| 0.0, prompts: &Vec::new };
}

/// Service.next_event (a static method in Python): the job's next event. idle() runs between polls while none comes;
/// it may fail to end the wait.
pub fn next_event(
    job: &dyn Job,
    timeout: f64,
    idle: Option<&mut dyn FnMut() -> Res<()>>,
    progress: &Progress,
) -> Res<Dict> {
    let event = match idle {
        None => job.next_event(timeout)?,
        Some(idle) => {
            let mut limit = Limit::new(monotonic(), timeout);
            loop {
                for prompt in (progress.prompts)() {
                    limit.see(monotonic(), prompt);
                }
                let remaining = limit.deadline((progress.disk_at)()) - monotonic();
                if remaining <= 0.0 {
                    break None;
                }
                match job.next_event(crate::tunables::get().poll_seconds.min(remaining))? {
                    Some(e) => break Some(e),
                    None => idle()?,
                }
            }
        }
    };
    let Some(event) = event else {
        return Err(ApiError::status("The queued request timed out. Try again later.", 503).into());
    };
    let Value::Dict(event) = event else {
        return Err(Fail::unexpected("AttributeError", "http.py:next_event"));
    };
    if event.get("event").and_then(Value::as_str) == Some("error") {
        let message = match event.get("error") {
            Some(Value::Str(s)) => s.clone(),
            Some(other) => crate::api::py_str(other),
            None => "The engine request failed.".into(),
        };
        // event.get("status") == 400: an int, a float or a big int of that value.
        let status = if event.get("status").and_then(|v| crate::pyval::as_f64(Some(v))) == Some(400.0)
            && !matches!(event.get("status"), Some(Value::Bool(_)))
        {
            400
        } else {
            503
        };
        return Err(ApiError::status(message, status).into());
    }
    Ok(event)
}

/// The prompt of a job, while it runs.
pub(super) fn running_prompt(job: &JobRef) -> Option<Prompt> {
    let at = job.progress().filter(|at| at.phase == JobPhase::Prefilling)?;
    Some(Prompt { job: Arc::as_ptr(job) as *const () as usize, rows: at.prefilled })
}

/// The prompts that a job waits for. A choice waits for the prompts of the other choices of its request: without a slot,
/// and also with one, because the scheduler runs one prompt to its end before it starts the next (scheduler.rs, next_prefill).
fn awaited_prompts(job: &JobRef, group: Option<&choices::Group>) -> Vec<Prompt> {
    match (job.progress().map(|at| at.phase), group) {
        (Some(JobPhase::Waiting | JobPhase::Prefilling), Some(group)) => group.running_prompts(),
        _ => running_prompt(job).into_iter().collect(),
    }
}

/// The engine opened the request of this job, so it took the grammar. An open that it can still refuse has no rows, and a
/// refused one ends without rows.
pub(super) fn opened(job: &JobRef) -> bool {
    job.progress().is_some_and(|at| {
        let prompt = matches!(at.phase, JobPhase::Prefilling | JobPhase::Ended);
        at.phase == JobPhase::Decoding || (prompt && at.prefilled > 0)
    })
}

impl<'s> Handler<'s> {
    pub(super) fn idle(&mut self) -> Res<()> {
        self.tracked.check()?;
        if self.wire.conn.client_gone() {
            return Err(Fail::Gone("ConnectionResetError"));
        }
        self.keepalive(crate::tunables::get().keepalive_seconds)
    }

    /// idle() runs only when no event comes. Tokens can come faster than its poll, so read the client here too.
    pub(super) fn check_client(&mut self) -> Res<()> {
        self.tracked.check()?;
        let now = monotonic();
        if now - self.client_checked < crate::tunables::get().poll_seconds {
            return Ok(());
        }
        self.client_checked = now;
        if self.wire.conn.client_gone() {
            return Err(Fail::Gone("ConnectionResetError"));
        }
        Ok(())
    }

    /// The backend asks this while it submits. A remote prefill can take minutes there (sched/pd.rs), so the stream gets
    /// its keepalives too. An early refusal keeps its HTTP status. A failed write is final: the backend asks again while
    /// it cleans up, and a second write would send a second status line.
    pub(super) fn gone_in_submit<'a>(&'a mut self) -> impl FnMut() -> bool + use<'a, 's> {
        let mut gone = false;
        move || {
            gone = gone || self.caller_gone() || self.keepalive(crate::tunables::get().keepalive_seconds).is_err();
            gone
        }
    }

    /// Write to a stream that was silent for `interval`. A stream with a grammar holds its headers back, because the
    /// engine can refuse the grammar with a 400. The first prompt rows, or a token of another choice, show that the engine took it.
    pub(super) fn keepalive(&mut self, interval: f64) -> Res<()> {
        // The choices of one reply share a wire. Their request keeps it alive.
        let Some(output) = self.output.as_mut().filter(|o| o.request.stream && !o.is_choice()) else { return Ok(()) };
        if monotonic() - self.wire.last_write < interval {
            return Ok(());
        }
        let opened = || self.wire.jobs.iter().any(opened) || self.group.as_ref().is_some_and(|group| group.opened());
        if !output.headers_sent && (requested(&output.request).is_none() || opened()) {
            output.headers(&mut self.wire)?;
        }
        if output.headers_sent {
            self.wire.write_sse(KEEPALIVE)?;
        }
        Ok(())
    }

    /// next_event with idle polls.
    pub(super) fn wait_event(&mut self, job: &JobRef, first: bool) -> Res<Dict> {
        let t = crate::tunables::get();
        let timeout = if first { t.first_event_seconds } else { t.next_event_seconds };
        // The first event already has an hour. A later one shares the engine with a prompt that waits for the disk.
        let backend = &self.service.backend;
        let group = self.group.clone();
        let progress = Progress {
            disk_at: &|| if first { 0.0 } else { backend.disk_progress_at() },
            prompts: &|| awaited_prompts(job, group.as_deref()),
        };
        let event = next_event(job.as_ref(), timeout, Some(&mut || self.idle()), &progress)?;
        self.check_client()?;
        // A busy queue can still leave the wire silent while the tool parser buffers arguments.
        self.keepalive(t.keepalive_seconds)?;
        Ok(event)
    }
}

//! server/tool_tail.py: session replay after a tool-call turn (rule E1, serve --extend-tool-tails).
//!
//! When a turn ends with tool calls, the server renders the returned message as the next request renders it. If those
//! IDs leave prompt + generated IDs inside the reply, one more greedy job of JOB_TOKENS tokens runs after the response
//! (the engine keeps ids + its first token as the session tail), drained on a thread of its own.
use crate::error::{ApiError, Fail, Res};
use crate::pyval::{dumps_log, monotonic};
use crate::request::Request;
use crate::service::{Log, Service};
use crate::structured::implicit::requested;
use crate::traits::JobRef;
use crucible_chat::{Dict, Value};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// The extension job's own wait for its events: a queue wait plus the prefill of a long reply.
pub const EXTEND_SECONDS: f64 = 900.0;
/// A next request whose prompt extends a running extension waits for it at most this long.
pub const WAIT_SECONDS: f64 = 120.0;
/// The wait checks the client this often (http.POLL_SECONDS).
pub const POLL_SECONDS: f64 = 0.25;
/// The tokens that the job generates: the fewest that the engine keeps as a tail.
pub const JOB_TOKENS: i64 = 2;

/// threading.Event
#[derive(Default)]
pub struct Event {
    set: Mutex<bool>,
    cv: Condvar,
}

impl Event {
    pub fn set(&self) {
        *self.set.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.cv.notify_all();
    }

    pub fn is_set(&self) -> bool {
        *self.set.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Event.wait(timeout): true when the event is set.
    pub fn wait(&self, seconds: f64) -> bool {
        let guard = self.set.lock().unwrap_or_else(|e| e.into_inner());
        let (guard, _) = self
            .cv
            .wait_timeout_while(guard, Duration::from_secs_f64(seconds.max(0.0)), |set| !*set)
            .unwrap_or_else(|e| e.into_inner());
        *guard
    }
}

/// One running extension of a pending list: its end event (the entry tuple's threading.Event).
pub trait PendingEntry: Send + Sync {
    fn set(&self);
    fn is_set(&self) -> bool;
    fn wait(&self, seconds: f64) -> bool;
    /// The entry object in the test process (test seam only); 0 for a native entry.
    fn handle(&self) -> i64 {
        0
    }
}

pub type Entry = Arc<dyn PendingEntry>;

/// The pending list of a service (tool_tail.Pending). A test can give the service its own object (it patches
/// tool_tail.Pending); the test seam then reaches that one.
pub trait TailPending: Send + Sync {
    fn add(&self, ids: &[i64]) -> Res<Entry>;
    fn finish(&self, entry: &Entry);
    /// The running extensions whose IDs start prompt_ids.
    fn found(&self, prompt_ids: &[i64]) -> Res<Vec<Entry>>;
}

impl PendingEntry for Event {
    fn set(&self) {
        Event::set(self)
    }
    fn is_set(&self) -> bool {
        Event::is_set(self)
    }
    fn wait(&self, seconds: f64) -> bool {
        Event::wait(self, seconds)
    }
}

/// Pending: the extension jobs that run now. A next request that extends one waits for it.
#[derive(Default)]
pub struct Pending {
    items: Mutex<Vec<(Vec<i64>, Arc<Event>)>>,
}

impl TailPending for Pending {
    fn add(&self, ids: &[i64]) -> Res<Entry> {
        let event = Arc::new(Event::default());
        self.items.lock().unwrap_or_else(|e| e.into_inner()).push((ids.to_vec(), event.clone()));
        Ok(event)
    }

    fn finish(&self, entry: &Entry) {
        entry.set();
        let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
        let wanted = Arc::as_ptr(entry) as *const ();
        if let Some(index) = items.iter().position(|(_, e)| Arc::as_ptr(e) as *const () == wanted) {
            items.remove(index);
        }
    }

    fn found(&self, prompt_ids: &[i64]) -> Res<Vec<Entry>> {
        let items = self.items.lock().unwrap_or_else(|e| e.into_inner());
        Ok(items
            .iter()
            .filter(|(ids, _)| ids.len() <= prompt_ids.len() && prompt_ids[..ids.len()] == ids[..])
            .map(|(_, e)| e.clone() as Entry)
            .collect())
    }
}

/// Pending.running(prompt_ids)
pub fn running(pending: &dyn TailPending, prompt_ids: &[i64]) -> Res<bool> {
    Ok(!pending.found(prompt_ids)?.is_empty())
}

/// Pending.wait(prompt_ids, idle=...): wait for the running extensions whose IDs start prompt_ids; idle() runs between
/// polls and a failure from it ends the wait. Writes the crucible_tail_wait line.
pub fn wait(
    pending: &dyn TailPending,
    prompt_ids: &[i64],
    log: &dyn Log,
    idle: &mut dyn FnMut() -> Res<()>,
) -> Res<Option<(f64, bool)>> {
    let found = pending.found(prompt_ids)?;
    if found.is_empty() {
        return Ok(None);
    }
    let start = monotonic();
    let deadline = start + WAIT_SECONDS;
    for event in &found {
        while !event.wait(POLL_SECONDS.min(deadline - monotonic()).max(0.0)) {
            if monotonic() >= deadline {
                break;
            }
            idle()?;
        }
    }
    let done = found.iter().all(|e| e.is_set());
    let seconds = round3(monotonic() - start);
    let mut fields = Dict::new();
    fields.insert("seconds".into(), Value::Float(seconds));
    fields.insert("outcome".into(), Value::str(if done { "done" } else { "expired" }));
    log.emit(&format!("crucible_tail_wait {}", dumps_log(&Value::Dict(fields))));
    Ok(Some((seconds, done)))
}

/// round(x, 3)
fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().unwrap_or(x)
}

/// shared(left, right): the length of the common start.
pub fn shared(left: &[i64], right: &[i64]) -> usize {
    // Slice equality uses the platform's bulk comparison. Locate the first mismatch only
    // in the differing block, including the short last block of an unequal-length pair.
    const BLOCK: usize = 256;
    let n = left.len().min(right.len());
    let mut matched = 0;
    for (a, b) in left[..n].chunks(BLOCK).zip(right[..n].chunks(BLOCK)) {
        if a != b {
            return matched + a.iter().zip(b).position(|(x, y)| x != y).expect("unequal blocks");
        }
        matched += a.len();
    }
    n
}

fn replay_message(message: &Value, index: usize) -> Result<Value, ApiError> {
    let mut reply = Dict::new();
    reply.insert("role".into(), Value::str("assistant"));
    reply.insert("content".into(), message.get("content").cloned().unwrap_or(Value::Null));
    reply.insert("tool_calls".into(), message.get("tool_calls").cloned().unwrap_or(Value::Null));
    if message.get("reasoning_content").is_some_and(Value::truthy) {
        reply.insert("reasoning_content".into(), message.get("reasoning_content").cloned().unwrap_or(Value::Null));
    }
    crate::tool_requests::normalize_message(&Value::Dict(reply), index, None, &mut vec![])
}

/// next_prompt_ids: the IDs that the next request renders up to the end of this reply.
fn next_prompt_ids(service: &Service, request: &Request, message: &Value) -> Res<Vec<i64>> {
    let normalized = replay_message(message, request.messages.len())?;
    let mut following = request.clone();
    following.messages.push(normalized);
    service.tokenizer.next_prompt_ids(&following)
}

/// extension: (IDs of the extension job, the tokens they share with prompt + output), or None.
fn extension(
    service: &Service,
    request: &Request,
    prompt_ids: &[i64],
    output_ids: &[i64],
    message: &Value,
) -> Res<Option<(Vec<i64>, usize)>> {
    let calls = message.get("tool_calls").is_some_and(Value::truthy);
    if request.kind != "chat"
        || !calls
        || !request.images.is_empty()
        || requested(request).is_some()
        // BatchSession cannot save a tail with per-request expert routing.
        || request.think_moe_top_k.is_some()
        || request.cache_control != "auto"
        || !service.tokenizer.has("render_prompt")
    {
        return Ok(None);
    }
    let ids = next_prompt_ids(service, request, message)?;
    let tail: Vec<i64> = prompt_ids.iter().chain(output_ids).copied().collect();
    let common = shared(&tail, &ids);
    Ok(if common == tail.len() || common < prompt_ids.len() { None } else { Some((ids, common)) })
}

fn fault_name(fail: &Fail) -> String {
    crate::service::fail_kind(fail)
}

/// extend: send the extension job of a finished tool-call turn and drain it on a thread of its own. Any fault leaves
/// the turn as on trunk: one line of counts, no traceback.
pub fn extend(
    service: &Service,
    request: &Request,
    prompt_ids: &[i64],
    output_ids: &[i64],
    message: &Value,
) -> Option<JobRef> {
    let mut fields = Dict::new();
    fields.insert("previous_tokens".into(), Value::Int((prompt_ids.len() + output_ids.len()) as i64));
    let line = |fields: &Dict| format!("crucible_tail_extend {}", dumps_log(&Value::Dict(fields.clone())));
    let found = match extension(service, request, prompt_ids, output_ids, message) {
        Ok(found) => found,
        Err(fail) => {
            let mut f = fields.clone();
            f.insert("outcome".into(), Value::str("fault"));
            f.insert("error".into(), Value::Str(fault_name(&fail)));
            service.emit(&line(&f));
            return None;
        }
    };
    let (ids, common) = found?;
    let mut job_request = request.clone();
    job_request.max_tokens = JOB_TOKENS;
    job_request.stream = false;
    job_request.top_logprobs = 0;
    job_request.temperature = 0.0;
    job_request.stop = vec![];
    job_request.constraint = None;
    job_request.rope_clamped_from = 0;
    fields.insert("prompt_tokens".into(), Value::Int(ids.len() as i64));
    fields.insert("shared_tokens".into(), Value::Int(common as i64));
    let entry = match service.tail_extensions.add(&ids) {
        Ok(entry) => entry,
        Err(fail) => {
            let mut f = fields.clone();
            f.insert("outcome".into(), Value::str("fault"));
            f.insert("error".into(), Value::Str(fault_name(&fail)));
            service.emit(&line(&f));
            return None;
        }
    };
    let mut options = Dict::new();
    options.insert("log_turn".into(), Value::Bool(false));
    service.phase_options(&job_request, &mut options);
    let job = match service.backend.submit(&ids, &job_request, &options) {
        Ok(job) => job,
        Err(fail) => {
            service.tail_extensions.finish(&entry);
            let mut f = fields.clone();
            match &fail {
                Fail::Api(ApiError { status, .. }) => {
                    f.insert("outcome".into(), Value::str("refused"));
                    f.insert("status".into(), Value::Int(*status as i64));
                }
                other => {
                    f.insert("outcome".into(), Value::str("fault"));
                    f.insert("error".into(), Value::Str(fault_name(other)));
                }
            }
            service.emit(&line(&f));
            return None;
        }
    };
    let log = service.log.clone();
    let task = Drain { job: job.clone(), pending: service.tail_extensions.clone(), entry };
    std::thread::Builder::new()
        .name("tail-extend".into())
        .spawn(move || drain(task, fields, log.as_ref()))
        .map_err(|e| service.log.stderr(&format!("tail-extend thread: {}\n", e.kind())))
        .ok()?;
    Some(job)
}

struct Drain {
    job: JobRef,
    pending: PendingHandle,
    entry: Entry,
}

// Thread creation can fail after submission. A dropped closure must also unblock waiting requests.
impl Drop for Drain {
    fn drop(&mut self) {
        self.job.cancel();
        self.pending.finish(&self.entry);
    }
}

/// Read the job's events to its end and write one line of counts (no text).
fn drain(task: Drain, mut fields: Dict, log: &dyn Log) {
    let start = monotonic();
    let deadline = start + EXTEND_SECONDS;
    let (mut outcome, mut cached) = ("expired", Value::Null);
    loop {
        let left = deadline - monotonic();
        if left <= 0.0 {
            break;
        }
        let event = match task.job.next_event(left) {
            Ok(Some(event)) => event,
            Ok(None) => break,
            Err(_) => {
                outcome = "error";
                break;
            }
        };
        match event.get("event").and_then(Value::as_str) {
            Some("error") => {
                outcome = "error";
                break;
            }
            Some("done") => {
                outcome = "done";
                cached = event.get("cached_tokens").cloned().unwrap_or(Value::Null);
                break;
            }
            _ => {}
        }
    }
    drop(task);
    fields.insert("outcome".into(), Value::str(outcome));
    fields.insert("cached_tokens".into(), cached);
    fields.insert("seconds".into(), Value::Float(round3(monotonic() - start)));
    log.emit(&format!("crucible_tail_extend {}", dumps_log(&Value::Dict(fields))));
}

/// The pending list as the drain thread holds it.
pub type PendingHandle = Arc<dyn TailPending>;

#[cfg(test)]
mod properties {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn unstarted_drain_releases_the_job_and_prefix() {
        struct Job(Event);
        impl crate::traits::Job for Job {
            fn next_event(&self, _: f64) -> Res<Option<Value>> {
                unreachable!()
            }
            fn cancel(&self) {
                self.0.set();
            }
        }
        let job = Arc::new(Job(Event::default()));
        let pending = Arc::new(Pending::default());
        let entry = pending.add(&[1]).unwrap();
        let task = Drain { job: job.clone(), pending: pending.clone(), entry: entry.clone() };
        // Spawn failure drops the closure without calling it.
        drop(move || drain(task, Dict::new(), &crate::service::StderrLog));
        assert!(!running(pending.as_ref(), &[1, 2]).unwrap());
        assert!(entry.is_set());
        assert!(job.0.is_set());
    }

    proptest! {
        #[test]
        fn replay_prefix_is_independent_of_token_chunks(
            prefix in prop::collection::vec(0i64..8, 0..16),
            chunks in prop::collection::vec(prop::collection::vec(0i64..8, 0..12), 1..12),
            cut in 0usize..144,
        ) {
            let ids: Vec<_> = prefix.iter().chain(chunks.iter().flatten()).copied().collect();
            let end = cut.min(ids.len());
            let pending = Pending::default();
            let job = pending.add(&ids[..end]).unwrap();
            let mut replay = prefix;
            for chunk in chunks {
                replay.extend(chunk);
                prop_assert_eq!(running(&pending, &replay).unwrap(), replay.len() >= end);
                prop_assert_eq!(shared(&replay, &ids), replay.len());
            }
            pending.finish(&job);
            prop_assert!(job.wait(0.0));
            prop_assert!(!running(&pending, &ids).unwrap());
        }

        #[test]
        fn replay_recovers_trailing_argument_prefixes(text in "[ab水🍏]{0,18}", cut in 0usize..3) {
            let expected = Value::Dict(crate::dict! {"query" => text});
            let mut arguments = dumps_log(&expected);
            arguments.truncate(arguments.len() - cut);
            let call = Value::Dict(
                crate::dict! {"type" => "function", "id" => "id", "function" => crate::dict! {"name" => "f", "arguments" => arguments}},
            );
            let reply = Value::Dict(
                crate::dict! {"role" => "assistant", "content" => Value::Null, "tool_calls" => vec![call]},
            );
            let normalized = replay_message(&reply, 1).unwrap();
            let calls = normalized.get("tool_calls").unwrap().as_list().unwrap();
            let args = calls[0].get("function").unwrap().get("arguments").unwrap();
            prop_assert_eq!(dumps_log(args), dumps_log(&expected));
        }
    }

    proptest! {
        #[test]
        fn only_unfinished_prefixes_block_a_prompt(
            prompt in prop::collection::vec(0i64..4, 0..18),
            operations in prop::collection::vec((any::<bool>(), 0usize..20, any::<bool>()), 1..30),
        ) {
            let pending = Pending::default();
            let mut active: Vec<(Vec<i64>, Entry)> = vec![];
            for (add, index, differs) in operations {
                if add || active.is_empty() {
                    let mut ids = prompt[..index.min(prompt.len())].to_vec();
                    if differs {
                        ids.push(4);
                    }
                    active.push((ids.clone(), pending.add(&ids).unwrap()));
                } else {
                    let (_, entry) = active.remove(index % active.len());
                    pending.finish(&entry);
                    prop_assert!(entry.is_set());
                }
                let found = pending.found(&prompt).unwrap();
                let mut matches = active.iter().filter(|(ids, _)| prompt.starts_with(ids));
                for entry in &found {
                    prop_assert!(!entry.is_set());
                    prop_assert!(matches.next().is_some_and(|(_, expected)| Arc::ptr_eq(expected, entry)));
                }
                prop_assert!(matches.next().is_none());
                prop_assert_eq!(running(&pending, &prompt).unwrap(), !found.is_empty());
            }
        }

        #[test]
        fn common_prefix_crosses_block_boundaries(n in 0usize..800, left in 0usize..8, right in 0usize..8) {
            let mut a = vec![7; n];
            let mut b = a.clone();
            a.extend(std::iter::repeat_n(1, left));
            b.extend(std::iter::repeat_n(2, right));
            prop_assert_eq!(shared(&a, &b), n);
        }
    }
}

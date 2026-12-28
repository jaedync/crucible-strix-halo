//! The generation requests that the server accepted and did not finish. GET /v1/requests lists them, and
//! POST /v1/requests/{id}/cancel ends one of them.
//!
//! The map decides each race between a cancel and the end of a request: the call that removes the entry wins. A cancel
//! that removed it gets a 200, and the handler of the request then logs one cancel line. A request that removed its own
//! entry sends its complete reply, and a later cancel gets a 404. No thread holds a lock of this module while it waits
//! for the engine or for a client.
use crate::traits::{Job, JobPhase, JobProgress, JobRef};
use crate::{dict, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Instant;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the server knows of a request when it accepts it.
#[derive(Default)]
pub struct Accepted {
    /// The ID that the scheduler reserved. None: a backend without a scheduler, so the registry counts.
    pub id: Option<u64>,
    pub endpoint: &'static str,
    pub streamed: bool,
    pub choices: usize,
    pub client_request_id: Option<String>,
}

/// One request of the list. The threads of the request write to it, and a reader never waits for them.
pub struct Entry {
    id: u64,
    accepted: Accepted,
    since: Instant,
    prompt_tokens: AtomicI64,
    completion_tokens: AtomicI64,
    cancelled: AtomicBool,
    /// Every job of the request: its choices, its continuations and its retries. Weak: the entry must not keep the
    /// prompt of a finished job.
    jobs: Mutex<Vec<Weak<dyn Job>>>,
}

impl Entry {
    pub fn id(&self) -> u64 {
        self.id
    }

    /// A job that comes after the cancel stops at once.
    pub fn add(&self, job: &JobRef) {
        let mut jobs = lock(&self.jobs);
        jobs.retain(|job| job.strong_count() > 0);
        jobs.push(Arc::downgrade(job));
        if self.is_cancelled() {
            job.cancel();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub fn set_prompt_tokens(&self, count: usize) {
        self.prompt_tokens.store(count as i64, Ordering::Relaxed);
    }

    /// Add the new tokens of one choice. A retry can replace an answer with a shorter one, so the number can be negative.
    pub fn add_completion_tokens(&self, count: i64) {
        self.completion_tokens.fetch_add(count, Ordering::Relaxed);
    }

    pub fn completion_tokens(&self) -> i64 {
        self.completion_tokens.load(Ordering::Relaxed)
    }

    fn live_jobs(&self) -> Vec<JobRef> {
        lock(&self.jobs).iter().filter_map(Weak::upgrade).collect()
    }

    pub(crate) fn cancel_jobs(&self) {
        self.live_jobs().iter().for_each(|job| job.cancel());
    }

    /// The list shows counts and names that the server made. It must not show text of a prompt, a reply or a header.
    fn to_value(&self) -> Value {
        let jobs: Vec<JobProgress> = self.live_jobs().iter().filter_map(|job| job.progress()).collect();
        let prompt = self.prompt_tokens.load(Ordering::Relaxed);
        let completion = self.completion_tokens();
        let state = state(&jobs, completion > 0);
        let prefilled = if completion > 0 || state == DECODING {
            prompt
        } else {
            jobs.iter().map(|job| job.prefilled).max().unwrap_or(0).clamp(0, prompt)
        };
        let mut entry = dict! {
            "id" => self.id, "state" => state, "endpoint" => self.accepted.endpoint,
            "streamed" => self.accepted.streamed, "choices" => self.accepted.choices, "prompt_tokens" => prompt,
            "prefill_done" => prefilled, "completion_tokens" => completion,
            "age_ms" => self.since.elapsed().as_millis() as i64,
        };
        if let Some(id) = &self.accepted.client_request_id {
            entry.insert("client_request_id".into(), Value::str(id));
        }
        Value::Dict(entry)
    }
}

const QUEUED: &str = "queued";
const PREFILLING: &str = "prefilling";
const DECODING: &str = "decoding";

/// The state of a request from its jobs. A request that waits for a slot again in the middle of its answer is queued.
fn state(jobs: &[JobProgress], answering: bool) -> &'static str {
    let any = |phase| jobs.iter().any(|job| job.phase == phase);
    if any(JobPhase::Decoding) || (any(JobPhase::Prefilling) && answering) {
        DECODING
    } else if any(JobPhase::Prefilling) {
        PREFILLING
    } else if any(JobPhase::Waiting) || (jobs.is_empty() && !answering) {
        QUEUED
    } else {
        // The engine is done, and the last tokens are on their way to the client.
        DECODING
    }
}

/// The requests of one server.
#[derive(Default)]
pub struct ActiveRequests {
    entries: Mutex<BTreeMap<u64, Arc<Entry>>>,
    /// The last ID that the registry gave to a request of a backend without a scheduler.
    last_id: AtomicU64,
}

impl ActiveRequests {
    pub fn register(&self, accepted: Accepted) -> Registration<'_> {
        let id = accepted.id.unwrap_or_else(|| self.last_id.fetch_add(1, Ordering::Relaxed) + 1);
        let entry = Arc::new(Entry {
            id,
            accepted,
            since: Instant::now(),
            prompt_tokens: AtomicI64::new(0),
            completion_tokens: AtomicI64::new(0),
            cancelled: AtomicBool::new(false),
            jobs: Mutex::new(vec![]),
        });
        lock(&self.entries).insert(id, entry.clone());
        Registration { registry: self, entry }
    }

    /// The entries in the order of their IDs.
    pub fn list(&self) -> Vec<Value> {
        // Copy the references first. Then no request waits for the text of the list.
        let entries: Vec<Arc<Entry>> = lock(&self.entries).values().cloned().collect();
        entries.iter().map(|entry| entry.to_value()).collect()
    }

    /// Cancel a request and all its jobs, as a client that leaves does. False: no unfinished request has this ID.
    pub fn cancel(&self, id: u64) -> bool {
        let removed = {
            let mut entries = lock(&self.entries);
            let removed = entries.remove(&id);
            // Under the lock: a request that finds no entry must see why.
            if let Some(entry) = &removed {
                entry.cancelled.store(true, Ordering::SeqCst);
            }
            removed
        };
        // A job that Entry::add stores after this read sees the flag.
        removed.inspect(|entry| entry.cancel_jobs()).is_some()
    }
}

/// The place of a request in the list. The drop removes it, also when the thread of the request panics.
pub struct Registration<'r> {
    registry: &'r ActiveRequests,
    entry: Arc<Entry>,
}

impl Registration<'_> {
    pub fn entry(&self) -> &Arc<Entry> {
        &self.entry
    }

    /// Take the request out of the list before its end goes to the client. False: a cancel came first.
    pub fn settle(&self) -> bool {
        lock(&self.registry.entries).remove(&self.entry.id);
        !self.entry.is_cancelled()
    }
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        // A request that is still in the list here did not get to its end. Nobody reads its jobs any more.
        self.registry.cancel(self.entry.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Res;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[derive(Default)]
    struct Probe {
        cancels: AtomicU64,
        progress: Mutex<Option<JobProgress>>,
    }

    impl Probe {
        fn at(phase: JobPhase, prefilled: i64) -> Arc<Probe> {
            Arc::new(Probe { progress: Mutex::new(Some(JobProgress { phase, prefilled })), ..Default::default() })
        }
        fn cancels(&self) -> u64 {
            self.cancels.load(Ordering::SeqCst)
        }
    }

    impl Job for Probe {
        fn next_event(&self, _: f64) -> Res<Option<Value>> {
            Ok(None)
        }
        fn cancel(&self) {
            self.cancels.fetch_add(1, Ordering::SeqCst);
        }
        fn progress(&self) -> Option<JobProgress> {
            *lock(&self.progress)
        }
    }

    fn accepted(id: u64) -> Accepted {
        Accepted { id: Some(id), endpoint: "/v1/completions", choices: 1, ..Default::default() }
    }

    fn ids(registry: &ActiveRequests) -> Vec<i64> {
        registry.list().iter().map(|entry| crate::pyval::as_int(entry.get("id")).unwrap()).collect()
    }

    #[test]
    fn the_list_has_the_order_of_the_ids() {
        let registry = ActiveRequests::default();
        let _kept: Vec<_> = [9, 2, 5].map(|id| registry.register(accepted(id))).into();
        assert_eq!(ids(&registry), [2, 5, 9]);
        let own = ActiveRequests::default();
        let _kept: Vec<_> = (0..2).map(|_| own.register(Accepted::default())).collect();
        assert_eq!(ids(&own), [1, 2]);
    }

    #[test]
    fn the_first_of_a_cancel_and_an_end_wins() {
        let registry = ActiveRequests::default();
        let first = registry.register(accepted(1));
        assert!(first.settle() && first.settle());
        assert!(!registry.cancel(1));
        assert!(first.settle() && !first.entry().is_cancelled());
        let second = registry.register(accepted(2));
        assert!(registry.cancel(2));
        assert!(!second.settle() && !second.settle());
        assert!(!registry.cancel(2), "each later cancel finds no request");
        assert!(ids(&registry).is_empty());
    }

    #[test]
    fn a_cancel_stops_each_job_also_a_later_one() {
        let registry = ActiveRequests::default();
        let request = registry.register(accepted(1));
        let [one, two, late] = [(); 3].map(|()| Arc::new(Probe::default()));
        for job in [&one, &two] {
            request.entry().add(&(job.clone() as JobRef));
        }
        assert!(registry.cancel(1));
        assert_eq!((one.cancels(), two.cancels(), late.cancels()), (1, 1, 0));
        request.entry().add(&(late.clone() as JobRef));
        assert_eq!(late.cancels(), 1);
    }

    #[test]
    fn a_panic_removes_the_request_and_stops_its_jobs() {
        let registry = ActiveRequests::default();
        let job = Arc::new(Probe::default());
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let request = registry.register(accepted(3));
            request.entry().add(&(job.clone() as JobRef));
            panic!("the thread of the request");
        }));
        assert!(panicked.is_err() && ids(&registry).is_empty());
        assert_eq!(job.cancels(), 1);
        // A request that ended keeps its jobs: the capture still reads them.
        let ended = Arc::new(Probe::default());
        let request = registry.register(accepted(4));
        request.entry().add(&(ended.clone() as JobRef));
        assert!(request.settle());
        drop(request);
        assert_eq!(ended.cancels(), 0);
    }

    #[test]
    fn the_state_comes_from_the_jobs() {
        use JobPhase::{Decoding, Ended, Prefilling, Waiting};
        for (jobs, tokens, expected, prefilled) in [
            (vec![], 0, "queued", 0),
            (vec![(Waiting, 0)], 0, "queued", 0),
            (vec![(Prefilling, 4)], 0, "prefilling", 4),
            // The engine can count more rows than the prompt has: a replay also has the answer.
            (vec![(Prefilling, 99)], 0, "prefilling", 10),
            (vec![(Decoding, 10)], 0, "decoding", 10),
            (vec![(Decoding, 10), (Waiting, 0)], 3, "decoding", 10),
            (vec![(Ended, 10), (Waiting, 0)], 3, "queued", 10),
            (vec![(Ended, 10), (Prefilling, 2)], 3, "decoding", 10),
            (vec![(Ended, 10)], 3, "decoding", 10),
            (vec![], 3, "decoding", 10),
        ] {
            let registry = ActiveRequests::default();
            let request = registry.register(accepted(1));
            let jobs: Vec<JobRef> = jobs.into_iter().map(|(phase, rows)| Probe::at(phase, rows) as JobRef).collect();
            jobs.iter().for_each(|job| request.entry().add(job));
            request.entry().set_prompt_tokens(10);
            request.entry().add_completion_tokens(tokens);
            let entry = registry.list().remove(0);
            assert_eq!(entry.get("state").and_then(Value::as_str), Some(expected));
            assert_eq!(crate::pyval::as_int(entry.get("prefill_done")), Some(prefilled), "{expected}");
        }
    }
}

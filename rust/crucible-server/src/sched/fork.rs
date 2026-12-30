//! One shared prefill for the choices of n > 1. The leader runs the prompt, and its siblings have the same prompt and
//! their own seeds. After the first token of the leader, an engine with the fork capability opens each sibling as a copy
//! of the leader's slot (`fork_from`). A parked sibling holds no slot, no pages and no token reservation, so two groups
//! cannot wait for each other. Every sibling that cannot fork opens as an ordinary request on the cached prefix.
use super::backend::Shared;
use super::batch::{Batch, PausedJob};
use super::error::SchedResult;
use super::job::SchedJob;
use super::lines::int_of;
use crucible_chat::Value;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

enum Leader {
    /// It has no first token yet: it waits, prefills, or paused in its prompt.
    Coming,
    /// Its slot is at the end of the prompt.
    Fresh(u64),
    /// It ended, decoded or paused after a token, or the engine cannot fork.
    Passed,
}

impl SchedJob {
    /// The first choice of the request, when this job is one of the others.
    pub(super) fn leader(&self) -> Option<Arc<SchedJob>> {
        self.fork_of.as_ref().and_then(Weak::upgrade)
    }

    pub(super) fn arrived(&self) -> u64 {
        self.arrival.load(Ordering::Relaxed)
    }

    fn sibling_of(&self, leader: &Arc<SchedJob>) -> bool {
        self.fork_of.as_ref().is_some_and(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(leader)))
    }
}

/// Every job that enters the queue with this one.
pub(super) fn group(job: &Arc<SchedJob>) -> Vec<Arc<SchedJob>> {
    let mut jobs = vec![job.clone()];
    jobs.extend(job.siblings());
    jobs
}

pub(super) fn remove_pixels(job: &Arc<SchedJob>) {
    for job in group(job) {
        if let Some(pixels) = &job.pixels {
            pixels.remove();
        }
    }
}

impl Shared {
    pub(super) fn can_fork(&self) -> bool {
        self.config().fork_op
    }
}

impl Batch {
    /// Take a job from the queue. Its siblings wait beside the queue, so they do not block later requests.
    pub(super) fn accept(&mut self, job: Arc<SchedJob>) {
        self.stamp(&job);
        self.siblings.extend(job.take_siblings());
        self.waiting.push_back(job);
    }

    /// Give a request its place in the arrival order.
    pub(super) fn stamp(&mut self, job: &Arc<SchedJob>) {
        self.arrivals += 1;
        for job in group(job) {
            job.arrival.store(self.arrivals, Ordering::Relaxed);
        }
    }

    /// The slot of this job stays at the end of its prompt long enough for its siblings to copy it.
    pub(super) fn forks(&self, leader: &SchedJob) -> bool {
        let fields = &leader.payload.fields;
        let held_at_first = int_of(fields.get("pause_at")) == Some(1);
        // A bypass or a refresh runs its own prompt.
        let shares = fields.get("cache_control").and_then(Value::as_str) == Some("auto");
        self.shared.can_fork() && shares && leader.loop_passes() == 0 && leader.max_tokens() > 1 && !held_at_first
    }

    /// The number of siblings that will fork this job. The engine then keeps its last prompt output for them.
    pub(super) fn fork_children(&self, job: &Arc<SchedJob>) -> usize {
        if !self.forks(job) {
            return 0;
        }
        self.siblings.iter().filter(|s| s.sibling_of(job) && !s.is_cancelled()).count()
    }

    fn leader(&self, sibling: &SchedJob) -> Leader {
        let Some(leader) = sibling.leader() else { return Leader::Passed };
        if leader.is_cancelled() {
            return Leader::Passed;
        }
        if let Some((id, entry)) = self.active.iter().find(|(_, entry)| Arc::ptr_eq(&entry.job, &leader)) {
            if !entry.ready {
                return Leader::Coming;
            }
            let fresh = entry.count == 1 && entry.already_emitted == 0 && !entry.stepped && entry.held.is_none();
            return if fresh && self.forks(&leader) { Leader::Fresh(*id) } else { Leader::Passed };
        }
        let in_prompt = |pj: &PausedJob| Arc::ptr_eq(&pj.job, &leader) && pj.generated_tokens.is_empty();
        if self.waiting.iter().any(|job| Arc::ptr_eq(job, &leader)) || self.paused.iter().any(in_prompt) {
            Leader::Coming
        } else {
            Leader::Passed
        }
    }

    /// The slot of a fork, or None when earlier requests have the first right to each free slot of that size.
    fn fork_slot(&self, job: &SchedJob) -> Option<i64> {
        if self.kv_pool_blocked {
            return None;
        }
        let slot = self.slot_for(job)?;
        if self.paused_blocks_slot(slot, job.arrived()) {
            return None;
        }
        let free = self.free_contexts.iter().filter(|context| **context == slot).count();
        let earlier = self.waiting.iter().filter(|other| other.arrived() < job.arrived() && !other.is_cancelled());
        (earlier.filter(|other| self.slot_for(other) == Some(slot)).count() < free).then_some(slot)
    }

    /// A sibling that opens as an ordinary request keeps the place of its request. A leader can pass a job that waits for
    /// a larger slot, but its siblings must not go in front of that job again and again.
    fn wait_in_order(&mut self, job: Arc<SchedJob>) {
        let place = self.waiting.iter().rposition(|other| other.arrived() <= job.arrived()).map_or(0, |last| last + 1);
        self.waiting.insert(place, job);
    }

    /// A request that the engine did not open yet gets its place back, in front of the later ones and of its siblings.
    pub(super) fn requeue(&mut self, job: Arc<SchedJob>) {
        job.show_waiting();
        let place = self.waiting.iter().position(|other| other.arrived() >= job.arrived());
        self.waiting.insert(place.unwrap_or(self.waiting.len()), job);
    }

    /// Runs before each decode step: a leader is a valid source only until its first one.
    pub(super) fn fork_siblings(&mut self) -> SchedResult<bool> {
        if self.siblings.is_empty() {
            return Ok(false);
        }
        let parked: VecDeque<Arc<SchedJob>> = std::mem::take(&mut self.siblings);
        let mut progress = false;
        for job in parked {
            if job.is_cancelled() {
                self.forget_job(&job);
                progress = true;
                continue;
            }
            match self.leader(&job) {
                Leader::Coming => self.siblings.push_back(job),
                Leader::Fresh(id) => {
                    progress = true;
                    match self.fork_slot(&job) {
                        Some(slot) => {
                            self.open_with(&job, slot, None, Some(id))?;
                        }
                        None => self.wait_in_order(job),
                    }
                }
                Leader::Passed => {
                    progress = true;
                    self.wait_in_order(job);
                }
            }
        }
        Ok(progress)
    }
}

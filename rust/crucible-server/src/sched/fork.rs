//! One shared prefill for the choices of n > 1. The leader runs the prompt, and its siblings have the same prompt and
//! their own seeds. After the first token of the leader, an engine with the fork capability opens each sibling as a copy
//! of the leader's slot (`fork_from`). A parked sibling holds no slot, no pages and no token reservation, so two groups
//! cannot wait for each other. Every sibling that cannot fork opens as an ordinary request on the cached prefix.
use super::backend::Shared;
use super::batch::Batch;
use super::error::SchedResult;
use super::job::SchedJob;
use std::collections::VecDeque;
use std::sync::Arc;

enum Leader {
    /// It has no first token yet.
    Coming,
    /// Its slot is at the end of the prompt.
    Fresh(u64),
    /// It ended, paused or decoded, or the engine cannot fork.
    Passed,
}

impl SchedJob {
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
        self.siblings.extend(job.take_siblings());
        self.waiting.push_back(job);
    }

    /// The number of siblings that will fork this job. The engine then keeps its last prompt output for them.
    pub(super) fn fork_children(&self, job: &Arc<SchedJob>) -> usize {
        if job.loop_passes() != 0 || !self.shared.can_fork() {
            return 0;
        }
        self.siblings.iter().filter(|s| s.sibling_of(job) && !s.is_cancelled()).count()
    }

    fn leader(&self, sibling: &SchedJob) -> Leader {
        let Some(leader) = sibling.fork_of.as_ref().and_then(std::sync::Weak::upgrade) else { return Leader::Passed };
        if leader.is_cancelled() {
            return Leader::Passed;
        }
        if let Some((id, entry)) = self.active.iter().find(|(_, entry)| Arc::ptr_eq(&entry.job, &leader)) {
            if !entry.ready {
                return Leader::Coming;
            }
            let fresh = entry.count == 1 && entry.already_emitted == 0 && !entry.stepped && entry.held.is_none();
            return if fresh && self.shared.can_fork() { Leader::Fresh(*id) } else { Leader::Passed };
        }
        if self.waiting.iter().any(|job| Arc::ptr_eq(job, &leader)) {
            Leader::Coming
        } else {
            Leader::Passed
        }
    }

    /// The slot of a fork, or None when other work has the first right to the pages or no slot is free.
    fn fork_slot(&self, job: &SchedJob) -> Option<i64> {
        if self.kv_pool_blocked || !self.paused.is_empty() || job.loop_passes() != 0 {
            return None;
        }
        self.slot_for(job)
    }

    /// Runs before each decode step: a leader is a valid source only until its first one.
    pub(super) fn fork_siblings(&mut self) -> SchedResult<bool> {
        if self.siblings.is_empty() {
            return Ok(false);
        }
        let parked: VecDeque<Arc<SchedJob>> = std::mem::take(&mut self.siblings);
        let mut progress = false;
        let mut ordinary = vec![];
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
                        None => ordinary.push(job),
                    }
                }
                Leader::Passed => {
                    progress = true;
                    ordinary.push(job);
                }
            }
        }
        // The group arrived before the jobs that wait now.
        for job in ordinary.into_iter().rev() {
            self.waiting.push_front(job);
        }
        Ok(progress)
    }
}

//! Bound concurrent preparations as well as queued work. A slow prompt must not hold
//! the admission mutex across JSON formatting, a pixel write, or a failed-job cleanup.
use super::backend::Shared;
use super::error::{SchedError, SchedResult};
use super::sync::lock;
use crate::error::ApiError;

pub struct Admission {
    pub pending: i64,
    pub limit: i64,
    building: usize,
    reserved: i64,
}

impl Admission {
    pub(super) fn new(limit: i64) -> Self {
        Self { pending: 0, limit, building: 0, reserved: 0 }
    }
}

pub(super) struct Reservation<'a> {
    shared: &'a Shared,
    tokens: i64,
    active: bool,
}

impl<'a> Reservation<'a> {
    pub fn new(shared: &'a Shared, tokens: i64) -> SchedResult<Self> {
        Self::reserve(shared, tokens, false)
    }

    /// Reserve pending tokens for a continuation of an already-accepted request.
    /// It may pass the pending-token limit so an in-progress reply does not end after its thought,
    /// while its tokens still count toward `pending` and block ordinary new requests over the limit.
    pub fn for_continuation(shared: &'a Shared, tokens: i64) -> SchedResult<Self> {
        Self::reserve(shared, tokens, true)
    }

    fn reserve(shared: &'a Shared, tokens: i64, allow_over_limit: bool) -> SchedResult<Self> {
        let mut state = lock(&shared.admission);
        let queue_full = shared.jobs.qsize() + state.building >= shared.jobs.maxsize();
        let over_limit =
            !allow_over_limit && state.pending.saturating_add(state.reserved).saturating_add(tokens) > state.limit;
        if queue_full || over_limit {
            return Err(SchedError::Api(ApiError::status("The batch request queue is full. Try again later.", 503)));
        }
        state.building += 1;
        state.reserved += tokens;
        Ok(Self { shared, tokens, active: true })
    }

    fn release(&mut self, state: &mut Admission) {
        state.building -= 1;
        state.reserved -= self.tokens;
        self.active = false;
    }

    /// The worker must not subtract pending tokens before publication adds them.
    pub fn publish(mut self, enqueue: impl FnOnce() -> SchedResult<()>) -> SchedResult<()> {
        let mut state = lock(&self.shared.admission);
        self.release(&mut state);
        enqueue()?;
        state.pending += self.tokens;
        Ok(())
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.active {
            self.release(&mut lock(&self.shared.admission));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched::backend::{batch_submit_for_test, build_job, enqueue, SubmitOptions};
    use crate::sched::testkit::{request, scripted};
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn reservations_release_on_every_exit(ops in prop::collection::vec((0..5u8, 1..10i64), 1..200)) {
            let shared = scripted().batch.shared;
            lock(&shared.admission).limit = 64;
            let mut live = vec![];
            let mut pending = 0;
            for (op, count) in ops {
                match op {
                    0 => {
                        let reserved:i64 = live.iter().map(|r:&Reservation<'_>|r.tokens).sum();
                        let slot = Reservation::new(&shared,count);
                        prop_assert_eq!(slot.is_ok(), live.len() < shared.jobs.maxsize() && pending+reserved+count<=64);
                        if let Ok(slot)=slot {live.push(slot);}
                    }
                    1 => {
                        let slot = Reservation::for_continuation(&shared, count);
                        prop_assert_eq!(slot.is_ok(), live.len() < shared.jobs.maxsize());
                        if let Ok(slot) = slot { live.push(slot); }
                    }
                    2 => {live.pop();}
                    3 => if let Some(slot) = live.pop() {
                        pending += slot.tokens;
                        slot.publish(||Ok(())).unwrap();
                    },
                    _ => if let Some(slot) = live.pop() {
                        prop_assert!(slot.publish(||Err(SchedError::value("refused"))).is_err());
                    },
                }
                let state = lock(&shared.admission);
                prop_assert_eq!(state.pending,pending);
                prop_assert_eq!(state.building,live.len());
                prop_assert_eq!(state.reserved, live.iter().map(|r|r.tokens).sum::<i64>());
            }
            drop(live);
            prop_assert_eq!(lock(&shared.admission).reserved,0);
        }
    }

    #[test]
    fn one_full_context_fits_the_pending_token_budget() {
        use crate::sched::backend::EngineConfig;
        let s = scripted();
        for (context, limit) in [(262_144, 1_000_000), (1_048_576, 1_048_576)] {
            let cfg = EngineConfig { context, ..Default::default() };
            let shared = Shared::new(cfg, s.clock.clone(), s.sink.clone());
            // A 48-token reply uses 47 slots after the prompt.
            let turn = Reservation::new(&shared, context - 47).unwrap();
            let tail = Reservation::new(&shared, limit - context + 47).unwrap();
            assert!(Reservation::new(&shared, 1).is_err());
            drop((turn, tail));
            assert!(Reservation::new(&shared, limit).is_ok());
            assert!(Reservation::new(&shared, limit + 1).is_err());
        }
    }

    #[test]
    fn in_flight_slots_are_bounded_and_shutdown_rejects_late_publish() {
        let mut s = scripted();
        let shared = s.batch.shared.clone();
        let mut slots: Vec<_> = (0..shared.jobs.maxsize()).map(|_| Reservation::new(&shared, 1).unwrap()).collect();
        assert!(Reservation::new(&shared, 1).is_err());
        let late = slots.pop().unwrap();
        drop(slots);
        let req = request(8);
        assert!(batch_submit_for_test(&shared, &[], &req).is_err());
        assert_eq!(lock(&shared.admission).building, 1);
        batch_submit_for_test(&shared, &[3], &req).unwrap();
        assert!(shared.work_ready.is_set());
        shared.work_ready.clear();
        let job = build_job(&shared, &[7], &req, &SubmitOptions::new()).unwrap();
        shared.close_jobs();
        assert!(shared.work_ready.is_set());
        s.batch.finish();
        assert!(enqueue(&shared, &job, Some(late)).is_err());
        assert!(shared.jobs.is_empty());
        let state = lock(&shared.admission);
        assert_eq!((state.pending, state.reserved, state.building), (0, 0, 0));
    }
}

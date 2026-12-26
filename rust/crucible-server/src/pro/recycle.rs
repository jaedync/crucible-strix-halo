//! A pure planner. Only a confirmed prune releases a slot. A late callback from an earlier occupant has no effect.
//! The engine owns KV pages and must validate both generations again when it consumes a plan.

const STRIDE: usize = 512;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Lease {
    pub slot: usize,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForkPlan {
    pub donor: Lease,
    pub target: Lease,
    pub checkpoint: usize,
}

#[derive(Default, Clone, Copy)]
struct Particle {
    generation: u64,
    active: bool,
    latest: usize,
    confidence: f64,
    peak: Option<(usize, f64)>,
    origin: Option<Lease>,
}

/// Each slot has at most one live generation, including a replacement that waits for the fork acknowledgement.
pub struct Planner {
    rows: Vec<Particle>,
}

impl Planner {
    pub fn new(slots: usize) -> Option<Self> {
        (4..=16).contains(&slots).then(|| Self { rows: vec![Particle { active: true, ..Particle::default() }; slots] })
    }

    pub fn lease(&self, slot: usize) -> Option<Lease> {
        let row = self.rows.get(slot)?;
        row.active.then_some(Lease { slot, generation: row.generation })
    }

    pub fn observe(&mut self, lease: Lease, tokens: usize, confidence: f64, entropy: f64) -> bool {
        if self.lease(lease.slot) != Some(lease)
            || !confidence.is_finite()
            || confidence < 0.0
            || !entropy.is_finite()
            || entropy < 0.0
            || !tokens.is_multiple_of(STRIDE)
        {
            return false;
        }
        let p = &mut self.rows[lease.slot];
        if tokens <= p.latest {
            return false;
        }
        p.origin = None;
        p.latest = tokens;
        p.confidence = confidence;
        if p.peak.is_none_or(|(_, previous)| entropy > previous) {
            p.peak = Some((tokens, entropy));
        }
        true
    }

    /// Release completed or cancelled particles, including a replacement whose fork failed.
    pub fn finish(&mut self, lease: Lease) -> bool {
        if self.lease(lease.slot) != Some(lease) {
            return false;
        }
        self.rows[lease.slot].active = false;
        true
    }

    /// The pruning policy runs separately, after calibration. Do not reserve a replacement without a valid donor.
    pub fn pruned(&mut self, weak: Lease) -> Option<ForkPlan> {
        if !self.finish(weak) {
            return None;
        }
        let (slot, source) = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, p)| p.active && p.peak.is_some())
            .max_by(|(_, a), (_, b)| a.confidence.total_cmp(&b.confidence))?;
        let donor = self.lease(slot)?;
        let checkpoint = source.peak?.0;
        let generation = weak.generation.checked_add(1)?;
        let target = Lease { slot: weak.slot, generation };
        self.rows[weak.slot] =
            Particle { generation, latest: checkpoint, active: true, origin: Some(donor), ..Particle::default() };
        Some(ForkPlan { donor, target, checkpoint })
    }

    pub fn valid(&self, plan: &ForkPlan) -> bool {
        plan.donor.slot != plan.target.slot
            && self.lease(plan.donor.slot) == Some(plan.donor)
            && self.lease(plan.target.slot) == Some(plan.target)
            && self.rows[plan.target.slot].origin == Some(plan.donor)
            && plan.checkpoint == self.rows[plan.target.slot].latest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chooses_a_survivor_by_confidence_then_its_peak_by_entropy() {
        let mut wave = Planner::new(4).unwrap();
        for i in 0..4 {
            let lease = wave.lease(i).unwrap();
            assert!(wave.observe(lease, 512, 1.0, 1.0));
            assert!(wave.observe(lease, 1024, 1.0, 8.0));
            assert!(wave.observe(lease, 1536, i as f64, 3.0));
        }
        let old = wave.lease(3).unwrap();
        let plan = wave.pruned(old).unwrap();
        assert_eq!(plan.donor.slot, 2);
        assert_eq!(plan.target.slot, old.slot);
        assert_eq!(plan.checkpoint, 1024);
        assert!(wave.valid(&plan));
        assert!(!wave.finish(old));
        assert!(wave.finish(plan.donor));
        assert!(!wave.valid(&plan));
    }

    #[test]
    fn forged_or_consumed_replacements_are_invalid() {
        let mut wave = Planner::new(4).unwrap();
        let donor = wave.lease(0).unwrap();
        let other = wave.lease(1).unwrap();
        let weak = wave.lease(2).unwrap();
        assert!(wave.observe(donor, 512, 5.0, 1.0));
        assert!(wave.observe(other, 512, 2.0, 2.0));
        let plan = wave.pruned(weak).unwrap();
        assert!(wave.valid(&plan));
        assert!(!wave.valid(&ForkPlan { donor: other, ..plan }));
        assert!(!wave.valid(&ForkPlan { checkpoint: 1024, ..plan }));
        assert!(wave.observe(plan.target, 1024, 3.0, 1.0));
        assert!(!wave.valid(&plan));
    }

    #[test]
    fn failed_fork_returns_its_only_lease() {
        let mut wave = Planner::new(4).unwrap();
        assert!(wave.observe(wave.lease(1).unwrap(), 512, 2.0, 0.0));
        let plan = wave.pruned(wave.lease(0).unwrap()).unwrap();
        assert!(wave.finish(plan.target));
        assert!(!wave.finish(plan.target));
        assert_eq!(wave.lease(0), None);
        assert!(!wave.valid(&plan));
    }

    #[test]
    fn invalid_and_stale_samples_cannot_create_checkpoints() {
        let mut wave = Planner::new(4).unwrap();
        let row = wave.lease(0).unwrap();
        for n in [0, 1, 511, 513] {
            assert!(!wave.observe(row, n, 1.0, 4.0));
        }
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(!wave.observe(row, 512, invalid, 0.0));
            assert!(!wave.observe(row, 512, 2.0, invalid));
        }
        assert!(wave.pruned(row).is_none());
        assert!(wave.lease(0).is_none());
        assert!(Planner::new(17).is_none());
    }

    #[test]
    fn randomized_replacement_conserves_slots_and_rejects_late_events() {
        for seed in 1u64..=1024 {
            let slots = [4, 8, 16][seed as usize % 3];
            let mut wave = Planner::new(slots).unwrap();
            let mut state = seed;
            let mut stale = Vec::new();
            for step in 1..=96 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let slot = (state >> 32) as usize % slots;
                let lease = wave.lease(slot).unwrap();
                let n = step * STRIDE;
                assert!(wave.observe(lease, n, slot as f64, (state % 100) as f64));
                let weak = wave.lease((slot + 1) % slots).unwrap();
                let plan = wave.pruned(weak).unwrap();
                assert!(wave.valid(&plan));
                assert_eq!(plan.target.slot, weak.slot);
                assert_ne!(plan.donor.slot, weak.slot);
                assert!(plan.checkpoint.is_multiple_of(STRIDE));
                stale.push(weak);
                let old = stale[slot % stale.len()];
                assert!(!wave.observe(old, n + STRIDE, 1e9, 1e9));
                assert!(wave.pruned(old).is_none());
                assert_eq!(wave.rows.iter().filter(|p| p.active).count(), slots);
            }
            for i in 0..slots {
                assert!(wave.finish(wave.lease(i).unwrap()));
            }
            assert!(wave.rows.iter().all(|p| !p.active));
        }
    }
}

//! Locality is an admission hint. It never changes the engine request or its router.
use super::{Batch, WAITING_LIMIT};
use crate::sched::error::{SchedError, SchedResult};
use crate::sched::job::SchedJob;
use crucible_chat::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const MAX_PROFILE_BYTES: u64 = 16 << 20;
const MAX_ROUTES: usize = 32;
const PROMPT_SAMPLE: usize = 128;
const BINS: usize = 256;
pub(in crate::sched) type Signature = [f32; BINS];

// Saber-style offline calibration: each row is token, layer, expert, quantized count.
// Fold layer and expert together. Collisions can change priority but never authorize a cache hit.
#[derive(Default)]
pub(super) struct ExpertProfile(HashMap<i64, Vec<(u8, u8)>>);

impl ExpertProfile {
    fn parse(data: &str, vocab: i64, layers: i64) -> Option<Self> {
        let mut routes = Self::default();
        for row in data.lines() {
            let mut fields = row.split_ascii_whitespace();
            let token: i64 = fields.next()?.parse().ok()?;
            let layer: i64 = fields.next()?.parse().ok()?;
            let expert: u16 = fields.next()?.parse().ok()?;
            let count: u8 = fields.next()?.parse().ok()?;
            if !(0..vocab).contains(&token) || !(0..layers).contains(&layer) || count == 0 || fields.next().is_some() {
                return None;
            }
            let bins = routes.0.entry(token).or_default();
            if bins.len() >= MAX_ROUTES {
                return None;
            }
            let key = ((layer as u32) << 16) | u32::from(expert);
            let bin = (key.wrapping_mul(0x9e37_79b9) >> 24) as u8;
            bins.push((bin, count));
        }
        (!routes.0.is_empty()).then_some(routes)
    }

    fn signature<'a>(&self, job: &'a SchedJob) -> &'a Signature {
        job.expert_signature.get_or_init(|| {
            let mut bins = Box::new([0.0_f32; BINS]);
            let mut add = |id: &i64| {
                if let Some(routes) = self.0.get(id) {
                    for &(bin, weight) in routes {
                        bins[bin as usize] += f32::from(weight);
                    }
                }
            };
            // Sample the tail: a long common system header obscures the user's domain.
            if let Some(prompt) = &job.payload.prompt {
                prompt.ids().iter().rev().take(PROMPT_SAMPLE).for_each(add);
            } else if let Some(Value::List(ids)) = job.payload.fields.get("ids") {
                for token in ids.iter().rev().take(PROMPT_SAMPLE) {
                    if let Value::Int(id) = token {
                        add(id);
                    }
                }
            }
            let norm = dot(&bins, &bins).sqrt().max(1.0);
            for v in &mut *bins {
                *v /= norm;
            }
            bins
        })
    }
}

fn dot(a: &Signature, b: &Signature) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn same_tenant(a: &SchedJob, b: &SchedJob) -> bool {
    match (a.payload.fields.get("tenant"), b.payload.fields.get("tenant")) {
        (None, None) => true,
        (Some(Value::Str(x)), Some(Value::Str(y))) => x == y,
        _ => false,
    }
}

impl Batch {
    pub(crate) fn load_expert_profile(&mut self, checkpoint: &Path) -> SchedResult<()> {
        let path = checkpoint.join("expert_locality.tsv");
        let meta = match path.symlink_metadata() {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err.into()),
        };
        if !meta.is_file() || meta.len() > MAX_PROFILE_BYTES {
            return Err(SchedError::value("Use a regular expert_locality.tsv file of at most 16 MiB."));
        }
        let data = crucible_chat::fs_bounded::read_regular_utf8_bounded(&path, MAX_PROFILE_BYTES)?;
        self.install_expert_profile(&data)
    }

    pub(super) fn install_expert_profile(&mut self, data: &str) -> SchedResult<()> {
        let profile = (data.len() <= MAX_PROFILE_BYTES as usize)
            .then(|| ExpertProfile::parse(data, self.model_vocab, self.model_layers))
            .flatten()
            .ok_or_else(|| {
                SchedError::value("Invalid expert_locality.tsv. Use token, layer, expert and count columns.")
            })?;
        self.expert_profile = Some(profile);
        Ok(())
    }

    // A later cohort cannot pass the head. Never displace a resume, a bank reservation,
    // a compiling grammar, a staged disk read, or a remote ticket to improve locality.
    fn cohort_len(&self, queue: &[Arc<SchedJob>]) -> usize {
        let Some(first) = queue.first() else { return 0 };
        let Some(slot) = self.slot_for(first) else { return 0 };
        let cohort = |j: &SchedJob| j.arrived().saturating_sub(1) / WAITING_LIMIT as u64;
        queue
            .iter()
            .take(WAITING_LIMIT)
            .take_while(|j| {
                j.arrived() != 0
                    && cohort(j) == cohort(first)
                    && j.after.is_none()
                    && j.fork_of.is_none()
                    && j.loop_banks_needed() == 0
                    && !j.is_cancelled()
                    && !self.compile_waits.contains_key(&j.key())
                    && !j.payload.fields.contains_key("pd_ticket")
                    && !self.pd_retries.contains_key(&j.key())
                    && !self.staging.contains_key(&j.key())
                    && self.slot_for(j) == Some(slot)
                    && same_tenant(j, first)
            })
            .count()
    }

    fn expert_candidate(&self, queue: &[Arc<SchedJob>]) -> usize {
        let (Some(profile), Some((_, active))) = (&self.expert_profile, self.active.last()) else { return 0 };
        // When all remaining turns fit this wave, changing their order cannot reduce its expert
        // union. Serve the oldest first to limit the wait of domains absent from the last wave.
        let Some(slot) = self.slot_for(&queue[0]) else { return 0 };
        let lanes = self.free_contexts.iter().filter(|&&c| c == slot).count();
        if queue.len() <= lanes || !same_tenant(&active.job, &queue[0]) {
            return 0;
        }
        let mut ready = queue.iter().enumerate().filter(|(_, job)| !self.prefix_blocked(job));
        let Some((mut best, first)) = ready.next() else { return 0 };
        let anchor = profile.signature(&active.job);
        let mut score = dot(anchor, profile.signature(first));
        for (i, j) in ready {
            let affinity = dot(anchor, profile.signature(j));
            if affinity > score && affinity >= 0.5 {
                score = affinity;
                best = i;
            }
        }
        best
    }

    fn returning_image(&self, queue: &[Arc<SchedJob>]) -> Option<usize> {
        let slot = self.slot_for(&queue[0])?;
        if self.slot_lru.slots().is_empty() {
            return None;
        }
        queue.iter().position(|j| {
            j.payload.fields.get("images").is_some_and(Value::truthy)
                && j.payload.fields.get("cache_control").is_none_or(|v| v.as_str() == Some("auto"))
                && !self.prefix_blocked(j)
                && self.slot_lru.has_idle_ancestor(
                    slot,
                    Self::job_session_key(j),
                    j.ids_len() as u64,
                    &Self::job_prefix_tokens(j),
                )
        })
    }

    pub(super) fn prefer_locality(&self, queue: &mut [Arc<SchedJob>]) {
        if queue.len() < 2 || !self.paused.is_empty() || self.free_contexts.is_empty() {
            return;
        }
        let images = self.prefix_grid.is_some() && queue.iter().any(|j| j.payload.fields.contains_key("images"));
        if !images && self.expert_profile.is_none() {
            return;
        }
        let n = self.cohort_len(queue);
        if n < 2 {
            return;
        }
        let candidates = &queue[..n];
        let best =
            if images { self.returning_image(candidates).or_else(|| self.image_pioneer(candidates)) } else { None }
                .unwrap_or_else(|| self.expert_candidate(candidates));
        queue[..=best].rotate_right(1);
    }
}

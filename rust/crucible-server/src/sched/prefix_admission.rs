//! A GLM snapshot becomes visible synchronously at the end of a grid command. Defer the
//! consumer's open, not a slot: its ordinary cache lookup then sees the completed frontier.
use super::batch::Batch;
use super::job::SchedJob;
use super::lines::int_of;
use crucible_chat::Value;
use std::sync::Arc;

enum Ids<'a> {
    Compact(&'a [i64]),
    Raw(&'a [Value]),
}

impl Ids<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Compact(ids) => ids.len(),
            Self::Raw(ids) => ids.len(),
        }
    }

    fn token(&self, i: usize) -> Option<i64> {
        match self {
            Self::Compact(ids) => Some(ids[i]),
            Self::Raw(ids) => match ids[i] {
                Value::Int(id) => Some(id),
                _ => None,
            },
        }
    }
}

fn text(job: &SchedJob) -> Option<Ids<'_>> {
    let p = &job.payload.fields;
    if job.after.is_some()
        || job.is_cancelled()
        || p.get("images").is_some_and(Value::truthy)
        || p.get("cache_control").is_some_and(|v| v.as_str() != Some("auto"))
    {
        return None;
    }
    // The last token supplies private logits, even when both prompts are identical.
    if let Some(prompt) = &job.payload.prompt {
        return Some(Ids::Compact(prompt.ids().split_last()?.1));
    }
    match p.get("ids") {
        Some(Value::List(ids)) => Some(Ids::Raw(ids.split_last()?.1)),
        _ => None,
    }
}

fn common_rows(a: &SchedJob, b: &SchedJob, limit: usize, grid: usize) -> usize {
    // Each Batch has one loaded model, numerics mode, grid and cache. Compare the per-turn state here.
    if a.spec() != b.spec()
        || ["tenant", "mtp_prefix", "model", "exact"].iter().any(|key| {
            match (a.payload.fields.get(*key), b.payload.fields.get(*key)) {
                (None, None) => false,
                (Some(Value::Str(a)), Some(Value::Str(b))) => a != b,
                (Some(Value::Int(a)), Some(Value::Int(b))) => a != b,
                (Some(Value::Bool(a)), Some(Value::Bool(b))) => a != b,
                _ => true,
            }
        })
    {
        return 0;
    }
    let (Some(left), Some(right)) = (text(a), text(b)) else { return 0 };
    let bound = limit.min(left.len()).min(right.len());
    if bound < grid {
        return 0;
    }
    let n = (0..bound)
        .take_while(|&i| left.token(i).is_some_and(|id| right.token(i) == Some(id)))
        .count();
    n / grid * grid
}

impl Batch {
    pub(super) fn plan_prefix(&self, job: &SchedJob) -> (usize, Option<usize>) {
        let Some(grid) = self.prefix_grid else { return (0, None) };
        let Some(ids) = text(job) else { return (0, None) };
        let bound = int_of(job.payload.fields.get("cache_prefix_tokens")).filter(|n| *n > 0).map_or(ids.len(), |n| n as usize);
        let stable = ids.len().min(bound) / grid * grid;
        if stable == 0 {
            return (0, None);
        }
        // The tokenizer marks system/tools. Concurrent branches can also share the subsequent history.
        let marked = int_of(job.payload.fields.get("shared_prefix_tokens"))
            .filter(|&n| n > 0)
            .map_or(0, |n| stable.min(n as usize) / grid * grid);
        let cut = self.waiting.iter().map(|other| common_rows(job, other, stable, grid)).max().unwrap_or(0);
        if cut > marked {
            (cut, Some(cut))
        } else {
            // A private frontier stays in the producer's slot until close. Only shared marks
            // can supply a portable snapshot while that slot is busy.
            (marked, None)
        }
    }

    pub(super) fn wait_for_prefix(&mut self, job: &Arc<SchedJob>) -> bool {
        let Some(grid) = self.prefix_grid else { return false };
        // Request IDs never repeat. A cancelled producer disappears before the next admission pass.
        if let Some(entry) = self.prefix_waits.get(&job.key()).and_then(|id| self.active.get(id)) {
            return !entry.ready && entry.prefilled < entry.prefix_cut as i64;
        }
        for (&id, entry) in &self.active {
            let cut = entry.prefix_cut;
            if cut > 0 && !entry.ready && entry.prefilled < cut as i64 && common_rows(&entry.job, job, cut, grid) == cut {
                self.prefix_waits.insert(job.key(), id);
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyval::ints;
    use proptest::prelude::*;

    #[test]
    fn incompatible_turns_never_wait_for_a_prefix() {
        let request = crate::dict! {"ids" => ints(&[1, 2, 3, 4, 5]), "max_tokens" => 1_i64};
        let a = SchedJob::new(request.clone());
        for (key, value) in [
            ("images", Value::List(vec![Value::Int(1)])),
            ("cache_control", Value::Str("refresh".into())),
            ("tenant", Value::Str("b".repeat(64))),
            ("model", Value::Str("other".into())),
            ("exact", Value::Bool(true)),
            ("spec", Value::Int(3)),
            ("mtp_prefix", Value::Int(32)),
        ] {
            let mut other = request.clone();
            other.insert(key.into(), value);
            assert_eq!(common_rows(&a, &SchedJob::new(other), 4, 2), 0, "{key}");
        }
    }

    proptest! {
        #[test]
        fn shared_cut_stops_before_either_private_suffix(
            grid in 1usize..32, common in 0usize..128, extra in 0usize..48, bound in 0usize..192
        ) {
            let a = SchedJob::new(crate::dict! {"ids" => ints(&vec![1;common+extra])});
            let mut right = vec![1;common];
            right.push(2);
            let b = SchedJob::new(crate::dict! {"ids" => ints(&right)});
            let cut = common_rows(&a, &b, bound, grid);
            let expected = (0..=common.min(bound)).rev().find(|&i| i < common+extra && i%grid==0).unwrap_or(0);
            prop_assert_eq!(cut,expected);
            prop_assert_eq!(cut,common_rows(&b,&a,bound,grid));
        }
    }
}

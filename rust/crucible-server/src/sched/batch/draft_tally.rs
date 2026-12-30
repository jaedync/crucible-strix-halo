//! DSpark emits the accepted prefix followed by one correction or bonus. A
//! matching stop token can end the final prefix without the extra token. The
//! plugin reports aggregate acceptance but not draft lengths or rejected IDs.
use crate::draft_capture::stats::{K, ROWS_MAX};
use crate::pyval::ints;
use crucible_chat::{Dict, Value};
use std::collections::BTreeMap;

#[derive(Clone, Default)]
pub(in crate::sched) struct DraftTally {
    rounds: i64,
    accepted: i64,
    hist: [i64; K + 1],
    last: Option<(i64, usize)>,
    detail: Option<BTreeMap<(i64, usize), i64>>,
    cut: i64,
}

impl super::LiveRequest {
    // The first token of a speculative step carries cumulative counters for this lease only.
    pub(super) fn inherit_drafts(&mut self) {
        let Some(Value::Dict(live)) = self.job.turn_get("draft_live") else { return };
        let counts = crate::metrics_draft::ENGINE_DRAFT_FIELDS.map(|k| super::int_of(live.get(k)));
        if let [Some(proposed), Some(accepted), Some(steps)] = counts {
            self.prior_drafts = Some([proposed, accepted, steps]);
        }
    }

    pub(super) fn finish_lease_drafts(&self, done: &mut Dict) {
        use crate::metrics_draft::{DRAFT_LIST_FIELDS, DRAFT_WIDE_LISTS, ENGINE_DRAFT_FIELDS};
        let Some(prior) = self.prior_drafts else { return };
        // A lease can end in prefill without drafting again.
        if ENGINE_DRAFT_FIELDS.iter().all(|key| !done.contains_key(*key)) {
            for (key, count) in ENGINE_DRAFT_FIELDS.into_iter().zip(prior) {
                done.insert(key.into(), Value::Int(count));
            }
        } else {
            self.include_prior_drafts(done);
        }
        if prior == [0; 3] {
            return;
        }
        // QSA only publishes these distributions on done. A final-lease histogram cannot
        // describe the accumulated totals. DSpark rebuilds its accepted positions below.
        for (key, _) in DRAFT_LIST_FIELDS.into_iter().chain(DRAFT_WIDE_LISTS) {
            done.shift_remove(key);
        }
        for key in [
            "draft_accepted_hist",
            "draft_passes",
            "draft_ms",
            "draft_lookup_rounds",
            "draft_tally",
            "draft_miss",
            "draft_detail_cut",
        ] {
            done.shift_remove(key);
        }
    }

    pub(super) fn include_prior_drafts(&self, event: &mut Dict) {
        let Some(prior) = self.prior_drafts else { return };
        for (key, base) in crate::metrics_draft::ENGINE_DRAFT_FIELDS.into_iter().zip(prior) {
            if let Some(Value::Int(n)) = event.get_mut(key) {
                *n = n.saturating_add(base);
            }
        }
    }
}

impl DraftTally {
    pub(super) fn new(detail: bool) -> Self {
        Self { detail: detail.then(BTreeMap::new), ..Default::default() }
    }

    fn count(&mut self, id: i64, pos: usize) {
        let Some(rows) = &mut self.detail else { return };
        if let Some(count) = rows.get_mut(&(id, pos)) {
            *count += 1;
        } else if rows.len() < ROWS_MAX {
            rows.insert((id, pos), 1);
        } else {
            self.cut += 1;
        }
    }

    pub(super) fn round(&mut self, tokens: &[i64]) {
        let Some((&last, prefix)) = tokens.split_last() else { return };
        if prefix.len() > K {
            self.last = None;
            self.rounds = -1;
            return;
        }
        if self.rounds < 0 {
            return;
        }
        self.rounds += 1;
        self.accepted += prefix.len() as i64;
        self.hist[prefix.len()] += 1;
        self.last = Some((last, prefix.len()));
        if self.detail.is_some() {
            for (i, &id) in prefix.iter().enumerate() {
                self.count(id, i + 1);
            }
        }
    }

    /// Do not substitute requested depth for actual proposals: confidence, grammar
    /// and the KV pool can all shorten a round. Omit inconsistent observations.
    pub(super) fn finish(mut self, done: &mut Dict, depth: i64) -> Option<Value> {
        if done.contains_key("draft_pos_accepted") || done.contains_key("draft_tally") {
            return None;
        }
        let count = |key: &str| match done.get(key) {
            Some(Value::Int(n)) if *n >= 0 => Some(*n),
            _ => None,
        };
        let steps = count("spec_steps")?;
        let proposals = count("draft_proposed")?;
        let total = count("draft_accepted")?;
        if !(1..=self.rounds).contains(&steps)
            || !(steps..=steps.checked_mul(depth)?).contains(&proposals)
            || total > proposals
        {
            return None;
        }
        let (last, n) = self.last?;
        match total - self.accepted {
            0 => {}
            1 if n < K && done.get("finish_reason").and_then(Value::as_str) == Some("stop") => {
                self.hist[n] -= 1;
                self.hist[n + 1] += 1;
                self.count(last, n + 1);
            }
            _ => return None,
        }
        // A root-only step emits one token but is absent from spec_steps.
        self.hist[0] -= self.rounds - steps;
        if self.hist[0] < 0 || total.checked_add(self.hist[0])? > proposals {
            return None;
        }
        let positions: [i64; K] = std::array::from_fn(|i| self.hist[i + 1..].iter().sum());
        if positions.iter().skip(depth as usize).any(|&n| n != 0) {
            return None;
        }
        done.insert("draft_pos_accepted".into(), ints(&positions));
        done.insert("draft_accepted_hist".into(), ints(&self.hist));
        let rows = self.detail?.into_iter().map(|((id, pos), n)| ints(&[id, pos as i64, n])).collect();
        let mut event = done.clone();
        event.insert("draft_accepted_tally".into(), Value::List(rows));
        event.insert("draft_detail_cut".into(), Value::Int(self.cut));
        Some(Value::Dict(event))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_chat::value::py_eq;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn dspark_tally_matches_variable_depth_prefixes(
            rounds in prop::collection::vec((0usize..=4, 0usize..=4), 1..64),
            stop_match in any::<bool>(),
        ) {
            let mut tally = DraftTally::new(true);
            let mut expected = [0; K];
            let mut hist = [0; K + 1];
            let mut proposed = 0i64;
            let mut steps = 0i64;
            let mut accepted = 0i64;
            for (i, &(depth, n)) in rounds.iter().enumerate() {
                let stop = stop_match && i + 1 == rounds.len() && depth > 0;
                let kept = n.min(depth).max(usize::from(stop));
                let ids = [7, 8, 9, 10, 11];
                tally.round(&ids[..kept + usize::from(!stop)]);
                if depth == 0 { continue; }
                steps += 1;
                proposed += depth as i64;
                accepted += kept as i64;
                hist[kept] += 1;
                for slot in &mut expected[..kept] { *slot += 1; }
            }
            let mut done = crate::dict! {"spec_steps" => steps, "draft_proposed" => proposed,
                "draft_accepted" => accepted, "finish_reason" => if stop_match { "stop" } else { "length" }};
            let private = tally.finish(&mut done, 4);
            if steps > 0 {
                prop_assert!(py_eq(&done["draft_pos_accepted"], &ints(&expected)));
                prop_assert!(py_eq(&done["draft_accepted_hist"], &ints(&hist)));
                let rows = private.unwrap();
                let rows = rows.get("draft_accepted_tally").unwrap().as_list().unwrap();
                for (i, &n) in expected.iter().enumerate().filter(|(_, n)| **n > 0) {
                    prop_assert!(py_eq(&rows[i], &ints(&[7 + i as i64, 1 + i as i64, n])));
                }
            } else {
                prop_assert!(private.is_none());
                prop_assert!(!done.contains_key("draft_pos_accepted"));
            }
        }
    }

    #[test]
    fn r1_dspark_tally_rejects_a_total_that_overflows_with_misses() {
        let mut tally = DraftTally { rounds: i64::MAX, accepted: i64::MAX, last: Some((1, 0)), ..Default::default() };
        tally.hist[0] = 1;
        let mut done =
            crate::dict! {"spec_steps" => i64::MAX, "draft_proposed" => i64::MAX, "draft_accepted" => i64::MAX};
        assert!(tally.finish(&mut done, 1).is_none());
        assert!(!done.contains_key("draft_pos_accepted"));
    }

    #[test]
    fn dspark_tally_preserves_engine_detail_and_rejects_inconsistent_totals() {
        let mut tally = DraftTally::new(true);
        tally.round(&[1, 2, 3]);
        for (key, value) in [
            ("draft_accepted", Value::Int(1)),
            ("spec_steps", Value::Int(2)),
            ("draft_proposed", Value::Int(5)),
            ("draft_accepted", Value::Bool(true)),
            ("draft_tally", Value::List(vec![])),
            ("draft_pos_accepted", ints(&[9; K])),
        ] {
            let mut done = crate::dict! {"spec_steps" => 1i64, "draft_proposed" => 4i64, "draft_accepted" => 2i64};
            done.insert(key.into(), value);
            let before = done.clone();
            assert!(tally.clone().finish(&mut done, 4).is_none());
            assert!(py_eq(&Value::Dict(done), &Value::Dict(before)));
        }
    }

    #[test]
    fn dspark_tally_caps_private_detail_without_truncating_totals() {
        let mut tally = DraftTally::new(true);
        let n = ROWS_MAX as i64 + 3;
        for id in 0..n {
            tally.round(&[id, 0]);
        }
        let mut done = crate::dict! {"spec_steps" => n, "draft_proposed" => n, "draft_accepted" => n};
        let private = tally.finish(&mut done, 4).unwrap();
        assert_eq!(private.get("draft_accepted_tally").unwrap().as_list().unwrap().len(), ROWS_MAX);
        assert!(matches!(private.get("draft_detail_cut"), Some(Value::Int(3))));
        assert!(py_eq(&done["draft_pos_accepted"], &ints(&[n, 0, 0, 0, 0, 0, 0])));
    }
}

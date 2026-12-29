//! Accepted prefixes only. DSpark does not expose rejected IDs or proposal lengths,
//! so its tables must stay separate from the full tested/accepted ratios.
use super::{int_vec, nonneg_int, K, ROWS_MAX, TOKEN_IDS_MAX};
use crate::pyval::ints;
use crucible_chat::{Dict, Value};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Acceptance {
    proposed: i64,
    accepted: i64,
    hist: [i64; K + 1],
    tok: BTreeMap<i64, [i64; K]>,
}

impl Acceptance {
    pub(super) fn to_value(&self) -> Value {
        let tok: Dict = self.tok.iter().map(|(k, row)| (k.to_string(), ints(row))).collect();
        Value::Dict(crate::dict! {"proposed" => self.proposed, "accepted" => self.accepted,
        "accepted_hist" => ints(&self.hist), "tok" => tok})
    }

    pub(super) fn load(value: &Value, vocab: i64) -> Option<Self> {
        let d = value.as_dict()?;
        let proposed = nonneg_int(d.get("proposed"))?;
        let accepted = nonneg_int(d.get("accepted"))?;
        let hist = int_vec(d.get("accepted_hist"))?;
        let rows = d.get("tok")?.as_dict()?;
        if d.len() != 4 || accepted > proposed || rows.len() > TOKEN_IDS_MAX {
            return None;
        }
        let mut tok = BTreeMap::new();
        for (key, row) in rows {
            let id: i64 = key.parse().ok()?;
            if !(0..vocab).contains(&id) || id.to_string() != *key {
                return None;
            }
            tok.insert(id, int_vec(Some(row))?);
        }
        Some(Self { proposed, accepted, hist, tok })
    }

    pub(super) fn merge(&mut self, other: &Self, limit: usize) -> i64 {
        self.proposed = self.proposed.saturating_add(other.proposed);
        self.accepted = self.accepted.saturating_add(other.accepted);
        for (dst, n) in self.hist.iter_mut().zip(other.hist) {
            *dst = dst.saturating_add(n);
        }
        let mut cut = 0;
        for (&id, row) in &other.tok {
            if self.tok.len() >= limit && !self.tok.contains_key(&id) {
                cut = row.iter().copied().fold(cut, i64::saturating_add);
                continue;
            }
            let dst = self.tok.entry(id).or_insert([0; K]);
            for (slot, n) in dst.iter_mut().zip(row) {
                *slot = slot.saturating_add(*n);
            }
        }
        cut
    }
}

pub(super) struct AcceptedDetail {
    pub counts: Acceptance,
    pub cut: i64,
    pub rounds: i64,
    pub tokens: i64,
}

pub(super) fn parse(event: &Value, vocab: i64) -> Option<AcceptedDetail> {
    let d = event.as_dict()?;
    let rows = d.get("draft_accepted_tally")?.as_list()?;
    let proposed = nonneg_int(d.get("draft_proposed"))?;
    let accepted = nonneg_int(d.get("draft_accepted"))?;
    let hist = int_vec::<{ K + 1 }>(d.get("draft_accepted_hist"))?;
    let rounds = nonneg_int(d.get("spec_steps"))?;
    let tokens = nonneg_int(d.get("completion_tokens"))?;
    let cut = nonneg_int(d.get("draft_detail_cut"))?;
    if rows.len() > ROWS_MAX
        || accepted > proposed
        || accepted > tokens
        || rounds == 0
        || rounds > tokens
        || proposed < rounds
        || proposed > rounds.checked_mul(K as i64)?
        || hist.iter().try_fold(0i64, |n, &x| n.checked_add(x))? != rounds
    {
        return None;
    }
    let mut available: [i64; K] = std::array::from_fn(|i| hist[i + 1..].iter().sum());
    let mut total = cut;
    let mut tok = BTreeMap::new();
    for row in rows {
        let [id, pos, n] = int_vec(Some(row))?;
        if id >= vocab || !(1..=K as i64).contains(&pos) || n == 0 {
            return None;
        }
        total = total.checked_add(n)?;
        let slot = &mut tok.entry(id).or_insert([0; K])[pos as usize - 1];
        available[pos as usize - 1] -= n;
        if *slot != 0 || available[pos as usize - 1] < 0 {
            return None;
        }
        *slot = n;
    }
    let weighted: i128 = hist.iter().enumerate().map(|(i, &n)| i as i128 * i128::from(n)).sum();
    (total == accepted && weighted == i128::from(accepted)).then_some(AcceptedDetail {
        counts: Acceptance { proposed, accepted, hist, tok },
        cut,
        rounds,
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r1_dspark_detail_cut_saturates_within_and_across_rows() {
        let mut other = Acceptance::default();
        other.tok.insert(1, [i64::MAX; K]);
        other.tok.insert(2, [1; K]);
        assert_eq!(Acceptance::default().merge(&other, 0), i64::MAX);
    }
}

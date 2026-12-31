//! The token bytes to rank table of the BPE.
use super::Rank;
use crate::fold_hasher::FoldHasher;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;

pub(super) struct Vocabulary {
    /// The keys come from the vocabulary file and a lookup never inserts, so request text cannot make this table
    /// degenerate.
    ranks: HashMap<Vec<u8>, Rank, BuildHasherDefault<FoldHasher>>,
    /// The rank of each two-byte token (Rank::MAX: none), for the first pass of a merge.
    pairs: Box<[Rank]>,
}

impl Vocabulary {
    pub(super) fn new(ranks: HashMap<Vec<u8>, Rank>) -> Self {
        let mut pairs = vec![Rank::MAX; 1 << 16].into_boxed_slice();
        for (token, rank) in &ranks {
            if let [a, b] = token[..] {
                pairs[usize::from(u16::from_le_bytes([a, b]))] = *rank;
            }
        }
        Self { ranks: ranks.into_iter().collect(), pairs }
    }

    #[inline]
    pub(super) fn get(&self, token: &[u8]) -> Option<Rank> {
        self.ranks.get(token).copied()
    }

    /// The rank of a token, or Rank::MAX when the vocabulary does not hold it.
    #[inline]
    pub(super) fn rank(&self, token: &[u8]) -> Rank {
        match token {
            [a, b] => self.pairs[usize::from(u16::from_le_bytes([*a, *b]))],
            _ => self.get(token).unwrap_or(Rank::MAX),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn lookups_equal_a_plain_map(
            tokens in prop::collection::hash_map(prop::collection::vec(0u8..4, 1..20), prop_oneof![any::<u32>(), Just(Rank::MAX)], 0..80),
            probes in prop::collection::vec(prop::collection::vec(0u8..4, 0..20), 0..80),
        ) {
            let vocabulary = Vocabulary::new(tokens.clone());
            for token in tokens.keys().chain(&probes) {
                prop_assert_eq!(vocabulary.get(token), tokens.get(token).copied());
                prop_assert_eq!(vocabulary.rank(token), tokens.get(token).copied().unwrap_or(Rank::MAX));
            }
        }
    }
}

//! A multiply-and-fold hash for short keys, where the default SipHash costs more than the rest of a lookup. It does not
//! resist chosen collisions: use it only for keys that a client cannot choose, or start it from a secret seed.
use std::hash::Hasher;

#[derive(Default)]
pub(crate) struct FoldHasher(u64);

impl FoldHasher {
    pub(crate) fn with_seed(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn mix(&mut self, word: u64) {
        let product = u128::from(self.0 ^ word ^ 0x9e37_79b9_7f4a_7c15) * 0xd6e8_feb8_6659_fd93;
        self.0 = (product as u64) ^ ((product >> 64) as u64);
    }
}

/// One to seven bytes as a little-endian word. Two reads can overlap: they put equal bits in equal places.
#[inline]
fn tail_word(tail: &[u8]) -> u64 {
    let len = tail.len();
    match (tail.first_chunk::<4>(), tail.last_chunk::<4>()) {
        (Some(low), Some(high)) => {
            u64::from(u32::from_le_bytes(*low)) | (u64::from(u32::from_le_bytes(*high)) << (8 * (len - 4)))
        }
        _ => {
            let byte = |at: usize| u64::from(tail[at]) << (8 * at);
            byte(0) | byte(len / 2) | byte(len - 1)
        }
    }
}

impl Hasher for FoldHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            self.mix(u64::from_le_bytes(*word));
        }
        if !tail.is_empty() {
            self.mix(tail_word(tail));
        }
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.mix(value as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tail_word_has_each_byte_at_its_place() {
        let bytes: [u8; 7] = [0x81, 0x02, 0xf3, 0x44, 0x05, 0xff, 0x10];
        for len in 1..=bytes.len() {
            let mut word = [0; 8];
            word[..len].copy_from_slice(&bytes[..len]);
            assert_eq!(tail_word(&bytes[..len]), u64::from_le_bytes(word), "{len} bytes");
        }
    }
}

//! The AVX2 path must give the bytes, and the refusals, of the scalar decoder.
use super::*;
use proptest::prelude::*;

const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn check(payload: &str) {
    assert_eq!(b64decode(payload), decode_with(payload, None), "{payload:?}");
}

#[test]
fn every_byte_at_every_place_of_a_block() {
    for at in 0..2 * BLOCK {
        for byte in 0u8..128 {
            let mut text: Vec<u8> = ALPHABET.iter().cycle().skip(at).take(3 * BLOCK + 4).copied().collect();
            text[at] = byte;
            check(std::str::from_utf8(&text).expect("ascii"));
        }
    }
}

#[test]
fn every_length_keeps_its_end() {
    for len in 0..=4 * BLOCK {
        let text: String = ALPHABET.iter().rev().cycle().take(len).map(|&c| char::from(c)).collect();
        for end in ["", "=", "==", "===", "\n", "=\n=", "é"] {
            check(&format!("{text}{end}"));
            check(&format!("{end}{text}"));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]
    #[test]
    fn lines_pads_and_junk(
        parts in proptest::collection::vec(("[A-Za-z0-9+/]{0,90}", "[=\\r\\n _\\-.\\x00-\\x7f]{0,3}"), 0..6)
    ) {
        let payload: String = parts.iter().flat_map(|(data, junk)| [data.as_str(), junk.as_str()]).collect();
        prop_assert_eq!(b64decode(&payload), decode_with(&payload, None));
    }

    #[test]
    fn encoded_bytes_come_back(bytes in proptest::collection::vec(any::<u8>(), 0..600)) {
        use base64::Engine as _;
        let text = base64::engine::general_purpose::STANDARD.encode(&bytes);
        prop_assert_eq!(b64decode(&text), Some(bytes));
    }
}

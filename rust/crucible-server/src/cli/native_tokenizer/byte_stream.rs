//! Incremental decoding for the HF ByteLevel decoder. It concatenates bytes before UTF-8
//! conversion. A complete prefix can never change when another token arrives.
use super::HfTokenizer;

#[derive(Default)]
pub(super) struct ByteStream {
    bytes: Vec<u8>,
    held: String,
}

// The ByteLevel alphabet leaves printable bytes in place. It maps the other bytes,
// in increasing order, to consecutive code points from U+0100.
fn byte(c: char) -> Option<u8> {
    match c as u32 {
        n @ (33..=126 | 161..=172 | 174..=255) => Some(n as u8),
        n @ 256..=288 => Some((n - 256) as u8),
        n @ 289..=322 => Some((n - 289 + 127) as u8),
        323 => Some(173),
        _ => None,
    }
}

impl ByteStream {
    pub(super) fn step(&mut self, tokenizer: &HfTokenizer, id: u32) -> String {
        let Some(token) = tokenizer.id_to_token(id) else { return String::new() };
        self.push(&token)
    }

    fn push(&mut self, token: &str) -> String {
        let start = self.bytes.len();
        for c in token.chars() {
            if let Some(b) = byte(c) {
                self.bytes.push(b);
            } else {
                // An added token outside the alphabet is literal UTF-8 in its entirety.
                self.bytes.truncate(start);
                self.bytes.extend_from_slice(token.as_bytes());
                break;
            }
        }
        let mut rest = self.bytes.as_slice();
        while !rest.is_empty() {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.held.push_str(text);
                    rest = &[];
                }
                Err(error) => {
                    let (valid, tail) = rest.split_at(error.valid_up_to());
                    self.held.push_str(std::str::from_utf8(valid).expect("validated prefix"));
                    rest = tail;
                    let Some(len) = error.error_len() else { break };
                    self.held.push(char::REPLACEMENT_CHARACTER);
                    rest = &tail[len..];
                }
            }
        }
        self.bytes.drain(..self.bytes.len() - rest.len());
        // step_decode_stream withholds the whole delta if the lossy decode ends in U+FFFD,
        // even for a literal U+FFFD. Keep only an incomplete code point in the byte buffer.
        if self.bytes.is_empty() && !self.held.ends_with(char::REPLACEMENT_CHARACTER) {
            std::mem::take(&mut self.held)
        } else {
            String::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_chat::tokenizers::{pre_tokenizers::byte_level::ByteLevel, Decoder};
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn chunks_match_hf(symbols in prop::collection::vec(0..260usize, 0..96)) {
            let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
            alphabet.sort();
            let mut alphabet: Vec<_> = alphabet.into_iter().map(|c| c.to_string()).collect();
            alphabet.extend(["é🚲", "\u{fffd}", "abcĊ", "Ã©"].map(String::from));
            let mut state = ByteStream::default();
            let mut tokens = vec![];
            let mut sent = String::new();
            for symbol in symbols {
                tokens.push(alphabet[symbol].clone());
                let decoded = ByteLevel::default().decode(tokens.clone()).unwrap();
                let piece = state.push(&alphabet[symbol]);
                if decoded.ends_with(char::REPLACEMENT_CHARACTER) {
                    prop_assert!(piece.is_empty());
                } else {
                    sent.push_str(&piece);
                    prop_assert_eq!(&sent, &decoded);
                }
                prop_assert!(state.bytes.len() <= 3);
            }
        }
    }
}

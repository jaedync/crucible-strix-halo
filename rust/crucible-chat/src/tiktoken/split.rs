//! The two split patterns of the served vocabularies as direct character scans. The regex engine takes most of the
//! encode time, because the `\s+(?!\S)` lookahead puts the whole alternation on the backtracking path. A scan gives the
//! same pieces: the tests compare it with the regex. Any other pattern keeps the regex.
//!
//! The patterns and the split step are those of openai/tiktoken (MIT, https://github.com/openai/tiktoken), with the
//! changes that the Qwen4 and Tekken vocabularies make to the patterns.
use crate::tokenizer::QWEN4_PAT_STR;
use regex::Regex;
use std::cell::Cell;
use std::sync::OnceLock;

/// The n4-v6 pattern of tekken.json after nemochonk.rs groups its numbers into whole runs.
pub(super) const TEKKEN_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
    r"\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// The regex engine fails on a very long run, for example of whitespace (its stack limit), also when the piece is only
/// the start of that run. A scan that reads more than this takes the regex, so that its result and its error stay the
/// same.
pub(super) const MAX_SCANNED_BYTES: usize = 32 << 10;

const LOWER: u8 = 1;
const UPPER: u8 = 2;
/// \p{Lm} and \p{Lo}: letters without case, which both halves of the Tekken word pattern take.
const UNCASED: u8 = 4;
const MARK: u8 = 8;
const NUMBER: u8 = 16;
const SPACE: u8 = 32;
/// \r and \n (they are SPACE too).
const NEWLINE: u8 = 64;
const LETTER: u8 = LOWER | UPPER | UNCASED;
const WORD: u8 = LETTER | MARK;

const ASCII: [u8; 128] = {
    let mut table = [0; 128];
    let mut c = 0;
    while c < 128 {
        table[c] = match c as u8 {
            b'a'..=b'z' => LOWER,
            b'A'..=b'Z' => UPPER,
            b'0'..=b'9' => NUMBER,
            b'\r' | b'\n' => SPACE | NEWLINE,
            b' ' | 9 | 11 | 12 => SPACE,
            _ => 0,
        };
        c += 1;
    }
    table
};

const BLOCK_CHARS: u32 = 256;
const BLOCKS: usize = (char::MAX as usize + 1) / BLOCK_CHARS as usize;
type Block = Box<[u8; BLOCK_CHARS as usize]>;

fn class_patterns() -> &'static [(u8, Regex)] {
    static CLASSES: OnceLock<Vec<(u8, Regex)>> = OnceLock::new();
    CLASSES.get_or_init(|| {
        [
            (LOWER, r"\p{Ll}+"),
            (UPPER, r"[\p{Lu}\p{Lt}]+"),
            (UNCASED, r"[\p{Lm}\p{Lo}]+"),
            (MARK, r"\p{M}+"),
            (NUMBER, r"\p{N}+"),
            (SPACE, r"\s+"),
            (NEWLINE, r"[\r\n]+"),
        ]
        .map(|(class, pattern)| (class, Regex::new(pattern).expect("a fixed class pattern")))
        .into()
    })
}

/// The classes of the 256 characters of one block, read from the regex crate so that both use one Unicode version.
fn build_block(block: u32) -> Block {
    let first = block * BLOCK_CHARS;
    let chars: String = (first..first + BLOCK_CHARS).filter_map(char::from_u32).collect();
    let mut table = Box::new([0; BLOCK_CHARS as usize]);
    for (class, pattern) in class_patterns() {
        for run in pattern.find_iter(&chars) {
            for c in run.as_str().chars() {
                table[(u32::from(c) - first) as usize] |= class;
            }
        }
    }
    table
}

fn class_of(c: char) -> u8 {
    static TABLES: [OnceLock<Block>; BLOCKS] = [const { OnceLock::new() }; BLOCKS];
    let code = u32::from(c);
    if let Some(class) = ASCII.get(code as usize) {
        return *class;
    }
    let block = code / BLOCK_CHARS;
    TABLES[block as usize].get_or_init(|| build_block(block))[(code % BLOCK_CHARS) as usize]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Splitter {
    Qwen4,
    Tekken,
}

struct Scan<'a> {
    text: &'a str,
    /// The end of the longest run that the scan read past its piece.
    read_to: Cell<usize>,
}

impl Scan<'_> {
    /// The class and the end of the character at a byte offset; None at the end of the text.
    #[inline]
    fn char_at(&self, at: usize) -> Option<(u8, usize)> {
        let byte = *self.text.as_bytes().get(at)?;
        if byte < 128 {
            return Some((ASCII[usize::from(byte)], at + 1));
        }
        let c = self.text[at..].chars().next()?;
        Some((class_of(c), at + c.len_utf8()))
    }

    /// The end of the run of characters that take holds for.
    #[inline]
    fn run(&self, mut at: usize, take: impl Fn(u8) -> bool) -> usize {
        while let Some((class, next)) = self.char_at(at) {
            if !take(class) {
                break;
            }
            at = next;
        }
        at
    }

    /// (?i:'s|'t|'re|'ve|'m|'ll|'d) at an apostrophe. U+017F (long s) folds to s.
    fn contraction(&self, at: usize) -> Option<usize> {
        let rest = &self.text.as_bytes()[at + 1..];
        let lower = |i: usize| rest.get(i).map(u8::to_ascii_lowercase);
        match (lower(0)?, lower(1)) {
            (b's' | b't' | b'm' | b'd', _) => Some(at + 2),
            (b'r' | b'v', Some(b'e')) | (b'l', Some(b'l')) | (0xc5, Some(0xbf)) => Some(at + 3),
            _ => None,
        }
    }

    /// \s*[\r\n]+|\s+(?!\S)|\s+ at a whitespace character.
    fn whitespace(&self, start: usize) -> usize {
        let (mut at, mut last, mut newline_end) = (start, start, None);
        while let Some((class, next)) = self.char_at(at) {
            if class & SPACE == 0 {
                break;
            }
            if class & NEWLINE != 0 {
                newline_end = Some(next);
            }
            last = at;
            at = next;
        }
        self.read_to.set(at);
        match newline_end {
            Some(end) => end,
            // The last space before a word goes with the word, unless it is the whole run.
            None if at < self.text.len() && last > start => last,
            None => at,
        }
    }

    fn qwen4_end(&self, start: usize) -> Option<usize> {
        let (class, next) = self.char_at(start)?;
        if class & WORD != 0 {
            return Some(self.run(next, |c| c & WORD != 0));
        }
        if class & NUMBER != 0 {
            return Some(next);
        }
        let byte = self.text.as_bytes()[start];
        if byte == b'\'' {
            if let Some(end) = self.contraction(start) {
                return Some(end);
            }
        }
        if class & NEWLINE == 0 && self.char_at(next).is_some_and(|(c, _)| c & WORD != 0) {
            return Some(self.run(next, |c| c & WORD != 0));
        }
        let symbol = |c: u8| c & (SPACE | WORD | NUMBER) == 0;
        if symbol(class) || (byte == b' ' && self.char_at(next).is_some_and(|(c, _)| symbol(c))) {
            return Some(self.run(self.run(next, symbol), |c| c & NEWLINE != 0));
        }
        Some(self.whitespace(start))
    }

    /// U*W+ at an offset, where U is upper case or uncased and W is lower case or uncased. Err: the end of a run of
    /// only upper case, which the second word alternative takes.
    fn tekken_word(&self, start: usize) -> Result<usize, usize> {
        let (mut at, mut shared_end) = (start, None);
        while let Some((class, next)) = self.char_at(at) {
            if class & LOWER != 0 {
                return Ok(self.run(next, |c| c & (LOWER | UNCASED | MARK) != 0));
            }
            if class & WORD == 0 {
                break;
            }
            if class & (UNCASED | MARK) != 0 {
                shared_end = Some(next);
            }
            at = next;
        }
        self.read_to.set(at);
        shared_end.ok_or(at)
    }

    fn tekken_end(&self, start: usize) -> Option<usize> {
        let (class, next) = self.char_at(start)?;
        if class & LETTER != 0 {
            return Some(self.tekken_word(start).unwrap_or_else(|end| end));
        }
        if class & NUMBER != 0 {
            return Some(self.run(next, |c| c & NUMBER != 0));
        }
        if class & NEWLINE == 0 {
            match (self.tekken_word(next), class & MARK != 0) {
                (Ok(end), _) => return Some(end),
                // A mark is a word by itself, and the first alternative takes it before the second one runs.
                (Err(_), true) => return Some(next),
                (Err(end), false) if end > next => return Some(end),
                (Err(_), false) => {}
            }
        }
        let symbol = |c: u8| c & (SPACE | LETTER | NUMBER) == 0;
        let spaced = self.text.as_bytes()[start] == b' ' && self.char_at(next).is_some_and(|(c, _)| symbol(c));
        if symbol(class) || spaced {
            let mut end = self.run(next, symbol);
            while matches!(self.text.as_bytes().get(end), Some(b'\r' | b'\n' | b'/')) {
                end += 1;
            }
            return Some(end);
        }
        Some(self.whitespace(start))
    }
}

impl Splitter {
    pub(super) fn of_pattern(pattern: &str) -> Option<Self> {
        let splitter = match pattern {
            QWEN4_PAT_STR => Self::Qwen4,
            TEKKEN_PATTERN => Self::Tekken,
            _ => return None,
        };
        // Compile these with the vocabulary, not in the first request.
        class_patterns();
        Some(splitter)
    }

    /// The end of the piece at a character boundary, and the end of the text that the scan read for it; None at the end
    /// of the text.
    pub(super) fn piece_end(self, text: &str, start: usize) -> Option<(usize, usize)> {
        let scan = Scan { text, read_to: Cell::new(start) };
        let end = match self {
            Self::Qwen4 => scan.qwen4_end(start),
            Self::Tekken => scan.tekken_end(start),
        }?;
        Some((end, scan.read_to.get().max(end)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const PATTERNS: [(Splitter, &str); 2] = [(Splitter::Qwen4, QWEN4_PAT_STR), (Splitter::Tekken, TEKKEN_PATTERN)];

    fn regexes() -> &'static [fancy_regex::Regex; 2] {
        static REGEXES: OnceLock<[fancy_regex::Regex; 2]> = OnceLock::new();
        REGEXES.get_or_init(|| PATTERNS.map(|(_, pattern)| fancy_regex::Regex::new(pattern).unwrap()))
    }

    fn assert_same_pieces(text: &str) {
        for ((splitter, _), regex) in PATTERNS.iter().zip(regexes()) {
            let expected: Vec<usize> = regex.find_iter(text).map(|piece| piece.unwrap().end()).collect();
            let mut ends = Vec::new();
            while let Some((end, _)) = splitter.piece_end(text, ends.last().copied().unwrap_or(0)) {
                ends.push(end);
            }
            assert_eq!(ends, expected, "{splitter:?} on {text:?}");
        }
    }

    #[test]
    fn only_the_two_known_patterns_have_a_scan() {
        for (splitter, pattern) in PATTERNS {
            assert_eq!(Splitter::of_pattern(pattern), Some(splitter));
        }
        assert_eq!(Splitter::of_pattern(r"\s+|\S+"), None);
    }

    #[test]
    fn ascii_table_has_the_classes_of_the_regex_crate() {
        assert_eq!(ASCII[..], build_block(0)[..128]);
    }

    #[test]
    fn every_character_splits_as_the_regex_does_in_each_context() {
        for block in 0..BLOCKS as u32 {
            let chars: Vec<char> = (block * 256..(block + 1) * 256).filter_map(char::from_u32).collect();
            let mut text: String = chars.iter().collect();
            // The neighbors of a character put it in each alternative; one character of each class is enough for that.
            let mut classes = Vec::new();
            for c in chars {
                if classes.contains(&class_of(c)) {
                    continue;
                }
                classes.push(class_of(c));
                text.push_str("\n ");
                for (left, right) in
                    [("a", "b"), ("A", "B"), (" ", "A"), (" ", "a"), ("!", "!"), ("1", "1"), ("'", "e")]
                {
                    text.push_str(left);
                    text.push(c);
                    text.push_str(right);
                }
                text.push(c);
                text.push(c);
                text.push_str("\n ");
            }
            assert_same_pieces(&text);
        }
    }

    #[test]
    fn fixed_texts_split_as_the_regex_does() {
        for text in [
            "",
            " ",
            "  ",
            "\n",
            " \n ",
            "\t\t\n\n  x",
            "a  b",
            "a  ",
            "it's IT'S it'ſ 'RE 're 'r 'lL 'l 've '",
            "a\u{301}b \u{301} \u{301}AB \u{301}Ab !\u{301}/",
            "ABCdef ABC ʰABC 中A 中文Ab Aʰb",
            "//\n/\r\n//a",
            " !!\n\n/ x",
            "12345 ٣٤٥ Ⅷ½",
            "\u{a0}a\u{2028}\u{3000}\u{3000}b",
            "fooBar\u{1c5}Baz 'S'T",
            "\r\n\r\n   \r  x",
        ] {
            assert_same_pieces(text);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 20_000, ..ProptestConfig::default() })]

        #[test]
        fn mixed_class_texts_split_as_the_regex_does(
            parts in prop::collection::vec(prop::sample::select(&[
                "a", "b", "s", "S", "t", "RE", "ve", "ll", "LL", "ſ", "A", "ß", "ʰ", "中", "文", "\u{1c5}", "\u{301}",
                "\u{20dd}", "1", "23", "٣", "Ⅷ", "½", " ", " ", "  ", "\t", "\n", "\r", "\r\n", "\u{a0}", "\u{2028}",
                "\u{3000}", "\u{85}", "'", "'", "!", "/", "/", ".", "_", "😀", "\u{200d}", "\u{e000}", "\0",
            ][..]), 0..24)
        ) {
            assert_same_pieces(&parts.concat());
        }

        #[test]
        fn random_texts_split_as_the_regex_does(text in any::<String>()) {
            assert_same_pieces(&text);
        }
    }
}

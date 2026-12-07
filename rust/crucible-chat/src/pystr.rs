//! Python str methods whose rules differ from Rust's: str.isspace (and so strip, lstrip, rstrip, split) counts
//! U+001C..U+001F as white space, and lengths and offsets count code points, not bytes.

/// str.isspace of one character (Unicode 16: bidirectional class WS, B or S, or category Zs).
pub fn is_space(c: char) -> bool {
    matches!(
        c,
        '\t'..='\r'
            | '\u{1c}'..='\u{20}'
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

pub fn lstrip(s: &str) -> &str {
    s.trim_start_matches(is_space)
}

pub fn rstrip(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// len(s): code points.
pub fn len(s: &str) -> usize {
    s.chars().count()
}

/// The byte offset of code point index n (s.len() past the end).
pub fn byte_at(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map_or(s.len(), |(i, _)| i)
}

/// The code point index of byte offset b (b on a character boundary).
pub fn char_at(s: &str, b: usize) -> usize {
    s[..b].chars().count()
}

/// s[a:b] in code points (Python slice with 0 <= a <= b).
pub fn slice(s: &str, a: usize, b: usize) -> &str {
    let start = byte_at(s, a);
    let end = byte_at(s, b);
    &s[start..end.max(start)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isspace_matches_python_16() {
        // The 29 code points of [c for c in range(0x110000) if chr(c).isspace()] in Python 3.14 (Unicode 16.0.0).
        let python: [u32; 29] = [
            0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
            0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
        ];
        let ours: Vec<u32> =
            (0..0x110000u32).filter_map(char::from_u32).filter(|c| is_space(*c)).map(|c| c as u32).collect();
        assert_eq!(ours, python);
        assert_eq!(strip("\u{1c} a\u{3000}"), "a");
    }
}

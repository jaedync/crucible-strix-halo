//! Lone UTF-16 surrogates in request text. Python's json.loads keeps a lone surrogate ("\ud800", or the raw bytes
//! that the surrogatepass decode of a body reads) in a str, and the server works on that str: an error text can name
//! it (json.dumps with ensure_ascii writes "\ud800" back), and a later .encode("utf-8") refuses it. A Rust String
//! cannot hold a surrogate, so a request body with one gets a block of 2048 code points that the body does not use:
//! surrogate U+D800+k stands as the character base+k. The block is per thread (the thread that serves the request), so
//! every writer of that thread can turn the stand-in back into the surrogate: the JSON writer with ensure_ascii
//! ([crate::pyjson::write_string]), the test RPC ([utf8_surrogatepass], [from_utf8_surrogatepass]) and the checks
//! where Python's encode raises ([has_surrogate]). Without a lone surrogate in the body, no block is active and nothing changes.
use std::cell::Cell;

/// The size of a block: U+D800..U+DFFF.
pub const BLOCK: u32 = 0x800;
const FIRST_SURROGATE: u32 = 0xD800;

thread_local! {
    static BASE: Cell<Option<u32>> = const { Cell::new(None) };
}

/// The base of the active block of this thread, if any.
pub fn active() -> Option<u32> {
    BASE.with(Cell::get)
}

/// Make base the active block of this thread (None: no block). Returns the block before.
pub fn set(base: Option<u32>) -> Option<u32> {
    BASE.with(|cell| cell.replace(base))
}

/// The block of one request: no block at the start, and the block before comes back at the end (drop).
pub struct Scope(Option<u32>);

impl Scope {
    pub fn request() -> Scope {
        Scope(set(None))
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        set(self.0);
    }
}

/// The blocks that can hold stand-ins, in the order of choice, each plane top down: planes 13 to 4 (unassigned, so
/// no text of a font or a model uses them), plane 15 (private use; icon fonts use its bottom), then plane 16 (private
/// use; content.rs takes its sentinels from the bottom of plane 16).
pub fn candidates() -> impl Iterator<Item = u32> {
    let plane = |p: u32| (0..0x10000 / BLOCK).rev().map(move |k| (p << 16) + k * BLOCK);
    (4..=13).rev().flat_map(plane).chain(plane(15)).chain(plane(16))
}

/// The block that holds a code point.
pub fn block_of(code: u32) -> u32 {
    code & !(BLOCK - 1)
}

/// The stand-in of a surrogate code unit (0xD800..=0xDFFF) in the block at base.
pub fn stand_in(unit: u32, base: u32) -> char {
    char::from_u32(base + (unit - FIRST_SURROGATE)).expect("a candidate block holds valid characters")
}

/// The surrogate code unit that c stands for in the active block, or None.
pub fn unit(c: char) -> Option<u32> {
    let code = c as u32;
    let base = active()?;
    (base..base + BLOCK).contains(&code).then(|| FIRST_SURROGATE + (code - base))
}

/// True when the text holds a stand-in of the active block: Python's text.encode("utf-8") raises UnicodeEncodeError.
pub fn has_surrogate(text: &str) -> bool {
    match active() {
        None => false,
        Some(base) => text.chars().any(|c| (base..base + BLOCK).contains(&(c as u32))),
    }
}

/// The code point that Python orders the character by (a stand-in orders as its surrogate).
pub fn py_code(c: char) -> u32 {
    unit(c).unwrap_or(c as u32)
}

/// Python's order of two str (code point order, a surrogate below U+E000).
pub fn py_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    a.chars().map(py_code).cmp(b.chars().map(py_code))
}

/// text.encode("utf-8", "surrogatepass"): each stand-in as the three bytes of its surrogate. The test RPC sends
/// these bytes, and json.loads(bytes) reads each surrogate back on its own. An escape would not do: json.loads joins
/// the escapes of a high and a low surrogate into one character, where Python's str can hold the two.
pub fn utf8_surrogatepass(text: &str) -> std::borrow::Cow<'_, [u8]> {
    if !has_surrogate(text) {
        return std::borrow::Cow::Borrowed(text.as_bytes());
    }
    let mut out = Vec::with_capacity(text.len());
    for c in text.chars() {
        match unit(c) {
            Some(u) => out.extend([0xE0 | (u >> 12) as u8, 0x80 | ((u >> 6) & 0x3F) as u8, 0x80 | (u & 0x3F) as u8]),
            None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
        }
    }
    std::borrow::Cow::Owned(out)
}

/// bytes.decode("utf-8", "surrogatepass") as code points: an encoded surrogate (ED A0..BF 80..BF) is its code unit;
/// any other fault gives None.
pub fn decode_utf8(b: &[u8]) -> Option<Vec<u32>> {
    let mut codes = Vec::with_capacity(b.len());
    let mut rest = b;
    loop {
        match std::str::from_utf8(rest) {
            Ok(text) => {
                codes.extend(text.chars().map(u32::from));
                return Some(codes);
            }
            Err(error) => {
                let (good, bad) = rest.split_at(error.valid_up_to());
                codes.extend(std::str::from_utf8(good).ok()?.chars().map(u32::from));
                match bad {
                    [0xED, second @ 0xA0..=0xBF, third @ 0x80..=0xBF, ..] => {
                        codes.push(0xD000 | (u32::from(second & 0x3F) << 6) | u32::from(third & 0x3F));
                        rest = &bad[3..];
                    }
                    _ => return None,
                }
            }
        }
    }
}

/// The inverse of [utf8_surrogatepass] under the active block: each encoded surrogate becomes its stand-in. None for
/// bytes that are not UTF-8, or that hold a surrogate when no block is active.
pub fn from_utf8_surrogatepass(bytes: Vec<u8>) -> Option<String> {
    let bytes = match String::from_utf8(bytes) {
        Ok(text) => return Some(text),
        Err(error) => error.into_bytes(),
    };
    let base = active()?;
    decode_utf8(&bytes)?
        .into_iter()
        .map(|code| if (0xD800..0xE000).contains(&code) { Some(stand_in(code, base)) } else { char::from_u32(code) })
        .collect()
}

/// True when JSON text can hold a surrogate escape ("\ud800" or "\uDC00"): only such a body needs a block.
pub fn may_hold_escape(text: &str) -> bool {
    text.as_bytes().windows(3).any(|w| w[0] == b'\\' && w[1] == b'u' && matches!(w.get(2), Some(b'd' | b'D')))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_maps_each_surrogate_and_back() {
        let _scope = Scope::request();
        assert_eq!(unit('\u{FF800}'), None, "no block is active at the start of a request");
        set(Some(0xFF800));
        assert_eq!(stand_in(0xD800, 0xFF800), '\u{FF800}');
        assert_eq!(stand_in(0xDFFF, 0xFF800), '\u{FFFFF}');
        assert_eq!(unit('\u{FF800}'), Some(0xD800));
        assert_eq!(unit('\u{FFFFF}'), Some(0xDFFF));
        assert_eq!(unit('\u{FF7FF}'), None);
        assert!(has_surrogate("a\u{FFC00}b"));
        assert!(!has_surrogate("a\u{10F800}b"));
        let encoded = utf8_surrogatepass("x\u{FF800}\u{FFC00}\u{1F600}");
        assert_eq!(&*encoded, b"x\xed\xa0\x80\xed\xb0\x80\xf0\x9f\x98\x80");
        assert_eq!(from_utf8_surrogatepass(encoded.into_owned()).as_deref(), Some("x\u{FF800}\u{FFC00}\u{1F600}"));
        assert_eq!(decode_utf8(b"\xed\xa0\xbd\xed\xb8\x80"), Some(vec![0xD83D, 0xDE00]));
        assert_eq!(decode_utf8(b"\xed\xa0"), None);
        set(None);
        assert_eq!(from_utf8_surrogatepass(b"\xed\xa0\x80".to_vec()), None, "no block: no stand-in");
        set(Some(0xFF800));
        assert_eq!(py_cmp("\u{FF800}", "\u{E000}"), std::cmp::Ordering::Less);
        assert_eq!(py_cmp("\u{FF800}", "z"), std::cmp::Ordering::Greater);
    }

    #[test]
    fn the_scope_ends_the_block() {
        {
            let _scope = Scope::request();
            set(Some(0xFF800));
            assert!(has_surrogate("\u{FF800}"));
        }
        assert_eq!(active(), None);
    }

    #[test]
    fn candidates_are_aligned_free_blocks() {
        let all: Vec<u32> = candidates().collect();
        // Unassigned planes first: no font or model output uses them (plane 15 holds icon fonts, for one).
        assert_eq!(all[0], 0xDF800);
        assert_eq!(all[10 * 32], 0xFF800);
        assert_eq!(all.len(), 12 * 32);
        assert!(all.iter().all(|b| b % BLOCK == 0 && char::from_u32(b + BLOCK - 1).is_some()));
        assert!(all.iter().all(|b| *b >= 0x40000));
    }

    #[test]
    fn only_surrogate_escapes_need_a_block() {
        assert!(may_hold_escape(r#"{"a": "\ud800"}"#));
        assert!(may_hold_escape(r#"{"a": "\uDC00"}"#));
        assert!(!may_hold_escape(r#"{"a": "\u00e9 d800"}"#));
    }
}

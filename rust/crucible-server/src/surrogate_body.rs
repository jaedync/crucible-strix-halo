//! The request body when it can hold a lone UTF-16 surrogate (crucible_chat::surrogates). http.py read_body calls
//! json.loads(raw), which decodes the bytes with "surrogatepass": a UTF-8 body can carry an encoded surrogate
//! (ED A0 80), a UTF-16 or UTF-32 body a lone code unit, and any body a "\ud800" escape. Each one stays in Python's str.
//! Here each one becomes its stand-in in a block that no other character of the body uses, and that block becomes the
//! active block of the thread.
use crucible_chat::pyjson::{self, LoadOptions};
use crucible_chat::surrogates;
use crucible_chat::Value;
use std::collections::BTreeSet;

/// The text of a body with the stand-ins of its raw surrogates in the block at base.
struct Decoded {
    text: String,
    /// The bytes held a surrogate.
    lone: bool,
    /// The blocks of the other characters from plane 4 up.
    blocks: BTreeSet<u32>,
}

impl Decoded {
    fn push(&mut self, code: u32, base: u32) -> Option<()> {
        if (0xD800..0xE000).contains(&code) {
            self.lone = true;
            self.text.push(surrogates::stand_in(code, base));
            return Some(());
        }
        if code >= 0x40000 {
            self.blocks.insert(surrogates::block_of(code));
        }
        self.text.push(char::from_u32(code)?);
        Some(())
    }
}

/// json.detect_encoding and the "surrogatepass" decode of json.loads(bytes) (api.rs decode_json_bytes without it).
fn decode(b: &[u8], base: u32) -> Option<Decoded> {
    let mut out = Decoded { text: String::with_capacity(b.len()), lone: false, blocks: BTreeSet::new() };
    let units16 = |data: &[u8], le: bool| -> Option<Vec<u32>> {
        if !data.len().is_multiple_of(2) {
            return None;
        }
        let units: Vec<u16> = data
            .chunks(2)
            .map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) })
            .collect();
        // A valid pair is one character; any other surrogate stays a unit.
        Some(
            char::decode_utf16(units)
                .map(|r| r.map(u32::from).unwrap_or_else(|e| u32::from(e.unpaired_surrogate())))
                .collect(),
        )
    };
    let units32 = |data: &[u8], le: bool| -> Option<Vec<u32>> {
        if !data.len().is_multiple_of(4) {
            return None;
        }
        let codes: Vec<u32> = data
            .chunks(4)
            .map(|c| {
                let bytes = [c[0], c[1], c[2], c[3]];
                if le {
                    u32::from_le_bytes(bytes)
                } else {
                    u32::from_be_bytes(bytes)
                }
            })
            .collect();
        codes.iter().all(|&c| c <= 0x10FFFF).then_some(codes)
    };
    let codes = if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        surrogates::decode_utf8(&b[3..])?
    } else if b.starts_with(&[0xFF, 0xFE, 0, 0]) || b.starts_with(&[0, 0, 0xFE, 0xFF]) {
        units32(&b[4..], b[0] == 0xFF)?
    } else if b.starts_with(&[0xFF, 0xFE]) || b.starts_with(&[0xFE, 0xFF]) {
        units16(&b[2..], b[0] == 0xFF)?
    } else if b.len() >= 4 && b[0] == 0 {
        if b[1] == 0 {
            units32(b, false)?
        } else {
            units16(b, false)?
        }
    } else if b.len() >= 4 && b[1] == 0 {
        if b[2] == 0 && b[3] == 0 {
            units32(b, true)?
        } else {
            units16(b, true)?
        }
    } else if b.len() == 2 && b[0] == 0 {
        units16(b, false)?
    } else if b.len() == 2 && b[1] == 0 {
        units16(b, true)?
    } else {
        surrogates::decode_utf8(b)?
    };
    for code in codes {
        out.push(code, base)?;
    }
    Some(out)
}

/// json.loads of a body that can hold a lone surrogate (options as api::parse_body gives them). With one, the block of
/// its stand-ins becomes the active block of this thread. None: Python refuses the body too, or every candidate block
/// holds a character of the body (then the body is refused, a documented gap: Python reads it).
pub fn parse(raw: &[u8], options: LoadOptions) -> Option<Value> {
    let mut base = surrogates::candidates().next()?;
    // The used blocks do not depend on base, so a second pass with a free block is the last.
    for _ in 0..2 {
        let decoded = decode(raw, base)?;
        let (value, report) = pyjson::loads_lone(&decoded.text, options, base).ok()?;
        if !decoded.lone && !report.lone {
            return Some(value);
        }
        let used: BTreeSet<u32> = decoded.blocks.union(&report.blocks).copied().collect();
        if !used.contains(&base) {
            surrogates::set(Some(base));
            return Some(value);
        }
        base = surrogates::candidates().find(|b| !used.contains(b))?;
    }
    None
}

#[cfg(test)]
mod tests {
    use crate::api::{parse_body, validate_request, ValidateOptions};
    use crucible_chat::pyjson::{dumps_with, DumpOptions};
    use crucible_chat::surrogates::{self, Scope};

    fn ascii(raw: &[u8]) -> String {
        let value = parse_body(raw).unwrap_or_else(|e| panic!("parse_body: {}", e.message));
        dumps_with(&value, &DumpOptions::python(true)).unwrap()
    }

    #[test]
    fn a_body_with_a_lone_surrogate_escape_reads_as_python_reads_it() {
        let _scope = Scope::request();
        assert_eq!(
            ascii(br#"{"\ud800": "a\uDC00", "b": "\ud83d\ude00"}"#),
            r#"{"\ud800": "a\udc00", "b": "\ud83d\ude00"}"#
        );
        assert_eq!(surrogates::active(), Some(0xDF800));
    }

    #[test]
    fn raw_surrogates_of_each_encoding_read_as_python_reads_them() {
        let utf16le: Vec<u8> = [0x22u16, 0xD800, 0x22].iter().flat_map(|u| u.to_le_bytes()).collect();
        let utf16be: Vec<u8> = [0x22u16, 0xDC00, 0x78, 0x22].iter().flat_map(|u| u.to_be_bytes()).collect();
        let pair16: Vec<u8> = [0x22u16, 0xD83D, 0xDE00, 0x22].iter().flat_map(|u| u.to_le_bytes()).collect();
        let utf32: Vec<u8> = [0x22u32, 0xD800, 0x22].iter().flat_map(|u| u.to_le_bytes()).collect();
        let cases: [(&[u8], &str); 8] = [
            (b"\"\xed\xa0\x80\"", r#""\ud800""#),
            (b"\"\xed\xa0\xbd\xed\xb8\x80\"", r#""\ud83d\ude00""#),
            (b"\xef\xbb\xbf\"\xed\xa0\x80\"", r#""\ud800""#),
            (&utf16le, r#""\ud800""#),
            (&utf16be, r#""\udc00x""#),
            (&pair16, r#""\ud83d\ude00""#),
            (&utf32, r#""\ud800""#),
            (b"\"\\ud83d\xed\xb8\x80\"", r#""\ud83d\ude00""#),
        ];
        for (raw, want) in cases {
            let _scope = Scope::request();
            assert_eq!(ascii(raw), want, "{raw:?}");
        }
        let _scope = Scope::request();
        assert!(parse_body(b"\"\xed\xa0\"").is_err(), "a cut surrogate is not UTF-8");
        assert!(parse_body(b"\"\xff\"").is_err());
        assert!(parse_body(b"\xed\xa0\x80").is_err(), "a surrogate outside a string is a syntax error");
    }

    #[test]
    fn a_body_without_a_lone_surrogate_gets_no_block() {
        let _scope = Scope::request();
        assert_eq!(ascii("{\"a\": \"\\ud83d\\ude00\u{DF800}\"}".as_bytes()), r#"{"a": "\ud83d\ude00\udb3e\udc00"}"#);
        assert_eq!(surrogates::active(), None);
    }

    #[test]
    fn a_block_that_the_body_uses_is_not_chosen() {
        let _scope = Scope::request();
        // U+DF800 (raw) and U+DF000 (an escaped pair) take the first two candidates.
        let raw = "{\"a\": \"\u{DF800}\\udb3c\\udc00\", \"\\ud800\": 1}";
        assert_eq!(ascii(raw.as_bytes()), r#"{"a": "\udb3e\udc00\udb3c\udc00", "\ud800": 1}"#);
        assert_eq!(surrogates::active(), Some(0xDF000 - 0x800));
    }

    #[test]
    fn a_body_that_uses_every_block_is_refused() {
        let _scope = Scope::request();
        let mut raw = String::from("[\"\\ud800\"");
        for base in surrogates::candidates() {
            raw.push_str(&format!(", \"{}\"", char::from_u32(base).unwrap()));
        }
        raw.push(']');
        let error = parse_body(raw.as_bytes()).expect_err("no free block");
        assert_eq!(error.message, "The request body must contain valid UTF-8 JSON.");
    }

    /// server/tests/test_stop_sequences.py::StopSequenceTests::test_validation_bounds (the "\ud800" case)
    #[test]
    fn a_lone_surrogate_stop_is_refused_as_python_refuses_it() {
        let _scope = Scope::request();
        let body = parse_body(br#"{"prompt": "x", "stop": "\ud800"}"#).unwrap_or_else(|e| panic!("{}", e.message));
        let error = validate_request(&body, "completion", &ValidateOptions::new("crucible")).expect_err("refused");
        assert_eq!(error.message, "Each stop sequence must contain valid UTF-8 text.");
        assert_eq!(error.param.as_deref(), Some("stop"));
    }
}

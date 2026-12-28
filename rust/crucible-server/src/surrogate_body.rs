//! The request body when it can hold a lone UTF-16 surrogate (crucible_chat::surrogates). http.py read_body calls
//! json.loads(raw), which decodes the bytes with "surrogatepass": a UTF-8 body can carry an encoded surrogate
//! (ED A0 80), a UTF-16 or UTF-32 body a lone code unit, and any body a "\ud800" escape. Each one stays in Python's str.
//! Here each one becomes its stand-in in a block that no other character of the body uses, and that block becomes the
//! active block of the thread.
use crucible_chat::pyjson::{self, Duplicates, LoadLimits, LoadOptions};
use crucible_chat::surrogates;
use crucible_chat::Value;
use std::borrow::Cow;
use std::collections::BTreeSet;

/// The text of a body with the stand-ins of its raw surrogates in the block at base.
struct Decoded<'a> {
    text: Cow<'a, str>,
    /// The bytes held a surrogate.
    lone: bool,
    /// The blocks of the other characters from plane 4 up.
    blocks: BTreeSet<u32>,
}

fn record_plane4_blocks(text: &str, blocks: &mut BTreeSet<u32>) {
    if !text.is_ascii() {
        for ch in text.chars() {
            let code = ch as u32;
            if code >= 0x40000 {
                blocks.insert(surrogates::block_of(code));
            }
        }
    }
}

fn push_code(code: u32, base: u32, text: &mut String, lone: &mut bool, blocks: &mut BTreeSet<u32>) -> Option<()> {
    if (0xD800..0xE000).contains(&code) {
        *lone = true;
        text.push(surrogates::stand_in(code, base));
        return Some(());
    }
    if code >= 0x40000 {
        blocks.insert(surrogates::block_of(code));
    }
    text.push(char::from_u32(code)?);
    Some(())
}

/// Stream UTF-8 (with "surrogatepass" for raw ED A0..BF 80..BF surrogates) directly into a String or borrowed &str,
/// avoiding a 4x intermediate Vec<u32> allocation.
fn decode_utf8_stream(b: &[u8], base: u32) -> Option<Decoded<'_>> {
    let mut blocks = BTreeSet::new();
    if let Ok(valid) = std::str::from_utf8(b) {
        record_plane4_blocks(valid, &mut blocks);
        return Some(Decoded { text: Cow::Borrowed(valid), lone: false, blocks });
    }
    let mut text = String::with_capacity(b.len());
    let mut lone = false;
    let mut rest = b;
    loop {
        match std::str::from_utf8(rest) {
            Ok(valid) => {
                record_plane4_blocks(valid, &mut blocks);
                text.push_str(valid);
                return Some(Decoded { text: Cow::Owned(text), lone, blocks });
            }
            Err(error) => {
                let (good, bad) = rest.split_at(error.valid_up_to());
                let valid = std::str::from_utf8(good).ok()?;
                record_plane4_blocks(valid, &mut blocks);
                text.push_str(valid);
                match bad {
                    [0xED, second @ 0xA0..=0xBF, third @ 0x80..=0xBF, ..] => {
                        let code = 0xD000 | (u32::from(second & 0x3F) << 6) | u32::from(third & 0x3F);
                        lone = true;
                        text.push(surrogates::stand_in(code, base));
                        rest = &bad[3..];
                    }
                    _ => return None,
                }
            }
        }
    }
}

fn decode_utf16_stream(data: &[u8], le: bool, base: u32) -> Option<Decoded<'_>> {
    let (chunks, rem) = data.as_chunks::<2>();
    if !rem.is_empty() {
        return None;
    }
    let mut text = String::with_capacity(chunks.len());
    let mut lone = false;
    let mut blocks = BTreeSet::new();
    let units = chunks.iter().map(|&c| if le { u16::from_le_bytes(c) } else { u16::from_be_bytes(c) });
    for item in char::decode_utf16(units) {
        let code = item.map(u32::from).unwrap_or_else(|e| u32::from(e.unpaired_surrogate()));
        push_code(code, base, &mut text, &mut lone, &mut blocks)?;
    }
    Some(Decoded { text: Cow::Owned(text), lone, blocks })
}

fn decode_utf32_stream(data: &[u8], le: bool, base: u32) -> Option<Decoded<'_>> {
    let (chunks, rem) = data.as_chunks::<4>();
    if !rem.is_empty() {
        return None;
    }
    let mut text = String::with_capacity(chunks.len());
    let mut lone = false;
    let mut blocks = BTreeSet::new();
    for &c in chunks {
        let code = if le { u32::from_le_bytes(c) } else { u32::from_be_bytes(c) };
        if code > 0x10FFFF {
            return None;
        }
        push_code(code, base, &mut text, &mut lone, &mut blocks)?;
    }
    Some(Decoded { text: Cow::Owned(text), lone, blocks })
}

/// json.detect_encoding and the "surrogatepass" decode of json.loads(bytes) (api.rs decode_json_bytes without it).
fn decode(b: &[u8], base: u32) -> Option<Decoded<'_>> {
    if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        decode_utf8_stream(&b[3..], base)
    } else if b.starts_with(&[0xFF, 0xFE, 0, 0]) || b.starts_with(&[0, 0, 0xFE, 0xFF]) {
        decode_utf32_stream(&b[4..], b[0] == 0xFF, base)
    } else if b.starts_with(&[0xFF, 0xFE]) || b.starts_with(&[0xFE, 0xFF]) {
        decode_utf16_stream(&b[2..], b[0] == 0xFF, base)
    } else if b.len() >= 4 && b[0] == 0 {
        if b[1] == 0 {
            decode_utf32_stream(b, false, base)
        } else {
            decode_utf16_stream(b, false, base)
        }
    } else if b.len() >= 4 && b[1] == 0 {
        if b[2] == 0 && b[3] == 0 {
            decode_utf32_stream(b, true, base)
        } else {
            decode_utf16_stream(b, true, base)
        }
    } else if b.len() == 2 && b[0] == 0 {
        decode_utf16_stream(b, false, base)
    } else if b.len() == 2 && b[1] == 0 {
        decode_utf16_stream(b, true, base)
    } else {
        decode_utf8_stream(b, base)
    }
}

/// Why [parse_with_limits] refused a request body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    InvalidJson,
    TooManyNodes,
}

/// json.loads of a body that can hold a lone surrogate (options as api::parse_body gives them). With one, the block of
/// its stand-ins becomes the active block of this thread. None: Python refuses the body too, or every candidate block
/// holds a character of the body (then the body is refused, a documented gap: Python reads it).
pub fn parse(raw: &[u8], options: LoadOptions) -> Option<Value> {
    parse_with_limits(raw, options, LoadLimits::UNLIMITED).ok()
}

/// Same as [parse], enforcing [LoadLimits] and distinguishing node/memory rejections from invalid JSON.
pub fn parse_with_limits(raw: &[u8], options: LoadOptions, limits: LoadLimits) -> Result<Value, ParseError> {
    let mut base = surrogates::candidates().next().ok_or(ParseError::InvalidJson)?;
    // The used blocks do not depend on base, so a second pass with a free block is the last.
    for pass in 0..2 {
        let decoded = decode(raw, base).ok_or(ParseError::InvalidJson)?;
        let (value, report) = match pyjson::loads_lone_with_limits(&decoded.text, options, limits, base) {
            Ok((value, report)) => (Some(value), report),
            Err(error) if error.is_too_many_nodes() => return Err(ParseError::TooManyNodes),
            Err(error)
                if pass == 0 && options.duplicates == Duplicates::Refuse && error.is_duplicate_field() =>
            {
                // A stand-in can temporarily duplicate a real key. Probe only for occupied blocks.
                // Never return the probe's value: the retry must still refuse real duplicates.
                let probe = LoadOptions { duplicates: Duplicates::LastWins, ..options };
                let (_, report) = pyjson::loads_lone_with_limits(&decoded.text, probe, limits, base).map_err(
                    |probe_err| {
                        if probe_err.is_too_many_nodes() {
                            ParseError::TooManyNodes
                        } else {
                            ParseError::InvalidJson
                        }
                    },
                )?;
                (None, report)
            }
            Err(_) => return Err(ParseError::InvalidJson),
        };
        if !decoded.lone && !report.lone {
            return value.ok_or(ParseError::InvalidJson);
        }
        let used: BTreeSet<u32> = decoded.blocks.union(&report.blocks).copied().collect();
        if !used.contains(&base) {
            let value = value.ok_or(ParseError::InvalidJson)?;
            surrogates::set(Some(base));
            return Ok(value);
        }
        base = surrogates::candidates().find(|b| !used.contains(b)).ok_or(ParseError::InvalidJson)?;
    }
    Err(ParseError::InvalidJson)
}

#[cfg(test)]
mod tests {
    use crate::api::{parse_body, validate_request, ValidateOptions};
    use crucible_chat::pyjson::{dumps_with, DumpOptions};
    use crucible_chat::surrogates::{self, Scope};
    use crucible_chat::Value;
    use proptest::prelude::*;

    fn ascii(raw: &[u8]) -> String {
        let value = parse_body(raw).unwrap_or_else(|e| panic!("parse_body: {}", e.message));
        dumps_with(&value, &DumpOptions::python(true)).unwrap()
    }

    proptest! {
        #[test]
        fn nested_keys_and_values_preserve_utf16_units(
            units in prop::collection::vec(0xd800u16..=0xdfff, 1..12),
            ch in prop::char::range('\u{80}', '\u{10ffff}'),
            slashes in 1usize..10,
            little_endian in any::<bool>(),
        ) {
            let prefix = format!(r#"{{"outer":[{{"{ch}{}uD800":"雪"#, "\\".repeat(slashes));
            let suffix = r#""}]}"#;
            let escapes: String = units.iter().map(|u| format!(r"\u{u:04x}")).collect();
            let utf8 = format!("{prefix}{escapes}{suffix}");
            let utf16: Vec<_> = prefix.encode_utf16().chain(units.iter().copied()).chain(suffix.encode_utf16())
                .flat_map(|u| if little_endian { u.to_le_bytes() } else { u.to_be_bytes() }).collect();

            let mut key: Vec<_> = format!("{ch}{}", "\\".repeat(slashes / 2)).chars().map(u32::from).collect();
            if slashes % 2 == 1 {
                key.push(0xd800);
            } else {
                key.extend("uD800".chars().map(u32::from));
            }
            let mut text = vec![u32::from('雪')];
            text.extend(char::decode_utf16(units).map(|r| {
                r.map(u32::from).unwrap_or_else(|e| u32::from(e.unpaired_surrogate()))
            }));
            for raw in [utf8.as_bytes(), &utf16] {
                let _scope = Scope::request();
                let body = parse_body(raw).unwrap();
                let object = body.get("outer").unwrap().as_list().unwrap()[0].as_dict().unwrap();
                let (name, value) = object.first().unwrap();
                let codes = |s: &str| s.chars().map(surrogates::py_code).collect::<Vec<_>>();
                prop_assert_eq!(codes(name), &key[..]);
                prop_assert_eq!(codes(value.as_str().unwrap()), &text[..]);
                let encoded = dumps_with(&body, &DumpOptions::python(true)).unwrap();
                let _next = Scope::request();
                prop_assert_eq!(ascii(encoded.as_bytes()), encoded);
            }
        }

        #[test]
        fn a_block_collision_never_hides_a_duplicate_key(offset in 0u32..0x800, escaped in any::<bool>()) {
            let real = char::from_u32(0xdf800 + offset).unwrap();
            let key = if escaped {
                dumps_with(&Value::str(real), &DumpOptions::python(true)).unwrap()
            } else {
                format!(r#""{real}""#)
            };
            let lone = format!(r#""\u{:04x}""#, 0xd800 + offset);
            let cases = [(String::new(), true), (format!(",{lone}:3"), false), (format!(",{key}:3"), false)];
            for (tail, expected) in cases {
                let _scope = Scope::request();
                let raw = format!(r#"{{"nested":{{{key}:1,{lone}:2{tail}}}}}"#);
                let body = parse_body(raw.as_bytes());
                prop_assert_eq!(body.is_ok(), expected);
                prop_assert_eq!(surrogates::active(), expected.then_some(0xdf000));
                if let Ok(body) = body {
                    let map = body.get("nested").unwrap().as_dict().unwrap();
                    prop_assert_eq!(map.len(), 2);
                    prop_assert!(matches!(map[&real.to_string()], Value::Int(1)));
                }
            }
        }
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
    fn a_surrogate_key_does_not_duplicate_a_real_character_in_the_first_block() {
        let _scope = Scope::request();
        let raw = br#"{"\ud800": 1, "\udb3e\udc00": 2}"#;
        assert_eq!(ascii(raw), std::str::from_utf8(raw).unwrap());
        assert_eq!(surrogates::active(), Some(0xDF000));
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

    #[test]
    fn lone_surrogate_body_enforces_node_limit_without_probing() {
        let _scope = Scope::request();
        let options = crucible_chat::pyjson::LoadOptions {
            duplicates: crucible_chat::pyjson::Duplicates::Refuse,
            finite_only: true,
            replace_surrogates: false,
        };
        let raw = br#"{"\ud800": [1, 2, 3, 4, 5]}"#;
        let err = super::parse_with_limits(raw, options, crucible_chat::pyjson::LoadLimits::nodes(5)).unwrap_err();
        assert_eq!(err, super::ParseError::TooManyNodes);
        assert_eq!(surrogates::active(), None, "rejected body must not leave an active surrogate block");

        // UTF-16LE body with lone surrogate also hits TooManyNodes cleanly.
        let utf16: Vec<u8> = [0x5Bu16, 0x22, 0xD800, 0x22, 0x2C, 0x31, 0x2C, 0x32, 0x5D]
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        let err = super::parse_with_limits(&utf16, options, crucible_chat::pyjson::LoadLimits::nodes(3)).unwrap_err();
        assert_eq!(err, super::ParseError::TooManyNodes);
    }

    #[test]
    fn valid_utf8_with_surrogate_escape_borrows_without_copying() {
        let raw = format!("{{\"a\":\"{}\\ud800\",\"b\":\"\u{DF800}\"}}", "x".repeat(4096));
        let decoded = super::decode(raw.as_bytes(), 0xDF000).expect("decode valid UTF-8");
        assert!(matches!(decoded.text, std::borrow::Cow::Borrowed(_)));
        assert!(!decoded.lone);
        assert!(decoded.blocks.contains(&0xDF800));
    }
}

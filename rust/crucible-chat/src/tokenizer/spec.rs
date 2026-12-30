//! The added tokens of a tokenizer.json. The rest of the file gets every check that a parse to serde_json::Value makes,
//! and none of its memory: the vocabulary and the merges are most of the file.
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

/// The last added_tokens of the top object, or null.
pub(super) struct Spec {
    pub(super) added_tokens: Value,
}

/// A value that is parsed and dropped. IgnoredAny would also take a number out of range and any depth.
struct Checked;

macro_rules! drop_scalars {
    ($($visit:ident: $type:ty),*) => {
        $(fn $visit<E: Error>(self, _: $type) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        })*
    };
}

impl Default for Checked {
    fn default() -> Self {
        Checked
    }
}

impl Default for Spec {
    fn default() -> Self {
        Spec { added_tokens: Value::Null }
    }
}

struct CheckedVisitor;

impl<'de> Visitor<'de> for CheckedVisitor {
    type Value = Checked;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("any valid JSON value")
    }

    drop_scalars!(visit_bool: bool, visit_i64: i64, visit_u64: u64, visit_f64: f64, visit_str: &str);

    fn visit_unit<E: Error>(self) -> Result<Checked, E> {
        Ok(Checked)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Checked, A::Error> {
        while items.next_element::<Checked>()?.is_some() {}
        Ok(Checked)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Checked, A::Error> {
        while entries.next_key::<Key>()?.is_some() {
            entries.next_value::<Checked>()?;
        }
        Ok(Checked)
    }
}

impl<'de> Deserialize<'de> for Checked {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Checked, D::Error> {
        deserializer.deserialize_any(CheckedVisitor)
    }
}

/// True for the key added_tokens.
struct Key(bool);

impl<'de> Deserialize<'de> for Key {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Key, D::Error> {
        struct KeyVisitor;
        impl Visitor<'_> for KeyVisitor {
            type Value = Key;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a string key")
            }

            fn visit_str<E: Error>(self, key: &str) -> Result<Key, E> {
                Ok(Key(key == "added_tokens"))
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

struct SpecVisitor;

impl<'de> Visitor<'de> for SpecVisitor {
    type Value = Spec;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("any valid JSON value")
    }

    drop_scalars!(visit_bool: bool, visit_i64: i64, visit_u64: u64, visit_f64: f64, visit_str: &str);

    fn visit_unit<E: Error>(self) -> Result<Spec, E> {
        Ok(Spec::default())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, items: A) -> Result<Spec, A::Error> {
        CheckedVisitor.visit_seq(items).map(|_| Spec::default())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Spec, A::Error> {
        let mut spec = Spec::default();
        while let Some(Key(added)) = entries.next_key()? {
            if added {
                spec.added_tokens = entries.next_value()?;
            } else {
                entries.next_value::<Checked>()?;
            }
        }
        Ok(spec)
    }
}

impl<'de> Deserialize<'de> for Spec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Spec, D::Error> {
        deserializer.deserialize_any(SpecVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn check(text: &str) {
        let slow = serde_json::from_str::<Value>(text)
            .map(|mut spec| spec.get_mut("added_tokens").map(Value::take).unwrap_or_default())
            .map_err(|e| e.to_string());
        let fast = serde_json::from_str::<Spec>(text).map(|spec| spec.added_tokens).map_err(|e| e.to_string());
        assert_eq!(fast, slow, "{text}");
    }

    #[test]
    fn faults_and_added_tokens_match_a_full_parse() {
        let deep = |n: usize| format!(r#"{{"a":{}{}}}"#, "[".repeat(n), "]".repeat(n));
        let texts = [
            r#"{"added_tokens":[1],"model":{"a":[null,true,-1,2.5,"x"]},"added_tokens":[{"content":""}]}"#,
            r#"{"version":"bad","model":1e999}"#,
            r#"{"a":"\ud800"}"#,
            r#"{"a":"\u00e9\n"} x"#,
            r#"{1:2}"#,
            r#"{"a" 1}"#,
            r#"{"a":1,}"#,
            r#"{"added_tokens":[1,]}"#,
            r#"[[{"content":""}],3]"#,
            r#""text""#,
            "18446744073709551616",
            "null",
            "true",
            "",
            "nul",
        ];
        texts.into_iter().for_each(check);
        [100, 125, 126, 127, 128, 200].map(deep).iter().for_each(|text| check(text));
    }

    proptest! {
        #[test]
        fn a_damaged_file_gives_the_error_of_a_full_parse(at in 0..200usize, with in "[\\[\\]{}\",:0-9e\\\\ a]{0,2}") {
            let good = r#"{"version":"1.0","added_tokens":[{"id":3,"content":"<a>"}],"model":{"vocab":{"\u00e9":0,"b":-1.5e3},"merges":["a b",["c","d"]]}}"#;
            let at = at % good.len();
            check(&format!("{}{with}{}", &good[..at], &good[at + 1..]));
        }
    }
}

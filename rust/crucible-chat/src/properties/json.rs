use super::text;
use crate::pyjson::*;
use crate::value::py_eq;
use crate::{pystr, surrogates as sur, Value};
use proptest::prelude::*;

fn integer() -> impl Strategy<Value = i64> {
    let boundary = 1i64 << 53;
    prop_oneof![
        any::<i64>(),
        prop::sample::select(vec![i64::MIN, i64::MAX, boundary - 1, boundary, boundary + 1, 0, 1])
    ]
}

fn tree() -> impl Strategy<Value = Value> {
    prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::Bool),
        integer().prop_map(Value::Int),
        "-?[1-9][0-9]{19,80}".prop_map(Value::Big),
        text().prop_map(Value::Str),
        any::<f64>().prop_filter("finite", |f| f.is_finite()).prop_map(Value::Float),
        Just(Value::Float(-0.0)),
    ]
    .prop_recursive(4, 24, 4, |child| {
        prop_oneof![
            prop::collection::vec(child.clone(), 0..4).prop_map(Value::List),
            prop::collection::vec((text(), child), 0..4).prop_map(|pairs| Value::Dict(pairs.into_iter().collect())),
        ]
    })
}

fn equivalent(v: &Value) -> Value {
    match v {
        Value::Bool(b) => Value::Int(i64::from(*b)),
        Value::Int(i) if i.unsigned_abs() <= 1 << 53 => Value::Float(*i as f64),
        Value::List(l) => Value::List(l.iter().map(equivalent).collect()),
        Value::Dict(d) => Value::Dict(d.iter().rev().map(|(k, v)| (k.clone(), equivalent(v))).collect()),
        _ => v.clone(),
    }
}

fn exact_nodes(v: &Value) -> usize {
    match v {
        Value::List(items) => 1 + items.iter().map(exact_nodes).sum::<usize>(),
        Value::Dict(map) => 1 + map.len() + map.values().map(exact_nodes).sum::<usize>(),
        _ => 1,
    }
}

fn exact_structural_bytes(v: &Value) -> usize {
    match v {
        Value::List(items) if items.is_empty() => VALUE_STRUCTURAL_BYTES,
        Value::List(items) => {
            VALUE_STRUCTURAL_BYTES
                + NONEMPTY_ARRAY_OVERHEAD_BYTES
                + items.iter().map(exact_structural_bytes).sum::<usize>()
        }
        Value::Dict(map) if map.is_empty() => VALUE_STRUCTURAL_BYTES,
        Value::Dict(map) => {
            VALUE_STRUCTURAL_BYTES
                + NONEMPTY_OBJECT_OVERHEAD_BYTES
                + map.len() * OBJECT_ENTRY_OVERHEAD_BYTES
                + map.values().map(exact_structural_bytes).sum::<usize>()
        }
        _ => VALUE_STRUCTURAL_BYTES,
    }
}

proptest! {
    #[test]
    fn node_and_structural_limits_match_exact_tree_cost(a in tree()) {
        let encoded = dumps(&a);
        let nodes = exact_nodes(&a);
        let bytes = exact_structural_bytes(&a);
        let ok = loads_with_limits(&encoded, LoadOptions::default(), LoadLimits::nodes(nodes)).unwrap();
        prop_assert!(py_eq(&a, &ok));
        let err = loads_with_limits(&encoded, LoadOptions::default(), LoadLimits::nodes(nodes - 1)).unwrap_err();
        prop_assert!(err.is_too_many_nodes());

        let ok_bytes = loads_with_limits(&encoded, LoadOptions::default(), LoadLimits::bounded(nodes, bytes)).unwrap();
        prop_assert!(py_eq(&a, &ok_bytes));
        let err_bytes =
            loads_with_limits(&encoded, LoadOptions::default(), LoadLimits::bounded(nodes, bytes - 1)).unwrap_err();
        prop_assert!(err_bytes.is_too_many_nodes());
    }

    #[test]
    fn deep_validator_enforces_node_budget(depth in 901..912usize, objects in any::<bool>()) {
        let (open, close, nodes) = if objects { (r#"{"k":"#, "}", depth * 2 + 1) } else { ("[", "]", depth + 1) };
        let raw = format!("{}0{}", open.repeat(depth), close.repeat(depth));
        let at_limit = loads_with_limits(&raw, LoadOptions::default(), LoadLimits::nodes(nodes)).unwrap_err();
        prop_assert!(at_limit.is_too_deep());
        let below = loads_with_limits(&raw, LoadOptions::default(), LoadLimits::nodes(nodes - 1)).unwrap_err();
        prop_assert!(below.is_too_many_nodes());
    }

    #[test]
    fn nested_round_trip(a in tree(), other in tree()) {
        for opts in [DumpOptions::python(true), DumpOptions::python(false), DumpOptions::compact()] {
            let encoded = dumps_with(&a, &opts).unwrap();
            prop_assert!(!opts.ensure_ascii || encoded.is_ascii());
            let b = loads(&encoded).unwrap();
            prop_assert_eq!(dumps_with(&b, &opts).unwrap(), encoded);
            prop_assert!(py_eq(&a, &b));
        }
        let b = equivalent(&a);
        let c = equivalent(&b);
        prop_assert!(py_eq(&a, &a));
        prop_assert!(py_eq(&a, &b) && py_eq(&b, &c) && py_eq(&a, &c));
        prop_assert!(py_eq(&b, &a));
        prop_assert_eq!(py_eq(&a, &other), py_eq(&other, &a));
        prop_assert_eq!(py_eq(&b, &other), py_eq(&a, &other));
    }

    #[test]
    fn the_compact_length_is_the_length_of_the_compact_text(a in tree(), at in 0usize..5) {
        prop_assert_eq!(compact_len(&a).unwrap(), dumps_compact(&a).unwrap().len());
        // The first number that JSON cannot hold gives the error.
        let bad = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY].map(Value::Float);
        let mut items = vec![a.clone(), a];
        items.extend(bad.iter().cycle().skip(at).take(2).cloned());
        let dict = Value::Dict(items.iter().enumerate().map(|(i, item)| (i.to_string(), item.clone())).collect());
        for value in [Value::List(items), dict] {
            prop_assert_eq!(compact_len(&value).unwrap_err(), dumps_compact(&value).unwrap_err());
        }
    }

    #[test]
    fn exact_numbers(i in integer(), exp in -350i32..350, power in 63..127u32, digits in 4297..4304usize) {
        let f = i as f64;
        prop_assert_eq!(py_eq(&Value::Int(i), &Value::Float(f)), i128::from(i) == f as i128);
        let big = 1u128 << power;
        let float = Value::Float(big as f64);
        prop_assert!(py_eq(&Value::Big(big.to_string()), &float));
        prop_assert!(!py_eq(&float, &Value::Big((big + 1).to_string())));
        let scientific = format!("{i}E{exp:+}");
        let Value::Float(parsed) = loads(&scientific).unwrap() else { unreachable!() };
        prop_assert_eq!(parsed.to_bits(), scientific.parse::<f64>().unwrap().to_bits());
        let literal = "9".repeat(digits);
        prop_assert_eq!(loads(&literal).is_ok(), digits <= 4300);
    }

    #[test]
    fn nonfinite_constants(key in text(), literal in prop::sample::select(vec!["NaN", "Infinity", "-Infinity"])) {
        let raw = format!("{{{}: [{literal}]}}", serde_json::to_string(&key).unwrap());
        let v = loads(&raw).unwrap();
        prop_assert_eq!(dumps(&v), raw.clone());
        prop_assert_eq!(py_eq(&v, &v), literal != "NaN");
        prop_assert!(dumps_compact(&v).is_err());
        let strict = LoadOptions { finite_only: true, ..Default::default() };
        prop_assert!(loads_with(&raw, strict).is_err());
    }

    #[test]
    fn duplicate_keys_compare_decoded_text(s in text(), last in tree()) {
        let key = format!("雪{s}");
        let raw = serde_json::to_string(&key).unwrap();
        let escaped = dumps_with(&Value::str(&key), &DumpOptions::python(true)).unwrap();
        let input = format!(r#"{{{raw}:0,"":1,{escaped}:{}}}"#, dumps(&last));
        let strict = LoadOptions { duplicates: Duplicates::Refuse, ..Default::default() };
        prop_assert!(loads_with(&input, strict).is_err());
        let v = loads(&input).unwrap();
        prop_assert_eq!(dumps(&v), format!(r#"{{{raw}: {}, "": 1}}"#, dumps(&last)));
    }

    #[test]
    fn depth_errors_require_valid_json(depth in 897..906usize, objects in any::<bool>()) {
        let (open, close) = if objects { (r#"{"k":"#, "}") } else { ("[", "]") };
        let mut raw = format!("{}0{}", open.repeat(depth), close.repeat(depth));
        let result = loads(&raw);
        prop_assert_eq!(result.is_ok(), depth <= 900);
        prop_assert_eq!(result.is_err_and(|e| e.is_too_deep()), depth > 900);
        raw.pop();
        prop_assert!(!loads(&raw).unwrap_err().is_too_deep());
    }

    #[test]
    fn surrogate_collision_in_nested_keys(high in 0xd800u32..0xdc00, low in 0xdc00u32..0xe000,
        occupied in prop::sample::select(sur::candidates().collect::<Vec<_>>()), offset in 0..sur::BLOCK) {
        let _scope = sur::Scope::request();
        let code = occupied + offset;
        let mut pair = [0; 2];
        char::from_u32(code).unwrap().encode_utf16(&mut pair);
        let escaped = format!(r"\u{:04x}\u{:04x}", pair[0], pair[1]);
        let input = format!(r#"[{{"\u{high:04x}": {{"{escaped}": "\u{low:04x}{escaped}"}}}}]"#);
        prop_assert!(loads(&input).is_err());
        let replace = LoadOptions { replace_surrogates: true, ..Default::default() };
        let (replaced, tainted) = loads_report(&input, replace).unwrap();
        prop_assert!(tainted);
        let expected = format!(r#"[{{"\ufffd": {{"{escaped}": "\ufffd{escaped}"}}}}]"#);
        prop_assert_eq!(dumps_with(&replaced, &DumpOptions::python(true)).unwrap(), expected);
        let (_, report) = loads_lone(&input, LoadOptions::default(), occupied).unwrap();
        prop_assert!(report.lone && report.blocks.contains(&occupied));
        let free = sur::candidates().find(|b| !report.blocks.contains(b)).unwrap();
        sur::set(Some(free));
        let decoded = loads(&input).unwrap();
        prop_assert_eq!(dumps_with(&decoded, &DumpOptions::python(true)).unwrap(), input);
        // Raw surrogatepass preserves adjacent units even when JSON escapes would form a pair.
        let raw = format!("{}{}{}", sur::stand_in(high, free), sur::stand_in(low, free), char::from_u32(code).unwrap());
        let bytes = sur::utf8_surrogatepass(&raw);
        prop_assert_eq!(sur::decode_utf8(&bytes), Some(vec![high, low, code]));
        prop_assert_eq!(sur::from_utf8_surrogatepass(bytes.into_owned()), Some(raw));
    }

    #[test]
    fn python_offsets(s in text(), a in 0..14usize, b in 0..14usize) {
        let len = s.chars().count();
        prop_assert_eq!(pystr::len(&s), len);
        prop_assert_eq!(pystr::char_at(&s, pystr::byte_at(&s, a)), a.min(len));
        prop_assert_eq!(pystr::slice(&s, a, b), s.chars().take(b).skip(a).collect::<String>());
        let space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
        prop_assert_eq!(pystr::strip(&s), s.trim_matches(space));
    }
}

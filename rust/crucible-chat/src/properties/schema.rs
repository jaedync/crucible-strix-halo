use super::{text, value};
use crate::tools::{schema::*, ToolError};
use crate::Value;
use proptest::prelude::*;
use serde_json::{json, Value as Json};

/// Check the same instance with fresh and reused caches. A different instance
/// between the two checks must not change a cached result for the first one.
fn check(schema: Json, instance: Json, expected: bool) {
    let root = value(schema);
    let input = value(instance);
    let mut budget = WorkBudget::new();
    budget.inspect(&root).unwrap();
    check_schema(&root, &root, 0, &mut budget).unwrap();
    for (v, want) in [(&input, Some(expected)), (&Value::Null, None), (&input, Some(expected))] {
        let result = matches(v, &root, &root, &mut budget).unwrap();
        assert_eq!(result, matches(v, &root, &root, &mut WorkBudget::new()).unwrap());
        if let Some(want) = want {
            assert_eq!(result, want, "{input:?} against {root:?}");
        }
    }
}

fn reference(name: &str) -> Json {
    let key = name.replace('~', "~0").replace('/', "~1");
    json!({"$ref":format!("#/$defs/{key}")})
}

proptest! {
    #[test]
    fn alternatives_follow_boolean_logic(
        n in -5..6i32,
        branches in prop::collection::vec((prop::sample::select(vec!["allOf", "anyOf", "oneOf"]), -5..6i32, any::<bool>()), 1..6),
        key in text(),
    ) {
        let mut schema = json!({"enum":[true,0,2,4]});
        let mut expected = [0, 2, 4].contains(&n);
        for (op, bound, exact) in branches {
            let (branch, hit) = if exact {
                (json!({"const":bound}), n == bound)
            } else {
                (json!({"type":"number","exclusiveMinimum":bound,"maximum":4}), n > bound && n <= 4)
            };
            expected = match op {
                "allOf" => expected && hit,
                "anyOf" => expected || hit,
                "oneOf" => expected ^ hit,
                _ => unreachable!(),
            };
            schema = json!({(op):[schema,branch]});
        }
        let name = format!("雪~/{key}");
        let mut root = reference(&name);
        root["$defs"] = json!({(name):schema});
        check(root, json!(n), expected);
    }

    #[test]
    fn repeated_values_in_nested_containers_keep_distinct_paths(
        n in -5..=256i32, len in 2..16usize, key in text(),
    ) {
        let schema = value(json!({"additionalProperties":{"items":{"allOf":[{"const":n},{"type":"integer"}]}}}));
        let items = vec![n; len];
        let mut input = value(json!({(format!("a/{key}")):items, "b":items}));
        let mut budget = WorkBudget::new();
        // Reuse the same storage between calls, including the address of the changed element.
        for last in [n, n + 1, n] {
            let Value::Dict(object) = &mut input else { unreachable!() };
            let Value::List(values) = &mut object["b"] else { unreachable!() };
            values[len - 1] = Value::Int(i64::from(last));
            let result = matches(&input, &schema, &schema, &mut budget).unwrap();
            prop_assert_eq!(result, last == n);
            prop_assert_eq!(result, matches(&input, &schema, &schema, &mut WorkBudget::new()).unwrap());
        }
    }

    #[test]
    fn nested_constraints(key in text(), items in prop::collection::vec(text(),0..6),
        min in 0..4usize, max in 1..10usize, extra in any::<bool>(), allow in any::<bool>(), missing in any::<bool>()) {
        let key = format!("雪{key}");
        let root = json!({
            "type":"object", "required":[key], "minProperties":1, "maxProperties":2, "additionalProperties":allow,
            "properties":{(key.clone()):{
                "type":"array", "minItems":min, "maxItems":4,
                "items":{"type":"string", "minLength":min, "maxLength":max}
            }}
        });
        let mut input = json!({});
        if !missing {
            input[&key] = json!(items);
        }
        if extra {
            input["extra"] = json!(false);
        }
        let expected = !missing
            && (allow || !extra)
            && (min..=4).contains(&items.len())
            && items.iter().all(|s| (min..=max).contains(&s.chars().count()));
        check(root, input, expected);
    }

    #[test]
    fn integer_bounds_are_exact(n in any::<i64>(), lo in any::<i64>(), hi in any::<i64>(), exclusive in any::<bool>()) {
        let min = lo.min(hi);
        let max = lo.max(hi);
        let lower = if exclusive { "exclusiveMinimum" } else { "minimum" };
        let upper = if exclusive { "exclusiveMaximum" } else { "maximum" };
        let schema = json!({"type":"integer",(lower):min,(upper):max});
        for i in [n, min, max] {
            check(schema.clone(), json!(i), if exclusive { min < i && i < max } else { min <= i && i <= max });
        }
        check(schema, json!(true), false);
    }

    #[test]
    fn recursive_definitions_fail_with_bounded_work(key in text(), op in prop::sample::select(vec!["oneOf","anyOf","allOf"])) {
        let name = format!("/{key}~");
        let mut root = reference(&name);
        root["$defs"] = json!({(name.clone()):{(op):[reference(&name),{"type":"null"}]}});
        let root = value(root);
        let mut budget = WorkBudget::new();
        budget.inspect(&root).unwrap();
        for _ in 0..2 {
            let error = check_schema(&root, &root, 0, &mut budget).unwrap_err();
            prop_assert_eq!(error, ToolError::Value("cyclic schema references are not supported".into()));
            let rejected = matches(&Value::Null, &root, &root, &mut budget).unwrap_err();
            prop_assert_eq!(rejected, ToolError::Value("cyclic schema references are not supported".into()));
        }
        prop_assert!(budget.counters().0 > MAX_SCHEMA_WORK - 256);
    }

    #[test]
    fn malformed_schemas_and_budget_limits(s in text(), work in 0..9i64, kind in 0..5u8) {
        let bad = value(match kind {
            0 => reference(&s),
            1 => json!({"required":[s,false]}),
            2 => json!({"type":format!("!{s}")}),
            3 => json!({"enum":[]}),
            _ => json!({"minLength":-1}),
        });
        let err = check_schema(&bad, &bad, 0, &mut WorkBudget::new()).unwrap_err();
        prop_assert!(matches!(err, ToolError::Value(_)) && !is_schema_limit(&err));
        let root = value(json!({"type":"object","properties":{"雪":{"type":"string"}}}));
        let mut budget = WorkBudget::with_limits(100, work, "nodes", "work");
        prop_assert!(is_schema_limit(&budget.inspect(&root).unwrap_err()));
        prop_assert_eq!(budget.counters().0, -1);
    }
}

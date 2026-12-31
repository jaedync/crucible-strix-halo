//! server/grammar_limits.py: bound the JSON schemas of one request before the grammar compiler (xgrammar, in the
//! engine) sees them. A request over a limit gets HTTP 400, code constraint_limit, with the limit's name and value;
//! the message never echoes schema text.
//!
//! Python reads the patterns by characters: the code here works on `Vec<char>`. Python's `\d` and `int()` take every
//! Unicode decimal digit (category Nd, Unicode 16.0 in Python 3.14) and `\s` every `str.isspace` character:
//! [py_decimal] and [crucible_chat::pystr::is_space] give the same sets.
use crate::error::ApiError;
use crucible_chat::{pystr, Dict, Value};

/// One `pattern` (a regular expression).
pub const MAX_PATTERN_BYTES: usize = 1024;
pub const MAX_PATTERN_GROUP_DEPTH: usize = 16;
pub const MAX_PATTERN_GROUPS: usize = 128;
pub const MAX_PATTERN_REPEAT: u64 = 128;
pub const MAX_PATTERN_ALTERNATIVES: usize = 256;
pub const MAX_PATTERN_EXPANSION: u64 = 2048;
/// All patterns and formats of one request.
pub const MAX_PATTERNS: usize = 64;
pub const MAX_PATTERN_TOTAL_EXPANSION: u64 = 8192;
pub const MAX_FORMATS: usize = 32;
/// Schema repeats and branches.
pub const MAX_LENGTH_BOUND: i64 = 65536;
pub const MAX_ITEMS_BOUND: i64 = 65536;
pub const MAX_OPTIONAL_PROPERTIES: usize = 128;
pub const MAX_OPTIONAL_PROPERTIES_TOTAL: usize = 512;
pub const MAX_ANYOF_BRANCHES: usize = 256;
pub const MAX_ENUM_VALUES: usize = 1024;

/// The code point of the digit 0 of each run of Unicode decimal digits (Python 3.14, Unicode 16.0:
/// `chr(c).isdecimal() and unicodedata.decimal(chr(c)) == 0`); each run holds the digits 0 to 9.
const DIGIT_ZEROS: [u32; 76] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66, 0xde6, 0xe50, 0xed0,
    0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90, 0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620,
    0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x10d40, 0x11066, 0x110f0, 0x11136,
    0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0, 0x116d0, 0x116da, 0x11730, 0x118e0, 0x11950, 0x11bf0,
    0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16130, 0x16a60, 0x16ac0, 0x16b50, 0x16d70, 0x1ccf0, 0x1d7ce, 0x1d7d8,
    0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e5f1, 0x1e950, 0x1fbf0,
];

/// The value of a character that Python's `\d` matches (a Unicode decimal digit), else None.
pub fn py_decimal(c: char) -> Option<u32> {
    let code = c as u32;
    let index = DIGIT_ZEROS.partition_point(|zero| *zero <= code);
    let zero = DIGIT_ZEROS[index.checked_sub(1)?];
    (code - zero < 10).then_some(code - zero)
}

/// int(text) of a run of Python `\d` characters, saturated at u64::MAX (every caller compares it with a small limit).
pub fn py_int(digits: &[char]) -> u64 {
    digits.iter().fold(0u64, |total, c| total.saturating_mul(10).saturating_add(u64::from(py_decimal(*c).unwrap_or(0))))
}

/// A match of REPEAT = `\{\s*(\d*)\s*(,?)\s*(\d*)\s*\}`: (group 1, group 3, end). Greedy matching takes the same
/// groups as Python's backtracking here: the parts take disjoint character sets in a fixed order.
pub struct Repeat {
    pub low: Vec<char>,
    pub high: Vec<char>,
    pub end: usize,
}

pub fn repeat_at(text: &[char], at: usize) -> Option<Repeat> {
    if text.get(at) != Some(&'{') {
        return None;
    }
    let mut i = at + 1;
    let spaces = |i: &mut usize| {
        while text.get(*i).is_some_and(|c| pystr::is_space(*c)) {
            *i += 1;
        }
    };
    let digits = |i: &mut usize| {
        let start = *i;
        while text.get(*i).is_some_and(|c| py_decimal(*c).is_some()) {
            *i += 1;
        }
        text[start..*i].to_vec()
    };
    spaces(&mut i);
    let low = digits(&mut i);
    spaces(&mut i);
    if text.get(i) == Some(&',') {
        i += 1;
    }
    spaces(&mut i);
    let high = digits(&mut i);
    spaces(&mut i);
    if text.get(i) != Some(&'}') {
        return None;
    }
    Some(Repeat { low, high, end: i + 1 })
}

/// grammar_limits.over: the 400 of one limit.
pub fn over(name: &str, limit: impl std::fmt::Display, field: &str, what: &str) -> ApiError {
    ApiError::param(format!("The JSON schema exceeds the structured output limit {name} = {limit} ({what})."), field)
        .with_code("constraint_limit")
}

/// Bound the branches of one combinator before the server does work for each of them.
pub(super) fn check_branches(d: &Dict, keyword: &str, field: &str) -> Result<(), ApiError> {
    if matches!(d.get(keyword), Some(Value::List(items)) if items.len() > MAX_ANYOF_BRANCHES) {
        return Err(over("MAX_ANYOF_BRANCHES", MAX_ANYOF_BRANCHES, field, &format!("branches of one {keyword}")));
    }
    Ok(())
}

/// grammar_limits._Pattern: a structural read of one regular expression (group depth, alternatives, counted
/// repeats, and the size with the repeats written out). Escapes skip one character; a character class is one unit.
/// Sizes saturate: every operation only grows them, so a saturated size is over every limit as Python's is.
struct PatternRead<'a> {
    text: &'a [char],
    at: usize,
    depth: usize,
    max_depth: usize,
    max_repeat: u64,
}

impl PatternRead<'_> {
    fn starts_with(&self, c: char, at: usize) -> bool {
        self.text.get(at) == Some(&c)
    }

    fn expansion(&mut self) -> u64 {
        self.alternation()
    }

    fn alternation(&mut self) -> u64 {
        let mut total = self.sequence();
        while self.at < self.text.len() && self.text[self.at] == '|' {
            self.at += 1;
            total = total.saturating_add(self.sequence());
        }
        total
    }

    fn sequence(&mut self) -> u64 {
        let mut total = 0u64;
        while self.at < self.text.len() && !"|)".contains(self.text[self.at]) {
            let size = self.atom();
            total = total.saturating_add(self.quantified(size));
        }
        total
    }

    fn atom(&mut self) -> u64 {
        let c = self.text[self.at];
        if c == '(' {
            self.at += 1;
            if self.starts_with('?', self.at) {
                // Scan a (?...) group prefix without crossing '(' or non-prefix syntax so inline flag groups
                // like (?i), (?-i), or (?imsx) close at ')' instead of skipping the rest of the pattern.
                let mut scan = self.at + 1;
                while scan < self.text.len()
                    && (self.text[scan].is_ascii_alphanumeric() || matches!(self.text[scan], '_' | '-' | '<'))
                {
                    scan += 1;
                }
                if scan < self.text.len() && self.text[scan] == ')' {
                    let body = &self.text[self.at + 1..scan];
                    let is_flag_group = body.iter().any(|ch| *ch != '-')
                        && body.iter().all(|ch| matches!(ch, 'a' | 'i' | 'L' | 'm' | 's' | 'u' | 'x' | '-'));
                    self.at = scan + 1;
                    if is_flag_group {
                        return 0;
                    }
                    self.max_depth = self.max_depth.max(self.depth + 1);
                    return 1;
                }
                self.depth += 1;
                self.max_depth = self.max_depth.max(self.depth);
                if scan < self.text.len() && ":=!>".contains(self.text[scan]) {
                    self.at = scan + 1;
                } else {
                    self.at += 1;
                }
            } else {
                self.depth += 1;
                self.max_depth = self.max_depth.max(self.depth);
            }
            let size = self.alternation();
            if self.at < self.text.len() && self.text[self.at] == ')' {
                self.at += 1;
            }
            self.depth -= 1;
            return size.max(1);
        }
        if c == '[' {
            self.at += 1;
            if self.starts_with('^', self.at) {
                self.at += 1;
            }
            if self.starts_with(']', self.at) {
                self.at += 1;
            }
            while self.at < self.text.len() && self.text[self.at] != ']' {
                self.at += if self.text[self.at] == '\\' { 2 } else { 1 };
            }
            self.at += 1;
            return 1;
        }
        self.at += if c == '\\' { 2 } else { 1 };
        1
    }

    fn quantified(&mut self, mut size: u64) -> u64 {
        while self.at < self.text.len() {
            let c = self.text[self.at];
            if "*+?".contains(c) {
                self.at += 1;
                continue;
            }
            let found = if c == '{' { repeat_at(self.text, self.at) } else { None };
            let Some(found) = found.filter(|m| !m.low.is_empty() || !m.high.is_empty()) else { return size };
            let low = py_int(&found.low);
            let high = if found.high.is_empty() { low } else { py_int(&found.high) };
            self.max_repeat = self.max_repeat.max(low).max(high);
            size = size.saturating_mul(high.max(low).max(1));
            self.at = found.end;
        }
        size
    }
}

/// grammar_limits.pattern_expansion: check one pattern against the per-pattern limits; returns its expansion.
pub fn pattern_expansion(text: &str, field: &str) -> Result<u64, ApiError> {
    if text.len() > MAX_PATTERN_BYTES {
        return Err(over("MAX_PATTERN_BYTES", MAX_PATTERN_BYTES, field, "bytes of one pattern"));
    }
    if text.matches('(').count() > MAX_PATTERN_GROUPS {
        return Err(over("MAX_PATTERN_GROUPS", MAX_PATTERN_GROUPS, field, "groups in one pattern"));
    }
    if text.matches('|').count() + 1 > MAX_PATTERN_ALTERNATIVES {
        return Err(over("MAX_PATTERN_ALTERNATIVES", MAX_PATTERN_ALTERNATIVES, field, "alternatives in one pattern"));
    }
    let chars: Vec<char> = text.chars().collect();
    // Every counted repeat in the text, also one that the structural read takes as a literal.
    let mut at = 0;
    while at < chars.len() {
        match repeat_at(&chars, at) {
            Some(found) => {
                for bound in [&found.low, &found.high] {
                    if !bound.is_empty() && py_int(bound) > MAX_PATTERN_REPEAT {
                        return Err(over(
                            "MAX_PATTERN_REPEAT",
                            MAX_PATTERN_REPEAT,
                            field,
                            "bound of a counted repeat in a pattern",
                        ));
                    }
                }
                at = found.end;
            }
            None => at += 1,
        }
    }
    let mut read = PatternRead { text: &chars, at: 0, depth: 0, max_depth: 0, max_repeat: 0 };
    let mut size = 0u64;
    while read.at < chars.len() {
        size = size.saturating_add(read.expansion());
        read.at += 1; // an unbalanced ) : the compiler refuses the pattern; keep reading for the limits
    }
    if read.max_depth > MAX_PATTERN_GROUP_DEPTH {
        return Err(over(
            "MAX_PATTERN_GROUP_DEPTH",
            MAX_PATTERN_GROUP_DEPTH,
            field,
            "nesting of groups in one pattern",
        ));
    }
    if size > MAX_PATTERN_EXPANSION {
        return Err(over(
            "MAX_PATTERN_EXPANSION",
            MAX_PATTERN_EXPANSION,
            field,
            "size of one pattern with its repeats written out",
        ));
    }
    Ok(size)
}

/// type(value) is int and value > limit.
fn int_over(value: Option<&Value>, limit: i64) -> bool {
    match value {
        Some(Value::Int(i)) => *i > limit,
        Some(Value::Big(text)) => !text.starts_with('-'),
        _ => false,
    }
}

/// The required names of an object schema.
pub(super) struct Required {
    /// For each property, in its order: a required name is its name.
    pub(super) properties: Vec<bool>,
    /// A required name is not a property.
    pub(super) unknown: bool,
}

impl Required {
    pub(super) fn of<'a>(properties: &Dict, names: impl Iterator<Item = &'a str>) -> Self {
        let mut required = Required { properties: vec![false; properties.len()], unknown: false };
        // Most schemas list the names in the order of the properties, so the next property comes before a lookup.
        let mut next = 0;
        for name in names {
            let is_next = properties.get_index(next).is_some_and(|(key, _)| key == name);
            match if is_next { Some(next) } else { properties.get_index_of(name) } {
                Some(at) => {
                    required.properties[at] = true;
                    next = at + 1;
                }
                None => required.unknown = true,
            }
        }
        required
    }
}

/// grammar_limits.GrammarBudget: the limits of all schemas that go into one request's grammar.
#[derive(Clone, Debug, Default)]
pub struct GrammarBudget {
    patterns: usize,
    expansion: u64,
    formats: usize,
    optional: usize,
}

impl GrammarBudget {
    pub fn new() -> Self {
        Self::default()
    }

    /// Charge `count` emitted regex patterns (such as raw-text length bounds) against `MAX_PATTERNS`.
    pub(crate) fn charge_patterns(&mut self, count: usize, field: &str) -> Result<(), ApiError> {
        self.patterns = self.patterns.saturating_add(count);
        if self.patterns > MAX_PATTERNS {
            return Err(over("MAX_PATTERNS", MAX_PATTERNS, field, "patterns in one request"));
        }
        Ok(())
    }

    /// GrammarBudget.check: walk every object in `schema` (also definitions, enum values and unknown keywords: a
    /// reference can point anywhere in the document). A key with a value of the keyword's type counts.
    pub fn check(&mut self, schema: &Value, field: &str) -> Result<(), ApiError> {
        let mut pending = vec![schema];
        while let Some(node) = pending.pop() {
            let d = match node {
                Value::List(items) => {
                    pending.extend(items);
                    continue;
                }
                Value::Dict(d) => d,
                _ => continue,
            };
            pending.extend(d.values());
            if let Some(Value::Str(pattern)) = d.get("pattern") {
                self.patterns += 1;
                if self.patterns > MAX_PATTERNS {
                    return Err(over("MAX_PATTERNS", MAX_PATTERNS, field, "patterns in one request"));
                }
                self.expansion = self.expansion.saturating_add(pattern_expansion(pattern, field)?);
                if self.expansion > MAX_PATTERN_TOTAL_EXPANSION {
                    return Err(over(
                        "MAX_PATTERN_TOTAL_EXPANSION",
                        MAX_PATTERN_TOTAL_EXPANSION,
                        field,
                        "size of all patterns in one request with their repeats written out",
                    ));
                }
            }
            if matches!(d.get("format"), Some(Value::Str(_))) {
                self.formats += 1;
                if self.formats > MAX_FORMATS {
                    return Err(over("MAX_FORMATS", MAX_FORMATS, field, "string formats in one request"));
                }
            }
            for key in ["minLength", "maxLength"] {
                if int_over(d.get(key), MAX_LENGTH_BOUND) {
                    return Err(over("MAX_LENGTH_BOUND", MAX_LENGTH_BOUND, field, key));
                }
            }
            for key in ["minItems", "maxItems"] {
                if int_over(d.get(key), MAX_ITEMS_BOUND) {
                    return Err(over("MAX_ITEMS_BOUND", MAX_ITEMS_BOUND, field, key));
                }
            }
            if let Some(Value::Dict(properties)) = d.get("properties") {
                let names = d.get("required").and_then(Value::as_list).unwrap_or_default();
                let required = Required::of(properties, names.iter().filter_map(Value::as_str));
                let optional = required.properties.iter().filter(|required| !**required).count();
                if optional > MAX_OPTIONAL_PROPERTIES {
                    return Err(over(
                        "MAX_OPTIONAL_PROPERTIES",
                        MAX_OPTIONAL_PROPERTIES,
                        field,
                        "properties that are not required, in one object",
                    ));
                }
                self.optional += optional;
                if self.optional > MAX_OPTIONAL_PROPERTIES_TOTAL {
                    return Err(over(
                        "MAX_OPTIONAL_PROPERTIES_TOTAL",
                        MAX_OPTIONAL_PROPERTIES_TOTAL,
                        field,
                        "properties that are not required, in one request",
                    ));
                }
            }
            for keyword in ["anyOf", "allOf", "oneOf"] {
                check_branches(d, keyword, field)?;
            }
            if matches!(d.get("enum"), Some(Value::List(items)) if items.len() > MAX_ENUM_VALUES) {
                return Err(over("MAX_ENUM_VALUES", MAX_ENUM_VALUES, field, "values of one enum"));
            }
        }
        Ok(())
    }
}

/// server/tests/test_structured_guard.py and test_structured_hostile.py.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::testing::{answer_request, chat, strict_tool, v};
    use crucible_chat::Dict;

    fn nested(depth: usize) -> String {
        format!("{}a{}", "(".repeat(depth), ")".repeat(depth))
    }

    fn string(key: &str, value: Value) -> Value {
        let mut d = Dict::new();
        d.insert("type".into(), Value::str("string"));
        d.insert(key.into(), value);
        Value::Dict(d)
    }

    fn pattern(text: &str) -> Value {
        string("pattern", Value::str(text))
    }

    /// guard.props: an object of \`count\` properties, the first \`required\` of them required.
    fn props(count: usize, required: usize, schema: &Value) -> Value {
        let names: Vec<String> = (0..count).map(|i| format!("p{i}")).collect();
        let properties: Dict = names.iter().map(|n| (n.clone(), schema.clone())).collect();
        Value::Dict(crate::dict! {
            "type" => "object", "properties" => properties,
            "required" => names[..required].iter().map(Value::str).collect::<Vec<_>>(),
        })
    }

    fn plain_string() -> Value {
        v(r#"{"type": "string"}"#)
    }

    fn limit_error(result: Result<Option<Value>, ApiError>) -> ApiError {
        let error = result.expect_err("a limit");
        assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_limit")), "{}", error.message);
        error
    }

    #[test]
    fn required_names_mark_their_properties() {
        let properties: Dict = ["a", "b", "c"].map(|name| (name.to_string(), Value::Null)).into();
        for (names, marks, unknown) in [
            (&[][..], [false, false, false], false),
            (&["c", "a", "c"], [true, false, true], false),
            (&["b", "d", "b"], [false, true, false], true),
        ] {
            let required = Required::of(&properties, names.iter().copied());
            assert_eq!((&required.properties[..], required.unknown), (&marks[..], unknown), "{names:?}");
        }
    }

    #[test]
    fn nested_40000_levels_are_a_limit_that_names_the_pattern() {
        let deep = nested(40000);
        let property = Value::Dict(
            crate::dict! {"type" => "object", "properties" => Value::Dict(crate::dict! {"a" => pattern(&deep)})},
        );
        let inner = Value::Dict(
            crate::dict! {"type" => "object", "properties" => Value::Dict(crate::dict! {"s" => pattern(&deep)})},
        );
        let parameters = Value::Dict(crate::dict! {
            "type" => "object", "properties" => Value::Dict(crate::dict! {"o" => inner}), "required" => vec![Value::str("o")],
        });
        for result in [
            answer_request(&pattern(&deep)),
            answer_request(&property),
            chat(&Value::Dict(crate::dict! {"tools" => strict_tool(&parameters), "tool_choice" => "required"})),
        ] {
            let error = limit_error(result);
            assert!(error.message.contains("pattern") && !error.message.contains("(((("), "{}", error.message);
        }
    }

    /// guard.CASES: (name, limit, schema at the limit, schema one step above it).
    fn cases() -> Vec<(&'static str, String, Value, Value)> {
        let at_expansion = "(ab){128}".repeat(8);
        let any_of = |n: usize| {
            Value::Dict(
                crate::dict! {"anyOf" => (0..n).map(|i| Value::Dict(crate::dict! {"const" => i})).collect::<Vec<_>>()},
            )
        };
        let enumeration =
            |n: usize| Value::Dict(crate::dict! {"enum" => (0..n).map(|i| Value::Int(i as i64)).collect::<Vec<_>>()});
        let items = |n: i64| {
            Value::Dict(crate::dict! {"type" => "array", "items" => v(r#"{"type": "integer"}"#), "minItems" => n})
        };
        let objects = |required: usize| {
            let properties: Dict =
                (0..4).map(|j| (format!("o{j}"), props(MAX_OPTIONAL_PROPERTIES, 0, &plain_string()))).collect();
            let names: Vec<Value> = (0..required).map(|j| Value::str(format!("o{j}"))).collect();
            Value::Dict(crate::dict! {"type" => "object", "properties" => properties, "required" => names})
        };
        let mut total_above = props(4, 4, &pattern(&at_expansion));
        if let Value::Dict(d) = &mut total_above {
            if let Some(Value::Dict(p)) = d.get_mut("properties") {
                p.insert("q".into(), pattern("a"));
            }
        }
        vec![
            (
                "MAX_PATTERN_BYTES",
                MAX_PATTERN_BYTES.to_string(),
                pattern(&"a".repeat(1024)),
                pattern(&"a".repeat(1025)),
            ),
            ("MAX_PATTERN_GROUP_DEPTH", "16".into(), pattern(&nested(16)), pattern(&nested(17))),
            (
                "MAX_PATTERN_GROUPS",
                "128".into(),
                pattern(&"(a)".repeat(128)),
                pattern(&format!("{}\\(", "(a)".repeat(128))),
            ),
            ("MAX_PATTERN_REPEAT", "128".into(), pattern("[a-z]{1,128}"), pattern("[a-z]{1,129}")),
            (
                "MAX_PATTERN_ALTERNATIVES",
                "256".into(),
                pattern(&vec!["a"; 256].join("|")),
                pattern(&vec!["a"; 257].join("|")),
            ),
            ("MAX_PATTERN_EXPANSION", "2048".into(), pattern(&at_expansion), pattern(&format!("{at_expansion}a"))),
            ("MAX_PATTERNS", "64".into(), props(64, 0, &pattern("a+")), props(65, 0, &pattern("a+"))),
            ("MAX_PATTERN_TOTAL_EXPANSION", "8192".into(), props(4, 0, &pattern(&at_expansion)), total_above),
            (
                "MAX_FORMATS",
                "32".into(),
                props(32, 0, &string("format", Value::str("email"))),
                props(33, 0, &string("format", Value::str("email"))),
            ),
            (
                "MAX_LENGTH_BOUND",
                "65536".into(),
                string("maxLength", Value::Int(MAX_LENGTH_BOUND)),
                string("maxLength", Value::Int(MAX_LENGTH_BOUND + 1)),
            ),
            ("MAX_ITEMS_BOUND", "65536".into(), items(MAX_ITEMS_BOUND), items(MAX_ITEMS_BOUND + 1)),
            ("MAX_OPTIONAL_PROPERTIES", "128".into(), props(133, 5, &plain_string()), props(133, 4, &plain_string())),
            ("MAX_OPTIONAL_PROPERTIES_TOTAL", "512".into(), objects(4), objects(3)),
            ("MAX_ANYOF_BRANCHES", "256".into(), any_of(256), any_of(257)),
            ("MAX_ENUM_VALUES", "1024".into(), enumeration(1024), enumeration(1025)),
        ]
    }

    #[test]
    fn each_limit_at_and_above() {
        for (name, limit, at, above) in cases() {
            assert!(answer_request(&at).unwrap_or_else(|e| panic!("{name}: {}", e.message)).is_some(), "{name}");
            let error = limit_error(answer_request(&above));
            assert!(error.message.contains(&format!("{name} = {limit}")), "{name}: {}", error.message);
        }
    }

    #[test]
    fn limits_hold_for_strict_tools() {
        for (name, _, at, above) in cases() {
            let wrap = |schema: &Value| {
                let object = Value::Dict(crate::dict! {
                    "type" => "object", "properties" => Value::Dict(crate::dict! {"v" => schema.clone()}),
                    "required" => vec![Value::str("v")],
                });
                props(1, 1, &object)
            };
            let body = |schema: &Value| {
                Value::Dict(crate::dict! {"tools" => strict_tool(&wrap(schema)), "tool_choice" => "required"})
            };
            assert!(chat(&body(&at)).unwrap_or_else(|e| panic!("{name}: {}", e.message)).is_some(), "{name}");
            limit_error(chat(&body(&above)));
        }
    }

    #[test]
    fn one_budget_for_the_answer_and_the_tools() {
        let uri = string("format", Value::str("uri"));
        let half = props(MAX_FORMATS / 2, 0, &uri);
        let format = Value::Dict(
            crate::dict! {"type" => "json_schema", "json_schema" => Value::Dict(crate::dict! {"name" => "x", "schema" => half.clone()})},
        );
        let body = |tool: &Value| {
            Value::Dict(
                crate::dict! {"response_format" => format.clone(), "tools" => strict_tool(&props(1, 1, tool)), "tool_choice" => "auto"},
            )
        };
        assert!(chat(&body(&half)).unwrap().is_some());
        limit_error(chat(&body(&props(MAX_FORMATS / 2 + 1, 0, &uri))));
    }

    #[test]
    fn a_tool_that_is_not_strict_has_no_grammar_and_no_grammar_limit() {
        let loose = Value::List(vec![Value::Dict(crate::dict! {
            "type" => "function",
            "function" => Value::Dict(crate::dict! {"name" => "f", "parameters" => props(1, 1, &pattern(&nested(40000)))}),
        })]);
        assert!(chat(&Value::Dict(crate::dict! {"tools" => loose, "tool_choice" => "auto"})).unwrap().is_none());
    }

    #[test]
    fn a_reference_target_outside_the_schema_keywords_counts() {
        let schema = Value::Dict(crate::dict! {"x-hidden" => pattern(&nested(17)), "$ref" => "#/x-hidden"});
        assert_eq!(answer_request(&schema).unwrap_err().status, 400);
    }

    #[test]
    fn a_property_named_pattern_is_a_property() {
        let schema =
            v(r#"{"type": "object", "properties": {"pattern": {"type": "string"}, "format": {"type": "string"}}}"#);
        assert!(answer_request(&schema).unwrap().is_some());
    }

    /// test_structured_hostile.py: refused patterns never quote the schema; ordinary ones and repeats of 128 are
    /// served.
    #[test]
    fn hostile_patterns() {
        let deep_star = format!("{}a{}", "(".repeat(20000), ")*".repeat(20000));
        let groups = format!("{}a{}", "(?:".repeat(65), ")".repeat(65));
        for text in [
            nested(40000),
            deep_star,
            nested(65),
            groups,
            "(a|b|c){1,5000}".into(),
            "[ab]{1,50000}x".into(),
            "a{1001}".into(),
            "(ab){2,1001}".into(),
            ".{1,129}".into(),
            ".{999}".into(),
            ".{129,}".into(),
            "[^\"]{1,500}".into(),
            "(.|x){1,300}".into(),
            "a{0,129}".into(),
        ] {
            let error = answer_request(&pattern(&text)).expect_err("refused");
            assert!(!error.message.contains("(((((((("), "{}", error.message);
        }
        for text in [
            ".{1,128}",
            "[^x]{1,128}",
            "^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
            "a{128,}",
            "^[a-z]{1,16}$",
            "(a|b)(c|d)",
            "[(]{1,128}",
            "a{0,128}",
        ] {
            let constraint = answer_request(&pattern(text)).unwrap().unwrap();
            assert_eq!(constraint.get("kind").and_then(Value::as_str), Some("json_schema"), "{text}");
        }
        let escaped = "\\(".repeat(100) + "x";
        assert!(answer_request(&pattern(&escaped)).unwrap().is_some());
        let sum = props(64, 0, &pattern("(a|b|c){1,128}"));
        assert!(answer_request(&sum).is_err());
        assert!(pattern_expansion("a{\u{661}\u{662}\u{669}}", "f").unwrap_err().message.contains("MAX_PATTERN_REPEAT"));
        assert_eq!(pattern_expansion("a{\u{661}\u{662}\u{668}}", "f").unwrap(), 128);
        assert_eq!(pattern_expansion("a{ 2 , 3 }", "f").unwrap(), 3);
        assert_eq!(pattern_expansion("a{1 2}", "f").unwrap(), 2);
    }

    #[test]
    fn many_formats_are_refused_and_thirty_two_are_served() {
        let date = string("format", Value::str("date"));
        assert!(answer_request(&props(32, 0, &date)).unwrap().is_some());
        let error = limit_error(answer_request(&props(33, 0, &date)));
        assert!(error.message.contains("MAX_FORMATS = 32"));
    }

    #[test]
    fn python_decimal_digits() {
        assert_eq!(py_decimal('7'), Some(7));
        assert_eq!(py_decimal('\u{669}'), Some(9));
        assert_eq!(py_decimal('\u{1d7d8}'), Some(0));
        assert_eq!(py_decimal('\u{1d7d7}'), Some(9));
        assert_eq!(py_decimal('\u{2155}'), None);
        assert_eq!(py_decimal('a'), None);
        assert_eq!(py_int(&['1', '2', '\u{663}']), 123);
    }

    #[test]
    fn leading_flag_group_does_not_bypass_pattern_limits() {
        // Exploit repro (H-3): (?i) followed by 127 nested {128} groups (894 bytes, <= 128 groups).
        let nested_127 = format!("(?i){}a{}", "(".repeat(127), "){128}".repeat(127));
        assert!(nested_127.len() <= MAX_PATTERN_BYTES);
        assert_eq!(nested_127.matches('(').count(), MAX_PATTERN_GROUPS);
        let err = pattern_expansion(&nested_127, "response_format").expect_err("(?i) nested {128} must be refused");
        assert_eq!((err.status, err.code.as_deref()), (400, Some("constraint_limit")));
        assert!(err.message.contains("MAX_PATTERN_GROUP_DEPTH"), "{}", err.message);
        limit_error(answer_request(&pattern(&nested_127)));

        // Depth > 16 after (?i), (?-i), (?imsx).
        for prefix in ["(?i)", "(?-i)", "(?imsx)"] {
            let deep = format!("{prefix}{}", nested(17));
            let err = pattern_expansion(&deep, "f").expect_err("deep pattern after flag group must be refused");
            assert!(err.message.contains("MAX_PATTERN_GROUP_DEPTH"), "{prefix}: {}", err.message);
        }

        // Expansion > 2048 at low depth after (?i) and malformed (?(.
        for hostile in ["(?i)((a){128}){17}", "(?-i)((a){128}){17}", "(?((a){128}){17})"] {
            let err = pattern_expansion(hostile, "f").expect_err("over-expansion after (? must be refused");
            assert!(err.message.contains("MAX_PATTERN_EXPANSION"), "{hostile}: {}", err.message);
        }
        limit_error(answer_request(&pattern("(?i)((a){128}){17}")));

        // Valid (?i)... and (?:...) patterns continue to pass.
        for valid in ["(?i)abc", "(?:abc)", "(?i)^[a-z]{1,16}$", &format!("(?i){}", nested(16))] {
            assert!(pattern_expansion(valid, "f").is_ok(), "valid pattern refused: {valid}");
            assert!(answer_request(&pattern(valid)).unwrap().is_some(), "valid pattern answer refused: {valid}");
        }
    }
}

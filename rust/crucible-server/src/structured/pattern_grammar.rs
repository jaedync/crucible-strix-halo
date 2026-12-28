//! server/pattern_grammar.py: the regex subset of a client `pattern`, and the form of it that the engine (xgrammar
//! 0.2.9, fsm_builder.cc) reads exactly. See the Python module docs for the three automaton steps that the engine form
//! avoids. [refusal] names a part of a pattern that the engine reads in another way than Python's re; [engine_pattern]
//! writes `(?:P)()` when the automaton can have two end states without edges out, and rewrites each group with `?` or
//! `{n,}` into a form with the same strings.
//!
//! The reader works on characters (Python indexes str by code point), in one pass with an explicit stack.
use super::grammar_limits::{py_decimal, py_int, MAX_PATTERN_BYTES};

/// The longest engine form of a pattern.
pub const MAX_ENGINE_PATTERN: usize = 32 * MAX_PATTERN_BYTES;
const FLAGS: &str = "(?i)";

/// pattern_grammar._Refused: the reason text.
#[derive(Debug)]
struct Refused(String);

fn refused<T>(reason: impl Into<String>) -> Result<T, Refused> {
    Err(Refused(reason.into()))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Leaf,
    Group,
    Anchor,
}

/// pattern_grammar._Atom: one item of a sequence. text: the engine text of the item with its quantifier, or None when
/// it is pattern[start:end] unchanged.
#[derive(Debug)]
struct Atom {
    kind: Kind,
    start: usize,
    end: usize,
    text: Option<Vec<char>>,
    quantified: bool,
    sinks: usize,
    edges: bool,
    anchors: Vec<char>,
}

impl Atom {
    fn new(kind: Kind, start: usize, end: usize) -> Atom {
        Atom { kind, start, end, text: None, quantified: false, sinks: 1, edges: true, anchors: vec![] }
    }

    fn size(&self) -> usize {
        match &self.text {
            None => self.end - self.start,
            Some(text) => text.len(),
        }
    }
}

/// pattern[a:b] with Python's clamping.
fn slice(p: &[char], a: usize, b: usize) -> &[char] {
    let b = b.min(p.len());
    &p[a.min(b)..b]
}

fn starts_with(p: &[char], prefix: &str, at: usize) -> bool {
    (at..).zip(prefix.chars()).all(|(i, c)| p.get(i) == Some(&c))
}

/// pattern_grammar.refusal: a reason when the engine reads `pattern` in another way than Python's re does, else None.
/// A pattern over max_bytes is not read.
pub fn refusal(pattern: &str, max_bytes: Option<usize>) -> Option<String> {
    read(pattern, max_bytes).err().map(|r| r.0)
}

/// pattern_grammar.engine_pattern: the pattern in the form that the engine reads exactly; `pattern` itself when it is
/// refused or over max_bytes (None: no limit, for the server's own regexes).
pub fn engine_pattern(pattern: &str, max_bytes: Option<usize>) -> String {
    read(pattern, max_bytes).unwrap_or_else(|_| pattern.to_string())
}

fn read(pattern: &str, max_bytes: Option<usize>) -> Result<String, Refused> {
    if max_bytes.is_some_and(|most| pattern.len() > most) {
        return Ok(pattern.to_string());
    }
    let p: Vec<char> = pattern.chars().collect();
    let mut total_len = p.len();
    let flags = pattern.starts_with(FLAGS);
    let mut at = if flags { FLAGS.len() } else { 0 };
    // The open groups, each a list of branches (lists of atoms); frames[0] is the whole pattern.
    let mut frames: Vec<Vec<Vec<Atom>>> = vec![vec![vec![]]];
    let mut openers: Vec<(usize, usize)> = vec![];
    while at < p.len() {
        let c = p[at];
        if c == '(' {
            let body = group_body(&p, at)?;
            frames.push(vec![vec![]]);
            openers.push((at, body));
            at = body;
        } else if c == ')' {
            let Some((start, body)) = openers.pop() else { return refused("an unmatched )") };
            let branches = frames.pop().expect("a frame per opener");
            for each in &branches {
                check_anchors(each)?;
            }
            let mut anchors: Vec<char> = branches.iter().flatten().flat_map(|a| a.anchors.iter().copied()).collect();
            anchors.sort_unstable();
            anchors.dedup();
            let mut atom = Atom::new(Kind::Group, start, at + 1);
            if branches.iter().flatten().any(|a| a.text.is_some()) {
                let mut text = slice(&p, start, body).to_vec();
                for (index, each) in branches.iter().enumerate() {
                    if index > 0 {
                        text.push('|');
                    }
                    text.extend(branch_text(&p, each, true));
                }
                text.push(')');
                atom.text = Some(text);
            }
            at += 1;
            (atom.sinks, atom.edges) = ends(&branches);
            atom.anchors = anchors;
            last_branch(&mut frames).push(atom);
        } else if c == '|' {
            frames.last_mut().expect("frames[0]").push(vec![]);
            at += 1;
        } else if c == '^' || c == '$' {
            let mut atom = Atom::new(Kind::Anchor, at, at + 1);
            atom.edges = false;
            atom.anchors = vec![c];
            last_branch(&mut frames).push(atom);
            at += 1;
        } else if "*+?{".contains(c) {
            at = quantify(&p, at, last_branch(&mut frames), &mut total_len)?;
        } else {
            let end = leaf_end(&p, at)?;
            last_branch(&mut frames).push(Atom::new(Kind::Leaf, at, end));
            at = end;
        }
    }
    if !openers.is_empty() {
        return refused("an unclosed group");
    }
    for branch in &frames[0] {
        check_anchors(branch)?;
    }
    let prefix = if flags { FLAGS } else { "" };
    let join = |anchors: bool| -> String {
        let parts: Vec<String> =
            frames[0].iter().map(|branch| branch_text(&p, branch, anchors).into_iter().collect()).collect();
        parts.join("|")
    };
    if ends(&frames[0]).0 >= 2 {
        let out = format!("{prefix}(?:{})()", join(false));
        if out.chars().count() > MAX_ENGINE_PATTERN {
            return refused(format!(
                "nested repeats {{n,}} whose engine form is over {MAX_ENGINE_PATTERN} characters"
            ));
        }
        return Ok(out);
    }
    if !frames[0].iter().flatten().any(|a| a.text.is_some()) {
        return Ok(pattern.to_string());
    }
    Ok(format!("{prefix}{}", join(true)))
}

fn last_branch(frames: &mut [Vec<Vec<Atom>>]) -> &mut Vec<Atom> {
    frames.last_mut().and_then(|f| f.last_mut()).expect("each frame has a branch")
}

/// pattern_grammar._text: the engine text of a branch; anchors=false leaves out its anchors.
fn branch_text(p: &[char], branch: &[Atom], anchors: bool) -> Vec<char> {
    let mut out = vec![];
    for atom in branch.iter().filter(|a| anchors || a.kind != Kind::Anchor) {
        match &atom.text {
            None => out.extend_from_slice(slice(p, atom.start, atom.end)),
            Some(text) => out.extend_from_slice(text),
        }
    }
    out
}

/// pattern_grammar._ends: (sinks, edges) of a group or of the whole pattern.
fn ends(branches: &[Vec<Atom>]) -> (usize, bool) {
    let edges = branches.iter().flatten().any(|a| a.edges);
    let mut sinks = 0;
    for branch in branches {
        let items: Vec<&Atom> = branch.iter().filter(|a| a.kind != Kind::Anchor).collect();
        if let Some(last) = items.last() {
            sinks += if items.iter().any(|a| a.edges) { last.sinks } else { last.sinks.max(1) };
        } else if !edges {
            sinks += 1;
        }
    }
    (sinks, edges)
}

/// _NAMED = `\(\?P?<[A-Za-z0-9_]+>`: the end of a named group's opener at `at`.
fn named_end(p: &[char], at: usize) -> Option<usize> {
    if !starts_with(p, "(?", at) {
        return None;
    }
    let mut i = at + 2;
    if p.get(i) == Some(&'P') {
        i += 1;
    }
    if p.get(i) != Some(&'<') {
        return None;
    }
    i += 1;
    let start = i;
    while p.get(i).is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_') {
        i += 1;
    }
    (i > start && p.get(i) == Some(&'>')).then_some(i + 1)
}

/// pattern_grammar._group_body: the index where the body of the group at `at` starts.
fn group_body(p: &[char], at: usize) -> Result<usize, Refused> {
    if !starts_with(p, "(?", at) {
        return Ok(at + 1);
    }
    if starts_with(p, "(?:", at) {
        return Ok(at + 3);
    }
    if let Some(end) = named_end(p, at) {
        return Ok(end);
    }
    if starts_with(p, "(?=", at) || starts_with(p, "(?!", at) {
        return refused("a lookahead assertion: the engine ignores it");
    }
    if starts_with(p, "(?<=", at) || starts_with(p, "(?<!", at) {
        return refused("a lookbehind assertion");
    }
    if starts_with(p, "(?>", at) {
        return refused("an atomic group");
    }
    if starts_with(p, FLAGS, at) {
        return refused("the flag (?i) after the start of the pattern");
    }
    let modifier: String = slice(p, at + 2, at + 3).iter().collect();
    refused(format!("the group modifier (?{modifier}"))
}

/// pattern_grammar._leaf_end.
fn leaf_end(p: &[char], at: usize) -> Result<usize, Refused> {
    let c = p[at];
    if c == '[' {
        return class_end(p, at);
    }
    if c != '\\' {
        return Ok(at + 1);
    }
    let Some(&escaped) = p.get(at + 1) else { return refused("a trailing backslash") };
    Ok(match escaped {
        'x' => at + 4,
        'u' if starts_with(p, "{", at + 2) => match (at + 3..p.len()).find(|i| p[*i] == '}') {
            Some(close) => close + 1,
            None => return refused("an unclosed \\u{"),
        },
        'u' => at + 6,
        'c' => at + 3,
        _ => at + 2,
    })
}

/// pattern_grammar._class_end: the index after the class that opens at `at` (fsm_builder.cc SkipCharacterClass).
fn class_end(p: &[char], at: usize) -> Result<usize, Refused> {
    let mut index = at + 1;
    if starts_with(p, "^", index) {
        index += 1;
    }
    if starts_with(p, "]", index) {
        return refused("an empty class [] or [^]: the engine refuses it, and Python reads ] as a member");
    }
    while index < p.len() {
        if p[index] == '\\' {
            index += 2;
        } else if p[index] == ']' {
            return Ok(index + 1);
        } else {
            index += 1;
        }
    }
    refused("an unclosed [")
}

/// _REPEAT = `\{(\d{1,9})(,(\d{1,9})?)?\}`: (m, Some(None) for "{m,}" or Some(Some(n)) for "{m,n}", end).
#[allow(clippy::type_complexity)] // the three groups of the regex, as Python's match gives them
fn strict_repeat(p: &[char], at: usize) -> Option<(u64, Option<Option<u64>>, usize)> {
    let digits = |start: usize| -> usize {
        let mut i = start;
        while i - start < 9 && p.get(i).is_some_and(|c| py_decimal(*c).is_some()) {
            i += 1;
        }
        i
    };
    if p.get(at) != Some(&'{') {
        return None;
    }
    let low_end = digits(at + 1);
    if low_end == at + 1 {
        return None;
    }
    let low = py_int(&p[at + 1..low_end]);
    match p.get(low_end) {
        Some('}') => Some((low, None, low_end + 1)),
        Some(',') => {
            let high_end = digits(low_end + 1);
            if p.get(high_end) != Some(&'}') {
                return None;
            }
            let high = (high_end > low_end + 1).then(|| py_int(&p[low_end + 1..high_end]));
            Some((low, Some(high), high_end + 1))
        }
        _ => None,
    }
}

/// The quantifier of _quantify for a group: "?" or the n of {n,}.
enum Safe {
    Optional,
    AtLeast(u64),
}

/// pattern_grammar._quantify: apply the quantifier at `at` to the last atom of `branch`; returns the index after it
/// and its lazy `?`.
fn quantify(p: &[char], at: usize, branch: &mut [Atom], total_len: &mut usize) -> Result<usize, Refused> {
    let Some(atom) = branch.last_mut() else { return refused("a quantifier with nothing to repeat") };
    if atom.kind == Kind::Anchor {
        return refused("a quantifier after an anchor");
    }
    if let Some(first) = atom.anchors.first() {
        return refused(format!("a quantifier on a group with an anchor {first} inside: the engine ignores it"));
    }
    if atom.quantified {
        return refused("a quantifier after a quantifier: Python 3.11 and later read it as possessive");
    }
    let c = p[at];
    let mut low: Option<u64> = None;
    let mut high: Option<u64> = if c == '?' { Some(1) } else { None };
    let mut end = at + 1;
    if c == '{' {
        let Some((m, rest, after)) = strict_repeat(p, at) else {
            return refused("a { that is not a repetition {m}, {m,} or {m,n} of at most 9 digits");
        };
        low = Some(m);
        end = after;
        high = match rest {
            Some(None) => None,
            Some(Some(n)) => Some(n),
            None => Some(m),
        };
        if high.is_some_and(|n| n < m) {
            return refused("a repetition {m,n} with n below m");
        }
    }
    if starts_with(p, "?", end) {
        end += 1; // a lazy quantifier: the engine skips the "?" and takes the same strings
    }
    if atom.kind == Kind::Group && (c == '?' || (low.is_some() && high.is_none())) {
        let quantifier = if c == '?' { Safe::Optional } else { Safe::AtLeast(low.expect("checked")) };
        let quant_len = end - atom.end;
        atom.text = Some(safe_form(p, atom, quantifier, quant_len, total_len)?);
    } else if let Some(text) = &mut atom.text {
        text.extend_from_slice(slice(p, atom.end, end));
    }
    atom.end = end;
    atom.quantified = true;
    if high == Some(0) {
        atom.sinks = 1;
        atom.edges = false;
    } else if !atom.edges {
        atom.sinks = 2;
    } else if high.is_none() {
        atom.sinks = 0;
    }
    Ok(end)
}

/// pattern_grammar._safe_form: the engine text of a group with `?` or with {n,}.
fn safe_form(
    p: &[char],
    group: &Atom,
    quantifier: Safe,
    quant_len: usize,
    total_len: &mut usize,
) -> Result<Vec<char>, Refused> {
    let size = group.size();
    let needed = match quantifier {
        Safe::Optional | Safe::AtLeast(0 | 1) => size.saturating_add(1),
        Safe::AtLeast(n) => size.saturating_mul(2).saturating_add((n - 1).to_string().len()).saturating_add(3),
    };
    let replaced = size.saturating_add(quant_len);
    let new_total = total_len.saturating_sub(replaced).saturating_add(needed);
    if needed > MAX_ENGINE_PATTERN || new_total > MAX_ENGINE_PATTERN {
        return refused(format!("nested repeats {{n,}} whose engine form is over {MAX_ENGINE_PATTERN} characters"));
    }
    *total_len = new_total;
    let text: Vec<char> = match &group.text {
        None => slice(p, group.start, group.end).to_vec(),
        Some(text) => text.clone(),
    };
    Ok(match quantifier {
        Safe::Optional => {
            let mut out = text[..text.len().saturating_sub(1)].to_vec();
            out.extend(['|', ')']);
            out
        }
        Safe::AtLeast(0) => [text, vec!['*']].concat(),
        Safe::AtLeast(1) => [text, vec!['+']].concat(),
        Safe::AtLeast(n) => {
            let mut out = text.clone();
            out.extend(format!("{{{}}}", n - 1).chars());
            out.extend(text);
            out.push('+');
            out
        }
    })
}

/// pattern_grammar._check_anchors: the engine ignores an anchor that is not at the start or the end of the pattern.
fn check_anchors(branch: &[Atom]) -> Result<(), Refused> {
    for (index, atom) in branch.iter().enumerate() {
        if atom.anchors.contains(&'^') && !branch[..index].iter().all(|b| is_anchor(b, '^')) {
            return refused(anchor_reason(atom, '^'));
        }
        if atom.anchors.contains(&'$') && !branch[index + 1..].iter().all(|a| is_anchor(a, '$')) {
            return refused(anchor_reason(atom, '$'));
        }
    }
    Ok(())
}

fn is_anchor(atom: &Atom, c: char) -> bool {
    atom.kind == Kind::Anchor && atom.anchors == [c]
}

fn anchor_reason(atom: &Atom, c: char) -> String {
    if atom.kind == Kind::Anchor {
        return format!("an anchor {c} inside the pattern: the engine ignores it");
    }
    let end = if c == '^' { "start" } else { "end" };
    format!("an anchor {c} in a group that is not at the {end} of the pattern: the engine ignores it")
}

/// The tables of server/tests/test_pattern_grammar.py (JSON, as Python wrote them).
#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::format_grammar::{EXACT, EXACT_ENGINE};
    use crate::structured::testing::{answer_request, spec, tool_request, v, wrap};
    use crucible_chat::Value;

    const PATTERN_REFUSED: &str = r###"{"a(?=b)b": "lookahead", "a(?!c)b": "lookahead", "(?<=a)b": "lookbehind", "(?<!a)b": "lookbehind", "(?>a)b": "atomic", "a(?i)b": "(?i)", "(?i:a)b": "modifier", "(?#x)a": "modifier", "(?P=n)a": "modifier", "(?": "modifier", "a++": "quantifier after a quantifier", "a*+": "quantifier after a quantifier", "a?+": "quantifier after a quantifier", "a{2}+": "quantifier after a quantifier", "a+??": "quantifier after a quantifier", "a{2}{3}": "quantifier after a quantifier", "a**": "quantifier after a quantifier", "(xb)?+c": "quantifier after a quantifier", "a+?*": "quantifier after a quantifier", "a{b": "repetition", "a{,3}": "repetition", "a{ 2}": "repetition", "a{2 }": "repetition", "a{2,1}": "repetition", "a{": "repetition", "a{1234567890}": "repetition", "a{-1}": "repetition", "{2}": "nothing to repeat", "*a": "nothing to repeat", "a|*": "nothing to repeat", "(*)": "nothing to repeat", "(?:+a)": "nothing to repeat", "(?i)*a": "nothing to repeat", "^*a": "anchor", "a$?": "anchor", "a^b": "anchor", "a$b": "anchor", "a|b^": "anchor", "$a": "anchor", "a^": "anchor", "^a|b$c": "anchor", "(^a|b)+": "anchor", "(a$)+": "anchor", "(^a)*b": "anchor", "c(^a)": "anchor", "(a$)c": "anchor", "(^a)?": "anchor", "((^a))+": "anchor", "(^a){2}": "anchor", "(^a){0}": "anchor", "(?:a$)??": "anchor", "((^a)(^b))": "anchor", "(a|(b$))c": "anchor", "x(?:(^a))": "anchor", "(a(^b))": "anchor", "((a$)b)": "anchor", "(a": "unclosed", "((a)": "unclosed", "a)": "unmatched", "[a": "unclosed", "[]a]": "empty", "[^]a]": "empty", "a\\": "backslash"}"###;
    const PATTERN_SERVED: &str = r###"["", "^[A-Z]{2}(-[0-9]+)?$", "(?i)^ab$", "^a|^b$", "^^a$$", "^$", "^|a", "a+?", "a*?", "a??", "(a){2}?", "(a){2,}?", "(a){1,3}?", "(?:a)", "(?<n>a)b", "(?P<n>a)b", "\\{", "a}", "}", "[a-]", "[-a]", "[a\\]]", "[[]", "\\d+(\\.\\d+)?", "a{0}", "a{2,}", "a{0,0}", "(a|)", "()", "(|)", "a|", "\\^a\\$", "[\\^$]", "[(]{1,128}", "\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(\\(x", "(?i)", "a{01}", "(ab+|c){2,}", "[^\"]", "(^\\d{5}$)|(^\\d{5}-\\d{4}$)", "(^a|b)c", "(^(^a))b", "((^a)|b)c", "a(b|c$)", "^(^a$)$", "(^a)(b$)", "(?:^a|^b)$", "(^a|b)|c", "(^\\w{2}$)|(^a-\\w$)", "(^a)", "(a$)", "(a|^b)", "(?<n>^a)b", "(?i)(^a)", "a]", "]", "]{2}", "(])+", "a]b|]"]"###;
    const PATTERN_REWRITTEN: &str = r###"[["^[A-Z]{2}(-[0-9]+)?$", "^[A-Z]{2}(-[0-9]+|)$"], ["^[0-9]{2}(\\.[0-9]+)?$", "^[0-9]{2}(\\.[0-9]+|)$"], ["(ab+)?", "(ab+|)"], ["(ab+)??", "(ab+|)"], ["a(?:xb+)?c", "a(?:xb+|)c"], ["(?<n>xb+)?c", "(?<n>xb+|)c"], ["(?P<n>xb+)?c", "(?P<n>xb+|)c"], ["(?i)(ab)?", "(?i)(ab|)"], ["(ab+|c){0,}", "(ab+|c)*"], ["(ab+|c){0,}?", "(ab+|c)*"], ["(ab+|c){1,}", "(ab+|c)+"], ["(ab+|c){2,}", "(ab+|c){1}(ab+|c)+"], ["(ab+|c){3,}?", "(ab+|c){2}(ab+|c)+"], ["(ab+|c){128,}", "(ab+|c){127}(ab+|c)+"], ["((ab+)?c){2,}", "((ab+|)c){1}((ab+|)c)+"], ["(x(b)?)?c", "(x(b|)|)c"], ["[(]((a)?)?\\)", "[(]((a|)|)\\)"], ["(a|b)?", "(?:(a|b|))()"], ["()?", "(?:(|))()"], ["^a(xb+)?c|(d)?$", "(?:a(xb+|)c|(d|))()"]]"###;
    const PATTERN_KEPT: &str = r###"["", "a?", "[ab]?", "\\d?", ".?", "\\(?", "a{2,}", "\\d{3,}", "[a-z]{0,}", "(ab)+", "(ab)*", "(ab){2}", "(ab){0,3}", "(ab)+?", "(ab){0,1}", "a(b)c", "(?:a|b)*", "[\\^$]", "\\^a\\$", "^[a-z]+\\.\\d{2}$", "^^a$$", "^$", "(?i)^ab$", ".{1,128}", "a|", "(a|)", "(a|b)c", "(ab+|c)+", "a(b|cd*)*", "(^a|b)c", "^(^a$)$", "a]", "]{2}"]"###;
    const PATTERN_WRAPPED: &str = r###"[["a{1,2}|a", "(?:a{1,2}|a)()"], ["ab{0,2}|a", "(?:ab{0,2}|a)()"], ["^a|^b$", "(?:a|b)()"], ["(a|c*){1,2}|a", "(?:(a|c*){1,2}|a)()"], ["x(a|b)", "(?:x(a|b))()"], ["(?i)^a|b$", "(?i)(?:a|b)()"], ["a(|)", "(?:a(|))()"], ["a()*", "(?:a()*)()"], ["(^\\d{5}$)|(^\\d{5}-\\d{4}$)", "(?:(^\\d{5}$)|(^\\d{5}-\\d{4}$))()"], ["a(b|c$)", "(?:a(b|c$))()"], ["^(^a)|(b$)$", "(?:(^a)|(b$))()"], ["(^)|a", "(?:(^)|a)()"]]"###;

    fn texts(table: &str) -> Vec<String> {
        v(table).as_list().expect("a list").iter().map(|x| x.as_str().expect("text").to_string()).collect()
    }

    fn pairs(table: &str) -> Vec<(String, String)> {
        v(table)
            .as_list()
            .expect("a list")
            .iter()
            .map(|p| {
                (p.as_list().unwrap()[0].as_str().unwrap().into(), p.as_list().unwrap()[1].as_str().unwrap().into())
            })
            .collect()
    }

    fn refusal_of(pattern: &str) -> Option<String> {
        refusal(pattern, Some(MAX_PATTERN_BYTES))
    }

    fn engine_of(pattern: &str) -> String {
        engine_pattern(pattern, Some(MAX_PATTERN_BYTES))
    }

    fn nested_repeats(levels: usize) -> String {
        let mut pattern = String::from("a");
        for _ in 0..levels {
            pattern = format!("({pattern}){{2,}}");
        }
        pattern
    }

    #[test]
    fn each_part_that_the_engine_reads_in_another_way_is_refused() {
        for (pattern, word) in v(PATTERN_REFUSED).as_dict().unwrap() {
            let reason = refusal_of(pattern).unwrap_or_else(|| panic!("{pattern} is served"));
            assert!(reason.contains(word.as_str().unwrap()), "{pattern}: {reason}");
        }
    }

    #[test]
    fn the_subset_is_served() {
        for pattern in texts(PATTERN_SERVED) {
            assert_eq!(refusal_of(&pattern), None, "{pattern}");
        }
    }

    #[test]
    fn each_exact_format_regex_is_in_the_subset_and_kept() {
        let wrapped = ["date", "time", "date-time", "ipv4", "ipv6"];
        for ((name, regex), (engine_name, engine)) in EXACT.iter().zip(EXACT_ENGINE.iter()) {
            assert_eq!(name, engine_name);
            assert_eq!(refusal(regex, None), None, "{name}");
            let expected = if wrapped.contains(name) { format!("(?:{regex})()") } else { regex.clone() };
            assert_eq!(*engine, expected, "{name}");
        }
    }

    #[test]
    fn a_pattern_over_the_byte_limit_is_left_to_the_grammar_limits() {
        let long = format!("a(?=b){}", "a".repeat(MAX_PATTERN_BYTES));
        assert_eq!(refusal_of(&long), None);
        assert_eq!(engine_of(&long), long);
    }

    #[test]
    fn nested_repeats_whose_engine_form_is_too_long_are_refused() {
        assert_eq!(refusal_of(&nested_repeats(11)), None);
        assert!(refusal_of(&nested_repeats(12)).unwrap().contains("engine form"));
        assert!(refusal_of(&nested_repeats(150)).unwrap().contains("engine form"));
    }

    #[test]
    fn each_optional_group_and_open_repeat_is_rewritten() {
        for (pattern, expected) in pairs(PATTERN_REWRITTEN) {
            assert_eq!(engine_of(&pattern), expected, "{pattern}");
        }
    }

    #[test]
    fn other_patterns_come_back_unchanged() {
        for pattern in texts(PATTERN_KEPT) {
            assert_eq!(engine_of(&pattern), pattern);
        }
    }

    #[test]
    fn a_pattern_with_two_ends_without_edges_out_gets_the_end_group() {
        for (pattern, expected) in pairs(PATTERN_WRAPPED) {
            assert_eq!(engine_of(&pattern), expected, "{pattern}");
        }
    }

    #[test]
    fn a_pattern_over_the_byte_limit_comes_back_as_it_is() {
        let nest = format!("{}a{}", "(".repeat(40000), ")".repeat(40000));
        let optional = format!("{}a{}", "(".repeat(2000), ")?".repeat(2000));
        for pattern in [nest, optional] {
            assert_eq!(engine_of(&pattern), pattern);
        }
    }

    /// Python reads \d as any Unicode decimal digit and int() takes it: "(ab){٣,}" is (ab){3,}.
    #[test]
    fn a_unicode_digit_counts_as_python_reads_it() {
        assert_eq!(engine_of("(ab){\u{663},}"), "(ab){2}(ab)+");
        assert!(refusal_of("a{ 2 , 3 }").unwrap().contains("not a repetition"));
    }

    #[test]
    fn a_refused_pattern_is_a_400_on_both_paths() {
        for pattern in ["a(?=b)b", "a++", "a{b", "a^b"] {
            let schema = wrap(&Value::Dict(crate::dict! {"type" => "string", "pattern" => pattern}));
            for error in [answer_request(&schema).unwrap_err(), tool_request(&schema).unwrap_err()] {
                assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_keyword")), "{pattern}");
                assert!(
                    error.message.contains("pattern") && error.message.contains("#/properties/x"),
                    "{}",
                    error.message
                );
            }
        }
    }

    #[test]
    fn an_anchor_at_the_edge_of_a_group_is_served_on_both_paths() {
        let pattern = r"(^\d{5}$)|(^\d{5}-\d{4}$)";
        let engine_form = r"(?:(^\d{5}$)|(^\d{5}-\d{4}$))()";
        let answer =
            spec(&answer_request(&Value::Dict(crate::dict! {"type" => "string", "pattern" => pattern})).unwrap());
        assert_eq!(answer.get("pattern").and_then(Value::as_str), Some(engine_form));
        let inner = crate::dict! {"type" => "string", "pattern" => pattern};
        let object = Value::Dict(crate::dict! {
            "type" => "object", "properties" => Value::Dict(crate::dict! {"v" => Value::Dict(inner)}),
            "required" => vec![Value::str("v")],
        });
        let tool = tool_request(&wrap(&object)).unwrap();
        let text = tool.unwrap().get("spec").and_then(Value::as_str).unwrap().to_string();
        assert!(text.contains(&crucible_chat::pyjson::dumps(&Value::str(engine_form))));
    }

    #[test]
    fn the_spec_holds_the_engine_pattern() {
        let x = v(r#"{"type": "string", "pattern": "^[A-Z]{2}(-[0-9]+)?$", "title": "t"}"#);
        let answer = spec(&answer_request(&wrap(&x)).unwrap());
        let expected = v(r#"{"type": "string", "pattern": "^[A-Z]{2}(-[0-9]+|)$"}"#);
        let got = answer.get("properties").and_then(|p| p.get("x")).unwrap();
        assert_eq!(crucible_chat::pyjson::dumps(got), crucible_chat::pyjson::dumps(&expected));
        let kept = wrap(&v(r#"{"type": "string", "pattern": "^[a-z]+(-[0-9])*$"}"#));
        let constraint = answer_request(&kept).unwrap().unwrap();
        assert_eq!(constraint.get("spec").and_then(Value::as_str).unwrap(), crate::structured::compact(&kept).unwrap());
    }

    #[test]
    fn cumulative_engine_pattern_length_is_bounded_across_all_groups() {
        // Exploit repro (H-3): (?i) + 11 consecutive nested {2,} groups (741 bytes -> ~203 KiB).
        let multi = format!("(?i){}", nested_repeats(11).repeat(11));
        assert!(multi.len() <= MAX_PATTERN_BYTES);
        let reason = refusal_of(&multi).expect("cumulative engine pattern over MAX_ENGINE_PATTERN must be refused");
        assert!(reason.contains("engine form"), "{reason}");

        // Two consecutive nested_repeats(11) already exceed 32,768 chars (36,848 chars).
        let two = nested_repeats(11).repeat(2);
        assert!(refusal_of(&two).expect("two nested_repeats(11) exceed MAX_ENGINE_PATTERN").contains("engine form"));

        // Eight depth-8 character-class groups pass grammar_limits (expansion 8 * 256 = 2048) yet expand to ~180 KiB.
        let mut class_group = format!("[{}]", "a".repeat(78));
        for _ in 0..8 {
            class_group = format!("({class_group}){{2,}}");
        }
        let eight = class_group.repeat(8);
        assert!(eight.len() <= MAX_PATTERN_BYTES);
        assert!(refusal_of(&eight).expect("eight class groups exceed MAX_ENGINE_PATTERN").contains("engine form"));
        let err = answer_request(&Value::Dict(crate::dict! {"type" => "string", "pattern" => eight.as_str()}))
            .expect_err("cumulative pattern expansion must fail with 400");
        assert_eq!((err.status, err.code.as_deref()), (400, Some("constraint_keyword")));

        // Valid (?i)... patterns under MAX_ENGINE_PATTERN continue to pass.
        assert_eq!(refusal_of("(?i)abc"), None);
        assert_eq!(engine_of("(?i)abc"), "(?i)abc");
        assert_eq!(refusal_of(&format!("(?i){}", nested_repeats(11))), None);
        assert!(engine_of(&format!("(?i){}", nested_repeats(11))).chars().count() <= MAX_ENGINE_PATTERN);
    }
}

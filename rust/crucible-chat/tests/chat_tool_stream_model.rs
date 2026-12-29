//! Replay decoded chunks, not parser states. No synthetic parser or mock decoder.
use crucible_chat::glm5next::{self as glm, Glm5NextStreamParser};
use crucible_chat::muse_glimmer::{self as muse, MuseGlimmerStreamParser};
use crucible_chat::pyjson;
use crucible_chat::thinking::ThinkSplitter;
use crucible_chat::tools::hy4;
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::Value;
use serde::Deserialize;
use serde_json::{json, Value as Json};
use std::collections::BTreeSet;
use std::process::Command;

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct Profile {
    f: String,
    kind: String,
    ignore: bool,
    parts: Vec<String>,
}

// Input atoms are bytes, independent of what the model expects the parser to do.
// A is longer than every plain-text delimiter. V is a multibyte scalar.
const A: &str = "水水水水水水水水";
const GAP: &str = "                         ";
const INVOKE: &str = "<atem:invoke name='f'>";
const PARAM: &str = "<atem:parameter name='x'>";
const GHEAD: &str = "f<arg_key>x</arg_key><arg_value>";

impl Profile {
    fn piece(&self, x: &str) -> String {
        let h = self.f == "H";
        let g = self.f == "G";
        let end = if h { hy4::CALL_END } else { "</tool_call>" };
        let value_end = if h {
            hy4::ARG_VALUE_END
        } else if g {
            "</arg_value>"
        } else {
            "</parameter>"
        };
        match x {
            "A" => A,
            "blank" => "            ",
            "R" => "plan",
            "V" => "雪",
            "Z" => "!",
            "lt" => "<",
            "<" | "t" | "o" | "l" | "_" | "c" | "a" | ">" => x,
            "r1" => "</th",
            "r2" if h => "ink:opensource>",
            "r2" => "ink>",
            "p" | "between1" => "<tool_c",
            "op" if h => "alls:opensource>",
            "between2" if h => "all:opensource>",
            "op" | "between2" => "all>",
            "fn" if h => return format!("{}f{}", hy4::CALL, hy4::ARG_KEY),
            "fn" => "<function=f>",
            "padded" => return format!("{}f{GAP}", hy4::CALL),
            "key" => hy4::ARG_KEY,
            "x" | "j" if h => return format!("{x}{}{}", hy4::ARG_KEY_END, hy4::ARG_VALUE),
            "x" | "j" => return format!("<parameter={x}>"),
            "inner" => return format!("{{\"k\":[\"{end}{value_end}"),
            "reverse" => return format!("{{\"k\":[\"{value_end}{end}"),
            "jsonEnd" => r#"\"q"]}"#,
            "v1" => &value_end[..4],
            "v2" => &value_end[4..],
            "c1" if self.f == "Q" => "</function></tool_c",
            "c1" => "</tool_c",
            "c2" => &end[8..],
            "again" => return format!("{}{}雪{value_end}", if h { hy4::ARG_KEY } else { "" }, self.piece("x")),
            "next" if h => hy4::CALL,
            "next" => "<tool_call>",
            "blockEnd" => hy4::CALLS_END,
            "nested" if h => return format!("{}{}{end}", hy4::CALL, hy4::CALL),
            "nested" => "<tool_call></tool_call>",
            "empty" if self.f == "Q" => "<function=f></function></tool_call>",
            "empty" => return format!("f{end}"),
            "think1" => "<thi",
            "think2" => "nk>",
            "gval" => "f<arg_key>j</arg_key><arg_value>",
            "gdup" => return format!("{GHEAD}1</arg_value>{}2</arg_value>", &GHEAD[1..]),
            "gHead" => return format!("{GHEAD}a"),
            "gRaw" => return format!("{GHEAD}\"hi</arg_value></tool_call>"),
            "obs1" => "<|obs",
            "obs2" => "ervation|>",
            "user" => glm::USER_TOKEN,
            "turn" if g => glm::OBSERVATION_TOKEN,
            "turn" => muse::EOT_TOKEN,
            "eos" if g => glm::ENDOFTEXT_TOKEN,
            "eos" => muse::EOS_TOKEN,
            "id" => return format!("{A}{}", self.piece("turn")),
            "missing" => A,
            _ => return muse_piece(x),
        }
        .to_owned()
    }

    fn expand(&self, xs: &[String]) -> String {
        xs.iter().map(|x| self.piece(x)).collect()
    }

    fn needs_tail(&self) -> bool {
        matches!(self.kind.as_str(), "tail" | "deferred")
    }

    fn token(&self) -> Option<u32> {
        match (self.f.as_str(), self.kind.as_str()) {
            ("G", "id") => Some(154829),
            ("G", "missing") => Some(154820),
            ("M", "id") => Some(muse::EOT_TOKEN_ID),
            ("M", "missing") => Some(muse::EOS_TOKEN_ID),
            _ => None,
        }
    }

    fn argument(&self, code: &str) -> String {
        match code {
            "empty" => "{}",
            "number" => r#"{"x":1}"#,
            "string" => r#"{"x":"雪"}"#,
            "object" => {
                let inner = if self.kind == "reverse" { "reverse" } else { "inner" };
                return format!("{{\"j\":{}{}}}", self.piece(inner), self.piece("jsonEnd"));
            }
            "rawTurn" => return json!({"x":format!("a{}",self.piece("turn"))}).to_string(),
            "literal" => r#"{"x":"hi</atem:parameter>end"}"#,
            "left" => r#"{"x":"\"hi"}"#,
            "right" => r#"{"y":"end\""}"#,
            "pair" => r#"{"x":"\"hi","y":"end\""}"#,
            other => panic!("Unknown call {other}"),
        }
        .to_owned()
    }

    fn fragment(&self, x: &str) -> String {
        match x {
            "name" => String::new(),
            "head" => r#"{"x":""#.into(),
            "quote" => "\"".into(),
            "object" => {
                let mut bytes = self.argument(x);
                bytes.pop();
                bytes
            }
            "V" => self.piece("V"),
            _ => panic!("Unknown argument piece {x}"),
        }
    }
}

fn muse_piece(x: &str) -> String {
    match x {
        "start1" => "<|sta",
        "start2" => "rt|>assistant",
        "eom" => muse::EOM_TOKEN,
        "self" => " to=self<|message|>",
        "h1" => " to=self",
        "h2" => muse::MESSAGE_TOKEN,
        "recipient" => " to=user<|message|>",
        "tool" => " to=f<|message|>",
        "open" => muse::ATEM_CALLS_OPEN,
        "a1" => "<atem:",
        "a2" => "function_calls>",
        "wrap" => muse::ATEM_CALLS_CLOSE,
        "invoke" => INVOKE,
        "endI" => muse::ATEM_INVOKE_CLOSE,
        "param" => return format!("{PARAM}1{}", muse::ATEM_PARAM_CLOSE),
        "paramHead" => return format!("{PARAM}a"),
        "paramEnd" | "literal" => muse::ATEM_PARAM_CLOSE,
        "badName" => "<atem:invoke name='f' name='g'>",
        "badAttr" => "<atem:parameter name='x' name='y'>1</atem:parameter>",
        "junk" => "preamble",
        "more" => "more",
        "quote" => return format!("{PARAM}\"hi"),
        "sibling" => "<atem:parameter name='y'>",
        "quoteEnd" => "end\"</atem:parameter>",
        other => panic!("Unknown input {other}"),
    }
    .to_owned()
}

fn xml(flavor: Flavor) -> ToolOutput {
    let tool = pyjson::loads(r#"{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string"},"j":{"type":"object"}}}}}"#).unwrap();
    let req =
        ToolRequest { tools: vec![tool], tool_choice: Value::str("auto"), parallel_tool_calls: true, constraint: true };
    ToolOutput::new(flavor, req, true, false).unwrap()
}

#[derive(Deserialize)]
struct Nat {
    #[serde(rename = "#bigint")]
    digits: String,
}
impl Nat {
    fn n(&self) -> usize {
        self.digits.parse().unwrap()
    }
}

#[derive(Deserialize)]
struct Snapshot {
    text: Vec<String>,
    thought: Vec<String>,
    calls: Vec<String>,
    partial: Vec<String>,
    indices: Vec<Nat>,
    hold: Vec<String>,
    gap: Nat,
    phase: String,
    stopped: bool,
    eos: bool,
    bad: Vec<String>,
    why: String,
}

#[derive(Deserialize)]
struct State {
    pc: String,
    pos: Nat,
    p: Profile,
    a: Snapshot,
    extra: Nat,
    late: Vec<String>,
    #[serde(rename = "lateReason")]
    late_reason: bool,
    #[serde(rename = "lateArg")]
    late_arg: bool,
}
#[derive(Deserialize)]
struct Step {
    #[serde(rename = "mbt::actionTaken")]
    action: String,
    #[serde(rename = "mbt::nondetPicks")]
    picks: Json,
    s: State,
}

fn field<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap()
}
fn items(v: &Value) -> &[Value] {
    v.get("tool_calls").and_then(Value::as_list).unwrap_or_default()
}

// Keep IDs for identity checks, but do not compare fresh random IDs across parsers.
#[derive(Default, Debug, PartialEq, Eq)]
struct Output {
    text: String,
    thought: String,
    args: Vec<String>,
    why: String,
    bad: Vec<String>,
    eos: bool,
    stopped: bool,
}

fn error(code: &str, f: &str) -> String {
    match (f, code) {
        ("G", "duplicate") => "duplicate argument \"x\" inside <tool_call>",
        ("G", "cut") => "unterminated <tool_call> block at end of generation",
        ("G", "interrupted") => "unterminated <tool_call> before end-of-turn token",
        ("M", "duplicate") => "duplicate ATEM parameter \"x\"",
        ("M", "cut") => muse::UNTERMINATED_CALL,
        ("M", "attr") => "duplicate name attribute on ATEM tag",
        ("M", "inside") => "unexpected text inside <atem:invoke> block",
        ("M", "garbage") => "malformed or incomplete <atem:invoke> block",
        ("Q" | "H", _) => code,
        _ => panic!("Unknown error {code}"),
    }
    .into()
}

impl State {
    fn errors(&self) -> Vec<String> {
        self.a.bad.iter().map(|e| error(e, &self.p.f)).collect()
    }
    fn expected(&self) -> Output {
        let mut args: Vec<_> = self.a.calls.iter().map(|arg| self.p.argument(arg)).collect();
        assert!(self.a.indices.iter().map(Nat::n).eq(0..args.len()));
        if !self.a.partial.is_empty() {
            args.push(self.a.partial.iter().map(|x| self.p.fragment(x)).collect());
        }
        Output {
            text: self.p.expand(&self.a.text),
            thought: self.p.expand(&self.a.thought),
            args,
            why: self.a.why.clone(),
            bad: if self.a.why.is_empty() { vec![] } else { self.errors() },
            eos: self.a.eos,
            stopped: self.a.stopped,
        }
    }
}

#[derive(Default)]
struct Wire {
    out: Output,
    ids: Vec<String>,
    xml_message: Option<String>,
}
impl Wire {
    fn accept(&mut self, reasoning: &str, text: &str, deltas: &[Value], at: &str) {
        self.out.thought.push_str(reasoning);
        self.out.text.push_str(text);
        for delta in deltas {
            assert_eq!(items(delta).len(), 1, "{at} delta cardinality");
            let item = &items(delta)[0];
            let Some(Value::Int(index)) = item.get("index") else { panic!("{at} missing index") };
            let func = item.get("function").unwrap();
            if item.get("id").is_some() {
                let id = field(item, "id");
                assert!(!id.is_empty() && !self.ids.iter().any(|s| s == id), "{at} repeated ID");
                assert_eq!(*index, self.ids.len() as i64, "{at} new index");
                assert_eq!(field(item, "type"), "function", "{at} type");
                assert_eq!(field(func, "name"), "f", "{at} name");
                self.ids.push(id.into());
                self.out.args.push(String::new());
            }
            assert_eq!(*index, self.ids.len() as i64 - 1, "{at} continuation index");
            self.out.args.last_mut().unwrap().push_str(field(func, "arguments"));
        }
    }

    fn reconcile(&self, calls: &[Value], at: &str) {
        assert_eq!(self.ids.len(), calls.len(), "{at} final count");
        for (i, call) in calls.iter().enumerate() {
            assert_eq!(field(call, "id"), self.ids[i], "{at} final ID");
            let func = call.get("function").unwrap();
            assert_eq!(field(func, "name"), "f", "{at} final name");
            assert_eq!(field(func, "arguments"), self.out.args[i], "{at} final bytes");
        }
    }
}

enum Parser {
    Xml(Box<ToolOutput>, ThinkSplitter),
    Glm(Glm5NextStreamParser),
    Muse(MuseGlimmerStreamParser),
}

impl Parser {
    fn new(p: &Profile) -> Self {
        let thinking = matches!(p.kind.as_str(), "mix" | "thought");
        match p.f.as_str() {
            "Q" => Self::Xml(Box::new(xml(Flavor::Qwen4)), ThinkSplitter::new(thinking, "</think>", None)),
            "H" => Self::Xml(Box::new(xml(Flavor::Hy4)), ThinkSplitter::new(thinking, hy4::THINK_END, None)),
            "M" => Self::Muse(MuseGlimmerStreamParser::new().with_ignore_eos(p.ignore)),
            "G" => Self::Glm(Glm5NextStreamParser::new(false).with_ignore_eos(p.ignore)),
            other => panic!("Unknown family {other}"),
        }
    }

    fn feed(&mut self, w: &mut Wire, token: Option<u32>, piece: &str, at: &str) {
        match self {
            Self::Xml(p, t) => {
                let (thought, answer) = t.feed(piece, token);
                let text = p.feed(&answer).unwrap();
                w.accept(&thought, &text, &p.take_deltas(), at);
                w.out.stopped = p.stream.as_ref().unwrap().stopped;
            }
            Self::Glm(p) => {
                let d = p.feed_token(token, piece);
                w.accept(&d.reasoning_content, &d.content, &d.tool_calls, at);
                w.out.eos = p.stopped();
            }
            Self::Muse(p) => {
                let d = p.feed_token(token, piece);
                w.accept(&d.reasoning_content, &d.content, &d.tool_calls, at);
                w.out.eos = p.stopped();
            }
        }
    }

    fn check_pending(&self, s: &State, at: &str) {
        let hold = s.p.expand(&s.a.hold);
        let phase = s.a.phase.as_str();
        match self {
            Self::Xml(p, t) => {
                let expected = if phase == "text" { hold.as_str() } else { "" };
                assert_eq!(p.pending, expected, "{at} pending text");
                assert_eq!(t.pending(), if phase == "reason" { &hold } else { "" }, "{at} pending thought");
                let parts = &s.p.parts[..s.pos.n()];
                let has = |x: &str| parts.iter().any(|k| k == x);
                if phase == "between" {
                    // Only the cursor advances. Final validation still needs the original whitespace.
                    let text = p.calls_text.as_deref().unwrap();
                    let suffix = text.rsplit_once('>').unwrap().1;
                    let blanks = parts.iter().filter(|x| *x == "blank").count();
                    let padding = if has("between2") { String::new() } else { s.p.piece("blank").repeat(blanks) };
                    assert_eq!(suffix, format!("{padding}{hold}"), "{at} between calls");
                    assert_eq!(s.a.gap.n(), 0, "{at} unconsumed spaces");
                }
                let open = if s.p.f == "H" {
                    has("op") && !has("blockEnd") && phase != "closed"
                } else {
                    match phase {
                        "text" | "reason" => false,
                        "between" => !hold.is_empty(),
                        "malformed" => !has("nested") && !has("c2"),
                        _ => true,
                    }
                };
                assert_eq!(p.open_call().unwrap(), open, "{at} structural scan");
            }
            Self::Glm(p) => {
                // EOF can resolve an open JSON candidate as raw text. Only prose exposes its suffix unchanged.
                if matches!(phase, "text" | "reason" | "halt") {
                    let snapshot = p.clone().finish("stop");
                    assert_eq!(snapshot.malformed, s.errors(), "{at} diagnostics");
                    check_tail(&snapshot.tail_content, &snapshot.tail_reasoning_content, phase, &hold, at);
                }
            }
            Self::Muse(p) => {
                assert_eq!(
                    p.held_call(),
                    (phase == "atem").then_some(s.a.calls.len() + s.a.bad.len()),
                    "{at} held ATEM"
                );
                let snapshot = p.clone().finish("stop");
                if matches!(phase, "text" | "between" | "reason" | "halt") {
                    assert_eq!(snapshot.malformed, s.errors(), "{at} diagnostics");
                }
                check_tail(&snapshot.tail_content, &snapshot.tail_reasoning_content, phase, &hold, at);
            }
        }
    }
}

// Finish a clone to inspect private prefix buffers without changing the live stream.
fn check_tail(text: &str, reason: &str, phase: &str, hold: &str, at: &str) {
    assert_eq!(text, if matches!(phase, "text" | "between") { hold } else { "" }, "{at} pending content");
    assert_eq!(reason, if phase == "reason" { hold } else { "" }, "{at} pending reasoning");
}

impl Parser {
    fn tail(&mut self, w: &mut Wire, profile: &Profile, at: &str) {
        let Self::Xml(p, _) = self else { panic!("Unexpected decoder tail") };
        let mut suffix = if profile.kind == "deferred" { format!("f{}", hy4::CALL_END) } else { profile.piece("c2") };
        if profile.f == "H" {
            suffix.push_str(hy4::CALLS_END);
        }
        p.feed_tail(&suffix).unwrap();
        assert!(p.take_deltas().is_empty(), "{at} premature tail");
        w.out.stopped = p.stream.as_ref().unwrap().stopped;
    }

    fn finish(&mut self, w: &mut Wire, reason: &str, at: &str) {
        match self {
            Self::Xml(p, t) => {
                let (thought, answer) = t.flush();
                assert!(answer.is_empty());
                w.out.thought.push_str(&thought);
                let (message, deltas, why) = p.finish(reason).unwrap();
                w.accept("", "", &deltas, at);
                w.out.why = why;
                w.out.bad = p.invalid.iter().cloned().collect();
                w.xml_message = Some(pyjson::dumps_compact(&message).unwrap());
                let content = message.get("content").unwrap();
                if p.fallback {
                    assert_eq!(content.as_str(), Some(t.answer.as_str()), "{at} fallback text");
                    assert!(items(&message).is_empty(), "{at} fallback calls");
                } else {
                    assert_eq!(content.as_str().unwrap_or_default(), p.content, "{at} XML message");
                    assert!(p.content.starts_with(&w.out.text), "{at} emitted XML prefix");
                    w.out.text.clone_from(&p.content);
                    w.reconcile(items(&message), at);
                }
            }
            Self::Glm(p) => {
                let f = p.finish(reason);
                w.accept(&f.tail_reasoning_content, &f.tail_content, &f.tail_tool_calls, at);
                w.reconcile(&f.tool_calls, at);
                assert_eq!((&w.out.text, &w.out.thought), (&f.content, &f.reasoning_content), "{at} GLM message");
                w.out.why = f.finish_reason;
                w.out.bad = f.malformed;
                w.out.eos = p.stopped();
            }
            Self::Muse(p) => {
                let f = p.finish(reason);
                w.accept(&f.tail_reasoning_content, &f.tail_content, &f.tail_tool_calls, at);
                w.reconcile(&f.tool_calls, at);
                assert_eq!((&w.out.text, &w.out.thought), (&f.content, &f.reasoning_content), "{at} Muse message");
                w.out.why = f.finish_reason;
                w.out.bad = f.malformed;
                w.out.eos = p.stopped();
                assert_eq!(p.held_call(), None, "{at} EOF buffer");
            }
        }
    }

    fn again(&mut self, w: &Wire, s: &State, reason: &str, at: &str) {
        match self {
            Self::Xml(p, t) => {
                assert_eq!(t.flush(), (String::new(), String::new()), "{at} thought tail");
                let (message, deltas, why) = p.finish("length").unwrap();
                assert_eq!(why, w.out.why, "{at} repeated reason");
                assert_eq!(s.extra.n(), 0, "{at} model repeated calls");
                assert!(deltas.is_empty(), "{at} repeated calls");
                assert_eq!(Some(pyjson::dumps_compact(&message).unwrap()), w.xml_message, "{at} repeated message");
                if !p.fallback {
                    w.reconcile(items(&message), at);
                }
            }
            Self::Glm(p) => {
                let f = p.finish(reason);
                assert!(
                    f.tail_content.is_empty() && f.tail_reasoning_content.is_empty() && f.tail_tool_calls.is_empty(),
                    "{at} repeated GLM tail"
                );
                assert_eq!(
                    (&f.content, &f.reasoning_content, &f.finish_reason, &f.malformed),
                    (&w.out.text, &w.out.thought, &w.out.why, &w.out.bad),
                    "{at} repeated GLM result"
                );
                w.reconcile(&f.tool_calls, at);
            }
            Self::Muse(p) => {
                let f = p.finish(reason);
                assert!(
                    f.tail_content.is_empty() && f.tail_reasoning_content.is_empty() && f.tail_tool_calls.is_empty(),
                    "{at} repeated Muse tail"
                );
                assert_eq!(
                    (&f.content, &f.reasoning_content, &f.finish_reason, &f.malformed),
                    (&w.out.text, &w.out.thought, &w.out.why, &w.out.bad),
                    "{at} repeated Muse result"
                );
                w.reconcile(&f.tool_calls, at);
            }
        }
    }

    fn after(&mut self, w: &Wire, s: &State, at: &str) {
        // An argument continuation has no ID. Preserve the original index space for this probe.
        let mut probe = Wire { ids: w.ids.clone(), ..Wire::default() };
        probe.out.args.resize(w.ids.len(), String::new());
        self.feed(&mut probe, None, "!", at);
        assert_eq!(probe.out.text, s.p.expand(&s.late), "{at} late text");
        assert_eq!(probe.out.thought, if s.late_reason { "!" } else { "" }, "{at} late reasoning");
        assert_eq!(probe.ids, w.ids, "{at} late call");
        assert_eq!(probe.out.args.concat(), if s.late_arg { "!" } else { "" }, "{at} late argument");
        assert_eq!(probe.out.eos, w.out.eos, "{at} late stop");
        if let Self::Xml(p, t) = self {
            assert_eq!(t.reasoning, w.out.thought, "{at} late reasoning buffer");
            let raw = s.p.expand(&s.p.parts);
            let answer = match s.p.kind.as_str() {
                "mix" => raw.split_once(&t.end).unwrap().1,
                "thought" => "",
                _ => &raw,
            };
            assert_eq!(t.answer, answer, "{at} late answer buffer");
            check_closed_xml(p, w, s, at);
        }
    }
}

// A closed splitter can mask a live parser. Probe each public entry point separately.
fn check_closed_xml(p: &mut ToolOutput, w: &Wire, s: &State, at: &str) {
    let state =
        |p: &ToolOutput| (p.content.clone(), p.calls_text.clone(), p.pending.clone(), p.invalid.clone(), p.fallback);
    let before = state(p);
    assert!(p.feed("!").unwrap().is_empty(), "{at} late direct feed");
    p.feed_tail("!").unwrap();
    assert!(p.take_deltas().is_empty(), "{at} late direct deltas");
    assert_eq!(state(p), before, "{at} late parser state");
    let stream = p.stream.as_mut().unwrap();
    assert_eq!(stream.stopped, w.out.stopped, "{at} late tail changed cursor status");
    if s.a.phase == "string" {
        let extended = format!("{}!", p.calls_text.as_ref().unwrap());
        assert!(stream.advance(&extended).unwrap().is_empty(), "{at} late argument cursor");
    }
    let (message, tail, reason) = p.finish("length").unwrap();
    assert!(tail.is_empty(), "{at} late finish");
    assert_eq!(Some(pyjson::dumps_compact(&message).unwrap()), w.xml_message, "{at} late message");
    assert_eq!(reason, w.out.why, "{at} late reason");
}

fn replay(index: usize, steps: &[Step]) -> Profile {
    assert_eq!((steps[0].action.as_str(), steps[1].action.as_str()), ("init", "open"));
    let pick = &steps[1].picks["profile"];
    assert_eq!(pick["tag"], "Some");
    let p: Profile = serde_json::from_value(pick["value"].clone()).unwrap();
    let mut parser = Parser::new(&p);
    let mut w = Wire::default();
    let mut pos = 0;
    let reason = if p.kind == "length" { "length" } else { "stop" };
    let mut pc = "new";
    for (i, step) in steps.iter().enumerate().skip(1) {
        let at = format!("MISMATCH trace {index}, step {i}: {} {} {}", step.action, p.f, p.kind);
        let s = &step.s;
        assert_eq!(s.p, p);
        pc = match (pc, step.action.as_str()) {
            ("new", "open") => "feed",
            ("feed", "feed") => {
                let limit = &step.picks["limit"];
                assert_eq!(limit["tag"], "Some");
                let end = serde_json::from_value::<Nat>(limit["value"].clone()).unwrap().n();
                let id = if pos == 0 { p.token() } else { None };
                assert!(end > pos && (id.is_none() || end == 1));
                parser.feed(&mut w, id, &p.expand(&p.parts[pos..end]), &at);
                pos = end;
                "feed"
            }
            ("feed", "feedTail") => {
                assert!(p.needs_tail());
                assert_eq!(pos, p.parts.len());
                parser.tail(&mut w, &p, &at);
                "tail"
            }
            ("feed" | "tail", "eof") => {
                assert_eq!(pc == "tail", p.needs_tail());
                assert_eq!(pos, p.parts.len());
                parser.finish(&mut w, reason, &at);
                "probe"
            }
            ("probe", "again") => {
                parser.again(&w, s, reason, &at);
                "late"
            }
            ("late", "after") => {
                parser.after(&w, s, &at);
                "done"
            }
            ("done", "idle") => "done",
            other => panic!("Unexpected transition {other:?}"),
        };
        assert_eq!((pos, pc), (s.pos.n(), s.pc.as_str()));
        if matches!(pc, "feed" | "tail" | "probe") {
            parser.check_pending(s, &at);
        }
        assert_eq!(w.out, s.expected(), "{at} transcript");
    }
    assert_eq!(pc, "done");
    p
}

// A second, concrete oracle checks even the cuts inside model atoms. A stop
// token and its decoded bytes stay indivisible, as at the feed_token API.
fn concrete<'a>(p: &Profile, pieces: impl Iterator<Item = &'a str>, at: &str) -> Output {
    let mut parser = Parser::new(p);
    let mut w = Wire::default();
    if let Some(id) = p.token() {
        parser.feed(&mut w, Some(id), &p.piece(&p.parts[0]), at);
    }
    for piece in pieces {
        parser.feed(&mut w, None, piece, at);
    }
    if p.needs_tail() {
        parser.tail(&mut w, p, at);
    }
    parser.finish(&mut w, if p.kind == "length" { "length" } else { "stop" }, at);
    w.out
}

fn all_cuts(index: usize, p: &Profile) -> usize {
    let at = format!("concrete cuts for trace {index}: {} {}", p.f, p.kind);
    let raw = p.expand(&p.parts[usize::from(p.token().is_some())..]);
    let whole = concrete(p, std::iter::once(raw.as_str()), &at);
    // The private control measures this one parser, not the fresh parsers for single cuts.
    if p.kind == "spaces" {
        eprintln!("BEGIN SCALARS {}", p.f);
    }
    let by_char = concrete(p, raw.char_indices().map(|(i, c)| &raw[i..i + c.len_utf8()]), &at);
    if p.kind == "spaces" {
        eprintln!("END SCALARS {}", p.f);
    }
    if p.kind == "reverse" {
        // EOF can commit the inner close before the real value terminator arrives (glm5next.rs:1154-1157).
        let mut live = Glm5NextStreamParser::new(false);
        let delta = live.feed(&p.expand(&p.parts[..5]));
        assert!(delta.tool_calls.is_empty() && delta.content.is_empty());
        let partial = live.clone().finish("stop");
        assert_eq!(partial.tail_tool_calls.len(), 1);
        assert_eq!(partial.tail_content, p.piece("jsonEnd"));
        let complete = live.feed(&p.expand(&p.parts[5..]));
        assert_eq!(complete.tool_calls.len(), 1);
        assert_eq!(live.finish("stop").content, "");
    }
    assert_eq!(by_char, whole, "{at}");
    if matches!(p.kind.as_str(), "gap" | "gapCut") {
        assert!(!whole.stopped, "{at} padded name");
        if p.kind == "gapCut" {
            assert_eq!(whole.why, "length");
            assert_eq!(whole.args, [r#"{"x":"雪"#]);
        } else {
            assert_eq!(whole.why, "tool_calls");
            assert_eq!(whole.args, [r#"{"x":"雪"}"#]);
        }
    }
    let mut cuts = 0;
    for (i, _) in raw.char_indices().skip(1) {
        let result = concrete(p, [&raw[..i], &raw[i..]].into_iter(), &at);
        assert_eq!(result, whole, "{at}, byte {i}");
        cuts += 1;
    }
    cuts
}

#[test]
fn replay_chat_tool_stream() {
    // This crate has no gzip library dependency. Decode the checked-in ITF file offline.
    let archive = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/formal/chat-tool-stream/traces.itf.jsonl.gz");
    let decoded = Command::new("gzip").arg("-dc").arg(archive).output().expect("Install gzip for the ITF replay");
    assert!(decoded.status.success(), "{}", String::from_utf8_lossy(&decoded.stderr));
    let manifest: Json = serde_json::from_str(include_str!("../../../tests/formal/chat-tool-stream/fv.json")).unwrap();
    let traces = &manifest["traces"];
    let (mut named, mut actions) = (BTreeSet::new(), BTreeSet::new());
    let (mut walks, mut states) = (0, 0);
    let mut profiles = std::collections::BTreeMap::new();
    for (index, line) in std::str::from_utf8(&decoded.stdout).unwrap().lines().enumerate() {
        let mut doc: Json = serde_json::from_str(line).unwrap();
        let meta = &doc["#meta"];
        assert_eq!(meta["check"], "at-sync");
        assert_eq!(meta["seed"], traces["seed"]);
        if let Some(name) = meta["witness"].as_str() {
            assert!(named.insert(name.to_owned()));
        } else {
            assert_eq!(meta["index"], walks);
            walks += 1;
        }
        let steps: Vec<Step> = serde_json::from_value(doc["states"].take()).unwrap();
        actions.extend(steps.iter().map(|s| s.action.clone()));
        states += steps.len();
        let p = replay(index, &steps);
        profiles.entry((p.f.clone(), p.kind.clone(), p.ignore)).or_insert((index, p));
    }
    assert_eq!(traces["n"], walks);
    assert!(walks >= 200);
    assert_eq!(
        actions,
        BTreeSet::from(["init", "open", "feed", "feedTail", "eof", "again", "after", "idle"].map(str::to_owned))
    );
    assert_eq!(named, serde_json::from_value(traces["witnesses"].clone()).unwrap());
    assert_eq!(profiles.len(), 69);
    let cuts: usize = profiles.values().map(|(index, p)| all_cuts(*index, p)).sum();
    println!(
        "{walks} walks and {} witnesses, {states} states, {} profiles and {cuts} single cuts",
        named.len(),
        profiles.len()
    );
}

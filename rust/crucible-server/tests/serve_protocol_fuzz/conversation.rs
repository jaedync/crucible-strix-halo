//! Random /v1/messages bodies: cache_control marks, parallel tool results in any order, thoughts in the history.
use super::model::{Family, Rng};

const MARK: &str = r#", "cache_control": {"type": "ephemeral"}"#;
const LETTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyz     ";

/// Text of a few to a few hundred characters.
fn text(rng: &mut Rng) -> String {
    let length = if rng.one_in(3) { 60 + rng.below(140) } else { 4 + rng.below(40) };
    let body: String = (0..length).map(|_| char::from(LETTERS[rng.index(LETTERS.len())])).collect();
    format!("a{body}z")
}

/// Which blocks have a mark, and which text the blocks after a mark have.
pub struct Marks {
    left: usize,
    /// Mark only this block, and take the text after it from another seed.
    only: Option<(usize, u64)>,
    block: usize,
}

impl Marks {
    pub fn random() -> Marks {
        Marks { left: 4, only: None, block: 0 }
    }
    pub fn only(block: usize, tail: u64) -> Marks {
        Marks { left: 0, only: Some((block, tail)), block: 0 }
    }

    /// The text and the mark of the next block.
    fn block(&mut self, rng: &mut Rng) -> (String, &'static str) {
        self.block += 1;
        let text = text(rng);
        let Some((only, tail)) = self.only else {
            let marked = self.left > 0 && rng.one_in(3);
            self.left -= usize::from(marked);
            return (text, if marked { MARK } else { "" });
        };
        let after = self.block > only + 1;
        let own = if after { format!("{tail}{}", &text[1..]) } else { text };
        (own, if self.block == only + 1 { MARK } else { "" })
    }
}

fn block(kind: &str, rng: &mut Rng, marks: &mut Marks) -> String {
    let (text, mark) = marks.block(rng);
    format!(r#"{{"type": "{kind}", "text": "{text}"{mark}}}"#)
}

fn shuffle<T>(items: &mut [T], rng: &mut Rng) {
    for n in (1..items.len()).rev() {
        items.swap(n, rng.index(n + 1));
    }
}

/// An assistant turn that calls tools, and the user turn with the results.
fn tool_turn(turn: usize, rng: &mut Rng, marks: &mut Marks) -> String {
    let calls = 1 + rng.index(3);
    let mut parts = vec![];
    if !rng.one_in(3) {
        parts.push(format!(r#"{{"type": "thinking", "thinking": "{}", "signature": ""}}"#, text(rng)));
    }
    if !rng.one_in(3) {
        parts.push(block("text", rng, marks));
    }
    for n in 0..calls {
        let name = ["read", "write"][rng.index(2)];
        // A mark on a call is a mark on the whole turn.
        let (path, mark) = if n + 1 == calls { marks.block(rng) } else { (text(rng), "") };
        parts.push(format!(
            r#"{{"type": "tool_use", "id": "call_{turn}_{n}", "name": "{name}", "input": {{"path": "{path}"}}{mark}}}"#
        ));
    }
    // The prompt has the results in the order of the calls. The client sends them in any order.
    let mut order: Vec<usize> = (0..calls).collect();
    shuffle(&mut order, rng);
    let mut results: Vec<String> = vec![];
    for n in order {
        let (text, mark) = marks.block(rng);
        results.push(format!(
            r#"{{"type": "tool_result", "tool_use_id": "call_{turn}_{n}", "content": [{{"type": "text", "text": "{text}"}}]{mark}}}"#
        ));
    }
    if rng.one_in(3) {
        results.push(block("text", rng, marks));
    }
    format!(
        r#", {{"role": "assistant", "content": [{}]}}, {{"role": "user", "content": [{}]}}"#,
        parts.join(", "),
        results.join(", ")
    )
}

fn tools(rng: &mut Rng, marks: &mut Marks) -> String {
    let schema = r#"{"type": "object", "properties": {"path": {"type": "string"}}}"#;
    let tools = ["read", "write"].map(|name| {
        let (text, mark) = marks.block(rng);
        format!(r#"{{"name": "{name}", "description": "{text}", "input_schema": {schema}{mark}}}"#)
    });
    tools.join(", ")
}

/// The messages, tools and system text of a request.
pub fn history(rng: &mut Rng, marks: &mut Marks) -> String {
    let tools = tools(rng, marks);
    let system = [block("text", rng, marks), block("text", rng, marks)].join(", ");
    let user = [block("text", rng, marks), block("text", rng, marks)].join(", ");
    let turns: String = (0..rng.index(3)).map(|turn| tool_turn(turn, rng, marks)).collect();
    format!(r#""tools": [{tools}], "system": [{system}], "messages": [{{"role": "user", "content": [{user}]}}{turns}]"#)
}

/// The limits and switches of a request. Most of them make the server close a thought.
pub fn controls(rng: &mut Rng, seed: u64, family: Family) -> (String, bool) {
    // The automatic answer room is 1024 tokens, so the think cap is max_tokens - 1024.
    let max_tokens = if rng.one_in(4) { 1 + rng.below(200) } else { 1026 + rng.below(240) };
    let thinking = match rng.below(8) {
        0 => r#"{"type": "disabled"}"#.to_string(),
        // NemoChonk has no thinking budget.
        1 | 2 if family == Family::Qwen => r#"{"type": "enabled", "budget_tokens": 1024}"#.to_string(),
        _ => r#"{"type": "adaptive"}"#.to_string(),
    };
    let (stream, preserve) = (!rng.one_in(3), rng.one_in(4));
    let text = format!(
        r#""model": "crucible", "seed": {seed}, "max_tokens": {max_tokens}, "stream": {stream}, "thinking": {thinking},
           "chat_template_kwargs": {{"preserve_thinking": {preserve}}}"#
    );
    (text, stream)
}

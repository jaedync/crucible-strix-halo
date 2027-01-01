use crate::Value;

#[derive(Debug)]
pub struct Call {
    /// Zero-based emission order. The API ID is inside value, not the XTML position.
    pub index: usize,
    pub value: Value,
    /// Soft validation failures, outside the wire object, as in tools::output.
    pub unchecked: Vec<&'static str>,
}

#[derive(Debug, Default)]
pub struct Delta {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<Call>,
    /// A live stream has identified its provisional reasoning as a skipped
    /// think channel. Clear that field before appending this delta.
    pub replace_reasoning: bool,
}

impl Delta {
    pub fn append(&mut self, other: Self) {
        if other.replace_reasoning {
            self.reasoning_content.clear();
            self.replace_reasoning = true;
        }
        self.reasoning_content.push_str(&other.reasoning_content);
        self.content.push_str(&other.content);
        self.tool_calls.extend(other.tool_calls);
    }
}

#[derive(Debug)]
pub struct Output {
    /// The final delta for streaming, or the entire reply for unary parsing.
    pub delta: Delta,
    pub finish_reason: String,
}

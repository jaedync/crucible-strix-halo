//! Muse uses the same message delimiter for thoughts, content and calls.
//! These counters do not control sampling or the API stream.
use crucible_chat::muse_glimmer::{
    classify_recipient, FrameRecipient, ATEM_CALLS_OPEN, EOM_TOKEN_ID, EOS_TOKEN_ID, EOT_TOKEN_ID, MAX_HEADER_BYTES,
    MESSAGE_TOKEN_ID, START_ASSISTANT, START_TOKEN, START_TOKEN_ID,
};
use crucible_chat::{Dict, Value};

const ANSWER: &str = "answer_tokens";
const THINK: &str = "think_tokens";
const TOOL: &str = "tool_tokens";

/// Decode once at startup. Only header tokens need a lookup on the worker.
/// Keep one concatenated string instead of one allocation per vocabulary entry.
pub(crate) struct Pieces {
    text: String,
    ends: Vec<usize>,
}

impl Pieces {
    pub(crate) fn new(vocab: i64, decode: impl Fn(i64) -> String) -> Self {
        let mut text = String::new();
        let mut ends = vec![0];
        for id in 0..vocab {
            text.push_str(&decode(id));
            ends.push(text.len());
        }
        Self { text, ends }
    }

    fn get(&self, id: i64) -> Option<&str> {
        let i = usize::try_from(id).ok()?;
        let start = *self.ends.get(i)?;
        let end = *self.ends.get(i + 1)?;
        (start < end).then(|| &self.text[start..end])
    }
}

const CAPACITY: usize = START_ASSISTANT.len() + " to=".len() + MAX_HEADER_BYTES;

/// One per Muse chat job. Charge a possible start marker to the active body
/// until it matches, then charge the new header to answer until its recipient
/// is known. Each token counts immediately, so truncation needs no flush.
pub(crate) struct Counter {
    header: [u8; CAPACITY],
    len: usize,
    pending: i64,
    body: Option<&'static str>,
}

impl Counter {
    pub(crate) fn new(turn: &mut Dict) -> Self {
        for key in [ANSWER, THINK, TOOL] {
            turn.insert(key.into(), Value::Int(0));
        }
        Self { header: [0; CAPACITY], len: 0, pending: 0, body: None }
    }

    fn reset(&mut self) {
        self.len = 0;
        self.pending = 0;
        self.body = None;
    }

    fn move_pending(&self, turn: &mut Dict, from: &str, to: &str) {
        if from != to {
            if let [Some(Value::Int(source)), Some(Value::Int(target))] = turn.get_disjoint_mut([from, to]) {
                *source -= self.pending;
                *target += self.pending;
            }
        }
    }

    fn resolve(&mut self, turn: &mut Dict, key: &'static str) {
        self.move_pending(turn, self.body.unwrap_or(ANSWER), key);
        self.body = Some(key);
        self.pending = 0;
    }

    pub(crate) fn token(&mut self, turn: &mut Dict, id: i64, pieces: &Pieces) {
        let token = u32::try_from(id).ok();
        let key = self.body.unwrap_or(ANSWER);
        if let Some(Value::Int(count)) = turn.get_mut(key) {
            *count += 1;
        }
        if matches!(token, Some(EOM_TOKEN_ID | EOT_TOKEN_ID | EOS_TOKEN_ID)) {
            self.reset();
            return;
        }
        if token == Some(START_TOKEN_ID) {
            // A second start leaves the previous partial marker in the current body.
            self.len = 0;
            self.pending = 0;
        } else if self.body.is_some() && self.pending == 0 {
            return;
        }
        self.pending += 1;
        if self.body.is_none() && token == Some(MESSAGE_TOKEN_ID) {
            let key = self.recipient();
            self.resolve(turn, key);
            return;
        }
        let piece = if token == Some(START_TOKEN_ID) { Some(START_TOKEN) } else { pieces.get(id) };
        let Some(piece) = piece else {
            self.resolve(turn, key);
            return;
        };
        let take = piece.len().min(CAPACITY - self.len);
        self.header[self.len..self.len + take].copy_from_slice(&piece.as_bytes()[..take]);
        self.len += take;
        let buf = &self.header[..self.len];
        let start = START_ASSISTANT.as_bytes();
        // Inside a body, only a complete assistant marker opens a new header.
        // Until then even a truncated marker belongs to the current recipient.
        let rest = match buf.strip_prefix(start) {
            Some(rest) => {
                if let Some(body) = self.body.take() {
                    self.move_pending(turn, body, ANSWER);
                }
                rest
            }
            None if self.body.is_some() => {
                if !start.starts_with(buf) {
                    self.pending = 0;
                }
                return;
            }
            None => buf,
        };
        if rest.starts_with(ATEM_CALLS_OPEN.as_bytes()) {
            self.resolve(turn, TOOL);
        } else if take != piece.len()
            || !(start.starts_with(buf)
                || ATEM_CALLS_OPEN.as_bytes().starts_with(rest)
                || [b" to=".as_slice(), b"to="].iter().any(|p| p.starts_with(rest) || rest.starts_with(p)))
        {
            self.resolve(turn, ANSWER);
        }
    }

    fn recipient(&self) -> &'static str {
        let Ok(header) = std::str::from_utf8(&self.header[..self.len]) else { return ANSWER };
        let rest = header.strip_prefix(START_ASSISTANT).unwrap_or(header);
        let Some(name) = rest.strip_prefix(" to=").or_else(|| rest.strip_prefix("to=")) else { return ANSWER };
        if name.len() > MAX_HEADER_BYTES || name.contains(['\n', '<']) {
            return ANSWER;
        }
        match classify_recipient(name) {
            FrameRecipient::Thinking => THINK,
            FrameRecipient::Content(_) => ANSWER,
            FrameRecipient::Tool => TOOL,
        }
    }
}

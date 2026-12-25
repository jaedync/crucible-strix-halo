//! A chat API returns a reply as one content string, but some families write more than text: Muse-Glimmer can write two
//! messages, and NemoChonk can write call controls when no tool is available. The server remembers these marks for its
//! last replies, so that a reply in the next prompt gives the tokens that the model wrote, and the KV state is reused.
use crate::value::Value;
use indexmap::IndexMap;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::sync::{Mutex, PoisonError};

/// Replies that one tokenizer remembers: a digest and the marks of each, no text.
pub const REPLY_LIMIT: usize = 4096;

/// Each mark and the byte of the content where it is.
pub type Marks<T> = Vec<(usize, T)>;

pub struct ReplyMemory<T> {
    /// The text that a cache-breakpoint probe adds to a message. It is not part of the reply.
    probe: &'static str,
    replies: Mutex<IndexMap<[u8; 32], Marks<T>>>,
}

impl<T: Copy + PartialEq> ReplyMemory<T> {
    pub fn new(probe: &'static str) -> Self {
        ReplyMemory { probe, replies: Mutex::default() }
    }

    /// Record a reply, also one without marks. Two replies with one text and different marks are ambiguous: the text
    /// then has no marks.
    pub fn remember(&self, reply: &str, marks: Marks<T>) {
        let key = Sha256::digest(reply).into();
        let mut replies = self.replies.lock().unwrap_or_else(PoisonError::into_inner);
        let marks = match replies.shift_remove(&key) {
            Some(old) if old != marks => Marks::new(),
            _ => marks,
        };
        replies.insert(key, marks);
        if replies.len() > REPLY_LIMIT {
            replies.shift_remove_index(0);
        }
    }

    /// The marks of a content text that is an exact earlier reply, as offsets in this text. Empty for each other text.
    pub fn find(&self, text: &str) -> Marks<T> {
        let probe_at = if self.probe.is_empty() { None } else { text.find(self.probe) };
        let reply = match probe_at {
            Some(at) => Cow::Owned([&text[..at], &text[at + self.probe.len()..]].concat()),
            None => Cow::Borrowed(text),
        };
        let key: [u8; 32] = Sha256::digest(reply.as_bytes()).into();
        let replies = self.replies.lock().unwrap_or_else(PoisonError::into_inner);
        let shift = |at: usize| if probe_at.is_some_and(|probe| at > probe) { at + self.probe.len() } else { at };
        replies.get(&key).into_iter().flatten().map(|&(at, mark)| (shift(at), mark)).collect()
    }
}

/// The text of an assistant message without calls: a content string, or a list of text parts.
pub fn reply_text(message: &Value) -> Option<Cow<'_, str>> {
    let has_calls = message.get("tool_calls").and_then(Value::as_list).is_some_and(|calls| !calls.is_empty());
    if has_calls || message.get("role").and_then(Value::as_str) != Some("assistant") {
        return None;
    }
    match message.get("content")? {
        Value::Str(text) => Some(text.as_str().into()),
        Value::List(parts) => parts.iter().map(part_text).collect::<Option<String>>().map(Cow::Owned),
        _ => None,
    }
}

fn part_text(part: &Value) -> Option<&str> {
    let kind = part.get("type").and_then(Value::as_str)?;
    matches!(kind, "text" | "input_text" | "output_text").then(|| part.get("text")?.as_str())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_text_with_different_marks_is_ambiguous() {
        let memory = ReplyMemory::new("");
        memory.remember("Done.", vec![(0, 'c')]);
        assert_eq!(memory.find("Done."), [(0, 'c')]);
        memory.remember("Done.", vec![(0, 'c')]);
        assert_eq!(memory.find("Done."), [(0, 'c')]);
        memory.remember("Done.", vec![]);
        assert!(memory.find("Done.").is_empty());
        // The text stays ambiguous.
        memory.remember("Done.", vec![(0, 'c')]);
        assert!(memory.find("Done.").is_empty());

        memory.remember("One.Two.", vec![(0, 'c'), (4, 'u')]);
        memory.remember("One.Two.", vec![(0, 'c'), (3, 'u')]);
        assert!(memory.find("One.Two.").is_empty());

        // A reply without marks counts also when it is first.
        memory.remember("Fixed.", vec![]);
        memory.remember("Fixed.", vec![(0, 'c')]);
        assert!(memory.find("Fixed.").is_empty());
    }

    #[test]
    fn a_probe_text_moves_only_the_later_marks() {
        let memory = ReplyMemory::new("<probe>");
        memory.remember("One.Two.", vec![(0, 'c'), (4, 'u')]);
        assert_eq!(memory.find("One.Two.<probe>"), [(0, 'c'), (4, 'u')]);
        assert_eq!(memory.find("On<probe>e.Two."), [(0, 'c'), (11, 'u')]);
        assert_eq!(memory.find("<probe>One.Two."), [(0, 'c'), (11, 'u')]);
        assert!(memory.find("One.Two.<other>").is_empty());
    }

    #[test]
    fn the_memory_keeps_the_last_replies_only() {
        let memory = ReplyMemory::new("");
        for n in 0..=REPLY_LIMIT {
            memory.remember(&n.to_string(), vec![(0, n)]);
        }
        assert!(memory.find("0").is_empty());
        assert_eq!(memory.find("1"), [(0, 1)]);
        assert_eq!(memory.find(&REPLY_LIMIT.to_string()), [(0, REPLY_LIMIT)]);
    }
}

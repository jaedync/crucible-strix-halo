//! The text of a prompt segment.
use std::ops::Deref;
use std::sync::Arc;

/// A text of its own, or one that a cache keeps: agent clients send the same large tool list with every turn, and each
/// prompt shares its text. Two of them are equal when their characters are.
#[derive(Clone)]
pub enum SegmentText {
    Own(String),
    Shared(Arc<str>),
}

impl SegmentText {
    pub fn as_str(&self) -> &str {
        self
    }

    /// The text as one that a caller can change: a shared text becomes a copy.
    pub fn to_mut(&mut self) -> &mut String {
        if let SegmentText::Shared(text) = self {
            *self = SegmentText::Own(text.to_string());
        }
        match self {
            SegmentText::Own(text) => text,
            SegmentText::Shared(_) => unreachable!("a shared text became a copy"),
        }
    }
}

impl Deref for SegmentText {
    type Target = str;

    fn deref(&self) -> &str {
        match self {
            SegmentText::Own(text) => text,
            SegmentText::Shared(text) => text,
        }
    }
}

impl std::fmt::Debug for SegmentText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

impl PartialEq for SegmentText {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for SegmentText {}

impl From<String> for SegmentText {
    fn from(text: String) -> Self {
        SegmentText::Own(text)
    }
}

impl From<&str> for SegmentText {
    fn from(text: &str) -> Self {
        SegmentText::Own(text.into())
    }
}

impl From<Arc<str>> for SegmentText {
    fn from(text: Arc<str>) -> Self {
        SegmentText::Shared(text)
    }
}

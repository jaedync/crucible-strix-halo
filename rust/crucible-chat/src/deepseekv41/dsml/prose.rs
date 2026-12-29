//! The text around a calls block: reasoning, answer and the separators between them.
use super::markup::{block_tag_at, Markers, Probe, MARK};
use super::respell;
use crate::deepseekv41::{DSML, EOS, THINK_END};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ProseMode {
    Thinking,
    Content,
    // The server has already removed EOS and separated the reasoning.
    AnswerOnly,
}

pub(super) enum Boundary {
    Text,
    ThinkEnd(usize),
    Calls(usize),
    Eos,
}

pub(super) struct ProsePiece {
    pub(super) ready: String,
    // Keep the raw separator for fallback until the parser finds a usable invoke.
    pub(super) cut: usize,
    pub(super) boundary: Boundary,
}

/// Recipe 0.2 discards leading newlines and all newlines before a structural marker.
/// A failed marker match must release the newlines, even if the next chunk splits the tag.
#[derive(Clone, Debug, Default)]
pub(crate) struct DsmlProse {
    started: bool,
    // The buffer starts with this many newlines. Skip them on the next scan to keep it linear.
    held_newlines: usize,
    // The stop filter can hold arbitrary prefixes. Record offsets before it buffers a token.
    controls: Option<Vec<usize>>,
    received: usize,
    consumed: usize,
    /// The opening tag of a block can hold more white space.
    spaced: bool,
    ignore_eos: bool,
}

impl DsmlProse {
    pub(crate) fn new(spaced: bool) -> Self {
        Self { spaced, ..Self::default() }
    }

    pub(super) fn set_ignore_eos(&mut self, ignore_eos: bool) {
        self.ignore_eos = ignore_eos;
    }

    pub(crate) fn markers(&self) -> Markers<'_> {
        Markers { controls: self.controls.as_deref(), base: self.consumed, respelled: false }
    }

    /// True for a token stream: ordinary tokens that spell a marker are then not controls.
    pub(crate) fn has_controls(&self) -> bool {
        self.controls.is_some()
    }

    /// The number of newlines at the start of the pending text that a scan already read.
    pub(crate) fn held_newlines(&self) -> usize {
        self.held_newlines
    }

    /// The caller took count bytes (a block of calls) off the front of the pending text.
    pub(crate) fn skip(&mut self, count: usize) {
        self.consumed += count;
        self.held_newlines = 0;
        // Newlines after a block are not at the start of the answer.
        self.started = true;
    }

    pub(crate) fn record(&mut self, text: &str, token: Option<u32>, dsml_id: u32, end_id: Option<u32>) {
        let controls = self.controls.get_or_insert_default();
        // A decoder may release earlier, incomplete UTF-8 together with the control.
        let marker = if token == Some(dsml_id) {
            Some(DSML)
        } else if token.is_some() && token == end_id {
            Some(THINK_END)
        } else {
            None
        };
        if let Some(prefix) = marker.and_then(|m| text.strip_suffix(m)) {
            controls.push(self.received + prefix.len());
        }
        self.received += text.len();
    }

    fn append(&mut self, out: &mut String, piece: &str) {
        let piece = if self.started { piece } else { piece.trim_start_matches('\n') };
        out.push_str(piece);
        self.started |= !piece.is_empty();
    }

    pub(super) fn split(&mut self, text: &str, mode: ProseMode, offered: bool, finished: bool) -> ProsePiece {
        let check_eos = !self.ignore_eos && mode != ProseMode::AnswerOnly && self.controls.is_none();
        let mut ready = String::new();
        let mut begin = 0;
        let mut end = text.len();
        let mut boundary = Boundary::Text;
        let scan = self.held_newlines;
        for (offset, _) in text[scan..].match_indices('<') {
            let at = scan + offset;
            let rest = &text[at..];
            if check_eos && rest.starts_with(EOS) {
                end = at;
                boundary = Boundary::Eos;
                break;
            }
            if rest.starts_with(THINK_END) && self.markers().at(at) {
                if mode == ProseMode::Thinking {
                    end = at;
                    boundary = Boundary::ThinkEnd(at + THINK_END.len());
                    break;
                }
                // An extra thinking end token in answer text is not content.
                self.append(&mut ready, &text[begin..at]);
                self.started = true;
                begin = at + THINK_END.len();
                continue;
            }
            let block = match offered {
                true if self.spaced => respell::opener_at(text, at),
                true => block_tag_at(text, at, false),
                false => Probe::No,
            };
            if let Probe::Ok(span) = block {
                if self.markers().at(at + 1) {
                    end = at;
                    boundary = Boundary::Calls(span.end);
                    break;
                }
            }
            if !finished
                && (THINK_END.starts_with(rest)
                    || (check_eos && EOS.starts_with(rest))
                    || (offered && (MARK.starts_with(rest) || matches!(block, Probe::More))))
            {
                end = at;
                break;
            }
        }
        let hold = match boundary {
            Boundary::Eos => false,
            Boundary::Text => !finished && (offered || mode == ProseMode::Thinking),
            Boundary::Calls(_) | Boundary::ThinkEnd(_) => true,
        };
        let cut = if hold {
            let from = begin.max(scan);
            let body = text[from..end].trim_end_matches('\n');
            if body.is_empty() {
                begin
            } else {
                from + body.len()
            }
        } else {
            end
        };
        self.append(&mut ready, &text[begin..cut]);
        self.held_newlines = if matches!(boundary, Boundary::Text) { end - cut } else { 0 };
        if matches!(boundary, Boundary::ThinkEnd(_)) {
            self.started = false;
        }
        ProsePiece { ready, cut, boundary }
    }

    /// Return the answer only when a real thinking end or calls opener ends reasoning.
    pub(crate) fn reasoning(
        &mut self,
        pending: &mut String,
        offered: bool,
        finished: bool,
    ) -> (String, Option<String>) {
        let piece = self.split(pending, ProseMode::Thinking, offered, finished);
        let cut = match piece.boundary {
            Boundary::ThinkEnd(after) => after,
            _ => piece.cut,
        };
        pending.drain(..cut);
        self.consumed += cut;
        let answer = if matches!(piece.boundary, Boundary::ThinkEnd(_) | Boundary::Calls(_)) {
            self.started = false;
            Some(std::mem::take(pending))
        } else {
            None
        };
        (piece.ready, answer)
    }

    pub(crate) fn answer(&mut self, pending: &mut String, finished: bool) -> (String, bool) {
        let piece = self.split(pending, ProseMode::AnswerOnly, true, finished);
        pending.drain(..piece.cut);
        self.consumed += piece.cut;
        (piece.ready, matches!(piece.boundary, Boundary::Calls(_)))
    }
}

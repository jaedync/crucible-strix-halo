//! The DSML part of the reader in lenient.rs: blocks with the control tokens, and blocks that ordinary tokens spell.
use super::super::super::fences::Lines;
use super::super::super::schema::WorkBudget;
use super::super::super::ToolResult;
use super::super::ToolOutput;
use super::{blank, code_of, cut, End, Form, Hold, Step, MAX_CALLS};
use crate::deepseekv41::dsml::{self, Ends, Extent, Markers};
use crate::pystr;
use crate::value::Value;

enum Spelled {
    None,
    Hold(Hold),
    Calls(usize, Vec<Value>),
}

impl ToolOutput {
    pub(super) fn drain_dsml(&mut self, end: End) -> ToolResult<()> {
        while !self.pending.is_empty() {
            if self.lenient.broken.is_some() {
                let text = std::mem::take(&mut self.pending);
                self.note(&text);
                self.prose(&text);
                return Ok(());
            }
            let spelled = self.spelled(end)?;
            let tail = match &spelled {
                Spelled::Hold(Hold { at, .. }) | Spelled::Calls(at, _) => self.pending.split_off(*at),
                Spelled::None => String::new(),
            };
            let raw = self.lenient.held.is_some().then(|| self.pending.clone());
            let last = end != End::Unknown && matches!(spelled, Spelled::None);
            let (delta, opened) = self.dsml_prose.answer(&mut self.pending, last);
            if let Some(raw) = raw {
                self.note(&raw[..raw.len() - self.pending.len()]);
            }
            self.prose(&delta);
            self.pending.push_str(&tail);
            match spelled {
                Spelled::Hold(hold) => {
                    self.lenient.waiting = true;
                    self.lenient.spelled = Some(hold);
                    return Ok(());
                }
                Spelled::Calls(_, calls) => {
                    let text = std::mem::take(&mut self.pending);
                    self.accept(calls, Vec::new(), &text);
                    return Ok(());
                }
                Spelled::None if !opened => return Ok(()),
                Spelled::None => {}
            }
            match self.read_dsml(end)? {
                Step::Calls { calls, .. } if self.lenient.calls.len() + calls.len() > MAX_CALLS => {
                    self.fail("too_many_calls")
                }
                Step::Calls { calls, soft, end } => {
                    let raw: String = self.pending.drain(..end).collect();
                    self.dsml_prose.skip(end);
                    self.accept(calls, soft, &raw);
                }
                Step::Broken(code) => self.fail(code),
                Step::Wait | Step::Prose(_) => {
                    self.lenient.waiting = true;
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// The DSML block at the start of pending.
    pub(super) fn read_dsml(&self, end: End) -> ToolResult<Step> {
        let (text, markers) = (self.pending.as_str(), self.dsml_prose.markers());
        let markers = if self.lenient.exact { markers } else { markers.respelled() };
        let stop = match dsml::block_extent(text, markers, false) {
            Extent::Closed(stop) => stop,
            Extent::Crossed(_) => return Ok(Step::Broken("incomplete_call")),
            _ if end == End::Turn => text.len(),
            _ => return Ok(cut(end)),
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        let (block, soft_out) = (&text[..stop], Some(&mut soft));
        let ends = if end == End::Turn { Ends::Turn } else { Ends::Invoke };
        let literal = self.lenient.literal;
        let calls = dsml::parse_marked_block(block, &self.definitions, &mut b, soft_out, markers, ends, literal);
        self.calls_step(calls, soft, stop, Form::Exact)
    }

    /// A quantized model can write the DSML markers with ordinary tokens. Such a block is a call only if it starts a
    /// line outside a Markdown code block, ends the turn, and has the exact names of functions and valid arguments.
    fn spelled(&self, end: End) -> ToolResult<Spelled> {
        let markers = self.dsml_prose.markers();
        if !self.dsml_prose.has_controls() || !self.lenient.calls.is_empty() || self.refuses_calls() {
            return Ok(Spelled::None);
        }
        let text = self.pending.as_str();
        // A real block decides the turn: the text before it is prose.
        let start = self.dsml_prose.held_newlines();
        let mut from = start;
        while let Some(tag) = dsml::block_tag(text, from, text.len(), false) {
            if markers.at(tag.start + 1) {
                return Ok(Spelled::None);
            }
            from = tag.end;
        }
        self.spelled_in(self.lenient.lines, text, start, end)
    }

    pub(super) fn refuses_calls(&self) -> bool {
        self.request.tool_choice.as_str() == Some("none")
    }

    /// lines: the code blocks of the text before. from: the text before it holds only newlines. A block in the value of a
    /// parameter is never a call, also if the block around that value is no call.
    fn spelled_in(&self, mut lines: Lines, text: &str, mut from: usize, end: End) -> ToolResult<Spelled> {
        let mut read = 0;
        while let Some(at) = text[from..].find('<').map(|i| from + i) {
            from = at + 1;
            let value = match dsml::param_head_at(text, at, true) {
                dsml::Probe::Ok(head) => Some(dsml::param_close(text, head.end)),
                dsml::Probe::More => Some(None),
                dsml::Probe::No => dsml::starts_marker(&text[at..]).then_some(None),
            };
            match value {
                Some(Some(close)) => {
                    from = close.end;
                    continue;
                }
                Some(None) if end == End::Unknown => return Ok(Spelled::Hold(Hold { at, closed: false })),
                Some(None) => return Ok(Spelled::None),
                None => {}
            }
            let open = match dsml::block_tag_at(text, at, false) {
                dsml::Probe::Ok(_) => true,
                dsml::Probe::More => end == End::Unknown,
                dsml::Probe::No => false,
            };
            if !open {
                continue;
            }
            lines.push(&text[read..at]);
            read = at;
            if !lines.free() {
                continue;
            }
            if !matches!(dsml::block_tag_at(text, at, false), dsml::Probe::Ok(_)) {
                return Ok(Spelled::Hold(Hold { at, closed: false }));
            }
            let block = &text[at..];
            let closed = match dsml::block_extent(block, Markers::default().respelled(), true) {
                Extent::Closed(stop) if !blank(&block[stop..]) => {
                    from = at + stop;
                    continue;
                }
                Extent::Text(stop) | Extent::Crossed(stop) => {
                    from = at + stop;
                    continue;
                }
                extent => extent != Extent::Open,
            };
            if end != End::Turn {
                let hold = Spelled::Hold(Hold { at, closed });
                return Ok(if end == End::Unknown { hold } else { Spelled::None });
            }
            let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
            let (block, soft_out, markers) = (pystr::strip(block), Some(&mut soft), Markers::default().respelled());
            let calls = dsml::parse_marked_block(block, &self.definitions, &mut b, soft_out, markers, Ends::Turn, true);
            return Ok(match calls {
                Ok(calls) if soft.is_empty() => Spelled::Calls(at, calls),
                Ok(_) => Spelled::None,
                Err(error) => {
                    code_of(error)?;
                    Spelled::None
                }
            });
        }
        Ok(Spelled::None)
    }

    /// The spelled DSML block that ends the reasoning of a turn without a thinking end.
    pub fn deepseek_block_in_reasoning(&self, reasoning: &str) -> ToolResult<Option<String>> {
        if self.refuses_calls() || self.request.constraint {
            return Ok(None);
        }
        let text = format!("{reasoning}{}", self.pending);
        Ok(match self.spelled_in(Lines::default(), &text, 0, End::Turn)? {
            Spelled::Calls(at, calls) if self.check_policy(&calls).is_ok() => Some(text[at..].to_string()),
            _ => None,
        })
    }
}

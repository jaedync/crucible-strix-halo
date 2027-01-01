use super::{arguments::Declarations, channels::Channels, tags, Channel, Tokenizer};
use super::{Delta, Output};
use crate::tools::{malformed, output::ToolRequest, ToolError, ToolResult};

/// One generation. Each token contributes its original bytes, not a lossy decoded string.
/// The byte limit includes tags and bounds all outstanding buffers, including ambiguous text.
pub struct Parser<'a> {
    tk: &'a Tokenizer,
    request: &'a ToolRequest,
    declared: Declarations<'a>,
    limit: usize,
    used: usize,
    channels: Channels,
    fragment: Option<(u32, usize)>,
    utf8: Vec<u8>,
    tag: Option<(bool, Vec<u8>)>,
    terminal: bool,
    error_prefix: Delta,
}
fn bad_token() -> ToolError {
    malformed("Invalid token ID or byte sequence.", "invalid_token")
}

impl<'a> Parser<'a> {
    /// Supply the effective declarations, including any tools introduced in history.
    pub fn new(tk: &'a Tokenizer, start: Channel, request: &'a ToolRequest, max_bytes: usize) -> ToolResult<Self> {
        let mut declared = Declarations::default();
        declared.add(&request.tools)?;
        declared.check_choice(request)?;
        Ok(Self {
            tk,
            request,
            declared,
            limit: max_bytes,
            used: 0,
            channels: Channels::new(start),
            fragment: None,
            utf8: Vec::new(),
            tag: None,
            terminal: false,
            error_prefix: Delta::default(),
        })
    }
    /// Live clients get provisional reasoning immediately. Use Delta::append
    /// to reconcile a skipped thought. For append-only clients use new instead.
    pub fn streaming(
        tk: &'a Tokenizer,
        start: Channel,
        request: &'a ToolRequest,
        max_bytes: usize,
    ) -> ToolResult<Self> {
        let mut parser = Self::new(tk, start, request, max_bytes)?;
        parser.channels.live = true;
        Ok(parser)
    }
    /// A failed batch still owns its earlier text. Return that prefix once,
    /// without releasing any calls from a malformed group.
    pub fn take_error_prefix(&mut self) -> Delta {
        std::mem::take(&mut self.error_prefix)
    }
    pub fn stopped(&self) -> bool {
        self.terminal || self.channels.stopped()
    }
    /// Keep the policy and profile but discard all per-generation state.
    pub fn reset(&mut self, start: Channel) {
        let live = self.channels.live;
        self.channels = Channels::new(start);
        self.channels.live = live;
        self.error_prefix = Delta::default();
        self.used = 0;
        self.utf8.clear();
        self.tag = None;
        self.fragment = None;
        self.terminal = false;
    }
    pub fn cancel(&mut self) {
        self.reset(Channel::Idle);
        self.terminal = true;
    }

    fn fail(&mut self, mut prefix: Delta, error: ToolError) -> ToolResult<Delta> {
        // A failure is not a response close. Keep any pending prefill private.
        self.channels.resolve(false, &mut prefix);
        self.cancel();
        self.error_prefix = prefix;
        Err(error)
    }

    pub fn feed(&mut self, ids: &[u32]) -> ToolResult<Delta> {
        let mut out = Delta::default();
        for &id in ids {
            if self.stopped() {
                break;
            }
            if let Err(e) = self.piece(id, None, &mut out) {
                return self.fail(out, e);
            }
        }
        Ok(out)
    }
    /// Feed consecutive byte slices of one token. Each slice must match the
    /// vocabulary at the current offset. Wait for the entire ID before dispatch.
    pub fn feed_fragment(&mut self, id: u32, bytes: &[u8]) -> ToolResult<Delta> {
        let mut out = Delta::default();
        if !self.stopped() && !bytes.is_empty() {
            if let Err(e) = self.piece(id, Some(bytes), &mut out) {
                return self.fail(out, e);
            }
        }
        Ok(out)
    }
    fn piece(&mut self, id: u32, part: Option<&[u8]>, out: &mut Delta) -> ToolResult<()> {
        let token = self.tk.token_bytes(id).ok_or_else(bad_token)?;
        let (expected, offset) = self.fragment.unwrap_or((id, 0));
        let bytes = part.unwrap_or(token);
        if expected != id || !token[offset..].starts_with(bytes) {
            return Err(bad_token());
        }
        if bytes.len() > self.limit - self.used {
            return Err(malformed("Output byte limit exceeded.", "output_limit"));
        }
        self.used += bytes.len();
        if offset + bytes.len() < token.len() {
            self.fragment = Some((id, offset + bytes.len()));
            return Ok(());
        }
        self.fragment = None;
        if self.tk.control(id) {
            return self.control(id, out);
        }
        if let Some((_, body)) = &mut self.tag {
            body.extend_from_slice(token);
            return Ok(());
        }
        self.text(token, out)
    }
    fn control(&mut self, id: u32, out: &mut Delta) -> ToolResult<()> {
        self.flush_utf8(out)?;
        if let Some((close, body)) = self.tag.take() {
            if id != self.tk.sep {
                return Err(tags::invalid());
            }
            let text = std::str::from_utf8(&body).map_err(|_| bad_token())?;
            let tag = tags::parse(close, text)?;
            self.channels.tag(tag, self.request, &self.declared, out)
        } else if id == self.tk.open || id == self.tk.close {
            self.tag = Some((id == self.tk.close, Vec::new()));
            Ok(())
        } else if self.tk.profile.stop_ids.contains(&id) {
            self.channels.stop(out)
        } else {
            Err(tags::invalid())
        }
    }
    fn text(&mut self, bytes: &[u8], out: &mut Delta) -> ToolResult<()> {
        if self.utf8.is_empty() {
            if let Ok(text) = std::str::from_utf8(bytes) {
                return self.channels.text(text, out);
            }
        }
        self.utf8.extend_from_slice(bytes);
        // Lossy decoding must not replace a scalar split between token IDs.
        // Only an incomplete suffix can change when the next bytes arrive.
        let mut rest = self.utf8.as_slice();
        while let Err(e) = std::str::from_utf8(rest) {
            rest = &rest[e.valid_up_to()..];
            let Some(n) = e.error_len() else {
                let cut = self.utf8.len() - rest.len();
                if cut > 0 {
                    self.channels.text(&String::from_utf8_lossy(&self.utf8[..cut]), out)?;
                    self.utf8.drain(..cut);
                }
                return Ok(());
            };
            rest = &rest[n..];
        }
        self.flush_utf8(out)
    }
    fn flush_utf8(&mut self, out: &mut Delta) -> ToolResult<()> {
        if !self.utf8.is_empty() {
            self.channels.text(&String::from_utf8_lossy(&self.utf8), out)?;
            self.utf8.clear();
        }
        Ok(())
    }
    /// Append the returned delta once. Only this delta can contain calls.
    /// A length stop retains closed calls but discards an unfinished tag
    /// or call. Replace incomplete UTF-8 at EOF, as in tokenizer::decode.
    pub fn finish(&mut self, reason: &str) -> ToolResult<Output> {
        if self.terminal {
            return Err(ToolError::Stopped);
        }
        self.terminal = true;
        if reason != "length" && (self.fragment.is_some() || self.tag.is_some()) {
            return Err(malformed("Incomplete token or XTML tag.", "incomplete_call"));
        }
        let mut delta = Delta::default();
        self.flush_utf8(&mut delta)?;
        let finish_reason = self.channels.finish(self.request, reason, &mut delta)?;
        Ok(Output { delta, finish_reason })
    }
}

pub fn parse(
    tk: &Tokenizer,
    start: Channel,
    request: &ToolRequest,
    max_bytes: usize,
    ids: &[u32],
    reason: &str,
) -> ToolResult<Output> {
    let mut parser = Parser::new(tk, start, request, max_bytes)?;
    let mut delta = parser.feed(ids)?;
    let end = parser.finish(reason)?;
    delta.append(end.delta);
    Ok(Output { delta, finish_reason: end.finish_reason })
}

//! How far a DSML calls block goes, also when a cut parameter runs into the next block.
use super::markup::{
    block_tag, block_tag_at, mark_at, marked_param_close, next_structural_event_resume, probe_structural_at,
    spaced_word, BlockEvent, Markers, Probe, Span, BLOCK_OPEN_TAILS, MARK,
};
use super::respell;
use crate::pystr;
use std::collections::HashMap;

/// True if `raw` contains a DSML block close (`</｜DSML｜ calls>`) immediately followed
/// (allowing only optional whitespace) by a new block open (`<｜DSML｜ calls>`),
/// indicating a cut parameter whose closing tag is missing.
pub(super) fn param_crosses_block_boundary(raw: &str, markers: Markers<'_>) -> bool {
    block_boundary(raw, markers).is_some()
}

/// The index after that block close.
fn block_boundary(raw: &str, markers: Markers<'_>) -> Option<usize> {
    let mut pos = 0;
    while let Some(close) = block_tag(raw, pos, raw.len(), true) {
        let rest = pystr::lstrip(&raw[close.end..]);
        if markers.at(close.start + 2)
            && markers.at(raw.len() - rest.len() + 1)
            && mark_at(rest, 0, false).and_then(|n| spaced_word(rest, n, &BLOCK_OPEN_TAILS)).is_some()
        {
            return Some(close.end);
        }
        pos = close.end;
    }
    None
}

/// How far a DSML calls block goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extent {
    Open,
    /// The index after the closing block tag.
    Closed(usize),
    /// A cut parameter runs into the next block. The index after the block close in its value.
    Crossed(usize),
    /// Text that is no tag stands between the tags, from this index.
    Text(usize),
}

/// The extent of the block at the start of `calls_text` (optional newlines, then `<｜DSML｜ calls>`).
/// tags_only: text between the tags ends the scan.
pub(crate) fn block_extent(calls_text: &str, markers: Markers<'_>, tags_only: bool) -> Extent {
    let Some(open) = block_tag(calls_text, 0, calls_text.len(), false) else {
        return Extent::Open;
    };
    let mut pos = open.end;
    loop {
        let event = if tags_only {
            let rest_start = calls_text.len() - pystr::lstrip(&calls_text[pos..]).len();
            if rest_start == calls_text.len() {
                return Extent::Open;
            }
            match probe_structural_at(calls_text, rest_start, markers) {
                Probe::Ok(ev) => ev,
                Probe::More => return Extent::Open,
                Probe::No => return Extent::Text(rest_start),
            }
        } else {
            let (event, _) = next_structural_event_resume(calls_text, pos, markers);
            let Some((event, _)) = event else { return Extent::Open };
            event
        };
        match event {
            BlockEvent::BlockClose(s) => return Extent::Closed(s.end),
            BlockEvent::InvokeOpen(h) => pos = h.span.end,
            BlockEvent::InvokeClose(s) => pos = s.end,
            BlockEvent::ParamOpen(h) => {
                let close = marked_param_close(calls_text, h.end, markers);
                let raw = &calls_text[h.end..close.map_or(calls_text.len(), |c| c.start)];
                if let Some(end) = block_boundary(raw, markers.after(h.end)) {
                    return Extent::Crossed(h.end + end);
                }
                let Some(close) = close else { return Extent::Open };
                pos = close.end;
            }
        }
    }
}

fn next_boundary(text: &str, mut pos: usize) -> Option<(usize, usize, usize)> {
    while let Some(close) = block_tag(text, pos, text.len(), true) {
        let rest = pystr::lstrip(&text[close.end..]);
        let open_start = text.len() - rest.len();
        if let Some(after_mark) = mark_at(rest, 0, false) {
            if let Some(open_rel_end) = spaced_word(rest, after_mark, &BLOCK_OPEN_TAILS) {
                return Some((close.start, close.end, open_start + open_rel_end));
            }
        }
        pos = close.end;
    }
    None
}

fn next_respell_value_end(
    spans: &mut Vec<(Span, bool)>,
    scanned_at: &mut usize,
    text: &str,
    from: usize,
) -> Option<(Span, bool)> {
    while spans.last().is_none_or(|(s, _)| s.start < from) && *scanned_at < text.len() {
        match respell::value_end(text, *scanned_at, Markers::default()) {
            Some(hit) => {
                spans.push(hit);
                *scanned_at = hit.0.end;
            }
            None => *scanned_at = text.len(),
        }
    }
    let idx = spans.partition_point(|(s, _)| s.start < from);
    spans.get(idx).copied()
}

/// Lazy monotonic index for scanning spelled DSML blocks across one buffer without rescanning tails.
#[derive(Default)]
pub(crate) struct SpelledScan {
    exact_params: Vec<Span>,
    exact_params_at: usize,
    boundaries: Vec<(usize, usize, usize)>,
    boundaries_at: usize,
    exact_tail: HashMap<usize, Extent>,
    respell_params: Vec<(Span, bool)>,
    respell_params_at: usize,
    respell_tail: HashMap<usize, Option<Option<usize>>>,
}

impl SpelledScan {
    pub(crate) fn value_end(&mut self, text: &str, from: usize) -> Option<(Span, bool)> {
        next_respell_value_end(&mut self.respell_params, &mut self.respell_params_at, text, from)
    }

    fn exact_param_close(&mut self, text: &str, from: usize) -> Option<Span> {
        while self.exact_params.last().is_none_or(|s| s.start < from) && self.exact_params_at < text.len() {
            match marked_param_close(text, self.exact_params_at, Markers::default()) {
                Some(hit) => {
                    self.exact_params.push(hit);
                    self.exact_params_at = hit.end;
                }
                None => self.exact_params_at = text.len(),
            }
        }
        let idx = self.exact_params.partition_point(|s| s.start < from);
        self.exact_params.get(idx).copied()
    }

    fn boundary(&mut self, text: &str, from: usize, raw_end: usize) -> Option<usize> {
        while self.boundaries.last().is_none_or(|&(cs, _, _)| cs < from) && self.boundaries_at < text.len() {
            match next_boundary(text, self.boundaries_at) {
                Some(hit) => {
                    self.boundaries.push(hit);
                    self.boundaries_at = hit.2;
                }
                None => self.boundaries_at = text.len(),
            }
        }
        let idx = self.boundaries.partition_point(|&(cs, _, _)| cs < from);
        self.boundaries.get(idx).copied().filter(|&(_, _, oe)| oe <= raw_end).map(|(_, ce, _)| ce)
    }

    /// Cached equivalent of `block_extent(&text[at..], Markers::default().respelled(), true)` at a block open tag.
    pub(crate) fn exact_extent_at(&mut self, text: &str, at: usize) -> Extent {
        let Probe::Ok(open) = block_tag_at(text, at, false) else {
            return Extent::Open;
        };
        let markers = Markers::default().respelled();
        let mut pos = open.end;
        let mut visited = Vec::new();
        let abs = loop {
            if let Some(&cached) = self.exact_tail.get(&pos) {
                break cached;
            }
            let rest_start = text.len() - pystr::lstrip(&text[pos..]).len();
            if rest_start == text.len() {
                break Extent::Open;
            }
            let event = match probe_structural_at(text, rest_start, markers) {
                Probe::Ok(ev) => ev,
                Probe::More => break Extent::Open,
                Probe::No => break Extent::Text(rest_start),
            };
            match event {
                BlockEvent::BlockClose(s) => break Extent::Closed(s.end),
                BlockEvent::InvokeOpen(h) => pos = h.span.end,
                BlockEvent::InvokeClose(s) => pos = s.end,
                BlockEvent::ParamOpen(h) => {
                    let close = self.exact_param_close(text, h.end);
                    let raw_end = close.map_or(text.len(), |c| c.start);
                    if let Some(end) = self.boundary(text, h.end, raw_end) {
                        break Extent::Crossed(end);
                    }
                    let Some(close) = close else { break Extent::Open };
                    pos = close.end;
                    visited.push(pos);
                }
            }
        };
        for p in visited {
            self.exact_tail.insert(p, abs);
        }
        match abs {
            Extent::Open => Extent::Open,
            Extent::Closed(end) => Extent::Closed(end - at),
            Extent::Crossed(end) => Extent::Crossed(end - at),
            Extent::Text(end) => Extent::Text(end - at),
        }
    }

    /// Cached stop offset (relative to `at`) of `respell(&text[at..], Markers::default())`.
    pub(crate) fn respell_stop_at(&mut self, text: &str, at: usize) -> Option<Option<usize>> {
        let (spans, scanned_at, tail) =
            (&mut self.respell_params, &mut self.respell_params_at, &mut self.respell_tail);
        let mut next_close = |from: usize| next_respell_value_end(spans, scanned_at, text, from);
        respell::stop_at(text, at, &mut next_close, tail).map(|stop| stop.map(|end| end - at))
    }
}

/// Check whether `calls_text` is still inside an unclosed DSML calls block.
pub(crate) fn block_is_open(calls_text: &str, markers: Markers<'_>) -> bool {
    block_extent(calls_text, markers, false) == Extent::Open
}

/// True if `rest` is the start of a DSML marker that the text cuts.
pub(crate) fn starts_marker(rest: &str) -> bool {
    MARK.starts_with(rest)
}

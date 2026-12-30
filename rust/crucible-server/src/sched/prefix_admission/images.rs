//! Image paths are private to each request. Use the full content digest and layout, not the slot's short hash.
use super::{Ids, SchedJob, Value};
use crate::vision::{self, GLM5NEXT_VISION, HY4_VISION, MUSE_GLIMMER_VISION, NEMOCHONK_VISION, QWEN_VISION};

pub(super) struct Span<'a> {
    start: usize,
    end: usize,
    height: usize,
    width: usize,
    digest: &'a str,
    full_list_key: bool,
}

fn integer(item: &Value, key: &str) -> Option<usize> {
    let Value::Int(n) = item.get(key)? else { return None };
    usize::try_from(*n).ok()
}

fn span<'a>(item: &'a Value, ids: &Ids<'_>) -> Option<Span<'a>> {
    let start = integer(item, "offset")?;
    let height = integer(item, "height")?;
    let width = integer(item, "width")?;
    let digest = item.get("digest")?.as_str()?;
    if start >= ids.len() || digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let pad = ids.token(start)?;
    let family = [QWEN_VISION, GLM5NEXT_VISION, NEMOCHONK_VISION, HY4_VISION, MUSE_GLIMMER_VISION]
        .into_iter()
        .find(|f| f.pad == pad)?;
    let unit = family.unit as usize;
    if height == 0 || width == 0 || !height.is_multiple_of(unit) || !width.is_multiple_of(unit) {
        return None;
    }
    let columns = (width / unit).checked_add(usize::from(family.row_end))?;
    let end = start.checked_add((height / unit).checked_mul(columns)?)?;
    // ids excludes the private logit row, which can itself end an image.
    let full_list_key = pad == MUSE_GLIMMER_VISION.pad;
    (end <= ids.len() + 1).then_some(Span { start, end, height, width, digest, full_list_key })
}

pub(super) fn spans<'a>(job: &'a SchedJob, ids: &Ids<'_>) -> Option<Vec<Span<'a>>> {
    let Some(images) = job.payload.fields.get("images") else { return Some(Vec::new()) };
    let items = images.as_list()?;
    if items.len() > vision::MAX_IMAGES as usize {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    let mut end = 0;
    for item in items {
        let image = span(item, ids)?;
        if image.start < end {
            return None;
        }
        end = image.end;
        out.push(image);
    }
    Some(out)
}

pub(super) fn common_bound(left: &[Span<'_>], right: &[Span<'_>], limit: usize) -> usize {
    // Muse-Glimmer derives the state tenant from every image, including those beyond the cut.
    let full_list = left.iter().chain(right).any(|s| s.full_list_key);
    if full_list && left.len() != right.len() {
        return 0;
    }
    for (a, b) in left.iter().zip(right) {
        let at = a.start.min(b.start);
        if !full_list && at >= limit {
            return limit;
        }
        if (a.start, a.height, a.width) != (b.start, b.height, b.width) || !a.digest.eq_ignore_ascii_case(b.digest) {
            return if full_list { 0 } else { at };
        }
    }
    left.get(right.len()).or_else(|| right.get(left.len())).map_or(limit, |s| limit.min(s.start))
}

// Skip later images that cross the first candidate boundary. The subsequent token check
// proves the match. This digest check only avoids long scans for unrelated images.
pub(super) fn first_cut(spans: &[Span<'_>], floor: usize, grid: usize) -> usize {
    let mut point = floor.max(spans[0].end).next_multiple_of(grid);
    for image in &spans[1..] {
        if point <= image.start {
            break;
        }
        if point < image.end {
            point = image.end.next_multiple_of(grid);
        }
    }
    point
}

pub(super) fn before_first(job: &SchedJob, cut: usize) -> bool {
    job.payload
        .fields
        .get("images")
        .and_then(Value::as_list)
        .and_then(|v| v.first())
        .and_then(|item| integer(item, "offset"))
        .is_some_and(|start| cut <= start)
}

pub(super) fn same_first(first: &Span<'_>, other: &SchedJob) -> bool {
    other
        .payload
        .fields
        .get("images")
        .and_then(Value::as_list)
        .and_then(|v| v.first())
        .and_then(|item| item.get("digest"))
        .and_then(Value::as_str)
        .is_some_and(|s| first.digest.eq_ignore_ascii_case(s))
}

pub(super) fn aligned(images: &[Span<'_>], limit: usize, grid: usize) -> usize {
    let mut cut = limit / grid * grid;
    for span in images.iter().rev() {
        if cut >= span.end {
            break;
        }
        if cut > span.start {
            cut = span.start / grid * grid;
        }
    }
    cut
}

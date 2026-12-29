"""Prefix ownership for capture turns. No token text or tokenizer is needed."""
import hashlib
import struct
from dataclasses import replace
from itertools import groupby

THINK = (248068, 248069)


def _visible(tokens, markers, *, keep_unclosed=True):
    """Keep unfinished reasoning for supervision, but not for root matching."""
    if not markers or markers[0] not in tokens:
        return range(len(tokens))
    kept = []
    start = None
    for i, token in enumerate(tokens):
        if token == markers[0] and start is None:
            start = i
        if start is None:
            kept.append(i)
        elif token == markers[1]:
            start = None
    if keep_unclosed and start is not None:
        kept.extend(range(start, len(tokens)))
    return kept


def _session(trace):
    return trace.model_fingerprint, trace.vocab_size, trace.session


def _prefix(a, b):
    return len(a) <= len(b) and a == b[:len(a)]


def _claim_visible(rows, markers):
    # A normalized prefix can occur at different raw offsets. Give the original
    # turn priority over a client copy with its reasoning removed.
    projected = []
    for row in rows:
        indices = _visible(row.tokens, markers)
        key = tuple(row.tokens[i] for i in indices)
        projected.append((key, indices, row))
    projected.sort(key=lambda item: (item[0], -len(item[2].tokens), item[2].tokens))
    stack = []
    for key, indices, row in projected:
        while stack and not _prefix(stack[-1][0], key):
            stack.pop()
        prior = stack[-1][1] if stack else b""
        mask = bytearray(row.mask)
        owned = bytearray(len(key))
        for j, pos in enumerate(indices):
            if j < len(prior) and prior[j]:
                mask[pos] = 0
                owned[j] = 1
            else:
                owned[j] = mask[pos]
        stack.append((key, owned))
        yield replace(row, mask=bytes(mask))


def _merge_prefixes(rows):
    # In lexicographic order all extensions are adjacent to their parent.
    # Carry a dropped mask into exactly one descendant, even across a fork.
    previous = None
    for row in sorted(rows, key=lambda r: r.tokens):
        if previous is not None and _prefix(previous.tokens, row.tokens):
            mask = bytearray(row.mask)
            for i, flag in enumerate(previous.mask):
                mask[i] |= flag
            row = replace(row, mask=bytes(mask))
        elif previous is not None:
            yield previous
        previous = row
    if previous is not None:
        yield previous


def deduplicate(traces, *, markers=THINK):
    """O(N log N) sorts plus linear mask passes, separately for each session."""
    rows = sorted(traces, key=_session)
    for row in rows:
        row.require_public()
    # Position zero has no seed. A seed-only retry must not transfer its
    # mask to a longer turn. Stripping can also remove the last target.
    eligible = (row for row in rows if row.has_targets())
    result = []
    for _, grouped in groupby(eligible, key=_session):
        # Claim raw prefixes first: a hidden span also belongs to just one
        # child when several continuations copy their parent's full mask.
        raw = _claim_visible(grouped, None)
        merged = _merge_prefixes(_claim_visible(raw, markers))
        result.extend(row for row in merged if row.has_targets())
    return result


def _root(trace, markers, width):
    # Root identity must not depend on whether generation reached </think>.
    first = trace.mask.find(1)
    prompt = trace.prompt[:first] if first > 0 else trace.prompt
    positions = _visible(prompt, markers, keep_unclosed=False)
    return tuple(prompt[i] for i in positions[:width])


def _groups(rows, markers, width):
    # Join overlapping prompt roots and explicit session IDs transitively.
    # A shortened prompt must never hash to a different partition than its child.
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    roots = [_root(r, markers, width) for r in rows]
    sessions = {}
    first = None
    for i in sorted(parents, key=roots.__getitem__):
        # An empty root gives no evidence of a shared prompt. An explicit
        # session can still link it to a related turn.
        if roots[i]:
            if first is None or not _prefix(roots[first], roots[i]):
                first = i
            parents[find(i)] = find(first)
        if rows[i].session:
            other = sessions.setdefault(_session(rows[i]), i)
            parents[find(i)] = find(other)
    keys = {}
    for i, root in enumerate(roots):
        group = find(i)
        keys[group] = min(keys.get(group, root), root)
    return [keys[find(i)] for i in range(len(rows))]


def split(traces, *, markers=THINK, root_tokens=None):
    """Assign one SHA-256 bucket in ten to held-out dialogue roots."""
    if root_tokens is not None and root_tokens <= 0:
        raise ValueError("The root length must be positive")
    rows = list(traces)
    train, held = [], []
    for row, root in zip(rows, _groups(rows, markers, root_tokens), strict=True):
        row.require_public()
        digest = hashlib.sha256(struct.pack(f"<{len(root)}I", *root)).digest()
        (held if int.from_bytes(digest, "big") % 10 == 0 else train).append(row)
    return train, held


def main(argv=None):
    """Deduplicate public DCT3 inputs before generating window-bounded taps."""
    import argparse

    from . import dct

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('spools', nargs='+')
    args = parser.parse_args(argv)
    rows = deduplicate(trace for path in args.spools for trace in dct.read(path))
    dct.write(args.output, rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

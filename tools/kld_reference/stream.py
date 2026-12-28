"""Layer-outer, offline teacher forcing. No engine modules or candidate weights.

The two sequential stores contain losslessly widened FP32 residuals. An adapter
owns all arithmetic boundaries, including the native casts on reload. A spill
uses private, disposable files. An interrupt discards the entire unfinished run.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO, Callable, Protocol

import numpy as np


from .checkpoint import LayerCheckpoint, SpoolBudget, estimate_spool_budget, run_identity


MAX_QUERIES = 32  # Embedding and incremental tiles. Full-sequence models tile attention internally.
RESIDENT_BYTES = 256 * 1024**2  # Both residual queues, not device or output memory.
ROUNDING_LIMIT = 1e-10  # Maximum negative roundoff in FP64 KL, in nats.


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


@dataclass(frozen=True)
class Span:
    """An expanded image span [start, stop) and the original immutable image."""

    start: int
    stop: int
    pixels: bytes

    def __post_init__(self):
        if not _integer(self.start) or not _integer(self.stop, self.start + 1):
            raise ValueError("invalid image span")
        if not isinstance(self.pixels, bytes) or not self.pixels:
            raise ValueError("missing image bytes")


@dataclass(frozen=True)
class Case:
    """IDs include all labels. Optional rotary triples cover only the consumed IDs."""

    case_id: str
    ids: tuple[int, ...]
    prefix_len: int
    images: tuple[Span, ...] = ()
    axes: tuple[tuple[int, int, int], ...] | None = None

    def __post_init__(self):
        if not isinstance(self.case_id, str) or not self.case_id:
            raise ValueError("missing case ID")
        if not isinstance(self.ids, tuple) or not all(map(_integer, self.ids)):
            raise ValueError("expected immutable, unsigned token IDs")
        if not _integer(self.prefix_len, 1) or self.prefix_len >= len(self.ids):
            raise ValueError("missing prefix or teacher label")
        if not isinstance(self.images, tuple):
            raise ValueError("expected immutable image spans")
        end = 0
        for image in self.images:
            if not isinstance(image, Span) or image.start < end or image.stop > self.prefix_len:
                raise ValueError("unordered, overlapping or out-of-prefix image span")
            end = image.stop
        if self.axes is not None:
            if not isinstance(self.axes, tuple) or len(self.axes) != len(self.ids) - 1:
                raise ValueError("missing rotary coordinates")
            for xyz in self.axes:
                if not isinstance(xyz, tuple) or len(xyz) != 3 or not all(_integer(i) and i < 2**32 for i in xyz):
                    raise ValueError("invalid rotary coordinates")


@dataclass(frozen=True)
class Block:
    start: int
    ids: tuple[int, ...]
    axes: tuple[tuple[int, int, int], ...] | None
    scored: int = 1  # Number of trailing hidden rows that predict a frozen label.

    @property
    def stop(self):
        return self.start + len(self.ids)


@dataclass(frozen=True)
class Route:
    experts: tuple[int, ...]
    kth_id: int
    next_id: int
    gap: float
    visit: int | None = None  # Logical visit ordinal, assigned by the scheduler.

    @property
    def k(self):
        return len(self.experts)


def route(selected: tuple[int, ...], scores: np.ndarray) -> Route:
    """Use the actual post-bias ranking of routed experts, excluding shared experts.

    Preserve the upstream selected set at a tie. Break ties within each side
    by ascending ID, so the last selected expert has the largest tied ID.
    """
    if scores.ndim != 1 or scores.dtype.kind != "f" or not np.isfinite(scores).all():
        raise ValueError("invalid post-bias ranking scores")
    if (not isinstance(selected, tuple) or not 0 < len(selected) < len(scores)
            or not all(_integer(i) and i < len(scores) for i in selected) or len(set(selected)) != len(selected)):
        raise ValueError("invalid selected experts")
    values = scores.astype(np.float64)
    kth = min(selected, key=lambda i: (values[i], -i))
    scale = max(1e-12, float(np.abs(values).max()))  # Protocol floor for zero or tiny scores.
    last_in = float(values[kth])
    values[list(selected)] = -np.inf
    next_id = int(values.argmax())
    best_out = float(values[next_id])
    if last_in < best_out:
        raise ValueError("selected experts contradict the supplied ranking")
    gap = (last_in - best_out) / scale
    if not np.isfinite(gap):
        raise ValueError("nonfinite normalized router gap")
    return Route(selected, kth, next_id, gap)


@dataclass(frozen=True)
class Step:
    hidden: np.ndarray
    state: object  # KV, convolution history and recurrent state for this sequence.
    routes: tuple[Route | None, ...]  # One per scored row. None only for dense visits.


class Adapter(Protocol):
    width: int
    vocab_size: int
    visits: tuple[int, ...]

    def execution(self, arm: str) -> AbstractContextManager: ...
    def embedding(self, images: tuple[Span, ...]) -> Callable[[Block], np.ndarray]: ...
    def layer(self, index: int) -> AbstractContextManager[Callable[[Block, np.ndarray, object], Step]]: ...
    def project(self, selected: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Key:
    case_id: str
    visible: int
    label: int
    position_map_sha256: str


def coordinates(start, stop, axes):
    """Use the same little-endian triples for the model and the conditioning proof."""
    if axes is None:
        return np.repeat(np.arange(start, stop, dtype='<u4')[:, None], 3, axis=1)
    return np.asarray(axes, dtype='<u4').reshape(stop-start, 3)


def position_digest(visible, axes):
    selected = None if axes is None else axes[:visible]
    return sha256(coordinates(0, visible, selected).tobytes()).hexdigest()


@dataclass(frozen=True)
class Capture:
    keys: tuple[Key, ...]
    logits: np.ndarray
    decisions: tuple[tuple[Route | None, ...], ...]  # row, logical visit

    @property
    def routes(self):
        return tuple(tuple(r.experts if r else () for r in row) for row in self.decisions)

    @property
    def boundaries(self):
        # Stable minimum: the earliest visit wins an exact tie. Dense rows have no boundary.
        return tuple(min((r for r in row if r is not None), key=lambda r: r.gap, default=None)
                     for row in self.decisions)


def _blocks(case, size, *, full_sequence=False):
    if full_sequence:
        # The final label is never an input, even when scoring the whole causal sequence at once.
        yield Block(0, case.ids[:-1], case.axes, len(case.ids) - case.prefix_len)
        return
    start = 0
    while start < len(case.ids) - 1:
        # End the prefill exactly at p. Then force one fixed label per step.
        stop = min(case.prefix_len, start + size) if start < case.prefix_len else start + 1
        axes = None if case.axes is None else case.axes[start:stop]
        yield Block(start, case.ids[start:stop], axes, int(stop >= case.prefix_len))
        start = stop


def _matrix(value, shape):
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.float32:
        raise ValueError(f"expected FP32 matrix with shape {shape}")
    if not np.isfinite(value).all():
        raise ValueError("nonfinite output from reference adapter")
    return np.ascontiguousarray(value)


def _write(target, hidden, shape):
    data = _matrix(hidden, shape)
    if target.write(data) != data.nbytes:
        raise OSError("short activation write")


def _embed(model, cases, block_size, target):
    for case in cases:
        embed = model.embedding(case.images)
        for block in _blocks(case, block_size):
            _write(target, embed(block), (len(block.ids), model.width))
        del embed


def _visit_stream(model, index, cases, block_size, source, target, routes):
    row = 0
    with model.layer(index) as forward:
        for case in cases:
            state = None
            for block in _blocks(case, block_size, full_sequence=getattr(model, "full_sequence", False)):
                shape = (len(block.ids), model.width)
                data = source.read(shape[0] * shape[1] * np.dtype(np.float32).itemsize)
                hidden = np.frombuffer(data, dtype=np.float32).reshape(shape)
                step = forward(block, hidden, state)
                _write(target, step.hidden, shape)
                state = step.state
                if len(step.routes) != block.scored:
                    raise ValueError("misaligned route count")
                for decision in step.routes:
                    decision = None if decision is None else replace(decision, visit=len(routes[row]))
                    routes[row].append(decision)
                    row += 1
            del state, step
    if source.read(1) or row != len(routes):
        raise ValueError("misaligned activation queue")


def _visit(model, index, cases, block_size, source, target, routes):
    target.seek(0)
    target.truncate()
    source.seek(0)
    _visit_stream(model, index, cases, block_size, source, target, routes)


def _selected(source, cases, rows, width):
    result = np.empty((rows, width), dtype=np.float32)
    source.seek(0)
    offset = 0
    for case in cases:
        source.seek((case.prefix_len - 1) * width * result.itemsize, 1)
        count = len(case.ids) - case.prefix_len
        target = result[offset:offset + count]
        if source.readinto(target) != target.nbytes:
            raise ValueError("short final activation queue")
        offset += count
    return result


def _capture_checkpointed(model, cases, keys, *, arm, block_size, checkpoint_dir,
                          model_fingerprint=None, on_progress=None) -> Capture:
    if callable(model_fingerprint):
        model_fingerprint = model_fingerprint(arm)
    elif model_fingerprint is None and callable(getattr(model, "fingerprint", None)):
        model_fingerprint = model.fingerprint(arm)
    identity, identity_sha = run_identity(
        arm=arm,
        width=model.width,
        vocab_size=model.vocab_size,
        visits=tuple(model.visits),
        full_sequence=bool(getattr(model, "full_sequence", False)),
        block_size=block_size,
        cases=cases,
        keys=keys,
        position_digest_fn=position_digest,
        model_fingerprint=model_fingerprint,
    )
    store = LayerCheckpoint(checkpoint_dir, identity, identity_sha, len(keys))
    resumed = store.load(Route)
    if resumed is not None and resumed["stage"] == "done":
        logits = resumed["logits"]
        logits.flags.writeable = False
        if on_progress is not None:
            on_progress(dict(stage="resumed_done", completed_visits=len(model.visits),
                             total_visits=len(model.visits)))
        return Capture(keys, logits, tuple(map(tuple, resumed["routes"])))

    with model.execution(arm):
        if resumed is None:
            routes = [[] for _ in keys]
            slot = 0
            temp, target, writer = store.stage_writer(slot)
            try:
                _embed(model, cases, block_size, writer)
                hidden_sha = writer.finish()
            except BaseException:
                writer.abort()
                raise
            hidden_path = store.commit_layer(
                completed_visits=0,
                slot=slot,
                temp_path=temp,
                target_path=target,
                hidden_sha256=hidden_sha,
                written_bytes=writer.written,
                routes=routes,
            )
            completed = 0
            if on_progress is not None:
                on_progress(dict(stage="embedded", completed_visits=0, total_visits=len(model.visits),
                                 hidden_sha256=hidden_sha))
        else:
            routes = resumed["routes"]
            slot = resumed["slot"]
            hidden_path = resumed["hidden_path"]
            completed = resumed["completed_visits"]
            if on_progress is not None:
                on_progress(dict(stage="resumed", completed_visits=completed, total_visits=len(model.visits)))

        for visit_ordinal in range(completed, len(model.visits)):
            index = model.visits[visit_ordinal]
            next_slot = 1 - slot
            temp, target, writer = store.stage_writer(next_slot)
            try:
                with hidden_path.open("rb") as source:
                    _visit_stream(model, index, cases, block_size, source, writer, routes)
                hidden_sha = writer.finish()
            except BaseException:
                writer.abort()
                raise
            hidden_path = store.commit_layer(
                completed_visits=visit_ordinal + 1,
                slot=next_slot,
                temp_path=temp,
                target_path=target,
                hidden_sha256=hidden_sha,
                written_bytes=writer.written,
                routes=routes,
            )
            slot = next_slot
            if on_progress is not None:
                on_progress(dict(stage="layer", visit_ordinal=visit_ordinal, layer_index=index,
                                 completed_visits=visit_ordinal + 1, total_visits=len(model.visits),
                                 hidden_sha256=hidden_sha))

        with hidden_path.open("rb") as source:
            selected = _selected(source, cases, len(keys), model.width)
        logits = _matrix(model.project(selected), (len(keys), model.vocab_size))
        store.commit_done(slot=slot, routes=routes, logits=logits)
        if on_progress is not None:
            on_progress(dict(stage="done", completed_visits=len(model.visits), total_visits=len(model.visits)))

    logits.flags.writeable = False
    return Capture(keys, logits, tuple(map(tuple, routes)))


def capture(model: Adapter, cases, *, arm="native", block_size=MAX_QUERIES,
            max_block_size=MAX_QUERIES, memory_bytes=RESIDENT_BYTES, scratch: Path | None = None,
            checkpoint_dir: Path | None = None, model_fingerprint: str | Callable[[str], str] | None = None,
            on_progress: Callable[[dict], None] | None = None) -> Capture:
    """Load each logical visit once for the whole queue, never once per prefix."""
    cases = tuple(cases)
    if (arm not in ("native", "fp32") or not _integer(max_block_size, 1)
            or not _integer(block_size, 1) or block_size > max_block_size):
        raise ValueError("invalid precision or query tile")
    if not cases or len({c.case_id for c in cases}) != len(cases):
        raise ValueError("empty or duplicate case queue")
    if not model.visits or not _integer(model.width, 1) or not _integer(model.vocab_size, 1):
        raise ValueError("invalid adapter dimensions")
    if any(max(c.ids) >= model.vocab_size for c in cases):
        raise ValueError("token ID outside the logical vocabulary")
    keys = tuple(Key(c.case_id, p, c.ids[p], position_digest(p, c.axes))
                 for c in cases for p in range(c.prefix_len, len(c.ids)))
    if checkpoint_dir is not None:
        return _capture_checkpointed(
            model,
            cases,
            keys,
            arm=arm,
            block_size=block_size,
            checkpoint_dir=checkpoint_dir,
            model_fingerprint=model_fingerprint,
            on_progress=on_progress,
        )
    routes = [[] for _ in keys]
    size = sum(len(c.ids) - 1 for c in cases) * model.width * np.dtype(np.float32).itemsize
    if not _integer(memory_bytes, 1) or (2 * size > memory_bytes and scratch is None):
        raise ValueError("invalid memory budget or missing explicit scratch directory")

    def store() -> BinaryIO:
        return BytesIO() if 2 * size <= memory_bytes else TemporaryFile(dir=scratch)

    with model.execution(arm), store() as source, store() as target:
        _embed(model, cases, block_size, source)
        for index in model.visits:
            _visit(model, index, cases, block_size, source, target, routes)
            source, target = target, source
        selected = _selected(source, cases, len(keys), model.width)
        logits = _matrix(model.project(selected), (len(keys), model.vocab_size))
    logits.flags.writeable = False
    return Capture(keys, logits, tuple(map(tuple, routes)))


def verify_prefix(model: Adapter, case: Case, reference: Capture, row: int, **schedule):
    """Check a sentinel row in isolation. Also change its unconsumed label."""
    if not _integer(row) or row >= len(reference.keys):
        raise ValueError("invalid prefix row")
    key = reference.keys[row]
    p = key.visible
    if key.case_id != case.case_id or not case.prefix_len <= p < len(case.ids) or key.label != case.ids[p]:
        raise ValueError("prefix alignment mismatch")
    label = (key.label + 1) % model.vocab_size
    axes = None if case.axes is None else case.axes[:p]
    short = Case(case.case_id, (*case.ids[:p], label), p, case.images, axes)
    replay = capture(model, (short,), **schedule)
    if (replay.keys[0].position_map_sha256 != key.position_map_sha256 or
            replay.decisions[0] != reference.decisions[row] or
            not np.array_equal(replay.logits[0].view(np.uint32), reference.logits[row].view(np.uint32))):
        raise ValueError("prefix-only replay changed the reference row")


@dataclass(frozen=True)
class Noise:
    native_top1: int
    fp32_top1: int
    top1_flip: bool
    kl_native_fp32: float
    kl_fp32_native: float
    max_error: float
    route_changes: int
    repeatable: bool | None = None


@dataclass(frozen=True)
class Pair:
    native: Capture
    fp32: Capture
    noise: tuple[Noise, ...]


def _logp(row):
    x = row.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def _kl(p, q):
    value = float(np.sum(np.exp(p) * (p - q)))
    if not np.isfinite(value) or value < -ROUNDING_LIMIT:
        raise ValueError("invalid precision-control KL")
    return max(value, 0.0)


def compare(native, fp32, routes, promoted_routes):
    """Independent FP64 precision diagnostics. Never subtract these from a candidate KL."""
    if native.ndim != 1 or native.size == 0 or native.shape != fp32.shape:
        raise ValueError("mismatched precision-control rows")
    p, q = _logp(native), _logp(fp32)
    a, b = int(native.argmax()), int(fp32.argmax())  # First maximum: lowest token ID.
    changes = sum(set(r) != set(s) for r, s in zip(routes, promoted_routes, strict=True))
    drift = float(np.max(np.abs(native.astype(np.float64) - fp32)))
    return Noise(a, b, a != b, _kl(p, q), _kl(q, p), drift, changes)


def precision_pair(model: Adapter, cases, *, checkpoint_dir: Path | None = None, **schedule) -> Pair:
    """Repeat native bit-for-bit. Then widen operations, not the trained values."""
    cases = tuple(cases)
    base = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if base is not None:
        if base.is_symlink():
            raise ValueError("checkpoint directory must not be a symlink")
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
    native_dir = None if base is None else base / "native"
    repeat_dir = None if base is None else base / "native_repeat"
    fp32_dir = None if base is None else base / "fp32"
    native = capture(model, cases, arm="native", checkpoint_dir=native_dir, **schedule)
    repeat = capture(model, cases, arm="native", checkpoint_dir=repeat_dir, **schedule)
    if (repeat.keys != native.keys or repeat.decisions != native.decisions or
            not np.array_equal(repeat.logits.view(np.uint32), native.logits.view(np.uint32))):
        raise ValueError("native reference is not repeatable")
    del repeat
    fp32 = capture(model, cases, arm="fp32", checkpoint_dir=fp32_dir, **schedule)
    if native.keys != fp32.keys:
        raise ValueError("precision arms consumed different cases")
    rows = zip(native.logits, fp32.logits, native.routes, fp32.routes, strict=True)
    noise = tuple(replace(compare(*row), repeatable=True) for row in rows)
    return Pair(native, fp32, noise)

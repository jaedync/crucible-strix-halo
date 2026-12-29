"""Bounded sampling, staging and supervision of independent DFlash2 blocks."""
from collections import deque
from contextlib import closing
from dataclasses import dataclass

import numpy as np
import torch

from .model import bf
from .objective import chunked_ce

ANCHOR_CAP = 512
ALIGN = 128


def sample_anchors(mask, *, seed, epoch):
    # A supervised token at t is predicted from the seed at t-1.
    choices = np.flatnonzero(np.frombuffer(mask, dtype=np.uint8)[1:])
    if len(choices) > ANCHOR_CAP:
        rng = np.random.default_rng([seed, epoch])
        choices = np.sort(rng.choice(choices, ANCHOR_CAP, replace=False))
    return choices, (len(choices) + ALIGN - 1) // ALIGN * ALIGN


@dataclass(frozen=True)
class Example:
    ids: torch.Tensor
    taps: torch.Tensor
    mask: bytes
    start: int
    fingerprint: bytes

    def project(self, model, anchors):
        prefill = self.mask.index(1) - self.start
        return model(self.ids, self.taps, anchors, self.start, prefill)


def _prepare(frame, geometry, device):
    trace = frame.trace
    trace.require_public()
    g = geometry
    shape = (len(g.taps), 1, 1, len(trace.tokens) - frame.start, g.hidden)
    if frame.window < g.window or frame.taps.shape != shape or trace.vocab_size != g.vocab:
        raise ValueError("Replay geometry differs from the model")
    # A copy gives torch a writable array and flattens layers per token, not
    # tokens per layer. Keep BF16 bits intact until the context projection.
    values = frame.taps[:, 0, 0].transpose(1, 0, 2).copy()
    taps = torch.from_numpy(values).view(torch.bfloat16).flatten(1)
    ids = torch.tensor(trace.tokens, dtype=torch.long)
    if device.type == 'cuda':
        taps = taps.pin_memory().to(device, non_blocking=True)
        ids = ids.pin_memory().to(device, non_blocking=True)
    return Example(ids, taps, trace.mask, frame.start, trace.model_fingerprint)


def examples(store, order, model, *, stopped=None):
    device = model.head.device
    with closing(store.prefetch(order, stopped=stopped)) as frames:
        if device.type == 'cuda':
            yield from _staged(frames, model.geometry, device)
        else:
            for frame in frames:
                yield _prepare(frame, model.geometry, device)


def _staged(frames, geometry, device):
    # HIP uses the CUDA stream API. An event fences each copy, not the entire
    # producer stream: the next transfer may overlap the current optimizer step.
    stream = torch.cuda.Stream(device=device)
    consumer = torch.cuda.current_stream(device)
    queue = deque()
    for frame in frames:
        with torch.cuda.stream(stream):
            item = _prepare(frame, geometry, device)
            queue.append((item, stream.record_event()))
        if len(queue) == 2:
            yield _ready(queue, consumer)
    while queue:
        yield _ready(queue, consumer)


def _ready(queue, consumer):
    example, ready = queue.popleft()
    consumer.wait_event(ready)
    example.taps.record_stream(consumer)
    example.ids.record_stream(consumer)
    return example


def batches(example, block, *, seed, epoch):
    anchors, padded = sample_anchors(example.mask, seed=seed, epoch=epoch)
    if not len(anchors):
        raise ValueError("Replay needs a supervised target after the seed")
    # Stop each block at its first unsupervised token, even between two turns.
    mask = np.frombuffer(example.mask + bytes(block), dtype='u1')
    positions = anchors[:, None] + np.arange(1, block)
    valid = np.logical_and.accumulate(mask[positions], axis=1)
    total = int(valid.sum())
    padded_anchors = np.pad(anchors, (0, padded - len(anchors)), mode='edge')
    for first in range(0, padded, ALIGN):
        rows = slice(first, first + ALIGN)
        device = example.ids.device
        yield (torch.as_tensor(padded_anchors[rows], device=device),
               torch.as_tensor(valid[rows], device=device), int(valid[rows].sum()) / total)


def block_loss(model, example, anchors, valid):
    hidden = example.project(model, anchors)
    active = hidden[:len(valid)][valid]
    row, slot = torch.where(valid)
    previous = anchors[row] + slot
    selector = model.candidate_selector
    cond = selector.condition(active, example.ids[previous])
    return chunked_ce(active, model.head, example.ids[previous + 1], cond, bf(selector.successor_codebook))


@torch.no_grad()
def acceptance(model, example, seed):
    total, count = 0, 0
    for anchors, valid, _ in batches(example, model.geometry.block, seed=seed, epoch=0):
        anchors = anchors[:len(valid)]
        hidden = example.project(model, anchors)
        ids = example.ids
        # Keep the stable top-k sort below the training logits budget too.
        pred = torch.cat([model.candidate_selector.walk(h, ids[a], model.head)
                          for h, a in zip(hidden.split(32), anchors.split(32), strict=True)])
        positions = anchors[:, None] + torch.arange(1, model.geometry.block, device=ids.device)
        match = valid & (pred == ids[positions.clamp_max(len(ids) - 1)])
        total += int(match.cumprod(1).sum()) + len(anchors)
        count += len(anchors)
    return total, count

"""Disposable CPU controls for the independent producer. These are not reference weights.

A local control.f32 is exactly the little-endian native output of control_bytes().
It is a test fixture, never a release file or a substitute for upstream parity.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import stream


_REASONS = {
    "scale": "scale changed the logit distribution",
    "expert": "selected expert changed",
    "position": "position ID changed",
    "image_span": "image span missing",
    "byte": "reference SHA-256 mismatch",
}
_PREFIX = 5
_FAULT_TOKEN = _PREFIX - 1  # Change the last visible prefill position, not a label.


def control_case() -> stream.Case:
    # The repeated image marker spans two tiles when the control tile is two.
    image = stream.Span(2, _PREFIX, bytes((240, 80, 24, 250, 90, 20, 225, 70, 18)))
    ids = (1, 7, 8, 8, 8, 3, 6, 0, 9, 4, 1, 5, 2)
    return stream.Case("synthetic", ids, _PREFIX, images=(image,))


def _bf16(x):
    """IEEE binary32 to bfloat16, nearest with ties to even, then widen exactly."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    tie = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + tie) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _weights(rows, cols, seed):
    # Small, deterministic BF16 training values. Both arms read the same bits.
    values = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    return _bf16(((values * seed + 3) % 23 - 11) / 13)


class TinyModel:
    """Two recurrent routed layers for control injection, not an upstream emulator."""

    width = 4
    vocab_size = 11
    visits = (0, 1)

    def __init__(self, fault=None):
        if fault is not None and fault not in _REASONS:
            raise ValueError("unknown control fault")
        self.fault = fault

    @contextmanager
    def execution(self, arm):
        self.cast = _bf16 if arm == "native" else np.float32
        self.positions, self.images, self.scales = [], [], []
        yield

    def embedding(self, images):
        table = _weights(self.vocab_size, self.width, 7)
        if self.fault == "image_span":
            images = images[1:]
        patches = {}
        for span in images:
            self.images.append((span.start, span.stop, sha256(span.pixels).digest()))
            rgb = np.frombuffer(span.pixels, dtype=np.uint8).reshape(span.stop - span.start, 3)
            for pos, pixel in enumerate(rgb, span.start):
                patches[pos] = self.cast(np.append(pixel.astype(np.float32), np.float32(128)) / 255)

        def embed(block):
            return np.stack([patches.get(pos, table[token])
                             for pos, token in enumerate(block.ids, block.start)])
        return embed

    @contextmanager
    def layer(self, index):
        scales = _bf16([0.91, 0.82, 0.76, 0.83])
        if self.fault == "scale" and index == 0:
            scales[0] *= 2
        self.scales.append(tuple(scales))
        gate = _weights(self.width, 3, 5 + index)
        experts = _weights(3, self.width, 11 + index)
        direction = _bf16([0.014, -0.023, 0.019, -0.015])

        def forward(block, hidden, state):
            prev = np.zeros(self.width, dtype=np.float32) if state is None else state
            rows = np.empty_like(hidden)
            for j, x in enumerate(hidden):
                position = block.start + j
                target = index == 0 and position == _FAULT_TOKEN
                if target and self.fault == "position":
                    position += 1
                if index == 0:
                    self.positions.append(position)
                h = self.cast(x * scales + prev * np.float32(0.5) + direction * position)
                scores = self.cast(h @ gate)
                if target and self.fault == "expert":
                    winner = int(np.argmax(scores))
                    other = (winner + 1) % len(experts)
                    scores[[winner, other]] = scores[[other, winner]]
                chosen = int(np.argmax(scores))  # First maximum wins.
                prev = self.cast(h + experts[chosen])
                rows[j] = prev
            routes = (stream.route((chosen,), scores),) if block.scored else ()
            return stream.Step(rows, prev, routes)
        yield forward

    def project(self, selected):
        # Use the same FP32 dot products in the two arms, with no output rounding.
        return selected @ _weights(self.vocab_size, self.width, 9).T


@dataclass(frozen=True)
class _Control:
    payload: bytes
    digest: bytes
    routes: tuple
    positions: tuple
    images: tuple
    scales: tuple


def _control(fault=None):
    model = TinyModel(fault)
    capture = stream.capture(model, [control_case()], block_size=2)
    payload = capture.logits.astype("<f4", copy=False).tobytes()
    digest = sha256(payload).digest()  # Recompute for numerical mutants, not corruption.
    if fault == "byte":
        payload = bytes([payload[0] ^ 1]) + payload[1:]
    return _Control(payload, digest, capture.routes, tuple(model.positions), tuple(model.images), tuple(model.scales))


def control_bytes() -> bytes:
    return _control().payload


def _check_reference(reference, expected):
    try:
        if not isinstance(reference, Path) or reference.is_symlink():
            raise ValueError("invalid synthetic reference path")
        path = reference / "control.f32" if reference.is_dir() else reference
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid synthetic reference file")
        with path.open("rb") as source:
            if source.read(len(expected) + 1) != expected:
                raise ValueError("wrong synthetic reference bytes")
    except OSError as exc:
        raise ValueError("cannot read synthetic reference") from exc


def _detect(good, candidate):
    """Infer the failure from measured outputs, never from the injected fault ID."""
    if sha256(candidate.payload).digest() != candidate.digest:
        return "reference SHA-256 mismatch"
    a, b = (np.frombuffer(x.payload, dtype="<f4").reshape(len(good.routes), TinyModel.vocab_size)
            for x in (good, candidate))
    # A trace difference alone cannot prove sensitivity to a numerical error.
    noise = [stream.compare(*row) for row in zip(a, b, good.routes, candidate.routes, strict=True)]
    if not any(row.kl_native_fp32 > stream.ROUNDING_LIMIT for row in noise):
        return None
    if candidate.images != good.images:
        return "image span missing"
    if candidate.positions != good.positions:
        return "position ID changed"
    if candidate.scales != good.scales:
        return "scale changed the logit distribution"
    if any(row.route_changes for row in noise):
        return "selected expert changed"
    return None


def verify_faults(reference: Path | None = None) -> dict[str, str]:
    """Require a repeatable clean control and all five failures at the intended stage."""
    good = _control()
    if reference is not None:
        _check_reference(reference, good.payload)
    if _control() != good or _detect(good, good) is not None:
        raise ValueError("synthetic reference failed its repeatability or clean control")
    failures = {}
    for fault, expected in _REASONS.items():
        observed = _detect(good, _control(fault))
        if observed != expected:
            raise ValueError(f"{fault}: missed control or incorrect failure stage")
        failures[fault] = observed
    return failures

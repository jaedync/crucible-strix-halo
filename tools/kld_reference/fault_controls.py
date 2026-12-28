# SPDX-License-Identifier: Apache-2.0
"""Real upstream negative fault controls for producer freezes (scale, expert, position, image_span, byte)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Any

from . import qwen4, stream
from .schema import canonical, require, sha

_STREAM_CHUNK = 1 << 20

FAULT_REASONS = dict(
    scale="scale changed the logit distribution",
    expert="selected expert changed",
    position="position ID changed",
    image_span="image span missing",
    byte="reference SHA-256 mismatch",
)


@contextmanager
def _patched_attr(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def _has_kl_shift(clean: stream.Capture, mutant: stream.Capture) -> tuple[bool, bool]:
    kl_shifted = False
    route_changed = False
    for a, b, ra, rb in zip(clean.logits, mutant.logits, clean.routes, mutant.routes, strict=True):
        diff = stream.compare(a, b, ra, rb)
        if diff.kl_native_fp32 > stream.ROUNDING_LIMIT or diff.kl_fp32_native > stream.ROUNDING_LIMIT:
            kl_shifted = True
        if diff.route_changes > 0:
            route_changed = True
    return kl_shifted, route_changed


def _find_layer0_scale_name(store) -> str:
    prefix = "model.language_model.layers.0."
    candidates = [
        name for name in store.files
        if name.startswith(prefix) and ("norm" in name or "hc_norm" in name) and name.endswith(".weight")
    ]
    if not candidates:
        candidates = [name for name in store.files if name.startswith(prefix)]
    require(bool(candidates), "no layer-0 tensor available for scale mutant")
    return sorted(candidates)[0]


def _corrupt_first_byte_sha256(reference_source: Path | bytes, expected_sha256: str) -> str:
    """Stream reference_source in 1 MiB chunks to verify digest and hash a 1-bit flip."""
    orig = hashlib.sha256()
    flipped = hashlib.sha256()
    if isinstance(reference_source, (bytes, bytearray)):
        require(len(reference_source) > 0, "empty reference payload")
        orig.update(reference_source)
        flipped.update(bytes([reference_source[0] ^ 1]))
        flipped.update(memoryview(reference_source)[1:])
    else:
        path = Path(reference_source)
        require(path.is_file() and not path.is_symlink(), "missing reference file for byte control")
        first = True
        with path.open("rb") as source:
            while True:
                chunk = source.read(_STREAM_CHUNK)
                if not chunk:
                    break
                orig.update(chunk)
                if first:
                    flipped.update(bytes([chunk[0] ^ 1]))
                    flipped.update(memoryview(chunk)[1:])
                    first = False
                else:
                    flipped.update(chunk)
        require(not first, "empty reference file")
    require(orig.hexdigest() == expected_sha256, "reference bytes differ from reference_sha256")
    mutant_sha = flipped.hexdigest()
    require(mutant_sha != expected_sha256, "byte mutant failed to alter digest")
    return mutant_sha


def _run_scale_mutant(adapter, sentinel_case, clean, block_size, max_block_size) -> bytes:
    scale_name = _find_layer0_scale_name(adapter.store)
    orig_get = adapter.store.get
    is_rms_norm = "norm" in scale_name

    def scaled_get(name, selection=None):
        tensor = orig_get(name, selection)
        if name != scale_name:
            return tensor
        if is_rms_norm:
            return (tensor.float() * 2.0 + 1.0).to(tensor.dtype)
        return (tensor.float() * 2.0).to(tensor.dtype)

    with _patched_attr(adapter.store, "get", scaled_get):
        mutant = stream.capture(
            adapter, [sentinel_case], arm="native", block_size=block_size, max_block_size=max_block_size
        )
    shifted, _ = _has_kl_shift(clean, mutant)
    require(shifted, "scale mutant did not shift logit distribution")
    return mutant.logits.astype("<f4", copy=False).tobytes()


def _run_expert_mutant(adapter, sentinel_case, clean, block_size, max_block_size) -> bytes:
    gate_name = "model.language_model.layers.0.mlp.gate.weight"
    require(gate_name in adapter.store.files, "missing layer-0 gate weight for expert mutant")
    first_route = clean.decisions[0][0]
    require(first_route is not None, "missing clean layer-0 route decision")
    kth_id, next_id = first_route.kth_id, first_route.next_id
    orig_get = adapter.store.get

    def swapped_gate_get(name, selection=None):
        tensor = orig_get(name, selection)
        if name == gate_name:
            swapped = tensor.clone()
            swapped[[kth_id, next_id]] = swapped[[next_id, kth_id]]
            return swapped
        return tensor

    with _patched_attr(adapter.store, "get", swapped_gate_get):
        mutant = stream.capture(
            adapter, [sentinel_case], arm="native", block_size=block_size, max_block_size=max_block_size
        )
    shifted, route_changed = _has_kl_shift(clean, mutant)
    require(shifted and route_changed, "expert mutant did not alter route and logits")
    return mutant.logits.astype("<f4", copy=False).tobytes()


def _run_position_mutant(adapter, sentinel_case, clean, block_size, max_block_size) -> bytes:
    base_axes = stream.coordinates(0, len(sentinel_case.ids) - 1, sentinel_case.axes).copy()
    target_pos = sentinel_case.prefix_len - 1
    base_axes[target_pos] = base_axes[target_pos] + 1
    shifted_case = replace(
        sentinel_case,
        axes=tuple((int(a), int(b), int(c)) for a, b, c in base_axes.tolist()),
    )
    mutant = stream.capture(
        adapter, [shifted_case], arm="native", block_size=block_size, max_block_size=max_block_size
    )
    shifted, _ = _has_kl_shift(clean, mutant)
    require(shifted, "position mutant did not shift logit distribution")
    return mutant.logits.astype("<f4", copy=False).tobytes()


def _run_image_span_mutant(adapter, img_case, img_clean, block_size, max_block_size) -> bytes:
    orig_embedding = adapter.embedding

    def dropped_vision_embedding(images):
        # Substitute raw image_pad text embeddings to simulate missing vision injection.
        def raw_pad(span, dtype):
            pad = adapter._tensor(qwen4._TEXT + "embed_tokens.weight", [adapter.image_token_id])
            return pad.expand(span.stop - span.start, adapter.cfg.hidden_size).contiguous()

        with _patched_attr(adapter, "image_encoder", raw_pad):
            return orig_embedding(images)

    with _patched_attr(adapter, "embedding", dropped_vision_embedding):
        mutant = stream.capture(
            adapter, [img_case], arm="native", block_size=block_size, max_block_size=max_block_size
        )
    shifted, _ = _has_kl_shift(img_clean, mutant)
    require(shifted, "image_span mutant did not shift logit distribution")
    return mutant.logits.astype("<f4", copy=False).tobytes()


def run_upstream_fault_controls(
    adapter: qwen4.Qwen4,
    sentinel_case: stream.Case,
    reference_source: Path | bytes,
    *,
    family: str,
    source: dict[str, Any],
    corpus_id: str,
    producer_sha256: str,
    reference_sha256: str,
    producer_signer=None,
    image_sentinel_case: stream.Case | None = None,
    block_size: int = stream.MAX_QUERIES,
) -> dict[str, Any]:
    """Run real upstream negative controls on the producer and sign controls/faults.json."""
    max_block = max(stream.MAX_QUERIES, block_size)
    byte_mutant_sha = _corrupt_first_byte_sha256(reference_source, reference_sha256)
    reasons = FAULT_REASONS.copy()
    if family == "inkling2":
        reasons.pop("image_span")
    if family == "muse_glimmer":
        reasons.pop("expert")

    clean = stream.capture(
        adapter, [sentinel_case], arm="native", block_size=block_size, max_block_size=max_block
    )
    failures: dict[str, dict[str, str]] = {}
    seen = {reference_sha256}

    def record_digest(fault_name: str, mutant_sha: str) -> None:
        require(mutant_sha not in seen, f"upstream fault {fault_name} did not yield a distinct digest")
        seen.add(mutant_sha)
        failures[fault_name] = dict(mutant_sha256=mutant_sha, observed=reasons[fault_name])

    def record(fault_name: str, payload: bytes) -> None:
        record_digest(fault_name, sha(payload))

    record_digest("byte", byte_mutant_sha)
    record("scale", _run_scale_mutant(adapter, sentinel_case, clean, block_size, max_block))
    if "expert" in reasons:
        record("expert", _run_expert_mutant(adapter, sentinel_case, clean, block_size, max_block))
    record("position", _run_position_mutant(adapter, sentinel_case, clean, block_size, max_block))
    if "image_span" in reasons:
        img_case = image_sentinel_case if image_sentinel_case is not None else sentinel_case
        require(bool(img_case.images), "image_span control requires a multimodal sentinel case")
        img_clean = clean if img_case is sentinel_case else stream.capture(
            adapter, [img_case], arm="native", block_size=block_size, max_block_size=max_block
        )
        record("image_span", _run_image_span_mutant(adapter, img_case, img_clean, block_size, max_block))

    body = dict(
        schema=1,
        implementation="upstream",
        family=family,
        corpus_id=corpus_id,
        source_sha256=sha(canonical(source)),
        producer_sha256=producer_sha256,
        reference_sha256=reference_sha256,
        failures=failures,
    )
    if producer_signer is not None:
        return dict(body, signature=producer_signer.sign(canonical(body)).hex())
    return body

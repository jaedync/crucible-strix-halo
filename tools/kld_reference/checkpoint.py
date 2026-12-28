# SPDX-License-Identifier: Apache-2.0
"""Crash-safe, SHA-256 verified checkpoint store for resumable layer-outer streaming.

Uses ping-pong slots (`slot_0.f32` / `slot_1.f32`) with atomic fsync + rename so a
preemption or kill at any point leaves the last committed layer intact and verifiable.
Any identity, size, or SHA-256 mismatch fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .schema import bounded, canonical, digest, file_sha, keys as require_keys, parse, require, sha

SCHEMA = 1
DEFAULT_HOST_LIMIT_BYTES = 48 * 1024**3  # Blueprint process MemoryMax=48G
DEFAULT_RESIDENT_BYTES = 256 * 1024**2
_STATE_FILE = "state.json"
_LOGITS_FILE = "logits.f32"
_INIT_JOURNAL = ".init_commit.tmp"
_ROUTES_LIMIT = 64 * 1024**2
_LOGITS_CHUNK_ROWS = 16


@dataclass(frozen=True)
class SpoolBudget:
    """Measured residual spool, layer working-set, and host-memory budget."""

    total_tokens: int
    max_sequence_tokens: int
    width: int
    single_spool_bytes: int
    double_buffer_bytes: int
    resident_limit_bytes: int
    requires_disk_spool: bool
    peak_layer_bytes: int
    recommended_block_size: int
    host_limit_bytes: int
    fits_host_limit: bool

    def to_dict(self) -> dict[str, Any]:
        return dict(
            total_tokens=self.total_tokens,
            max_sequence_tokens=self.max_sequence_tokens,
            width=self.width,
            single_spool_bytes=self.single_spool_bytes,
            double_buffer_bytes=self.double_buffer_bytes,
            resident_limit_bytes=self.resident_limit_bytes,
            requires_disk_spool=self.requires_disk_spool,
            peak_layer_bytes=self.peak_layer_bytes,
            recommended_block_size=self.recommended_block_size,
            host_limit_bytes=self.host_limit_bytes,
            fits_host_limit=self.fits_host_limit,
        )


def estimate_spool_budget(
    cases,
    width: int,
    *,
    peak_layer_bytes: int = 0,
    host_limit_bytes: int = DEFAULT_HOST_LIMIT_BYTES,
    resident_limit_bytes: int | None = None,
    max_block_size: int = 1024,
) -> SpoolBudget:
    """Derive spool mode, double-buffer disk reserve, and query tile from measured layer size."""
    cases = tuple(cases)
    require(bool(cases), "empty case queue")
    require(type(width) is int and width >= 1, "invalid residual width")
    require(type(peak_layer_bytes) is int and peak_layer_bytes >= 0, "invalid layer byte size")
    require(type(host_limit_bytes) is int and host_limit_bytes >= 1, "invalid host memory limit")
    require(type(max_block_size) is int and max_block_size >= 1, "invalid max block size")

    seq_lengths = [len(c.ids) - 1 for c in cases]
    total_tokens = sum(seq_lengths)
    max_seq = max(seq_lengths)
    row_bytes = width * np.dtype(np.float32).itemsize
    single = total_tokens * row_bytes
    double = 2 * single

    # Keep resident spool within headroom left after the heaviest layer.
    headroom = max(0, host_limit_bytes - peak_layer_bytes)
    if resident_limit_bytes is None:
        resident_limit_bytes = min(DEFAULT_RESIDENT_BYTES, headroom // 4) if headroom else 0
    else:
        require(type(resident_limit_bytes) is int and resident_limit_bytes >= 0, "invalid resident limit")

    requires_disk = double > resident_limit_bytes
    tile_budget = max(row_bytes, min(64 * 1024**2, headroom // 16 if headroom else row_bytes))
    recommended_block = max(1, min(max_block_size, tile_budget // row_bytes))
    working_set = peak_layer_bytes + (0 if requires_disk else double) + max_seq * row_bytes
    return SpoolBudget(
        total_tokens=total_tokens,
        max_sequence_tokens=max_seq,
        width=width,
        single_spool_bytes=single,
        double_buffer_bytes=double,
        resident_limit_bytes=resident_limit_bytes,
        requires_disk_spool=requires_disk,
        peak_layer_bytes=peak_layer_bytes,
        recommended_block_size=recommended_block,
        host_limit_bytes=host_limit_bytes,
        fits_host_limit=working_set <= host_limit_bytes,
    )


def _fsync_dir(folder: Path) -> None:
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _safe_child(root: Path, name: str) -> Path:
    require(
        isinstance(name, str) and name not in ("", ".", "..") and Path(name).name == name and "/" not in name,
        "invalid checkpoint file name",
    )
    path = root / name
    require(not path.is_symlink(), "symlink inside checkpoint directory")
    resolved = path.resolve(strict=False)
    require(resolved.is_relative_to(root), "checkpoint file escapes directory")
    return path


def _atomic_write_bytes(root: Path, name: str, data: bytes) -> str:
    target = _safe_child(root, name)
    temp = _safe_child(root, f".{name}.tmp")
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, target)
    _fsync_dir(root)
    return sha(data)


class HashingWriter:
    """Buffered binary writer that tracks exact byte count and SHA-256 on the fly."""

    def __init__(self, path: Path):
        self._path = path
        self._file = path.open("wb")
        self._hash = hashlib.sha256()
        self.written = 0

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        count = self._file.write(view)
        if count != len(view):
            raise OSError("short checkpoint write")
        self._hash.update(view)
        self.written += count
        return count

    def finish(self) -> str:
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        return self._hash.hexdigest()

    def abort(self) -> None:
        if not self._file.closed:
            self._file.close()
        if self._path.exists() and not self._path.is_symlink():
            self._path.unlink()


def serialize_routes(routes) -> bytes:
    encoded = []
    for row in routes:
        items = []
        for entry in row:
            if entry is None:
                items.append(None)
            else:
                items.append(
                    dict(
                        experts=list(entry.experts),
                        kth_id=entry.kth_id,
                        next_id=entry.next_id,
                        gap=entry.gap,
                        visit=entry.visit,
                    )
                )
        encoded.append(items)
    return canonical(encoded)


def deserialize_routes(raw: bytes, route_cls, row_count: int, visits_done: int) -> list[list[Any]]:
    data = parse(raw, strict=True)
    require(isinstance(data, list) and len(data) == row_count, "corrupt checkpoint route count")
    out: list[list[Any]] = []
    for row in data:
        require(isinstance(row, list) and len(row) == visits_done, "corrupt checkpoint visit route count")
        parsed_row = []
        for visit_idx, item in enumerate(row):
            if item is None:
                parsed_row.append(None)
                continue
            require_keys(item, ("experts", "kth_id", "next_id", "gap", "visit"))
            experts = item["experts"]
            require(
                isinstance(experts, list)
                and bool(experts)
                and all(type(i) is int and i >= 0 for i in experts),
                "corrupt checkpoint route experts",
            )
            require(
                type(item["kth_id"]) is int
                and type(item["next_id"]) is int
                and type(item["visit"]) is int
                and item["visit"] == visit_idx
                and type(item["gap"]) in (float, int)
                and np.isfinite(item["gap"])
                and item["gap"] >= 0,
                "corrupt checkpoint route record",
            )
            parsed_row.append(
                route_cls(
                    tuple(experts),
                    item["kth_id"],
                    item["next_id"],
                    float(item["gap"]),
                    item["visit"],
                )
            )
        out.append(parsed_row)
    return out


def case_digest(cases, position_digest_fn) -> str:
    records = []
    for case in cases:
        packed = struct.pack(f"<{len(case.ids)}I", *case.ids)
        images = [
            [im.start, im.stop, sha(im.pixels)]
            for im in case.images
        ]
        records.append(
            dict(
                case_id=case.case_id,
                prefix_len=case.prefix_len,
                ids_len=len(case.ids),
                ids_sha256=sha(packed),
                images=images,
                axes_sha256=position_digest_fn(len(case.ids) - 1, case.axes),
            )
        )
    return sha(canonical(records))


def run_identity(
    *,
    arm: str,
    width: int,
    vocab_size: int,
    visits: tuple[int, ...],
    full_sequence: bool,
    block_size: int,
    cases,
    keys,
    position_digest_fn,
    model_fingerprint: str | None = None,
) -> tuple[dict[str, Any], str]:
    total_tokens = sum(len(c.ids) - 1 for c in cases)
    payload_bytes = total_tokens * width * np.dtype(np.float32).itemsize
    keys_payload = [[k.case_id, k.visible, k.label, k.position_map_sha256] for k in keys]
    identity = dict(
        schema=SCHEMA,
        arm=arm,
        width=width,
        vocab_size=vocab_size,
        visits=list(visits),
        full_sequence=bool(full_sequence),
        block_size=block_size,
        model_fingerprint=model_fingerprint,
        cases_sha256=case_digest(cases, position_digest_fn),
        keys_sha256=sha(canonical(keys_payload)),
        total_tokens=total_tokens,
        payload_bytes=payload_bytes,
    )
    return identity, sha(canonical(identity))


class LayerCheckpoint:
    """Manage ping-pong residual checkpoints and strict SHA-256 resume verification."""

    def __init__(self, directory: Path, identity: dict[str, Any], identity_sha256: str, row_count: int):
        path = Path(directory)
        require(not path.is_symlink(), "checkpoint directory must not be a symlink")
        if path.exists():
            require(path.is_dir(), "checkpoint path must be a directory")
        else:
            path.mkdir(mode=0o700, parents=True)
        self.root = path.resolve(strict=True)
        self.identity = identity
        self.identity_sha256 = identity_sha256
        self.row_count = row_count
        self.payload_bytes = identity["payload_bytes"]
        self.total_visits = len(identity["visits"])
        self.logits_bytes = row_count * identity["vocab_size"] * np.dtype(np.float32).itemsize

    def _cleanup_temps(self) -> None:
        for item in self.root.iterdir():
            if item.name.startswith(".") and item.name.endswith(".tmp") and not item.is_symlink() and item.is_file():
                item.unlink()

    def _cleanup_incomplete_init(self) -> None:
        journal = _safe_child(self.root, _INIT_JOURNAL)
        if not journal.exists():
            return
        allowed = {"slot_0.f32", "routes_0.json"}
        for item in list(self.root.iterdir()):
            if item.name.startswith(".") and item.name.endswith(".tmp") and not item.is_symlink() and item.is_file():
                item.unlink()
            elif item.name in allowed and not item.is_symlink() and item.is_file():
                item.unlink()
        _fsync_dir(self.root)

    def _verify_file(self, name: str, expected_sha: str, expected_size: int | None = None) -> Path:
        path = _safe_child(self.root, name)
        require(path.is_file(), f"missing checkpoint file {name}")
        size = path.stat().st_size
        if expected_size is not None:
            require(size == expected_size, f"checkpoint file size mismatch for {name}")
        actual = file_sha(path)
        require(actual == digest(expected_sha), f"checkpoint digest mismatch for {name}")
        return path

    def load(self, route_cls) -> dict[str, Any] | None:
        """Load and verify an existing checkpoint, or return None for a fresh directory."""
        state_path = _safe_child(self.root, _STATE_FILE)
        if not state_path.exists():
            self._cleanup_incomplete_init()
            self._cleanup_temps()
            leftovers = [p.name for p in self.root.iterdir()]
            require(not leftovers, "unindexed files in checkpoint directory without state.json")
            return None
        self._cleanup_temps()
        require(state_path.is_file(), "invalid checkpoint state file")
        raw = bounded(state_path)
        state = parse(raw, strict=True)
        require_keys(
            state,
            (
                "schema",
                "identity_sha256",
                "identity",
                "stage",
                "completed_visits",
                "slot",
                "hidden_file",
                "hidden_sha256",
                "routes_file",
                "routes_sha256",
                "logits_file",
                "logits_sha256",
            ),
        )
        require(type(state["schema"]) is int and state["schema"] == SCHEMA, "unsupported checkpoint schema")
        require(
            state["identity_sha256"] == self.identity_sha256
            and canonical(state["identity"]) == canonical(self.identity),
            "checkpoint identity mismatch",
        )
        stage = state["stage"]
        done = state["completed_visits"]
        slot = state["slot"]
        require(stage in ("layer", "done"), "invalid checkpoint stage")
        require(type(done) is int and 0 <= done <= self.total_visits, "invalid checkpoint visit counter")
        require(type(slot) is int and slot in (0, 1), "invalid checkpoint slot")
        require(state["routes_file"] == f"routes_{slot}.json", "checkpoint routes slot mismatch")
        if stage == "done":
            require(
                state["logits_file"] == _LOGITS_FILE and state["hidden_file"] is None
                and state["hidden_sha256"] is None and state["logits_sha256"] is not None,
                "inconsistent checkpoint completion",
            )
        else:
            require(
                state["hidden_file"] == f"slot_{slot}.f32" and state["hidden_sha256"] is not None
                and state["logits_file"] is None and state["logits_sha256"] is None,
                "inconsistent checkpoint layer state",
            )

        routes_path = self._verify_file(state["routes_file"], state["routes_sha256"])
        routes = deserialize_routes(bounded(routes_path, _ROUTES_LIMIT), route_cls, self.row_count, done)

        if stage == "done":
            require(done == self.total_visits, "completed checkpoint missing visits")
            logits_path = self._verify_file(state["logits_file"], state["logits_sha256"], self.logits_bytes)
            logits = np.fromfile(logits_path, dtype="<f4").reshape(
                self.row_count, self.identity["vocab_size"]
            )
            for start in range(0, len(logits), _LOGITS_CHUNK_ROWS):
                require(bool(np.isfinite(logits[start : start + _LOGITS_CHUNK_ROWS]).all()),
                        "nonfinite logits in checkpoint")
            return dict(stage="done", completed_visits=done, slot=slot, routes=routes, logits=logits)

        hidden_path = self._verify_file(state["hidden_file"], state["hidden_sha256"], self.payload_bytes)
        # Clean up any stale unreferenced opposite slot from an interrupted write.
        other = f"slot_{1 - slot}.f32"
        other_routes = f"routes_{1 - slot}.json"
        for stale in (other, other_routes):
            stale_path = _safe_child(self.root, stale)
            if stale_path.exists() and stale_path.is_file():
                stale_path.unlink()
        return dict(stage="layer", completed_visits=done, slot=slot, hidden_path=hidden_path, routes=routes)

    def stage_writer(self, slot: int) -> tuple[Path, Path, HashingWriter]:
        target = _safe_child(self.root, f"slot_{slot}.f32")
        temp = _safe_child(self.root, f".slot_{slot}.f32.tmp")
        return temp, target, HashingWriter(temp)

    def commit_layer(
        self,
        *,
        completed_visits: int,
        slot: int,
        temp_path: Path,
        target_path: Path,
        hidden_sha256: str,
        written_bytes: int,
        routes,
    ) -> Path:
        require(written_bytes == self.payload_bytes, "checkpoint hidden payload byte count differs")
        initial_commit = completed_visits == 0 and not _safe_child(self.root, _STATE_FILE).exists()
        journal = _safe_child(self.root, _INIT_JOURNAL)
        if initial_commit:
            _atomic_write_bytes(self.root, _INIT_JOURNAL, b"1")
        os.replace(temp_path, target_path)
        _fsync_dir(self.root)
        routes_name = f"routes_{slot}.json"
        routes_sha = _atomic_write_bytes(self.root, routes_name, serialize_routes(routes))
        state = dict(
            schema=SCHEMA,
            identity_sha256=self.identity_sha256,
            identity=self.identity,
            stage="layer",
            completed_visits=completed_visits,
            slot=slot,
            hidden_file=target_path.name,
            hidden_sha256=hidden_sha256,
            routes_file=routes_name,
            routes_sha256=routes_sha,
            logits_file=None,
            logits_sha256=None,
        )
        _atomic_write_bytes(self.root, _STATE_FILE, canonical(state))
        if initial_commit and journal.exists() and not journal.is_symlink():
            journal.unlink()
            _fsync_dir(self.root)
        # Remove the previous slot only after state.json durably references the new slot.
        old_slot = 1 - slot
        for stale in (f"slot_{old_slot}.f32", f"routes_{old_slot}.json"):
            stale_path = _safe_child(self.root, stale)
            if stale_path.exists() and stale_path.is_file():
                stale_path.unlink()
        return target_path

    def commit_done(self, *, slot: int, routes, logits: np.ndarray) -> None:
        target = _safe_child(self.root, _LOGITS_FILE)
        temp = _safe_child(self.root, f".{_LOGITS_FILE}.tmp")
        writer = HashingWriter(temp)
        try:
            for start in range(0, len(logits), _LOGITS_CHUNK_ROWS):
                chunk = np.ascontiguousarray(logits[start : start + _LOGITS_CHUNK_ROWS], dtype="<f4")
                writer.write(chunk)
            logits_sha = writer.finish()
        except BaseException:
            writer.abort()
            raise
        require(writer.written == self.logits_bytes, "checkpoint logits byte count differs")
        os.replace(temp, target)
        _fsync_dir(self.root)
        routes_name = f"routes_{slot}.json"
        routes_sha = _atomic_write_bytes(self.root, routes_name, serialize_routes(routes))
        state = dict(
            schema=SCHEMA,
            identity_sha256=self.identity_sha256,
            identity=self.identity,
            stage="done",
            completed_visits=self.total_visits,
            slot=slot,
            hidden_file=None,
            hidden_sha256=None,
            routes_file=routes_name,
            routes_sha256=routes_sha,
            logits_file=_LOGITS_FILE,
            logits_sha256=logits_sha,
        )
        _atomic_write_bytes(self.root, _STATE_FILE, canonical(state))
        for old in ("slot_0.f32", "slot_1.f32", f"routes_{1 - slot}.json"):
            old_path = _safe_child(self.root, old)
            if old_path.exists() and old_path.is_file():
                old_path.unlink()

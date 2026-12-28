# SPDX-License-Identifier: Apache-2.0
"""Crash-safe, SHA-256 verified checkpoint store for resumable layer-outer streaming.

Uses ping-pong slots (`slot_0.f32` / `slot_1.f32`) with atomic fsync + rename so a
preemption or kill at any point leaves the last committed layer intact and verifiable.
Any identity, size, or SHA-256 mismatch fails closed.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path
import secrets
import stat
import struct
from typing import Any

import numpy as np

from .schema import MIB, canonical, digest, keys as require_keys, parse, require, sha

SCHEMA = 1
DEFAULT_HOST_LIMIT_BYTES = 48 * 1024**3  # Blueprint process MemoryMax=48G
DEFAULT_RESIDENT_BYTES = 256 * 1024**2
_STATE_FILE = "state.json"
_LOGITS_FILE = "logits.f32"
_INIT_JOURNAL = ".init_commit.tmp"
_ROUTES_LIMIT = 64 * 1024**2
_LOGITS_CHUNK_ROWS = 16
_OPEN_RO_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0)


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


def _open_private_dir(folder: Path, *, expected_id: tuple[int, int] | None = None) -> int:
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError("checkpoint directory must not be a symlink") from exc
        raise ValueError("checkpoint path must be a directory") from exc
    try:
        st = os.fstat(fd)
        require(stat.S_ISDIR(st.st_mode), "checkpoint path must be a directory")
        require(st.st_uid == os.geteuid(), "checkpoint directory must be owned by current user")
        require((st.st_mode & 0o077) == 0, "checkpoint directory must be private (mode 0700)")
        if expected_id is not None:
            require((st.st_dev, st.st_ino) == expected_id, "checkpoint directory changed")
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def _private_dir_fd(folder: Path, *, expected_id: tuple[int, int] | None = None):
    fd = _open_private_dir(folder, expected_id=expected_id)
    try:
        yield fd
    finally:
        os.close(fd)


def _fsync_dir(folder: Path) -> None:
    with _private_dir_fd(folder) as fd:
        os.fsync(fd)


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


def _open_unique_temp(dir_fd: int, prefix: str) -> tuple[str, int]:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    for _ in range(16):
        temp_name = f".{prefix}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(temp_name, flags, 0o600, dir_fd=dir_fd)
            return temp_name, fd
        except FileExistsError:
            continue
    raise OSError("could not allocate unique checkpoint temp file")


def _atomic_write_bytes(
    root: Path,
    name: str,
    data: bytes,
    *,
    expected_id: tuple[int, int] | None = None,
) -> str:
    _safe_child(root, name)
    with _private_dir_fd(root, expected_id=expected_id) as dir_fd:
        temp_name, fd = _open_unique_temp(dir_fd, name)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                count = os.write(fd, view[written:])
                if count <= 0:
                    raise OSError("short checkpoint write")
                written += count
            os.fsync(fd)
            os.close(fd)
            fd = -1
            try:
                existing = os.lstat(name, dir_fd=dir_fd)
            except FileNotFoundError:
                existing = None
            if existing is not None:
                require(not stat.S_ISLNK(existing.st_mode), "symlink inside checkpoint directory")
                require(stat.S_ISREG(existing.st_mode), "invalid checkpoint target file")
            os.replace(temp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            os.fsync(dir_fd)
        except BaseException:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temp_name, dir_fd=dir_fd)
            except FileNotFoundError:
                temp_name = ""
            raise
    return sha(data)


_DEFAULT_ATOMIC_WRITE_BYTES = _atomic_write_bytes


class HashingWriter:
    """Buffered binary writer that tracks exact byte count and SHA-256 on the fly."""

    def __init__(self, path: Path, *, fd: int | None = None):
        self._path = path
        if fd is None:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(path, flags, 0o600)
        try:
            self._file = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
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
        if os.path.lexists(self._path) and not self._path.is_symlink():
            self._path.unlink()


class _PinnedHiddenPath(type(Path())):
    """Verified checkpoint Path that opens via pinned dir_fd with full stat verification."""

    _expected_stat: tuple[int, int, int, int, int] | None = None
    _dir_identity: tuple[int, int] | None = None

    @classmethod
    def pin(
        cls,
        path: Path,
        expected_stat: tuple[int, int, int, int, int],
        dir_identity: tuple[int, int],
    ) -> _PinnedHiddenPath:
        obj = cls(path)
        obj._expected_stat = expected_stat
        obj._dir_identity = dir_identity
        return obj

    def open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        if mode != "rb" or self._expected_stat is None:
            return super().open(mode, buffering, encoding, errors, newline)
        with _private_dir_fd(self.parent, expected_id=self._dir_identity) as dir_fd:
            try:
                fd = os.open(self.name, _OPEN_RO_FLAGS, dir_fd=dir_fd)
            except OSError as exc:
                raise ValueError(f"cannot open verified checkpoint file {self.name}") from exc
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode), f"invalid checkpoint file {self.name}")
            actual_stat = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
            require(
                actual_stat == self._expected_stat,
                f"checkpoint file changed after verification: {self.name}",
            )
            return os.fdopen(fd, "rb", buffering)
        except BaseException:
            os.close(fd)
            raise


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
        if not os.path.lexists(path):
            path.mkdir(mode=0o700, parents=True)
        with _private_dir_fd(path) as dir_fd:
            st = os.fstat(dir_fd)
            self._dir_identity = (st.st_dev, st.st_ino)
        self.root = path.resolve(strict=True)
        self.identity = identity
        self.identity_sha256 = identity_sha256
        self.row_count = row_count
        self.payload_bytes = identity["payload_bytes"]
        self.total_visits = len(identity["visits"])
        self.logits_bytes = row_count * identity["vocab_size"] * np.dtype(np.float32).itemsize

    def _unlink_regular_in_dir(self, dir_fd: int, name: str) -> None:
        _safe_child(self.root, name)
        try:
            st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            return
        if not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode):
            os.unlink(name, dir_fd=dir_fd)

    def _cleanup_temps_in_dir(self, dir_fd: int) -> None:
        for name in os.listdir(dir_fd):
            if name.startswith(".") and name.endswith(".tmp"):
                try:
                    st = os.lstat(name, dir_fd=dir_fd)
                except FileNotFoundError:
                    continue
                if not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode):
                    os.unlink(name, dir_fd=dir_fd)

    def _cleanup_incomplete_init_in_dir(self, dir_fd: int) -> None:
        try:
            journal_st = os.lstat(_INIT_JOURNAL, dir_fd=dir_fd)
        except FileNotFoundError:
            return
        require(not stat.S_ISLNK(journal_st.st_mode), "symlink inside checkpoint directory")
        allowed = {"slot_0.f32", "routes_0.json"}
        for name in list(os.listdir(dir_fd)):
            if (name.startswith(".") and name.endswith(".tmp")) or name in allowed:
                try:
                    st = os.lstat(name, dir_fd=dir_fd)
                except FileNotFoundError:
                    continue
                if not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode):
                    os.unlink(name, dir_fd=dir_fd)
        os.fsync(dir_fd)

    def _write_atomic(self, name: str, data: bytes) -> str:
        if _atomic_write_bytes is _DEFAULT_ATOMIC_WRITE_BYTES:
            return _atomic_write_bytes(self.root, name, data, expected_id=self._dir_identity)
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            os.fstat(dir_fd)
        return _atomic_write_bytes(self.root, name, data)

    def _open_verified_fd(self, dir_fd: int, name: str) -> int:
        _safe_child(self.root, name)
        try:
            return os.open(name, _OPEN_RO_FLAGS, dir_fd=dir_fd)
        except FileNotFoundError as exc:
            raise ValueError(f"missing checkpoint file {name}") from exc
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError("symlink inside checkpoint directory") from exc
            raise ValueError(f"invalid checkpoint file {name}") from exc

    def _read_bounded_fd(self, fd: int, limit: int, label: str) -> bytes:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_size <= limit, f"invalid or oversized {label}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(1 << 20, limit - total + 1))
            if not chunk:
                break
            total += len(chunk)
            require(total <= limit, f"oversized {label}")
            chunks.append(chunk)
        return b"".join(chunks)

    def _read_verified_bytes(
        self,
        dir_fd: int,
        name: str,
        expected_sha: str,
        *,
        expected_size: int | None = None,
        limit: int | None = None,
    ) -> bytes:
        expected_hex = digest(expected_sha)
        fd = self._open_verified_fd(dir_fd, name)
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode), f"missing checkpoint file {name}")
            if expected_size is not None:
                require(st.st_size == expected_size, f"checkpoint file size mismatch for {name}")
            max_bytes = expected_size if expected_size is not None else limit
            require(max_bytes is not None, f"missing read bound for {name}")
            raw = self._read_bounded_fd(fd, max_bytes, f"checkpoint file {name}")
            if expected_size is not None:
                require(len(raw) == expected_size, f"checkpoint file size mismatch for {name}")
            require(sha(raw) == expected_hex, f"checkpoint digest mismatch for {name}")
            return raw
        finally:
            os.close(fd)

    def _read_verified_logits(self, dir_fd: int, name: str, expected_sha: str) -> np.ndarray:
        expected_hex = digest(expected_sha)
        fd = self._open_verified_fd(dir_fd, name)
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode), f"missing checkpoint file {name}")
            require(st.st_size == self.logits_bytes, f"checkpoint file size mismatch for {name}")
            buf = np.empty(self.logits_bytes, dtype=np.uint8)
            view = memoryview(buf)
            h = hashlib.sha256()
            pos = 0
            while pos < self.logits_bytes:
                chunk = os.read(fd, min(1 << 20, self.logits_bytes - pos))
                if not chunk:
                    break
                end = pos + len(chunk)
                view[pos:end] = chunk
                h.update(chunk)
                pos = end
            require(pos == self.logits_bytes and not os.read(fd, 1), f"checkpoint file size mismatch for {name}")
            require(h.hexdigest() == expected_hex, f"checkpoint digest mismatch for {name}")
            return buf.view("<f4").reshape(self.row_count, self.identity["vocab_size"])
        finally:
            os.close(fd)

    def _verify_hidden_file(self, dir_fd: int, name: str, expected_sha: str) -> _PinnedHiddenPath:
        expected_hex = digest(expected_sha)
        fd = self._open_verified_fd(dir_fd, name)
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode), f"missing checkpoint file {name}")
            require(st.st_size == self.payload_bytes, f"checkpoint file size mismatch for {name}")
            h = hashlib.sha256()
            total = 0
            while True:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                require(total <= self.payload_bytes, f"checkpoint file size mismatch for {name}")
                h.update(chunk)
            require(total == self.payload_bytes, f"checkpoint file size mismatch for {name}")
            require(h.hexdigest() == expected_hex, f"checkpoint digest mismatch for {name}")
            pinned_stat = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
            return _PinnedHiddenPath.pin(self.root / name, pinned_stat, self._dir_identity)
        finally:
            os.close(fd)

    def load(self, route_cls) -> dict[str, Any] | None:
        """Load and verify an existing checkpoint, or return None for a fresh directory."""
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            try:
                state_fd = os.open(_STATE_FILE, _OPEN_RO_FLAGS, dir_fd=dir_fd)
            except FileNotFoundError:
                self._cleanup_incomplete_init_in_dir(dir_fd)
                self._cleanup_temps_in_dir(dir_fd)
                leftovers = os.listdir(dir_fd)
                require(not leftovers, "unindexed files in checkpoint directory without state.json")
                return None
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError("symlink inside checkpoint directory") from exc
                raise ValueError("invalid checkpoint state file") from exc

            try:
                raw = self._read_bounded_fd(state_fd, MIB, "checkpoint state file")
            finally:
                os.close(state_fd)

            self._cleanup_temps_in_dir(dir_fd)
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

            routes_raw = self._read_verified_bytes(
                dir_fd, state["routes_file"], state["routes_sha256"], limit=_ROUTES_LIMIT
            )
            routes = deserialize_routes(routes_raw, route_cls, self.row_count, done)

            if stage == "done":
                require(done == self.total_visits, "completed checkpoint missing visits")
                logits = self._read_verified_logits(dir_fd, state["logits_file"], state["logits_sha256"])
                for start in range(0, len(logits), _LOGITS_CHUNK_ROWS):
                    require(
                        bool(np.isfinite(logits[start : start + _LOGITS_CHUNK_ROWS]).all()),
                        "nonfinite logits in checkpoint",
                    )
                return dict(stage="done", completed_visits=done, slot=slot, routes=routes, logits=logits)

            hidden_path = self._verify_hidden_file(dir_fd, state["hidden_file"], state["hidden_sha256"])
            # Clean up any stale unreferenced opposite slot from an interrupted write.
            other = f"slot_{1 - slot}.f32"
            other_routes = f"routes_{1 - slot}.json"
            for stale in (other, other_routes):
                self._unlink_regular_in_dir(dir_fd, stale)
            return dict(stage="layer", completed_visits=done, slot=slot, hidden_path=hidden_path, routes=routes)

    def stage_writer(self, slot: int) -> tuple[Path, Path, HashingWriter]:
        require(type(slot) is int and slot in (0, 1), "invalid checkpoint slot")
        target = _safe_child(self.root, f"slot_{slot}.f32")
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            temp_name, fd = _open_unique_temp(dir_fd, f"slot_{slot}.f32")
        temp = self.root / temp_name
        return temp, target, HashingWriter(temp, fd=fd)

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
        require(
            temp_path.parent == self.root and target_path.parent == self.root,
            "checkpoint file escapes directory",
        )
        _safe_child(self.root, temp_path.name)
        _safe_child(self.root, target_path.name)
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            try:
                os.lstat(_STATE_FILE, dir_fd=dir_fd)
                state_exists = True
            except FileNotFoundError:
                state_exists = False
        initial_commit = completed_visits == 0 and not state_exists
        if initial_commit:
            self._write_atomic(_INIT_JOURNAL, b"1")
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            os.replace(temp_path.name, target_path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            os.fsync(dir_fd)
        routes_name = f"routes_{slot}.json"
        routes_sha = self._write_atomic(routes_name, serialize_routes(routes))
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
        self._write_atomic(_STATE_FILE, canonical(state))
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            if initial_commit:
                self._unlink_regular_in_dir(dir_fd, _INIT_JOURNAL)
                os.fsync(dir_fd)
            # Remove the previous slot only after state.json durably references the new slot.
            old_slot = 1 - slot
            for stale in (f"slot_{old_slot}.f32", f"routes_{old_slot}.json"):
                self._unlink_regular_in_dir(dir_fd, stale)
        return target_path

    def commit_done(self, *, slot: int, routes, logits: np.ndarray) -> None:
        require(type(slot) is int and slot in (0, 1), "invalid checkpoint slot")
        _safe_child(self.root, _LOGITS_FILE)
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            temp_name, fd = _open_unique_temp(dir_fd, _LOGITS_FILE)
        temp = self.root / temp_name
        writer = HashingWriter(temp, fd=fd)
        try:
            for start in range(0, len(logits), _LOGITS_CHUNK_ROWS):
                chunk = np.ascontiguousarray(logits[start : start + _LOGITS_CHUNK_ROWS], dtype="<f4")
                writer.write(chunk)
            logits_sha = writer.finish()
            require(writer.written == self.logits_bytes, "checkpoint logits byte count differs")
            with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
                os.replace(temp_name, _LOGITS_FILE, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                os.fsync(dir_fd)
        except BaseException:
            writer.abort()
            raise
        routes_name = f"routes_{slot}.json"
        routes_sha = self._write_atomic(routes_name, serialize_routes(routes))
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
        self._write_atomic(_STATE_FILE, canonical(state))
        with _private_dir_fd(self.root, expected_id=self._dir_identity) as dir_fd:
            for old in ("slot_0.f32", "slot_1.f32", f"routes_{1 - slot}.json"):
                self._unlink_regular_in_dir(dir_fd, old)

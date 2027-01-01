"""TSV2 little-endian segment and commit-index contract.

00000000.tsv2, 00000001.tsv2, ... contain back-to-back aligned records.
Each starts with <4s4sQ9I8sI (64 bytes):
  0 'TSV2', 4 'PUB1', 8 total bytes including padding (u64),
 16 token count, 20 first supervised token, 24 start=max(0,first-window),
 28 window, 32 L, 36 B, 40 H, 44 N=token count-start, 48 C,
 52 eight zero bytes, 60 CRC32C of entire record with this field zeroed.
At byte 64: row-major [layers,1,streams,N,channels] little-endian BF16,
then a single DCT3 spool (64+5*token_count bytes), then zeroes to align
on 64 bytes. Golden vector (DCT3 example, taps 1.0 and 2.0, window 2):
5453563250554231c00000000000000002000000010000000000000002000000
01000000010000000100000002000000010000000000000000000000e2fdad62
803f004044435433505542310000000000000000000000000000000004000000
00000000010000000100000067abdd721024f0ff34fb5c825de7ca4a00000000
0000000001000000020000000001000000000000000000000000000000000000
0000000000000000000000000000000000000000000000000000000000000000
index.tsi2: 'TSI2PUB1', repeated <IQQI (file number, offset, record size,
record CRC32C), then u32 CRC32C over all preceding index bytes. Publish
by fsync + rename after syncing data. Only indexed bytes are committed.
Golden index for one record:
5453493250554231000000000000000000000000c000000000000000e2fdad624ab7c077
"""
import errno
import fcntl
import hashlib
import os
import struct
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import dct
from .files import atomic, directory, exact, regular, reject_canary, sync_folder

CAP = 4 << 30
MAX_INDEX = 64 << 20
HEADER = struct.Struct("<4s4sQ9I8sI")
ROW = struct.Struct("<IQQI")
INDEX = b"TSI2PUB1"
CRC = struct.Struct("<I")
DEPTH = 4


def _crc_backend():
    try:
        from google_crc32c import extend
    except ImportError:
        try:
            from crc32c import crc32c as update
        except ImportError:
            return None
        # crc32c takes the running checksum second; google_crc32c takes it first.
        return lambda crc, data: update(data, crc)
    return extend


_accelerated = _crc_backend()


def _entry(value):
    # Reflected Castagnoli 0x1EDC6F41, not the IEEE polynomial in zlib.
    for _ in range(8):
        value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
    return value


_TABLE = tuple(map(_entry, range(256)))


def crc32c(data, crc=0):
    if _accelerated is not None and isinstance(data, bytes):
        return _accelerated(crc, data)
    crc ^= 0xFFFFFFFF
    for byte in data:
        crc = _TABLE[(crc ^ byte) & 255] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


@dataclass(frozen=True)
class Entry:
    number: int
    offset: int
    size: int
    crc: int


@dataclass(frozen=True, repr=False)
class Frame:
    trace: dct.Trace
    taps: np.ndarray
    start: int
    window: int


def _align(size):
    return (size + 63) & ~63


def _layout(seq, first, start, window, layers, batch, streams, length, channels):
    if not (0 <= first < seq <= dct.MAX_TOKENS and 1 <= window <= dct.MAX_TOKENS
            and start == max(0, first - window) and length == seq - start and batch == 1
            and min(layers, streams, channels) > 0):
        raise ValueError("Invalid TSV2 span or geometry")
    taps_size = layers * streams * length * channels * 2
    dct_size = len(dct.MAGIC) + dct.HEADER.size + 5 * seq
    size = _align(HEADER.size + taps_size + dct_size)
    if size > CAP:
        raise ValueError("TSV2 record exceeds 4 GiB")
    return taps_size, dct_size, size


def _parts(trace, taps, window, cap):
    trace.require_public()
    if taps.dtype != np.dtype('<u2') or taps.ndim != 5:
        raise ValueError("Expected LBHNC BF16 bits as little-endian uint16")
    if not trace.has_targets():
        raise ValueError("TSV2 needs a supervised target after the seed")
    first = trace.mask.index(1)
    seq = len(trace.tokens)
    start = max(0, first - window)
    if taps.shape[3] == seq:
        taps = taps[..., start:, :]
    dims = seq, first, start, window, *taps.shape
    payload, dct_size, size = _layout(*dims)
    if size > cap:
        raise ValueError("Record exceeds the segment cap")
    head = HEADER.pack(b'TSV2', b'PUB1', size, *dims, bytes(8), 0)
    body = taps.tobytes()
    reject_canary(body)
    tail = dct.encode(trace) + bytes(size - HEADER.size - payload - dct_size)
    crc = crc32c(tail, crc32c(body, crc32c(head)))
    return head[:-4] + CRC.pack(crc), body, tail, crc


def _verify_crc(head, body, tail, stopped):
    # Bound cancellation latency even on hosts with the Python CRC fallback.
    crc = crc32c(head[:-4] + bytes(4))
    chunk_size = 1 << 20
    for pos in range(0, len(body), chunk_size):
        if stopped and stopped():
            raise CancelledError
        crc = crc32c(body[pos:pos + chunk_size], crc)
    return crc32c(tail, crc)


def _frame(stream, entry, stopped, *, trace_only=False):
    head = exact(stream, HEADER.size)
    magic, provenance, size, *dims, reserved, expected = HEADER.unpack(head)
    payload, dct_size, total = _layout(*dims)
    if (magic != b'TSV2' or provenance != b'PUB1' or reserved != bytes(8)
            or size != total or size != entry.size or expected != entry.crc):
        raise ValueError("Invalid TSV2 header")
    if trace_only:
        stream.seek(payload, os.SEEK_CUR)
    else:
        body = exact(stream, payload)
        reject_canary(body)
    tail = exact(stream, size - HEADER.size - payload)
    reject_canary(tail)
    if not trace_only and _verify_crc(head, body, tail, stopped) != expected:
        raise ValueError("Invalid TSV2 CRC32C")
    if any(tail[dct_size:]):
        raise ValueError("Invalid TSV2 padding")
    trace = dct.decode(tail[:dct_size])
    seq, first, start, window, *shape = dims
    if len(trace.tokens) != seq or trace.mask.find(1) != first or not trace.has_targets():
        raise ValueError("TSV2 span differs from trace")
    if trace_only:
        return trace
    taps = np.frombuffer(body, dtype='<u2').reshape(shape)
    return Frame(trace, taps, start, window)


def _advise(fd, entry):
    try:
        os.posix_fadvise(fd, entry.offset, entry.size, os.POSIX_FADV_DONTNEED)
    except OSError as error:
        if error.errno not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise


def _unpack_index(data):
    if (not data.startswith(INDEX) or (len(data) - len(INDEX) - 4) % ROW.size
            or CRC.pack(crc32c(data[:-4])) != data[-4:]):
        raise ValueError("Invalid TSV2 index")
    number, end = 0, 0
    entries = []
    for row in ROW.iter_unpack(data[len(INDEX):-4]):
        entry = Entry(*row)
        if entry.number == number + 1 and end:
            number, end = number + 1, 0
        end += entry.size
        if (entry.number != number or entry.offset + entry.size != end or end > CAP
                or entry.size < 192 or entry.size % 64):
            raise ValueError("Invalid TSV2 index range")
        entries.append(entry)
    return tuple(entries)


class Store:
    def __init__(self, folder, *, max_bytes=CAP):
        if not 0 < max_bytes <= CAP:
            raise ValueError("Invalid segment size limit")
        self.folder = Path(folder)
        self.index = self.folder / 'index.tsi2'
        self.max_bytes = max_bytes
        with directory(self.folder, create=True, sync_names=True) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if not os.path.lexists(self.index):
                if any(self.folder.glob('*.tsv2')):
                    raise ValueError("Missing TSV2 commit index")
                self._publish(INDEX)
            else:
                # The process that renamed this index can be killed before its fsync of the folder.
                sync_folder(fd)
            self._refresh()

    def _refresh(self):
        with regular(self.index) as stream:
            data = stream.read(MAX_INDEX + 1)
        if len(data) > MAX_INDEX:
            raise ValueError("Oversized TSV2 index")
        reject_canary(data)
        self.entries = _unpack_index(data)
        self.identity = hashlib.sha256(data).hexdigest()
        return data[:-4]

    def snapshot(self):
        """Bind replay to sealed segments, including changes after the last read."""
        with regular(self.index) as stream:
            if hashlib.sha256(stream.read(MAX_INDEX + 1)).hexdigest() != self.identity:
                raise ValueError("Changed TSV2 index")
        ends = {entry.number: entry.offset + entry.size for entry in self.entries}
        stamps = []
        for number, end in ends.items():
            with regular(self._path(number)) as stream:
                st = os.fstat(stream.fileno())
                if st.st_size != end:
                    raise ValueError("TSV2 length differs from the committed size")
                stamps.append((st.st_dev, st.st_ino, st.st_ctime_ns, end))
        return tuple(stamps)

    def recover(self):
        """Discard the final uncommitted tail without appending another record."""
        with directory(self.folder) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            # A different writer can publish a new commit after this store opens, with a
            # kill before its fsync of the folder.
            self._refresh()
            if self.entries:
                self._seal_previous()
            sync_folder(fd)

    def _publish(self, data):
        with atomic(self.index) as stream:
            stream.write(data + CRC.pack(crc32c(data)))

    def _path(self, number):
        return self.folder / f'{number:08d}.tsv2'

    def _next(self, size, crc):
        last = self.entries[-1] if self.entries else None
        number, end = (last.number, last.offset + last.size) if last else (0, 0)
        if end + size > self.max_bytes:
            return Entry(number + 1, 0, size, crc)
        return Entry(number, end, size, crc)

    def _seal_previous(self):
        # A retry can have a larger record than the interrupted append. In
        # that case rollover must also discard the old uncommitted suffix.
        last = self.entries[-1]
        end = last.offset + last.size
        with regular(self._path(last.number), update=True) as stream:
            size = os.fstat(stream.fileno()).st_size
            if size < end:
                raise ValueError("Truncated committed record")
            if size > end:
                stream.truncate(end)
            # An earlier cut of this tail can wait for its sync. Nobody cuts a segment again
            # when it is not the last one.
            os.fdatasync(stream.fileno())

    def append(self, trace, taps, *, window=2048):
        head, body, tail, crc = _parts(trace, taps, window, self.max_bytes)
        with directory(self.folder) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            data = self._refresh()
            if len(data) + ROW.size + 4 > MAX_INDEX:
                raise ValueError("Full TSV2 index")
            entry = self._next(len(head) + len(body) + len(tail), crc)
            if self.entries and entry.offset == 0:
                self._seal_previous()
            with regular(self._path(entry.number), update=True) as stream:
                if os.fstat(stream.fileno()).st_size < entry.offset:
                    raise ValueError("Truncated committed data")
                # A crash can leave an uncommitted tail beyond the durable offset. Cut it
                # before the write: a kill then never leaves a new header in front of old bytes.
                stream.seek(entry.offset)
                stream.truncate()
                stream.writelines((head, body, tail))
                stream.flush()
                os.fdatasync(stream.fileno())
                _advise(stream.fileno(), entry)
            if entry.offset == 0:
                os.fsync(fd)
            self._publish(data + ROW.pack(entry.number, entry.offset, entry.size, crc))
            self._refresh()
        return entry

    def iter_traces(self):
        """Read split metadata only. Replay always verifies the complete record."""
        for entry in self.entries:
            # Disable buffered read-ahead into taps and the next record.
            with regular(self._path(entry.number), buffering=0) as stream:
                stream.seek(entry.offset)
                trace = _frame(stream, entry, None, trace_only=True)
            yield trace

    def __getitem__(self, index):
        return self._read(index, None)

    def _read(self, index, stopped):
        if stopped and stopped():
            raise CancelledError
        entry = self.entries[index]
        with regular(self._path(entry.number)) as stream:
            if os.fstat(stream.fileno()).st_size < entry.offset + entry.size:
                raise ValueError("Truncated committed data")
            stream.seek(entry.offset)
            frame = _frame(stream, entry, stopped)
            _advise(stream.fileno(), entry)
            return frame

    def prefetch(self, indices, *, stopped=None):
        # One sequential reader keeps at most four records in flight. No
        # blocking producer on close if the consumer stops on preemption.
        iterator = iter(indices)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = deque()
            try:
                while True:
                    while len(pending) < DEPTH:
                        index = next(iterator, None)
                        if index is None:
                            break
                        pending.append(pool.submit(self._read, index, stopped))
                    if not pending:
                        return
                    yield pending.popleft().result()
            finally:
                for future in pending:
                    future.cancel()

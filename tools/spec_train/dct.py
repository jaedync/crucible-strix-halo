"""Little-endian token spools. All lengths count tokens, not bytes.

DCT2: 'DCT2' + CANARY_BYTES, then repeated <BII (class, prompt, output)
followed by u32 IDs. Only inspect_dct2 accepts this private format.
DCT3: 'DCT3PUB1', then repeated <16sIBBHIIQQQ, prompt IDs, completion IDs
(u32), and one u8 per ID (0 ignore, 1 supervise). PUB1 is an explicit
public-source declaration. A capture with the canary is never public.
Offsets within each 56-byte record header:
  0 model fingerprint, 16 vocabulary, 20 class, 21 finish reason, 22 flags,
 24 prompt length, 28 completion length, 32 prompt hash, 40 full hash,
 48 session (0 unknown). Hashes are the first eight SHA-256 bytes of the
little-endian u32 IDs, interpreted as little-endian u64.
Golden spool: vocabulary 4, prompt [1], completion [2], all other fields zero:
4443543350554231000000000000000000000000000000000400000000000000
010000000100000067abdd721024f0ff34fb5c825de7ca4a0000000000000000
01000000020000000001
"""
import hashlib
import io
import os
import struct
from dataclasses import dataclass, field

from tools.leak_canary import CANARY_BYTES

from .files import atomic, exact, regular, reject_canary, scan

MAGIC = b"DCT3PUB1"
HEADER = struct.Struct("<16sIBBHIIQQQ")
LEGACY = struct.Struct("<BII")
MAX_TOKENS = 1 << 20
MAX_BYTES = 4 << 30
VOCAB = 248320


def _digest(data):
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def _check_header(kind, size):
    if not 0 <= kind < 4 or size > MAX_TOKENS:
        raise ValueError("Invalid class or token count")


@dataclass(frozen=True, repr=False)
class Trace:
    prompt: tuple[int, ...]
    completion: tuple[int, ...]
    mask: bytes | None = None
    model_fingerprint: bytes = bytes(16)
    vocab_size: int = VOCAB
    kind: int = 0
    finish_reason: int = 0
    flags: int = 0
    session: int = 0
    public: bool = False
    tokens: tuple[int, ...] = field(init=False, compare=False)

    def __post_init__(self):
        _check_header(self.kind, len(self.prompt) + len(self.completion))
        if not (isinstance(self.model_fingerprint, bytes) and len(self.model_fingerprint) == 16
                and 0 < self.vocab_size < 2**32 and 0 <= self.finish_reason < 256
                and 0 <= self.flags < 65536 and 0 <= self.session < 2**64):
            raise ValueError("Invalid trace metadata")
        object.__setattr__(self, 'prompt', tuple(self.prompt))
        object.__setattr__(self, 'completion', tuple(self.completion))
        object.__setattr__(self, 'tokens', self.prompt + self.completion)
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.vocab_size for i in self.tokens):
            raise ValueError("Invalid token ID")
        if self.mask is None:
            object.__setattr__(self, 'mask', bytes(len(self.prompt)) + b'\1' * len(self.completion))
        if not isinstance(self.mask, bytes) or len(self.mask) != len(self.tokens) or max(self.mask, default=0) > 1:
            raise ValueError("Invalid supervision mask")

    @property
    def prompt_hash64(self):
        return _digest(struct.pack(f"<{len(self.prompt)}I", *self.prompt))

    @property
    def full_hash64(self):
        return _digest(struct.pack(f"<{len(self.tokens)}I", *self.tokens))

    def has_targets(self):
        return self.mask.find(1, 1) >= 0

    def require_public(self):
        if self.public is not True:
            raise ValueError("Refuse tainted or unknown trace provenance")


def encode(trace):
    trace.require_public()
    n, m = len(trace.prompt), len(trace.completion)
    ids = struct.pack(f"<{n + m}I", *trace.tokens)
    header = HEADER.pack(trace.model_fingerprint, trace.vocab_size, trace.kind, trace.finish_reason,
                         trace.flags, n, m, _digest(ids[:4*n]), _digest(ids), trace.session)
    data = MAGIC + header + ids + trace.mask
    reject_canary(data)
    return data


def _record(stream):
    fingerprint, vocab, kind, finish, flags, n, m, ph, fh, session = HEADER.unpack(exact(stream, HEADER.size))
    _check_header(kind, n + m)
    ids = exact(stream, 4 * (n + m))
    if ph != _digest(ids[:4*n]) or fh != _digest(ids):
        raise ValueError("Trace hash mismatch")
    mask = exact(stream, n + m)
    tokens = struct.unpack(f"<{n + m}I", ids)
    return Trace(tokens[:n], tokens[n:], mask, fingerprint, vocab, kind, finish, flags, session, public=True)


def decode(data):
    """Decode exactly one public DCT3 record, including its spool header."""
    reject_canary(data)
    stream = io.BytesIO(data)
    if exact(stream, len(MAGIC)) != MAGIC:
        raise ValueError("Expected public DCT3")
    trace = _record(stream)
    if stream.read(1):
        raise ValueError("Unexpected trailing data")
    return trace


def read(path):
    with regular(path) as stream:
        size = scan(stream, MAX_BYTES)
        if exact(stream, len(MAGIC)) != MAGIC or size == len(MAGIC):
            raise ValueError("Expected a public DCT3 spool")
        while stream.tell() < size:
            yield _record(stream)


def write(path, traces):
    with atomic(path) as stream:
        stream.write(MAGIC)
        for trace in traces:
            stream.write(encode(trace)[len(MAGIC):])
            if stream.tell() > MAX_BYTES:
                raise ValueError("Spool exceeds size limit")
        if stream.tell() == len(MAGIC):
            raise ValueError("Empty spool")
        scan(stream, MAX_BYTES)


def inspect_dct2(path):
    """Inspect Rust capture records without authorizing replay or export."""
    with regular(path) as stream:
        size = os.fstat(stream.fileno()).st_size
        marker = b"DCT2" + CANARY_BYTES
        if size > MAX_BYTES or exact(stream, len(marker)) != marker:
            raise ValueError("Invalid DCT2 header or size")
        while stream.tell() < size:
            kind, n, m = LEGACY.unpack(exact(stream, LEGACY.size))
            _check_header(kind, n + m)
            ids = struct.unpack(f"<{n + m}I", exact(stream, (n + m) * 4))
            yield Trace(ids[:n], ids[n:], kind=kind)

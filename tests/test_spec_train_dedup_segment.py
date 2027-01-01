"""Synthetic wire vectors and prefix, crash and prefetch invariants."""
import errno
import os
import random
import struct
import sys
from concurrent.futures import CancelledError
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tools.leak_canary import CANARY_BYTES
from tools.spec_train import dct, dedup, segment

GOLDEN_TRACE = bytes.fromhex(
    "44435433505542310000000000000000000000000000000004000000000000000100000001000000"
    "67abdd721024f0ff34fb5c825de7ca4a000000000000000001000000020000000001"
)
GOLDEN_FRAME = bytes.fromhex(
    "5453563250554231c00000000000000002000000010000000000000002000000"
    "01000000010000000100000002000000010000000000000000000000e2fdad62803f0040"
) + GOLDEN_TRACE + bytes(50)


def turn(prompt=(1,), output=(2,), **kwargs):
    return dct.Trace(tuple(prompt), tuple(output), public=True, **kwargs)


def test_unfinished_think_prompt_stays_with_stripped_continuation():
    stopped = turn([8, 20, 248068], [99, 100])
    later = turn([8, 20, 248068, 248069, 30, 248068], [88, 248069, 40])
    for pair in ([stopped, later], [later, stopped]):
        assert sorted(map(len, dedup.split(pair))) == [0, 2]
    assert stopped in dedup.deduplicate([stopped, later])


@pytest.mark.parametrize('prompt', [(), (248068, 77, 248069)])
def test_empty_root_cannot_join_unrelated_sessions(prompt):
    rows = [turn([i, 20], [42]) for i in range(1, 200)]
    train, held = dedup.split(rows)
    assert train and held
    extra = turn(prompt, [99])
    mixed = dedup.split([extra, *rows])
    assert [[r for r in group if r != extra] for group in mixed] == [train, held]


def test_stripped_retry_fuzz_only_emits_supervised_targets():
    rng = random.Random(31415)
    for _ in range(100):
        root = [rng.randrange(100)]
        answer = [rng.randrange(100) for _ in range(rng.randint(1, 8))]
        original = turn(root + [248068], [17, 248069, *answer])
        rows = [original, turn(root, answer), turn([150], []), turn([], [31])]
        rng.shuffle(rows)
        assert dedup.deduplicate(rows) == [original]


@pytest.mark.parametrize('mask', [bytes(2), bytes([1, 0])])
def test_store_requires_seed_and_target(tmp_path, mask):
    with pytest.raises(ValueError, match='supervised target'):
        segment.Store(tmp_path).append(turn(mask=mask), np.zeros((1, 1, 1, 2, 1), dtype='<u2'))


@pytest.mark.parametrize('prompt,output', [([True], [1]), ([1], [False])])
def test_boolean_is_not_a_token(prompt, output):
    with pytest.raises(ValueError, match='token ID'):
        turn(prompt, output)


def test_recover_final_tail_respects_newer_commit(tmp_path, monkeypatch):
    stale = segment.Store(tmp_path)
    store = segment.Store(tmp_path)
    taps = np.zeros((1, 1, 1, 2, 1), dtype='<u2')
    store.append(turn(), taps)
    path, = tmp_path.glob('*.tsv2')
    committed = path.read_bytes()
    with path.open('ab') as stream:
        stream.write(committed[:72])
    with pytest.raises(ValueError, match='length'):
        store.snapshot()
    syncs = []
    sync = os.fdatasync
    monkeypatch.setattr(os, 'fdatasync', lambda fd: syncs.append(sync(fd)))
    stale.recover()
    assert stale.snapshot() == store.snapshot() and path.read_bytes() == committed
    stale.recover()
    assert len(syncs) == 2  # an earlier cut of the tail can still wait for its sync
    path.write_bytes(committed[:-1])
    with pytest.raises(ValueError, match='Truncated'):
        stale.recover()


def test_trace_only_reader_checks_header_tail_and_padding(tmp_path):
    store = segment.Store(tmp_path)
    store.append(turn(), np.zeros((1, 1, 1, 2, 64), dtype='<u2'))
    path, = tmp_path.glob('*.tsv2')
    raw = path.read_bytes()
    for offset in [0, 8, 16, 44, 60, 320, -1]:
        damaged = bytearray(raw)
        damaged[offset] ^= 1
        path.write_bytes(damaged)
        with pytest.raises(ValueError):
            list(store.iter_traces())
    path.write_bytes(raw[:320] + CANARY_BYTES + raw[320+len(CANARY_BYTES):])
    with pytest.raises(ValueError, match='canary'):
        list(store.iter_traces())


def test_crc32c_backend_selection_and_incremental_order(monkeypatch):
    calls = []

    def extend(prefix, data):
        calls.append((prefix, data))
        return 0xE3069283

    monkeypatch.setitem(sys.modules, 'google_crc32c', None)
    monkeypatch.setitem(sys.modules, 'crc32c', None)
    assert segment._crc_backend() is None
    monkeypatch.setattr(segment, '_accelerated', None)
    prefix = segment.crc32c(b'1234')
    assert segment.crc32c(b'56789', prefix) == 0xE3069283
    monkeypatch.setitem(sys.modules, 'crc32c', SimpleNamespace(crc32c=lambda data, crc: extend(crc, data)))
    monkeypatch.setattr(segment, '_accelerated', segment._crc_backend())
    assert segment.crc32c(b'56789', prefix) == 0xE3069283
    monkeypatch.setitem(sys.modules, 'google_crc32c', SimpleNamespace(extend=extend))
    monkeypatch.setattr(segment, '_accelerated', segment._crc_backend())
    assert segment.crc32c(b'56789', prefix) == 0xE3069283
    assert calls == [(prefix, b'56789')] * 2


def test_rust_spool_is_inspectable_but_always_private(tmp_path):
    path = tmp_path / "spool"
    raw = b"DCT2" + CANARY_BYTES + struct.pack("<BII3I", 3, 2, 1, 8, 9, 10)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="taint|canary"):
        list(dct.read(path))
    trace, = dct.inspect_dct2(path)
    assert (trace.kind, trace.prompt, trace.completion) == (3, (8, 9), (10,))
    assert trace.mask == bytes([0, 0, 1]) and not trace.public
    with pytest.raises(ValueError):
        dct.encode(trace)
    for broken in [raw[:-1], raw[:4] + raw[-21:], raw + b"x",
                   raw[:-21] + struct.pack("<BII", 4, 0, 0), raw[:-4] + struct.pack("<I", 248320),
                   raw[:-21] + struct.pack("<BII", 0, 2**32-1, 1)]:
        path.write_bytes(broken)
        with pytest.raises(ValueError):
            list(dct.inspect_dct2(path))


def test_dct3_round_trip_and_bounds(tmp_path):
    path = tmp_path / "data"
    first = turn(vocab_size=4)
    second = turn([3, 4], [500000, 7], vocab_size=500001, model_fingerprint=bytes(range(16)),
                  flags=21, kind=1, session=9, finish_reason=4, mask=bytes([0, 1, 1, 0]))
    assert first.prompt_hash64 == 0xfff0241072ddab67
    assert first.full_hash64 == 0x4acae75d825cfb34
    assert dct.encode(first) == GOLDEN_TRACE
    dct.write(path, [first, second])
    assert list(dct.read(path)) == [first, second]
    assert os.stat(path).st_mode & 0o777 == 0o600
    for i in range(len(GOLDEN_TRACE)):
        with pytest.raises(ValueError):
            dct.decode(GOLDEN_TRACE[:i])
    for offset in (0, 4, 24, 28, 32, 40, 48, 64, 73):
        data = bytearray(GOLDEN_TRACE)
        data[offset] = 255 if offset != 24 else 0
        with pytest.raises(ValueError):
            dct.decode(bytes(data))
    with pytest.raises(ValueError):
        dct.encode(replace(first, public=False))
    path.write_bytes(GOLDEN_TRACE + CANARY_BYTES)
    with pytest.raises(ValueError, match="canary"):
        next(dct.read(path))
    link = tmp_path / "link"
    link.symlink_to(path)
    for operation in (lambda: list(dct.read(link)), lambda: dct.write(link, [first])):
        with pytest.raises((ValueError, OSError)):
            operation()
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises((ValueError, OSError)):
        list(dct.read(fifo))


def test_mask_survives_prefix_merge_and_stripping():
    a = turn([8], [248068, 4, 248069, 6])
    b = turn([8, 6, 7], [12, 13], mask=bytes([0, 1, 0, 1, 1]))
    c = turn([*b.tokens, 10], [42])
    result = dedup.deduplicate([b, c, a, a])
    kept = {t.tokens: t.mask for t in result}
    assert kept == {a.tokens: a.mask, c.tokens: bytes([0, 0, 0, 1, 1, 0, 1])}
    assert dedup.deduplicate([turn([1], [2]), turn([1, 2], [3])])[0].mask == bytes([0, 1, 1])
    assert len(dedup.deduplicate([turn([1], [2]), turn([1, 2], [3], session=2)])) == 2
    with pytest.raises(ValueError):
        dedup.deduplicate([a, replace(a, public=False)])


def test_random_prefix_tree_and_split_properties():
    rng = random.Random(251)
    rows = []
    for root in range(1, 151):
        ids = [root, 172]
        for _ in range(rng.randrange(2, 8)):
            row = turn(ids, [rng.randrange(200, 300)], session=root)
            rows.append(row)
            ids = [*row.tokens, rng.randrange(300, 400)]
        rows.append(turn([root, 172], [500], session=root))
    rng.shuffle(rows)
    result = dedup.deduplicate(rows)
    expected = {r.tokens for r in rows if not any(len(t.tokens) > len(r.tokens)
                and t.tokens[:len(r.tokens)] == r.tokens for t in rows)}
    assert {r.tokens for r in result} == expected
    assert sum(sum(t.mask) for t in result) == len(rows)
    for data in (rows, result):
        train, held = dedup.split(data)
        assert train and held and len(held) < len(train) / 3
        assert {t.prompt[:2] for t in train}.isdisjoint(t.prompt[:2] for t in held)
        assert set(held) == set(dedup.split(list(reversed(data)))[1])


def test_stripped_dialogue_fuzz_and_root_grouping():
    rng = random.Random(913)
    rows = []
    for i in range(1, 200):
        prompt = [i, 9]
        think = [248068] + [17] * rng.randint(1, 8) + [248069]
        answer = [30] * rng.randint(1, 6)
        early = turn(prompt, think + answer)
        later = turn(prompt + answer + [11], [25], mask=bytes([0, 0] + [1] * len(answer) + [0, 1]))
        pair = dedup.deduplicate([later, early])
        assert sum(sum(r.mask) for r in pair) == len(early.completion) + 1
        assert early in pair
        rows.extend(pair)
    train, held = dedup.split(rows)
    assert held and train
    assert {r.prompt[0] for r in train}.isdisjoint(r.prompt[0] for r in held)


def test_dedup_cli_before_capture(tmp_path):
    spool = tmp_path / 'spool'
    output = tmp_path / 'kept'
    dct.write(spool, [turn(), turn([1, 2, 3], [4])])
    assert dedup.main(['--output', str(output), str(spool)]) == 0
    merged, = dct.read(output)
    assert merged.tokens == (1, 2, 3, 4) and merged.mask == bytes([0, 1, 0, 1])


def test_common_template_is_not_a_conversation_root():
    rows = [turn([9] * 40 + [i], [3]) for i in range(1, 200)]
    train, held = dedup.split(rows)
    assert train and held
    children = [turn([*r.tokens, 11], [12], mask=r.mask + bytes([0, 1])) for r in rows]
    first, second = dedup.split(rows + children)
    assert {r.prompt[40] for r in first}.isdisjoint(r.prompt[40] for r in second)


def test_think_history_owned_once_across_forks():
    root = turn([9], [248068, 4, 248069, 6])
    branches = [turn([*root.tokens, n], [10], mask=root.mask + bytes([0, 1])) for n in (7, 8)]
    result = dedup.deduplicate([root, *branches])
    assert len(result) == 2
    assert sum(sum(r.mask) for r in result) == len(root.completion) + 2


def test_tsv2_golden_and_alignment(tmp_path):
    assert segment.crc32c(b"123456789") == 0xE3069283
    taps = np.array([0x3F80, 0x4000], dtype="<u2").reshape(1, 1, 1, 2, 1)
    store = segment.Store(tmp_path, max_bytes=384)
    for i in range(7):
        store.append(turn(vocab_size=4), taps + i, window=2)
        if not i:
            assert store.index.read_bytes().hex() == '5453493250554231000000000000000000000000c000000000000000e2fdad624ab7c077'
    files = sorted(tmp_path.glob("*.tsv2"))
    assert [p.stat().st_size for p in files] == [384, 384, 384, 192]
    assert files[0].read_bytes()[:192] == GOLDEN_FRAME
    assert all(entry.offset % 64 == 0 for entry in store.entries)
    order = [6, 2, 3, 4, 0, 1, 5]
    reopened = segment.Store(tmp_path)
    for index, frame in zip(order, reopened.prefetch(order), strict=True):
        assert frame.start == 0 and frame.window == 2
        np.testing.assert_array_equal(frame.taps, taps + index)
    for position in (4, 16, 60, 64, 71, 191):
        raw = bytearray(files[0].read_bytes())
        raw[position] ^= 1
        files[0].write_bytes(raw)
        with pytest.raises(ValueError):
            next(reopened.prefetch([0]))
        raw[position] ^= 1
        files[0].write_bytes(raw)


def test_window_and_crash_recovery(tmp_path):
    trace = turn(range(10), [77, 88])
    taps = np.arange(2 * 12 * 64, dtype="<u2").reshape(2, 1, 1, 12, 64)
    store = segment.Store(tmp_path)
    store.append(trace, taps, window=3)
    path, = tmp_path.glob("*.tsv2")
    committed = path.read_bytes()
    for cut in (1, 32, 64, 123, len(committed) - 1):
        with path.open("ab") as file:
            file.write(committed[:cut])
        store = segment.Store(tmp_path)
        store.append(trace, taps, window=3)
        assert path.read_bytes() == committed * len(store.entries)
    frame = store[0]
    assert frame.start == 7 and frame.trace == trace
    np.testing.assert_array_equal(frame.taps, taps[..., 7:, :])
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        segment.Store(tmp_path)[len(store.entries)-1]
    with pytest.raises(ValueError):
        store.append(replace(trace, public=False), taps, window=3)
    with pytest.raises(ValueError):
        store.append(trace, taps.astype('f4'), window=3)
    with pytest.raises(ValueError):
        segment.Store(tmp_path, max_bytes=(4 << 30) + 1)


def test_seeded_append_reopen_and_reorder(tmp_path):
    rng = random.Random(7331)
    store = segment.Store(tmp_path, max_bytes=640)
    order = []
    for index in range(28):
        data = np.full((1, 1, 1, 2, rng.randrange(1, 40)), index, dtype='<u2')
        store.append(turn(), data, window=2)
        order.append(index)
        if rng.getrandbits(1):
            tail = max(tmp_path.glob('*.tsv2'))
            with tail.open('ab') as stream:
                stream.write(rng.randbytes(rng.randrange(1, 96)))
            store = segment.Store(tmp_path, max_bytes=640)
        rng.shuffle(order)
        assert [int(frame.taps.flat[0]) for frame in store.prefetch(order)] == order
    assert store.snapshot()
    assert all(p.stat().st_size <= 640 for p in tmp_path.glob('*.tsv2'))


def test_prefetch_can_cancel_in_crc(tmp_path, monkeypatch):
    store = segment.Store(tmp_path)
    store.append(turn(), np.zeros((1, 1, 1, 2, 64), dtype='<u2'))
    crc = segment.crc32c
    active = True

    def preempt(data, prior=0):
        nonlocal active
        active = False
        return crc(data, prior)

    monkeypatch.setattr(segment, 'crc32c', preempt)
    with pytest.raises(CancelledError):
        next(store.prefetch([0], stopped=lambda: not active))


def test_interrupted_append_leaves_no_old_bytes_behind_new_header(tmp_path, monkeypatch):
    # A buffering C++ writer can own the bytes at the end. It takes a segment of the right length with its own header for its
    # group, so an append must cut these bytes before it writes the header.
    store = segment.Store(tmp_path)
    old = b'\x5a' * 256
    (tmp_path / '00000000.tsv2').write_bytes(old)
    parts = segment._parts

    def interrupted(*args):
        head, body, tail, crc = parts(*args)
        return head, range(len(body)), tail, crc  # the write of a range fails

    monkeypatch.setattr(segment, '_parts', interrupted)
    with pytest.raises(TypeError, match='bytes-like'):
        store.append(turn(), np.zeros((1, 1, 1, 2, 20), dtype='<u2'), window=2)
    assert old[:8] not in (tmp_path / '00000000.tsv2').read_bytes()


def test_rollover_makes_an_earlier_cut_durable(tmp_path, monkeypatch):
    store = segment.Store(tmp_path, max_bytes=640)
    full = tmp_path / '00000000.tsv2'
    small, large = np.zeros((1, 1, 1, 2, 20), dtype='<u2'), np.zeros((1, 1, 1, 2, 50), dtype='<u2')
    store.append(turn(), large, window=2)
    durable = [full.stat().st_size]  # the size that a power loss leaves
    sync = os.fdatasync

    def watch(fd):
        if os.path.samestat(os.fstat(fd), full.stat()):
            durable.append(os.fstat(fd).st_size)
        return sync(fd)

    monkeypatch.setattr(os, 'fdatasync', watch)
    with monkeypatch.context() as patch:
        patch.setattr(store, '_publish', lambda data: (_ for _ in ()).throw(OSError('publish')))
        with pytest.raises(OSError, match='publish'):
            store.append(turn(), small, window=2)
    parts = segment._parts
    with monkeypatch.context() as patch:
        patch.setattr(segment, '_parts', lambda *args: (range(64), *parts(*args)[1:]))  # the write of a range fails
        with pytest.raises(TypeError, match='bytes-like'):
            store.append(turn(), small, window=2)
    assert durable[-1] == 640 and full.stat().st_size == 384
    store.append(turn(), large, window=2)
    assert store.entries[-1].number == 1 and durable[-1] == 384


def test_store_open_makes_folder_names_durable(tmp_path, monkeypatch):
    synced = []
    sync = os.fsync
    monkeypatch.setattr(os, 'fsync', lambda fd: synced.append(os.readlink(f'/proc/self/fd/{fd}')) or sync(fd))
    base = tmp_path.resolve()
    folders = {str(base), str(base / 'new'), str(base / 'new/store')}
    segment.Store(base / 'new/store')
    assert folders <= set(synced)
    # Another process made the folders and the index, and a kill came before its fsync.
    synced.clear()
    store = segment.Store(base / 'new/store')
    assert folders <= set(synced)
    synced.clear()
    store.append(turn(), np.zeros((1, 1, 1, 2, 20), dtype='<u2'), window=2)
    assert str(base) not in synced
    synced.clear()
    store.recover()  # it shows the index of another process
    assert synced == [str(base / 'new/store')]


def test_store_opens_on_a_file_system_without_folder_fsync(tmp_path, monkeypatch):
    segment.Store(tmp_path).append(turn(), np.zeros((1, 1, 1, 2, 20), dtype='<u2'), window=2)

    def refuse(fd):
        raise OSError(errno.EINVAL, 'Invalid argument')

    monkeypatch.setattr(os, 'fsync', refuse)
    assert segment.Store(tmp_path)[0].trace == turn()


def test_unpublished_segment_is_replayed_at_same_offset(tmp_path, monkeypatch):
    store = segment.Store(tmp_path)
    trace = turn()
    taps = np.zeros((1, 1, 1, 2, 64), dtype='<u2')
    store.append(trace, taps)

    def fail(data):
        raise OSError('interrupted index publication')

    monkeypatch.setattr(store, '_publish', fail)
    with pytest.raises(OSError):
        store.append(trace, taps + 1)
    store = segment.Store(tmp_path)
    assert len(store.entries) == 1
    store.append(trace, taps + 2)
    assert len(store.entries) == 2
    np.testing.assert_array_equal(store[1].taps, taps + 2)


def test_tainted_payload_and_index_damage(tmp_path):
    taps = np.zeros((1, 1, 1, 2, 64), dtype="<u2")
    store = segment.Store(tmp_path)
    store.append(turn(), taps, window=3)
    taps.view('u1').ravel()[:len(CANARY_BYTES)] = list(CANARY_BYTES)
    with pytest.raises(ValueError, match="canary"):
        store.append(turn(), taps, window=3)
    store.index.write_bytes(store.index.read_bytes()[:-2])
    with pytest.raises(ValueError):
        segment.Store(tmp_path)

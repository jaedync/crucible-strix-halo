"""Live C++20 TapSegmentWriter <-> Python tools.spec_train.segment.Store interop tests."""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.spec_train import dct, segment

ROOT = Path(__file__).resolve().parents[1]

GOLDEN_DCT3_HEX = (
    "4443543350554231000000000000000000000000000000000400000000000000"
    "010000000100000067abdd721024f0ff34fb5c825de7ca4a0000000000000000"
    "01000000020000000001"
)
GOLDEN_TSV2_HEX = (
    "5453563250554231c00000000000000002000000010000000000000002000000"
    "01000000010000000100000002000000010000000000000000000000e2fdad62"
    "803f004044435433505542310000000000000000000000000000000004000000"
    "00000000010000000100000067abdd721024f0ff34fb5c825de7ca4a00000000"
    "0000000001000000020000000001000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
)
GOLDEN_TSI2_HEX = (
    "5453493250554231000000000000000000000000c000000000000000e2fdad624ab7c077"
)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    exe = tmp_path_factory.mktemp("tsv2_bin") / "tap_segment_writer_test"
    cxx = os.environ.get("CXX") or "g++"
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-UNDEBUG",
            "-pthread",
            str(ROOT / "tests" / "tap_segment_writer_test.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def test_cpp_self_suite_passes(driver):
    proc = subprocess.run([str(driver)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout


def test_cpp_written_rollover_store_reads_in_python_store(driver, tmp_path):
    store_dir = tmp_path / "cpp_store"
    proc = subprocess.run(
        [str(driver), "--interop-write", str(store_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Record 0 in 00000000.tsv2 must match PR 4's exact golden bytes.
    seg_files = sorted(store_dir.glob("*.tsv2"))
    assert len(seg_files) >= 4
    assert seg_files[0].read_bytes()[:192].hex() == GOLDEN_TSV2_HEX

    # Python dct.read reads the C++-written DCT3PUB1 spool byte-for-byte.
    spool_traces = list(dct.read(store_dir / "traces.dct3"))
    assert len(spool_traces) == 7
    assert dct.encode(spool_traces[0]).hex() == GOLDEN_DCT3_HEX

    # Python segment.Store reads the C++-written multi-segment store, verifies snapshot and CRC32C.
    store = segment.Store(store_dir)
    assert len(store.entries) == 7
    assert store.snapshot()
    assert list(store.iter_traces()) == spool_traces

    order = [6, 0, 4, 2, 5, 1, 3]
    frames = list(store.prefetch(order))
    assert len(frames) == 7
    for idx, frame in zip(order, frames, strict=True):
        assert frame.trace == spool_traces[idx]
        if idx == 0:
            assert frame.start == 0 and frame.window == 2
            np.testing.assert_array_equal(
                frame.taps, np.array([0x3F80, 0x4000], dtype="<u2").reshape(1, 1, 1, 2, 1)
            )
        else:
            assert frame.start == 2 and frame.window == 3
            expected = (np.arange(2 * 7 * 8, dtype=np.uint32) + idx * 256).astype("<u2").reshape(2, 1, 1, 7, 8)
            np.testing.assert_array_equal(frame.taps, expected[..., 2:, :])


def test_python_written_store_verifies_and_interleaves_with_cpp(driver, tmp_path):
    store_dir = tmp_path / "py_store"
    store = segment.Store(store_dir, max_bytes=640)
    traces = []

    golden = dct.Trace((1,), (2,), bytes([0, 1]), vocab_size=4, public=True)
    golden_taps = np.array([0x3F80, 0x4000], dtype="<u2").reshape(1, 1, 1, 2, 1)
    store.append(golden, golden_taps, window=2)
    assert (store_dir / "index.tsi2").read_bytes().hex() == GOLDEN_TSI2_HEX
    traces.append(golden)

    for i in range(1, 6):
        trace = dct.Trace(
            tuple(range(i, i + 6)),
            (100 + i, 200 + i),
            mask=bytes([0, 0, 0, 0, 0, 0, 1, 1]),
            model_fingerprint=bytes([(i * 11 + b) & 0xFF for b in range(16)]),
            vocab_size=512,
            kind=i % 4,
            finish_reason=i,
            flags=i * 3,
            session=500 + i,
            public=True,
        )
        taps = np.arange(2 * 8 * 8, dtype="<u2").reshape(2, 1, 1, 8, 8) + i
        store.append(trace, taps, window=3)
        traces.append(trace)

    dct.write(store_dir / "traces.dct3", traces)

    # Plant an uncommitted torn tail on the last segment so C++ Recover() must clean it before appending.
    last_seg = max(store_dir.glob("*.tsv2"))
    with last_seg.open("ab") as handle:
        handle.write(b"\x5a" * 73)

    proc = subprocess.run(
        [str(driver), "--interop-verify", str(store_dir), "--append"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Reopen in Python: verify snapshot is clean, C++-appended record 6 passes CRC32C, and Python can append record 7.
    reopened = segment.Store(store_dir, max_bytes=640)
    assert len(reopened.entries) == 7
    assert reopened.snapshot()
    frame6 = reopened[6]
    assert frame6.trace == golden
    np.testing.assert_array_equal(
        frame6.taps, np.array([0x4040, 0x4080], dtype="<u2").reshape(1, 1, 1, 2, 1)
    )
    reopened.append(golden, golden_taps + 5, window=2)
    assert len(reopened.entries) == 8
    assert reopened.snapshot()
    dct.write(store_dir / "traces.dct3", [*traces, golden, golden])
    verify2 = subprocess.run(
        [str(driver), "--interop-verify", str(store_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify2.returncode == 0, verify2.stdout + verify2.stderr


def test_cmake_qwen4_tap_dump_splits_hip_compile_and_link():
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    start = cmake.index("# TorchSpec v2 PR 3:")
    end = cmake.index("add_hip_tu(dsv41_tap_dump_obj")
    block = cmake[start:end]
    assert "-c" in block and "-MMD" in block and "DEPFILE" in block
    assert "engine/engine.hip" in block
    assert "engine/runtime/prefill_engine.inc" in block
    assert "QWEN4_TAP_DUMP_OBJ" in block
    # Compile step and link step must be separate add_custom_command calls so bare .a archives
    # never share a hipcc invocation with a .hip source file.
    commands = block.split("add_custom_command(")[1:]
    assert len(commands) == 2
    assert "bench/qwen4_tap_dump.hip" in commands[0]
    assert "-Wl,--start-group" not in commands[0]
    assert "bench/qwen4_tap_dump.hip" not in commands[1]
    assert "QWEN4_TAP_DUMP_OBJ" in commands[1] and "-Wl,--start-group" in commands[1]

"""Regression tests for tools/build_dsv41_expert_sidecar.py integrity checks."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import build_dsv41_expert_sidecar as builder  # noqa: E402

MUL1 = 0x83DCD12D
HIDDEN = 128
INTER = 128


def _shard_bytes(scale_tail: bytes = b"\x00", mul1_shape=(1,)) -> bytes:
    tensors: list[tuple[str, str, list[int], bytes]] = []
    for p, in_dim, out_dim in (("w1", HIDDEN, INTER), ("w2", INTER, HIDDEN), ("w3", HIDDEN, INTER)):
        ep = f"layers.0.ffn.experts.0.{p}"
        words = 16  # K=1
        trellis = bytes([0x5A]) * ((in_dim // 16) * (out_dim // 16) * words * 2)
        tensors += [
            (ep + ".trellis", "I16", [in_dim // 16, out_dim // 16, words], trellis),
            (ep + ".mul1", "I32", list(mul1_shape), struct.pack("<I", MUL1)),
            (ep + ".suh", "F16", [in_dim], struct.pack("<H", 0x3C00) * in_dim),
            (ep + ".svh", "F16", [out_dim], (struct.pack("<H", 0x3C00) * out_dim)[:-1] + scale_tail),
        ]
    header = {}
    payload = bytearray()
    for name, dtype, shape, data in tensors:
        begin = len(payload)
        payload.extend(data)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(hb)) + hb + bytes(payload)


def _write_ckpt(root: Path, shard: bytes | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text('{"model_type":"deepseek_v41"}')
    weight_map = {}
    for p in ("w1", "w2", "w3"):
        ep = f"layers.0.ffn.experts.0.{p}"
        for suffix in ("trellis", "mul1", "suh", "svh"):
            weight_map[f"{ep}.{suffix}"] = "model.safetensors"
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (root / "model.safetensors").write_bytes(_shard_bytes() if shard is None else shard)


class Dsv41ExpertSidecarBuilderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_builds_v3_manifest_with_marker_shape_1_and_record_digest(self):
        ckpt = self.tmp / "ckpt"
        out = self.tmp / "sidecar"
        _write_ckpt(ckpt)
        (ckpt / ".hidden.safetensors").write_bytes(b"ignored-hidden-file")
        builder.build(ckpt, out, layers=1, experts=1, hidden=HIDDEN, inter=INTER)
        manifest = (out / "manifest.tsv").read_text().splitlines()
        self.assertIn("# version=3", manifest)
        header = manifest.index(next(line for line in manifest if line.startswith("layer\t")))
        columns = manifest[header].split("\t")
        self.assertEqual(columns[-1], "sha256")
        row = manifest[header + 1].split("\t")
        self.assertEqual(len(row), 26)
        offset, length = int(row[2]), int(row[3])
        payload = (out / "experts.bin").read_bytes()[offset : offset + length]
        self.assertEqual(row[25], hashlib.sha256(payload).hexdigest())
        self.assertFalse(list(out.glob("*.tmp")))

    def test_truncated_scale_fails_closed_and_keeps_live_output(self):
        ckpt = self.tmp / "ckpt"
        out = self.tmp / "sidecar"
        # Drop the final byte of w3.svh (ordered last in the shard): the header still claims the full range.
        _write_ckpt(ckpt, _shard_bytes()[:-1])
        out.mkdir()
        live = b"LIVE-SIDECAR"
        (out / "experts.bin").write_bytes(live)
        with self.assertRaisesRegex(ValueError, "outside shard payload"):
            builder.build(ckpt, out, layers=1, experts=1, hidden=HIDDEN, inter=INTER)
        self.assertEqual((out / "experts.bin").read_bytes(), live)
        self.assertFalse((out / "experts.bin.tmp").exists())

    def test_source_weight_change_changes_fingerprint(self):
        ckpt = self.tmp / "ckpt"
        _write_ckpt(ckpt)
        fp1 = builder.checkpoint_fingerprint(ckpt)
        # Hidden files are ignored consistently by all three implementations.
        (ckpt / ".hidden.safetensors").write_bytes(b"hidden-one")
        self.assertEqual(builder.checkpoint_fingerprint(ckpt), fp1)
        # Flip one scale byte in the source shard without touching metadata files.
        shard = bytearray(_shard_bytes())
        shard[-1] ^= 0x01
        (ckpt / "model.safetensors").write_bytes(bytes(shard))
        fp2 = builder.checkpoint_fingerprint(ckpt)
        self.assertNotEqual(fp1, fp2)

    def test_ignores_predictable_temp_symlinks(self):
        ckpt = self.tmp / "ckpt"
        out = self.tmp / "sidecar"
        _write_ckpt(ckpt)
        out.mkdir()
        victim = self.tmp / "victim"
        victim.write_bytes(b"untouched")
        for name in ("experts.bin.tmp", "manifest.tsv.tmp", "manifest.json.tmp"):
            (out / name).symlink_to(victim)
        builder.build(ckpt, out, layers=1, experts=1, hidden=HIDDEN, inter=INTER)
        self.assertEqual(victim.read_bytes(), b"untouched")
        self.assertFalse(list(out.glob(".*.tmp")))


if __name__ == "__main__":
    unittest.main()

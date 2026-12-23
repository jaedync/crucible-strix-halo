"""Tests for tools/inkling2_gated_sidecar.py (satellitedown -> crucible.ablate.4 converter)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("inkling2_gated_sidecar", ROOT / "tools/inkling2_gated_sidecar.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def _unit_row(hidden: int, seed: int) -> list[float]:
    vals = [math.sin(0.17 * (i + 1) * (seed + 1)) + 0.01 * seed for i in range(hidden)]
    norm = math.sqrt(sum(v * v for v in vals))
    return [v / norm for v in vals]


def _build_synthetic_satellitedown(visits: int = 4, hidden: int = 32, *, zero_last_attn: bool = True,
                                   gate: float = 1.0) -> bytes:
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    for kind_idx, kind in enumerate(("attn", "mlp")):
        dirs: list[float] = []
        dets: list[float] = []
        weights: list[float] = []
        offsets: list[float] = []
        thresholds: list[float] = []
        for v in range(visits):
            dirs.extend(_unit_row(hidden, 10 * kind_idx + v + 1))
            dets.extend([3.0 * x for x in _unit_row(hidden, 100 + 10 * kind_idx + v + 1)])
            w = 0.0 if (zero_last_attn and kind == "attn" and v == visits - 1) else (0.75 + 0.2 * v)
            weights.append(w)
            offsets.append(-0.5 + 0.3 * v)
            thresholds.append(2.5 + 0.1 * v)
        tensors[f"{kind}_dirs"] = ([visits, hidden], dirs)
        tensors[f"{kind}_det"] = ([visits, hidden], dets)
        tensors[f"{kind}_weight"] = ([visits], weights)
        tensors[f"{kind}_offset"] = ([visits], offsets)
        tensors[f"{kind}_threshold"] = ([visits], thresholds)
    tensors["gate"] = ([1], [gate])

    header: dict[str, object] = {"__metadata__": {"trial": "2"}}
    payload = bytearray()
    for name, (shape, vals) in tensors.items():
        begin = len(payload)
        payload += struct.pack(f"<{len(vals)}f", *vals)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [begin, len(payload)]}
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(text)) + text + bytes(payload)


class Inkling2GatedSidecarTest(unittest.TestCase):
    def test_gated_and_ungated_conversion_match_exact_directions(self):
        src = _build_synthetic_satellitedown(visits=4, hidden=32)
        gated_bytes, g_stats = MOD.convert_bytes(src, verify_sha256=False, visits=4, hidden=32)
        ungated_bytes, u_stats = MOD.convert_bytes(src, ungated=True, verify_sha256=False, visits=4, hidden=32)
        # 3 active attn visits (visit 3 has weight=0) + 4 active mlp visits = 7 sites.
        self.assertEqual(g_stats["sites"], 7)
        self.assertEqual(g_stats["detectors"], 7)
        self.assertEqual(g_stats["mode"], "detector-gated")
        self.assertEqual(u_stats["sites"], 7)
        self.assertEqual(u_stats["detectors"], 0)
        self.assertEqual(u_stats["mode"], "ungated-same-directions")

        # Deterministic output across repeated conversions.
        gated_bytes_2, _ = MOD.convert_bytes(src, verify_sha256=False, visits=4, hidden=32)
        self.assertEqual(gated_bytes, gated_bytes_2)

        g_meta, g_tensors = MOD._parse_safetensors(gated_bytes)
        u_meta, u_tensors = MOD._parse_safetensors(ungated_bytes)
        self.assertEqual(g_meta["format"], "crucible.ablate.4")
        self.assertEqual(g_meta["family"], "inkling2")
        self.assertEqual(g_meta["index_space"], "visit")
        self.assertEqual(g_meta["visits"], "4")
        self.assertEqual(g_meta["hidden"], "32")
        self.assertNotIn("model.language_model.layers.3.abl_post_attn.r", g_tensors)
        self.assertIn("model.language_model.layers.3.abl_post_mlp.r", g_tensors)
        self.assertIn("model.language_model.layers.0.abl_post_attn.d", g_tensors)
        self.assertNotIn("model.language_model.layers.0.abl_post_attn.d", u_tensors)

        # Ungated preserves exact r, weight, offset, clamp while setting threshold = 0.0.
        for v in range(4):
            for tag in ("abl_post_attn", "abl_post_mlp"):
                r_key = f"model.language_model.layers.{v}.{tag}.r"
                if r_key not in g_tensors:
                    continue
                self.assertEqual(g_tensors[r_key][2], u_tensors[r_key][2])
                gp = struct.unpack("<4f", g_tensors[f"model.language_model.layers.{v}.{tag}.params"][2])
                up = struct.unpack("<4f", u_tensors[f"model.language_model.layers.{v}.{tag}.params"][2])
                self.assertEqual(gp[0], up[0])  # weight
                self.assertEqual(gp[1], up[1])  # offset
                self.assertGreater(gp[2], 0.0)
                self.assertEqual(up[2], 0.0)    # ungated threshold must be 0
                self.assertEqual(gp[3], 1.0)
                self.assertEqual(up[3], 1.0)

    def test_identity_and_no_offset_no_clamp_modes(self):
        src = _build_synthetic_satellitedown(visits=4, hidden=32)
        ident_bytes, stats = MOD.convert_bytes(src, identity=True, verify_sha256=False, visits=4, hidden=32)
        self.assertEqual(stats["sites"], 8)  # keeps all 8 sites with w=0
        self.assertEqual(stats["mode"], "identity")
        _, tensors = MOD._parse_safetensors(ident_bytes)
        for name, (_, _, raw) in tensors.items():
            if name.endswith(".params"):
                w, _, _, _ = struct.unpack("<4f", raw)
                self.assertEqual(w, 0.0)

        plain_bytes, _ = MOD.convert_bytes(
            src, ungated=True, no_offset=True, no_clamp=True, verify_sha256=False, visits=4, hidden=32
        )
        _, p_tensors = MOD._parse_safetensors(plain_bytes)
        for name, (_, _, raw) in p_tensors.items():
            if name.endswith(".params"):
                _, c, t, clamp = struct.unpack("<4f", raw)
                self.assertEqual((c, t, clamp), (0.0, 0.0, 0.0))

    def test_fail_closed_validation_and_repo_guard(self):
        src = _build_synthetic_satellitedown(visits=4, hidden=32)
        # Pinned SHA-256 check rejects synthetic bytes when verify_sha256=True.
        with self.assertRaises(MOD.SidecarError):
            MOD.convert_bytes(src, verify_sha256=True, visits=4, hidden=32)
        # Truncated file rejected.
        with self.assertRaises(MOD.SidecarError):
            MOD.convert_bytes(src[:-4], verify_sha256=False, visits=4, hidden=32)
        # Refuses writing inside the repository.
        with self.assertRaises(MOD.SidecarError):
            MOD._refuse_in_repo(ROOT / "tools/should_never_write.safetensors")

        # NaN in weights rejected.
        meta, tensors = MOD._parse_safetensors(src)
        bad_hdr = {"__metadata__": meta}
        payload = bytearray()
        for name, (dtype, shape, raw) in tensors.items():
            if name == "attn_weight":
                raw = struct.pack("<4f", float("nan"), 1.0, 1.0, 0.0)
            begin = len(payload)
            payload += raw
            bad_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, len(payload)]}
        text = json.dumps(bad_hdr, separators=(",", ":")).encode("utf-8")
        bad_bytes = struct.pack("<Q", len(text)) + text + bytes(payload)
        with self.assertRaises(MOD.SidecarError):
            MOD.convert_bytes(bad_bytes, verify_sha256=False, visits=4, hidden=32)

    def test_cli_refuses_in_repo_and_writes_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_path = tmp_dir / "src.safetensors"
            out_path = tmp_dir / "out.safetensors"
            src_path.write_bytes(_build_synthetic_satellitedown(visits=MOD.VISITS, hidden=MOD.HIDDEN))
            rc_in_repo = MOD.main([
                "convert", str(src_path), str(ROOT / "bad_out.safetensors"), "--allow-unverified-source"
            ])
            self.assertEqual(rc_in_repo, 1)
            rc_ok = MOD.main([
                "convert", str(src_path), str(out_path), "--ungated", "--allow-unverified-source"
            ])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(out_path.exists())
            sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
            self.assertEqual(len(sha), 64)

    def test_source_stat_regular_size_and_oserror_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_path = tmp_dir / "out.safetensors"
            # Missing source file -> clean exit 1, no unhandled OSError traceback.
            rc_missing = MOD.main(["convert", str(tmp_dir / "missing.safetensors"), str(out_path)])
            self.assertEqual(rc_missing, 1)
            # Directory as source -> rejected before read_bytes().
            rc_dir = MOD.main(["convert", str(tmp_dir), str(out_path)])
            self.assertEqual(rc_dir, 1)
            # Oversized (> 16 MiB) sparse source file -> rejected by stat() size check.
            big_src = tmp_dir / "too_big.safetensors"
            with open(big_src, "wb") as fh:
                fh.truncate(16 * 1024 * 1024 + 1)
            rc_big = MOD.main(["convert", str(big_src), str(out_path), "--allow-unverified-source"])
            self.assertEqual(rc_big, 1)
            self.assertFalse(out_path.exists())

    def test_refuse_in_repo_blocks_symlink_pointing_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_repo = tmp_dir / "repo"
            fake_repo.mkdir()
            outside = tmp_dir / "outside.safetensors"
            in_repo_link = fake_repo / "escape.safetensors"
            in_repo_link.symlink_to(outside)
            old_root = MOD.REPO_ROOT
            MOD.REPO_ROOT = fake_repo.resolve()
            try:
                with self.assertRaises(MOD.SidecarError):
                    MOD._refuse_in_repo(in_repo_link)
            finally:
                MOD.REPO_ROOT = old_root

    def test_dangling_symlink_and_atomic_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_path = tmp_dir / "src.safetensors"
            src_path.write_bytes(_build_synthetic_satellitedown(visits=MOD.VISITS, hidden=MOD.HIDDEN))

            # Dangling symlink must be refused without --overwrite.
            dangling_target = tmp_dir / "never_created.safetensors"
            dangling_link = tmp_dir / "dangling.safetensors"
            dangling_link.symlink_to(dangling_target)
            rc_refused = MOD.main([
                "convert", str(src_path), str(dangling_link), "--ungated", "--allow-unverified-source"
            ])
            self.assertEqual(rc_refused, 1)
            self.assertTrue(dangling_link.is_symlink())
            self.assertFalse(dangling_target.exists())

            # With --overwrite, replace the symlink atomically without following it.
            rc_replaced = MOD.main([
                "convert", str(src_path), str(dangling_link), "--ungated", "--allow-unverified-source", "--overwrite"
            ])
            self.assertEqual(rc_replaced, 0)
            self.assertFalse(dangling_link.is_symlink())
            self.assertTrue(dangling_link.is_file())
            self.assertFalse(dangling_target.exists())

            # Atomic overwrite must preserve existing file if new_file() fails.
            existing = tmp_dir / "existing.safetensors"
            existing.write_bytes(b"KEEP_EXISTING_BYTES")
            orig_new_file = MOD.new_file

            def failing_new_file(_path):
                raise OSError("simulated disk full")

            MOD.new_file = failing_new_file
            try:
                rc_fail = MOD.main([
                    "convert", str(src_path), str(existing), "--ungated", "--allow-unverified-source", "--overwrite"
                ])
            finally:
                MOD.new_file = orig_new_file
            self.assertEqual(rc_fail, 1)
            self.assertEqual(existing.read_bytes(), b"KEEP_EXISTING_BYTES")

    def test_rejects_json_booleans_in_shape_and_offsets(self):
        def make_raw(header_obj: dict[str, object], payload: bytes) -> bytes:
            text = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
            return struct.pack("<Q", len(text)) + text + payload

        raw_bad_shape = make_raw(
            {"gate": {"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}},
            struct.pack("<1f", 1.0),
        )
        with self.assertRaises(MOD.SidecarError):
            MOD._parse_safetensors(raw_bad_shape)

        raw_bad_offsets_0 = make_raw(
            {"gate": {"dtype": "F32", "shape": [1], "data_offsets": [False, 4]}},
            struct.pack("<1f", 1.0),
        )
        with self.assertRaises(MOD.SidecarError):
            MOD._parse_safetensors(raw_bad_offsets_0)

        raw_bad_offsets_1 = make_raw(
            {"gate": {"dtype": "F32", "shape": [1], "data_offsets": [0, True]}},
            struct.pack("<1f", 1.0),
        )
        with self.assertRaises(MOD.SidecarError):
            MOD._parse_safetensors(raw_bad_offsets_1)


if __name__ == "__main__":
    unittest.main()

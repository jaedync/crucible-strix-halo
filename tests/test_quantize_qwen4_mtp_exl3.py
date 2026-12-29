# Copyright 2026 Crucible Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/quantize_qwen4_mtp_exl3.py."""

from __future__ import annotations

import hashlib
import inspect
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ref import exl3_ref
from tools import fetch_qwen4_mtp_bf16
from tools import quantize_qwen4_mtp_exl3 as qmtp


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype("<u2").tobytes()


def _f32_to_fp8_e4m3fn(arr: np.ndarray) -> np.ndarray:
    """Encode finite float32 values to OCP FP8 E4M3FN uint8 codes for test fixtures."""
    flat = np.asarray(arr, dtype=np.float32).ravel()
    lut = qmtp.fp8_e4m3fn_lut()
    valid = np.isfinite(lut)
    valid_vals = lut[valid]
    valid_codes = np.nonzero(valid)[0].astype(np.uint8)
    idx = np.argmin(np.abs(flat[:, None] - valid_vals[None, :]), axis=1)
    return valid_codes[idx].reshape(arr.shape)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _make_synthetic_mtp_tensors(
    *,
    geom: qmtp.MtpGeometry,
    seed: int = 123,
    norm_raw: bytes | None = None,
    fp8_experts: bool = True,
    drop: set[str] | None = None,
) -> dict[str, tuple[str, list[int], bytes]]:
    rng = np.random.default_rng(seed)
    drop = drop or set()
    out: dict[str, tuple[str, list[int], bytes]] = {}

    def add_bf16(name: str, shape: list[int], scale: float = 0.05) -> None:
        if name in drop:
            return
        w = (rng.standard_normal(shape).astype(np.float32) * scale)
        out[name] = ("BF16", shape, _f32_to_bf16_bytes(w))

    def add_fp8(prefix: str, out_dim: int, in_dim: int) -> None:
        w = rng.standard_normal((out_dim, in_dim)).astype(np.float32) * 0.08
        go = (out_dim + 127) // 128
        gi = (in_dim + 127) // 128
        scales = np.ones((go, gi), dtype=np.float32)
        q = np.empty((out_dim, in_dim), dtype=np.uint8)
        for bo in range(go):
            for bi in range(gi):
                r0, r1 = bo * 128, min((bo + 1) * 128, out_dim)
                c0, c1 = bi * 128, min((bi + 1) * 128, in_dim)
                blk = w[r0:r1, c0:c1]
                amax = float(np.max(np.abs(blk)))
                sc = max(amax / 448.0, 1e-6)
                scales[bo, bi] = sc
                q[r0:r1, c0:c1] = _f32_to_fp8_e4m3fn(blk / sc)
        if f"{prefix}.weight" not in drop:
            out[f"{prefix}.weight"] = ("F8_E4M3", [out_dim, in_dim], q.tobytes())
        if f"{prefix}.weight_scale_inv" not in drop:
            out[f"{prefix}.weight_scale_inv"] = ("F32", [go, gi], scales.astype("<f4").tobytes())

    def add_hc(prefix: str, inject: bool) -> None:
        add_bf16(f"{prefix}hc_norm.weight", [geom.wide])
        add_bf16(f"{prefix}input_mix_weight_down.weight", [geom.rank, geom.wide])
        add_bf16(f"{prefix}input_mix_weight_up.weight", [geom.wide, geom.rank])
        if inject:
            add_bf16(f"{prefix}block_inject_weight.weight", [geom.streams, geom.wide])

    if "mtp.pre_fc_norm_embedding.weight" not in drop:
        if norm_raw is not None:
            out["mtp.pre_fc_norm_embedding.weight"] = ("BF16", [geom.hidden], norm_raw)
        else:
            add_bf16("mtp.pre_fc_norm_embedding.weight", [geom.hidden])
    add_bf16("mtp.pre_fc_norm_hidden.weight", [geom.wide])
    add_bf16("mtp.fc_embedding.weight", [geom.hidden, geom.hidden])
    add_bf16("mtp.fc_hidden.weight", [geom.hidden, geom.hidden])

    mp = "mtp.layers.0."
    add_hc(f"{mp}attn_hyper_connection.", inject=True)
    add_hc(f"{mp}mlp_hyper_connection.", inject=True)

    a = f"{mp}self_attn."
    add_bf16(f"{a}q_proj.weight", [geom.qsa_q_width, geom.hidden])
    add_bf16(f"{a}k_proj.weight", [geom.qsa_kv_width, geom.hidden])
    add_bf16(f"{a}v_proj.weight", [geom.qsa_kv_width, geom.hidden])
    add_bf16(f"{a}indexer.index_qk_proj.weight", [geom.qsa_idx_width, geom.hidden])
    add_bf16(f"{a}o_proj.weight", [geom.hidden, geom.qsa_out_width])
    add_bf16(f"{a}q_norm.weight", [geom.head_dim])
    add_bf16(f"{a}k_norm.weight", [geom.head_dim])
    add_bf16(f"{a}indexer.q_layernorm.weight", [geom.idx_dim])
    add_bf16(f"{a}indexer.k_layernorm.weight", [geom.idx_dim])

    m = f"{mp}mlp."
    add_bf16(f"{m}gate.weight", [geom.experts, geom.hidden])
    add_bf16(f"{m}shared_expert_gate.weight", [1, geom.hidden])
    add_bf16(f"{m}shared_expert.gate_proj.weight", [geom.moe_inter, geom.hidden])
    add_bf16(f"{m}shared_expert.up_proj.weight", [geom.moe_inter, geom.hidden])
    add_bf16(f"{m}shared_expert.down_proj.weight", [geom.hidden, geom.moe_inter])
    for e in range(geom.experts):
        ep = f"{m}experts.{e}."
        if fp8_experts:
            add_fp8(f"{ep}gate_proj", geom.moe_inter, geom.hidden)
            add_fp8(f"{ep}up_proj", geom.moe_inter, geom.hidden)
            add_fp8(f"{ep}down_proj", geom.hidden, geom.moe_inter)
        else:
            add_bf16(f"{ep}gate_proj.weight", [geom.moe_inter, geom.hidden])
            add_bf16(f"{ep}up_proj.weight", [geom.moe_inter, geom.hidden])
            add_bf16(f"{ep}down_proj.weight", [geom.hidden, geom.moe_inter])

    add_hc("mtp.hyper_connection_mixer.", inject=False)
    return out


TINY_GEOM = qmtp.MtpGeometry(
    hidden=128,
    streams=4,
    rank=32,
    qsa_q_width=256,
    qsa_kv_width=128,
    qsa_idx_width=128,
    qsa_out_width=256,
    head_dim=32,
    idx_dim=32,
    experts=2,
    moe_inter=128,
)


class BitAllocationValidationTests(unittest.TestCase):
    def test_valid_moe_and_dense_widths(self) -> None:
        for routed_k, shared_k in qmtp.SUPPORTED_MOE_WIDTHS:
            qmtp.validate_quant_plan(
                routed_k=routed_k,
                shared_k=shared_k,
                dense_k=6,
                fc_embedding="bf16",
                fc_hidden="bf16",
            )
        for dk in (2, 3, 4, 5, 6, 7, 8):
            qmtp.validate_quant_plan(
                routed_k=4,
                shared_k=6,
                dense_k=dk,
                fc_embedding="bf16",
                fc_hidden="bf16",
            )

    def test_invalid_widths_fail_closed(self) -> None:
        for bad_routed, bad_shared in [(4, 5), (5, 6), (1, 6), (9, 8), (4.5, 8)]:
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.validate_quant_plan(
                    routed_k=bad_routed,
                    shared_k=bad_shared,
                    dense_k=6,
                    fc_embedding="bf16",
                    fc_hidden="bf16",
                )
        for bad_dense in (1, 9, 3.5):
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.validate_quant_plan(
                    routed_k=4,
                    shared_k=6,
                    dense_k=bad_dense,
                    fc_embedding="bf16",
                    fc_hidden="bf16",
                )
        with self.assertRaises(qmtp.QuantizeError):
            qmtp.validate_quant_plan(
                routed_k=4,
                shared_k=6,
                dense_k=6,
                fc_embedding="fp8",
                fc_hidden="bf16",
            )


class Fp8DequantTests(unittest.TestCase):
    def test_fp8_e4m3fn_lut_exact_values(self) -> None:
        lut = qmtp.fp8_e4m3fn_lut()
        self.assertEqual(lut.shape, (256,))
        self.assertEqual(lut[0x00], 0.0)
        self.assertEqual(lut[0x80], -0.0)
        # Smallest positive subnormal: 2^-6 * (1/8) = 2^-9
        self.assertAlmostEqual(float(lut[0x01]), 2.0 ** -9, places=12)
        # 1.0 = exp=7 (0b0111), mant=0 -> 0x38
        self.assertEqual(float(lut[0x38]), 1.0)
        self.assertEqual(float(lut[0xB8]), -1.0)
        # Max finite E4M3FN = 448.0 (0x7E) and -448.0 (0xFE)
        self.assertEqual(float(lut[0x7E]), 448.0)
        self.assertEqual(float(lut[0xFE]), -448.0)
        # NaN codes: 0x7F and 0xFF
        self.assertTrue(np.isnan(lut[0x7F]))
        self.assertTrue(np.isnan(lut[0xFF]))

    def test_block_scale_128x128_dequant(self) -> None:
        rng = np.random.default_rng(7)
        w = rng.standard_normal((128, 256)).astype(np.float32) * 0.25
        scales = np.array([[0.5, 2.0]], dtype=np.float32)
        codes = np.empty_like(w, dtype=np.uint8)
        codes[:, :128] = _f32_to_fp8_e4m3fn(w[:, :128] / scales[0, 0])
        codes[:, 128:] = _f32_to_fp8_e4m3fn(w[:, 128:] / scales[0, 1])
        deq = qmtp.dequant_fp8_block128(codes, scales)
        self.assertEqual(deq.shape, (128, 256))
        self.assertEqual(deq.dtype, np.float32)
        rel_err = float(np.linalg.norm(deq - w) / np.linalg.norm(w))
        self.assertLess(rel_err, 0.04)

    def test_block_scale_non_multiple_of_128_and_nonfinite_rejected(self) -> None:
        rng = np.random.default_rng(19)
        w = rng.standard_normal((130, 260)).astype(np.float32) * 0.2
        scales = np.array([[0.5, 1.5, 0.25], [2.0, 0.75, 1.0]], dtype=np.float32)
        codes = np.empty((130, 260), dtype=np.uint8)
        for bo in range(2):
            for bi in range(3):
                r0, r1 = bo * 128, min((bo + 1) * 128, 130)
                c0, c1 = bi * 128, min((bi + 1) * 128, 260)
                codes[r0:r1, c0:c1] = _f32_to_fp8_e4m3fn(w[r0:r1, c0:c1] / scales[bo, bi])
        deq = qmtp.dequant_fp8_block128(codes, scales)
        self.assertEqual(deq.shape, (130, 260))
        rel_err = float(np.linalg.norm(deq - w) / np.linalg.norm(w))
        self.assertLess(rel_err, 0.04)

        # FP8 NaN code (0x7F) rejected fail-closed.
        bad_codes = codes.copy()
        bad_codes[0, 0] = 0x7F
        with self.assertRaises(qmtp.QuantizeError):
            qmtp.dequant_fp8_block128(bad_codes, scales)

        # Non-finite weight_scale_inv rejected fail-closed.
        bad_scales = scales.copy()
        bad_scales[0, 1] = np.inf
        with self.assertRaises(qmtp.QuantizeError):
            qmtp.dequant_fp8_block128(codes, bad_scales)


class CpuExl3RoundTripTests(unittest.TestCase):
    def test_quantize_cpu_matches_exl3_ref_across_k(self) -> None:
        rng = np.random.default_rng(42)
        w_io = rng.standard_normal((128, 256)).astype(np.float32) * 0.1
        # Add channel scale variation to exercise out_scales and suh/svh.
        w_io *= np.linspace(0.2, 3.0, 256, dtype=np.float32)[None, :]
        w_io *= np.linspace(0.5, 2.0, 128, dtype=np.float32)[:, None]

        thresholds = {
            3.5: (0.18, 0.980),
            4: (0.14, 0.990),
            6: (0.04, 0.999),
            8: (0.03, 0.9995),
        }
        prev_err = 1.0
        for k, (max_rel_err, min_corr) in thresholds.items():
            with self.subTest(k=k):
                tensors = qmtp.quantize_matrix_cpu(w_io, bits=k, seed=101, beam_width=8)
                self.assertEqual(set(tensors.keys()), {"trellis", "suh", "svh", "mul1"})
                self.assertEqual(tensors["trellis"].dtype, np.int16)
                self.assertEqual(tensors["trellis"].shape, (8, 16, int(16 * k)))
                self.assertEqual(tensors["suh"].dtype, np.float16)
                self.assertEqual(tensors["suh"].shape, (128,))
                self.assertEqual(tensors["svh"].dtype, np.float16)
                self.assertEqual(tensors["svh"].shape, (256,))
                self.assertEqual(tensors["mul1"].dtype, np.int32)
                self.assertEqual(tensors["mul1"].shape, ())
                self.assertEqual(int(tensors["mul1"].item()) & 0xFFFFFFFF, exl3_ref.MUL1)

                w_rec = exl3_ref.reconstruct(tensors)
                self.assertEqual(w_rec.shape, w_io.shape)
                self.assertTrue(np.all(np.isfinite(w_rec)))
                rel_err = float(np.linalg.norm(w_rec - w_io) / np.linalg.norm(w_io))
                corr = float(np.corrcoef(w_rec.ravel(), w_io.ravel())[0, 1])
                self.assertLess(rel_err, max_rel_err)
                self.assertLess(rel_err, prev_err)
                self.assertGreater(corr, min_corr)
                prev_err = rel_err

    def test_zero_channel_handled_without_nan(self) -> None:
        rng = np.random.default_rng(9)
        w_io = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
        w_io[:, 0] = 0.0
        w_io[3, :] = 0.0
        tensors = qmtp.quantize_matrix_cpu(w_io, bits=4, seed=7, beam_width=4)
        w_rec = exl3_ref.reconstruct(tensors)
        self.assertTrue(np.all(np.isfinite(w_rec)))
        self.assertEqual(float(tensors["svh"][0]), 0.0)
        self.assertEqual(float(tensors["suh"][3]), 0.0)
        self.assertTrue(np.all(w_rec[3, :] == 0.0))

        # Regression for small-magnitude matrix (1e-4) with zero input row: suh[3] must stay 0.0 and error stay small.
        w_small = rng.standard_normal((128, 128)).astype(np.float32) * 1e-4
        w_small[3, :] = 0.0
        enc_small = qmtp.quantize_matrix_cpu(w_small, bits=4, seed=7, beam_width=4)
        rec_small = exl3_ref.reconstruct(enc_small)
        self.assertEqual(float(enc_small["suh"][3]), 0.0)
        rel_err = float(np.linalg.norm(rec_small - w_small) / np.linalg.norm(w_small))
        self.assertLess(rel_err, 0.25)

    def test_fp16_scale_overflow_fails_closed(self) -> None:
        rng = np.random.default_rng(17)
        w_huge = rng.standard_normal((128, 128)).astype(np.float32) * 1e5
        with self.assertRaises(qmtp.QuantizeError):
            qmtp.quantize_matrix_cpu(w_huge, bits=4, seed=1, beam_width=2)

    def test_beam_width_bounds_and_torch_parent_idx_dtype(self) -> None:
        w_io = np.zeros((128, 128), dtype=np.float32)
        for bad_bw in (0, -4, qmtp.MAX_BEAM_WIDTH + 1, True):
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.quantize_matrix_cpu(w_io, bits=4, beam_width=bad_bw)  # type: ignore[arg-type]
        # Verify _torch_beam_pass uses int16 parent_idx (not uint8).
        src = inspect.getsource(qmtp._torch_beam_pass)
        self.assertIn("parent_idx = torch.empty((256, t_count, eff_beam), dtype=torch.int16", src)
        self.assertNotIn("parent_idx[i, :, :keep] = (top // n_cand).to(torch.uint8)", src)
        # Verify dead helper was removed.
        self.assertFalse(hasattr(qmtp, "_nearest_mul1_state"))
        # Verify ExLlamaV3 half-integer K error mentions --backend torch.
        with self.assertRaises(qmtp.QuantizeError) as ctx:
            qmtp._quantize_group_exllamav3([w_io], bits=3.5, seeds=[0])
        self.assertIn("--backend torch", str(ctx.exception))


class EndToEndSidecarTests(unittest.TestCase):
    def test_synthetic_sidecar_roundtrip_and_exl3_ref_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "mtp4_in.safetensors"
            out = root / "mtp4_out.safetensors"
            tensors = _make_synthetic_mtp_tensors(geom=TINY_GEOM, seed=11, fp8_experts=True)
            _write_safetensors(src, tensors)
            orig_norm_bytes = tensors["mtp.pre_fc_norm_embedding.weight"][2]
            orig_fh_bytes = tensors["mtp.fc_hidden.weight"][2]

            # Dry-run writes nothing.
            stats_dry = qmtp.quantize_mtp_sidecar(
                source=src,
                output=out,
                routed_k=4,
                shared_k=6,
                dense_k=6,
                fc_embedding="bf16",
                fc_hidden="bf16",
                backend="cpu",
                verify_sha256=False,
                dry_run=True,
                geometry=TINY_GEOM,
                cpu_beam_width=4,
            )
            self.assertFalse(out.exists())
            self.assertGreater(stats_dry["estimated_output_bytes"], 0)

            # Real run writes atomically and passes all validation checks.
            stats = qmtp.quantize_mtp_sidecar(
                source=src,
                output=out,
                routed_k=4,
                shared_k=6,
                dense_k=6,
                fc_embedding="bf16",
                fc_hidden="bf16",
                backend="cpu",
                verify_sha256=False,
                dry_run=False,
                geometry=TINY_GEOM,
                cpu_beam_width=4,
            )
            self.assertTrue(out.is_file())
            self.assertFalse(out.with_name(out.name + ".tmp").exists())
            self.assertLess(stats["output_bytes"], stats["input_bytes"])

            # Inspect output safetensors against Crucible's exact expectations.
            reader = qmtp.SafetensorsReader.from_file(out)
            names = set(reader.tensor_names())
            self.assertIn("mtp.pre_fc_norm_embedding.weight", names)
            self.assertIn("mtp.fc_embedding.weight", names)
            self.assertIn("mtp.fc_hidden.weight", names)
            self.assertEqual(reader.read_raw("mtp.pre_fc_norm_embedding.weight"), orig_norm_bytes)
            self.assertEqual(reader.read_raw("mtp.fc_hidden.weight"), orig_fh_bytes)

            # Quantized dense and MoE prefixes have .trellis/.suh/.svh/.mul1 and no stale .weight/.weight_scale_inv.
            for prefix in (
                "mtp.layers.0.self_attn.q_proj",
                "mtp.layers.0.self_attn.o_proj",
                "mtp.layers.0.mlp.shared_expert.gate_proj",
                "mtp.layers.0.mlp.experts.0.gate_proj",
                "mtp.layers.0.mlp.experts.1.down_proj",
            ):
                self.assertNotIn(f"{prefix}.weight", names)
                self.assertNotIn(f"{prefix}.weight_scale_inv", names)
                self.assertNotIn(f"{prefix}.mcg", names)
                stored = {
                    "trellis": reader.read_numpy(f"{prefix}.trellis"),
                    "suh": reader.read_numpy(f"{prefix}.suh"),
                    "svh": reader.read_numpy(f"{prefix}.svh"),
                    "mul1": reader.read_numpy(f"{prefix}.mul1"),
                }
                rec = exl3_ref.reconstruct(stored)
                self.assertTrue(np.all(np.isfinite(rec)))

            # Verify __metadata__ provenance keys are present.
            meta = reader.metadata()
            self.assertEqual(meta.get("crucible_mtp_format"), "exl3")
            self.assertEqual(meta.get("crucible_mtp_routed_k"), "4")
            self.assertEqual(meta.get("crucible_mtp_shared_k"), "6")
            self.assertEqual(meta.get("crucible_mtp_dense_k"), "6")
            self.assertEqual(meta.get("crucible_mtp_fc_embedding"), "bf16")
            self.assertEqual(meta.get("crucible_mtp_fc_hidden"), "bf16")
            self.assertEqual(
                meta.get("crucible_mtp_source_norm_sha256"),
                hashlib.sha256(orig_norm_bytes).hexdigest(),
            )

    def test_1207_fingerprint_preservation_with_fetch_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # First confirm unrecognized norm SHA is rejected when verify_sha256=True.
            src_bad = root / "in_bad.safetensors"
            out_dir = root / "ckpt"
            out_dir.mkdir()
            _write_safetensors(src_bad, _make_synthetic_mtp_tensors(geom=TINY_GEOM, seed=5, fp8_experts=False))
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.quantize_mtp_sidecar(
                    source=src_bad,
                    output=out_dir / "mtp4.safetensors",
                    routed_k=4,
                    shared_k=6,
                    dense_k=6,
                    backend="cpu",
                    revision="1207",
                    verify_sha256=True,
                    geometry=TINY_GEOM,
                    cpu_beam_width=4,
                )

            # Quantize a hidden=2048 (MTP_NORM_DIM) synthetic sidecar through quantize_mtp_sidecar
            # and verify fetch_qwen4_mtp_bf16.probe_mtp_revision detects "1207" from the quantized output.
            norm_bytes = bytes((i * 37) & 0xFF for i in range(fetch_qwen4_mtp_bf16.MTP_NORM_DIM * 2))
            norm_sha = hashlib.sha256(norm_bytes).hexdigest()
            geom_norm2048 = qmtp.MtpGeometry(
                hidden=2048,
                streams=4,
                rank=16,
                qsa_q_width=128,
                qsa_kv_width=128,
                qsa_idx_width=128,
                qsa_out_width=128,
                head_dim=32,
                idx_dim=32,
                experts=0,
                moe_inter=128,
            )
            src_2048 = root / "in_2048.safetensors"
            _write_safetensors(
                src_2048,
                _make_synthetic_mtp_tensors(geom=geom_norm2048, seed=15, norm_raw=norm_bytes, fp8_experts=False),
            )
            out_mtp = out_dir / "mtp4.safetensors"
            qmtp.quantize_mtp_sidecar(
                source=src_2048,
                output=out_mtp,
                routed_k=4,
                shared_k=6,
                dense_k=6,
                fc_embedding="bf16",
                fc_hidden="bf16",
                backend="cpu",
                verify_sha256=False,
                geometry=geom_norm2048,
                cpu_beam_width=1,
            )
            self.assertEqual(
                fetch_qwen4_mtp_bf16.probe_mtp_revision(out_dir, norm_map={norm_sha: "1207"}),
                "1207",
            )

    def test_quantize_from_sharded_checkpoint_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "hf_ckpt"
            ckpt.mkdir()
            out = root / "mtp4_from_dir.safetensors"
            tensors = _make_synthetic_mtp_tensors(geom=TINY_GEOM, seed=21, fp8_experts=True)
            items = sorted(tensors.items())
            mid = len(items) // 2
            shard1 = dict(items[:mid])
            shard2 = dict(items[mid:])
            _write_safetensors(ckpt / "model-00001-of-00002.safetensors", shard1)
            _write_safetensors(ckpt / "model-00002-of-00002.safetensors", shard2)
            weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
            weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
            (ckpt / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}), encoding="utf-8"
            )

            stats = qmtp.quantize_mtp_sidecar(
                source=ckpt,
                output=out,
                routed_k=4,
                shared_k=6,
                dense_k=6,
                fc_embedding="6",
                fc_hidden="bf16",
                backend="cpu",
                verify_sha256=False,
                geometry=TINY_GEOM,
                cpu_beam_width=4,
            )
            self.assertTrue(out.is_file())
            reader = qmtp.SafetensorsReader.from_file(out)
            names = set(reader.tensor_names())
            self.assertIn("mtp.fc_embedding.trellis", names)
            self.assertNotIn("mtp.fc_embedding.weight", names)
            self.assertIn("mtp.fc_hidden.weight", names)
            self.assertEqual(stats["quantized_linears"], 1 + 5 + 3 + 2 * 3)

    def test_fail_closed_missing_tensor_and_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "broken.safetensors"
            out = root / "mtp4.safetensors"
            tensors = _make_synthetic_mtp_tensors(
                geom=TINY_GEOM,
                seed=3,
                fp8_experts=True,
                drop={"mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"},
            )
            _write_safetensors(src, tensors)
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.quantize_mtp_sidecar(
                    source=src,
                    output=out,
                    routed_k=4,
                    shared_k=6,
                    dense_k=6,
                    backend="cpu",
                    verify_sha256=False,
                    geometry=TINY_GEOM,
                    cpu_beam_width=4,
                )
            self.assertFalse(out.exists())

            # Existing output refused without --force in CLI.
            good = root / "good.safetensors"
            _write_safetensors(good, _make_synthetic_mtp_tensors(geom=TINY_GEOM, seed=4, fp8_experts=False))
            out.write_bytes(b"existing")
            rc = qmtp.main([str(good), "-o", str(out), "--backend", "cpu", "--no-verify-sha256"])
            self.assertNotEqual(rc, 0)
            self.assertEqual(out.read_bytes(), b"existing")

    def test_cli_help_succeeds(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            qmtp.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_cli_validation_and_https_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.safetensors"
            # Missing both source and --from-hf
            self.assertEqual(qmtp.main(["-o", str(out)]), 2)
            # Mutually exclusive source and --from-hf
            self.assertEqual(qmtp.main([str(Path(td) / "in.safetensors"), "--from-hf", "1207", "-o", str(out)]), 2)
            # Invalid batch-size and cpu-beam-width
            self.assertEqual(qmtp.main(["--from-hf", "1207", "-o", str(out), "--batch-size", "0"]), 2)
            self.assertEqual(qmtp.main(["--from-hf", "1207", "-o", str(out), "--cpu-beam-width", "0"]), 2)
            self.assertEqual(qmtp.main(["--from-hf", "1207", "-o", str(out), "--cpu-beam-width", "40000"]), 2)
            # Output path is a directory
            self.assertEqual(qmtp.main(["--from-hf", "1207", "-o", td]), 1)
            # Invalid quant plan fails BEFORE --from-hf fetch is invoked
            with mock.patch.object(qmtp, "fetch_mtp_sidecar_from_hf", side_effect=AssertionError("should not fetch")):
                self.assertEqual(qmtp.main(["--from-hf", "1207", "-o", str(out), "--routed-k", "9"]), 1)
            # Dry-run with --from-hf creates zero directories under output.parent
            nested_out = Path(td) / "nonexistent_parent" / "mtp4.safetensors"
            good_src = Path(td) / "good.safetensors"
            _write_safetensors(good_src, _make_synthetic_mtp_tensors(geom=TINY_GEOM, seed=2, fp8_experts=False))

            def _fake_fetch(_rev, target_path, verbose=True):
                target_path.write_bytes(good_src.read_bytes())
                return target_path

            with (
                mock.patch.object(qmtp, "fetch_mtp_sidecar_from_hf", side_effect=_fake_fetch),
                mock.patch.object(qmtp, "QWEN4_GEOMETRY", TINY_GEOM),
                mock.patch.object(qmtp, "quantize_mtp_sidecar", return_value={
                    "revision": "1207", "backend": "cpu", "routed_k": 4, "shared_k": 6, "dense_k": 6,
                    "fc_embedding": "bf16", "fc_hidden": "bf16", "input_bytes": 100,
                    "estimated_output_bytes": 50, "mtp_max_rows_32_eligible": True,
                }),
            ):
                rc_dry = qmtp.main(["--from-hf", "1207", "-o", str(nested_out), "--backend", "cpu", "--dry-run"])
            self.assertEqual(rc_dry, 0)
            self.assertFalse(nested_out.parent.exists())

            # Corrupt / truncated safetensors input
            bad = Path(td) / "corrupt.safetensors"
            bad.write_bytes(b"\x05\x00")
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.SafetensorsReader.from_file(bad)
            # Reject bool in shape and data_offsets
            bool_hdr = json.dumps({"t": {"dtype": "F16", "shape": [True], "data_offsets": [False, 2]}}).encode("utf-8")
            bad_bool = Path(td) / "bool.safetensors"
            bad_bool.write_bytes(struct.pack("<Q", len(bool_hdr)) + bool_hdr + b"\x00\x00")
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.SafetensorsReader.from_file(bad_bool)
            # Non-HTTPS URL rejected fail-closed
            with self.assertRaises(qmtp.QuantizeError):
                qmtp._validate_https_url("http://example.com/model.safetensors")
            qmtp._validate_https_url("https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/96ea0a85/model.safetensors.index.json")

    def test_verify_output_rejects_nonfinite_suh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "in.safetensors"
            out = root / "out.safetensors"
            tensors = _make_synthetic_mtp_tensors(geom=TINY_GEOM, seed=29, fp8_experts=False)
            _write_safetensors(src, tensors)
            qmtp.quantize_mtp_sidecar(
                source=src,
                output=out,
                routed_k=4,
                shared_k=6,
                dense_k=6,
                backend="cpu",
                verify_sha256=False,
                geometry=TINY_GEOM,
                cpu_beam_width=1,
            )
            # Corrupt one suh entry to +inf and confirm _verify_output_file fails closed.
            reader = qmtp.SafetensorsReader.from_file(out)
            rebuilt = {}
            for name in reader.tensor_names():
                dt, sh, _ = reader.info(name)
                raw = reader.read_raw(name)
                if name == "mtp.layers.0.self_attn.q_proj.suh":
                    arr = reader.read_numpy(name).astype(np.float16)
                    arr[0] = np.float16(np.inf)
                    raw = arr.tobytes()
                rebuilt[name] = (dt, sh, raw)
            bad_out = root / "bad_inf.safetensors"
            _write_safetensors(bad_out, rebuilt)
            bf16_kept, quantized = qmtp._linear_specs(
                TINY_GEOM, routed_k=4, shared_k=6, dense_k=6, fc_embedding="bf16", fc_hidden="bf16"
            )
            norm_sha = hashlib.sha256(tensors["mtp.pre_fc_norm_embedding.weight"][2]).hexdigest()
            with self.assertRaises(qmtp.QuantizeError):
                qmtp._verify_output_file(
                    bad_out, geom=TINY_GEOM, bf16_kept=bf16_kept, quantized=quantized, expected_norm_sha256=norm_sha
                )


class HttpRangeFetchHardeningTests(unittest.TestCase):
    def test_http_get_rejects_mismatched_content_range(self) -> None:
        class _FakeResp:
            status = 206
            headers = {"Content-Range": "bytes 0-3/100"}
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self, n=-1):
                return b""

        class _FakeOpener:
            def open(self, req, timeout=120):
                return _FakeResp()

        with mock.patch("urllib.request.build_opener", return_value=_FakeOpener()):
            with self.assertRaises(qmtp.QuantizeError) as ctx:
                qmtp._http_get("https://huggingface.co/test.safetensors", byte_range=(0, 7), max_bytes=8)
            self.assertIn("Content-Range", str(ctx.exception))

    def test_fetch_hf_rejects_bad_shard_names_and_corrupt_headers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "mtp4.safetensors"
            # Bad shard filenames (traversal, query, fragment, percent, whitespace)
            for bad_shard in ("../evil.safetensors", "a?x=1", "a#frag", "a%2fb.safetensors", "a b.safetensors"):
                idx = json.dumps({"weight_map": {"mtp.pre_fc_norm_embedding.weight": bad_shard}}).encode("utf-8")
                with mock.patch.object(qmtp, "_http_get", return_value=idx):
                    with self.assertRaises(qmtp.QuantizeError):
                        qmtp.fetch_mtp_sidecar_from_hf("1207", out, verbose=False)

            good_idx = json.dumps({"weight_map": {"mtp.pre_fc_norm_embedding.weight": "shard.safetensors"}}).encode("utf-8")

            # Short 8-byte header length read
            with mock.patch.object(qmtp, "_http_get", side_effect=[good_idx, b"\x01\x02"]):
                with self.assertRaises(qmtp.QuantizeError):
                    qmtp.fetch_mtp_sidecar_from_hf("1207", out, verbose=False)

            # Malformed JSON shard header
            bad_json = b"{not valid json"
            with mock.patch.object(qmtp, "_http_get", side_effect=[good_idx, struct.pack("<Q", len(bad_json)), bad_json]):
                with self.assertRaises(qmtp.QuantizeError):
                    qmtp.fetch_mtp_sidecar_from_hf("1207", out, verbose=False)

            # Non-object JSON shard header
            arr_json = b"[]"
            with mock.patch.object(qmtp, "_http_get", side_effect=[good_idx, struct.pack("<Q", len(arr_json)), arr_json]):
                with self.assertRaises(qmtp.QuantizeError):
                    qmtp.fetch_mtp_sidecar_from_hf("1207", out, verbose=False)

            # Zero-length data_offsets
            zero_hdr = json.dumps(
                {"mtp.pre_fc_norm_embedding.weight": {"dtype": "BF16", "shape": [0], "data_offsets": [0, 0]}}
            ).encode("utf-8")
            with mock.patch.object(qmtp, "_http_get", side_effect=[good_idx, struct.pack("<Q", len(zero_hdr)), zero_hdr]):
                with self.assertRaises(qmtp.QuantizeError):
                    qmtp.fetch_mtp_sidecar_from_hf("1207", out, verbose=False)

            # Mismatched data_offsets length vs shape
            bad_off_hdr = json.dumps(
                {"mtp.pre_fc_norm_embedding.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 2]}}
            ).encode("utf-8")
            with mock.patch.object(
                qmtp, "_http_get", side_effect=[good_idx, struct.pack("<Q", len(bad_off_hdr)), bad_off_hdr]
            ):
                with self.assertRaises(qmtp.QuantizeError):
                    qmtp.fetch_mtp_sidecar_from_hf("1207", out, verbose=False)

    def test_already_exl3_input_rejected_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "in.safetensors"
            mid = root / "exl3.safetensors"
            out = root / "out2.safetensors"
            _write_safetensors(src, _make_synthetic_mtp_tensors(geom=TINY_GEOM, seed=13, fp8_experts=False))
            qmtp.quantize_mtp_sidecar(
                source=src,
                output=mid,
                routed_k=4,
                shared_k=6,
                dense_k=6,
                backend="cpu",
                verify_sha256=False,
                geometry=TINY_GEOM,
                cpu_beam_width=4,
            )
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.quantize_mtp_sidecar(
                    source=mid,
                    output=out,
                    routed_k=4,
                    shared_k=6,
                    dense_k=6,
                    backend="cpu",
                    verify_sha256=False,
                    geometry=TINY_GEOM,
                    cpu_beam_width=4,
                )
            self.assertFalse(out.exists())

    def test_safetensors_index_and_header_byte_caps(self) -> None:
        self.assertEqual(qmtp.MAX_INDEX_BYTES, 64 * 1024 * 1024)
        self.assertEqual(qmtp.MAX_HEADER_BYTES, 100 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "model-00001-of-00001.safetensors"
            _write_safetensors(shard, {"mtp.w": ("BF16", [2], b"\x00\x00\x00\x00")})

            # 1. > 16 MiB (17 MiB) index succeeds; > 64 MiB fails closed.
            prefix = json.dumps({"weight_map": {"mtp.w": shard.name}}).encode("utf-8")
            (root / "model.safetensors.index.json").write_bytes(
                prefix + b" " * ((17 * 1024 * 1024) - len(prefix))
            )
            reader = qmtp.SafetensorsReader.from_checkpoint_dir(root)
            self.assertTrue(reader.has("mtp.w"))

            with open(root / "model.safetensors.index.json", "wb") as f:
                f.write(prefix)
                f.truncate((64 * 1024 * 1024) + 1)
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.SafetensorsReader.from_checkpoint_dir(root)

            # 2. 65 MiB safetensors header succeeds; > 100 MiB fails closed.
            hdr_len = 65 * 1024 * 1024
            hdr_prefix = b'{"mtp.w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}'
            hdr_bytes = hdr_prefix + b" " * (hdr_len - len(hdr_prefix) - 1) + b"}"
            ok_st = root / "hdr_65mib.safetensors"
            with open(ok_st, "wb") as f:
                f.write(struct.pack("<Q", hdr_len))
                f.write(hdr_bytes)
                f.write(b"\x00\x00\x00\x00")
            parsed_len, parsed_hdr = qmtp.SafetensorsReader._parse_file_header(ok_st)
            self.assertEqual(parsed_len, hdr_len)
            self.assertIn("mtp.w", parsed_hdr)

            over_st = root / "hdr_over_100mib.safetensors"
            over_len = (100 * 1024 * 1024) + 1
            with open(over_st, "wb") as f:
                f.write(struct.pack("<Q", over_len))
                f.truncate(8 + over_len)
            with self.assertRaises(qmtp.QuantizeError):
                qmtp.SafetensorsReader._parse_file_header(over_st)


if __name__ == "__main__":
    unittest.main()

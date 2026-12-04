"""Unit tests for ref/loop_adapter_ref.py, including real adapter load and EXL3 rotation parity."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ref import loop_adapter_ref as ref

REAL_CKPT = Path(
    os.environ.get("CRUCIBLE_LOOP_TEST_CKPT")
    or (Path.home() / ".cache/crucible-looped/ckpt_final.safetensors")
)


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        arr32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr32.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(hdr_bytes)))
        handle.write(hdr_bytes)
        for chunk in chunks:
            handle.write(chunk)


class TestLoopAdapterRef(unittest.TestCase):
    def test_wht128_is_symmetric_orthogonal_involution(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((5, 256)).astype(np.float32)
        y = ref.wht128_rows(ref.wht128_rows(x))
        np.testing.assert_allclose(y, x, atol=1e-6, rtol=1e-6)

    def test_exl3_lora_a_prerotation_matches_raw_activation_dot(self) -> None:
        rng = np.random.default_rng(7)
        in_dim = 6144
        rank = 16
        x = rng.standard_normal((4, in_dim)).astype(np.float32) * 0.5
        lora_a = rng.standard_normal((rank, in_dim)).astype(np.float32) * 0.05
        # EXL3 suh is a +/-1 sign vector (or general non-zero scale).
        suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(in_dim,))

        exact_direct = x @ lora_a.T
        a_rot = ref.rotate_lora_a_for_exl3_xh(lora_a, suh)

        # Exact FP32 transform parity
        xh_f32 = ref.exl3_input_transform(x, suh, fp16_round=False)
        np.testing.assert_allclose(xh_f32 @ a_rot.T, exact_direct, atol=1e-5, rtol=1e-5)

        # FP16 rounded xh parity (matches Crucible's GdnKernel / QsaKernel xh_out)
        xh_f16 = ref.exl3_input_transform(x, suh, fp16_round=True)
        np.testing.assert_allclose(xh_f16 @ a_rot.T, exact_direct, atol=2e-3, rtol=2e-3)

    def test_workspace_entry_and_cross_pass_mixer_math(self) -> None:
        hc, embd, rank = 4, 8, 4
        hc_dim = hc * embd
        rng = np.random.default_rng(123)
        anchor = rng.standard_normal((3, hc_dim)).astype(np.float32)
        m_prev = rng.standard_normal((3, hc_dim)).astype(np.float32)

        we = ref.FoldedWorkspaceEntry(
            norm_s_w=np.ones((hc_dim,), dtype=np.float32),
            norm_a_w=np.ones((hc_dim,), dtype=np.float32),
            entry_a=np.zeros((rank, 2 * hc_dim), dtype=np.float32),
            entry_b=np.zeros((hc_dim, rank), dtype=np.float32),
            gs_eff=(np.zeros((hc_dim,), dtype=np.float32),),
            gm_eff=(np.ones((hc_dim,), dtype=np.float32),),
        )
        # With gs_eff=0 and entry_a=0, workspace entry returns exact anchor.
        out = ref.workspace_entry_forward(anchor, m_prev, we, 0, hc=hc, n_embd=embd)
        np.testing.assert_allclose(out, anchor, atol=1e-6)

        mx = ref.FoldedMixer(
            norm_w=np.ones((hc_dim,), dtype=np.float32),
            mix_a=np.zeros((rank, hc_dim), dtype=np.float32),
            mix_b=np.zeros((hc_dim, rank), dtype=np.float32),
            g_eff=(np.ones((hc_dim,), dtype=np.float32),),
            dk_eff=(np.full((hc_dim,), 0.25, dtype=np.float32),),
        )
        out_m = ref.cross_pass_mixer_forward(anchor, m_prev, mx, 0, hc=hc, n_embd=embd)
        np.testing.assert_allclose(out_m, anchor * 1.25, atol=1e-6)

    def test_loop_cd_hidden_preserves_per_stream_rms(self) -> None:
        rng = np.random.default_rng(9)
        hc, embd = 4, 16
        cur = rng.standard_normal((2, hc * embd)).astype(np.float32)
        prev = rng.standard_normal((2, hc * embd)).astype(np.float32)
        out = ref.loop_cd_hidden(cur, prev, omega=0.15, hc=hc, n_embd=embd)
        rms_cur = np.sqrt(np.mean(cur.reshape(2, hc, embd) ** 2, axis=-1) + ref.RMS_EPS)
        rms_out = np.sqrt(np.mean(out.reshape(2, hc, embd) ** 2, axis=-1) + ref.RMS_EPS)
        np.testing.assert_allclose(rms_out, rms_cur, atol=1e-5)

    def test_nested_loop_config_and_folding_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            st_path = root / "tiny.safetensors"
            js_path = root / "tiny.json"
            js_path.write_text(
                json.dumps(
                    {
                        "T_max": 9,
                        "loop_config": {
                            "core_start": 2,
                            "core_end": 3,
                            "coda_lora_layers": 1,
                            "lora_alpha": 32.0,
                            "hidden_size": 8,
                            "hc_count": 4,
                            "per_pass_conditioning": True,
                            "mode": "gated_workspace",
                        },
                    }
                ),
                encoding="utf-8",
            )
            hc_dim = 32
            tensors = {
                "workspace_entry.norm_s.weight": np.ones((hc_dim,), dtype=np.float32),
                "workspace_entry.norm_a.weight": np.ones((hc_dim,), dtype=np.float32),
                "workspace_entry.entry_a": np.zeros((4, 2 * hc_dim), dtype=np.float32),
                "workspace_entry.entry_b": np.zeros((hc_dim, 4), dtype=np.float32),
                "workspace_entry.g_state_base": np.full((hc_dim,), 0.5, dtype=np.float32),
                "workspace_entry.g_mix_base": np.full((hc_dim,), 0.2, dtype=np.float32),
                "workspace_entry.g_state_pass": np.full((7, hc_dim), 0.1, dtype=np.float32),
                "workspace_entry.g_state_rem": np.full((7, hc_dim), 0.05, dtype=np.float32),
                "workspace_entry.g_mix_pass": np.zeros((7, hc_dim), dtype=np.float32),
                "workspace_entry.g_mix_rem": np.zeros((7, hc_dim), dtype=np.float32),
                "core_steps.0.mixer.norm.weight": np.ones((hc_dim,), dtype=np.float32),
                "core_steps.0.mixer.mix_a": np.zeros((4, hc_dim), dtype=np.float32),
                "core_steps.0.mixer.mix_b": np.zeros((hc_dim, 4), dtype=np.float32),
                "core_steps.0.mixer.gamma": np.ones((hc_dim,), dtype=np.float32),
                "core_steps.0.mixer.delta_kappa": np.zeros((hc_dim,), dtype=np.float32),
                "core_steps.0.layer.mlp.gate.lora_a": np.ones((16, 8), dtype=np.float32),
                "core_steps.0.layer.mlp.gate.lora_b": np.full((10, 16), 0.5, dtype=np.float32),
                "core_steps.0.layer.mlp.gate.pass_delta": np.full((7, 16), 0.25, dtype=np.float32),
                "core_steps.0.layer.mlp.gate.rem_delta": np.full((7, 16), 0.25, dtype=np.float32),
                "coda.0.mlp.gate.lora_a": np.ones((16, 8), dtype=np.float32),
                "coda.0.mlp.gate.lora_b": np.full((10, 16), 0.25, dtype=np.float32),
            }
            _write_safetensors(st_path, tensors, {"format": "alesha-v3"})
            folded = ref.load_folded_adapter(st_path, num_passes=2)
            self.assertEqual(folded.config.core_start, 2)
            self.assertEqual(folded.config.core_end, 3)
            self.assertEqual(folded.config.t_max, 9)
            # gs = 0.5 + 0.1 + 0.05 = 0.65 -> tanh(0.65)
            np.testing.assert_allclose(folded.workspace_entry.gs_eff[0], np.tanh(0.65), atol=1e-6)
            # core gate = 1 + 0.25 + 0.25 = 1.5; scale = 32/16 = 2.0; b_eff = 0.5 * 3.0 = 1.5
            np.testing.assert_allclose(folded.core_loras[(1, 2, "mlp.gate")].b_eff, 1.5, atol=1e-6)
            # coda scale = 2.0; b_eff = 0.25 * 2.0 = 0.5
            np.testing.assert_allclose(folded.coda_loras[(3, "mlp.gate")].b_eff, 0.5, atol=1e-6)

    @unittest.skipUnless(REAL_CKPT.is_file(), "real merged adapter not present in cache")
    def test_real_merged_adapter_loads_and_runs_finite(self) -> None:
        folded = ref.load_folded_adapter(REAL_CKPT, num_passes=2)
        self.assertEqual(folded.config.core_start, 16)
        self.assertEqual(folded.config.core_end, 32)
        self.assertEqual(folded.config.coda_lora_layers, 8)
        self.assertEqual(len(folded.mixers), 16)
        # 12 GDN layers * 9 targets + 4 QSA layers * 8 targets = 140 core hooks at T=2
        self.assertEqual(len(folded.core_loras), 140)
        # 6 GDN layers * 9 targets + 2 QSA layers * 8 targets = 70 coda hooks
        self.assertEqual(len(folded.coda_loras), 70)

        rng = np.random.default_rng(0)
        anchor = rng.standard_normal((2, ref.HC_DIM)).astype(np.float32) * 0.2
        m_prev = rng.standard_normal((2, ref.HC_DIM)).astype(np.float32) * 0.2
        r = ref.workspace_entry_forward(anchor, m_prev, folded.workspace_entry, 0)
        self.assertTrue(np.all(np.isfinite(r)))
        for i in range(16):
            r = ref.cross_pass_mixer_forward(r, m_prev, folded.mixers[i], 0)
        self.assertTrue(np.all(np.isfinite(r)))
        x_in = rng.standard_normal((2, ref.HIDDEN_SIZE)).astype(np.float32) * 0.2
        gate_delta = ref.lora_delta(x_in, folded.core_loras[(1, 16, "mlp.gate")])
        self.assertEqual(gate_delta.shape, (2, 512))
        self.assertTrue(np.all(np.isfinite(gate_delta)))
        self.assertGreater(float(np.linalg.norm(gate_delta)), 0.0)


if __name__ == "__main__":
    unittest.main()

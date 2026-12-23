"""CPU tests for tools/qwen4_heretic_sidecar.py (Qwen4 Heretic delta to a CRUCIBLE_ABLATE sidecar)."""
import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "qwen4_heretic_sidecar", pathlib.Path(__file__).resolve().parents[1] / "tools/qwen4_heretic_sidecar.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

RNG = np.random.default_rng(20261204)


def rank1(out_dim, in_dim, scale=3.0, noise=0.0, rank=4):
    """LoRA factors B [out, rank], A [rank, in] whose product is rank 1 plus optional small noise."""
    u = RNG.standard_normal(out_dim)
    v = RNG.standard_normal(in_dim)
    B = np.zeros((out_dim, rank))
    A = np.zeros((rank, in_dim))
    B[:, 0] = scale * u / np.linalg.norm(u)
    A[0] = v / np.linalg.norm(v)
    if noise:
        B[:, 1:] = noise * RNG.standard_normal((out_dim, rank - 1))
        A[1:] = RNG.standard_normal((rank - 1, in_dim)) / np.sqrt(in_dim)
    return B, A


class PairMathTests(unittest.TestCase):
    def test_input_pair_reproduces_a_rank1_delta(self):
        B, A = rank1(8, 16)
        a, b = TOOL.input_pair(B, A)
        self.assertAlmostEqual(np.linalg.norm(a), 1.0, places=12)
        self.assertGreater(a[np.argmax(np.abs(a))], 0)  # sign rule: the largest read component is positive
        for _ in range(4):
            x = RNG.standard_normal(16)
            np.testing.assert_allclose(B @ A @ x, -b * (a @ x), atol=1e-12)

    def test_output_pair_reads_through_the_projection(self):
        W = RNG.standard_normal((8, 4))  # [out, in], full column rank
        B, A = rank1(8, 4)
        a, b, residual = TOOL.output_pair(B, A, W)
        self.assertLess(residual, 1e-12)
        self.assertAlmostEqual(np.linalg.norm(a), 1.0, places=12)
        for _ in range(4):
            mid = RNG.standard_normal(4)
            y = W @ mid
            np.testing.assert_allclose((W + B @ A) @ mid, y - b * (a @ y), atol=1e-12)

    def test_output_pair_refuses_a_read_outside_the_row_space(self):
        W = RNG.standard_normal((4, 16))  # wide: y keeps a 4-dimensional part of x
        B, A = rank1(4, 16)
        with self.assertRaisesRegex(TOOL.SidecarError, "row space"):
            TOOL.output_pair(B, A, W)

    def test_routed_pair_matches_every_expert(self):
        r = RNG.standard_normal(8)
        r /= np.linalg.norm(r)
        experts = RNG.standard_normal((3, 8, 5))
        A = -TOOL.ROUTED_W * np.einsum("h,ehi->ei", r, experts)
        a, b = TOOL.routed_pair(r[:, None], A)
        for e in range(3):
            x = RNG.standard_normal(5)
            y = experts[e] @ x
            merged = (experts[e] + np.outer(r, A[e])) @ x
            np.testing.assert_allclose(merged, y - b * (a @ y), atol=1e-12)

    def test_routed_pair_refuses_a_direction_that_is_not_unit(self):
        with self.assertRaisesRegex(TOOL.SidecarError, "unit"):
            TOOL.routed_pair(np.full((8, 1), 0.5), np.zeros((2, 5)))

    def test_moe_write_contract_equals_separate_edits(self):
        h = 8
        y_r, y_s = RNG.standard_normal(h), RNG.standard_normal(h)
        g = 0.37
        a_r = RNG.standard_normal(h); a_r /= np.linalg.norm(a_r)
        a_s = RNG.standard_normal(h); a_s /= np.linalg.norm(a_s)
        b_r, b_s = 0.07 * a_r, RNG.standard_normal(h) * 4
        target = (y_r - b_r * (a_r @ y_r)) + g * (y_s - b_s * (a_s @ y_s))
        got = TOOL.moe_write_ref(y_r + g * y_s, y_s, g, (a_r, b_r), (a_s, b_s))
        np.testing.assert_allclose(got, target, atol=1e-12)

    def test_one_combined_pair_cannot_carry_orthogonal_edits(self):
        # The routed and shared write vectors of the real delta are almost orthogonal (|cos| <= 0.06).
        h = 8
        e = np.eye(h)
        routed, shexp = (e[0], 0.07 * e[0]), (e[1], 5.0 * e[1])
        y_r, y_s, g = e[0] + e[2], e[1] + e[3], 0.5
        target = TOOL.moe_write_ref(y_r + g * y_s, y_s, g, routed, shexp)
        y = y_r + g * y_s
        for a, b in (routed, shexp):
            self.assertGreater(np.linalg.norm(y - b * (a @ y) - target), 1e-3)


def zeros(self, url, out, start=None, end=None, timeout=600, limit=None, rate=None):
    """Http.download that serves zero bytes (no network)."""
    assert url.startswith("https://") and rate == 60_000_000 and limit == end - start + 1
    out.write(bytes(limit))
    return 206, limit


class FetchBaseTests(unittest.TestCase):
    def fetch(self, tmp, pin=None):
        from crucible_cli import http, sidecars
        out = pathlib.Path(tmp) / "base" / "qwen4-base-shared-down.safetensors"
        err = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(http.Http, "download", zeros))
            if pin:
                stack.enter_context(mock.patch.object(sidecars, "QWEN4_BASE_SHA256", pin))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(err))
            rc = TOOL.main(["fetch-base", str(out)])
        return rc, out, err.getvalue()

    def test_a_corrupted_download_leaves_no_file(self):
        # L2 of the 2026-12-05 review: fetch-base wrote the file before it checked the sha256.
        with tempfile.TemporaryDirectory() as tmp:
            rc, out, err = self.fetch(tmp)
            self.assertEqual(rc, 1)
            self.assertIn("does not have the pinned sha256", err)
            self.assertFalse(out.exists())
            self.assertEqual(list(out.parent.iterdir()) if out.parent.exists() else [], [])

    def test_a_good_download_is_renamed_into_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            # The expected bytes: the served tensors with the metadata that fetch-base writes.
            want = TOOL.safetensors_raw_bytes(
                [(name, "BF16", [TOOL.HIDDEN, TOOL.MOE_INTER], bytes(TOOL.HIDDEN * TOOL.MOE_INTER * 2))
                 for name in TOOL.base_names()],
                {"source": f"{TOOL.BASE_REPO}@{TOOL.BASE_REVISION}", "tool": TOOL.TOOL})
            rc, out, err = self.fetch(tmp, pin=hashlib.sha256(want).hexdigest())
            self.assertEqual((rc, err), (0, ""))
            self.assertEqual(out.read_bytes(), want)
            self.assertEqual([p.name for p in out.parent.iterdir()], [out.name])


class MissingNumpyTests(unittest.TestCase):
    def test_a_missing_numpy_gives_a_message_not_a_traceback(self):
        script = ("import runpy, sys; sys.modules['numpy'] = None; "
                  "sys.argv = ['tool', 'convert', 'd', 'b', 'o', '--pack', 'fp8']; "
                  f"runpy.run_path({str(pathlib.Path(TOOL.__file__))!r}, run_name='__main__')")
        done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("needs the Python package numpy", done.stderr)
        self.assertNotIn("Traceback", done.stderr)


class SidecarFileTests(unittest.TestCase):
    def synthetic(self, layers=(20, 23)):
        """A delta in the davetha layout for two layers and the matching base shared-expert weights."""
        H, I, X = TOOL.HIDDEN, TOOL.MOE_INTER, TOOL.ATTN_IN
        delta, base = {}, {}
        p = "model.language_model.layers."
        for layer in layers:
            r = RNG.standard_normal(H); r /= np.linalg.norm(r)
            delta[f"{p}{layer}.mlp.experts.down_proj.lora_B"] = r[:, None].astype(np.float32)
            delta[f"{p}{layer}.mlp.experts.down_proj.lora_A"] = (0.01 * RNG.standard_normal((4, I))).astype(np.float32)
            B, A = rank1(H, I, scale=8.0, noise=0.05, rank=6)
            delta[f"{p}{layer}.mlp.shared_expert.down_proj.weight.lora_B"] = B.astype(np.float32)
            delta[f"{p}{layer}.mlp.shared_expert.down_proj.weight.lora_A"] = A.astype(np.float32)
            base[f"{p}{layer}.mlp.shared_expert.down_proj.weight"] = RNG.standard_normal((H, I)).astype(np.float32)
        B, A = rank1(H, X, scale=20.0, rank=6)
        delta[f"{p}{layers[1]}.self_attn.o_proj.weight.lora_B"] = B.astype(np.float32)
        delta[f"{p}{layers[1]}.self_attn.o_proj.weight.lora_A"] = A.astype(np.float32)
        return delta, base

    def test_sites_have_the_expected_keys_order_and_shapes(self):
        delta, base = self.synthetic()
        tensors, report = TOOL.sidecar_tensors(delta, base)
        names = [n for n, _ in tensors]
        p = "model.language_model.layers."
        self.assertEqual(names, [
            f"{p}20.abl_routed.a", f"{p}20.abl_routed.b", f"{p}20.abl_shexp.a", f"{p}20.abl_shexp.b",
            f"{p}23.abl_attn_in.a", f"{p}23.abl_attn_in.b",
            f"{p}23.abl_routed.a", f"{p}23.abl_routed.b", f"{p}23.abl_shexp.a", f"{p}23.abl_shexp.b"])
        shapes = {n: v.shape for n, v in tensors}
        self.assertEqual(shapes[f"{p}23.abl_attn_in.a"], (TOOL.ATTN_IN,))
        self.assertEqual(shapes[f"{p}23.abl_attn_in.b"], (TOOL.HIDDEN,))
        for n, v in tensors:
            self.assertEqual(v.dtype, np.float32)
            if n.endswith(".a"):
                self.assertAlmostEqual(float(np.linalg.norm(v.astype(np.float64))), 1.0, places=5)
        self.assertEqual(sorted(report), ["L20.routed", "L20.shexp", "L23.attn_in", "L23.routed", "L23.shexp"])
        self.assertLess(report["L23.attn_in"]["rank1_rel_err"], 1e-6)
        self.assertGreater(report["L20.shexp"]["rank1_rel_err"], 0.0)

    def test_shexp_site_reproduces_the_merged_shared_output(self):
        # M2 of the 2026-12-04 review: an input_pair in place of the output_pair for the shared expert passed every
        # other test. The site must act on the shared output y_s = W m as the merged weight W + B A does.
        H, I = TOOL.HIDDEN, TOOL.MOE_INTER
        p = "model.language_model.layers."
        delta, base = self.synthetic()
        module = f"{p}20.mlp.shared_expert.down_proj.weight"
        B, A = rank1(H, I, scale=8.0)
        delta[module + ".lora_B"], delta[module + ".lora_A"] = B.astype(np.float32), A.astype(np.float32)
        tensors = dict(TOOL.sidecar_tensors(delta, base)[0])
        a = tensors[f"{p}20.abl_shexp.a"].astype(np.float64)
        b = tensors[f"{p}20.abl_shexp.b"].astype(np.float64)
        self.assertEqual((a.shape, b.shape), ((H,), (H,)))
        W = base[module].astype(np.float64)
        dW = delta[module + ".lora_B"].astype(np.float64) @ delta[module + ".lora_A"].astype(np.float64)
        for _ in range(4):
            m = RNG.standard_normal(I)
            ys = W @ m
            edit = dW @ m
            self.assertLess(np.linalg.norm((ys - b * (a @ ys)) - (ys + edit)) / np.linalg.norm(edit), 1e-4)

    def test_bytes_are_deterministic_and_parse_back(self):
        delta, base = self.synthetic()
        tensors, _ = TOOL.sidecar_tensors(delta, base)
        meta = TOOL.sidecar_metadata("fp8")
        one = TOOL.safetensors_bytes(tensors, meta)
        self.assertEqual(one, TOOL.safetensors_bytes(tensors, meta))
        got_meta, got = TOOL.read_safetensors(one)
        self.assertEqual(got_meta["format"], TOOL.FORMAT)
        self.assertEqual(got_meta["pack"], "fp8")
        self.assertEqual(list(got), [n for n, _ in tensors])
        for n, v in tensors:
            np.testing.assert_array_equal(got[n], v)

    def test_grid_rounding_is_idempotent(self):
        v = RNG.standard_normal(64) * 3
        g = TOOL.on_grid(v)
        np.testing.assert_array_equal(g, TOOL.on_grid(g.astype(np.float64)))
        self.assertTrue(np.all(np.abs(g - v) <= TOOL.GRID / 2 + np.abs(v) * 2.0 ** -24))

    def test_identity_zeroes_every_b_and_keeps_every_a(self):
        delta, base = self.synthetic()
        tensors, _ = TOOL.sidecar_tensors(delta, base)
        ident = TOOL.identity_tensors(tensors)
        for (n, v), (n2, w) in zip(tensors, ident):
            self.assertEqual(n, n2)
            if n.endswith(".b"):
                self.assertFalse(np.any(w))
            else:
                np.testing.assert_array_equal(v, w)

    def test_bf16_reader_widens_exactly(self):
        raw = np.array([0x3F80, 0xBF00, 0x0001], dtype="<u2")
        data = TOOL.safetensors_raw_bytes([("w", "BF16", [3], raw.tobytes())], {})
        _, got = TOOL.read_safetensors(data)
        np.testing.assert_array_equal(got["w"], np.array([1.0, -0.5, np.float32(2.0 ** -133)], dtype=np.float32))

    def test_refuses_an_output_inside_the_repository(self):
        with self.assertRaisesRegex(TOOL.SidecarError, "inside the repository"):
            TOOL.refuse_in_repo(TOOL.REPO_ROOT / "build" / "x.safetensors")

    def test_convert_refuses_a_delta_that_is_not_the_pinned_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "delta.safetensors"
            bad.write_bytes(TOOL.safetensors_raw_bytes([], {}))
            base = pathlib.Path(tmp) / "base.safetensors"
            base.write_bytes(TOOL.safetensors_raw_bytes([], {}))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = TOOL.main(["convert", str(bad), str(base), str(pathlib.Path(tmp) / "out"), "--pack", "fp8"])
            self.assertEqual(rc, 1)
            self.assertIn("not the pinned davetha delta", err.getvalue())
            self.assertFalse((pathlib.Path(tmp) / "out").exists())

    def write_inputs(self, tmp):
        """Synthetic delta and base files, with the input and output pins patched to their sha256."""
        delta, base = self.synthetic()
        delta_bytes = TOOL.safetensors_bytes(list(delta.items()), {})
        base_bytes = TOOL.safetensors_bytes(list(base.items()), {})
        delta_path, base_path = pathlib.Path(tmp) / "delta.safetensors", pathlib.Path(tmp) / "base.safetensors"
        delta_path.write_bytes(delta_bytes)
        base_path.write_bytes(base_bytes)
        tensors, _ = TOOL.sidecar_tensors(TOOL.read_safetensors(delta_bytes)[1], TOOL.read_safetensors(base_bytes)[1])
        pins = {
            ("fp8", False): TOOL.safetensors_bytes(tensors, TOOL.sidecar_metadata("fp8")),
            ("fp8", True): TOOL.safetensors_bytes(TOOL.identity_tensors(tensors), TOOL.sidecar_metadata("fp8", True)),
            ("fp8", "routed"): TOOL.safetensors_bytes(TOOL.routed_only(tensors),
                                                      TOOL.sidecar_metadata("fp8", variant="routed-only")),
        }
        patches = contextlib.ExitStack()
        patches.enter_context(mock.patch.object(TOOL, "DELTA_SHA256", hashlib.sha256(delta_bytes).hexdigest()))
        patches.enter_context(mock.patch.object(TOOL, "BASE_SHA256", hashlib.sha256(base_bytes).hexdigest()))
        patches.enter_context(mock.patch.dict(TOOL.OUTPUT_SHA256,
                                              {k: hashlib.sha256(v).hexdigest() for k, v in pins.items()}))
        return delta_path, base_path, patches

    def test_convert_replaces_links_and_never_writes_through_them(self):
        # H1 of the 2026-12-23 review: the identity file was written through a link.
        for extra in ([], ["--sidecar-only"]):
            with tempfile.TemporaryDirectory() as tmp:
                delta_path, base_path, patches = self.write_inputs(tmp)
                out, victim = pathlib.Path(tmp) / "out", pathlib.Path(tmp) / "victim"
                out.mkdir()
                victim.write_bytes(b"mine")
                names = [f"qwen4-heretic-{kind}-fp8.safetensors" for kind in ("davetha", "identity")]
                for name in names:
                    (out / name).symlink_to(victim)
                with patches, contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(TOOL.main(["convert", str(delta_path), str(base_path), str(out), "--pack", "fp8", *extra]), 0)
                self.assertEqual(victim.read_bytes(), b"mine")
                self.assertEqual([(out / name).is_symlink() for name in names], [False, bool(extra)])
                self.assertEqual(sorted(p.name for p in out.iterdir()), names, "no temporary file")

    def test_sidecar_only_leaves_out_the_identity_file(self):
        self.assertEqual(self.run_convert(["--sidecar-only"]), (0, ["qwen4-heretic-davetha-fp8.safetensors"]))

    def run_convert(self, extra):
        with tempfile.TemporaryDirectory() as tmp:
            delta_path, base_path, patches = self.write_inputs(tmp)
            out = pathlib.Path(tmp) / "out"
            with patches, contextlib.redirect_stdout(io.StringIO()):
                rc = TOOL.main(["convert", str(delta_path), str(base_path), str(out), "--pack", "fp8", *extra])
            return rc, sorted(p.name for p in out.iterdir())

    def test_convert_writes_only_the_release_files_by_default(self):
        # L1 of the 2026-12-05 review: a release engine refuses the routed-only file; it is a test pin only.
        rc, names = self.run_convert([])
        self.assertEqual(rc, 0)
        self.assertEqual(names, ["qwen4-heretic-davetha-fp8.safetensors", "qwen4-heretic-identity-fp8.safetensors"])

    def test_convert_writes_the_routed_only_file_with_test_files(self):
        rc, names = self.run_convert(["--test-files"])
        self.assertEqual(rc, 0)
        self.assertEqual(names, ["qwen4-heretic-davetha-fp8.safetensors", "qwen4-heretic-identity-fp8.safetensors",
                                 "qwen4-heretic-routed-only-fp8.safetensors"])

    def test_every_output_is_pinned_in_the_engine(self):
        header = (TOOL.REPO_ROOT / "engine/layers/ablation.h").read_text()
        want = [(p, i) for p in TOOL.PACKS for i in (False, True)] + [("fp8", "routed")]
        self.assertEqual(sorted(TOOL.OUTPUT_SHA256, key=str), sorted(want, key=str))
        def table(name):
            start = header.index(f"inline constexpr AblationPin {name}[] = {{")
            return header[start:header.index("\n};", start)]
        release, test_only = table("kAblationPins"), table("kAblationTestPins")
        for (pack, identity), sha in TOOL.OUTPUT_SHA256.items():
            _, expert_k, head_k = TOOL.PACKS[pack]
            # The routed-only file is a partial ablation for the KL reference: test pins only, never the release list.
            text, other = (test_only, release) if identity == "routed" else (release, test_only)
            # The pin line: {"<sha>", "<source>", expert_k, head_k}
            at = text.find(f'"{sha}"')
            self.assertGreater(at, 0, f"{pack} identity={identity}: sha256 not in its pin table")
            self.assertNotIn(sha, other)
            self.assertIn(f"{expert_k}, {head_k}}}", text[at:at + 400])

    def test_every_pack_has_a_pin_geometry(self):
        self.assertEqual(TOOL.PACKS["408"][1:], (4, 6))
        self.assertEqual(TOOL.PACKS["505"][1:], (5, 8))
        self.assertEqual(TOOL.PACKS["fp8"][1:], (0, 0))


if __name__ == "__main__":
    unittest.main()

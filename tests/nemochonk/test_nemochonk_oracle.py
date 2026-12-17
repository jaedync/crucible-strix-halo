"""Run on a CPU with `python tests/nemochonk/test_nemochonk_oracle.py` and PyTorch.

The fixtures use synthetic data only. They do not need vLLM or model files.
"""
from __future__ import annotations

import hashlib
import math
import unittest

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch" or __name__ == "__main__":
        raise
    raise unittest.SkipTest("The NemoChonk oracle needs PyTorch") from exc

if __package__:
    from . import nemochonk_oracle as o
else:
    import nemochonk_oracle as o


def setUpModule():
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_previous_threads)


def exact(actual, expected, *, equal_nan=False):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=equal_nan)


def e2m1(code):
    exponent, fraction = divmod(code & 7, 2)
    value = math.ldexp(2 + fraction, exponent - 2) if exponent else fraction / 2
    return -value if code & 8 else value


def e4m3fn(code):
    if code & 127 == 127:
        return math.nan
    exponent, fraction = divmod(code & 127, 8)
    value = math.ldexp(8 + fraction, exponent - 10) if exponent else fraction / 512
    return -value if code & 128 else value


def mx_input(x):
    """Independent block arithmetic for a BF16 activation."""
    blocks = x.bfloat16().float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(peak / 448)).clamp(-127, 127))
    rounded = (blocks / scale).to(torch.float8_e4m3fn).float()
    return (rounded * scale).flatten(-2)


class Formats(unittest.TestCase):
    def test_pinned_text_layout_without_allocating_weights(self):
        # The four safetensors headers at 9cd610c3f4de49ebdaed5ca745acee74757713d6
        # give this digest after removing the 276 vision and projector tensors.
        cfg = o.TinyConfig(
            dim=3072, vocab_size=262144, n_heads=16, index_heads=4, index_topk=2048,
            gdp_heads=24, key_dim=128, value_dim=64, dense_dim=12288,
            latent_dim=768, expert_dim=4096, experts=512, topk=10,
            pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        )
        layout = o.text_layout(cfg)
        self.assertEqual(len(layout), 60585)
        labels = {torch.uint8: "U8", torch.float32: "F32", torch.bfloat16: "BF16"}
        digest = hashlib.sha256()
        for name, (shape, dtype) in sorted(layout.items()):
            row = f"{name} {labels[dtype]} {' '.join(map(str, shape))}\n"
            digest.update(row.encode("ascii"))
        self.assertEqual(digest.hexdigest(),
                         "f922bce688124618b59643d4f23762fd63da8889282cf9dfd0000adc5eb152e4")

    def test_packed_fp4_every_byte_and_scale_boundary(self):
        packed = torch.arange(256).byte().view(2, 128)
        scales = torch.arange(119, 135).byte().view(2, 8)
        expected = [math.ldexp(e2m1(code), byte // 16 - 8)
                    for byte in range(256) for code in (byte % 16, byte // 16)]
        actual = o.dequant_mxfp4(packed, scales)
        fixture = torch.tensor(expected).view(2, 256)
        exact(actual, fixture)
        exact(actual.signbit(), fixture.signbit())
        edge = torch.tensor([[0, 127, 254, 255]], dtype=torch.uint8)
        actual = o.dequant_mxfp4(torch.full((1, 64), 0x22, dtype=torch.uint8), edge)
        exact(actual[0, ::32], torch.tensor([2.0**-127, 1.0, 2.0**127, math.nan]), equal_nan=True)

    def test_fp8_every_byte_and_both_scale_formats(self):
        raw = torch.arange(256).byte().view(4, 64)
        exponents = torch.arange(123, 131).byte().view(4, 2)
        expected = torch.tensor([math.ldexp(e4m3fn(i), i // 32 - 4)
                                 for i in range(256)]).view_as(raw)
        for scales in (exponents, torch.exp2(exponents.float() - 127)):
            actual = o.dequant_mxfp8(raw, scales)
            exact(actual, expected, equal_nan=True)
            finite = expected.isfinite()
            exact(o.quant_mxfp8(expected.bfloat16(), scales)[finite], raw[finite])

    def test_fp8_on_disk_scales_saturation_and_halfway_cases(self):
        source = torch.tensor([1.0625, 1.1875, -480, 500, 2**-10, 3 * 2**-10, 0, -0.])
        weight = source.repeat(2, 4).bfloat16()
        scales = torch.tensor([[1.0], [0.5]])
        raw = o.quant_mxfp8(weight, scales)
        exact(raw[0, :8], torch.tensor([0x38, 0x3a, 0xfe, 0x7e, 0, 2, 0, 128]).byte())
        expected = (weight.float() / scales).clamp(-448, 448).to(torch.float8_e4m3fn)
        exact(raw, expected.view(torch.uint8))
        x = torch.linspace(-1.2, 1.3, 96).view(3, 32)
        exact(o.linear(x, weight, scales), mx_input(x) @ (expected.float() * scales).T)
        exact(o.linear(x, raw, scales), o.linear(x, weight, scales))
        exact(o.linear(x, weight), x.bfloat16().float() @ weight.float().T)
        for invalid in (0.0, -1.0, 0.75, math.inf, math.nan):
            with self.assertRaises(ValueError):
                o.quant_mxfp8(weight, torch.full_like(scales, invalid))

    def test_dynamic_activation_rounds_to_bf16_first(self):
        x = torch.zeros(2, 64)
        x[0, 32:35] = torch.tensor([448.0, 17.001, -17.001])
        x[1, 0], x[1, 32] = 448.5, 449.01
        raw, scales = o.quant_act(x)
        exact(scales, torch.tensor([[0, 127], [127, 128]]).byte())
        y = o.dequant_mxfp8(raw, scales)
        exact(y, mx_input(x))
        exact(y[0, 33:35], torch.tensor([16., -16.]))
        exact(o.bf16(torch.tensor([257., 259., -257., -259.])),
              torch.tensor([256., 260., -256., -260.]))

    def test_fp8_cache_zero_and_two_distinct_scales_per_head(self):
        x = torch.zeros(2, 256)
        x[0, 128] = torch.nextafter(torch.tensor(448.), torch.tensor(449.))
        x[1, :3] = torch.tensor([-448., 1.0625, 1.1875])
        x[1, 128] = 896
        raw, scale = o.fp8_cache(x)
        exact(scale, torch.tensor([[0., 2.], [1., 2.]]))
        self.assertTrue(raw[0, :128].eq(0).all())
        exact(raw[1, :3], torch.tensor([254, 56, 58]).byte())
        self.assertEqual(raw[0, 128].item(), 118)
        self.assertEqual(raw[1, 128].item(), 126)

    def test_invalid_blocks_do_not_fall_back_to_dense(self):
        packed = torch.zeros(4, 16, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            o.dequant_mxfp4(packed, torch.ones(4, 2, dtype=torch.uint8))
        with self.assertRaises(ValueError):
            o.linear(torch.zeros(2, 16), packed)
        with self.assertRaises(ValueError):
            o.TinyConfig(experts=1, topk=2)

    def test_expert_quantizes_both_gemvs(self):
        rng = torch.Generator().manual_seed(42)
        x = torch.randn(4, 32, generator=rng) * 5
        first = torch.randint(256, (64, 16), generator=rng).byte()
        second = torch.randint(256, (32, 32), generator=rng).byte()
        s1 = torch.randint(122, 125, (64, 1), generator=rng).byte()
        s2 = torch.randint(120, 123, (32, 2), generator=rng).byte()
        a, b = o.dequant_mxfp4(first, s1), o.dequant_mxfp4(second, s2)
        pre = mx_input(x) @ a.T
        clamped = (16 * torch.tanh(pre.bfloat16().float() / 16)).bfloat16()
        act = clamped.clamp_min(0).square().float()
        expected = mx_input(act) @ b.T
        exact(o.linear(x, first, s1), pre)
        exact(o.relu2(pre.bfloat16()).float(), act)
        exact(o.linear(act, second, s2), expected)
        self.assertFalse(torch.equal(pre, x.bfloat16().float() @ a.T))
        self.assertFalse(torch.equal(expected, act @ b.T))
        self.assertFalse(torch.equal(act, o.bf16(o.relu2(o.bf16(pre)))))


class Equations(unittest.TestCase):
    def test_wide_retention_write_and_unnormalized_read(self):
        x = torch.arange(24).view(2, 3, 4).float() - 8
        delta = torch.arange(8).view(2, 4).float() / 3
        write = torch.logit(torch.tensor([0.25, 0.5, 0.75]))
        keep = torch.logit(torch.tensor([0.8, 0.1, 0.5]))
        y = o.wide_write(x, delta, write, keep)
        a = 0.98 * x[:, 0] + 0.5 * delta
        b = 0.91 * x[:, 1] + delta
        c = 0.95 * x[:, 2] + 1.5 * delta
        torch.testing.assert_close(y, torch.stack((a, b, c), 1))
        mixed = o.wide_read(y, write)
        torch.testing.assert_close(mixed, 0.25 * a + 0.5 * b + 0.75 * c)
        gain = torch.tensor([0.7, -1., 0.1, 2.])
        torch.testing.assert_close(o.rms(mixed, gain), F.rms_norm(mixed, (4,), gain, 1e-5))

    def test_gdp_affine_householder_product(self):
        rng = torch.Generator().manual_seed(915)
        q = torch.randn(5, 2, 7, generator=rng)
        k = torch.randn(5, 2, 3, 7, generator=rng)
        v = torch.randn(5, 2, 3, 4, generator=rng)
        q[1, 1] *= 1e-4
        k[3, 0, 1] = 0
        a = torch.tensor([-1.3, 0.35])
        dt = torch.tensor([-1.1, 0.4])
        decay = torch.randn(5, 2, generator=rng)
        g = o.log_decay(decay, a, dt)
        beta = torch.randn(5, 2, 3, generator=rng).sigmoid()
        initial = torch.randn(2, 4, 7, generator=rng)
        s = initial.double()
        expected = []
        for t in range(len(q)):
            s *= torch.pow(1 + (decay[t] + dt).double().exp(), -a.double().exp())[:, None, None]
            for j in range(3):
                u = k[t, :, j].double()
                u = u / (u.square().sum(-1, keepdim=True) + 1e-6).sqrt()
                row = u[:, None, :] * beta[t, :, j, None, None]
                transform = torch.eye(7) - u[:, :, None] @ row
                s = s @ transform + v[t, :, j, :, None].double() @ row
            normalized = F.normalize(torch.cat((q[t].double(), torch.full((2, 1), 0.001)), -1))
            expected.append((s @ normalized[:, :-1, None]).squeeze(-1) / math.sqrt(7))
        out, state = o.gdp(q, k, v, g, beta, initial)
        torch.testing.assert_close(out, torch.stack(expected).float(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(state, s.float(), rtol=1e-5, atol=1e-6)
        _, prefix = o.gdp(q[:2], k[:2], v[:2], g[:2], beta[:2], initial)
        tail, final = o.gdp(q[2:], k[2:], v[2:], g[2:], beta[2:], prefix)
        exact(tail, out[2:])
        exact(final, state)

    def test_causal_convolution_retains_unactivated_history(self):
        history = torch.arange(9).view(3, 3).float() - 4
        x = torch.arange(15).view(5, 3).float() / 4
        kernel = torch.arange(12).view(3, 4).float() / 7 - 1
        full = torch.cat((history, x))
        expected = F.conv1d(full.T.unsqueeze(0), kernel[:, None], groups=3)
        y, cache = o.causal_conv(x, kernel, history)
        torch.testing.assert_close(y, F.silu(expected[0].T))
        exact(cache, x[-3:])
        _, partial = o.causal_conv(x[:1], kernel, history)
        exact(partial, full[1:4])

    def test_dsa_signed_weights_ties_causality_and_padding(self):
        q = torch.eye(2).expand(4, -1, -1)
        k = torch.tensor([[2., -1.], [3., 4.], [2., 0.], [1., 1.]])
        weight = torch.tensor([[2., -1.], [2., -1.], [2., -1.], [-1., 2.]])
        scores = o.dsa_scores(q, k, weight)
        exact(scores, torch.tensor([[2., 1., 2., 0.5]] * 3 + [[-1., 2.5, -1., 0.5]]))
        exact(o.causal_topk(scores, 2), torch.tensor([[0, -1], [0, 1], [0, 2], [1, 3]]))
        exact(o.causal_topk(scores[2:], 1), torch.tensor([[0], [1]]))
        exact(o.causal_topk(scores[:1, :1], 3), torch.tensor([[0, -1, -1]]))

    def test_index_weights_round_before_signed_cancellation(self):
        q = torch.zeros(1, 4, 128)
        q[0, 0, 0], q[0, 1, 0] = 1., 7.
        k = torch.zeros(2049, 128)
        k[-1, 0] = 1.125
        scores = o.dsa_scores(q, k, torch.tensor([[7., -1., 0., 0.]]))
        self.assertEqual(scores[0, -1].item(), 2.0 ** -25)
        self.assertEqual(o.causal_topk(scores, 2048)[0, -1].item(), 2048)

    def test_sparse_mqa_matches_masked_dense_attention(self):
        rng = torch.Generator().manual_seed(92)
        q = torch.randn(5, 3, 8, generator=rng)
        k = torch.randn(5, 8, generator=rng)
        v = torch.randn(5, 7, generator=rng)
        ids = torch.tensor([[0, -1, -1], [0, 1, -1], [0, 2, -1], [0, 1, 3], [1, 2, 4]])
        mask = (torch.arange(5) == ids[:, :, None]).any(1)
        expected = F.scaled_dot_product_attention(q.transpose(0, 1), k[None], v[None], mask)
        torch.testing.assert_close(o.sparse_mqa(q, k, v, ids), expected.transpose(0, 1))

    def test_nano_index_and_route_cutoffs(self):
        scores = torch.zeros(1, 2050)
        scores[0, -1] = 1
        exact(o.causal_topk(scores, 2048)[0], torch.cat((torch.arange(2047), torch.tensor([2049]))))
        bias = torch.zeros(512)
        bias[-1] = 1
        ids, weights = o.route(torch.zeros(1, 512), bias, 10)
        exact(ids[0], torch.tensor([511, 0, 1, 2, 3, 4, 5, 6, 7, 8]))
        torch.testing.assert_close(weights, torch.full((1, 10), 0.316))
        with self.assertRaises(ValueError):
            o.route(scores, torch.zeros(2050), 0)

    def test_topk_uses_bias_only_for_selection(self):
        logits = torch.tensor([[1., 1., 1 / 3, 3.]]).log()
        bias = torch.tensor([0., 0., 0.5, -0.5])
        ids, weights = o.route(logits, bias, 2)
        exact(ids, torch.tensor([[2, 0]]))
        torch.testing.assert_close(weights, torch.tensor([[3.16 / 3, 6.32 / 3]]))
        x = torch.tensor([-300., -0.1, 0., 1., 16., 500.])
        expected = [max(0, 16 * math.tanh(z / 16))**2 for z in x.tolist()]
        torch.testing.assert_close(o.relu2(x), torch.tensor(expected))


def native_norm(x, weight):
    # Native RMSNorm multiplies by the learned gain after the cast.
    unit = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-5)
    return (unit.bfloat16() * weight).float()


class TinyTextModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = o.TinyModel()
        cls.w = cls.model.weights
        cls.cfg = cls.model.config
        cls.tokens = torch.tensor([2, 13, 5, 11, 29, 7])

    def test_transport_layout_matches_hybrid_sublayers(self):
        self.assertEqual(self.cfg.pattern, "M-M*EME")
        self.assertIn("layers.1.ffn.ffn.w1.qscale_weight", self.w)
        self.assertIn("layers.2.attention.wo_gate.weight", self.w)
        self.assertNotIn("layers.2.attention.wq.qscale_weight", self.w)
        self.assertIn("layers.3.attention.indexer.wq_b.qscale_weight", self.w)
        self.assertIn("layers.3.gate.weight", self.w)
        self.assertIn("layers.5.shortcut_moe_reader.read_logit", self.w)
        self.assertFalse(any(k.startswith(("layers.4.", "layers.6.")) for k in self.w))
        self.assertEqual(self.w["layers.3.experts.1.w1.weight"].dtype, torch.uint8)
        self.assertEqual(self.w["mtp_linear.weight"].dtype, torch.bfloat16)
        self.assertEqual(self.w["mtp_linear.qscale_weight"].dtype, torch.float32)
        self.assertEqual(self.w["mtp_layers.0.router_biases"].dtype, torch.float32)

    def test_gdp_projection_gate_precedes_per_head_rms(self):
        x = self.w["tok_embeddings.weight"][self.tokens].float()
        w = self.w
        pre = "layers.0.attention."
        heads = self.cfg.gdp_heads

        def proj(leaf):
            return o.bf16(x @ w[pre + leaf + ".weight"].float().T)

        raw = torch.cat([proj("w" + s) for s in "qkv"], -1)
        kernel = torch.cat([w[pre + s + "_conv1d.weight"] for s in "qkv"]).float()
        conv = F.conv1d(F.pad(raw.T, (3, 0)), kernel[:, None], groups=len(kernel))
        q, k, v = o.bf16(F.silu(conv.T)).split([proj("w" + s).shape[-1] for s in "qkv"], -1)
        q = q.reshape(len(x), heads, -1)
        k, v = (z.reshape(len(x), heads, 3, -1) for z in (k, v))
        decay = o.log_decay(proj("w_decay"), w[pre + "decay.A_log"], w[pre + "decay.dt_bias"])
        beta = proj("w_beta").reshape(len(x), heads, 3).sigmoid()
        start = x.new_zeros(heads, v.shape[-1], q.shape[-1])
        out, state = o.gdp(q, k, v, decay, beta, start)
        gate = F.silu(proj("wo_gate").reshape_as(out))
        gated = F.rms_norm(o.bf16(out) * gate, (v.shape[-1],), eps=1e-5)
        z = o.bf16(gated.flatten(1) * w[pre + "o_norm.weight"])
        expected = o.bf16(z @ w[pre + "wo.weight"].float().T)
        actual, cache = self.model.gdp_layer("layers.0", x)
        exact(actual, expected)
        exact(cache.history, raw[-3:].bfloat16())
        torch.testing.assert_close(cache.recurrent, state)

    def test_moe_latent_norm_after_reduction_and_separate_shortcut(self):
        x = self.w["tok_embeddings.weight"][self.tokens].float()
        shared_x = x.flip(0)
        w = self.w
        p = "layers.3."
        latent = o.bf16(x @ w[p + "routed_expert_down_proj.weight"].float().T)
        scores = (x @ w[p + "gate.weight"].float().T).sigmoid()
        keys = scores + w[p + "router_biases"]
        # Evaluate all experts. The oracle evaluates only the selected rows.
        def layer(z, expert, which):
            base = f"{p}experts.{expert}.{which}."
            matrix = o.dequant_mxfp4(w[base + "weight"], w[base + "weight_scale"])
            return (mx_input(z) @ matrix.T).bfloat16()

        outputs = []
        for i in range(self.cfg.experts):
            h = layer(latent, i, "w1")
            clamped = (16 * torch.tanh(h.float() / 16)).bfloat16()
            outputs.append(layer(clamped.relu().square(), i, "w2").float())
        coeff = torch.zeros_like(scores)
        for t, row in enumerate(keys):
            selected = sorted(range(len(row)), key=lambda i: -row[i].item())[:self.cfg.topk]
            coeff[t, selected] = scores[t, selected] / scores[t, selected].sum() * 3.16
        merged = torch.einsum("te,etl->tl", coeff, torch.stack(outputs)).bfloat16()
        norm = native_norm(merged, w[p + "routed_expert_norm.weight"])
        expected = o.bf16(norm @ w[p + "routed_expert_up_proj.weight"].float().T)
        routed, shared = self.model.moe("layers.3", x, shared_x)
        exact(routed, expected)

        def shared_gemv(z, which):
            base = p + "shared_experts." + which + "."
            scale = w[base + "qscale_weight"].repeat_interleave(32, -1)
            matrix = (w[base + "weight"].float() / scale).to(torch.float8_e4m3fn).float()
            return o.bf16(mx_input(z) @ (matrix * scale).T)

        y = shared_gemv(shared_x, "w1")
        activated = (16 * torch.tanh(y / 16)).relu().square().bfloat16()
        exact(shared, shared_gemv(activated, "w2"))

    def test_index_layer_norm_and_target_vs_draft_cache(self):
        x = self.w["tok_embeddings.weight"][self.tokens].float()
        w = self.w
        for layer, draft in (("layers.3", False), ("mtp_layers.0", True)):
            pre = layer + ".attention."
            out, cache = self.model.attention_layer(layer, x, draft=draft)

            def proj(z, leaf, prefix=pre):
                matrix = w[prefix + leaf + ".weight"]
                return o.bf16(o.linear(z, matrix, w.get(prefix + leaf + ".qscale_weight")))

            def norm(z, leaf, prefix=pre):
                base = prefix + "indexer." + leaf + "."
                diff = z - z.mean(-1, keepdim=True)
                inv = torch.rsqrt(diff.square().mean(-1, keepdim=True) + 1e-6)
                return o.bf16(diff * inv * w[base + "weight"] + w[base + "bias"])

            k = norm(proj(x, "indexer.wk"), "k_norm")
            raw, scale = o.fp8_cache(k)
            exact(cache.index, raw)
            exact(cache.index_scale, scale)
            qi = proj(norm(x, "q_input_norm"), "indexer.wq_b").view(len(x), -1, 128)
            qr, qs = o.fp8_cache(qi)
            q = qr.view(torch.float8_e4m3fn).float() * qs
            k = raw.view(torch.float8_e4m3fn).float() * scale
            weights = proj(x, "indexer.weights_proj")
            scores = o.dsa_scores(q, k, weights)
            selected = o.causal_topk(scores, self.cfg.index_topk)
            kv = torch.cat((proj(x, "wk"), proj(x, "wv")), dim=1)
            if draft:
                exact(cache.kv, kv.bfloat16())
            else:
                raw, scale = o.fp8_cache(kv)
                exact(cache.kv, torch.cat((raw, scale.view(torch.uint8)), -1))
                self.assertEqual(cache.kv.shape[-1], 528)
                kv = raw.view(torch.float8_e4m3fn).float() * scale.repeat_interleave(128, -1)
            query = proj(x, "wq").view(len(x), -1, 256)
            attended = o.sparse_mqa(query, *kv.chunk(2, -1), selected)
            exact(out, proj(attended.flatten(1), "wo"))

    def test_prefill_decode_and_branch_rollback(self):
        forward = self.model.forward
        h, logits, full = forward(self.tokens)
        self.assertEqual(set(full), {0, 2, 3, 5})
        self.assertEqual(logits.shape, (len(self.tokens), self.cfg.vocab_size))
        torch.testing.assert_close(logits, h @ self.w["output.weight"].float().T)
        self.assertTrue(logits.isfinite().all())
        self.assertFalse(torch.equal(logits, o.bf16(logits)))
        cache = None
        for t, token in enumerate(self.tokens):
            hidden, scores, cache = forward(token[None], cache)
            exact(hidden[0], h[t])
            exact(scores[0], logits[t])
        exact(cache, full)
        _, _, branch = forward(self.tokens[:3])
        # Reject three tentative tokens, then resume with a different suffix.
        forward(torch.tensor([19, 4, 22]), branch)
        resumed, scores, final = forward(self.tokens[3:], branch)
        exact(resumed, h[3:])
        exact(scores, logits[3:])
        exact(final, full)

    def test_projection_bf16_halfway_case_does_not_depend_on_batch_width(self):
        # In layer 5's output projection, GEMM and GEMV put the first value on
        # different sides of a BF16 midpoint for token 14 at position 3.
        model = o.TinyModel(self.cfg, o.tiny_weights(self.cfg, seed=1))
        ids = torch.tensor([30, 6, 28, 14, 14, 6, 3, 1])
        h, logits, _ = model.forward(ids)
        _, _, prefix = model.forward(ids[:3])
        step, scores, _ = model.forward(ids[3:4], prefix)
        exact(step[0], h[3])
        exact(scores[0], logits[3])

    def test_trunk_shortcut_reads_streams_before_attention(self):
        cfg = o.TinyConfig(pattern="*E")
        model = o.TinyModel(cfg)
        w = model.weights
        x = w["tok_embeddings.weight"][self.tokens].float()
        streams = x[:, None, :].repeat(1, 3, 1)

        def read(streams, reader, norm):
            gates = w[reader + ".read_logit"].float().sigmoid().bfloat16().float()
            mix = o.bf16(torch.einsum("s,tsd->td", gates, streams))
            return o.bf16(F.rms_norm(mix, (cfg.dim,), w[norm + ".weight"].float(), 1e-5))

        def write(streams, which, delta):
            path = "layers.0." + which + "_connection.writer."
            return o.bf16(o.wide_write(streams, delta, w[path + "write_logit"],
                                       w[path + "discount.retention_logit"]))

        shortcut = read(streams, "layers.0.shortcut_moe_reader", "layers.0.shortcut_moe_pre_norm")
        attn_in = read(streams, "layers.0.attention_connection.reader", "layers.0.attention_norm")
        update, _ = model.attention_layer("layers.0", attn_in)
        streams = write(streams, "attention", update)
        shared_in = read(streams, "layers.0.ffn_connection.reader", "layers.0.ffn_norm")
        routed, shared = model.moe("layers.0", shortcut, shared_in)
        streams = write(streams, "ffn", routed + shared)
        expected = read(streams, "wide_residual_readout", "norm")
        actual, _, _ = model.forward(self.tokens)
        exact(actual, expected)

    def test_mtp_megatron_projection_and_feedback(self):
        w = self.w
        target, _, _ = self.model.forward(self.tokens)
        next_id = 8
        ids = torch.cat((self.tokens[1:], torch.tensor([next_id])))
        embedded = native_norm(w["tok_embeddings.weight"][ids], w["mtp_norm_e.weight"])
        hidden = native_norm(target, w["mtp_norm_h.weight"])
        joined = torch.cat((embedded, hidden), -1)
        x = o.bf16(o.linear(joined, w["mtp_linear.weight"], w["mtp_linear.qscale_weight"]))
        pre = "mtp_layers.0"
        normed = native_norm(x, w[pre + ".attention_norm.weight"])
        attention, _ = self.model.attention_layer(pre, normed, draft=True)
        shortcut = native_norm(x, w[pre + ".shortcut_moe_pre_norm.weight"])
        shared_in = native_norm(x + attention, w[pre + ".ffn_norm.weight"])
        routed, shared = self.model.moe(pre, shortcut, shared_in)
        expected = native_norm(o.bf16(x + attention) + o.bf16(routed + shared), w["mtp_norm.weight"])
        feedback, scores, _ = self.model.mtp(ids, target)
        exact(feedback, expected)
        torch.testing.assert_close(scores, expected @ w["output.weight"].float().T)

        # Recompute the entire draft prefix at each depth, without a KV cache.
        draft_ids, draft_logits = self.model.draft3(self.tokens, target, next_id)
        self.assertEqual(draft_ids.shape, (3,))
        for i in range(3):
            feedback, scores, _ = self.model.mtp(ids, target)
            exact(draft_logits[i], scores[-1])
            exact(draft_ids[i], scores[-1].argmax())
            ids = torch.cat((ids, draft_ids[i:i+1]))
            target = torch.cat((target, feedback[-1:]))


if __name__ == "__main__":
    unittest.main()

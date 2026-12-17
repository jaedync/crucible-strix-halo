"""CPU oracle for the NemoChonk Nano text model. Tensor rows are tokens.

The equations follow Mistral5-NemoChonk-Preview, mistral_large5/nvidia.
The functions below expose FP32 results so kernel tests can check individual
operations. The model rounds the intermediate activations at BF16 boundaries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor


def bf16(x: Tensor) -> Tensor:
    """Round to BF16, with ties to even. Return FP32 for the next operation."""
    return x.bfloat16().float()


def _scales(x: Tensor, scales: Tensor, block: int) -> Tensor:
    if (*scales.shape[:-1], scales.shape[-1] * block) != x.shape:
        raise ValueError("Expected one scale per block on the last axis")
    if scales.dtype == torch.uint8:
        # UE8M0 has no zero: code 0 denotes 2^-127. Only code 255 is reserved.
        scales = torch.exp2(scales.float() - 127).masked_fill(scales == 255, math.nan)
    elif scales.dtype != torch.float32:
        raise TypeError("Expected UE8M0 bytes or FP32 scales")
    return scales.repeat_interleave(block, dim=-1)


def dequant_mxfp4(packed: Tensor, scales: Tensor) -> Tensor:
    """Decode two E2M1 values per byte. The low nibble comes first."""
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 weights and scales must be bytes")
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    magnitude = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[(codes & 7).long()]
    return torch.where(codes < 8, magnitude, -magnitude) * _scales(codes, scales, 32)


def dequant_mxfp8(raw: Tensor, scales: Tensor) -> Tensor:
    if raw.dtype != torch.uint8:
        raise TypeError("Expected E4M3FN bytes")
    return raw.view(torch.float8_e4m3fn).float() * _scales(raw, scales, 32)


def _e4m3(x: Tensor) -> Tensor:
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def quant_mxfp8(weight: Tensor, scales: Tensor) -> Tensor:
    """Use the checkpoint qscale_weight, not a new scale from the BF16 weights."""
    if scales.dtype == torch.float32:
        mantissa, _ = torch.frexp(scales)
        if ((mantissa != .5) | (scales < torch.finfo(torch.float32).tiny)).any():
            raise ValueError("MXFP8 weight scales must be normal, positive powers of two")
    return _e4m3(weight.float() / _scales(weight, scales, 32))


def _block_exponent(x: Tensor, group: int, minimum: int) -> Tensor:
    # frexp distinguishes a power of two from its next FP32 neighbor. log2
    # can round both to the same integer and cause the smaller scale to win.
    peak = x.unflatten(-1, (-1, group)).abs().amax(-1)
    fraction, exponent = torch.frexp(peak / 448)
    power = exponent - (fraction == .5).int()
    return torch.where(fraction == 0, minimum, power.clamp_min(minimum))


def quant_act(x: Tensor) -> tuple[Tensor, Tensor]:
    """Dynamic MXFP8 with a separate UE8M0 scale for each group of 32."""
    x = bf16(x)
    scales = (_block_exponent(x, 32, -127) + 127).byte()
    return quant_mxfp8(x, scales), scales


def fp8_cache(x: Tensor, group: int = 128) -> tuple[Tensor, Tensor]:
    """DSA stores FP32 scale values, including zero for all-zero groups."""
    x = x.float()
    exponent = _block_exponent(x, group, -126)
    scales = torch.exp2(exponent.float())
    blocks = x.unflatten(-1, (-1, group))
    raw = _e4m3(blocks / scales.unsqueeze(-1)).flatten(-2)
    return raw, scales.masked_fill(blocks.eq(0).all(-1), 0)


def _linear_inputs(x: Tensor, weight: Tensor, scales: Tensor | None) -> tuple[Tensor, Tensor]:
    if scales is None:
        if weight.dtype == torch.uint8:
            raise ValueError("Packed weights require block scales")
        return bf16(x), weight.float()
    if weight.shape[-1] * 2 == x.shape[-1]:
        matrix = dequant_mxfp4(weight, scales)
    else:
        raw = weight if weight.dtype == torch.uint8 else quant_mxfp8(weight, scales)
        matrix = dequant_mxfp8(raw, scales)
    return dequant_mxfp8(*quant_act(x)), matrix


def linear(x: Tensor, weight: Tensor, scales: Tensor | None = None) -> Tensor:
    """Return FP32 dot products. Scaled matrices also require MXFP8 inputs."""
    return F.linear(*_linear_inputs(x, weight, scales))


def rms(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def wide_read(streams: Tensor, read_logit: Tensor) -> Tensor:
    """Mix [tokens, streams, width]. Each stream has an independent gate."""
    factors = read_logit.float().sigmoid().to(streams.dtype)
    return (streams.float() * factors[:, None]).sum(-2)


def wide_write(streams: Tensor, update: Tensor, write_logit: Tensor,
               retention_logit: Tensor) -> Tensor:
    write = 2 * write_logit.float().sigmoid()
    retain = 1 - 0.1 * (-retention_logit.float()).sigmoid()
    return streams * retain[:, None] + update.unsqueeze(-2) * write[:, None]


def causal_conv(x: Tensor, kernel: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
    """Depthwise causal convolution. The newest input uses the last tap."""
    full = torch.cat((history, x))
    windows = full.unfold(0, kernel.shape[1], 1)
    return F.silu((windows * kernel).sum(-1)), full[len(x):].clone()


def log_decay(decay: Tensor, a_log: Tensor, dt_bias: Tensor) -> Tensor:
    return -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())


def _unit(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def gdp(q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, beta: Tensor,
        state: Tensor) -> tuple[Tensor, Tensor]:
    """Apply the three updates per head. State is [heads, value_dim, key_dim].

    Inputs are post-convolution Q, K, V before L2 normalization, and sigmoid
    beta. The first step applies decay. Only the last step reads the state.
    """
    query = _unit(q.float()) / math.sqrt(q.shape[-1])
    keys = _unit(k.float())
    outputs = []
    for t in range(len(q)):
        state = state * log_decay[t].exp()[:, None, None]
        for j in range(3):
            key = keys[t, :, j, None, :]
            residual = v[t, :, j] - (state * key).sum(-1)
            state = state + (beta[t, :, j, None] * residual).unsqueeze(-1) * key
        outputs.append((state * query[t, :, None]).sum(-1))
    return torch.stack(outputs), state


def dsa_scores(q: Tensor, k: Tensor, weights: Tensor) -> Tensor:
    """Unmasked index scores from dequantized rows, with signed head weights."""
    _, heads, width = q.shape
    by_head = (q @ k.T).relu()
    # Scaling after the sum changes the selected row for nearly cancelling heads.
    scaled = weights * (1.0 / math.sqrt(heads * width))
    return (by_head * scaled.unsqueeze(-1)).sum(1)


def causal_topk(scores: Tensor, topk: int) -> Tensor:
    """Query rows end at the last key. Prefer earlier keys for equal scores."""
    queries, keys = scores.shape
    if queries > keys or topk < 1:
        raise ValueError("Each query needs at least one causal key")
    positions = torch.arange(keys - queries, keys)[:, None]
    masked = scores.masked_fill(torch.arange(keys) > positions, -math.inf)
    selected = masked.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    # Return chronological indices with -1 padding for short prefixes.
    ids = selected.masked_fill(selected > positions, keys).sort(-1).values
    return F.pad(ids.masked_fill(ids == keys, -1), (0, topk - ids.shape[1]), value=-1)


def sparse_mqa(q: Tensor, k: Tensor, v: Tensor, indices: Tensor) -> Tensor:
    """All query heads use the same selected K and V rows. There is no RoPE."""
    rows = indices.clamp_min(0)
    logits = q @ k[rows].transpose(-1, -2) / math.sqrt(q.shape[-1])
    pad = indices[:, None] < 0
    prob = logits.masked_fill(pad, -math.inf).softmax(-1).masked_fill(pad, 0)
    return prob @ v[rows]


def route(logits: Tensor, bias: Tensor, topk: int) -> tuple[Tensor, Tensor]:
    """Use score bias for selection, but normalize the original scores."""
    if not 1 <= topk <= logits.shape[-1]:
        raise ValueError("The router must choose between one and all experts")
    scores = torch.stack([row.sigmoid() for row in logits.float()])
    ids = (scores + bias).argsort(dim=-1, descending=True, stable=True)[:, :topk]
    selected = scores.gather(1, ids)
    return ids, selected / selected.sum(-1, keepdim=True) * 3.16


def relu2(x: Tensor) -> Tensor:
    """Pass BF16 for routed experts. Dense and shared experts square in FP32."""
    clamped = (16 * torch.tanh(x.float() / 16)).to(x.dtype)
    return clamped.relu().square()


@dataclass(frozen=True)
class TinyConfig:
    # Keep full-size index and KV rows to exercise the two scale groups per
    # attention head. Shrink the number of heads, layers and experts instead.
    dim: int = 64
    vocab_size: int = 37
    pattern: str = "M-M*EME"
    gdp_heads: int = 2
    key_dim: int = 16
    value_dim: int = 8
    n_heads: int = 2
    head_dim: int = 256
    index_heads: int = 2
    index_dim: int = 128
    index_topk: int = 3
    dense_dim: int = 128
    latent_dim: int = 32
    expert_dim: int = 64
    experts: int = 4
    topk: int = 2

    def __post_init__(self):
        if not 1 <= self.topk <= self.experts:
            raise ValueError("Invalid number of routed experts per token")
        if any(n <= 0 or n % 32 for n in (self.dim, self.dense_dim, self.latent_dim, self.expert_dim)):
            raise ValueError("MX input widths must be positive multiples of 32")
        if self.index_dim != 128 or self.head_dim != 256:
            raise ValueError("Nano requires 128 index channels and 256 KV channels")


def text_layout(c: TinyConfig) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Describe the text and MTP tensors without allocating the weights."""
    layout = {}

    def add(key, *shape, dtype=torch.bfloat16):
        layout[key] = (shape, dtype)

    def scaled(name, rows, cols):
        add(name + ".weight", rows, cols)
        add(name + ".qscale_weight", rows, cols // 32, dtype=torch.float32)

    def connection(base, which):
        add(base + which + "_norm.weight", c.dim)
        path = base + which + "_connection."
        add(path + "reader.read_logit", 3)
        add(path + "writer.write_logit", 3)
        add(path + "writer.discount.retention_logit", 3)

    def mixer(path):
        h = c.gdp_heads
        for name, width in (("q", h * c.key_dim), ("k", 3 * h * c.key_dim),
                            ("v", 3 * h * c.value_dim)):
            add(path + "w" + name + ".weight", width, c.dim)
            add(path + name + "_conv1d.weight", width, 4)
        add(path + "decay.A_log", h)
        add(path + "decay.dt_bias", h)
        add(path + "w_decay.weight", h, c.dim)
        add(path + "w_beta.weight", 3 * h, c.dim)
        add(path + "wo_gate.weight", h * c.value_dim, c.dim)
        add(path + "o_norm.weight", h * c.value_dim)
        add(path + "wo.weight", c.dim, h * c.value_dim)

    def attention(path):
        scaled(path + "wq", c.n_heads * c.head_dim, c.dim)
        scaled(path + "wk", c.head_dim, c.dim)
        scaled(path + "wv", c.head_dim, c.dim)
        scaled(path + "wo", c.dim, c.n_heads * c.head_dim)
        index = path + "indexer."
        scaled(index + "wq_b", c.index_heads * c.index_dim, c.dim)
        add(index + "wk.weight", c.index_dim, c.dim)
        add(index + "weights_proj.weight", c.index_heads, c.dim)
        for leaf in ("weight", "bias"):
            add(index + "q_input_norm." + leaf, c.dim)
            add(index + "k_norm." + leaf, c.index_dim)

    def experts(path):
        add(path + "shortcut_moe_pre_norm.weight", c.dim)
        add(path + "gate.weight", c.experts, c.dim)
        add(path + "router_biases", c.experts, dtype=torch.float32)
        add(path + "routed_expert_down_proj.weight", c.latent_dim, c.dim)
        add(path + "routed_expert_norm.weight", c.latent_dim)
        add(path + "routed_expert_up_proj.weight", c.dim, c.latent_dim)
        scaled(path + "shared_experts.w1", c.expert_dim, c.dim)
        scaled(path + "shared_experts.w2", c.dim, c.expert_dim)
        for e in range(c.experts):
            for leaf, rows, cols in (("w1", c.expert_dim, c.latent_dim),
                                     ("w2", c.latent_dim, c.expert_dim)):
                base = f"{path}experts.{e}.{leaf}.weight"
                add(base, rows, cols // 2, dtype=torch.uint8)
                add(base + "_scale", rows, cols // 32, dtype=torch.uint8)

    add("tok_embeddings.weight", c.vocab_size, c.dim)
    for i, op in enumerate(c.pattern):
        # Nano stores E on the mixer index. A dense FFN has its own index.
        base = f"layers.{i - 1 if op == 'E' else i}."
        if op in "M*":
            connection(base, "attention")
            (mixer if op == "M" else attention)(base + "attention.")
        elif op in "-E" and i and c.pattern[i - 1] in "M*":
            connection(base, "ffn")
            if op == "-":
                scaled(base + "ffn.ffn.w1", c.dense_dim, c.dim)
                scaled(base + "ffn.ffn.w2", c.dim, c.dense_dim)
            else:
                add(base + "shortcut_moe_reader.read_logit", 3)
                experts(base)
        else:
            raise ValueError(f"Unexpected sublayer {op!r} at {i}")
    add("wide_residual_readout.read_logit", 3)
    add("norm.weight", c.dim)
    add("output.weight", c.vocab_size, c.dim)
    scaled("mtp_linear", c.dim, c.dim * 2)
    for name in ("mtp_norm_e", "mtp_norm_h", "mtp_norm", "mtp_layers.0.attention_norm",
                 "mtp_layers.0.ffn_norm"):
        add(name + ".weight", c.dim)
    attention("mtp_layers.0.attention.")
    experts("mtp_layers.0.")
    return layout


def tiny_weights(c: TinyConfig, seed: int = 915) -> dict[str, Tensor]:
    """Make synthetic tensors with the checkpoint names, dtypes and packing."""
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, (shape, dtype) in text_layout(c).items():
        if dtype == torch.uint8:
            lo, hi = (121, 124) if name.endswith("weight_scale") else (0, 256)
            value = torch.randint(lo, hi, shape, generator=generator, dtype=dtype)
        elif name.endswith("qscale_weight"):
            w = weights[name.removesuffix("qscale_weight") + "weight"]
            value = torch.exp2(_block_exponent(w.float(), 32, -126).float())
        else:
            value = torch.randn(shape, generator=generator)
            if name.endswith("norm.weight") or name in ("mtp_norm_h.weight", "mtp_norm_e.weight"):
                value = 1 + value * .1
            elif name.endswith("write_logit"):
                value = value - 1.5
            elif name.endswith(("bias", "router_biases")):
                value = value * .1
            elif len(shape) == 2 and name != "tok_embeddings.weight":
                value = value * (.8 / math.sqrt(shape[-1]))
        weights[name] = value.to(dtype)
    return weights


class GDPState(NamedTuple):
    history: Tensor
    recurrent: Tensor


class AttentionState(NamedTuple):
    index: Tensor
    index_scale: Tensor
    kv: Tensor


Cache = dict[int, GDPState | AttentionState]


class TinyModel:
    """Single-sequence text decoder. An input cache remains valid after a call."""

    def __init__(self, config: TinyConfig = TinyConfig(), weights: dict[str, Tensor] | None = None):
        self.config = config
        self.weights = tiny_weights(config) if weights is None else weights

    def _project(self, name: str, x: Tensor, *, fp32: bool = False) -> Tensor:
        w = self.weights
        scales = w.get(name + ".weight_scale", w.get(name + ".qscale_weight"))
        inputs, matrix = _linear_inputs(x, w[name + ".weight"], scales)
        # Use the same dot-product order for a single token and a whole batch.
        # A GEMM/GEMV switch can change which BF16 neighbor wins a tie.
        outputs = torch.stack([matrix.mv(row) for row in inputs])
        return outputs if fp32 else bf16(outputs)

    def _norm(self, name: str, x: Tensor) -> Tensor:
        # Native RMSNorm casts the normalized row before applying its gain.
        unit = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        return bf16(bf16(unit) * self.weights[name + ".weight"])

    def _read(self, streams: Tensor, reader: str, norm: str) -> Tensor:
        # The fused wide read rounds the mix, then applies norm and gain in FP32.
        mix = wide_read(streams.bfloat16(), self.weights[reader + ".read_logit"])
        return bf16(rms(bf16(mix), self.weights[norm + ".weight"]))

    def gdp_layer(self, layer: str, x: Tensor, cache: GDPState | None = None
                  ) -> tuple[Tensor, GDPState]:
        c, w = self.config, self.weights
        p = layer + ".attention."
        qkv = [self._project(p + "w" + s, x) for s in "qkv"]
        raw = torch.cat(qkv, -1)
        kernel = torch.cat([w[p + s + "_conv1d.weight"] for s in "qkv"]).float()
        if cache is None:
            cache = GDPState(raw.new_zeros(3, raw.shape[1]),
                             raw.new_zeros(c.gdp_heads, c.value_dim, c.key_dim))
        convolved, history = causal_conv(raw, kernel, cache.history.float())
        q, k, v = bf16(convolved).split([z.shape[-1] for z in qkv], -1)
        q = q.view(len(x), c.gdp_heads, c.key_dim)
        k = k.view(len(x), c.gdp_heads, 3, c.key_dim)
        v = v.view(len(x), c.gdp_heads, 3, c.value_dim)
        decay = self._project(p + "w_decay", x)
        # FP32 gates update persistent state. Use identical vector lengths in
        # prefill and decode: PyTorch's scalar sigmoid tail differs by one ULP.
        g = torch.stack([log_decay(row, w[p + "decay.A_log"], w[p + "decay.dt_bias"])
                         for row in decay])
        logits = self._project(p + "w_beta", x).view(len(x), c.gdp_heads, 3)
        beta = torch.stack([row.sigmoid() for row in logits])
        out, state = gdp(q, k, v, g, beta, cache.recurrent)
        gate = self._project(p + "wo_gate", x).view_as(out)
        gain = w[p + "o_norm.weight"].view(c.gdp_heads, c.value_dim)
        normed = rms(bf16(out) * F.silu(gate), gain)
        update = self._project(p + "wo", normed.flatten(1))
        return update, GDPState(history.bfloat16(), state)

    def attention_layer(self, layer: str, x: Tensor, cache: AttentionState | None = None,
                        *, draft: bool = False) -> tuple[Tensor, AttentionState]:
        c, w = self.config, self.weights
        p = layer + ".attention."
        index = p + "indexer."

        def layer_norm(z, name):
            gain = w[index + name + ".weight"].float()
            bias = w[index + name + ".bias"].float()
            return bf16(F.layer_norm(z, gain.shape, gain, bias, eps=1e-6))

        qi = self._project(index + "wq_b", layer_norm(x, "q_input_norm"))
        ki = layer_norm(self._project(index + "wk", x), "k_norm")
        weights = self._project(index + "weights_proj", x)
        q_bytes, q_scale = fp8_cache(qi.view(len(x), c.index_heads, c.index_dim))
        k_bytes, k_scale = fp8_cache(ki)
        query = self._project(p + "wq", x).view(len(x), c.n_heads, c.head_dim)
        kv = torch.cat((self._project(p + "wk", x), self._project(p + "wv", x)), -1)
        if draft:
            kv = kv.bfloat16()
        else:
            raw, scale = fp8_cache(kv)
            kv = torch.cat((raw, scale.view(torch.uint8)), -1)
        if cache is not None:
            k_bytes = torch.cat((cache.index, k_bytes))
            k_scale = torch.cat((cache.index_scale, k_scale))
            kv = torch.cat((cache.kv, kv))
        state = AttentionState(k_bytes, k_scale, kv)
        qi = q_bytes.view(torch.float8_e4m3fn).float() * q_scale
        ki = k_bytes.view(torch.float8_e4m3fn).float() * k_scale
        ids = causal_topk(dsa_scores(qi, ki, weights), c.index_topk)
        if draft:
            rows = kv.float()
        else:
            raw = kv[:, :2 * c.head_dim]
            scale = kv[:, 2 * c.head_dim:].view(torch.float32)
            rows = raw.view(torch.float8_e4m3fn).float() * _scales(raw, scale, 128)
        out = sparse_mqa(query, *rows.chunk(2, -1), ids)
        return self._project(p + "wo", out.flatten(1)), state

    def _ffn(self, name: str, x: Tensor) -> Tensor:
        hidden = self._project(name + ".w1", x)
        return self._project(name + ".w2", relu2(hidden))

    def moe(self, layer: str, shortcut: Tensor, shared: Tensor) -> tuple[Tensor, Tensor]:
        """The router and latent down projection both see the pre-mixer shortcut."""
        c, w = self.config, self.weights
        logits = self._project(layer + ".gate", shortcut, fp32=True)
        ids, weights = route(logits, w[layer + ".router_biases"], c.topk)
        latent = self._project(layer + ".routed_expert_down_proj", shortcut)
        outputs = latent.new_empty(len(latent), c.topk, c.latent_dim)
        for expert in ids.unique().tolist():
            token, rank = torch.where(ids == expert)
            path = f"{layer}.experts.{expert}"
            hidden = self._project(path + ".w1", latent[token])
            activated = relu2(hidden.bfloat16())
            outputs[token, rank] = self._project(path + ".w2", activated)
        mixed = bf16((outputs * weights.unsqueeze(-1)).sum(1))
        normed = self._norm(layer + ".routed_expert_norm", mixed)
        routed = self._project(layer + ".routed_expert_up_proj", normed)
        return routed, self._ffn(layer + ".shared_experts", shared)

    def forward(self, ids: Tensor, cache: Cache | None = None) -> tuple[Tensor, Tensor, Cache]:
        """Return post-norm hidden rows, FP32 logits and the extended cache."""
        w = self.weights
        streams = F.embedding(ids, w["tok_embeddings.weight"]).float()[:, None].expand(-1, 3, -1)
        updated = {}
        for i, op in enumerate(self.config.pattern):
            layer = f"layers.{i - 1 if op == 'E' else i}"
            branch = layer + (".attention" if op in "M*" else ".ffn")
            conn = branch + "_connection."
            x = self._read(streams, conn + "reader", branch + "_norm")
            if op in "M*":
                before = streams
                mixer = self.gdp_layer if op == "M" else self.attention_layer
                update, updated[i] = mixer(layer, x, None if cache is None else cache[i])
            elif op == "-":
                update = self._ffn(layer + ".ffn.ffn", x)
            else:
                shortcut = self._read(before, layer + ".shortcut_moe_reader",
                                      layer + ".shortcut_moe_pre_norm")
                routed, shared = self.moe(layer, shortcut, x)
                update = routed + shared
            streams = bf16(wide_write(streams, update, w[conn + "writer.write_logit"],
                                      w[conn + "writer.discount.retention_logit"]))
        hidden = self._read(streams, "wide_residual_readout", "norm")
        return hidden, self._project("output", hidden, fp32=True), updated

    def mtp(self, ids: Tensor, hidden: Tensor, cache: AttentionState | None = None
            ) -> tuple[Tensor, Tensor, AttentionState]:
        """Pair hidden state P with token P+1 to predict P+2. Use one stream."""
        embedding = F.embedding(ids, self.weights["tok_embeddings.weight"]).float()
        e = self._norm("mtp_norm_e", embedding)
        h = self._norm("mtp_norm_h", hidden)
        x = self._project("mtp_linear", torch.cat((e, h), -1))
        layer = "mtp_layers.0"
        attn_in = self._norm(layer + ".attention_norm", x)
        update, state = self.attention_layer(layer, attn_in, cache, draft=True)
        shortcut = self._norm(layer + ".shortcut_moe_pre_norm", x)
        residual = x + update
        ffn_in = self._norm(layer + ".ffn_norm", residual)
        routed, shared = self.moe(layer, shortcut, ffn_in)
        feedback = self._norm("mtp_norm", bf16(residual) + bf16(routed + shared))
        return feedback, self._project("output", feedback, fp32=True), state

    def draft3(self, prompt: Tensor, hidden: Tensor, next_id: int) -> tuple[Tensor, Tensor]:
        """Prefill the shared drafter with shifted IDs. Greedily propose three tokens."""
        ids = torch.cat((prompt[1:], prompt.new_tensor([next_id])))
        cache = None
        logits = []
        for _ in range(3):
            feedback, scores, cache = self.mtp(ids, hidden, cache)
            logits.append(scores[-1])
            hidden = feedback[-1:]
            ids = scores[-1:].argmax(-1)
        rows = torch.stack(logits)
        return rows.argmax(-1), rows

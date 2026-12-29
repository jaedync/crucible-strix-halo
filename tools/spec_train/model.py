"""Qwen4 DFlash2 with the tensor names used by DFlash2Drafter::Load."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .qat import Q4_64, Q8_64, _Stage


@dataclass(frozen=True)
class Geometry:
    hidden: int = 2048
    heads: int = 16
    kv_heads: int = 2
    layers: int = 5
    taps: tuple[int, ...] = (19, 23, 27, 31, 35)
    vocab: int = 248320
    mask_id: int = 248077
    rank: int = 256
    block: int = 8
    window: int = 2048

    def __post_init__(self):
        if (min(self.hidden, self.heads, self.kv_heads, self.layers, self.rank, len(self.taps)) < 1
                or self.hidden % 64 or self.hidden % (2 * self.heads) or self.heads % self.kv_heads
                or not 2 <= self.block <= self.window or not 0 <= self.mask_id < self.vocab):
            raise ValueError("Invalid DFlash2 geometry")


def bf(x):
    return _Stage.apply(x, torch.bfloat16)


class RMS(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), bf(self.weight), eps=1e-6)


class DynamicConv(nn.Module):
    group = 16

    def __init__(self, width):
        super().__init__()
        self.kernel_projection = Q4_64(width, 4 * (width // self.group))
        base = torch.zeros(2, 2, width)
        base[:, 0] = 1
        self.base_kernel = nn.Parameter(base)

    def forward(self, x, sublayer, *args):
        delta = bf(self.kernel_projection(x)).unflatten(-1, (2, 2, -1))
        kernels = bf(self.base_kernel) + delta.repeat_interleave(self.group, dim=-1)
        prepared = self._mix(x, kernels[:, :, 0])
        return self._mix(sublayer(prepared, *args), kernels[:, :, 1])

    @staticmethod
    def _mix(x, weights):
        # History is local to this anchor, never the previous packed block.
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
        return bf(x * weights[:, :, 0] + previous * weights[:, :, 1])


class Attention(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.g = g
        self.dim = g.hidden // g.heads
        self.q_proj = Q4_64(g.hidden, g.hidden)
        self.k_proj = Q8_64(g.hidden, g.kv_heads * self.dim)
        self.v_proj = Q8_64(g.hidden, g.kv_heads * self.dim)
        self.o_proj = Q4_64(g.hidden, g.hidden)
        self.q_norm = RMS(self.dim)
        self.k_norm = RMS(self.dim)
        inv = [10_000_000.0 ** (-2.0 * i / self.dim) for i in range(self.dim // 2)]
        self.register_buffer('inv', torch.tensor(inv), persistent=False)

    def _rope(self, x, positions, norm):
        angles = positions[..., None, None].float() * self.inv
        cos, sin = angles.cos(), angles.sin()
        a, b = norm(x.unflatten(-1, (-1, self.dim))).chunk(2, dim=-1)
        return bf(torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1))

    def forward(self, block, context, positions, start, prefill):
        g = self.g
        device = block.device
        ctx_pos = torch.arange(context.size(0), device=device) + start
        # Project shared taps once. The committed cache ends BEFORE the seed.
        prefix = positions[:, :1] + torch.arange(1 - g.window, 0, device=device)
        indices = (prefix - start).clamp_min(0)
        keys = self._rope(self.k_proj.context(context, prefill), ctx_pos, self.k_norm)[indices]
        values = bf(self.v_proj.context(context, prefill)).unflatten(-1, (-1, self.dim))[indices]
        key = self._rope(self.k_proj(block), positions, self.k_norm)
        value = self.v_proj(block).unflatten(-1, (-1, self.dim))
        k = torch.cat((keys, key), dim=1).transpose(1, 2)
        v = torch.cat((values, value), dim=1).transpose(1, 2)
        all_pos = torch.cat((prefix, positions), dim=1)[:, None, :]
        diff = positions[:, :, None] - all_pos
        mask = (diff >= 0) & (diff < g.window) & (all_pos >= start)
        # Fold the GQA ratio into the query rows. Avoid replicating the KV cache.
        ratio = g.heads // g.kv_heads
        q = self._rope(self.q_proj(block), positions, self.q_norm).transpose(1, 2)
        q = q.reshape(len(block), g.kv_heads, ratio * g.block, self.dim)
        attended = F.scaled_dot_product_attention(q, k, v, mask.repeat(1, ratio, 1)[:, None])
        out = attended.reshape(len(block), g.heads, g.block, self.dim).transpose(1, 2)
        return self.o_proj(bf(out.flatten(2)))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = Q4_64(width, 3 * width)
        self.up_proj = Q4_64(width, 3 * width)
        self.down_proj = Q4_64(3 * width, width)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.input_layernorm = RMS(g.hidden)
        self.post_attention_layernorm = RMS(g.hidden)
        self.attention_conv = DynamicConv(g.hidden)
        self.mlp_conv = DynamicConv(g.hidden)
        self.self_attn = Attention(g)
        self.mlp = FeedForward(g.hidden)

    def forward(self, x, context, positions, start, prefill):
        norm = bf(self.input_layernorm(x))
        x = bf(x + self.attention_conv(norm, self.self_attn, context, positions, start, prefill))
        return bf(x + self.mlp_conv(bf(self.post_attention_layernorm(x)), self.mlp))


class CandidateSelector(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.hidden_projection = Q8_64(g.hidden, g.rank)
        self.predecessor_codebook = nn.Parameter(torch.randn(g.vocab, g.rank) * 0.02)
        self.successor_codebook = nn.Parameter(torch.randn(g.vocab, g.rank) * 0.02)

    def condition(self, hidden, previous):
        return bf(self.predecessor_codebook[previous]) * self.hidden_projection(hidden)

    def walk(self, hidden, anchors, head):
        """Greedy top-16 unary lattice with the previous predicted token."""
        projected = self.hidden_projection(hidden)
        previous = anchors
        predictions = []
        for slot in range(hidden.size(1)):
            logits = F.linear(hidden[:, slot], head)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite unary score")
            # Stable ties prefer the lower token ID, as in DFlashTopK16TwoStageRef.
            ids = torch.argsort(logits, descending=True, stable=True)[:, :16].contiguous()
            pair = bf(self.predecessor_codebook[previous]) * projected[:, slot]
            scores = logits.gather(1, ids) + (pair[:, None] * bf(self.successor_codebook[ids])).sum(-1)
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite candidate score")
            previous = ids.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)
            predictions.append(previous)
        return torch.stack(predictions, dim=1)


class DFlash2(nn.Module):
    def __init__(self, geometry, embedding, head, *, public=False):
        super().__init__()
        g = self.geometry = geometry
        self.public = public
        if embedding.shape != (g.vocab, g.hidden) or head.shape != embedding.shape:
            raise ValueError("Target embedding or LM head shape mismatch")
        # The target owns these tensors. They are neither trained nor exported.
        self.register_buffer('embedding', embedding.detach().float(), persistent=False)
        self.register_buffer('head', head.detach().float(), persistent=False)
        self.fc = Q8_64(len(g.taps) * g.hidden, g.hidden)
        self.hidden_norm = RMS(g.hidden)
        self.layers = nn.ModuleList(Layer(g) for _ in range(g.layers))
        self.norm = RMS(g.hidden)
        self.candidate_selector = CandidateSelector(g)

    def forward(self, ids, taps, anchors, start, prefill=0):
        g = self.geometry
        offsets = torch.arange(g.block, device=ids.device)
        positions = anchors[:, None] + offsets
        tokens = torch.where(offsets == 0, ids[anchors, None], g.mask_id)
        x = self.embedding[tokens]
        context = bf(self.hidden_norm(self.fc.context(taps.float(), prefill)))
        for layer in self.layers:
            if x.is_cuda and torch.is_grad_enabled():
                x = checkpoint(layer, x, context, positions, start, prefill, use_reentrant=False)
            else:
                x = layer(x, context, positions, start, prefill)
        return bf(self.norm(x[:, 1:]))

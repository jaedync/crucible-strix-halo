"""DeepSeek-V4.1 Flash DSpark. Names and staging follow dspark.h and cpu_ref.h."""
from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .dspark_lora import Routed
from .model import bf

NORM_EPS = 1e-20
HC_EPS = 1e-6
SINKHORN_ITERS = 20
SWIGLU_LIMIT = 10.0


@dataclass(frozen=True)
class DSparkConfig:
    hidden: int = 5120
    intermediate: int = 2304
    layers: int = 3
    heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_rank: int = 1280
    o_rank: int = 1024
    groups: int = 8
    window: int = 128
    experts: int = 128
    topk: int = 3
    rank: int = 256
    vocab: int = 129280
    noise_id: int = 128799
    hc_mult: int = 4
    block: int = 5
    taps: tuple[int, ...] = (37, 38, 39)

    def __post_init__(self):
        dims = [getattr(self, f.name) for f in fields(self) if f.name not in ('noise_id', 'taps')]
        if (any(type(d) is not int or d <= 0 for d in dims) or type(self.noise_id) is not int
                or not 0 <= self.noise_id < self.vocab or self.heads % self.groups
                or self.rope_dim > self.head_dim or self.rope_dim % 2 or self.head_dim % 32
                or self.topk > self.experts or self.hidden % 64 or self.intermediate % 64
                or not self.taps or any(type(i) is not int or i < 0 for i in self.taps)):
            raise ValueError('Invalid DSpark geometry')


DSPARK_CONFIG = DSparkConfig()


class Linear(nn.Linear):
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, bias=False)

    def forward(self, x):
        return bf(F.linear(x, bf(self.weight)))


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return bf(F.rms_norm(x, (x.size(-1),), bf(self.weight), eps=NORM_EPS))


class Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # UE8M0 scale is the next power of two, not the nearest one.
        groups = x.reshape(-1, 32)
        peak = groups.abs().amax(1, keepdim=True).clamp_min_(1e-4)
        scale = (peak / 448).log2().ceil().exp2()
        q = (groups / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
        return (q.float() * scale).reshape_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class Grouped(nn.Module):
    def __init__(self, g):
        super().__init__()
        width = g.heads * g.head_dim // g.groups
        self.slice = nn.ModuleList(Linear(width, g.o_rank) for _ in range(g.groups))

    def forward(self, x):
        parts = x.flatten(-2).chunk(len(self.slice), dim=-1)
        return torch.cat([f(z) for f, z in zip(self.slice, parts, strict=True)], dim=-1)


class Attention(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.g = g
        self.attn_sink = nn.Parameter(torch.zeros(g.heads))
        self.wq_a = Linear(g.hidden, g.q_rank)
        self.q_norm = Norm(g.q_rank)
        self.wq_b = Linear(g.q_rank, g.heads * g.head_dim)
        self.wkv = Linear(g.hidden, g.head_dim)
        self.kv_norm = Norm(g.head_dim)
        self.wo_a = Grouped(g)
        self.wo_b = Linear(g.groups * g.o_rank, g.hidden)

    def _rotate(self, x, pos):
        d = self.g.rope_dim
        freqs = torch.arange(0, d, 2, device=x.device, dtype=torch.float64)
        angles = pos[..., None] * (10000.0 ** (-freqs / d))
        c, s = angles.cos().float(), angles.sin().float()
        a, b = x[..., -d::2], x[..., 1-d::2]
        rotated = torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
        return torch.cat((x[..., :-d], bf(rotated)), dim=-1)

    def _kv(self, x, pos):
        return Activation.apply(self._rotate(self.kv_norm(self.wkv(x)), pos))

    def forward(self, x, context, history, positions):
        pos, index, valid = history
        # Keys are also values. The entire noise block is visible to every
        # query, but committed taps stop immediately before the seed.
        past = self._kv(context, pos)[index]
        bank = torch.cat((past, self._kv(x, positions)), dim=1)
        q = self.wq_b(self.q_norm(self.wq_a(x))).unflatten(-1, (self.g.heads, self.g.head_dim))
        q = self._rotate(q, positions[..., None])
        scores = (q.flatten(1, 2) @ bank.transpose(1, 2)) * self.g.head_dim ** -0.5
        scores = scores.masked_fill(~valid[:, None], -torch.inf).unflatten(1, (self.g.block, self.g.heads))
        peak = scores.amax(-1, keepdim=True)
        weights = (scores - peak).exp()
        denom = weights.sum(-1, keepdim=True) + (self.attn_sink[:, None] - peak).exp()
        values = (bf(weights).flatten(1, 2) @ bank).reshape_as(q)
        attended = self._rotate(bf(values / denom), -positions[..., None])
        return self.wo_b(self.wo_a(Activation.apply(attended)))


class Gate(nn.Linear):
    def __init__(self, g):
        super().__init__(g.hidden, g.experts)
        self.topk = g.topk
        nn.init.zeros_(self.bias)

    def forward(self, x):
        score = F.softplus(F.linear(x, bf(self.weight))).sqrt()
        bias = bf(self.bias)
        ids = torch.argsort(score + bias, descending=True, stable=True)[:, :self.topk]
        # Correction bias changes only the dispatch. Give it a straight-through
        # gradient through the selected scores without adding it to their value.
        weights = (score + (bias - bias.detach())).gather(1, ids)
        if self.topk > 1:
            weights = weights / (weights.sum(1, keepdim=True) + NORM_EPS)
        return ids, weights * 1.5


class Expert(nn.Module):
    def __init__(self, g, linear):
        super().__init__()
        self.w1 = linear(g.hidden, g.intermediate)
        self.w2 = linear(g.intermediate, g.hidden)
        self.w3 = linear(g.hidden, g.intermediate)

    def forward(self, x, weight=1.0):
        gate = self.w1(x).clamp_max(SWIGLU_LIMIT)
        up = self.w3(x).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        return self.w2(bf(F.silu(gate) * up * weight))


class MoE(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.gate = Gate(g)
        self.experts = nn.ModuleList(Expert(g, Routed) for _ in range(g.experts))
        self.shared_experts = Expert(g, Linear)

    def forward(self, x):
        flat = x.flatten(0, 1)
        ids, weights = self.gate(flat)
        # Run each selected expert exactly once, then sum in routing order.
        # This also bounds the lifetime of each full-rank gradient in Mode B.
        order = ids.flatten().argsort(stable=True)
        counts = ids.flatten().bincount(minlength=len(self.experts)).tolist()
        outputs = []
        for expert, indices in zip(self.experts, order.split(counts), strict=True):
            if len(indices):
                rows = indices // self.gate.topk
                outputs.append(expert(flat[rows], weights.flatten()[indices, None]))
        routed = torch.cat(outputs)[order.argsort()].view(len(flat), self.gate.topk, -1)
        return bf(routed.sum(1) + self.shared_experts(flat)).view_as(x)


def collapse(h, pre):
    return bf((h * pre[..., None]).sum(-2))


class Layer(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.attn = Attention(g)
        self.ffn = MoE(g)
        self.attn_norm = Norm(g.hidden)
        self.ffn_norm = Norm(g.hidden)
        width = g.hc_mult * g.hidden
        mix = (2 + g.hc_mult) * g.hc_mult
        for part in ('attn', 'ffn'):
            setattr(self, f'hc_{part}_fn', nn.Parameter(torch.randn(mix, width) / width ** 0.5))
            setattr(self, f'hc_{part}_base', nn.Parameter(torch.zeros(mix)))
            setattr(self, f'hc_{part}_scale', nn.Parameter(torch.ones(3)))

    def _mix(self, h, part):
        n = h.size(-2)
        flat = h.flatten(-2)
        fn, base, scale = (getattr(self, f'hc_{part}_{k}') for k in ('fn', 'base', 'scale'))
        mixes = F.linear(flat, fn) * (flat.square().mean(-1, keepdim=True) + NORM_EPS).rsqrt()
        sizes = (n, n, n * n)
        pre, post, comb = [x * s + b for x, s, b in zip(mixes.split(sizes, -1), scale,
                                                         base.split(sizes, -1), strict=True)]
        comb = comb.unflatten(-1, (n, n)).softmax(-1) + HC_EPS
        for i in range(SINKHORN_ITERS):
            if i:
                comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
            comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
        return pre.sigmoid() + HC_EPS, 2 * post.sigmoid(), comb

    def forward(self, h, previous, context, history, positions):
        # Shifted HC: each pre-mix belongs to the NEXT sublayer.
        pre, post, comb = self._mix(h, 'attn')
        x = self.attn(self.attn_norm(collapse(h, previous)), context, history, positions)
        h = bf(post[..., None] * x[..., None, :] + comb.transpose(-1, -2) @ h)
        next_pre, post, comb = self._mix(h, 'ffn')
        x = self.ffn(self.ffn_norm(collapse(h, pre)))
        return bf(post[..., None] * x[..., None, :] + comb.transpose(-1, -2) @ h), next_pre


class DSpark(nn.Module):
    def __init__(self, geometry, embedding, head, *, public=False):
        super().__init__()
        g = self.geometry = geometry
        if embedding.shape != (g.vocab, g.hidden) or head.shape != embedding.shape:
            raise ValueError('Invalid DSpark target shape')
        self.public = public
        self.source = None
        self.register_buffer('embedding', embedding.detach().bfloat16(), persistent=False)
        self.register_buffer('head', head.detach().float(), persistent=False)
        self.mtp = nn.ModuleList(Layer(g) for _ in range(g.layers))
        self.mtp[0].main_proj = Linear(len(g.taps) * g.hidden, g.hidden)
        self.mtp[0].main_norm = Norm(g.hidden)
        last = self.mtp[-1]
        last.norm = Norm(g.hidden)
        last.markov_head = nn.Module()
        last.markov_head.markov_w1 = nn.Embedding(g.vocab, g.rank)
        last.markov_head.markov_w2 = nn.Linear(g.rank, g.vocab, bias=False)
        last.confidence_head = nn.Module()
        last.confidence_head.proj = nn.Linear(g.hidden + g.rank, 1, bias=False)

    def forward(self, ids, taps, anchors, start, prefill=0):
        g = self.geometry
        offsets = torch.arange(g.block, device=ids.device)
        positions = anchors[:, None] + offsets
        tokens = torch.where(offsets == 0, ids[anchors, None], g.noise_id)
        h = self.embedding[tokens].float().unsqueeze(-2).expand(-1, -1, g.hc_mult, -1)
        pre = h.new_zeros(h.shape[:-1])
        pre[..., 0] = 1
        past = anchors[:, None] + torch.arange(-g.window, 0, device=ids.device)
        pos, index = past.clamp_min(start).unique(return_inverse=True)
        history = pos, index, F.pad(past >= start, (0, g.block), value=True)
        first = self.mtp[0]
        context = first.main_norm(first.main_proj(taps[pos - start].float()))
        for layer in self.mtp:
            if torch.is_grad_enabled():
                h, pre = checkpoint(layer, h, pre, context, history, positions,
                                    use_reentrant=False, preserve_rng_state=False)
            else:
                h, pre = layer(h, pre, context, history, positions)
        collapsed = collapse(h, pre)
        return collapsed, self.mtp[-1].norm(collapsed)

    def condition(self, pre, previous):
        last = self.mtp[-1]
        pair = bf(last.markov_head.markov_w1(previous))
        confidence = F.linear(torch.cat((pre, pair), -1), bf(last.confidence_head.proj.weight))
        return pair, confidence.squeeze(-1)

    @torch.no_grad()
    def walk(self, pre, hidden, previous):
        tokens, confidence = [], []
        code = bf(self.mtp[-1].markov_head.markov_w2.weight)
        for slot in range(self.geometry.block):
            pair, logit = self.condition(pre[:, slot], previous)
            scores = F.linear(hidden[:, slot], self.head).addmm_(pair, code.T)
            if not torch.isfinite(scores).all() or not torch.isfinite(logit).all():
                raise ValueError('Non-finite DSpark proposal')
            previous = scores.argmax(1)
            tokens.append(previous)
            confidence.append(logit.sigmoid())
        return torch.stack(tokens, 1), torch.stack(confidence, 1)

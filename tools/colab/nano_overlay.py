# SPDX-License-Identifier: Apache-2.0
"""Nano Preview MTP. See docs/NEMOCHONK_DESIGN.md and engine/model/nemochonk/schema.h."""

import json
import math
import re
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from nano_traces import atomic, digest
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

L = "mtp_layers.0."
BIAS = L + "router_biases"
OVERLAY = "draft_overlay.safetensors"


@dataclass(frozen=True)
class Shape:
    dim: int = 3072
    vocab_size: int = 262144
    n_heads: int = 16
    head_dim: int = 256
    experts: int = 512
    topk: int = 10
    latent_dim: int = 768
    expert_dim: int = 4096


def schema(c):
    d, h = c.dim, c.head_dim
    q = c.n_heads * h
    shapes = {
        "mtp_linear": (d, 2 * d),
        "mtp_norm": (d,),
        "mtp_norm_e": (d,),
        "mtp_norm_h": (d,),
        L + "attention.wq": (q, d),
        L + "attention.wk": (h, d),
        L + "attention.wv": (h, d),
        L + "attention.wo": (d, q),
        L + "attention_norm": (d,),
        L + "ffn_norm": (d,),
        L + "gate": (c.experts, d),
        L + "routed_expert_down_proj": (c.latent_dim, d),
        L + "routed_expert_norm": (c.latent_dim,),
        L + "routed_expert_up_proj": (d, c.latent_dim),
        L + "shared_experts.w1": (c.expert_dim, d),
        L + "shared_experts.w2": (d, c.expert_dim),
        L + "shortcut_moe_pre_norm": (d,),
    }
    return {**{k + ".weight": (s, "BF16") for k, s in shapes.items()}, BIAS: ((c.experts,), "F32")}


def validate(w, c):
    table = schema(c)
    if set(w) not in (set(table), set(table) - {BIAS}):
        raise ValueError("Invalid overlay keys")
    for name, t in w.items():
        shape, dtype = table[name]
        if t.shape != shape or t.dtype != {"BF16": torch.bfloat16, "F32": torch.float32}[dtype]:
            raise ValueError(f"Invalid shape or dtype: {name}")
        if not t.isfinite().all():
            raise ValueError(f"Nonfinite tensor: {name}")


class Checkpoint(ExitStack):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.index = json.loads((base / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def __getitem__(self, key):
        name = self.index[key]
        if not re.fullmatch(r"consolidated-0000[1-4]-of-00004[.]safetensors", name):
            raise ValueError("Unexpected checkpoint shard")
        if name not in self.files:
            self.files[name] = self.enter_context(safe_open(self.base / name, framework="pt"))
        return self.files[name].get_tensor(key)

    def baseline(self, c):
        w = {k: self[k] for k in schema(c)}
        validate(w, c)
        return w


def unpack(packed, scale):
    # E2M1 packs the low nibble first. Each UE8M0 exponent covers 32 values.
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8 or packed.shape[-1] != 16 * scale.shape[-1]:
        raise ValueError("Invalid MXFP4 weight or scale")
    code = torch.stack([packed & 15, packed >> 4], -1).flatten(-2)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=code.device)
    values = lut[code.long()].view(*scale.shape, 32)
    return (values * torch.exp2(scale.float() - 127).unsqueeze(-1)).flatten(-2).bfloat16()


def experts(src, c, device, leaf, rows, cols):
    bank = torch.empty(c.experts, rows, cols, device=device, dtype=torch.bfloat16)
    for i in range(c.experts):
        key = f"{L}experts.{i}.{leaf}.weight"
        bank[i].copy_(unpack(src[key].to(device), src[key + "_scale"].to(device)))
    if not bank.isfinite().all():
        raise ValueError("Nonfinite frozen expert")
    return bank


def relu2(z):
    return (16 * torch.tanh(z.float() / 16)).to(z.dtype).relu().square()


def use_grouped(x):
    return x.is_cuda and torch.cuda.get_device_capability()[0] == 9


def routed(x, ids, w1, w2):
    # Only the 10 selected rows per token enter the expert GEMMs. The banks are frozen.
    order = ids.flatten().argsort()
    grouped = x[order // ids.size(1)]
    counts = ids.flatten().bincount(minlength=len(w1))
    if use_grouped(x):
        ends = counts.cumsum(0, dtype=torch.int32)
        mid = F.grouped_mm(grouped, w1.mT, offs=ends)
        result = F.grouped_mm(relu2(mid), w2.mT, offs=ends)
    else:
        # Non-SM90 GPUs (A100, L4, RTX PRO 6000) slice active experts directly so
        # retained activation memory stays O(N * top_k) instead of O(E * max_count).
        chunks = []
        offset = 0
        for e, count in enumerate(counts.tolist()):
            if not count:
                continue
            end = offset + count
            mid = F.linear(grouped[offset:end], w1[e])
            chunks.append(F.linear(relu2(mid), w2[e]))
            offset = end
        result = torch.cat(chunks, dim=0) if chunks else grouped.new_empty(0, w2.size(1))
    return result[order.argsort()].reshape(*ids.shape, -1)


class Draft:
    def __init__(self, base, c, device):
        self.c = c
        with Checkpoint(base) as src:
            w = src.baseline(c)
            self.bias = w.pop(BIAS).to(device)
            self.master = {k: torch.nn.Parameter(v.to(device, torch.float32)) for k, v in w.items()}
            self.embedding = src["tok_embeddings.weight"].to(device)
            self.head = src["output.weight"].to(device)
            self.w1 = experts(src, c, device, "w1", c.expert_dim, c.latent_dim)
            self.w2 = experts(src, c, device, "w2", c.latent_dim, c.expert_dim)

    def norm(self, x, name):
        x = x.float()
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        return normalized.bfloat16() * self.master[name + ".weight"].bfloat16()

    def linear(self, x, name):
        return F.linear(x.bfloat16(), self.master[name + ".weight"].bfloat16())

    def mixture(self, z, shared):
        scores = F.linear(z.float(), self.master[L + "gate.weight"].bfloat16().float()).sigmoid()
        ids = (scores + self.bias).argsort(descending=True, stable=True)[:, : self.c.topk]
        weights = scores.gather(1, ids)
        weights = 3.16 * weights / weights.sum(1, keepdim=True)
        latent = self.linear(z, L + "routed_expert_down_proj")
        outputs = routed(latent, ids, self.w1, self.w2)
        mixed = (outputs.float() * weights.unsqueeze(-1)).sum(1).bfloat16()
        up = self.linear(self.norm(mixed, L + "routed_expert_norm"), L + "routed_expert_up_proj")
        mid = self.linear(shared, L + "shared_experts.w1")
        return up + self.linear(relu2(mid.float()), L + "shared_experts.w2")

    def attention(self, x, history):
        n = len(x)
        q, k, v = [self.linear(x, L + "attention.w" + key) for key in "qkv"]
        q = q.view(n, self.c.n_heads, self.c.head_dim).transpose(0, 1)
        if history is not None:
            k, v = [torch.cat((past, new)) for past, new in zip(history, (k, v))]
        # Every visible key is selected for sequences <= DSA top-k (2048). Each
        # continuation sees the real prefix and its own chain, not sibling KVs.
        pos = torch.arange(len(k), device=x.device)
        anchor = pos[:n, None]
        mask = (pos <= anchor) | ((pos >= n) & (pos % n == anchor))
        y = F.scaled_dot_product_attention(q, k[None], v[None], attn_mask=mask)
        return self.linear(y.transpose(0, 1).reshape(n, -1), L + "attention.wo"), (k, v)

    def step(self, tokens, hidden, history):
        e = self.norm(self.embedding[tokens.long()], "mtp_norm_e")
        h = self.norm(hidden, "mtp_norm_h")
        x = self.linear(torch.cat((e, h), -1), "mtp_linear")
        z = self.norm(x, L + "shortcut_moe_pre_norm")
        update, cache = self.attention(self.norm(x, L + "attention_norm"), history)
        residual = x.float() + update.float()
        mixture = self.mixture(z, self.norm(residual, L + "ffn_norm"))
        return self.norm(residual.bfloat16().float() + mixture.float(), "mtp_norm"), cache

    def rollout(self, tokens, hidden, depth):
        cache = None
        for i in range(depth):
            # Padding rows never contribute to a score or a valid branch.
            ids = F.pad(tokens[i:], (0, i))
            hidden, cache = self.step(ids, hidden, cache)
            yield hidden[: len(tokens) - i]


def check_header(path):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)) or any(len(k) > 256 for k, _ in pairs):
            raise ValueError("Duplicate or oversized header key")
        return dict(pairs)

    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= 8 << 20:
            raise ValueError("Invalid header size")
        header = json.loads(f.read(length), object_pairs_hook=unique)
    for name, attrs in header.items():
        if name != "__metadata__" and set(attrs) != {"shape", "data_offsets", "dtype"}:
            raise ValueError("Unexpected header field")


def verify(base, run, c):
    path = run / OVERLAY
    actual = digest(path)
    if path.with_suffix(".safetensors.sha256").read_text().split()[:1] != [actual]:
        raise ValueError("SHA-256 mismatch")
    check_header(path)
    w = load_file(path)
    validate(w, c)
    with Checkpoint(base) as src:
        original = src.baseline(c)
        delta = math.sqrt(
            sum(
                (t.float() - original[k].float()).square().sum(dtype=torch.float64).item()
                for k, t in w.items()
            )
        )
    if not 0 < delta < math.inf:
        raise ValueError("Invalid or zero overlay delta")
    return {"sha256": actual, "delta_l2": delta, "tensors": len(w)}


def export(base, run, c):
    state = torch.load(run / "train.pt", map_location="cpu", weights_only=True)
    weights = {k: v.bfloat16().contiguous() for k, v in state["master"].items()}
    with Checkpoint(base) as src:
        weights[BIAS] = src[BIAS]
    validate(weights, c)
    path = run / OVERLAY
    atomic(path, lambda tmp: save_file(weights, tmp))
    sha = digest(path)
    atomic(path.with_suffix(".safetensors.sha256"), lambda tmp: tmp.write_text(f"{sha}  {OVERLAY}\n"))
    return verify(base, run, c)

# SPDX-License-Identifier: Apache-2.0
"""Causal Qwen4 QSA for one unpadded, cache-free sequence.

Transformers 5.26.0 supplies the projection modules, rotary coordinates,
compression groups and selector. Gather only the selected keys and values:
masked future columns can change GEMM reductions or propagate NaNs.
"""
from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F

from .qwen4 import _prefix_invariant_linear

INDEX_QUERIES = 1024  # 4 heads x 1024 queries x 16384 groups x 4 bytes at 64K.
ATTENTION_QUERIES = 16  # One FP32 gather at 16 KV heads x 2051 keys x 256 is 512.75 MiB.


class PrefixInvariantLinears(torch.overrides.TorchFunctionMode):
    """Scope fixed-size projections to one decoder call without changing global dispatch."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.linear:
            return _prefix_invariant_linear(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))


def _index_vectors(upstream, indexer, x, rotary, counts):
    cos, sin = rotary
    width = indexer.index_head_dim
    projected = indexer.index_qk_proj(x).unflatten(-1, (-1, width))
    query = indexer.q_layernorm(projected[:, :, :-1])
    query = upstream.apply_rotary_pos_emb(query, cos=cos, sin=sin, unsqueeze_dim=2)
    # Compression associates the rotary coordinates of the first token with the entire group.
    states = torch.cat((projected[:, :, -1], cos, sin), dim=-1)
    groups, _ = upstream.prepare_compression_groups(states, counts, group_size=indexer.compress_ratio)
    keys, gc, gs = groups.split((width, cos.shape[-1], sin.shape[-1]), dim=-1)
    keys = indexer.k_layernorm(keys.float().mean(dim=2).to(projected.dtype))
    keys = upstream.apply_rotary_pos_emb(keys.unsqueeze(2), cos=gc[:, :, 0], sin=gs[:, :, 0], unsqueeze_dim=2)
    return query, keys.squeeze(2).transpose(-1, -2).float().unsqueeze(1)


def _stable_ranks(scores):
    # Transformers 5.26.0 uses topk inside select_compression_indices. Its tie
    # order can change when masked future groups extend the candidate axis.
    # Supply unique ranks with the same lower-ID tie break as the upstream
    # deterministic selector. Masking a group cannot reorder the remaining IDs.
    order = scores.argsort(dim=-1, descending=True, stable=True)
    ranks = torch.arange(scores.shape[-1], 0, -1, device=scores.device, dtype=scores.dtype)
    return scores.scatter_(-1, order, ranks.expand_as(scores))


def _index_scores(query, keys, start, stop, ratio):
    # Pad both GEMM axes, never the selector. A growing tail must not change
    # the reduction order or include the contents of unfinished groups.
    groups = stop // ratio
    rows = stop - start
    if not groups:
        return keys.new_empty((1, rows, 0))
    q = query[:, start:stop].float()
    k = keys[..., :groups]
    if rows < INDEX_QUERIES:
        q = F.pad(q, (0, 0, 0, 0, 0, INDEX_QUERIES - rows))
        k = F.pad(k, (0, (start + INDEX_QUERIES) // ratio - groups))
    scores = torch.matmul(q.contiguous(), k.contiguous())
    scores = scores.relu_().sum(dim=-2)[:, :rows, :groups] / math.sqrt(query.shape[-1])
    # A future group in the same tile can contain NaNs. Exclude it before ranking.
    complete = torch.arange(start + 1, stop + 1, device=q.device) // ratio
    return scores.masked_fill_(torch.arange(groups, device=q.device) >= complete[:, None], -math.inf)


def _selections(upstream, indexer, x, rotary, counts):
    query, keys = _index_vectors(upstream, indexer, x, rotary, counts)
    for start in range(0, x.shape[1], INDEX_QUERIES):
        stop = min(start + INDEX_QUERIES, x.shape[1])
        scores = _index_scores(query, keys, start, stop, indexer.compress_ratio)
        # The selector aligns queries to the right of the cumulative counts.
        yield upstream.select_compression_indices(_stable_ranks(scores), counts[:, :stop+1],
                                                   indexer.token_budget, group_size=indexer.compress_ratio)


def _gather(states, indices, invalid):
    # Keep the KV heads separate: GQA shares this storage across its query heads.
    selected = states.index_select(2, indices.flatten()).unflatten(2, indices.shape[1:])
    return selected.masked_fill_(invalid[:, None, :, :, None], 0)


def _attend(layer, query, key, value, indices):
    rows = indices.shape[1]
    if rows < ATTENTION_QUERIES:
        query = F.pad(query, (0, 0, 0, ATTENTION_QUERIES - rows))
        indices = F.pad(indices, (0, 0, 0, ATTENTION_QUERIES - rows), value=-1)
    # Match the physical order of the dense mask, with unused slots on the right.
    indices = indices.masked_fill(indices < 0, key.shape[2]).sort(dim=-1).values
    invalid = indices == key.shape[2]
    indices = indices.masked_fill(invalid, 0).long()
    q = query.unflatten(1, (key.shape[1], -1)).transpose(2, 3).contiguous()
    # Release each key gather before allocating the value gather.
    scores = torch.matmul(q, _gather(key, indices, invalid).transpose(-1, -2)) * layer.scaling
    scores.masked_fill_(invalid[:, None, :, None, :], torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(weights, _gather(value, indices, invalid))
    return out.transpose(1, 2)[:, :rows].flatten(2, 3)


class BlockedAttention(torch.nn.Module):
    """Use the same projection shapes inside a decoder and on standalone calls."""

    def __init__(self, layer, upstream, *, in_tiled_decoder=False):
        super().__init__()
        self.layer = layer
        self.upstream = upstream
        self.linear_mode = nullcontext if in_tiled_decoder else PrefixInvariantLinears

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None):
        if cache is not None or hidden_states.shape[0] != 1:
            raise ValueError('Expected one complete Qwen4 sequence')
        with self.linear_mode():
            return self._forward(hidden_states, position_embeddings, attention_mask)

    def _forward(self, x, position_embeddings, attention_mask):
        layer = self.layer
        width = layer.head_dim
        q, gate = layer.q_proj(x).unflatten(-1, (-1, 2*width)).chunk(2, dim=-1)
        q = layer.q_norm(q).transpose(1, 2)
        k = layer.k_norm(layer.k_proj(x).unflatten(-1, (-1, width))).transpose(1, 2)
        v = layer.v_proj(x).unflatten(-1, (-1, width)).transpose(1, 2)
        q, k = self.upstream.apply_rotary_pos_emb(q, k, *position_embeddings)
        out = torch.empty_like(gate, memory_format=torch.contiguous_format)
        start = 0
        for block in _selections(self.upstream, layer.indexer, x, position_embeddings, attention_mask):
            for indices in block.split(ATTENTION_QUERIES, dim=1):
                stop = start + indices.shape[1]
                out[:, start:stop] = _attend(layer, q[:, :, start:stop], k, v, indices)
                start = stop
        return layer.o_proj(out.flatten(2) * torch.sigmoid(gate.flatten(2))), None

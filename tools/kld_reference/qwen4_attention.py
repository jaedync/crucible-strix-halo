# SPDX-License-Identifier: Apache-2.0
"""Bound Qwen4's eager QSA temporaries without changing the set of candidate keys.

The projection and grouping order follows Transformers 5.26.0, modeling_qwen4_moe.py
(Qwen4MoeTextQSAIndexer and Qwen4MoeTextAttention). Only unpadded, cache-free
sequences enter this adapter. The upstream helpers own ranking and masking.
"""
import math

import torch

from .qwen4 import _tiled_projection

INDEX_QUERIES = 1024  # 4 heads x 1024 queries x 16384 groups x 4 bytes at 64K.
ATTENTION_QUERIES = 128  # Eager attention has more heads and uncompressed keys.


def _project(linear, x):
    # Full-sequence projections can also change FP32 reductions at a prefix boundary.
    return _tiled_projection(x, linear, linear.out_features, INDEX_QUERIES)


def _index_vectors(upstream, indexer, x, rotary, counts):
    cos, sin = rotary
    width = indexer.index_head_dim
    projected = _project(indexer.index_qk_proj, x).unflatten(-1, (-1, width))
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


def _selections(upstream, indexer, x, rotary, counts):
    query, keys = _index_vectors(upstream, indexer, x, rotary, counts)
    for start in range(0, x.shape[1], INDEX_QUERIES):
        stop = min(start + INDEX_QUERIES, x.shape[1])
        scores = torch.matmul(query[:, start:stop].float(), keys)
        scores = scores.relu_().sum(dim=-2) / math.sqrt(indexer.index_head_dim)
        # The selector aligns queries to the RIGHT of the cumulative counts. Keep
        # the left prefix for absolute KV ranks, and exclude every later count.
        yield upstream.select_compression_indices(_stable_ranks(scores), counts[:, :stop+1],
                                                   indexer.token_budget, group_size=indexer.compress_ratio)


def _query_tiles(block):
    # A partial tile can grow during prefix replay. Each tail query needs the
    # same reduction length even when later queries share its index block.
    for tile in block.split(ATTENTION_QUERIES, dim=1):
        if tile.shape[1] == ATTENTION_QUERIES:
            yield tile
        else:
            yield from tile.split(1, dim=1)


def _attend(upstream, layer, query, key, value, indices):
    mask = upstream.build_attention_mask_from_topk(layer.config, indices, query, key.shape[-2])
    return upstream.eager_attention_forward(layer, query, key, value, mask, scaling=layer.scaling)[0]


class BlockedAttention(torch.nn.Module):
    """Keep eager attention local to one loaded decoder. Never change a global backend."""

    def __init__(self, layer, upstream):
        super().__init__()
        self.layer = layer
        self.upstream = upstream

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None):
        x, layer = hidden_states, self.layer
        if cache is not None or x.shape[0] != 1:
            raise ValueError('Expected one complete Qwen4 sequence')
        if x.shape[1] <= min(INDEX_QUERIES, layer.indexer.token_budget):
            return layer(x, position_embeddings, attention_mask, cache=None)
        width = layer.head_dim
        q, gate = _project(layer.q_proj, x).unflatten(-1, (-1, 2*width)).chunk(2, dim=-1)
        q = layer.q_norm(q).transpose(1, 2)
        k = layer.k_norm(_project(layer.k_proj, x).unflatten(-1, (-1, width))).transpose(1, 2)
        v = _project(layer.v_proj, x).unflatten(-1, (-1, width)).transpose(1, 2)
        q, k = self.upstream.apply_rotary_pos_emb(q, k, *position_embeddings)
        out = torch.empty_like(gate, memory_format=torch.contiguous_format)
        start = 0
        for block in _selections(self.upstream, layer.indexer, x, position_embeddings, attention_mask):
            for indices in _query_tiles(block):
                stop = start + indices.shape[1]
                # Masked future columns still change the eager GEMM reduction order.
                out[:, start:stop] = _attend(self.upstream, layer, q[:, :, start:stop],
                                             k[:, :, :stop], v[:, :, :stop], indices)
                start = stop
        return _project(layer.o_proj, out.flatten(2) * torch.sigmoid(gate.flatten(2))), None

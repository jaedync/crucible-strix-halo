# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch CPU/ROCm operators for the Mistral 5 Nano / NemoChonk reference producer.

Every operator avoids CUDA-only extensions (Triton, CuTeDSL, cuDNN, FlashInfer) and
uses deterministic FP32 accumulation with explicit BF16 activation boundaries in the
native precision arm. Dynamic MXFP8 activation quantization and FP8 KV/indexer cache
quantization stay active in both native and fp32 precision-control arms.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_VISION_MEAN = (0.48145466, 0.4578275, 0.40821073)
_VISION_STD = (0.26862954, 0.26130258, 0.27577711)


def round_act(x: Tensor, *, native: bool) -> Tensor:
    """Round intermediate activations to BF16 in native mode, or keep FP32."""
    return x.bfloat16().float() if native else x.float()


def _expand_scales(x: Tensor, scales: Tensor, block: int) -> Tensor:
    if (*scales.shape[:-1], scales.shape[-1] * block) != x.shape:
        raise ValueError("expected one block scale per group on the last axis")
    if scales.dtype == torch.uint8:
        if bool((scales == 255).any()):
            raise ValueError("invalid UE8M0 scale byte 255")
        expanded = torch.exp2(scales.float() - 127.0)
    elif scales.dtype == torch.float32:
        expanded = scales
    else:
        raise TypeError("expected UE8M0 uint8 or float32 block scales")
    return expanded.repeat_interleave(block, dim=-1)


def dequant_mxfp4(packed: Tensor, scales: Tensor) -> Tensor:
    """Decode packed E2M1 nibbles (low nibble first) with UE8M0 per-32 scales."""
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 weights and scales must be uint8")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    table = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=packed.device)
    magnitude = table[(codes & 7).long()]
    signed = torch.where(codes < 8, magnitude, -magnitude)
    return signed * _expand_scales(codes, scales, 32)


def _to_e4m3fn_u8(x: Tensor) -> Tensor:
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)


def quant_mxfp8(weight: Tensor, scales: Tensor) -> Tensor:
    """Quantize BF16 weights to E4M3FN using validated on-disk block scales."""
    if scales.dtype == torch.float32:
        mantissa, _ = torch.frexp(scales)
        invalid = (mantissa != 0.5) | (scales < torch.finfo(torch.float32).tiny) | ~torch.isfinite(scales)
        if bool(invalid.any()):
            raise ValueError("MXFP8 weight scales must be positive normal powers of two")
    return _to_e4m3fn_u8(weight.float() / _expand_scales(weight, scales, 32))


def dequant_mxfp8(raw: Tensor, scales: Tensor) -> Tensor:
    """Dequantize E4M3FN uint8 codes with UE8M0 or FP32 per-32 scales."""
    if raw.dtype != torch.uint8:
        raise TypeError("expected E4M3FN uint8 codes")
    return raw.view(torch.float8_e4m3fn).float() * _expand_scales(raw, scales, 32)


def _block_exponent(x: Tensor, group: int, minimum: int, amax_floor: float = 0.0) -> Tensor:
    peak = x.unflatten(-1, (-1, group)).abs().amax(-1)
    if amax_floor > 0.0:
        peak = peak.clamp_min(amax_floor)
    fraction, exponent = torch.frexp(peak / 448.0)
    power = exponent - (fraction == 0.5).int()
    clamped = power.clamp(minimum, 127)
    return torch.where(fraction == 0.0, minimum, clamped)


def quant_act(x: Tensor, *, native: bool) -> tuple[Tensor, Tensor]:
    """Dynamic per-32 MXFP8 activation quantization (BF16 boundary in native mode)."""
    prepared = round_act(x, native=native)
    scales = (_block_exponent(prepared, 32, -127) + 127).to(torch.uint8)
    return quant_mxfp8(prepared, scales), scales


def fp8_cache(x: Tensor, group: int = 128, amax_floor: float = 0.0) -> tuple[Tensor, Tensor]:
    """Quantize DSA index or KV rows per 128 values with FP32 power-of-two scales."""
    xf = x.float()
    exponent = _block_exponent(xf, group, -126, amax_floor=amax_floor)
    scales = torch.exp2(exponent.float())
    blocks = xf.unflatten(-1, (-1, group))
    raw = _to_e4m3fn_u8(blocks / scales.unsqueeze(-1)).flatten(-2)
    if amax_floor == 0.0:
        scales = scales.masked_fill(blocks.eq(0).all(-1), 0.0)
    return raw, scales


def _dot_rows(inputs: Tensor, matrix: Tensor, *, row_wise: bool) -> Tensor:
    if row_wise:
        return torch.stack([matrix.mv(row) for row in inputs])
    return F.linear(inputs, matrix)


def project_linear(
    x: Tensor,
    weight: Tensor,
    scales: Tensor | None = None,
    *,
    native: bool = True,
    fp32_out: bool = False,
    row_wise: bool = True,
) -> Tensor:
    """Project [T, K] -> [T, N] with FP32 accumulation and exact MX/BF16 boundaries."""
    if scales is None:
        if weight.dtype == torch.uint8:
            raise ValueError("packed uint8 weights require block scales")
        inputs = round_act(x, native=native)
        matrix = weight.float()
    else:
        if weight.dtype == torch.uint8 and weight.shape[-1] * 2 == x.shape[-1]:
            matrix = dequant_mxfp4(weight, scales)
        else:
            raw = weight if weight.dtype == torch.uint8 else quant_mxfp8(weight, scales)
            matrix = dequant_mxfp8(raw, scales)
        inputs = dequant_mxfp8(*quant_act(x, native=native))
    out = _dot_rows(inputs, matrix, row_wise=row_wise)
    return out if fp32_out else round_act(out, native=native)


def rms_norm(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-5,
    *,
    native: bool = True,
    round_unit: bool = False,
) -> Tensor:
    """RMSNorm matching NemoChonk wide (round_unit=False) and native (round_unit=True) modes."""
    xf = x.float()
    unit = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if native and round_unit:
        unit = unit.bfloat16().float()
    return round_act(unit * weight.float(), native=native)


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-6, *, native: bool = True) -> Tensor:
    """Indexer LayerNorm in FP32 with optional BF16 output rounding."""
    out = F.layer_norm(x.float(), weight.shape, weight.float(), bias.float(), eps=eps)
    return round_act(out, native=native)


def wide_read_norm(
    streams: Tensor,
    read_logit: Tensor,
    norm_weight: Tensor,
    eps: float = 1e-5,
    *,
    native: bool = True,
) -> Tensor:
    """Mix [T, S, D] residual streams with sigmoid gates and apply wide RMSNorm."""
    if native:
        factors = read_logit.float().sigmoid().bfloat16().float()
        mix = (streams.bfloat16().float() * factors[:, None]).sum(-2).bfloat16().float()
    else:
        factors = read_logit.float().sigmoid()
        mix = (streams.float() * factors[:, None]).sum(-2)
    return rms_norm(mix, norm_weight, eps=eps, native=native, round_unit=False)


def wide_write(
    streams: Tensor,
    update: Tensor,
    write_logit: Tensor,
    retention_logit: Tensor,
    max_forget: float = 0.1,
    *,
    native: bool = True,
) -> Tensor:
    """Update [T, S, D] residual streams with retention and scaled write gates."""
    write = 2.0 * write_logit.float().sigmoid()
    retain = 1.0 - max_forget * (-retention_logit.float()).sigmoid()
    out = streams.float() * retain[:, None] + update.float().unsqueeze(-2) * write[:, None]
    return round_act(out, native=native)


def causal_conv1d(x: Tensor, kernel: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
    """Depthwise causal 1D convolution with SiLU activation, preserving unactivated history.

    Sums taps iteratively instead of unfolding into [T, C, K] to keep 64K-token
    memory bounded by 1x [T, C] rather than 4x [T, C].
    """
    full = torch.cat((history.float(), x.float()), dim=0)
    k = kernel.float()
    t_len = x.shape[0]
    acc = full[:t_len] * k[:, 0]
    for tap in range(1, k.shape[1]):
        acc = acc + full[tap:tap + t_len] * k[:, tap]
    return F.silu(acc), full[t_len:].clone()


def gdp_log_decay(
    decay: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    lower_bound: float | None = None,
) -> Tensor:
    """Row-invariant FP32 log-decay matching softplus threshold 20."""
    a_exp = a_log.float().exp()
    bias = dt_bias.float()
    rows = []
    for row in decay.float():
        val = -a_exp * F.softplus(row + bias)
        if lower_bound is not None:
            val = val.clamp_min(lower_bound)
        rows.append(val)
    return torch.stack(rows)


def _l2_unit(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def gdp_recurrence(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact sequential FP32 Gated DeltaProduct recurrence across num_householder updates."""
    query = _l2_unit(q.float()) / math.sqrt(q.shape[-1])
    keys = _l2_unit(k.float())
    vals = v.float()
    num_updates = keys.shape[2]
    outputs = []
    for t in range(len(q)):
        state = state * log_decay[t].exp()[:, None, None]
        for j in range(num_updates):
            key = keys[t, :, j, None, :]
            residual = vals[t, :, j] - (state * key).sum(-1)
            state = state + (beta[t, :, j, None] * residual).unsqueeze(-1) * key
        outputs.append((state * query[t, :, None]).sum(-1))
    return torch.stack(outputs), state


def _dsa_block_scores(iq_blk: Tensor, ik_vis: Tensor, iw_blk: Tensor, *, row_wise: bool) -> Tensor:
    _, heads, dim = iq_blk.shape
    scale = 1.0 / math.sqrt(heads * dim)
    scaled_w = iw_blk.float() * scale
    total = torch.zeros((iq_blk.shape[0], ik_vis.shape[0]), dtype=torch.float32, device=iq_blk.device)
    for h in range(heads):
        dots = _dot_rows(iq_blk[:, h, :], ik_vis, row_wise=row_wise).relu()
        total = total + dots * scaled_w[:, h, None]
    return total


def _causal_topk_block(scores: Tensor, start_pos: int, topk: int) -> Tensor:
    num_q, num_k = scores.shape
    device = scores.device
    positions = torch.arange(start_pos, start_pos + num_q, device=device)[:, None]
    key_pos = torch.arange(num_k, device=device)[None, :]
    masked = scores.masked_fill(key_pos > positions, -math.inf)
    selected = masked.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    ids = selected.masked_fill(selected > positions, num_k).sort(dim=-1).values
    padded = ids.masked_fill(ids == num_k, -1)
    if padded.shape[1] < topk:
        padded = F.pad(padded, (0, topk - padded.shape[1]), value=-1)
    return padded


def _sparse_mqa_row(q_row: Tensor, k_all: Tensor, v_all: Tensor, idx_row: Tensor) -> Tensor:
    """Attend one query row over its exact valid causal keys without padding-width drift."""
    valid = idx_row[idx_row >= 0]
    k_sel = k_all.index_select(0, valid)
    v_sel = v_all.index_select(0, valid)
    scale = 1.0 / math.sqrt(q_row.shape[-1])
    logits = torch.stack([k_sel.mv(head_q) for head_q in q_row.float()]) * scale
    probs = logits.softmax(dim=-1)
    v_t = v_sel.transpose(0, 1).contiguous()
    return torch.stack([v_t.mv(head_p) for head_p in probs])


def sparse_mqa(q: Tensor, k_all: Tensor, v_all: Tensor, indices: Tensor, *, row_wise: bool = True) -> Tensor:
    """Sparse multi-query NoPE attention over chronologically sorted top-k indices."""
    if row_wise:
        return torch.stack([_sparse_mqa_row(q[i], k_all, v_all, indices[i]) for i in range(q.shape[0])])
    rows = indices.clamp_min(0)
    logits = (q.float() @ k_all[rows].transpose(-1, -2)) / math.sqrt(q.shape[-1])
    pad = indices[:, None, :] < 0
    probs = logits.masked_fill(pad, -math.inf).softmax(dim=-1).masked_fill(pad, 0.0)
    return probs @ v_all[rows]


def blocked_dsa_attention(
    query: Tensor,
    k_all: Tensor,
    v_all: Tensor,
    iq: Tensor,
    ik_all: Tensor,
    iw: Tensor,
    *,
    start_pos: int,
    index_topk: int,
    index_query_block: int,
    attn_query_block: int,
    row_wise: bool = True,
) -> Tensor:
    """Memory-bounded causal DSA indexing + sparse MQA attention over query blocks."""
    num_q = query.shape[0]
    out = torch.empty_like(query, dtype=torch.float32)
    for q0 in range(0, num_q, index_query_block):
        q1 = min(q0 + index_query_block, num_q)
        vis_end = start_pos + q1
        if vis_end <= index_topk:
            # Before eviction, every visible causal position participates without indexing.
            block_len = q1 - q0
            positions = torch.arange(start_pos + q0, start_pos + q1, device=query.device)[:, None]
            cols = torch.arange(vis_end, device=query.device)[None, :].expand(block_len, -1)
            indices = cols.masked_fill(cols > positions, -1)
        else:
            scores = _dsa_block_scores(iq[q0:q1], ik_all[:vis_end], iw[q0:q1], row_wise=row_wise)
            indices = _causal_topk_block(scores, start_pos + q0, index_topk)
        for sub0 in range(0, q1 - q0, attn_query_block):
            sub1 = min(sub0 + attn_query_block, q1 - q0)
            out[q0 + sub0:q0 + sub1] = sparse_mqa(
                query[q0 + sub0:q0 + sub1], k_all, v_all, indices[sub0:sub1], row_wise=row_wise
            )
    return out


def route_experts(
    logits: Tensor,
    bias: Tensor,
    *,
    topk: int,
    routed_scale: float = 3.16,
    bias_space: str = "score",
) -> tuple[Tensor, Tensor, Tensor]:
    """Rank experts by post-bias sigmoid scores and normalize unbiased selected scores."""
    if not 1 <= topk <= logits.shape[-1]:
        raise ValueError("invalid router top-k")
    raw_scores = torch.stack([row.sigmoid() for row in logits.float()])
    bias_f = bias.float()
    if bias_space == "score":
        ranking = raw_scores + bias_f
    elif bias_space == "logit":
        ranking = logits.float() + bias_f
    else:
        raise ValueError("unsupported router_bias_space")
    ids = ranking.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    selected = raw_scores.gather(1, ids)
    weights = selected / selected.sum(dim=-1, keepdim=True) * routed_scale
    return ids, weights, ranking


def clamped_relu2(
    x: Tensor,
    clamp_scale: float = 16.0,
    *,
    native: bool = True,
    routed: bool = False,
) -> Tensor:
    """Tanh-clamped squared ReLU matching NemoChonk routed vs dense/shared rounding."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if native and routed:
        clamped_bf = clamped.bfloat16()
        return clamped_bf.relu().square().float()
    return round_act(clamped.relu().square(), native=native)


def precompute_freqs_cis_2d(
    head_dim: int,
    height: int,
    width: int,
    theta: float,
    device: torch.device,
) -> Tensor:
    """Pixtral 2D interleaved rotary table of shape [height * width, head_dim // 2, 2]."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    h = torch.arange(height, dtype=torch.float32, device=device)
    w = torch.arange(width, dtype=torch.float32, device=device)
    freqs_h = torch.outer(h, freqs[::2])
    freqs_w = torch.outer(w, freqs[1::2])
    angles = torch.cat(
        (
            freqs_h[:, None, :].expand(height, width, -1),
            freqs_w[None, :, :].expand(height, width, -1),
        ),
        dim=-1,
    )
    return torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).reshape(height * width, head_dim // 2, 2)


def apply_rotary_emb_vit(
    xq: Tensor,
    xk: Tensor,
    freqs_cis: Tensor,
    *,
    native: bool = True,
) -> tuple[Tensor, Tensor]:
    """Apply interleaved 2D rotary embeddings to [N, H, D] query and key tensors."""
    cos = freqs_cis[:, None, :, 0]
    sin = freqs_cis[:, None, :, 1]

    def rotate(x: Tensor) -> Tensor:
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        re, im = pairs[..., 0], pairs[..., 1]
        out = torch.stack((re * cos - im * sin, re * sin + im * cos), dim=-1).flatten(-2)
        return round_act(out, native=native)

    return rotate(xq), rotate(xk)


def vision_patch_embed(
    rgb_hwc: Tensor,
    patch_conv: Tensor,
    ln_pre: Tensor,
    *,
    patch_size: int,
    norm_eps: float,
    native: bool,
) -> Tensor:
    """Normalize RGB uint8/float image, run patch convolution, and apply ln_pre."""
    device = patch_conv.device
    mean = torch.tensor(_VISION_MEAN, dtype=torch.float32, device=device).view(1, 1, 3)
    std = torch.tensor(_VISION_STD, dtype=torch.float32, device=device).view(1, 1, 3)
    normed = ((rgb_hwc.to(device=device, dtype=torch.float32) / 255.0) - mean) / std
    chw = round_act(normed.permute(2, 0, 1).contiguous(), native=native)
    conv = F.conv2d(chw.unsqueeze(0), patch_conv.float(), stride=patch_size)
    patches = round_act(conv.squeeze(0).flatten(1).transpose(0, 1).contiguous(), native=native)
    return rms_norm(patches, ln_pre, eps=norm_eps, native=native, round_unit=False)


def vision_vit_layer(
    x: Tensor,
    weights: dict[str, Tensor],
    freqs_cis: Tensor,
    *,
    num_heads: int,
    norm_eps: float,
    native: bool,
    row_wise: bool = True,
) -> Tensor:
    """Run one Pixtral bidirectional ViT layer in deterministic FP32 accumulation."""
    n_patches, hidden = x.shape
    head_dim = hidden // num_heads
    xn = rms_norm(x, weights["attention_norm.weight"], eps=norm_eps, native=native)
    q = project_linear(xn, weights["attention.wq.weight"], native=native, row_wise=row_wise)
    k = project_linear(xn, weights["attention.wk.weight"], native=native, row_wise=row_wise)
    v = project_linear(xn, weights["attention.wv.weight"], native=native, row_wise=row_wise)
    q, k = apply_rotary_emb_vit(
        q.view(n_patches, num_heads, head_dim),
        k.view(n_patches, num_heads, head_dim),
        freqs_cis,
        native=native,
    )
    v = v.view(n_patches, num_heads, head_dim)
    qh, kh, vh = q.transpose(0, 1).float(), k.transpose(0, 1).float(), v.transpose(0, 1).float()
    scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(head_dim)
    attn = round_act((scores.softmax(dim=-1) @ vh).transpose(0, 1).contiguous().view(n_patches, hidden), native=native)
    x = round_act(x + project_linear(attn, weights["attention.wo.weight"], native=native, row_wise=row_wise), native=native)

    fn = rms_norm(x, weights["ffn_norm.weight"], eps=norm_eps, native=native)
    w1_out = project_linear(fn, weights["feed_forward.w1.weight"], native=native, row_wise=row_wise)
    w3_out = project_linear(fn, weights["feed_forward.w3.weight"], native=native, row_wise=row_wise)
    gated = round_act(F.silu(w1_out.float()) * w3_out.float(), native=native)
    ffn = project_linear(gated, weights["feed_forward.w2.weight"], native=native, row_wise=row_wise)
    return round_act(x + ffn, native=native)


def vision_merge_and_adapt(
    x: Tensor,
    ph: int,
    pw: int,
    weights: dict[str, Tensor],
    *,
    spatial_merge_size: int,
    norm_eps: float,
    native: bool,
    row_wise: bool = True,
) -> Tensor:
    """Apply pre_mm_projector_norm, channel-major 2x2 patch_merger, and GELU-tanh adapter."""
    hidden = x.shape[-1]
    x = rms_norm(x, weights["pre_mm_projector_norm.weight"], eps=norm_eps, native=native)
    grid = x.view(ph, pw, hidden).permute(2, 0, 1).unsqueeze(0)
    unfolded = F.unfold(grid, kernel_size=spatial_merge_size, stride=spatial_merge_size)
    unfolded = unfolded.squeeze(0).transpose(0, 1).contiguous()
    merged = project_linear(unfolded, weights["patch_merger.merging_layer.weight"], native=native, row_wise=row_wise)
    mid_in = project_linear(merged, weights["vision_language_adapter.w_in.weight"], native=native, row_wise=row_wise)
    mid = round_act(F.gelu(mid_in.float(), approximate="tanh"), native=native)
    return project_linear(mid, weights["vision_language_adapter.w_out.weight"], native=native, row_wise=row_wise)

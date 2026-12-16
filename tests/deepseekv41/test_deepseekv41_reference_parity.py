"""End-to-end numerical parity suite for DeepSeek-V4.1-Flash (DeepseekV41ForCausalLM).

Compares Crucible's C++ DeepseekV41CpuModel and dlopen'd libcrucible_deepseekv41_host.so
against a pure-PyTorch CPU reference implementing the exact equations from
deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/{model.py,engram.py,kernel.py}:

1. Dense 6-layer synthetic checkpoint across 2 safetensors shards + SSD ngram_embedding.safetensors:
   - Shifted 4-stream Hyper-Connections + Sinkhorn (hc_pre, transposed hc_post)
   - Engram n-gram hash (NumPy SeedSequence + PCG64 multipliers, primes, FP8 E4M3 + UE8M0 table)
   - Adjacent-pair RoPE (forward on Q/K, inverse on attention output) + YaRN on compressed layers
   - Ratio-r Compressor with persistent partial-group state across prefill -> decode
   - Two-level sparse Indexer (Level-1 candidate block max + newest-block +inf pinning, Level-2 mask)
   - Sparse attention with attn_sink and sliding-window ring buffer
   - Block-diagonal grouped wo_a + wo_b
   - sqrtsoftplus + noaux_tc MoE routing + shared expert + asymmetric swiglu_limit=10.0
2. EXL3 mul1 synthetic checkpoint matching turboderp/1.68bpw tensor layout:
   - K=1.5 (15) routed experts, K=2.0 routed experts, K=4.0/5.0 shared experts,
     K=5.0 attention + wo_a.slice.{0,1} + indexer.wq_b + engram.wkv, K=6.0 lm head
   - Independent Python EXL3 mul1 + H128 + suh/svh dequantizer vs C++ HostMul1MatVec + plugin
3. Multi-token prefill vs token-by-token autoregressive decode equivalence across window wraps,
   ratio-2 compressor odd/even boundaries, candidate block boundaries, and rolling Engram n-grams.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file as st_save_file
except ImportError:
    torch = None
    F = None
    st_save_file = None

pytestmark = pytest.mark.skipif(
    torch is None or st_save_file is None,
    reason="needs torch and safetensors",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MUL1_CONST = 0x83DCD12D
FP4_MAG = (
    torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    if torch is not None
    else None
)


def _find_build_artifacts() -> tuple[Path, Path]:
    candidates = []
    if env_dir := os.environ.get("CRUCIBLE_BUILD_DIR"):
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            REPO_ROOT / "build" / "deepseekv41",
            REPO_ROOT / "build" / "engine",
            REPO_ROOT / "build",
        ]
    )
    for d in candidates:
        driver = d / "deepseekv41_parity_driver"
        plugin = d / "lib" / "libcrucible_deepseekv41_host.so"
        if driver.is_file() and plugin.is_file():
            return driver, plugin
    pytest.skip("deepseekv41_parity_driver and libcrucible_deepseekv41_host.so not built")


# ---------------------------------------------------------------------------
# Exact CPU reference primitives matching ds1214/inference/{kernel.py,engram.py,model.py}
# ---------------------------------------------------------------------------


def _fast_round_pow2_scale(val: torch.Tensor) -> torch.Tensor:
    bits = val.contiguous().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    man = bits & 0x007FFFFF
    exp = exp + (man != 0).to(torch.int32)
    exp = exp.clamp(-126, 127)
    out_bits = (exp + 127) << 23
    return out_bits.view(torch.float32)


def ref_act_quant_inplace(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact mirror of kernel.py act_quant(..., scale_fmt='ue8m0', inplace=True)."""
    shape = x.shape
    z = x.float().view(-1, shape[-1] // block_size, block_size)
    amax = z.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    scale = _fast_round_pow2_scale(amax * (1.0 / 448.0))
    q = (z / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    x.copy_(q.view(shape).to(x.dtype))
    return x


def ref_fp4_quant_scalar(z: torch.Tensor) -> torch.Tensor:
    sign = torch.where(torch.signbit(z), -1.0, 1.0)
    ax = z.abs().unsqueeze(-1)
    errs = (ax - FP4_MAG).abs()
    # Tie-break to even index (matches F8/FP4 nearest-even).
    min_err = errs.amin(dim=-1, keepdim=True)
    is_min = errs == min_err
    even_bonus = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.int32)
    score = is_min.to(torch.int32) * 2 + (is_min.to(torch.int32) * even_bonus)
    idx = score.argmax(dim=-1)
    return sign * FP4_MAG[idx]


def ref_fp4_act_quant_inplace(x: torch.Tensor, block_size: int, scale_e4m3: bool) -> torch.Tensor:
    """Exact mirror of kernel.py fp4_act_quant(..., inplace=True)."""
    shape = x.shape
    z = x.float().view(-1, shape[-1] // block_size, block_size)
    min_amax = 6.0 * (2.0**-9) if scale_e4m3 else 6.0 * (2.0**-126)
    amax = z.abs().amax(dim=-1, keepdim=True).clamp(min=min_amax)
    if scale_e4m3:
        scale = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        scale = _fast_round_pow2_scale(amax * (1.0 / 6.0))
    q = ref_fp4_quant_scalar((z / scale).clamp(-6.0, 6.0)) * scale
    x.copy_(q.view(shape).to(x.dtype))
    return x


def ref_hc_mixes(flat: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # The host accumulates both reductions in double, then evaluates the scale in float.
    x = flat.double()
    inv_rms = 1.0 / torch.sqrt(x.square().mean(-1, keepdim=True).float() + eps)
    return F.linear(x, weight.double()).float() * inv_rms


def ref_hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = (mixes[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult))
    # Match the division in HcSplitSinkhorn. A fused reciprocal can cross a BF16 midpoint.
    ex = (comb - comb.amax(dim=-1, keepdim=True)).exp()
    comb = ex / ex.sum(dim=-1, keepdim=True) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def ref_precompute_freqs_cis(
    dim: int, seqlen: int, original_seq_len: int, base: float, factor: float, beta_fast: float, beta_slow: float
) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def ref_apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    xr = torch.view_as_real(xc * fc).flatten(-2)
    x.copy_(xr.to(x.dtype))
    return x


def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.double().square().mean(-1, keepdim=True).float()
    return (xf * (1.0 / torch.sqrt(var + eps)) * weight.float()).to(x.dtype)


def ref_sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    bsz, seqlen, n_heads, hd = q.shape
    out = torch.zeros_like(q, dtype=torch.float32)
    qf = q.float()
    kvf = kv.float()
    for b in range(bsz):
        for s in range(seqlen):
            idxs = topk_idxs[b, s]
            valid = idxs >= 0
            safe_idxs = idxs.clamp(min=0).long()
            k_sel = kvf[b, safe_idxs]  # [K, D]
            scores = torch.matmul(qf[b, s], k_sel.T) * softmax_scale  # [H, K]
            scores = scores.masked_fill(~valid.unsqueeze(0), -float("inf"))
            max_s = scores.amax(dim=-1, keepdim=True)
            max_s = torch.where(torch.isfinite(max_s), max_s, torch.full_like(max_s, -1e30))
            exps = torch.where(valid.unsqueeze(0), torch.exp(scores - max_s), torch.zeros_like(scores))
            denom = exps.sum(dim=-1, keepdim=True) + torch.exp(attn_sink.float().unsqueeze(-1) - max_s)
            out[b, s] = torch.matmul(exps.to(torch.bfloat16).float(), k_sel) / denom
    return out.to(q.dtype)


def ref_select_candidate_blocks(
    logits: torch.Tensor, compress_lens: torch.Tensor | int, topk_blocks: int, block_size: int
) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, (-width) % block_size), value=-float("inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks) == last, float("inf"))
    # Stable tie-breaking (lowest index first) matching C++ std::partial_sort on exact score ties.
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1, sorted=True)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -float("inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


# ---------------------------------------------------------------------------
# Exact Engram hash layout & state matching ds1214/inference/engram.py
# ---------------------------------------------------------------------------


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while True:
        if cand not in seen and _is_prime(cand):
            seen.add(cand)
            return cand
        cand += 1


class RefEngramHashState:
    def __init__(self, cfg_t: dict):
        self.layer_ids = list(cfg_t["engram_layer_ids"])
        self.max_ngram_size = int(cfg_t["engram_max_ngram_size"])
        self.n_heads = int(cfg_t["engram_n_heads"])
        self.vocab_size = int(cfg_t["engram_vocab_size"])
        self.pad_id = int(cfg_t["engram_pad_token_id"])
        self.compressed_vocab = int(cfg_t["engram_compressed_vocab_size"])

        # Exact PCG64 multiplier generation from engram.py.
        max_long = np.iinfo(np.int64).max
        m_max = int(max_long // self.compressed_vocab)
        half_bound = max(1, m_max // 2)
        self.multipliers: dict[int, list[int]] = {}
        self.head_primes: dict[int, list[list[int]]] = {}
        self.head_offsets: dict[int, list[list[int]]] = {}
        self.num_embeddings: list[int] = []
        seen: set[int] = set()
        for lid in self.layer_ids:
            rng = np.random.default_rng(10007 * lid)
            r = rng.integers(low=0, high=half_bound, size=(self.max_ngram_size,), dtype=np.int64)
            self.multipliers[lid] = [int(v) * 2 + 1 for v in r]
            primes_l = []
            offsets_l = []
            total = 0
            for _n in range(2, self.max_ngram_size + 1):
                p_row = []
                o_row = []
                cur = self.vocab_size - 1
                for _h in range(self.n_heads):
                    cur = _next_prime(cur, seen)
                    p_row.append(cur)
                    o_row.append(total)
                    total += cur
                primes_l.append(p_row)
                offsets_l.append(o_row)
            self.head_primes[lid] = primes_l
            self.head_offsets[lid] = offsets_l
            self.num_embeddings.append(total)

        self.hist: list[int] = [self.pad_id] * (self.max_ngram_size - 1)

    def step(self, token_ids: list[int], start_pos: int) -> np.ndarray:
        seqlen = len(token_ids)
        if start_pos == 0:
            self.hist = [self.pad_id] * (self.max_ngram_size - 1)
        window = self.hist + list(token_ids)
        self.hist = window[-(self.max_ngram_size - 1) :]
        n_cols = (self.max_ngram_size - 1) * self.n_heads
        out = np.zeros((seqlen, len(self.layer_ids), n_cols), dtype=np.int64)
        for t in range(seqlen):
            base = (self.max_ngram_size - 1) + t
            for li, lid in enumerate(self.layer_ids):
                mults = self.multipliers[lid]
                col = 0
                for n_idx, n in enumerate(range(2, self.max_ngram_size + 1)):
                    hval = int(window[base]) * mults[0]
                    for k in range(1, n):
                        hval ^= int(window[base - k]) * mults[k]
                    for h in range(self.n_heads):
                        mod = self.head_primes[lid][n_idx][h]
                        off = self.head_offsets[lid][n_idx][h]
                        out[t, li, col] = off + (hval % mod)
                        col += 1
        return out


# ---------------------------------------------------------------------------
# Independent Python EXL3 mul1 encoder & exact dequantizer (K in {15, 2, 4, 5, 6})
# ---------------------------------------------------------------------------


def _half_bits_to_f32(u16: int) -> float:
    return float(np.frombuffer(struct.pack("<H", u16), dtype=np.float16)[0])


def _decode_mul1_state(state16: int) -> float:
    p = ((state16 & 0xFFFF) * MUL1_CONST) & 0xFFFFFFFF
    bsum = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)
    base = _half_bits_to_f32(0x6400 + bsum)
    inv = _half_bits_to_f32(0x1EEE)
    bias = _half_bits_to_f32(0xC931)
    return math.fma(base, inv, bias) if hasattr(math, "fma") else (base * inv + bias)


# Mul1Pair returns a pair of half values. The two half inputs and bias are exact in float64.
_MUL1_LUT = np.array([_decode_mul1_state(s) for s in range(65536)], dtype=np.float16)


def _tile_dwords(k: int) -> int:
    if k > 8 and k % 10 == 5:
        ka = k // 10
        return 4 * (2 * ka + 1)
    return 8 * k


def _alignbit(hi: int, lo: int, s: int) -> int:
    return (((hi << 32) | lo) >> (s & 31)) & 0xFFFFFFFF


def _lane_window(k: int, t: int) -> tuple[int, int]:
    td = _tile_dwords(k)
    if k > 8 and k % 10 == 5:
        ka = k // 10
        s = 4 * t * (2 * ka + 1) + ka - 16
    else:
        s = (8 * t + 1) * k - 16
    dw = (s - 1) // 32
    d0 = ((dw % td) + td) % td
    shift = s - dw * 32
    return d0, shift


def _lane_states(k: int, w0: int, w1: int, w2: int, shift: int) -> list[int]:
    a0 = _alignbit(w0, w1, 32 - shift)
    a1 = _alignbit(w1, w2, 32 - shift)
    st = []
    if k > 8 and k % 10 == 5:
        ka = k // 10
        for j in range(8):
            end = j * ka + (j + 1) // 2 + 16
            v = (a0 >> (32 - end)) if end <= 32 else _alignbit(a0, a1, 64 - end)
            st.append(v & 0xFFFF)
        return st
    a2 = _alignbit(w2, 0, 32 - shift) if (7 * k + 16 > 64) else 0
    for j in range(8):
        end = j * k + 16
        if end <= 32:
            v = a0 >> (32 - end)
        elif end <= 64:
            v = _alignbit(a0, a1, 64 - end)
        else:
            v = _alignbit(a1, a2, 96 - end)
        st.append(v & 0xFFFF)
    return st


def _wht128_norm_np(arr: np.ndarray) -> np.ndarray:
    """Apply orthonormal 128-point WHT along the last axis of arr [..., 128]."""
    x = arr.astype(np.float32, copy=True)
    step = 1
    while step < 128:
        x = x.reshape(*arr.shape[:-1], -1, 2, step)
        u = x[..., 0, :].copy()
        v = x[..., 1, :].copy()
        x[..., 0, :] = u + v
        x[..., 1, :] = u - v
        x = x.reshape(arr.shape)
        step <<= 1
    return x * np.float32(1.0 / math.sqrt(128.0))


class Exl3RefLinear:
    """Exact independent Python EXL3 mul1 reference: suh -> f16 -> H128 -> f16 -> W_hat -> H128 -> svh."""

    def __init__(self, w_hat: np.ndarray, suh_f16: np.ndarray, svh_f16: np.ndarray):
        self.w_hat = w_hat.astype(np.float32)  # [out_dim, in_dim]
        self.suh = suh_f16.astype(np.float16)
        self.svh = svh_f16.astype(np.float16)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float().numpy()
        orig = xf.shape
        x2 = xf.reshape(-1, orig[-1])
        in_d = orig[-1]
        out_d = self.w_hat.shape[0]
        xh = np.empty_like(x2, dtype=np.float32)
        for blk in range(0, in_d, 128):
            su = self.suh[blk : blk + 128]
            xb = (x2[:, blk : blk + 128].astype(np.float16) * su).astype(np.float16).astype(np.float32)
            xh[:, blk : blk + 128] = _wht128_norm_np(xb).astype(np.float16).astype(np.float32)
        # Exact FP32 reduction matching GPU/host EXL3 lane order (for each 16-row tile: rows 0,1,8,9,2,3,10,11,...).
        n_rows = x2.shape[0]
        partial = np.zeros((n_rows, out_d), dtype=np.float32)
        a_blocks = in_d // 16
        lane_row_order = (0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)
        for a in range(a_blocks):
            base = a * 16
            for r_off in lane_row_order:
                col_idx = base + r_off
                partial += xh[:, col_idx : col_idx + 1] * self.w_hat[:, col_idx][None, :]
        y = np.empty_like(partial, dtype=np.float32)
        for blk in range(0, out_d, 128):
            yb = _wht128_norm_np(partial[:, blk : blk + 128])
            y[:, blk : blk + 128] = yb * self.svh[blk : blk + 128].astype(np.float32)
        return torch.from_numpy(y.reshape(*orig[:-1], out_d))


def make_exl3_mul1_tensors(
    rng: np.random.Generator, in_dim: int, out_dim: int, k: int, scale: float
) -> tuple[dict, Exl3RefLinear]:
    """Create random EXL3 mul1 safetensors tensors + independent Python EXL3 mul1 reference linear."""
    assert in_dim % 128 == 0 and out_dim % 128 == 0
    a_blocks = in_dim // 16
    b_blocks = out_dim // 16
    td = _tile_dwords(k)
    words_u16 = td * 2
    trellis_u32 = rng.integers(0, 1 << 32, size=(a_blocks, b_blocks, td), dtype=np.uint32)
    trellis_i16 = trellis_u32.view(np.int16).reshape(a_blocks, b_blocks, words_u16).copy()
    suh_f16 = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(in_dim,))
    svh_f16 = (rng.uniform(0.5, 1.0, size=(out_dim,)) * scale).astype(np.float16)
    mul1_i32 = np.array(np.uint32(MUL1_CONST).view(np.int32), dtype=np.int32)

    # Independent dequantization of W_hat[out_dim, in_dim] in transformed domain.
    w_hat = np.zeros((out_dim, in_dim), dtype=np.float32)
    for a in range(a_blocks):
        for b in range(b_blocks):
            tile = trellis_u32[a, b]
            for lane in range(32):
                d0, shift = _lane_window(k, lane)
                w0 = int(tile[d0])
                w1 = int(tile[(d0 + 1) % td])
                w2 = int(tile[(d0 + 2) % td])
                st = _lane_states(k, w0, w1, w2, shift)
                r0 = 2 * (lane & 3)
                c0 = lane >> 2
                rows = (r0, r0 + 1, r0 + 8, r0 + 9)
                for e in range(4):
                    w_hat[b * 16 + c0, a * 16 + rows[e]] = _MUL1_LUT[st[e]]
                    w_hat[b * 16 + c0 + 8, a * 16 + rows[e]] = _MUL1_LUT[st[e + 4]]

    tensors = {
        "trellis": torch.from_numpy(trellis_i16),
        "suh": torch.from_numpy(suh_f16),
        "svh": torch.from_numpy(svh_f16),
        "mul1": torch.tensor(int(mul1_i32), dtype=torch.int32),
    }
    return tensors, Exl3RefLinear(w_hat, suh_f16, svh_f16)


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU Reference Transformer mirroring ds1214/inference/model.py
# ---------------------------------------------------------------------------


class RefDeepseekV41Model:
    def __init__(self, cfg: dict, weights: dict[str, torch.Tensor], engram_tables: dict[int, torch.Tensor]):
        self.cfg = cfg
        t = cfg["text_config"]
        self.t = t
        self.w = weights
        self.engram_tables = engram_tables
        self.engram_hash = RefEngramHashState(t) if t.get("engram_layer_ids") else None
        self.max_seq_len = 256
        self.freqs_slide = ref_precompute_freqs_cis(
            t["qk_rope_head_dim"], self.max_seq_len, 0, t["rope_theta"], 1.0, 32, 1
        )
        self.freqs_comp = ref_precompute_freqs_cis(
            t["qk_rope_head_dim"],
            self.max_seq_len,
            t["rope_scaling"]["original_max_position_embeddings"],
            t["compress_rope_theta"],
            t["rope_scaling"]["factor"],
            t["rope_scaling"]["beta_fast"],
            t["rope_scaling"]["beta_slow"],
        )
        self.reset_state()

    def reset_state(self):
        t = self.t
        n_layers = t["num_hidden_layers"]
        self.win_kv = [torch.zeros(1, t["sliding_window"], t["head_dim"], dtype=torch.bfloat16) for _ in range(n_layers)]
        self.comp_kv: dict[int, torch.Tensor] = {}
        self.idx_k: dict[int, torch.Tensor] = {}
        self.comp_kv_state: dict[int, torch.Tensor] = {}
        self.comp_sc_state: dict[int, torch.Tensor] = {}
        for lid in t["kv_source_layer_ids"]:
            r = t["compress_ratios"][lid]
            self.comp_kv[lid] = torch.zeros(1, self.max_seq_len // r, t["head_dim"], dtype=torch.bfloat16)
            self.idx_k[lid] = torch.zeros(1, self.max_seq_len // r, t["index_head_dim"], dtype=torch.bfloat16)
            if r > 1:
                self.comp_kv_state[lid] = torch.zeros(1, r, t["head_dim"], dtype=torch.float32)
                self.comp_sc_state[lid] = torch.full((1, r, t["head_dim"]), -float("inf"), dtype=torch.float32)

    def _lin(self, x: torch.Tensor, name: str, out_bf16: bool = True) -> torch.Tensor:
        w = self.w[name]
        y = w.apply(x) if isinstance(w, Exl3RefLinear) else F.linear(x.double(), w.double()).float()
        return y.to(torch.bfloat16) if out_bf16 else y

    def forward(
        self,
        token_ids: list[int],
        start_pos: int,
        moe_top_k: int = 0,
        moe_alpha_norm: bool = False,
    ) -> torch.Tensor:
        t = self.t
        seqlen = len(token_ids)
        end_pos = start_pos + seqlen
        eps = float(t["rms_norm_eps"])
        hc = int(t["hc_mult"])
        hd = int(t["head_dim"])
        rd = int(t["qk_rope_head_dim"])
        nh = int(t["num_attention_heads"])
        win = int(t["sliding_window"])
        og = int(t["o_groups"])
        olora = int(t["o_lora_rank"])

        engram_hashes = self.engram_hash.step(token_ids, start_pos) if self.engram_hash else None
        ids_t = torch.tensor([token_ids], dtype=torch.long)
        h = F.embedding(ids_t, self.w["embed.weight"].to(torch.bfloat16))
        h = h.unsqueeze(2).repeat(1, 1, hc, 1)  # [1, S, HC, D]
        pre_mix = torch.zeros(1, seqlen, hc, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0

        shared_comp_kv = None
        shared_idx_k = None
        shared_topk = None
        shared_cand = None

        for l in range(t["num_hidden_layers"]):
            lp = f"layers.{l}"
            # 1. Engram
            if l in t["engram_layer_ids"]:
                slot = t["engram_layer_ids"].index(l)
                h_ids = torch.from_numpy(engram_hashes[:, slot, :])  # [S, n_cols]
                emb = self.engram_tables[l][h_ids].flatten(-2).unsqueeze(0)  # [1, S, concat]
                kv_e = self._lin(emb, f"{lp}.engram.wkv.weight", out_bf16=True)
                key_e, val_e = kv_e.split([hc * t["hidden_size"], t["hidden_size"]], dim=-1)
                key_e = key_e.float().unflatten(-1, (hc, t["hidden_size"]))
                qw = self.w[f"{lp}.engram.q_weight"].float()
                kw = self.w[f"{lp}.engram.k_weight"].float()
                hf = h.float()
                # The host rounds the norm and dot reductions to FP32 only after the last dimension.
                rstd_h = 1.0 / torch.sqrt(hf.double().square().mean(-1).float() + eps)
                rstd_k = 1.0 / torch.sqrt(key_e.double().square().mean(-1).float() + eps)
                dot = (hf.double() * (qw * kw) * key_e).sum(-1).float() * (rstd_h * rstd_k) * (t["hidden_size"] ** -0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
                h = (hf + gate.unsqueeze(-1) * val_e.float().unsqueeze(-2)).to(torch.bfloat16)

            # 2. Shifted HC Attention sub-block
            residual = h
            flat = h.flatten(2).float()
            mixes_a = ref_hc_mixes(flat, self.w[f"{lp}.hc_attn_fn"], eps)
            attn_pre, attn_post, attn_comb = ref_hc_split_sinkhorn(
                mixes_a,
                self.w[f"{lp}.hc_attn_scale"].float(),
                self.w[f"{lp}.hc_attn_base"].float(),
                hc,
                t["hc_sinkhorn_iters"],
                t["hc_eps"],
            )
            x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
            x = ref_rms_norm(x, self.w[f"{lp}.attn_norm.weight"], eps)

            ratio = t["compress_ratios"][l]
            freqs_all = self.freqs_comp if ratio > 0 else self.freqs_slide
            freqs = freqs_all[start_pos:end_pos]

            qr = ref_rms_norm(self._lin(x, f"{lp}.attn.wq_a.weight"), self.w[f"{lp}.attn.q_norm.weight"], eps)
            q = self._lin(qr, f"{lp}.attn.wq_b.weight").unflatten(-1, (nh, hd))
            ref_apply_rotary_emb(q[..., -rd:], freqs, inverse=False)

            wkv = ref_rms_norm(self._lin(x, f"{lp}.attn.wkv.weight"), self.w[f"{lp}.attn.kv_norm.weight"], eps)
            ref_apply_rotary_emb(wkv[..., -rd:], freqs, inverse=False)
            ref_act_quant_inplace(wkv, 32)
            if start_pos == 0:
                if seqlen <= win:
                    self.win_kv[l][:, :seqlen] = wkv
                else:
                    cutoff = seqlen % win
                    self.win_kv[l][:, cutoff:win], self.win_kv[l][:, :cutoff] = wkv[:, -win:].split(
                        [win - cutoff, cutoff], dim=1
                    )
                win_bank = wkv
                end_v = torch.arange(seqlen).unsqueeze(1)
                w_idxs = (end_v - win + 1).clamp(0) + torch.arange(min(seqlen, win))
                w_idxs = torch.where(w_idxs > end_v, -1, w_idxs).int().unsqueeze(0)
            else:
                self.win_kv[l][:, start_pos % win] = wkv.squeeze(1)
                win_bank = self.win_kv[l]
                oldest = start_pos % win + 1
                w_idxs = torch.cat([torch.arange(oldest, win), torch.arange(oldest)])
                w_idxs = torch.where(w_idxs > start_pos, -1, w_idxs).int().view(1, 1, -1)

            kv_bank = win_bank
            topk_idxs = w_idxs

            if ratio > 0:
                comp_len = end_pos // ratio
                latent = None
                is_kv_src = l in t["kv_source_layer_ids"]
                is_idx_src = l in t["index_source_layer_ids"]
                if is_kv_src:
                    shared_comp_kv = self.comp_kv[l]
                    if ratio == 1:
                        latent = ref_rms_norm(
                            self._lin(x, f"{lp}.attn.compressor.wkv.weight"),
                            self.w[f"{lp}.attn.compressor.norm.weight"],
                            eps,
                        )
                    else:
                        ckv = self._lin(x.float(), f"{lp}.attn.compressor.wkv.weight", out_bf16=False)
                        csc = self._lin(x.float(), f"{lp}.attn.compressor.wgate.weight", out_bf16=False)
                        if start_pos == 0:
                            should = seqlen >= ratio
                            rem = seqlen % ratio
                            cut = seqlen - rem
                            if rem:
                                ckv, self.comp_kv_state[l][:, :rem] = ckv.split([cut, rem], dim=1)
                                csc, self.comp_sc_state[l][:, :rem] = csc.split([cut, rem], dim=1)
                            if should:
                                ckv = ckv.unflatten(1, (-1, ratio))
                                csc = csc.unflatten(1, (-1, ratio))
                                pooled = (ckv * csc.softmax(dim=2)).sum(dim=2)
                                latent = ref_rms_norm(
                                    pooled.to(torch.bfloat16), self.w[f"{lp}.attn.compressor.norm.weight"], eps
                                )
                        else:
                            slot = start_pos % ratio
                            self.comp_kv_state[l][:, slot] = ckv.squeeze(1)
                            self.comp_sc_state[l][:, slot] = csc.squeeze(1)
                            if (start_pos + 1) % ratio == 0:
                                pooled = (self.comp_kv_state[l] * self.comp_sc_state[l].softmax(dim=1)).sum(
                                    dim=1, keepdim=True
                                )
                                latent = ref_rms_norm(
                                    pooled.to(torch.bfloat16), self.w[f"{lp}.attn.compressor.norm.weight"], eps
                                )

                if is_idx_src:
                    if comp_len == 0:
                        shared_topk = torch.empty(1, seqlen, 0, dtype=torch.int32)
                    else:
                        if is_kv_src and latent is not None:
                            f_lat = (
                                freqs_all[: seqlen - seqlen % ratio : ratio]
                                if start_pos == 0
                                else freqs_all[start_pos + 1 - ratio].unsqueeze(0)
                            )
                            ik = ref_rms_norm(
                                self._lin(latent, f"{lp}.attn.indexer.wk.weight"),
                                self.w[f"{lp}.attn.indexer.k_norm.weight"],
                                eps,
                            )
                            ref_apply_rotary_emb(ik[..., -rd:], f_lat, inverse=False)
                            ref_fp4_act_quant_inplace(ik, 32, scale_e4m3=False)
                            self.idx_k[l][:, start_pos // ratio : start_pos // ratio + ik.size(1)] = ik
                        if is_kv_src:
                            shared_idx_k = self.idx_k[l]
                        iq = self._lin(qr, f"{lp}.attn.indexer.wq_b.weight").unflatten(
                            -1, (t["index_n_heads"], t["index_head_dim"])
                        )
                        ref_apply_rotary_emb(iq[..., -rd:], freqs, inverse=False)
                        ref_fp4_act_quant_inplace(iq, 32, scale_e4m3=False)
                        ik_view = shared_idx_k[:, :comp_len]
                        w_idx = self._lin(x, f"{lp}.attn.indexer.weights_proj.weight").float() * (
                            (t["index_head_dim"] ** -0.5) * (t["index_n_heads"] ** -0.5)
                        )
                        iscore = torch.einsum("bshd,btd->bsht", iq.float(), ik_view.float())
                        iscore = (iscore.relu() * w_idx.unsqueeze(-1)).sum(dim=2)
                        if start_pos == 0:
                            clens = (torch.arange(1, seqlen + 1) // ratio).unsqueeze(-1)
                            iscore = iscore.masked_fill(torch.arange(comp_len) >= clens, -float("inf"))
                        else:
                            clens = comp_len
                        cand_src = int(t["candidate_source_layer_id"])
                        if l == cand_src:
                            shared_cand = ref_select_candidate_blocks(
                                iscore, clens, int(t["candidate_topk_blocks"]), int(t["candidate_block_size"])
                            )
                        elif 0 <= cand_src < l:
                            iscore = iscore.masked_fill(~shared_cand, -float("inf"))
                        tk = min(int(t["index_topk"]), comp_len)
                        sel = iscore.topk(tk, dim=-1, sorted=True).indices.sort(dim=-1).values
                        shared_topk = torch.where(sel < clens, sel + win_bank.size(1), -1).int()

                if latent is not None:
                    f_lat = (
                        freqs_all[: seqlen - seqlen % ratio : ratio]
                        if start_pos == 0
                        else freqs_all[start_pos + 1 - ratio].unsqueeze(0)
                    )
                    ref_apply_rotary_emb(latent[..., -rd:], f_lat, inverse=False)
                    ref_fp4_act_quant_inplace(latent, 16, scale_e4m3=True)
                    self.comp_kv[l][:, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent

                kv_bank = torch.cat([kv_bank, shared_comp_kv[:, :comp_len]], dim=1)
                topk_idxs = torch.cat([topk_idxs, shared_topk], dim=-1)

            o = ref_sparse_attn(q, kv_bank, self.w[f"{lp}.attn.attn_sink"], topk_idxs, hd**-0.5)
            ref_apply_rotary_emb(o[..., -rd:], freqs, inverse=True)
            o = o.view(1, seqlen, og, -1)
            ref_act_quant_inplace(o, 32)
            if f"{lp}.attn.wo_a.slice.0.weight" in self.w:
                slices_out = [self._lin(o[:, :, g, :], f"{lp}.attn.wo_a.slice.{g}.weight") for g in range(og)]
                o_proj = torch.stack(slices_out, dim=2)
            else:
                wo_a = self.w[f"{lp}.attn.wo_a.weight"].float().view(og, olora, -1)
                o_proj = torch.einsum("bsgd,grd->bsgr", o.float(), wo_a).to(torch.bfloat16)
            attn_out = self._lin(o_proj.flatten(2), f"{lp}.attn.wo_b.weight")
            h = (
                attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(-2)
                + (attn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=2)
            ).to(torch.bfloat16)

            # 3. Shifted HC MoE FFN sub-block
            residual = h
            flat = h.flatten(2).float()
            mixes_f = ref_hc_mixes(flat, self.w[f"{lp}.hc_ffn_fn"], eps)
            ffn_pre, ffn_post, ffn_comb = ref_hc_split_sinkhorn(
                mixes_f,
                self.w[f"{lp}.hc_ffn_scale"].float(),
                self.w[f"{lp}.hc_ffn_base"].float(),
                hc,
                t["hc_sinkhorn_iters"],
                t["hc_eps"],
            )
            x = (attn_pre.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
            x = ref_rms_norm(x, self.w[f"{lp}.ffn_norm.weight"], eps)

            x2 = x.view(-1, t["hidden_size"])
            scores = F.linear(x2.double(), self.w[f"{lp}.ffn.gate.weight"].double()).float() / float(t["gate_temp"])
            scores = F.softplus(scores).sqrt()
            bias = self.w[f"{lp}.ffn.gate.bias"].float()
            native_k = int(t["num_experts_per_tok"])
            active_k = moe_top_k if moe_top_k > 0 else native_k
            denom_k = native_k if (moe_alpha_norm and active_k != native_k) else active_k
            select_k = max(active_k, denom_k)
            sel_idx = (scores + bias).topk(select_k, dim=-1).indices
            topk_idx = sel_idx[:, :active_k]
            topk_w = scores.gather(1, topk_idx)
            denom_w = scores.gather(1, sel_idx[:, :denom_k])
            if t["norm_topk_prob"] and (native_k > 1 or denom_k > 1):
                topk_w = topk_w / (denom_w.sum(dim=-1, keepdim=True) + 1e-20)
            topk_w = topk_w * float(t["routed_scaling_factor"])

            y_moe = torch.zeros_like(x2, dtype=torch.float32)
            limit = float(t["swiglu_limit"])
            for e in range(t["n_routed_experts"]):
                row_i, top_j = torch.where(topk_idx == e)
                if row_i.numel() == 0:
                    continue
                xe = x2[row_i]
                g1 = self._lin(xe, f"{lp}.ffn.experts.{e}.w1.weight").float()
                u3 = self._lin(xe, f"{lp}.ffn.experts.{e}.w3.weight").float()
                if limit > 0:
                    u3 = u3.clamp(-limit, limit)
                    g1 = g1.clamp(max=limit)
                act = (F.silu(g1) * u3) * topk_w[row_i, top_j].unsqueeze(-1)
                y_moe[row_i] += self._lin(act.to(torch.bfloat16), f"{lp}.ffn.experts.{e}.w2.weight").float()

            # Shared expert
            gs = self._lin(x2, f"{lp}.ffn.shared_experts.w1.weight").float()
            us = self._lin(x2, f"{lp}.ffn.shared_experts.w3.weight").float()
            if limit > 0:
                us = us.clamp(-limit, limit)
                gs = gs.clamp(max=limit)
            y_moe += self._lin((F.silu(gs) * us).to(torch.bfloat16), f"{lp}.ffn.shared_experts.w2.weight").float()
            ffn_out = y_moe.to(torch.bfloat16).view(1, seqlen, t["hidden_size"])
            h = (
                ffn_post.unsqueeze(-1) * ffn_out.float().unsqueeze(-2)
                + (ffn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=2)
            ).to(torch.bfloat16)
            pre_mix = ffn_pre

        final_h = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        final_h = ref_rms_norm(final_h, self.w["norm.weight"], eps)
        logits = self._lin(final_h[:, -1], "head.weight", out_bf16=False)
        return logits.squeeze(0)


# ---------------------------------------------------------------------------
# Synthetic checkpoint builders (dense 2-shard & EXL3 mul1 K=1.5/2/4/5/6)
# ---------------------------------------------------------------------------


def _build_synthetic_checkpoint(
    out_dir: Path, seed: int, use_exl3: bool, flash_1214: bool = False, n_routed_experts: int = 4
) -> tuple[dict, dict[str, torch.Tensor], dict[int, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # EXL3 requires in_dim % 128 == 0 and out_dim % 128 == 0 for quantized matrices.
    dim = 128
    vocab = 256
    n_layers = 6
    n_heads = 4
    head_dim = 64
    q_lora_rank = 128 if use_exl3 else 64
    o_groups = 2
    o_lora_rank = 128 if use_exl3 else 32
    o_group_in = (n_heads * head_dim) // o_groups  # 128
    # Use 8 indexer heads (matches real 32-head dense scoring) so relu(q.k) avoids all-zero score ties.
    idx_heads = 8
    idx_hd = 32
    moe_inter = 128 if use_exl3 else 64

    engram_hash_helper = RefEngramHashState(
        {
            "engram_layer_ids": [1],
            "engram_max_ngram_size": 3,
            "engram_n_heads": 4,
            "engram_vocab_size": 64,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": vocab,
        }
    )

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab,
            "hidden_size": dim,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "head_dim": head_dim,
            "q_lora_rank": q_lora_rank,
            "o_lora_rank": o_lora_rank,
            "o_groups": o_groups,
            "qk_rope_head_dim": 16,
            "sliding_window": 6,
            "compress_ratios": [0, 0, 2, 2, 1, 1],
            "kv_source_layer_ids": [2, 4],
            "index_source_layer_ids": [2, 4, 5],
            "candidate_source_layer_id": 4,
            "index_n_heads": idx_heads,
            "index_head_dim": idx_hd,
            "index_topk": 4,
            "candidate_topk_blocks": 2,
            "candidate_block_size": 4,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "compress_rope_theta": 40000.0,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 8.0,
                "original_max_position_embeddings": 64,
                "beta_fast": 32,
                "beta_slow": 1,
            },
            "n_routed_experts": n_routed_experts,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "moe_intermediate_size": moe_inter,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "hidden_act": "silu",
            "gate_temp": 1.0,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
            "swiglu_limit": 10.0,
            "engram_layer_ids": [1],
            "engram_num_embeddings": engram_hash_helper.num_embeddings,
            "engram_max_ngram_size": 3,
            "engram_vocab_size": 64,
            "engram_n_heads": 4,
            "engram_head_dim": 32,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": vocab,
            "num_nextn_predict_layers": 0,
            "max_position_embeddings": 1024,
            "eos_token_id": 1,
        },
    }
    if use_exl3:
        cfg["quantization_config"] = {
            "quant_method": "exl3",
            "codebook": "mul1",
            "bits": 1.68,
            "head_bits": 6,
            "mtp_bits": 2,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}
    ref_weights: dict[str, torch.Tensor] = {}

    def rand_bf16(shape: tuple[int, ...], std: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, dtype=torch.float32) * std).to(torch.bfloat16)

    def rand_f32(shape: tuple[int, ...], std: float = 0.08) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float32) * std

    def add_dense(target_shard: dict, name: str, tensor: torch.Tensor):
        target_shard[name] = tensor
        ref_weights[name] = tensor.float().clone()

    def add_linear(target_shard: dict, prefix: str, in_d: int, out_d: int, k_exl3: int | None, std: float = 0.08):
        if use_exl3 and k_exl3 is not None and (in_d % 128 == 0) and (out_d % 128 == 0):
            exl, w_eff = make_exl3_mul1_tensors(rng, in_d, out_d, k_exl3, scale=std)
            for suffix, val in exl.items():
                target_shard[f"{prefix}.{suffix}"] = val
            ref_weights[f"{prefix}.weight"] = w_eff
        else:
            w = rand_bf16((out_d, in_d), std=std)
            target_shard[f"{prefix}.weight"] = w
            ref_weights[f"{prefix}.weight"] = w.float()

    add_dense(shard1, "embed.weight", rand_bf16((vocab, dim), std=0.15))
    add_dense(shard2, "norm.weight", (torch.ones(dim) + torch.randn(dim) * 0.05).to(torch.bfloat16))
    add_linear(shard2, "head", dim, vocab, k_exl3=6, std=0.06)

    hc = 4
    mix_hc = (2 + hc) * hc
    engram_tables: dict[int, torch.Tensor] = {}
    engram_file_tensors: dict[str, torch.Tensor] = {}

    for l in range(n_layers):
        sh = shard1 if l < 3 else shard2
        lp = f"layers.{l}"
        add_dense(sh, f"{lp}.attn_norm.weight", (torch.ones(dim) + torch.randn(dim) * 0.05).to(torch.bfloat16))
        add_dense(sh, f"{lp}.ffn_norm.weight", (torch.ones(dim) + torch.randn(dim) * 0.05).to(torch.bfloat16))
        add_dense(sh, f"{lp}.hc_attn_fn", rand_f32((mix_hc, hc * dim), std=0.03))
        add_dense(sh, f"{lp}.hc_attn_base", rand_f32((mix_hc,), std=0.15))
        add_dense(sh, f"{lp}.hc_attn_scale", torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32))
        add_dense(sh, f"{lp}.hc_ffn_fn", rand_f32((mix_hc, hc * dim), std=0.03))
        add_dense(sh, f"{lp}.hc_ffn_base", rand_f32((mix_hc,), std=0.15))
        add_dense(sh, f"{lp}.hc_ffn_scale", torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32))

        add_dense(sh, f"{lp}.attn.attn_sink", rand_f32((n_heads,), std=0.25))
        add_linear(sh, f"{lp}.attn.wq_a", dim, q_lora_rank, k_exl3=5, std=0.06)
        add_dense(sh, f"{lp}.attn.q_norm.weight", (torch.ones(q_lora_rank) + torch.randn(q_lora_rank) * 0.05).to(torch.bfloat16))
        add_linear(sh, f"{lp}.attn.wq_b", q_lora_rank, n_heads * head_dim, k_exl3=5, std=0.05)
        add_linear(sh, f"{lp}.attn.wkv", dim, head_dim, k_exl3=None, std=0.06)
        add_dense(sh, f"{lp}.attn.kv_norm.weight", (torch.ones(head_dim) + torch.randn(head_dim) * 0.05).to(torch.bfloat16))

        if use_exl3:
            for g in range(o_groups):
                exl, ref_lin = make_exl3_mul1_tensors(rng, o_group_in, o_lora_rank, 5, scale=0.05)
                for suffix, val in exl.items():
                    sh[f"{lp}.attn.wo_a.slice.{g}.{suffix}"] = val
                ref_weights[f"{lp}.attn.wo_a.slice.{g}.weight"] = ref_lin
        else:
            add_dense(sh, f"{lp}.attn.wo_a.weight", rand_bf16((o_groups * o_lora_rank, o_group_in), std=0.06))
        add_linear(sh, f"{lp}.attn.wo_b", o_groups * o_lora_rank, dim, k_exl3=5, std=0.05)

        ratio = cfg["text_config"]["compress_ratios"][l]
        if l in cfg["text_config"]["kv_source_layer_ids"]:
            add_dense(sh, f"{lp}.attn.compressor.wkv.weight", rand_f32((head_dim, dim), std=0.06) if ratio > 1 else rand_bf16((head_dim, dim), std=0.06))
            if ratio > 1:
                add_dense(sh, f"{lp}.attn.compressor.wgate.weight", rand_f32((head_dim, dim), std=0.06))
            add_dense(sh, f"{lp}.attn.compressor.norm.weight", (torch.ones(head_dim) + torch.randn(head_dim) * 0.05).to(torch.bfloat16))

        if l in cfg["text_config"]["index_source_layer_ids"]:
            add_linear(sh, f"{lp}.attn.indexer.wq_b", q_lora_rank, idx_heads * idx_hd, k_exl3=5, std=0.05)
            add_dense(sh, f"{lp}.attn.indexer.weights_proj.weight", rand_bf16((idx_heads, dim), std=0.06))
            if l in cfg["text_config"]["kv_source_layer_ids"]:
                add_dense(sh, f"{lp}.attn.indexer.wk.weight", rand_bf16((idx_hd, head_dim), std=0.06))
                add_dense(sh, f"{lp}.attn.indexer.k_norm.weight", (torch.ones(idx_hd) + torch.randn(idx_hd) * 0.05).to(torch.bfloat16))

        if l in cfg["text_config"]["engram_layer_ids"]:
            slot = cfg["text_config"]["engram_layer_ids"].index(l)
            n_rows = engram_hash_helper.num_embeddings[slot]
            # Exact FP8 E4M3FN + UE8M0 scale storage matching ngram_embedding.safetensors!
            raw_fp8 = (torch.randn(n_rows, 32) * 1.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            # Pick clean UE8M0 scales around 2^-3 .. 2^-1 (exponents 124..126).
            sc_bytes = torch.randint(124, 127, (n_rows, 1), dtype=torch.uint8)
            sc_ue8m0 = sc_bytes.view(torch.float8_e8m0fnu)
            engram_file_tensors[f"layers.{l}.engram.embed.weight"] = raw_fp8
            engram_file_tensors[f"layers.{l}.engram.embed.scale"] = sc_ue8m0
            engram_tables[l] = (raw_fp8.float() * sc_ue8m0.float()).to(torch.bfloat16)

            engram_concat = (3 - 1) * 4 * 32  # 256
            add_linear(sh, f"{lp}.engram.wkv", engram_concat, dim * (hc + 1), k_exl3=5, std=0.04)
            add_dense(sh, f"{lp}.engram.q_weight", (torch.ones(hc, dim) + torch.randn(hc, dim) * 0.05).to(torch.bfloat16))
            add_dense(sh, f"{lp}.engram.k_weight", (torch.ones(hc, dim) + torch.randn(hc, dim) * 0.05).to(torch.bfloat16))

        add_dense(sh, f"{lp}.ffn.gate.weight", rand_f32((n_routed_experts, dim), std=0.08))
        add_dense(sh, f"{lp}.ffn.gate.bias", rand_f32((n_routed_experts,), std=0.1))
        # Each pair uses the trellis width codes for gate/up and down, respectively.
        if flash_1214:
            k_exp, k_down = [(2, 2), (15, 25), (15, 2), (1, 2), (1, 2), (15, 2)][l]
        else:
            k_exp = k_down = 15 if l < 3 else 2
        for e in range(n_routed_experts):
            add_linear(sh, f"{lp}.ffn.experts.{e}.w1", dim, moe_inter, k_exl3=k_exp, std=0.04)
            add_linear(sh, f"{lp}.ffn.experts.{e}.w2", moe_inter, dim, k_exl3=k_down, std=0.04)
            add_linear(sh, f"{lp}.ffn.experts.{e}.w3", dim, moe_inter, k_exl3=k_exp, std=0.04)
        k_sh = 4 if l < 3 else 5
        add_linear(sh, f"{lp}.ffn.shared_experts.w1", dim, moe_inter, k_exl3=k_sh, std=0.04)
        add_linear(sh, f"{lp}.ffn.shared_experts.w2", moe_inter, dim, k_exl3=k_sh, std=0.04)
        add_linear(sh, f"{lp}.ffn.shared_experts.w3", dim, moe_inter, k_exl3=k_sh, std=0.04)

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    st_save_file(shard1, str(out_dir / s1_name))
    st_save_file(shard2, str(out_dir / s2_name))
    st_save_file(engram_file_tensors, str(out_dir / "ngram_embedding.safetensors"))

    weight_map = {k: s1_name for k in shard1}
    weight_map.update({k: s2_name for k in shard2})
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    return cfg, ref_weights, engram_tables


def _run_driver(
    driver: Path,
    plugin: Path | None,
    ckpt_dir: Path,
    prefill_ids: list[int],
    decode_ids: list[int],
    out_bin: Path,
    prefill_chunks: list[int] | None = None,
    moe_top_k: int = 0,
    moe_alpha_norm: bool = False,
) -> tuple[np.ndarray, list[int], list[int] | None]:
    cmd = [
        str(driver),
        "--ckpt",
        str(ckpt_dir),
        "--prefill",
        ",".join(str(x) for x in prefill_ids),
        "--out-logits",
        str(out_bin),
    ]
    if prefill_chunks:
        cmd.extend(["--prefill-chunks", ",".join(str(x) for x in prefill_chunks)])
    if decode_ids:
        cmd.extend(["--decode", ",".join(str(x) for x in decode_ids)])
    if plugin is not None:
        cmd.extend(["--plugin", str(plugin)])
    if moe_top_k > 0:
        cmd.extend(["--moe-top-k", str(moe_top_k)])
    if moe_alpha_norm:
        cmd.append("--moe-alpha-norm")
    env = os.environ.copy()
    env["CRUCIBLE_EXACT"] = "1"
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    toks = None
    plug_toks = None
    for line in proc.stdout.splitlines():
        if line.startswith("TOKENS:"):
            toks = [int(x) for x in line.split(":", 1)[1].strip().split(",") if x]
        elif line.startswith("PLUGIN_TOKENS:"):
            plug_toks = [int(x) for x in line.split(":", 1)[1].strip().split(",") if x]
    assert toks is not None, f"missing TOKENS line in stdout:\n{proc.stdout}\n{proc.stderr}"
    logits = np.fromfile(out_bin, dtype=np.float32).reshape(1 + len(decode_ids), -1)
    return logits, toks, plug_toks


# ---------------------------------------------------------------------------
# Pytest parity tests
# ---------------------------------------------------------------------------


def test_dense_prefill_and_decode_parity_against_official_reference(tmp_path: Path):
    driver, plugin = _find_build_artifacts()
    ckpt_dir = tmp_path / "dsv41_dense_tiny"
    cfg, ref_w, engram_tbls = _build_synthetic_checkpoint(ckpt_dir, seed=42, use_exl3=False)

    # 9-token prompt crosses sliding_window=6, compress_ratio=2 remainder (9%2=1), candidate_block_size=4.
    prompt = [5, 19, 42, 7, 103, 211, 14, 88, 33]
    n_decode = 6

    ref_model = RefDeepseekV41Model(cfg, ref_w, engram_tbls)
    ref_logits_list = []
    ref_tokens = []
    lg = ref_model.forward(prompt, start_pos=0)
    ref_logits_list.append(lg.numpy())
    nxt = int(lg.argmax().item())
    ref_tokens.append(nxt)
    pos = len(prompt)
    for _ in range(n_decode):
        lg = ref_model.forward([nxt], start_pos=pos)
        ref_logits_list.append(lg.numpy())
        nxt = int(lg.argmax().item())
        ref_tokens.append(nxt)
        pos += 1
    ref_logits = np.stack(ref_logits_list, axis=0)

    cpp_logits, cpp_tokens, plugin_tokens = _run_driver(
        driver, plugin, ckpt_dir, prompt, [-1] * n_decode, tmp_path / "dense_logits.bin"
    )

    assert cpp_logits.shape == ref_logits.shape
    max_abs = float(np.max(np.abs(cpp_logits - ref_logits)))
    assert max_abs <= 1e-3, f"dense prefill+decode max_abs_diff={max_abs:.6e} exceeds 1e-3"
    assert cpp_tokens == ref_tokens, f"C++ tokens {cpp_tokens} != Python ref {ref_tokens}"
    assert plugin_tokens == ref_tokens, f"dlopen plugin tokens {plugin_tokens} != Python ref {ref_tokens}"


@pytest.mark.parametrize("flash_1214", [False, True], ids=["1017", "1214"])
def test_exl3_mul1_all_k_and_wo_a_slices_parity(tmp_path: Path, flash_1214: bool):
    driver, plugin = _find_build_artifacts()
    ckpt_dir = tmp_path / "dsv41_exl3_tiny"
    cfg, ref_w, engram_tbls = _build_synthetic_checkpoint(ckpt_dir, seed=168, use_exl3=True, flash_1214=flash_1214)

    # 9-token prompt crosses sliding_window=6, compress_ratio=2 remainder (9%2=1), candidate_block_size=4.
    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    n_decode = 6

    ref_model = RefDeepseekV41Model(cfg, ref_w, engram_tbls)
    ref_logits_list = []
    ref_tokens = []
    lg = ref_model.forward(prompt, start_pos=0)
    ref_logits_list.append(lg.numpy())
    nxt = int(lg.argmax().item())
    ref_tokens.append(nxt)
    pos = len(prompt)
    for _ in range(n_decode):
        lg = ref_model.forward([nxt], start_pos=pos)
        ref_logits_list.append(lg.numpy())
        nxt = int(lg.argmax().item())
        ref_tokens.append(nxt)
        pos += 1
    ref_logits = np.stack(ref_logits_list, axis=0)

    cpp_logits, cpp_tokens, plugin_tokens = _run_driver(
        driver, plugin, ckpt_dir, prompt, [-1] * n_decode, tmp_path / "exl3_logits.bin"
    )

    assert cpp_logits.shape == ref_logits.shape
    max_abs = float(np.max(np.abs(cpp_logits - ref_logits)))
    assert max_abs <= 1e-3, f"EXL3 mul1 (routed experts + wo_a slices) max_abs_diff={max_abs:.6e} exceeds 1e-3"
    assert cpp_tokens == ref_tokens, f"EXL3 C++ tokens {cpp_tokens} != Python ref {ref_tokens}"
    assert plugin_tokens == ref_tokens, f"EXL3 dlopen plugin tokens {plugin_tokens} != Python ref {ref_tokens}"


def test_prefill_vs_token_by_token_decode_equivalence(tmp_path: Path):
    driver, _plugin = _find_build_artifacts()
    ckpt_dir = tmp_path / "dsv41_equiv_tiny"
    _build_synthetic_checkpoint(ckpt_dir, seed=2026, use_exl3=False)

    full_seq = [4, 15, 29, 63, 12, 99, 144, 71, 8, 52]
    logits_pf, toks_pf, _ = _run_driver(driver, None, ckpt_dir, full_seq, [], tmp_path / "pf.bin")
    logits_inc, toks_inc, _ = _run_driver(
        driver, None, ckpt_dir, full_seq[:2], full_seq[2:], tmp_path / "inc.bin"
    )

    max_abs = float(np.max(np.abs(logits_pf[-1] - logits_inc[-1])))
    assert max_abs <= 1e-3, f"prefill vs incremental decode max_abs_diff={max_abs:.6e} exceeds 1e-3"
    assert toks_pf[-1] == toks_inc[-1], f"prefill next token {toks_pf[-1]} != incremental {toks_inc[-1]}"


def test_exl3_prefill_vs_token_by_token_decode_equivalence(tmp_path: Path):
    driver, _plugin = _find_build_artifacts()
    ckpt_dir = tmp_path / "dsv41_exl3_equiv_tiny"
    _build_synthetic_checkpoint(ckpt_dir, seed=2027, use_exl3=True)

    full_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    logits_pf, toks_pf, _ = _run_driver(driver, None, ckpt_dir, full_seq, [], tmp_path / "exl3_pf.bin")
    logits_inc, toks_inc, _ = _run_driver(
        driver, None, ckpt_dir, full_seq[:3], full_seq[3:], tmp_path / "exl3_inc.bin"
    )

    max_abs = float(np.max(np.abs(logits_pf[-1] - logits_inc[-1])))
    assert max_abs <= 1e-3, f"EXL3 prefill vs incremental decode max_abs_diff={max_abs:.6e} exceeds 1e-3"
    assert toks_pf[-1] == toks_inc[-1], f"EXL3 prefill next token {toks_pf[-1]} != incremental {toks_inc[-1]}"


def test_chunked_prefill_sliding_window_causality_equivalence(tmp_path: Path):
    """Regression (High #1): chunked prefill crossing sliding_window=6 must match single-pass prefill bit-for-bit."""
    driver, _plugin = _find_build_artifacts()
    ckpt_dir = tmp_path / "dsv41_chunked_tiny"
    _build_synthetic_checkpoint(ckpt_dir, seed=2028, use_exl3=True)

    full_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    logits_single, toks_single, _ = _run_driver(driver, None, ckpt_dir, full_seq, [-1, -1], tmp_path / "single.bin")
    # Chunk [4, 4, 2]: chunk 2 starts at pos=4 with seqlen=4 -> end_pos=8 > sliding_window=6!
    logits_chunked, toks_chunked, _ = _run_driver(
        driver, None, ckpt_dir, full_seq, [-1, -1], tmp_path / "chunked.bin", prefill_chunks=[4, 4, 2]
    )

    max_abs = float(np.max(np.abs(logits_single - logits_chunked)))
    assert max_abs <= 1e-5, f"chunked prefill vs single-pass max_abs_diff={max_abs:.6e} exceeds 1e-5"
    assert toks_single == toks_chunked, f"chunked tokens {toks_chunked} != single-pass {toks_single}"


@pytest.mark.parametrize(
    ("moe_top_k", "moe_alpha_norm"),
    [(1, False), (1, True), (2, False), (2, True), (4, False), (4, True), (8, False), (8, True)],
)
def test_think_moe_top_k_and_alpha_norm_parity(tmp_path: Path, moe_top_k: int, moe_alpha_norm: bool):
    """Exact Eq. 4 alpha_norm and dynamic top-k parity against the PyTorch reference."""
    driver, _plugin = _find_build_artifacts()
    ckpt_dir = tmp_path / f"dsv41_route_k{moe_top_k}_a{int(moe_alpha_norm)}"
    cfg, ref_w, engram_tbls = _build_synthetic_checkpoint(
        ckpt_dir, seed=2042, use_exl3=False, n_routed_experts=8
    )

    prompt = [7, 13, 29, 41, 53, 67, 79, 89]
    n_decode = 3
    ref_model = RefDeepseekV41Model(cfg, ref_w, engram_tbls)
    ref_logits_list = []
    ref_tokens = []
    lg = ref_model.forward(prompt, start_pos=0, moe_top_k=moe_top_k, moe_alpha_norm=moe_alpha_norm)
    ref_logits_list.append(lg.numpy())
    nxt = int(lg.argmax().item())
    ref_tokens.append(nxt)
    pos = len(prompt)
    for _ in range(n_decode):
        lg = ref_model.forward([nxt], start_pos=pos, moe_top_k=moe_top_k, moe_alpha_norm=moe_alpha_norm)
        ref_logits_list.append(lg.numpy())
        nxt = int(lg.argmax().item())
        ref_tokens.append(nxt)
        pos += 1
    ref_logits = np.stack(ref_logits_list, axis=0)

    cpp_logits, cpp_tokens, _ = _run_driver(
        driver,
        None,
        ckpt_dir,
        prompt,
        [-1] * n_decode,
        tmp_path / f"route_k{moe_top_k}_a{int(moe_alpha_norm)}.bin",
        moe_top_k=moe_top_k,
        moe_alpha_norm=moe_alpha_norm,
    )

    max_abs = float(np.max(np.abs(cpp_logits - ref_logits)))
    assert max_abs <= 1e-4, (
        f"route k={moe_top_k} alpha={moe_alpha_norm} max_abs_diff={max_abs:.6e} exceeds 1e-4"
    )
    assert cpp_tokens == ref_tokens, f"C++ tokens {cpp_tokens} != PyTorch ref {ref_tokens}"
    if moe_alpha_norm:
        cpp_no_alpha, _, _ = _run_driver(
            driver,
            None,
            ckpt_dir,
            prompt,
            [-1] * n_decode,
            tmp_path / f"route_k{moe_top_k}_a0_cmp.bin",
            moe_top_k=moe_top_k,
            moe_alpha_norm=False,
        )
        alpha_delta = float(np.max(np.abs(cpp_logits - cpp_no_alpha)))
        if moe_top_k == int(cfg["text_config"]["num_experts_per_tok"]):
            assert alpha_delta == 0.0, f"alpha_norm must be 0-ULP no-op at native k={moe_top_k}, got {alpha_delta}"
        else:
            assert alpha_delta > 1e-3, f"alpha_norm had no effect at k={moe_top_k} (delta={alpha_delta})"

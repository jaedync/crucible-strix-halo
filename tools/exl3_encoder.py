# Copyright 2026 Crucible Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU EXL3 mul1 encoder and common tables for the optional tensor backends."""
from __future__ import annotations

import numpy as np

HAD_SIZE = 128
HAD_SCALE = np.float32(0.088388347648)
MUL1_MARKER = 0x83DCD12D
MUL1_MARKER_I32 = np.int32(MUL1_MARKER - (1 << 32))  # -2082680531
CODEBOOK_SCALE = np.float32(1.24371088)
MAX_BEAM_WIDTH = 32767
TILE_BATCH = 512

# engine/exl3/decode_support.h: LoadableDecodeK and LoadableExpertK.
SUPPORTED_DENSE_K = frozenset({2, 3, 4, 5, 6, 7, 8})
SUPPORTED_EXPERT_K = SUPPORTED_DENSE_K | {2.5, 3.5}


class QuantizeError(Exception):
    """Fail-closed error for invalid inputs, parameters, or verification checks."""


def _validate_beam_width(beam_width: int) -> int:
    if isinstance(beam_width, bool) or not isinstance(beam_width, int) or not (1 <= beam_width <= MAX_BEAM_WIDTH):
        raise QuantizeError(f"Beam width must be an integer in 1..{MAX_BEAM_WIDTH} (got {beam_width!r}).")
    return beam_width


_HAD128_CACHE: np.ndarray | None = None
_MUL1_CB_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
_TC_PERM_CACHE: np.ndarray | None = None


def _had128() -> np.ndarray:
    global _HAD128_CACHE
    if _HAD128_CACHE is None:
        h = np.ones((1, 1), dtype=np.float32)
        for _ in range(7):
            h = np.block([[h, h], [h, -h]])
        _HAD128_CACHE = h * HAD_SCALE
    return _HAD128_CACHE


def _tensor_core_perm() -> np.ndarray:
    global _TC_PERM_CACHE
    if _TC_PERM_CACHE is None:
        lane = np.arange(32)
        rows = 2 * (lane % 4)
        cols = lane // 4
        _TC_PERM_CACHE = np.stack(
            [
                rows * 16 + cols,
                (rows + 1) * 16 + cols,
                (rows + 8) * 16 + cols,
                (rows + 9) * 16 + cols,
                rows * 16 + cols + 8,
                (rows + 1) * 16 + cols + 8,
                (rows + 8) * 16 + cols + 8,
                (rows + 9) * 16 + cols + 8,
            ],
            axis=-1,
        ).reshape(256)
    return _TC_PERM_CACHE


def _mul1_codebook_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cb_f32[65536], sorted_vals[65536], sorted_states[65536]) for exact mul1 FP16 codebook."""
    global _MUL1_CB_CACHE
    if _MUL1_CB_CACHE is not None:
        return _MUL1_CB_CACHE
    states = np.arange(65536, dtype=np.uint64)
    prod = (states * np.uint64(MUL1_MARKER)) & np.uint64(0xFFFFFFFF)
    byte_sum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    h = (np.uint16(0x6400) + byte_sum.astype(np.uint16)).view(np.float16)
    inv = np.array(0x1EEE, dtype=np.uint16).view(np.float16).astype(np.float64)
    bias = np.array(0xC931, dtype=np.uint16).view(np.float16).astype(np.float64)
    cb_f16 = (h.astype(np.float64) * inv + bias).astype(np.float16)
    cb_f32 = cb_f16.astype(np.float32)
    order = np.argsort(cb_f32)
    _MUL1_CB_CACHE = (cb_f32, cb_f32[order], order.astype(np.uint16))
    return _MUL1_CB_CACHE


def _bit_widths_for_k(bits: float | int) -> np.ndarray:
    whole = int(bits)
    half = float(bits) != whole
    if half:
        return whole + (np.arange(256, dtype=np.int32) % 2)
    return np.full(256, whole, dtype=np.int32)


def _pack_tile_symbols(syms: np.ndarray, bits: float | int) -> np.ndarray:
    """Pack [T, 256] variable/fixed-width symbols MSB-first into EXL3 SWAP16 int16 [T, 16*K]."""
    num_tiles = syms.shape[0]
    widths = _bit_widths_for_k(bits)
    total_bits = int(256 * float(bits))
    if total_bits % 32 != 0:
        raise QuantizeError(f"Unsupported bit count {total_bits} for EXL3 tile packing.")
    n_u32 = total_bits // 32
    words = np.zeros((num_tiles, n_u32), dtype=np.uint32)
    bit_pos = 0
    for i in range(256):
        w = int(widths[i])
        val = syms[:, i].astype(np.uint32) & np.uint32((1 << w) - 1)
        q0 = bit_pos // 32
        off = bit_pos % 32
        if off + w <= 32:
            words[:, q0] |= val << np.uint32(32 - off - w)
        else:
            hi_bits = 32 - off
            lo_bits = w - hi_bits
            words[:, q0] |= val >> np.uint32(lo_bits)
            words[:, q0 + 1] |= (val & np.uint32((1 << lo_bits) - 1)) << np.uint32(32 - lo_bits)
        bit_pos += w
    out_u16 = np.empty((num_tiles, n_u32 * 2), dtype=np.uint16)
    out_u16[:, 0::2] = (words & np.uint32(0xFFFF)).astype(np.uint16)
    out_u16[:, 1::2] = (words >> np.uint32(16)).astype(np.uint16)
    return out_u16.view(np.int16)


def _beam_pass_cpu(
    tiles_tc: np.ndarray,
    widths: np.ndarray,
    ends: np.ndarray,
    s_init: np.ndarray,
    eff_beam: int,
    *,
    constrain_tail: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one 256-step beam pass starting from s_init[T], returning (syms[T,256], end_state[T], mse[T])."""
    cb, _, _ = _mul1_codebook_tables()
    t_count = tiles_tc.shape[0]
    total_bits = int(ends[-1])
    states = s_init[:, None].astype(np.int32)
    costs = np.zeros((t_count, 1), dtype=np.float32)
    parent_idx = np.empty((256, t_count, eff_beam), dtype=np.int16)
    chosen_sym = np.empty((256, t_count, eff_beam), dtype=np.uint16)
    tile_ar = np.arange(t_count)[:, None]

    for i in range(256):
        d = int(widths[i])
        rem = total_bits - int(ends[i])
        cur_b = states.shape[1]
        tgt = tiles_tc[:, i][:, None, None]

        if not constrain_tail or rem >= 16:
            n_cand = 1 << d
            cand_syms = np.arange(n_cand, dtype=np.int32)[None, None, :]
            next_s = ((states[:, :, None] << d) | cand_syms) & 0xFFFF
            sym_flat = np.broadcast_to(cand_syms, (t_count, cur_b, n_cand)).reshape(t_count, cur_b * n_cand)
        else:
            constrained = min(d, 16 - rem)
            free = d - constrained
            n_cand = 1 << free
            fixed_lo = ((s_init.astype(np.int32) >> rem) & ((1 << constrained) - 1))[:, None, None]
            if free > 0:
                hi_vals = (np.arange(n_cand, dtype=np.int32) << constrained)[None, None, :]
                cand_syms = hi_vals | fixed_lo
            else:
                cand_syms = fixed_lo
            next_s = ((states[:, :, None] << d) | cand_syms) & 0xFFFF
            sym_flat = np.broadcast_to(cand_syms, (t_count, cur_b, n_cand)).reshape(t_count, cur_b * n_cand)

        err = cb[next_s] - tgt
        cand_costs = (costs[:, :, None] + err * err).reshape(t_count, cur_b * n_cand)
        next_flat = next_s.reshape(t_count, cur_b * n_cand)

        total_c = cur_b * n_cand
        keep = min(eff_beam, total_c)
        if keep < total_c:
            top = np.argpartition(cand_costs, keep - 1, axis=1)[:, :keep]
        else:
            top = np.broadcast_to(np.arange(total_c)[None, :], (t_count, total_c))

        costs = cand_costs[tile_ar, top]
        states = next_flat[tile_ar, top]
        parent_idx[i, :, :keep] = (top // n_cand).astype(np.int16)
        chosen_sym[i, :, :keep] = sym_flat[tile_ar, top].astype(np.uint16)

    ar_t = np.arange(t_count)
    best_slot = np.argmin(costs, axis=1)
    end_states = states[ar_t, best_slot].astype(np.uint16)
    mses = costs[ar_t, best_slot] / np.float32(256.0)
    syms = np.empty((t_count, 256), dtype=np.uint16)
    slot = best_slot
    for i in range(255, -1, -1):
        syms[:, i] = chosen_sym[i, ar_t, slot]
        slot = parent_idx[i, ar_t, slot]
    return syms, end_states, mses


def _encode_tiles_beam_cpu(
    tiles_tc: np.ndarray,
    bits: float | int,
    *,
    beam_width: int = 8,
) -> tuple[np.ndarray, float]:
    """Wrap-around tail-biting beam search over the mul1 codebook for tiles [T, 256] in tensor-core order."""
    widths = _bit_widths_for_k(bits)
    ends = np.cumsum(widths)
    _validate_beam_width(beam_width)
    max_w = int(np.max(widths))
    eff_beam = max(1, min(beam_width, 4 if max_w >= 7 else 8 if max_w >= 5 else beam_width))

    # Warm-up 16 tail positions (240..255) to obtain an optimal circular start state without a full second pass.
    cb, _, _ = _mul1_codebook_tables()
    t_count = tiles_tc.shape[0]
    w_states = np.zeros((t_count, 1), dtype=np.int32)
    w_costs = np.zeros((t_count, 1), dtype=np.float32)
    tile_ar = np.arange(t_count)[:, None]
    for i in range(240, 256):
        d = int(widths[i])
        n_cand = 1 << d
        cand_syms = np.arange(n_cand, dtype=np.int32)[None, None, :]
        next_s = ((w_states[:, :, None] << d) | cand_syms) & 0xFFFF
        err = cb[next_s] - tiles_tc[:, i][:, None, None]
        cand_costs = (w_costs[:, :, None] + err * err).reshape(t_count, w_states.shape[1] * n_cand)
        next_flat = next_s.reshape(t_count, w_states.shape[1] * n_cand)
        keep = min(eff_beam, cand_costs.shape[1])
        top = np.argpartition(cand_costs, keep - 1, axis=1)[:, :keep] if keep < cand_costs.shape[1] else np.broadcast_to(
            np.arange(cand_costs.shape[1])[None, :], (t_count, cand_costs.shape[1])
        )
        w_costs = cand_costs[tile_ar, top]
        w_states = next_flat[tile_ar, top]
    s_init = w_states[np.arange(t_count), np.argmin(w_costs, axis=1)].astype(np.uint16)

    syms, end_s, mses = _beam_pass_cpu(tiles_tc, widths, ends, s_init, eff_beam, constrain_tail=False)

    # Any tile whose end state drifted from s_init gets one wrap-around retry, then a constrained-tail fallback.
    unconverged = np.nonzero(end_s != s_init)[0]
    if unconverged.size > 0:
        s_next = end_s[unconverged]
        syms2, end_s2, mses2 = _beam_pass_cpu(
            tiles_tc[unconverged], widths, ends, s_next, eff_beam, constrain_tail=False
        )
        syms[unconverged] = syms2
        mses[unconverged] = mses2
        still = unconverged[end_s2 != s_next]
        if still.size > 0:
            s_fix = end_s2[end_s2 != s_next]
            syms3, _, mses3 = _beam_pass_cpu(
                tiles_tc[still], widths, ends, s_fix, eff_beam, constrain_tail=True
            )
            syms[still] = syms3
            mses[still] = mses3

    return syms, float(np.mean(mses))


def quantize_matrix_cpu(
    weight_io: np.ndarray,
    *,
    bits: float | int,
    seed: int = 0,
    beam_width: int = 8,
) -> dict[str, np.ndarray]:
    """Quantize float32 matrix W [I, O] to Crucible EXL3 mul1 tensors on CPU."""
    _validate_beam_width(beam_width)
    if bits not in SUPPORTED_EXPERT_K:
        raise QuantizeError(f"Unsupported EXL3 width {bits!r}.")
    w = np.asarray(weight_io, dtype=np.float32).copy()
    if w.ndim != 2:
        raise QuantizeError(f"Expected 2D matrix [I, O], got {w.shape}.")
    in_dim, out_dim = w.shape
    if in_dim % HAD_SIZE != 0 or out_dim % HAD_SIZE != 0:
        raise QuantizeError(f"Matrix dimensions {(in_dim, out_dim)} must be multiples of {HAD_SIZE}.")

    rng = np.random.default_rng(seed)
    su_sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=in_dim)
    sv_sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=out_dim)

    # Output-channel RMS scaling (`out_scales: always`).
    out_rms = np.sqrt(np.mean(w * w, axis=0))
    mean_out = float(np.mean(out_rms))
    if mean_out > 1e-30:
        out_scales = out_rms / mean_out
    else:
        out_scales = np.zeros_like(out_rms)
    zero_out = np.abs(out_scales) < 1e-30
    safe_out = np.where(zero_out, np.float32(0.1), out_scales)
    sv = (sv_sign * safe_out).astype(np.float32)
    w /= sv[None, :]
    sv[zero_out] = np.float32(0.0)

    # Right 128-point Sylvester Hadamard.
    h = _had128()
    w = (w.reshape(in_dim, out_dim // HAD_SIZE, HAD_SIZE) @ h).reshape(in_dim, out_dim)

    # Input-channel RMS scaling (zero input channels stay exact zero in suh).
    in_rms = np.sqrt(np.mean(w * w, axis=1))
    zero_in = np.abs(in_rms) < 1e-30
    safe_in = np.where(zero_in, np.float32(0.1), in_rms)
    su = (su_sign * (safe_in / CODEBOOK_SCALE)).astype(np.float32)
    w /= su[:, None]
    su[zero_in] = np.float32(0.0)

    # Left 128-point Sylvester Hadamard.
    w = (h @ w.reshape(in_dim // HAD_SIZE, HAD_SIZE, out_dim)).reshape(in_dim, out_dim)

    # Permute tiles to tensor-core fragment order.
    ti, to = in_dim // 16, out_dim // 16
    perm = _tensor_core_perm()
    tiles_tc = w.reshape(ti, 16, to, 16).transpose(0, 2, 1, 3).reshape(ti * to, 256)[:, perm]

    # Global scale search on a wrapped-diagonal tile sample.
    sample_n = min(tiles_tc.shape[0], 16)
    sample_idx = np.linspace(0, tiles_tc.shape[0] - 1, sample_n, dtype=np.int64)
    sample_tiles = tiles_tc[sample_idx]
    best_scale = 1.0
    best_loss = float("inf")
    search_beam = min(beam_width, 4)
    for sc in (0.75, 0.88, 1.0, 1.12, 1.25):
        _, mse = _encode_tiles_beam_cpu(sample_tiles * np.float32(sc), bits, beam_width=search_beam)
        loss = mse / (sc * sc)
        if loss < best_loss:
            best_loss = loss
            best_scale = sc
    # Fine refinement around best_scale.
    for delta in (-0.06, -0.03, 0.03, 0.06):
        sc = max(0.2, best_scale + delta)
        _, mse = _encode_tiles_beam_cpu(sample_tiles * np.float32(sc), bits, beam_width=search_beam)
        loss = mse / (sc * sc)
        if loss < best_loss:
            best_loss = loss
            best_scale = sc

    su = su / np.float32(best_scale)

    with np.errstate(over="ignore"):
        suh = su.astype(np.float16)
        svh = sv.astype(np.float16)
    if not np.all(np.isfinite(suh)) or not np.all(np.isfinite(svh)):
        raise QuantizeError("Non-finite suh/svh scale value after FP16 cast (weight magnitude overflows FP16).")

    # Tile paths are independent once the global scale is fixed. Bound the beam
    # history and candidate arrays by a tile batch, not by the expert size.
    trellis = np.empty((ti * to, int(16 * bits)), dtype=np.int16)
    for first in range(0, ti * to, TILE_BATCH):
        batch = tiles_tc[first:first + TILE_BATCH] * np.float32(best_scale)
        syms, _ = _encode_tiles_beam_cpu(batch, bits, beam_width=beam_width)
        trellis[first:first + TILE_BATCH] = _pack_tile_symbols(syms, bits)
    return {
        "trellis": trellis.reshape(ti, to, -1),
        "suh": suh,
        "svh": svh,
        "mul1": np.array(MUL1_MARKER_I32, dtype=np.int32),
    }

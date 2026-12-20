# SPDX-License-Identifier: Apache-2.0
"""One GEMV per route. Expand E2M1 in registers, never into an expert bank."""

import triton
import triton.language as tl


@triton.jit
def _decode(code):
    mag = code & 7
    value = tl.where(mag < 4, mag * 0.5, tl.where(mag < 6, mag - 2.0, 2.0 * mag - 8.0))
    return tl.where(code < 8, value, -value)


@triton.jit
def _gemv(
    X,
    Ids,
    W,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    REPEAT: tl.constexpr,
    ROWS: tl.constexpr,
    PAIRS: tl.constexpr,
):
    route = tl.program_id(1)
    expert = tl.load(Ids + route).to(tl.int64)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    base = expert * N + rows
    acc = tl.full((ROWS, PAIRS), 0.0, tl.float32)
    for i in range(K // (2 * PAIRS)):
        col = i * PAIRS + tl.arange(0, PAIRS)
        x = X + (route // REPEAT) * K + col * 2
        pair = tl.load(W + base[:, None] * (K // 2) + col[None, :])
        exponent = tl.load(S + base[:, None] * (K // 32) + col[None, :] // 16)
        scale = tl.exp2(exponent.to(tl.float32) - 127.0)
        lo = _decode(pair & 15) * tl.load(x)[None, :]
        hi = _decode(pair >> 4) * tl.load(x + 1)[None, :]
        acc += (lo + hi) * scale
    tl.store(Y + route * N + rows, tl.sum(acc, axis=1))


def gemv(x, ids, weights, scales, repeat):
    n, k = weights.size(1), x.size(-1)
    rows, pairs = 4, 128
    if n % rows or k % (2 * pairs) or x.numel() * repeat != ids.numel() * k:
        raise ValueError("Unexpected packed expert geometry")
    out = x.new_empty(ids.numel(), n)
    _gemv[(n // rows, ids.numel())](
        x.contiguous(), ids.contiguous(), weights, scales, out, n, k, repeat, rows, pairs
    )
    return out

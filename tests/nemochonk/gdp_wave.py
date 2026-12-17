"""PyTorch evaluation of the Nano GDP equations with a fixed FP32 operation order.

The general oracle uses tensor reductions. This second reference specifies which
intermediate values round before a BF16 boundary. It uses no native plugin code.
"""
import torch
import torch.nn.functional as F


def _bf(x):
    return x.bfloat16().float()


def _exp(x):
    return x.double().exp().float()


def _silu(x):
    return x / (1.0 + _exp(-x))


def _dot(x, y):
    # Accumulate four products per lane, then sum across the wave. Widen the
    # product so that the fused multiply-add has only one FP32 rounding point.
    partial = 0.0
    for a, b in zip(x.split(32, -1), y.split(32, -1), strict=True):
        partial = (a.double() * b.double() + partial).float()
    while partial.size(-1) > 1:
        a, b = partial.chunk(2, -1)
        partial = a + b
    return partial


def _unit(x):
    return x * (1.0 / torch.sqrt(_dot(x, x) + 1e-6))


def sequence(seed, steps):
    rng = torch.Generator().manual_seed(seed)

    def numbers(*shape):
        return _bf(torch.randn(*shape, generator=rng))

    raw = numbers(steps, 16896)
    taps = numbers(16896, 4).bfloat16()
    gate = numbers(steps, 24, 64)
    decay = numbers(steps, 24)
    beta = numbers(steps, 24, 3)
    a_log = numbers(24).bfloat16()
    dt_bias = numbers(24).bfloat16()
    gain = numbers(24, 64).bfloat16()

    # The BF16 operands have an exactly representable product in FP32.
    products = F.pad(raw, (0, 0, 3, 0)).unfold(0, 4, 1) * taps
    a, b, c, d = products.unbind(-1)
    filtered = _bf(_silu(((a + b) + c) + d))
    q, k, v = filtered.split([3072, 9216, 4608], -1)
    query = _unit(q.view(steps, 24, 128)) * (128.0 ** -0.5)
    keys = _unit(k.view(steps, 24, 3, 128))
    values = v.view(steps, 24, 3, 64)
    dt = decay + dt_bias
    softplus = torch.where(dt > 20, dt, _exp(dt).double().log1p().float())
    retention = _exp(-_exp(a_log) * softplus)
    strength = 1.0 / (1.0 + _exp(-beta))

    state = raw.new_zeros(24, 64, 128)
    outputs = []
    for t in range(steps):
        state = state * retention[t, :, None, None]
        for j in range(3):
            key = keys[t, :, j, None, :]
            residual = values[t, :, j] - _dot(state, key).squeeze(-1)
            delta = strength[t, :, j, None] * residual
            state = (key.double() * delta.double().unsqueeze(-1) + state).float()
        outputs.append(_dot(state, query[t, :, None]).squeeze(-1))
    gated = _bf(torch.stack(outputs)) * _silu(gate)
    inv = 1.0 / torch.sqrt(_dot(gated, gated) / 64 + 1e-5)
    return raw, taps, gate, decay, beta, a_log, dt_bias, gain, gated * inv * gain, state

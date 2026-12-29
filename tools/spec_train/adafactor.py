"""Fixed-rate Adafactor with the same RMS clip for dense and routed parameters."""
import hashlib
import math
from functools import partial

import torch


def _moment(state, key, sample, rate):
    # Do not modify a saved moment until both reductions and the update pass.
    return state[key].lerp(sample, rate) if key in state else sample


def _direction(grad, state):
    step = state.get('step', 0) + 1
    rate = step ** -0.8
    square = grad.square().add_(1e-30)
    if grad.ndim == 1:
        variance = _moment(state, 'variance', square, rate)
        if not torch.isfinite(variance).all():
            raise ValueError('Non-finite Adafactor variance')
        return grad * variance.rsqrt(), {'step': step, 'variance': variance}
    row = _moment(state, 'row', square.mean(1), rate)
    col = _moment(state, 'col', square.mean(0), rate)
    if not torch.isfinite(row).all() or not torch.isfinite(col).all():
        raise ValueError('Non-finite Adafactor moments')
    # Reuse the full-size temporary. Only the two marginals persist.
    torch.mul(grad, (row / row.mean()).rsqrt()[:, None], out=square)
    return square.mul_(col.rsqrt()), {'step': step, 'row': row, 'col': col}


def _round_bf16(value, seed, name, step):
    # Derive an independent stream per sparse update, not per backward order.
    # The checkpoint already contains each matrix's step and the schedule seed.
    key = f'{seed}:{step}:{name}'.encode()
    bits = hashlib.blake2b(key, digest_size=8).digest()
    rng = torch.Generator(device=value.device).manual_seed(int.from_bytes(bits, 'little'))
    noise = torch.randint(1 << 16, value.shape, dtype=torch.int32, device=value.device, generator=rng)
    # A carry into the retained bits has probability low16 / 65536 for either
    # sign. Mask before the cast to prevent a second round-to-nearest.
    value.view(torch.int32).add_(noise).bitwise_and_(-65536)


def _apply(p, grad, state, lr, *, seed=0, name=''):
    update, candidate = _direction(grad.float(), state)
    rms = update.norm() / math.sqrt(update.numel())
    if not torch.isfinite(rms):
        raise ValueError('Non-finite Adafactor update')
    # Only clip the direction. Neither parameter RMS nor step count rescales
    # the scheduled learning rate, including for a zero-initialized bias.
    value = update.mul_(-lr / rms.clamp_min(1)).add_(p)
    if p.dtype == torch.bfloat16:
        _round_bf16(value, seed, name, candidate['step'])
    if not torch.isfinite(value).all():
        raise ValueError('Non-finite Adafactor parameter')
    p.copy_(value)
    return candidate


class FixedAdafactor(torch.optim.Optimizer):
    """Dense trainables use the ordinary step boundary and optimizer hooks."""
    def __init__(self, params, lr):
        super().__init__(params, {'lr': lr})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    self.state[p] = _apply(p, p.grad, self.state.get(p, {}), group['lr'])


class Factored:
    def __init__(self, named, lr, *, seed=42):
        if not math.isfinite(lr) or lr <= 0 or type(seed) is not int or seed < 0:
            raise ValueError('Invalid Adafactor learning rate or seed')
        self.lr = lr
        self.seed = seed
        self.named = named
        self.state = {}
        for name, p in named.items():
            if p.ndim != 2:
                raise ValueError('Expected a routed matrix')
            p.register_post_accumulate_grad_hook(partial(self._update, name))

    @torch.no_grad()
    def _update(self, name, p):
        grad, p.grad = p.grad, None
        self.state[name] = _apply(p, grad, self.state.get(name, {}), self.lr, seed=self.seed, name=name)

    def restore(self, state, steps):
        if not isinstance(state, dict) or state.keys() - self.named.keys():
            raise ValueError('Invalid expert state')
        restored = {}
        for name, values in state.items():
            p = self.named[name]
            step = values['step']
            if type(step) is not int or not 1 <= step <= steps:
                raise ValueError('Invalid expert step')
            restored[name] = {'step': step}
            for key, length in zip(('row', 'col'), p.shape, strict=True):
                stat = values[key]
                if (stat.shape != (length,) or stat.dtype != torch.float32
                        or not torch.isfinite(stat).all() or (stat < 0).any()):
                    raise ValueError('Invalid expert second moment')
                restored[name][key] = stat.to(p.device)
        self.state = restored

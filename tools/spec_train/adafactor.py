"""Fixed learning-rate Adafactor without momentum, one routed matrix at a time."""
import math
from functools import partial

import torch


class Factored:
    def __init__(self, named, lr):
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError('Invalid Adafactor learning rate')
        self.lr = lr
        self.named = named
        self.state = {}
        for name, p in named.items():
            if p.ndim != 2:
                raise ValueError('Expected a routed matrix')
            p.register_post_accumulate_grad_hook(partial(self._update, name))

    @torch.no_grad()
    def _update(self, name, p):
        grad = p.grad.float()
        p.grad = None
        if not torch.isfinite(grad).all():
            raise ValueError('Non-finite expert gradient')
        if name not in self.state:
            self.state[name] = {'step': 0, 'row': grad.new_zeros(p.size(0)), 'col': grad.new_zeros(p.size(1))}
        state = self.state[name]
        state['step'] += 1
        rate = state['step'] ** -0.8
        square = grad.square().add_(1e-30)
        row = state['row'].lerp_(square.mean(1), rate)
        col = state['col'].lerp_(square.mean(0), rate)
        del square
        grad.mul_((row / row.mean()).rsqrt()[:, None]).mul_(col.rsqrt())
        # A unit RMS clip limits the update, not the factored statistics.
        rms = grad.norm() / math.sqrt(grad.numel())
        if not torch.isfinite(rms):
            raise ValueError('Non-finite Adafactor update')
        grad.mul_(-self.lr / rms.clamp_min(1))
        p.copy_(grad.add_(p))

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

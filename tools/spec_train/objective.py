"""Teacher-forced bigram CE without retaining a vocabulary slab per block."""
import torch
from torch.nn import functional as F

MAX_ROWS = 256
MAX_LOGITS = 1 << 29


def _scores(x, head, condition, codebook, rows):
    logits = F.linear(x[rows], head)
    if condition is not None:
        logits.addmm_(condition[rows], codebook.T)
    return logits


def _chunks(n, size):
    for start in range(0, n, size):
        yield slice(start, start + size)


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, head, labels, condition, codebook, chunk_rows):
        ctx.save_for_backward(x, head, labels, condition, codebook)
        ctx.chunk_rows = chunk_rows
        total = x.new_zeros(())
        for rows in _chunks(len(x), chunk_rows):
            total += F.cross_entropy(_scores(x, head, condition, codebook, rows), labels[rows], reduction='sum')
        return total / len(x)

    @staticmethod
    def backward(ctx, gradient):
        x, head, labels, condition, codebook = ctx.saved_tensors
        dx = torch.empty_like(x)
        dh = torch.zeros_like(head) if ctx.needs_input_grad[1] else None
        dc = torch.empty_like(condition) if condition is not None else None
        dw = torch.zeros_like(codebook) if ctx.needs_input_grad[4] else None
        for rows in _chunks(len(x), ctx.chunk_rows):
            # Recompute instead of keeping log-softmax tensors alive until backward.
            # Two 256 x 248320 FP32 slabs total 485 MiB.
            delta = _scores(x, head, condition, codebook, rows).softmax(-1)
            delta[torch.arange(len(delta), device=x.device), labels[rows]] -= 1
            delta.mul_(gradient / len(x))
            dx[rows] = delta @ head
            if dh is not None:
                dh.addmm_(delta.T, x[rows])
            if dc is not None:
                dc[rows] = delta @ codebook
            if dw is not None:
                dw.addmm_(delta.T, condition[rows])
            del delta
        return dx, dh, None, dc, dw, None


def chunked_ce(x, head, labels, condition=None, codebook=None, *, chunk_rows=MAX_ROWS):
    if (not 1 <= chunk_rows <= MAX_ROWS or not len(x) or labels.shape != (len(x),)
            or chunk_rows * len(head) * x.element_size() * 2 > MAX_LOGITS
            or (condition is None) != (codebook is None)):
        raise ValueError("Invalid cross-entropy inputs or logits budget")
    return _CrossEntropy.apply(x, head, labels, condition, codebook, chunk_rows)

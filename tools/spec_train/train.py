"""Replay a TSV2 store with a public DFlash2 draft and frozen target matrices.

python -m tools.spec_train.train --store STORE --draft model.safetensors \
    --target target.safetensors --output DIR [--resume] [--continual] [--evaluate]

Both input safetensors need metadata crucible_provenance=public. The target
file supplies model.embed_tokens.weight and lm_head.weight. See dct and
segment for the public-source wire formats. Private input stops replay.
"""
import argparse
import math
import signal
from concurrent.futures import CancelledError
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from . import artifacts, dedup
from .model import DFlash2, Geometry
from .objective import chunked_ce
from .replay import acceptance, batches, block_loss, examples, sample_anchors
from .segment import Store

__all__ = ['Schedule', 'Trainer', 'chunked_ce', 'sample_anchors']


@dataclass(frozen=True)
class Schedule:
    lr: float = 1e-5
    continual: bool = False
    epochs: int | None = None
    seed: int = 42

    def __post_init__(self):
        if self.epochs is None:
            object.__setattr__(self, 'epochs', 3 if self.continual else 4)
        if (self.epochs not in ((3,) if self.continual else (4, 5))
                or not math.isfinite(self.lr) or self.lr <= 0 or self.seed < 0):
            raise ValueError("Invalid training schedule")


@contextmanager
def _termination():
    # Python dispatches signals on the main thread. Never interrupt an optimizer
    # update or perform file I/O from the handler itself.
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    old = signal.signal(signal.SIGTERM, stop)
    try:
        yield lambda: stopped
    finally:
        signal.signal(signal.SIGTERM, old)


class Trainer:
    def __init__(self, model, store, checkpoint, schedule=Schedule(), *, indices=None, device=None):
        # Hash the frozen target before moving it to avoid a full device round trip.
        target = artifacts.target_digest(model)
        self.model = model.to(device) if device is not None else model
        self.store = store
        self.checkpoint = Path(checkpoint)
        self.schedule = schedule
        self.order = tuple(range(len(store.entries))) if indices is None else tuple(indices)
        if not self.order or any(i < 0 or i >= len(store.entries) for i in self.order):
            raise ValueError("Empty or invalid training partition")
        self.steps = 0
        self.total = schedule.epochs * len(self.order)
        self.fingerprint = None
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=schedule.lr, foreach=False)
        self.public = model.public is True
        self.run = {
            'version': 1, 'schedule': asdict(schedule), 'geometry': asdict(model.geometry),
            'order': self.order, 'dataset': store.identity, 'snapshot': store.snapshot(),
            'target': target,
        }

    def _check(self):
        if (not self.public or self.model.public is not True or self.run['dataset'] != self.store.identity
                or self.run['snapshot'] != self.store.snapshot()):
            raise ValueError("Refuse tainted or changed replay inputs")

    def _verify(self, example):
        if self.fingerprint is None:
            self.fingerprint = example.fingerprint
        if example.fingerprint != self.fingerprint:
            raise ValueError("Cannot combine different target fingerprints")

    def save(self):
        self._check()
        artifacts.save_checkpoint(self.checkpoint, {
            'run': self.run, 'steps': self.steps, 'fingerprint': self.fingerprint,
            'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
        })

    def resume(self):
        self._check()
        self.public = False
        state = artifacts.load_checkpoint(self.checkpoint)
        if state['run'] != self.run or not 0 <= state['steps'] <= self.total:
            raise ValueError("Checkpoint does not match the replay inputs")
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.steps = state['steps']
        self.fingerprint = state['fingerprint']
        self.public = True

    def _step(self, example, epoch, index, stopped):
        self._verify(example)
        self.optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        seed = self.schedule.seed + index
        for anchors, valid, weight in batches(example, self.model.geometry.block, seed=seed, epoch=epoch):
            if stopped():
                return None  # Partial gradients are not part of a checkpoint.
            part = block_loss(self.model, example, anchors, valid) * weight
            if not torch.isfinite(part):
                raise ValueError("Non-finite training loss")
            part.backward()
            loss += part.item()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.steps += 1
        for group in self.optimizer.param_groups:
            group['lr'] = self.schedule.lr * (1 - self.steps / self.total)
        return loss

    def _epoch(self, stopped, losses):
        epoch, offset = divmod(self.steps, len(self.order))
        order = self.order[offset:]
        # Release staged tensors and join the prefetch worker before saving.
        with closing(examples(self.store, order, self.model, stopped=stopped)) as stream:
            for index, example in zip(order, stream, strict=True):
                loss = self._step(example, epoch, index, stopped)
                if loss is not None:
                    losses.append(loss)
                if stopped():
                    break

    def fit(self):
        self._check()
        self.model.train()
        losses = []
        with _termination() as stopped:
            try:
                while self.steps < self.total and not stopped():
                    self._epoch(stopped, losses)
            except CancelledError:
                if not stopped():
                    raise
            except Exception:
                self.public = False
                raise
            if stopped():
                self.save()
        return losses

    def acceptance_length(self, indices):
        self._check()
        self.model.eval()
        accepted = count = 0
        for example in examples(self.store, indices, self.model):
            self._verify(example)
            value, anchors = acceptance(self.model, example, self.schedule.seed)
            accepted += value
            count += anchors
        if not count:
            raise ValueError("Empty evaluation partition")
        return accepted / count

    def export(self, directory):
        self._check()
        if self.steps != self.total:
            raise ValueError("Incomplete replay")
        artifacts.export_weights(self.model, Path(directory), steps=self.steps, dataset=self.run['dataset'],
                                 target=self.run['target'], model_fingerprint=self.fingerprint.hex(),
                                 schedule=asdict(self.schedule))


def partitions(store):
    traces = list(store.iter_traces())
    train, held = dedup.split(traces)
    positions = {id(trace): i for i, trace in enumerate(traces)}
    return [positions[id(t)] for t in train], [positions[id(t)] for t in held]


def main(argv=None, *, geometry=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ('store', 'output', 'draft', 'target'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--continual', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--epochs', type=int)
    args = parser.parse_args(argv)
    schedule = Schedule(args.lr, args.continual, args.epochs)
    store = Store(args.store)
    train, held = partitions(store)
    target = artifacts.load_weights(args.target)
    model = DFlash2(geometry or Geometry(), target['model.embed_tokens.weight'], target['lm_head.weight'], public=True)
    del target
    model.load_state_dict(artifacts.load_weights(args.draft), strict=True)
    trainer = Trainer(model, store, args.output / 'checkpoint.pt', schedule, indices=train, device=args.device)
    if args.resume:
        trainer.resume()
    losses = trainer.fit()
    if trainer.steps < trainer.total:
        return 143
    if losses:
        print(f"Steps: {trainer.steps}. Last loss: {losses[-1]:.6f}.")
    if args.evaluate:
        print(f"Held-out acceptance length: {trainer.acceptance_length(held):.4f}.")
    trainer.export(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

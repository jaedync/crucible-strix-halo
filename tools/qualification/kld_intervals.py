# SPDX-License-Identifier: Apache-2.0
"""Paired, stratified cluster intervals without expanding resampled matrices."""
import numpy as np

from . import kld_metrics as m


def interval(draws):
    if not len(draws):
        raise ValueError('No valid bootstrap draws for this cohort')
    return np.quantile(draws, [.025, .975]).tolist()


def _tail_mean(sorted_values, counts, cumulative, size):
    used = np.clip(size[:, None] - (cumulative-counts), 0, counts)
    return np.einsum('ij,j->i', used, sorted_values) / size


def tail_statistics(values, weights, peak):
    # Rank the sampled multiset, including repetitions, by the frozen reference.
    order = np.argsort(-values, kind='stable')
    fork_order = np.argsort(peak, kind='stable')
    x = values[order]
    output = {name: [] for name in ('p99', 'cvar99', 'fork')}
    for start in range(0, len(weights), 256):
        block = weights[start:start+256]
        counts = block[:, order]
        cumulative = counts.cumsum(axis=1)
        n = cumulative[:, -1]
        # Zero-based descending rank for the linearly interpolated 99th percentile.
        rank = (n-1)/100
        low = (cumulative <= np.floor(rank)[:, None]).sum(axis=1)
        high = (cumulative <= np.ceil(rank)[:, None]).sum(axis=1)
        output['p99'].append(x[low] + (rank % 1)*(x[high]-x[low]))
        output['cvar99'].append(_tail_mean(x, counts, cumulative, n/100))
        counts = block[:, fork_order]
        output['fork'].append(_tail_mean(values[fork_order], counts, counts.cumsum(axis=1), np.ceil(n/10)))
    return {key: np.concatenate(parts) for key, parts in output.items()}


class Paired:
    def __init__(self, clusters, strata, draws):
        self.weights = m.bootstrap(clusters, strata, draws)
        _, first, self.groups = np.unique(clusters, return_index=True, return_inverse=True)
        self.counts = self.weights[:, first]

    def means(self, values, mask):
        """Omit undefined conditional rates, and retain their valid draw count."""
        sums = np.zeros((self.counts.shape[1], len(values)+1))
        np.add.at(sums, self.groups[mask], np.column_stack([mask, *values])[mask])
        totals = np.einsum('ij,jk->ik', self.counts, sums)
        valid = totals[totals[:, 0] > 0]
        means = (valid[:, 1:] / valid[:, :1]).T
        # Repeated addition must not turn an inclusive margin into a failure.
        for column, value in enumerate(values):
            selected = value[mask]
            if selected.size and np.all(selected == selected[0]):
                means[column] = selected[0]
        return means

    def tails(self, candidate, baseline, peak):
        if np.array_equal(candidate, baseline):
            return {k: [0., 0.] for k in ('p99', 'cvar99', 'fork')}
        after, before = (tail_statistics(x, self.weights, peak) for x in (candidate, baseline))
        return {k: interval(after[k]-before[k]) for k in after}

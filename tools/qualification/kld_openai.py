# SPDX-License-Identifier: Apache-2.0
"""Offline diagnostics for a verified external top list, never full or release evidence."""
import math

from tools.kld_reference.schema import require


def map_tokens(pairs):
    result, ids = {}, set()
    for raw, token in pairs:
        require(isinstance(raw, bytes) and type(token) is int and token >= 0
                and raw not in result and token not in ids, 'Ambiguous token mapping')
        result[raw] = token
        ids.add(token)
    return result


def compare_lists(reference, candidate):
    for known in (reference, candidate):
        require(all(type(i) is int and i >= 0 and math.isfinite(v) and v <= 0 for i, v in known.items())
                and math.fsum(map(math.exp, known.values())) <= 1+1e-12, 'Invalid log probabilities')
    common = sorted(reference.keys() & candidate.keys())
    if not common:
        return dict(scope='unsupported')
    p, q = (1-math.fsum(math.exp(x[i]) for i in common) for x in (reference, candidate))
    if min(p, q) <= 0:
        return dict(scope='indeterminate')
    head = math.fsum(math.exp(reference[i])*(reference[i]-candidate[i]) for i in common)
    return dict(scope='grouped', common=len(common), mass=1-p, candidate_mass=1-q,
                kl=max(0., head+p*(math.log(p)-math.log(q))))

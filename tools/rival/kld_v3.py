"""Regenerate the held-out v3 token vectors from the pinned repository and Tekken v15."""
import base64
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

REVISION = '2b5405baac68c55e2bcbc2dbc6f2600d0a0acecf'
SOURCES = {
    'prose': ('docs/ARCHITECTURE.md', 'docs/WHY_CRUCIBLE.md', 'docs/LONG_CONTEXT.md',
              'docs/CONVERSATION_CACHE.md'),
    'code': ('tools/agent_soak.py', 'engine/runtime/constraint.h',
             'rust/crucible-server/src/service.rs', 'tools/baseline_cache.py'),
}
TEKKEN_PIN = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'


def math_examples():
    yield 'Binomial coefficients by cancellation.\n' + '\n'.join(
        f'C({n},4) = {n} * {n-1} * {n-2} * {n-3} / 24 = {math.comb(n, 4)}.' for n in range(4, 80))
    yield 'Euclidean division and greatest common divisors.\n' + '\n'.join(
        f'gcd({n}, 42) = gcd(42, {n} - {n//42} * 42) = gcd(42, {n%42}) = {math.gcd(n,42)}.'
        for n in range(100, 160))
    yield 'Integrate monomials on the unit interval.\n' + '\n'.join(
        f'Integral of x^{n} from 0 to 1: [x^{n+1}/({n+1})]_0^1 = 1/{n+1}.' for n in range(1, 60))
    yield 'Pythagorean triples from consecutive parameters.\n' + '\n'.join(
        f'({2*n+1})^2 + ({2*n*(n+1)})^2 = {(2*n*n+2*n+1)**2} = ({2*n*n+2*n+1})^2.'
        for n in range(1, 70))


def traces():
    for name, arg, field, results in (
        ('lookup_book', 'shelf', 'title', ['Field notes', 'The tide', 'Old maps']),
        ('sample_air', 'station', 'temperature_c', [20, 24, 19, 31]),
        ('check_stock', 'sku', 'available', [True, False, False]),
        ('route_train', 'line', 'stops', [['Harbor', 'Hill'], ['North', 'Lake']]),
    ):
        events = []
        for i in range(24):
            events.extend([{'role': 'assistant', 'tool_calls': [{'id': str(i), 'type': 'function',
                            'function': {'name': name, 'arguments': json.dumps({arg: i})}}]},
                           {'role': 'tool', 'tool_call_id': str(i),
                            'content': json.dumps({field: results[i % len(results)]})}])
        yield json.dumps(events, separators=(',', ':'))


def generate(path):
    import tiktoken

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEKKEN_PIN:
        raise ValueError('Expected pinned Tekken v15')
    data = json.loads(raw)
    config = data['config']
    offset = config['default_num_special_tokens']
    ranks = {base64.b64decode(i['token_bytes']): i['rank']
             for i in data['vocab'][:config['default_vocab_size'] - offset]}
    enc = tiktoken.Encoding(name='tekken_v15', pat_str=config['pattern'], mergeable_ranks=ranks, special_tokens={})
    docs = {domain: [subprocess.check_output(['git', 'show', f'{REVISION}:{name}'],
                    cwd=Path(__file__).parent).decode() for name in names] for domain, names in SOURCES.items()}
    docs.update(math=list(math_examples()), tool=list(traces()))
    vectors = {d: [[offset + i for i in enc.encode(s)[:1084]] for s in group] for d, group in docs.items()}
    if any(len(ids) != 1084 for group in vectors.values() for ids in group):
        raise ValueError('Short source document')
    return vectors


if __name__ == '__main__':
    print(json.dumps(generate(Path(sys.argv[1])), separators=(',', ':')))

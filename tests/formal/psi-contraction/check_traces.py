#!/usr/bin/env python3
"""Regenerate the seeded ITF runs with every safety invariant enabled."""
import argparse
import gzip
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def simulate(quint, record, scratch, witness=None):
    settings = record['traces']
    name = witness or 'random'
    count = settings['n']
    pattern = name + ('' if witness else '_{seq}') + '.itf.json'
    limit = ['--max-samples=200000'] if witness else [f'--n-traces={count}', f'--max-samples={count}']
    violations = [witness] if witness else []
    args = [quint, 'run', HERE / record['spec'], '--mbt', '--backend=rust',
            f'--max-steps={settings["steps"]}', f'--seed={settings["seed"]}', f'--out-itf={scratch / pattern}',
            *limit, '--invariants', *violations, *record['invariants']]
    # Use a file because Quint can exit before the end of a long trace reaches a pipe.
    log = scratch / f'{name}.log'
    with log.open('w', encoding='utf-8') as out:
        status = subprocess.run(args, cwd=scratch, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
    output = log.read_text(encoding='utf-8')
    broken = re.findall(r'^\s*❌ (\w+)\s*$', output, re.MULTILINE)
    if status != len(violations) or broken != violations:
        raise RuntimeError(f'{name}: unexpected simulator result ({status}, {broken}): {output[-1500:]}')


def compare(record, scratch):
    settings = record['traces']
    names = [f'random_{i}' for i in range(settings['n'])] + settings['witnesses']
    states = 0
    with gzip.open(HERE / settings['out'], 'rt', encoding='utf-8') as stream:
        for idx, (name, line) in enumerate(zip(names, stream, strict=True)):
            fresh = json.loads((scratch / f'{name}.itf.json').read_text(encoding='utf-8'))
            tag = {'index': idx} if idx < settings['n'] else {'witness': name}
            fresh['#meta'] = dict(format='ITF', source=record['spec'], check=settings['check'],
                                  seed=settings['seed'], **tag)
            if fresh != json.loads(line):
                raise ValueError(f'{name} differs from the committed ITF trace')
            states += len(fresh['states'])
    print(f"{len(record['invariants'])} invariants hold in {states} states. All {len(names)} traces match.")


def main():
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    variant = next(c for c in record['checks'] if c['name'] == record['traces']['check'])
    if variant.get('base') or variant.get('replace'):
        raise ValueError('The replay requires the unmodified model.')
    cache = Path.home() / '.cache/pi-formal-verification' / f"quint-{record['quint']}"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quint', default=cache / 'node_modules/.bin/quint')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='psi-traces-') as tmp, ThreadPoolExecutor(args.jobs) as pool:
        scratch = Path(tmp)
        jobs = [pool.submit(simulate, args.quint, record, scratch, name)
                for name in [None, *record['traces']['witnesses']]]
        for job in jobs:
            job.result()
        compare(record, scratch)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Checks every safety invariant of fv.json on every state of the committed ITF traces.

Usage: python3 tests/formal/hy41-paged-kv/check_traces.py [--quint FILE] [--jobs N]

The TLC checks have small bounds, and the traces go past them. This script runs the simulator again with the seed of the
traces and with all invariants. It fails when an invariant breaks, or when a trace differs from the committed one: then the
file is older than the model. CPU-only.
"""
import argparse
import gzip
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIOLATED = re.compile(r'^\s*❌ (\w+)\s*$', re.MULTILINE)


def trace_model(record):
    """The source of the model with the replacements of the check that makes the traces."""
    check = next(c for c in record['checks'] if c['name'] == record['traces']['check'])
    source = (HERE / record['spec']).read_text(encoding='utf-8')
    for change in check['replace']:
        if source.count(change['from']) != 1:
            raise RuntimeError(f'the text of a replacement is not in the model once: {change["from"]}')
        source = source.replace(change['from'], change['to'])
    return source


def simulate(quint, spec, settings, out, extra, invariants):
    command = [quint, 'run', str(spec), '--mbt', f'--max-steps={settings["steps"]}', f'--seed={settings["seed"]}',
               '--backend=rust', f'--out-itf={out}', *extra, '--invariants', *invariants]
    # A file, because Quint can exit before all of its output went into a pipe.
    log = out.parent / f'{invariants[0]}.log'
    with log.open('w', encoding='utf-8') as sink:
        status = subprocess.run(command, cwd=out.parent, stdout=sink, stderr=subprocess.STDOUT, check=False).returncode
    text = log.read_text(encoding='utf-8')
    return status, VIOLATED.findall(text), text[-2000:]


def same_trace(file, committed):
    fresh = json.loads(file.read_text(encoding='utf-8'))
    return all(fresh[key] == value for key, value in committed.items() if key != '#meta')


def check_random(quint, spec, record, committed, scratch):
    settings = record['traces']
    count = settings['n']
    status, violated, tail = simulate(quint, spec, settings, scratch / 'random_{seq}.itf.json',
                                      [f'--n-traces={count}', f'--max-samples={count}'], record['invariants'])
    if status or violated:
        return [f'random traces: {violated or tail}']
    return [f'random trace {i} differs from the committed one' for i in range(count)
            if not same_trace(scratch / f'random_{i}.itf.json', committed[i])]


def check_witness(quint, spec, record, name, committed, scratch):
    out = scratch / f'{name}.itf.json'
    _, violated, tail = simulate(quint, spec, record['traces'], out, ['--max-samples=200000'], [name, *record['invariants']])
    if violated != [name]:
        return [f'{name}: expected only this one to break, got {violated or tail}']
    return [] if same_trace(out, committed) else [f'{name}: the trace differs from the committed one']


def default_quint(record):
    folder = Path.home() / '.cache/pi-formal-verification' / f'quint-{record["quint"]}'
    return str(folder / 'node_modules/.bin/quint')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--quint', help='the Quint program (default: the one that fv.mjs setup installed)')
    parser.add_argument('--jobs', type=int, default=6)
    options = parser.parse_args()
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    quint = options.quint or default_quint(record)
    settings = record['traces']
    with gzip.open(HERE / settings['out'], 'rt', encoding='utf-8') as file:
        committed = [json.loads(line) for line in file]
    witnesses = settings['witnesses']
    if len(committed) != settings['n'] + len(witnesses):
        print(f'the file has {len(committed)} traces, and fv.json asks for {settings["n"]} + {len(witnesses)}')
        return 1
    with tempfile.TemporaryDirectory(prefix='fv-hy41-traces.') as folder, ThreadPoolExecutor(options.jobs) as pool:
        scratch = Path(folder)
        spec = scratch / record['spec']
        spec.write_text(trace_model(record), encoding='utf-8')
        jobs = [pool.submit(check_random, quint, spec, record, committed, scratch)]
        jobs += [pool.submit(check_witness, quint, spec, record, name, committed[settings['n'] + i], scratch)
                 for i, name in enumerate(witnesses)]
        problems = [problem for job in jobs for problem in job.result()]
    for problem in problems:
        print(f'FAIL {problem}')
    if problems:
        return 1
    states = sum(len(trace['states']) for trace in committed)
    print(f'{len(record["invariants"])} invariants hold in all {states} states of {len(committed)} traces, '
          'and the traces are those of the model')
    return 0


if __name__ == '__main__':
    sys.exit(main())

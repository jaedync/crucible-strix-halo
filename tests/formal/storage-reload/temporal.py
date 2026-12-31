#!/usr/bin/env python3
"""Runs the TLC checks of the temporal properties, which fv.mjs cannot express.

Usage: python3 tests/formal/storage-reload/temporal.py

Each property has two runs with smaller bounds: the model, which must pass, and a model without one notify, which must give
a run where a thread waits for ever.
"""
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
# model: (property, smaller bounds, the notify that the second run leaves out)
CHECKS = {
    'charges': (
        'everyChargeReturns',
        [('pure val MAX_CHARGES = 4', 'pure val MAX_CHARGES = 3'), ('pure val MAX_OTHERS = 1', 'pure val MAX_OTHERS = 0'),
         ('pure val LAST_DAY = 1', 'pure val LAST_DAY = 0')],
        ('else if (t.get(y).pc == "asleep") { ...t.get(y), pc: "awake" } else t.get(y)', 'else t.get(y)')),
    'kv_reload': (
        'reloadEnds',
        [('pure val MAX_WRITES = 2', 'pure val MAX_WRITES = 0')],
        ('if (c.pc == "asleep") { ...c, pc: "awake" } else c', 'c')),
}


def tools():
    """The quint program and an environment with Java: from PATH, or from the setup of fv.mjs."""
    env = dict(os.environ)
    cache = Path(env.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'pi-formal-verification'
    quint = env.get('QUINT') or shutil.which('quint') or str(cache / 'quint-0.33.1/node_modules/.bin/quint')
    if not Path(quint).is_file():
        raise FileNotFoundError('quint not found: set QUINT, or run fv.mjs setup')
    java = cache / 'jdk-21.0.13+9/bin'
    if (java / 'java').is_file():
        env['PATH'] = f"{java}:{env.get('PATH', '')}"
    return quint, env


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one place, found {text.count(old)}: {old}')
    return text.replace(old, new)


def check(root, model, name, text, prop, fails, quint, env):
    path = root / f'{model}.qnt'
    path.write_text(text, encoding='utf-8')
    result = subprocess.run(
        [quint, 'verify', str(path), '--backend=tlc', '--tlc-config=tlc.json', '--verbosity=3',
         f'--server-endpoint=localhost:{free_port()}', f'--temporal={prop}'],
        cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1800, check=False)
    output = result.stdout
    counts = re.search(r'^([0-9]+) states generated, ([0-9]+) distinct states found, ([0-9]+) states left on queue', output, re.M)
    if fails:
        good = result.returncode == 1 and 'Temporal property q_temporalProps was violated' in output and 'asleep' in output
    else:
        good = result.returncode == 0 and 'Model checking completed. No error has been found.' in output and counts and counts[3] == '0'
    if not good or not counts:
        raise RuntimeError(f'{model} {name}: unexpected result ({result.returncode})\n{output[-4000:]}')
    print(f"{model} {name}: {prop} {'has a counterexample, as expected' if fails else 'passes'}, {counts[2]} distinct states", flush=True)


def main():
    quint, env = tools()
    with tempfile.TemporaryDirectory(prefix='storage-reload-temporal.') as folder:
        root = Path(folder)
        (root / 'tlc.json').write_text(json.dumps({'workers': '4', 'maxHeap': '-Xmx4G'}), encoding='utf-8')
        for model, (prop, bounds, notify) in CHECKS.items():
            text = (HERE / f'{model}.qnt').read_text(encoding='utf-8')
            for old, new in bounds:
                text = replace_once(text, old, new)
            check(root, model, 'code', text, prop, False, quint, env)
            check(root, model, 'no-notify', replace_once(text, *notify), prop, True, quint, env)


if __name__ == '__main__':
    sys.exit(main())

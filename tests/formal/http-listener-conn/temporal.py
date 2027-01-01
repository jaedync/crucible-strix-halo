#!/usr/bin/env python3
"""Check the liveness properties with TLC, and show that each can fail. The safety runner has no temporal properties."""
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CACHE = Path(os.getenv('XDG_CACHE_HOME') or Path.home() / '.cache') / 'pi-formal-verification'
QUINT = os.getenv('QUINT') or shutil.which('quint') or CACHE / 'quint-0.33.1/node_modules/.bin/quint'
# One place in the line, so the line has no earlier waiter that takes the slot of the victim. No failures, to keep the
# graph small.
SMALL = [('pure val LINE = 2 //', 'pure val LINE = 1 //'), ('pure val FAILURES = true', 'pure val FAILURES = false')]
PATIENT = [*SMALL, ('pure val TIMEOUTS = true', 'pure val TIMEOUTS = false')]
# name, model, property, replacements, and a part of the counterexample that a failure must show.
CHECKS = [
    ('files-come-back', 'acceptLoop', 'backlogEmpties', [], None),
    ('mutant-loop-ends', 'acceptLoop', 'backlogEmpties',
     [('val after = "sleep"', 'val after = "ended"')], 'pc = "ended"'),
    ('client-leaves', 'httpListenerConn', 'lostClientStops', SMALL, None),
    ('defect-hidden-close', 'httpListenerConn', 'lostClientStops',
     [*SMALL, ('pure val SEES_HALF_CLOSE = true', 'pure val SEES_HALF_CLOSE = false')], 'extra |-> TRUE'),
    ('waiter-evicts', 'httpListenerConn', 'evictorGetsSlot', PATIENT, None),
    ('defect-later-connection-first', 'httpListenerConn', 'evictorGetsSlot',
     [*PATIENT, ('pure val WAITERS_FIRST = true', 'pure val WAITERS_FIRST = false')], 'evicted |-> TRUE'),
]


def check(root, name, model, prop, changes, shows):
    source = (HERE / f'{model}.qnt').read_text(encoding='utf-8')
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f'{name}: expected one {old!r}')
        source = source.replace(old, new)
    spec = root / f'{model}.qnt'
    spec.write_text(source, encoding='utf-8')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ)
    env['PATH'] = f"{CACHE}/jdk-21.0.13+9/bin:{env['PATH']}"
    cmd = [QUINT, 'verify', spec, '--backend=tlc', '--tlc-config=tlc.json', '--verbosity=3',
           f'--server-endpoint=localhost:{port}', f'--temporal={prop}']
    run = subprocess.run(cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         timeout=1200, check=False)
    states = re.search(r'^\d+ states generated, (\d+) distinct states found, (\d+) states left on queue\.$', run.stdout,
                       re.MULTILINE)
    if shows:
        expected = ['Temporal property q_temporalProps was violated', shows]
    else:
        expected = ['Model checking completed. No error has been found.']
    expected.append('Finished checking temporal properties')
    if (run.returncode != int(bool(shows)) or not states or (not shows and states[2] != '0')
            or not all(marker in run.stdout for marker in expected)):
        raise RuntimeError(f'{name}: unexpected result ({run.returncode}):\n{run.stdout[-6000:]}')
    print(f'{name}: {prop}', 'counterexample' if shows else 'pass', f'{states[1]} states', flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix='listener-temporal-') as directory:
        root = Path(directory)
        (root / 'tlc.json').write_text(json.dumps({'workers': '1', 'maxHeap': '-Xmx3G'}), encoding='utf-8')
        for item in CHECKS:
            check(root, *item)


if __name__ == '__main__':
    main()

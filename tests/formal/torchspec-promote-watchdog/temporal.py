#!/usr/bin/env python3
"""Check promotion progress and expose a missing recovery transition with TLC."""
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


def check(root, source, label):
    spec = root / 'torchspecPromoteWatchdog.qnt'
    spec.write_text(source, encoding='utf-8')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ)
    env['PATH'] = f"{CACHE}/jdk-21.0.13+9/bin:{env['PATH']}"
    env['JVM_ARGS'] = '-Xmx2G'
    cmd = [QUINT, 'verify', spec, '--backend=tlc', '--tlc-config=tlc.json', '--verbosity=3',
           f'--server-endpoint=localhost:{port}', '--temporal=completes']
    run = subprocess.run(cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=300, check=False)
    states = re.search(r'^\d+ states generated, (\d+) distinct states found, (\d+) states left on queue\.$',
                       run.stdout, re.MULTILINE)
    stuck = {'lost-resume': 'resume', 'permanent-stop': 'parked'}.get(label)
    lost = stuck is not None
    if lost:
        expected = ['Temporal property q_temporalProps was violated', 'Stuttering', f'pc |-> "{stuck}"']
    else:
        expected = ['Model checking completed. No error has been found.']
    expected.append('Finished checking temporal properties')
    if (run.returncode != int(lost) or not states or (not lost and states[2] != '0')
            or not all(marker in run.stdout for marker in expected)):
        raise RuntimeError(f'Unexpected temporal result ({run.returncode}):\n{run.stdout}')
    print(label, 'counterexample' if lost else 'completes', states[1], 'states', flush=True)


def main():
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    source = (HERE / record['spec']).read_text(encoding='utf-8')
    stop = next(item for item in record['checks'] if item['name'] == 'mutant-stopped')
    [change] = stop['replace']
    recovery = 'val recovering = Set("resume", "undo").contains(s.pc)'
    if source.count(recovery) != 1 or source.count(change['from']) != 1:
        raise ValueError('Expected one recovery guard and one stop guard')
    with tempfile.TemporaryDirectory(prefix='watchdog-temporal-') as directory:
        root = Path(directory)
        (root / 'tlc.json').write_text(json.dumps({'workers': '1', 'maxHeap': '-Xmx2G'}), encoding='utf-8')
        check(root, source.replace(recovery, 'val recovering = s.pc == "undo"'), 'lost-resume')
        # The old stop path needs an operator. Fair polling alone cannot recover.
        resume = 'action returnToService = all { s.pc == "parked",'
        if source.count(resume) != 1:
            raise ValueError('Expected one operator transition')
        old = source.replace(change['from'], change['to'])
        check(root, old.replace(resume, 'action returnToService = all { false,'), 'permanent-stop')
        check(root, old, 'operator-return')
        check(root, source, 'at-sync')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Check termination under weak fairness and a lost end at the last engine read."""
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


def check(root, source, lost):
    spec = root / 'responsesApiStream.qnt'
    spec.write_text(source, encoding='utf-8')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ)
    env['PATH'] = f"{CACHE}/jdk-21.0.13+9/bin:{env['PATH']}"
    env['JAVA_TOOL_OPTIONS'] = '-Xmx2g'
    env['JVM_ARGS'] = '-Xmx2G'
    cmd = [QUINT, 'verify', spec, '--backend=tlc', '--tlc-config=tlc.json', '--verbosity=3',
           f'--server-endpoint=localhost:{port}', '--temporal=returns']
    run = subprocess.run(cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=1200, check=False)
    states = re.search(r'^\d+ states generated, (\d+) distinct states found, (\d+) states left on queue\.$',
                       run.stdout, re.MULTILINE)
    if lost:
        expected = ['Temporal property q_temporalProps was violated', 'Stuttering', 'pc |-> "hung"']
    else:
        expected = ['Model checking completed. No error has been found.']
    expected.append('Finished checking temporal properties')
    if (run.returncode != int(lost) or not states or (not lost and states[2] != '0')
            or not all(marker in run.stdout for marker in expected)):
        raise RuntimeError(f'Unexpected temporal result ({run.returncode}):\n{run.stdout}')
    print('lost end: counterexample' if lost else 'returns: pass', states[1], 'states', flush=True)


def main():
    source = (HERE / 'responsesApiStream.qnt').read_text(encoding='utf-8')
    # responses_api.rs:1191-1211. A close that never flushes leaves an item without its done events.
    finish = "s' = complete(s, not(has(s.tokens"
    idle = 'action idle = all { s.pc == "done",'
    if source.count(finish) != 1 or source.count(idle) != 1:
        raise ValueError('Expected one finish action and one terminal stutter')
    stuck = '''s' = if (s.slots.select(x => x.stage != "closed") != []) { ...s, pc: "hung" } else complete(s, not(has(s.tokens'''
    lost = source.replace(finish, stuck).replace(idle, 'action idle = all { s.pc == "done" or s.pc == "hung",')
    with tempfile.TemporaryDirectory(prefix='responses-temporal-') as directory:
        root = Path(directory)
        (root / 'tlc.json').write_text(json.dumps({'workers': '1', 'maxHeap': '-Xmx2G'}), encoding='utf-8')
        check(root, lost, True)
        check(root, source, False)


if __name__ == '__main__':
    main()

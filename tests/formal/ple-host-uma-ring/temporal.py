#!/usr/bin/env python3
"""Run TLC temporal checks that the safety-only fv.mjs runner cannot express."""
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROPERTY = 'noDestructorOrHintDeadlock'


def find_quint_env():
    env = dict(os.environ)
    cache = Path(env.get('XDG_CACHE_HOME') or (Path.home() / '.cache')) / 'pi-formal-verification'
    quint = env.get('QUINT') or shutil.which('quint')
    if not quint:
        pinned = cache / 'quint-0.33.1' / 'node_modules' / '.bin' / 'quint'
        if pinned.is_file():
            quint = str(pinned)
    if not quint:
        raise FileNotFoundError('quint not found; set QUINT or run fv.mjs setup')
    java_bin = cache / 'jdk-21.0.13+9' / 'bin'
    if (java_bin / 'java').is_file():
        env['PATH'] = f"{java_bin}:{env.get('PATH', '')}"
    return quint, env


def reserve_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def check(root, name, source, quint, env, violation=False):
    model = root / 'pleHostUmaRing.qnt'
    model.write_text(source, encoding='utf-8')
    port = int(env.get('APALACHE_PORT', '0')) or reserve_port()
    command = [quint, 'verify', str(model), '--backend=tlc',
               '--tlc-config=tlc.json', '--verbosity=3',
               f'--server-endpoint=localhost:{port}',
               '--temporal=' + PROPERTY]
    result = subprocess.run(command, cwd=root, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=300, check=False)
    output = result.stdout
    if violation:
        ok = (result.returncode == 1 and 'Temporal property q_temporalProps was violated' in output
              and 'Stuttering' in output and 'closing |-> "stop"' in output and 'pc |-> "wait"' in output)
    else:
        ok = result.returncode == 0 and 'Model checking completed. No error has been found.' in output
    counts = re.search(r'^([0-9]+) states generated, ([0-9]+) distinct states found, ([0-9]+) states left on queue\.$',
                       output, re.M)
    if not ok or not counts or (not violation and counts[3] != '0') or 'Finished checking temporal properties' not in output:
        raise RuntimeError(f'{name}: unexpected TLC result ({result.returncode})\n{output}')
    print(f'{name}: {counts[2]} states, {PROPERTY}:', 'counterexample' if violation else 'pass', flush=True)


def main():
    quint, env = find_quint_env()
    source = (HERE / 'pleHostUmaRing.qnt').read_text(encoding='utf-8')
    with tempfile.TemporaryDirectory(prefix='ple-temporal-') as directory:
        root = Path(directory)
        (root / 'tlc.json').write_text(json.dumps({'workers': '1', 'maxHeap': '-Xmx3G'}), encoding='utf-8')
        for name, flag in [('lost-wake', 'lostWake'), ('sync', 'AT_SYNC'), ('fixed', None)]:
            variant = source
            if flag:
                setting = f'pure val {flag} = false'
                if source.count(setting) != 1:
                    raise ValueError(f'Expected one {setting}')
                variant = source.replace(setting, f'pure val {flag} = true')
            check(root, name, variant, quint, env, name == 'lost-wake')


if __name__ == '__main__':
    main()

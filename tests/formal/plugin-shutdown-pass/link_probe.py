#!/usr/bin/env python3
"""Builds and runs link_probe.rs: the server's own Rust link and closer against the probe plugin. CPU only, no cargo.

Usage: python3 link_probe.py [--root FOLDER] [--rustc PATH]

The scenario close-in-pass is the repro of finding F1. It waits for the two real deadlines of 10 s.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from replay import REPO, TEXTS, cut_text

LINK = 'rust/crucible-server/src/cli/plugin_link.rs'
CLOSER = 'rust/crucible-server/src/sched/batch_backend.rs'
# (file, text of the first line, text of the line after the last one)
CUTS = [
    (LINK, 'static UNJOINED_OWNER_THREADS', '/// Map a checkpoint folder', 'plugin_link_text.rs'),
    (LINK, 'fn parse_serve_argv', '#[cfg(test)]', 'plugin_link_text.rs'),
    (CLOSER, 'pub(super) struct Closer {', 'fn calibrated_host', 'closer_text.rs'),
]
# scenario: (plugin file, exit status, text that must be in the output)
SCENARIOS = {
    'idle-close': ('probe.so', 0, 'ok'),
    'idle-close-unmaps': ('fake.so', 0, 'ok'),
    'pass-throws': ('probe.so', 3, 'ok'),
    'two-closes': ('probe.so', 0, 'ok'),
    'close-with-full-queue': ('probe.so', 0, 'ok'),
    'close-in-pass': ('probe.so', 7, 'pixel files read after their removal: 1'),
}


def build(root, folder, rustc):
    for path, first, end, name in TEXTS:
        cut_text(root, path, first, end, folder / name)
    texts = {}
    for path, first, end, name in CUTS:
        lines = (root / path).read_text().split('\n')
        start = next(i for i, line in enumerate(lines) if line.startswith(first))
        stop = next(i for i in range(start, len(lines)) if lines[i].startswith(end))
        texts[name] = texts.get(name, '') + '\n'.join(lines[start:stop]) + '\n'
    for name, body in texts.items():
        (folder / name).write_text(body)
    work, ffi = root / 'tests/formal/plugin-shutdown-pass', root / 'engine/ffi'
    # This build has no sanitizer: replay.py has one, and rustc links this program.
    cxx = ['g++', '-std=c++20', '-O0', '-g1', '-pthread', '-fPIC', '-I', str(folder), '-I', str(root / 'tests')]
    hidden = '-fvisibility=hidden'
    units = {
        'c_api.o': [str(ffi / 'crucible_c_api.cc'), hidden],
        'plugin_v1.o': [str(ffi / 'plugin_v1.cc'), hidden, '-DCRUCIBLE_PLUGIN_FAMILY="probe"'],
        'addons.o': [str(root / 'engine/runtime/addon_pipeline.cc'), hidden],
        'probe.o': [str(work / 'probe_plugin.cc'), hidden],
        'gate.o': [str(work / 'link_probe_gate.cc')],
    }
    running = [subprocess.Popen([*cxx, '-c', *args, '-o', str(folder / name)]) for name, args in units.items()]
    if any([p.wait() for p in running]):
        sys.exit('FAIL build')
    objects = [str(folder / name) for name in units if name != 'gate.o']
    for name in ('probe.so', 'fake.so'):  # plugin_link.rs unloads a plugin only when its file name has "fake"
        subprocess.run([*cxx, '-shared', f'-Wl,--version-script={ffi / "plugin_v1.map"}', *objects,
                        '-o', str(folder / name)], check=True)
    shutil.copy(root / 'rust/crucible-server/src/sched/sync.rs', folder / 'sync.rs')
    source = (work / 'link_probe.rs').read_text().replace('#[path = "sync.rs"]', f'#[path = "{folder}/sync.rs"]')
    (folder / 'link_probe.rs').write_text(source)
    rust = [rustc, '--edition', '2021', '--cap-lints', 'allow', '-L', str(folder), '--out-dir', str(folder)]
    env = {**os.environ, 'LINK_PROBE_TEXT': str(folder)}
    for args in (['--crate-type', 'rlib', '--crate-name', 'libc', str(work / 'link_probe_libc.rs')],
                 ['--crate-type', 'rlib', '--crate-name', 'crucible_ffi', '--extern', f'libc={folder}/liblibc.rlib',
                  str(root / 'rust/crucible-ffi/src/lib.rs')],
                 ['--crate-name', 'link_probe', '--extern', f'libc={folder}/liblibc.rlib',
                  '--extern', f'crucible_ffi={folder}/libcrucible_ffi.rlib',
                  '-C', f'link-arg={folder}/gate.o', '-C', 'link-arg=-lstdc++', str(folder / 'link_probe.rs')]):
        if subprocess.run(rust + args, env=env).returncode:
            sys.exit('FAIL build')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=REPO)
    parser.add_argument('--rustc', default=shutil.which('rustc') or str(Path.home() / '.cargo/bin/rustc'))
    args = parser.parse_args()
    failed = 0
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        build(args.root.resolve(), folder, args.rustc)
        for name, (plugin, status, want) in SCENARIOS.items():
            run = subprocess.run([str(folder / 'link_probe'), name, str(folder / plugin)], capture_output=True,
                                 text=True, timeout=120)
            good = run.returncode == status and want in run.stdout
            failed += not good
            print(f'{"ok  " if good else "FAIL"} {name}: exit status {run.returncode}')
            for line in run.stdout.splitlines() + run.stderr.splitlines():
                if line != 'ok':
                    print(f'       {line}')
    print(f'{len(SCENARIOS) - failed} of {len(SCENARIOS)} scenarios are as expected')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()

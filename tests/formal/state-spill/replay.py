#!/usr/bin/env python3
"""Builds the conformance replay against the real headers and runs it on the committed traces.

Usage: python3 tests/formal/state-spill/replay.py [--engine FOLDER] [--build FOLDER] [--sanitize thread] [MODEL]

--engine is a folder with a copy of engine/ (code_mutants.py gives a changed copy). The run uses the CPU only.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FLAGS = ['-std=c++20', '-O2', '-g1', '-Wall', '-Wextra', '-pthread']
SANITIZE = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
THREAD = ['-fsanitize=thread']


def build(source, program, engine, flags=SANITIZE):
    compiler = os.environ.get('CXX', 'g++')
    subprocess.run([compiler, *FLAGS, *flags, '-I', str(engine / 'runtime'), str(HERE / source), '-o', str(program)], check=True)


def scratch_parent():
    """A disk folder that the state-root rules accept: every parent belongs to this user or to root."""
    parent = Path(os.environ.get('STATE_DISK_TEST_DIR') or Path.home() / '.cache')
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def run(program, *model):
    scratch = tempfile.mkdtemp(prefix='state-spill.', dir=scratch_parent())
    try:
        return subprocess.run([str(program), str(HERE), scratch, *model], timeout=1200, check=False, capture_output=True, text=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--engine', type=Path, default=REPO / 'engine')
    parser.add_argument('--build', type=Path, help='keep the program in this folder')
    parser.add_argument('--sanitize', choices=('address', 'thread'), default='address')
    parser.add_argument('model', nargs='?', choices=('ledger', 'store', 'siblings'), help='replay the traces of one model')
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='state-spill-build.') as folder:
        program = (options.build or Path(folder)) / 'conformance'
        build('conformance.cpp', program, options.engine, THREAD if options.sanitize == 'thread' else SANITIZE)
        result = run(program, *([options.model] if options.model else []))
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr[-4000:])
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())

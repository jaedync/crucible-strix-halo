#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay a test fixture on the actual driver wire. No model code or downloads."""
import argparse
import json
import os
import struct
import sys
from pathlib import Path


def frame(out, obj):
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()
    out.write(struct.pack('<I', len(raw)))
    out.write(raw)


def main():
    parser = argparse.ArgumentParser()
    for key in ('root', 'scope', 'role', 'checkpoint', 'context', 'sequences'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    folder = Path(args.root)
    manifest = json.loads((folder/'manifest.json').read_bytes())
    role = int(args.role)
    exact = os.environ['CRUCIBLE_EXACT'] == '1'
    assert 'CRUCIBLE_TEST_OVERRIDE' not in os.environ
    assert exact == (role == 3) and args.scope == 'smoke_only'
    out = sys.stdout.buffer
    receipt = dict(role=role, family='qwen4', scope=args.scope, exact=exact, context=int(args.context),
                   spec=0, full_head=True, teacher_forced=True, cold=True, tokenizer_match=True,
                   behavior_complete=True, pack_sha256=manifest['pack_sha256'], build_sha256=manifest['build_sha256'],
                   trunk=None, kv_profile=manifest['kv_profile'], tower=manifest['tower'])
    frame(out, receipt)
    data = (folder/'results'/('exact.kld' if exact else 'ship.kld')).read_bytes()
    width = manifest['V']
    for sequence in filter(None, args.sequences.split(',')):
        start = 8*int(sequence)
        out.write(data[:16]+struct.pack('<I', 8)+data[20:4096])
        index = 4096+64*start
        out.write(data[index:index+8*64])
        offset = 4096+64*1024+4*width*start
        out.write(data[offset:offset+8*4*width])
    tasks = json.loads((folder/'results/behavior.json').read_bytes())
    frame(out, [] if exact else [dict(tasks[k], task_id=i) for i, k in enumerate((0, 1, 8, 9))])


if __name__ == '__main__':
    main()

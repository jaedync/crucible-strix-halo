#!/usr/bin/env python3
"""Run the CPU sampler with a byte vocabulary and the NemoChonk control tokens."""
import base64
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def main():
    vocab = {
        'config': {'default_num_special_tokens': 1000},
        'special_tokens': [{'rank': 2, 'token_str': '</s>'}],
        'vocab': [{'rank': n, 'token_bytes': base64.b64encode(bytes([n])).decode()} for n in range(256)],
    }
    cache = Path.home() / '.cache'
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='implicit-probe-', dir=cache) as tmp:
        build = Path(tmp)
        tokenizer = build / 'tekken.json'
        tokenizer.write_text(json.dumps(vocab))
        subprocess.run(['cmake', '-S', ROOT, '-B', build, '-G', 'Ninja'], check=True)
        subprocess.run(['cmake', '--build', build, '-j4', '--target', 'crucible_constraint'], check=True)
        source = Path(__file__).with_name('implicit_probe.cpp')
        binary = build / 'probe'
        subprocess.run(['c++', '-std=c++20', '-I', ROOT / 'engine', source, '-L', build, '-lcrucible_constraint',
                        '-lcrucible_xgr_core', '-pthread', '-o', binary], check=True)
        subprocess.run([binary, tokenizer], check=True)


if __name__ == '__main__':
    main()

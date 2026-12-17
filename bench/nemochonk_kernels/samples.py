#!/usr/bin/env python3
"""Extract or validate small, pinned native projections for kernel_linear --native."""
import argparse
import hashlib
import json
from pathlib import Path


# Snapshot 9cd610c3f4de49ebdaed5ca745acee74757713d6. Do not serialize a
# local pointer table: experts are stored lexically, not by numeric index.
SAMPLES = {
    'expert': (4373216042, 3342336, '1f349abc9be7f84862e449a7b9c55462272471609d4636f00a3556805fac9679'),
    'dense': (288793874, 1572864, '62d4891d4d9cd6c6635052a74425fb2bca5ffe02248e5f5a26b5bac18ac16840'),
    'scales': (2132128, 98304, '76ca2d78c9bbdea85dfcd06dedeea5bec8e5381fafcbd38142d54050340f9fac'),
}


def check(data, name):
    _, size, digest = SAMPLES[name]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'{name}: expected {size} bytes from the pinned snapshot')


def extract(directory, dest):
    shard = directory / 'consolidated-00001-of-00004.safetensors'
    with shard.open('rb') as stream:
        length = int.from_bytes(stream.read(8), 'little')
        if not 0 < length <= 16 << 20:
            raise ValueError('Invalid safetensors header size')
        header = json.loads(stream.read(length))
        for i, key in enumerate(sorted(str(e) for e in range(512))):
            start = 4373216042 + 3342336 * i
            for part, k, n in [('w1', 768, 4096), ('w2', 4096, 768)]:
                for suffix, width in [('weight', k // 2), ('weight_scale', k // 32)]:
                    name = f'layers.12.experts.{key}.{part}.{suffix}'
                    entry = header[name]
                    offsets = [length + 8 + x for x in entry['data_offsets']]
                    if (entry['dtype'] != 'U8' or entry['shape'] != [n, width]
                            or offsets != [start, start + n * width]):
                        raise ValueError(f'{name}: expected the pinned transport layout')
                    start += n * width
        dest.mkdir(parents=True, exist_ok=True)
        for name, (offset, size, _) in SAMPLES.items():
            stream.seek(offset)
            data = stream.read(size)
            check(data, name)
            output = dest / name
            if not output.exists():
                with output.open('xb') as out:
                    out.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Extract from a local checkpoint first')
    args = parser.parse_args()
    if args.checkpoint:
        extract(args.checkpoint, args.samples)
    for name in SAMPLES:
        with (args.samples / name).open('rb') as f:
            check(f.read(SAMPLES[name][1] + 1), name)
        print(f'{name}: SHA-256 matches the native checkpoint')


if __name__ == '__main__':
    main()

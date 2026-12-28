# SPDX-License-Identifier: Apache-2.0
"""Bounded, data-only primitives shared by the independent producer and verifier."""
import hashlib
import json
import re
from pathlib import Path, PureWindowsPath

MIB = 1 << 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def digest(value, length=64):
    require(isinstance(value, str) and len(value) == length and re.fullmatch('[0-9a-f]+', value),
            'Invalid digest or revision')
    return value


def keys(obj, names):
    require(type(obj) is dict and obj.keys() == set(names), 'Unexpected or missing fields')
    return obj


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def _unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), 'Duplicate JSON key')
    return data


def parse(data, *, strict=False):
    try:
        obj = json.loads(data.decode('utf-8'), object_pairs_hook=_unique)
        # Re-encoding also rejects infinity through exponent overflow and unpaired surrogates.
        encoded = canonical(obj)
        require(not strict or data == encoded, 'Expected canonical JSON')
        return obj
    except (ValueError, RecursionError) as exc:
        raise ValueError('Invalid JSON document') from exc


def bounded(path, limit=MIB):
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= limit, 'Missing or oversized input')
    with path.open('rb') as source:
        data = source.read(limit+1)
    require(len(data) <= limit, 'Input exceeds limit')
    return data


def rotary_axes(axes, count, images):
    """Native image positions cannot be reconstructed from the expanded token count."""
    if axes is None:
        require(not images, 'Missing rotary coordinates for images')
        return None
    require(isinstance(axes, (list, tuple)) and len(axes) == count, 'Wrong rotary coordinate count')
    require(all(isinstance(xyz, (tuple, list)) and len(xyz) == 3
                and all(type(i) is int and 0 <= i < 2**32 for i in xyz) for xyz in axes),
            'Invalid rotary coordinates')
    return [list(xyz) for xyz in axes]


def contained(root, name):
    require(isinstance(name, str) and not PureWindowsPath(name).drive and '\\' not in name
            and all(p not in ('', '.', '..') for p in name.split('/')), 'Invalid relative path')
    root = Path(root).resolve(strict=True)
    path = root / name
    require(path.resolve().is_relative_to(root) and path == path.resolve() and path.is_file(),
            'Expected a regular file under the data root')
    return path

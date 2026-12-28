# SPDX-License-Identifier: Apache-2.0
"""One bounded driver stream per arm. Resume only verified eight-row sequences.

Wire order: length-prefixed canonical JSON receipt, a KLDGT001 file per requested
sequence, length-prefixed behavior array, EOF. Lengths are little-endian uint32.
"""
import hashlib
import math
import os
import selectors
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from tools.kld_reference.schema import MIB, bounded, canonical, parse, require
from . import kld_rows as rows


def private_folder(path):
    require(not path.is_symlink() and path.is_dir() and path.stat().st_uid == os.getuid()
            and not path.stat().st_mode & 0o077, 'Use a private resume directory')


class Cache:
    def __init__(self, root, role, hashes, vocab, identity=None):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, exist_ok=True)
        private_folder(self.root)
        self.role, self.hashes, self.vocab = role, hashes, vocab
        # One build may serve several packs, trunk settings and context profiles.
        self.prefix = rows.conditioning(bytes([role]), *hashes, struct.pack('<I', vocab), canonical(identity)).hex()

    def path(self, keys):
        return self.root/f'{self.prefix}.{keys[0].sequence}.block'

    def save(self, keys, data):
        matrix = rows.decode_sequence(data, self.role, self.hashes, keys, self.vocab)
        with rows.install(self.path(keys)) as stream:
            stream.write(hashlib.sha256(data).digest())
            stream.write(data)
        return matrix

    def get(self, keys):
        path = self.path(keys)
        require(not path.is_symlink(), 'Invalid block path')
        if not path.exists():
            return None
        raw = bounded(path, 32 + rows.byte_size(8, self.vocab))
        data = raw[32:]
        require(hashlib.sha256(data).digest() == raw[:32], 'Resume block digest differs')
        return rows.decode_sequence(data, self.role, self.hashes, keys, self.vocab)


class Reader:
    def __init__(self, selector, pipe, deadline):
        self.selector, self.pipe, self.deadline = selector, pipe, deadline
        selector.register(pipe, selectors.EVENT_READ)

    def remaining(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('KLD driver deadline')
        return left

    def _read(self, size):
        if not self.selector.select(self.remaining()):
            raise TimeoutError('KLD driver deadline')
        return os.read(self.pipe.fileno(), size)

    def read(self, size):
        data = bytearray()
        while len(data) < size:
            block = self._read(size-len(data))
            require(block, 'Early EOF from KLD driver')
            data.extend(block)
        return bytes(data)

    def frame(self):
        length, = struct.unpack('<I', self.read(4))
        require(0 < length <= MIB, 'Invalid receipt size')
        return parse(self.read(length), strict=True)

    def finish(self, proc):
        behavior = self.frame()
        require(isinstance(behavior, list) and not self._read(1), 'Unexpected driver output')
        try:
            status = proc.wait(timeout=self.remaining())
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError('KLD driver did not stop') from exc
        require(status == 0, 'KLD driver failed')
        return behavior


def _receive(command, env, deadline, expected, cache, missing, output, persistent):
    sequences = ','.join(str(part[0].sequence) for _, part in missing)
    proc = subprocess.Popen([*command, '--sequences', sequences], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    try:
        with selectors.DefaultSelector() as selector:
            reader = Reader(selector, proc.stdout, deadline)
            require(canonical(reader.frame()) == canonical(expected), 'Driver identity or flags differ')
            try:
                for index, part in missing:
                    data = reader.read(rows.byte_size(8, cache.vocab))
                    output[index:index+8] = cache.save(part, data)
            except KeyboardInterrupt:
                if persistent and proc.poll() in (None, 0):
                    _publish(cache, persistent, missing)
                raise
            # Once finalization starts, only a verified clean exit may publish.
            return reader.finish(proc)
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _publish(stage, cache, missing):
    # A failed driver must not seed a later run. On preemption preserve only
    # individually verified objects already installed inside the private stage.
    for _, part in missing:
        source = stage.path(part)
        if source.exists():
            os.link(source, cache.path(part))
    fd = os.open(cache.root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run_driver(command, *, keys, hashes, role, vocab, folder, timeout, env, resume, expected):
    require(math.isfinite(timeout) and timeout > 0 and len(keys) % 8 == 0, 'Invalid arm request')
    require(role in (rows.SHIP, rows.EXACT), 'Only a candidate can run as a driver')
    rows.byte_size(len(keys), vocab)
    deadline = time.monotonic()+timeout
    persistent = Cache(resume, role, hashes, vocab, expected) if resume is not None else None
    with tempfile.TemporaryDirectory(dir=resume or folder) as path, tempfile.TemporaryFile(dir=folder) as backing:
        stage = Cache(path, role, hashes, vocab, expected)
        output = np.memmap(backing, '<f4', mode='w+', shape=(len(keys), vocab))
        missing = []
        for index in range(0, len(keys), 8):
            part = keys[index:index+8]
            prior = persistent.get(part) if persistent else None
            if prior is None:
                missing.append((index, part))
            else:
                output[index:index+8] = prior
        behavior = _receive(command, env, deadline, expected, stage, missing, output, persistent)
        if persistent:
            _publish(stage, persistent, missing)
        output.flags.writeable = False
        return output, behavior

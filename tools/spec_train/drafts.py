"""Immutable run directories and atomic, profile-relative Kiln pointers."""
import fcntl
import hashlib
import json
import os
import re
import secrets
from contextlib import contextmanager
from pathlib import Path

from .files import atomic, directory, regular, reject_canary

NAMES = {'dflash2': 'model.safetensors', 'dspark': 'overlay.safetensors'}
DOCUMENT_LIMIT = 65536


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate JSON field')
    return value


def decode(data):
    reject_canary(data)
    doc = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(doc, dict):
        raise ValueError('Expected a JSON object')
    # Reject non-finite literals, including exponents outside the float range.
    json.dumps(doc, allow_nan=False)
    return doc


def read(path):
    with regular(path) as stream:
        data = stream.read(DOCUMENT_LIMIT + 1)
    if len(data) > DOCUMENT_LIMIT:
        raise ValueError('Oversized JSON document')
    return decode(data)


def publish(path, doc):
    data = json.dumps(doc, allow_nan=False, sort_keys=True).encode() + b'\n'
    if len(data) > DOCUMENT_LIMIT:
        raise ValueError('Oversized JSON document')
    reject_canary(data)
    with atomic(path) as stream:
        stream.write(data)


def _copy(draft, folder):
    draft.check()
    sha = hashlib.sha256()
    with regular(draft.path) as src, atomic(folder / draft.path.name) as dst:
        while data := src.read(4 << 20):
            sha.update(data)
            dst.write(data)
        if sha.hexdigest() != draft.sha256:
            raise ValueError('Changed draft payload')
        draft.check()
    if draft.family == 'dspark':
        with atomic(folder / (draft.path.name + '.sha256')) as stream:
            stream.write(draft.sha256.encode() + b'\n')
    publish(folder / 'manifest.json', draft.manifest)


class Drafts:
    def __init__(self, profile, store=None):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', profile):
            raise ValueError('Invalid profile name')
        base = Path.home() / '.local/share/crucible/drafts' if store is None else Path(store)
        self.profile = profile
        self.root = base.absolute() / profile
        self.watch = self.root / 'watch.json'

    @contextmanager
    def lock(self):
        with directory(self.root, create=True) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def install(self, draft):
        run_id = secrets.token_hex(16)
        with directory(self.root / 'runs', create=True) as parent:
            os.mkdir(run_id, mode=0o700, dir_fd=parent)
            os.fsync(parent)
        relative = Path('runs') / run_id / NAMES[draft.family]
        _copy(draft, (self.root / relative).parent)
        return dict(version=1, profile=self.profile, family=draft.family, run_id=run_id,
                    path=str(relative), sha256=draft.sha256)

    def initialize(self, draft):
        """Register an existing known-good export exactly once, before enabling reloads."""
        with self.lock():
            if any(os.path.lexists(self.root / name) for name in ('active.json', 'previous.json', 'watch.json')):
                raise ValueError('Draft profile already initialized')
            pointer = self.install(draft)
            publish(self.root / 'active.json', pointer)
            return pointer

    def pointer(self, name='active'):
        if name not in ('active', 'previous'):
            raise ValueError('Invalid pointer name')
        return self.validate(read(self.root / (name + '.json')))

    def validate(self, doc):
        if (not isinstance(doc, dict) or set(doc) != {'version', 'profile', 'family', 'run_id', 'path', 'sha256'}
                or type(doc['version']) is not int or doc['version'] != 1 or doc['profile'] != self.profile
                or not isinstance(doc['family'], str) or doc['family'] not in NAMES
                or not isinstance(doc['run_id'], str) or not re.fullmatch('[0-9a-f]{32}', doc['run_id'])
                or not isinstance(doc['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', doc['sha256'])
                or doc['path'] != f"runs/{doc['run_id']}/{NAMES[doc['family']]}"):
            raise ValueError('Invalid draft pointer')
        return doc

    def verify(self, pointer):
        path = self.root / self.validate(pointer)['path']
        with regular(path) as src:
            digest = hashlib.file_digest(src, 'sha256').hexdigest()
        if digest != pointer['sha256']:
            raise ValueError('Stored draft digest mismatch')

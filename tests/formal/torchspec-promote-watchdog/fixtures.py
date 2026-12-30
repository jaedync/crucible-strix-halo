"""Synthetic exports, measurement adapter, and a real WAL writer for ITF replay."""
import ast
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'tools' / 'spec_train'
PROFILE = 'demo'
UNIT = 'demo.service'
START = 100
END = 150


def cpu_screen(tree):
    # Keep the actual Gate 1 policies in the CPU suite without importing the
    # optional PyTorch training stack. Only score and partitions need fixtures.
    names = {'MIN_GAIN', 'MIN_PROMPTS', 'MAX_PROMPTS'}
    tree.body = [node for node in tree.body if
                 (isinstance(node, ast.Assign) and node.targets[0].id in names) or
                 (isinstance(node, ast.FunctionDef) and node.name in ('check_gain', 'screen')) or
                 (isinstance(node, ast.Import) and node.names[0].name == 'math') or
                 (isinstance(node, ast.ImportFrom) and node.module == 'fractions')]
    return tree


@contextmanager
def production(change=None):
    # A private package keeps real imports, module globals and mutants out of
    # the application's modules. Never rewrite a production file, even briefly.
    package = ModuleType('_torchspec_replay')
    package.__path__ = [str(SOURCE)]
    if package.__name__ in sys.modules:
        raise RuntimeError('Nested production context')
    sys.modules[package.__name__] = package
    try:
        for name in ('files', 'drafts', 'offline', 'serving', 'watchdog', 'segment', 'gate'):
            path = SOURCE / f'{name}.py'
            source = path.read_text(encoding='utf-8')
            if change and name == change[0]:
                before, after = change[1:]
                if source.count(before) != 1:
                    raise ValueError(f'{name}: expected one mutation site for {before!r}')
                source = source.replace(before, after)
            module = ModuleType(f'{package.__name__}.{name}')
            module.__file__ = str(path)
            module.__package__ = package.__name__
            setattr(package, name, module)
            sys.modules[module.__name__] = module
            tree = ast.parse(source, str(path))
            if name == 'offline':
                tree = cpu_screen(tree)
            exec(compile(tree, str(path), 'exec'), vars(module))
        # Replay tests process exits, not power loss. Keep real opens, locks,
        # renames and WAL snapshots without flushing each synthetic file.
        local_os = SimpleNamespace(**vars(os))
        local_os.fsync = lambda fd: None
        package.files.os = package.drafts.os = local_os
        yield package
    finally:
        for name in tuple(sys.modules):
            if name == package.__name__ or name.startswith(package.__name__ + '.'):
                del sys.modules[name]


def export(folder, data):
    folder.mkdir(parents=True)
    path = folder / 'model.safetensors'
    path.write_bytes(data)
    manifest = dict(dataset='held', target='target', model_fingerprint='model')
    return SimpleNamespace(path=path, family='dflash2', geometry=(), manifest=manifest,
                           sha256=hashlib.sha256(data).hexdigest(), check=lambda: None)


class Evidence:
    def __init__(self, root, fault, code):
        self.fault = fault
        self.old = export(root / 'old', b'A')
        self.new = export(root / 'new', b'A' if fault == 'same' else b'B')
        self.args = SimpleNamespace(draft=self.new.path.parent, replay=root, device='cpu',
                                    runner='adapter', target='target', kiln_db=root / 'db', unit=UNIT,
                                    kiln_state=root / 'kiln.json')
        self.calls = []
        self.identity = 'held'
        self.folder = root
        self.indices = list(range(55))
        code.segment.Store = lambda folder: self
        code.offline.train = SimpleNamespace(partitions=lambda store: ([], self.indices))
        code.offline.inspect = lambda path, geometry: self.new if path == self.args.draft else self.old
        code.offline.score = self.score
        code.serving.subprocess = SimpleNamespace(run=self.measure, DEVNULL=-3)

    def score(self, draft, *args):
        if draft is self.old:
            return 2
        return 2.04 if self.fault == 'gain' else 2.05

    def snapshot(self):
        return 'changed' if self.calls and self.fault == 'dataset' else 'snapshot'

    def iter_traces(self):
        return (SimpleNamespace(prompt=True, prompt_hash64=i) for i in self.indices)

    def wave(self, arm):
        steps, ms = 64, 10
        if arm == 'B':
            steps, ms = {'al': (63, 10), 'speed': (62, 10.4), 'tail': (52, 10.51),
                         'confidence': (64, 9)}.get(self.fault, (60, 10))
        rows = [dict(index=i, tokens=128, step_ms=[ms] * steps) for i in self.indices]
        if arm == 'B' and self.fault == 'confidence':
            for row in rows[:3]:
                row['step_ms'] = [ms] * 32
        if self.fault == 'wave':
            rows[0]['index'] = 1
        return rows

    def measure(self, command, *, env, input, stdout, **kwargs):
        request = json.loads(input)
        stage = request['stage']
        self.calls.append(request.get('arm', stage))
        assert command == ['adapter'] and kwargs['check']
        assert env.get('CRUCIBLE_EXACT') == (None if stage == 'bench' else '1')
        if stage == 'parity':
            digest = 'f' * 64
            depths = [0] if self.fault == 'parity' else [0, 7]
            result = dict(token_digest=digest, temperature=False if self.fault == 'temperature' else 0,
                          arms=[dict(spec=d, concurrency=1, draft_n=[d], hashes=[digest]) for d in depths])
        elif stage == 'kld':
            result = dict(positions=16, top1_agree=1, mean_kl=1e-9 if self.fault == 'kl' else 0, max_kl=0)
        else:
            assert stage == 'bench' and request['indices'] == self.indices
            result = self.wave(request['arm'])
        digest = 'wrong' if self.fault == 'digest' else request['sha256']
        nonce = 'stale' if self.fault == 'nonce' else request['nonce']
        stdout.write(json.dumps(dict(nonce=nonce, sha256=digest, result=result)).encode())


class Telemetry:
    def __init__(self, conn, fault):
        self.conn = conn
        # Switching the database to WAL also flushes the journal by default.
        conn.execute('PRAGMA synchronous=OFF')
        assert conn.execute('PRAGMA journal_mode=WAL').fetchone()[0] == 'wal'
        conn.execute('CREATE TABLE requests (profile, ts_start, ts_end, source, spec_rounds, '
                     'draft_accepted, draft_proposed, series_done)')
        for i in range(49 if fault == 'short' else 50):
            self.insert(i, 2 if fault == 'priorRun' else 6)
        if fault == 'pendingBase':
            self.insert(60, 60, source='engine_pending', done=0)
        conn.commit()
        self.partial = False
        self.now = START
        self.reads = 0
        self.kind = ''

    def insert(self, end, hits, *, rounds=20, source='gateway', done=1, profile=PROFILE, start=None):
        self.conn.execute('INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                          (profile, end if start is None else start, end, source, rounds, hits, 3 * rounds, done))

    def commit(self, kind):
        self.kind = kind
        self.reads = 0
        self.conn.execute("UPDATE requests SET source='direct', series_done=1 WHERE ts_end=60")
        if not self.partial:
            self.insert(101, 60, profile='other')
            self.insert(102, 60, start=99)
            for end in range(101, END):
                self.insert(end, 1 if kind == 'prior' else 3, source='direct' if end % 2 else 'gateway')
        if kind in ('engine', 'gateway'):
            self.insert(100.5, None if kind == 'gateway' else 0, rounds=100,
                        source='gateway' if kind == 'gateway' else 'engine_pending', done=0)
        if kind != 'partial':
            self.insert(END, {'drop': 2, 'invalid': -1, 'prior': 1}.get(kind, 3))
            # The tie must lose on rowid. This high-AL row must not mask a drop.
            self.insert(END, 60)
        self.partial = kind == 'partial'
        self.now = END + (9 if kind == 'young' else 10)
        self.conn.commit()

    def advance(self, age, joined):
        self.now = END + (9 if self.kind == 'young' else 10) + age
        if joined:
            self.conn.execute("UPDATE requests SET source='direct', series_done=1, draft_accepted=0 "
                              "WHERE ts_end=100.5")
            self.conn.commit()
            self.kind = 'joined'

    def read(self, window, *args):
        self.reads += 1
        if self.kind == 'unavailable' or (self.kind == 'retryRead' and self.reads == 1):
            raise sqlite3.OperationalError('synthetic busy')
        return window(*args)

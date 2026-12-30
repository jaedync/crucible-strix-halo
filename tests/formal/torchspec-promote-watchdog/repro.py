"""Check the stronger contracts against the actual Python functions, without a service."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.spec_train import drafts, watchdog


def pointer(store, tag):
    name = f'runs/{tag * 32}/model.safetensors'
    path = store.root / name
    path.parent.mkdir(parents=True)
    path.write_bytes(tag.encode())
    return dict(version=1, profile=store.profile, family='dflash2', run_id=tag * 32,
                path=name, sha256=hashlib.sha256(tag.encode()).hexdigest())


def temperature():
    from tools.spec_train import serving

    digest = 'f' * 64
    arms = [dict(spec=d, concurrency=1, hashes=[digest], draft_n=[d]) for d in (0, 7)]
    report = json.loads(json.dumps(dict(temperature=False, arms=arms, token_digest=digest)))
    try:
        serving.check_parity(report, 7)
    except ValueError:
        return
    raise AssertionError('check_parity accepted JSON false as numeric zero')


def insert(conn, start, count, hits):
    conn.executemany("INSERT INTO requests VALUES ('demo', ?, ?, 'gateway', 20, ?, 60, 1)",
                     [(i, i, hits) for i in range(start, start + count)])
    conn.commit()


class Profile:
    def __init__(self, folder, conn):
        self.store = drafts.Drafts('demo', folder)
        self.a, self.b, self.c = (pointer(self.store, tag) for tag in 'abc')
        drafts.publish(self.store.root / 'active.json', self.a)
        self.conn, self.db = conn, folder / 'db'
        assert conn.execute('PRAGMA journal_mode=WAL').fetchone()[0] == 'wal'
        conn.execute('CREATE TABLE requests (profile, ts_start, ts_end, source, spec_rounds, '
                     'draft_accepted, draft_proposed, series_done)')
        insert(conn, 0, 50, 6)
        self.now, self.generation = 100, 1
        self.switches = []
        self.served = 'a'
        self.refuse = False

    def start(self):
        self.served = self.store.pointer()['run_id'][0]
        self.generation += 1

    def switch(self, profile):
        assert profile == self.store.profile
        self.switches.append(self.store.pointer()['run_id'][0])
        if self.refuse:
            raise subprocess.CalledProcessError(1, 'kiln')
        self.start()

    def show(self, unit):
        return watchdog.Unit('active' if self.served else 'inactive', f'{self.generation:032x}')

    def activate(self, candidate):
        with self.store.lock():
            watchdog.activate(self.store, self.a, candidate, self.db, 'demo.service')

    def turns(self, hits):
        insert(self.conn, self.now + 1, 50, hits)
        self.now += 100

    def baseline(self):
        self.conn.execute("INSERT INTO requests VALUES ('demo', 60, 60, 'engine_pending', 20, 60, 60, 0)")
        self.conn.commit()
        self.activate(self.b)
        before = drafts.read(self.store.watch)['baseline']
        self.conn.execute("UPDATE requests SET source='direct', series_done=1 WHERE source='engine_pending'")
        self.conn.commit()
        after = float(watchdog.window(self.db, 'demo')[1])
        self.turns(3)
        state = watchdog.poll(self.store)
        if state['status'] == 'accepted' and state['live'] < after - .15:
            raise AssertionError(f"baseline {before} -> {after} after join; accepted {state['live']}")

    def prior(self):
        self.activate(self.b)
        self.turns(2)
        assert watchdog.poll(self.store)['status'] == 'rolled_back'
        self.activate(self.c)
        self.turns(1)
        state = watchdog.poll(self.store)
        assert state['status'] != 'accepted', f"baseline {state['baseline']}; accepted {state['live']} on C"

    def interrupt(self, status, action):
        def cut(path, doc):
            if doc.get('status') == 'rolled_back' and status == 'rolled_back':
                raise SystemExit(143)
            drafts.publish(path, doc)
            if doc.get('status') == status:
                raise SystemExit(143)

        with patch.object(watchdog, 'publish', cut):
            try:
                action()
            except SystemExit as error:
                assert error.code == 143
                return
        raise RuntimeError('Expected interruption point was not reached')

    def duplicate(self):
        # The activation command fails. Recovery succeeds before the process exits.
        def fail_once(profile):
            if self.store.pointer() == self.b:
                self.switches.append('b')
                raise OSError('reload failed')
            self.switch(profile)

        with patch.object(watchdog, 'reload_draft', fail_once):
            self.interrupt('rolled_back', lambda: self.activate(self.b))
        assert drafts.read(self.store.watch)['status'] == 'rolling_back'
        watchdog.poll(self.store)
        assert self.switches == ['b', 'a'], f'reload commands {self.switches}'

    def restart(self):
        self.activate(self.b)
        self.served = ''
        self.interrupt('rolling_back', lambda: watchdog.poll(self.store))
        self.start()
        state = watchdog.poll(self.store)
        active = self.store.pointer()['run_id'][0]
        assert active == self.served, f"{state['status']}, pointer {active}, serving {self.served}"

    def lost(self):
        self.activate(self.b)
        self.turns(2)
        check = watchdog._new_invocation

        def timeout_once(unit, old):
            if len(self.switches) == 2:
                raise TimeoutError('successful switch, confirmation unavailable')
            return check(unit, old)

        with patch.object(watchdog, '_new_invocation', timeout_once):
            state = watchdog.poll(self.store)
        assert self.switches == ['b', 'a'], f"{state['status']}, reload commands {self.switches}"

    def cancelled(self):
        self.stopped(cancelled=True)

    def stopped(self, cancelled=False):
        def operator_stop(profile):
            self.switch(profile)
            self.served = ''
            self.refuse = True
            if cancelled:
                raise subprocess.CalledProcessError(1, 'kiln')

        with (patch.object(watchdog, 'reload_draft', operator_stop),
              patch.object(watchdog.time, 'monotonic', side_effect=[] if cancelled else [0, 600])):
            for action in (lambda: self.activate(self.b), lambda: watchdog.poll(self.store),
                           lambda: watchdog.poll(self.store)):
                try:
                    action()
                except subprocess.CalledProcessError as error:
                    assert error.cmd == 'kiln'
        state = drafts.read(self.store.watch)
        assert state['status'] in watchdog.FINAL, f"{state['status']}, {self.switches.count('a')} refused reloads"

    def run(self, name):
        with (patch.object(watchdog, 'reload_draft', self.switch), patch.object(watchdog, 'invocation', self.show),
              patch.object(watchdog.time, 'time', lambda: self.now), patch.object(watchdog.time, 'sleep', lambda _: None)):
            getattr(self, name)()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['temperature', 'baseline', 'duplicate', 'prior', 'restart', 'lost', 'stopped', 'cancelled'])
    name = parser.parse_args().case
    if name == 'temperature':
        temperature()
    else:
        with TemporaryDirectory() as directory, closing(sqlite3.connect(Path(directory) / 'db')) as writer:
            Profile(Path(directory), writer).run(name)

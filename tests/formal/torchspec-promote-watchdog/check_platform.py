"""Read-only unit probe and local checks for the filesystem and WAL assumptions."""
import argparse
from contextlib import closing
from fractions import Fraction
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.spec_train import drafts, watchdog


def publication(root):
    store = drafts.Drafts('demo', root)
    with store.lock():
        try:
            with store.lock():
                raise AssertionError('second open acquired the lock')
        except BlockingIOError:
            assert store.root.is_dir()
    with store.lock():
        path = store.root / 'active.json'
        drafts.publish(path, {'tag': 'A'})
        with path.open('rb') as old:
            drafts.publish(path, {'tag': 'B'})
            assert drafts.decode(old.read()) == {'tag': 'A'}
            assert drafts.read(path) == {'tag': 'B'}
        assert path.stat().st_mode & 0o777 == 0o600
    print('Independent lock conflict, release, old descriptor and new name: pass')


def wal(db, writer):
    assert writer.execute('PRAGMA journal_mode=WAL').fetchone()[0] == 'wal'
    writer.execute('CREATE TABLE requests (profile, ts_start, ts_end, source, spec_rounds, '
                   'draft_accepted, draft_proposed, series_done)')
    writer.executemany("INSERT INTO requests VALUES ('demo', ?, ?, 'gateway', 20, 3, 60, 1)",
                       [(i, i) for i in range(1, 51)])
    writer.execute("INSERT INTO requests VALUES ('demo', 0, 0, 'engine_pending', 100, 0, 300, 0)")
    writer.commit()
    settled = watchdog._settled

    def join_before_pending_query(*args):
        # Commit between the LIMIT and pending queries in the same reader transaction.
        writer.execute("UPDATE requests SET source='direct', series_done=1 WHERE ts_end=0")
        writer.commit()
        return settled(*args)

    with patch.object(watchdog, '_settled', join_before_pending_query):
        assert watchdog.window(db, 'demo', 0) == (50, None)
    assert watchdog.window(db, 'demo', 0) == (50, 1 + Fraction(147, 1080))
    writer.execute("INSERT INTO requests VALUES ('demo', 51, 51, 'engine_pending', 20, 60, 60, 0)")
    writer.commit()

    def settle_baseline(*args):
        writer.execute("UPDATE requests SET source='direct', series_done=1 WHERE ts_end=51")
        writer.commit()
        return settled(*args)

    with patch.object(watchdog, '_settled', settle_baseline):
        try:
            watchdog.window(db, 'demo')
        except ValueError as error:
            assert 'Unsettled baseline' in str(error)
        else:
            raise AssertionError('Baseline mixed two WAL snapshots')
    assert watchdog.window(db, 'demo') == (50, 1 + Fraction(207, 1000))
    print('Stable live and baseline WAL snapshots and later joins: pass')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit', help='Read ActiveState and InvocationID from an existing active user service')
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        publication(folder)
        with closing(sqlite3.connect(folder / 'db')) as conn:
            wal(folder / 'db', conn)
    if args.unit:
        assert watchdog.invocation(args.unit).phase == 'active'
        print('systemctl --user show: active with a valid invocation ID')

"""Recovery and turn-window checks with a real SQLite database and local files."""
import hashlib
import json
import os
import random
import sqlite3
import subprocess
from contextlib import closing

import pytest

from tools.spec_train import drafts, watchdog

real_invocation = watchdog.invocation


def running(identifier):
    return watchdog.Unit('active', identifier)


def insert(db, count, start, accepted=10, rounds=10, profile='demo'):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany("INSERT INTO requests VALUES (?, ?, ?, 'gateway', ?, ?, ?, 1)",
                         [(profile, start + i, start + i, rounds, accepted, 3 * rounds) for i in range(count)])


def version(store, value):
    run = value * 32
    path = f'runs/{run}/model.safetensors'
    artifact = store.root / path
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(value.encode())
    return dict(version=1, profile='demo', family='dflash2', run_id=run, path=path,
                sha256=hashlib.sha256(value.encode()).hexdigest())


@pytest.fixture
def setup(tmp_path, monkeypatch):
    store = drafts.Drafts('demo', tmp_path)
    a, b = version(store, 'a'), version(store, 'b')
    drafts.publish(store.root / 'active.json', a)
    db = tmp_path / 'kiln.db'
    with closing(sqlite3.connect(db)) as conn:
        conn.execute('CREATE TABLE requests (profile, ts_start, ts_end, source, spec_rounds, draft_accepted, draft_proposed, series_done)')
    insert(db, 50, 0)
    calls = []
    monkeypatch.setattr(watchdog, 'reload_draft', lambda profile: calls.append(store.pointer()['run_id']))
    monkeypatch.setattr(watchdog, 'invocation', lambda unit: running(calls[-1] if calls else a['run_id']))

    def now():
        if store.watch.exists() and drafts.read(store.watch)['status'] == 'watching':
            return 200.0
        return 100.0

    monkeypatch.setattr(watchdog.time, 'time', now)
    return store, a, b, db, calls


def start(setup):
    store, a, b, db, calls = setup
    with store.lock():
        watchdog.activate(store, a, b, db, 'demo.service')
    assert calls == [b['run_id']]
    assert store.pointer() == b and store.pointer('previous') == a
    assert (store.root / 'active.json').stat().st_mode & 0o777 == 0o600
    return store, a, b, db, calls


def test_low_acceptance_rolls_back_only_after_50_turns(setup):
    store, a, b, db, calls = start(setup)
    insert(db, 50, 100, 30, profile='elsewhere')
    insert(db, 10, 80, 30)
    insert(db, 49, 101, 8)
    for _ in range(2):
        progress = watchdog.poll(store)
        assert progress['status'] == 'watching' and progress['turns'] == 49
    insert(db, 1, 150, 8)
    insert(db, 80, 151, 30)
    result = watchdog.poll(store)
    assert result['status'] == 'rolled_back' and result['live'] == 1.8
    assert store.pointer() == a
    assert watchdog.poll(store) == result
    assert calls == [b['run_id'], a['run_id']]


def test_exact_drop_boundary_and_restart_after_window(setup, monkeypatch):
    store, a, b, db, calls = start(setup)
    insert(db, 50, 101, 17, 20)
    assert watchdog.poll(store)['status'] == 'accepted'
    monkeypatch.setattr(watchdog, 'invocation', lambda unit: running('c' * 32))
    assert watchdog.poll(store)['status'] == 'accepted'
    assert store.pointer() == b


def test_counters_weight_rounds_and_ignore_unjoined_turns(setup):
    store, a, b, db, calls = start(setup)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO requests VALUES ('demo',101,101,'engine_pending',10,0,30,1)")
        conn.execute("INSERT INTO requests VALUES ('demo',102,102,'direct',NULL,NULL,NULL,1)")
    insert(db, 49, 103, 1, 1)
    insert(db, 1, 152, 0, 100)
    assert watchdog.poll(store)['live'] == pytest.approx(1 + 49 / 149)
    assert store.pointer() == a


@pytest.mark.parametrize('seed', range(5))
def test_polling_order_cannot_change_first_fifty(setup, seed):
    store, a, b, db, calls = start(setup)
    rng = random.Random(seed)
    values = [rng.randrange(18) for _ in range(66)]
    for i, value in enumerate(values):
        insert(db, 1, 101 + i, value)
        if rng.random() < 0.25:
            watchdog.poll(store)
    expected = b if sum(values[:50]) >= 425 else a
    assert watchdog.poll(store)['turns'] == 50
    assert store.pointer() == expected
    assert len(calls) == (1 if expected == b else 2)


def test_reload_failure_restores_original(setup, monkeypatch):
    store, a, b, db, calls = setup

    def fail_first(profile):
        calls.append(store.pointer()['run_id'])
        if len(calls) == 1:
            raise OSError('failed reload')

    monkeypatch.setattr(watchdog, 'reload_draft', fail_first)
    with store.lock(), pytest.raises(OSError):
        watchdog.activate(store, a, b, db, 'demo.service')
    assert store.pointer() == a and calls == [b['run_id'], a['run_id']]


def test_crash_after_pointer_swap_recovers_once(setup, monkeypatch):
    store, a, b, db, calls = setup
    with monkeypatch.context() as patch:
        patch.setattr(watchdog, 'reload_draft', lambda profile: sys_exit())
        with store.lock(), pytest.raises(SystemExit):
            watchdog.activate(store, a, b, db, 'demo.service')
    assert store.pointer() == b
    assert watchdog.poll(store)['status'] == 'rolled_back'
    assert store.pointer() == a and calls == [a['run_id']]


def sys_exit():
    raise SystemExit(143)


def test_watch_refuses_bad_previous_and_stale_run(setup, monkeypatch):
    store, a, b, db, calls = start(setup)
    monkeypatch.setattr(watchdog, 'invocation', lambda unit: running('c' * 32))
    (store.root / a['path']).write_bytes(b'changed')
    with pytest.raises(ValueError):
        watchdog.poll(store)
    assert store.pointer() == b
    (store.root / a['path']).write_bytes(b'a')
    c = version(store, 'c')
    drafts.publish(store.root / 'active.json', c)
    with pytest.raises(ValueError):
        watchdog.poll(store)
    assert store.pointer() == c and calls == [b['run_id']]


def test_refuse_overlap_and_lock_contention(setup):
    store, a, b, db, calls = start(setup)
    with store.lock():
        with pytest.raises(BlockingIOError), store.lock():
            pytest.fail('second writer acquired the store')
        with pytest.raises(ValueError):
            watchdog.activate(store, b, a, db, 'demo.service')
    assert store.pointer() == b


@pytest.mark.parametrize('name', ['previous.json', 'watch.json', 'active.json', 'runs', 'kiln.db', 'model.safetensors'])
def test_no_follow(setup, name):
    store, a, b, db, calls = setup
    path = {'kiln.db': db, 'model.safetensors': store.root / b['path']}.get(name, store.root / name)
    target = path.with_suffix('.actual')
    if path.exists():
        path.rename(target)
    else:
        target.write_bytes(b'{}')
    path.symlink_to(target)
    with store.lock(), pytest.raises((ValueError, OSError)):
        watchdog.activate(store, a, b, db, 'demo.service')
    assert path.is_symlink() and not calls
    assert json.loads((store.root / 'active.json').read_bytes()) == a


def test_atomic_pointer_replace_failure_keeps_old_bytes(setup, monkeypatch):
    store, a, b, db, calls = setup
    replace = os.replace

    def interrupt(src, dst, **kwargs):
        if dst == 'active.json':
            raise OSError('disk full')
        replace(src, dst, **kwargs)

    monkeypatch.setattr(os, 'replace', interrupt)
    with store.lock(), pytest.raises(OSError):
        watchdog.activate(store, a, b, db, 'demo.service')
    assert store.pointer() == a and not calls
    assert not list(store.root.glob('.pending-*'))


def test_profile_and_pointer_cannot_escape_store(setup):
    store, a, b, db, calls = setup
    for profile in ['..', '.', '', 'one/two', '--help']:
        with pytest.raises(ValueError):
            drafts.Drafts(profile)
    assert drafts.Drafts('demo').root == store.root.home() / '.local/share/crucible/drafts/demo'
    drafts.publish(store.root / 'active.json', dict(a, path='../bad'))
    with pytest.raises(ValueError):
        store.pointer()


def test_decimal_drop_boundary(setup):
    store, a, b, db, calls = setup
    insert(db, 50, 50, accepted=6, rounds=20)
    start(setup)
    insert(db, 50, 101, accepted=3, rounds=20)
    assert watchdog.poll(store)['status'] == 'accepted'
    assert store.pointer() == b


def test_rollback_reload_retry(setup, monkeypatch):
    store, a, b, db, calls = start(setup)
    insert(db, 50, 101, 2)
    with monkeypatch.context() as patch:
        patch.setattr(watchdog, 'reload_draft', lambda profile: sys_exit())
        with pytest.raises(SystemExit):
            watchdog.poll(store)
    assert store.pointer() == a and calls == [b['run_id']]
    assert watchdog.poll(store)['status'] == 'rolled_back'
    assert calls == [b['run_id'], a['run_id']]


def test_lost_service_or_invalid_telemetry_cannot_pass(setup, monkeypatch):
    store, a, b, db, calls = start(setup)
    insert(db, 50, 101, 10)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('UPDATE requests SET draft_accepted = -1 WHERE ts_start = 102')
    assert watchdog.poll(store)['status'] == 'rolled_back'
    assert store.pointer() == a


def test_watch_requires_baseline_and_current_run(setup):
    store, a, b, db, calls = setup
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE requests SET source = 'engine_pending' WHERE ts_start = 0")
    with store.lock(), pytest.raises(ValueError, match='baseline'):
        watchdog.activate(store, a, b, db, 'demo.service')
    assert store.pointer() == a and not calls
    insert(db, 1, 50)
    start(setup)
    with pytest.raises(ValueError, match='superseded'):
        watchdog.poll(store, a['run_id'])
    assert store.pointer() == b


def test_waits_for_new_invocation_after_async_switch(setup, monkeypatch):
    store, a, b, db, calls = setup
    observations = iter([running('a' * 32), running('a' * 32), watchdog.Unit('activating'), running('b' * 32)])
    monkeypatch.setattr(watchdog, 'invocation', lambda unit: next(observations))
    monkeypatch.setattr(watchdog.time, 'sleep', lambda _: None)
    start(setup)
    assert drafts.read(store.watch)['invocation'] == 'b' * 32


def test_noop_reload_never_arms_watchdog(setup, monkeypatch):
    store, a, b, db, calls = setup
    monkeypatch.setattr(watchdog, 'invocation', lambda unit: running('a' * 32))
    monkeypatch.setattr(watchdog, 'RELOAD_WAIT', 0, raising=False)
    with store.lock(), pytest.raises(TimeoutError):
        watchdog.activate(store, a, b, db, 'demo.service')
    assert store.pointer() == a
    assert drafts.read(store.watch)['status'] == 'rolled_back'


def test_wait_for_earlier_pending_turns_before_verdict(setup):
    store, a, b, db, calls = start(setup)
    insert(db, 20, 101, 0)
    insert(db, 50, 121, 9)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE requests SET source = 'engine_pending', series_done = 0 WHERE ts_start BETWEEN 101 AND 120")
    assert watchdog.poll(store)['status'] == 'watching'
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE requests SET source = 'direct', series_done = 1 WHERE source = 'engine_pending'")
    result = watchdog.poll(store)
    assert result['status'] == 'rolled_back' and result['live'] == 1.54


def test_watch_retries_lock_contention_and_transient_reads(setup, monkeypatch):
    from tools.spec_train import gate
    store, a, b, db, calls = start(setup)
    insert(db, 50, 101, 10)
    poll, window = watchdog.poll, watchdog.window
    faults = [BlockingIOError(), sqlite3.OperationalError('database is locked')]

    def locked_once(*args):
        if len(faults) == 2:
            raise faults.pop(0)
        return poll(*args)

    def busy_once(*args):
        if faults:
            raise faults.pop()
        return window(*args)

    monkeypatch.setattr(watchdog, 'poll', locked_once)
    monkeypatch.setattr(watchdog, 'window', busy_once)
    monkeypatch.setattr(watchdog.time, 'sleep', lambda _: None)
    assert gate._watch(store, False, b['run_id']) == 0
    assert store.pointer() == b and not faults


def test_retry_failed_rollback_in_same_poll(setup, monkeypatch):
    store, a, b, db, calls = start(setup)
    insert(db, 50, 101, 2)

    def transient(profile):
        calls.append(store.pointer()['run_id'])
        if len(calls) == 2:
            raise OSError('switch busy')

    monkeypatch.setattr(watchdog, 'reload_draft', transient)
    monkeypatch.setattr(watchdog.time, 'sleep', lambda _: None)
    assert watchdog.poll(store)['status'] == 'rolled_back'
    assert calls == [b['run_id'], a['run_id'], a['run_id']]


def test_stopped_profile_restores_pointer_without_forcing_switch(setup, monkeypatch):
    store, a, b, db, calls = start(setup)
    monkeypatch.setattr(watchdog, 'invocation', lambda unit: watchdog.Unit('inactive'))
    assert watchdog.poll(store)['status'] == 'rolled_back'
    assert store.pointer() == a and calls == [b['run_id']]


def test_joined_counters_are_independent_of_prefill_attribution(setup):
    store, a, b, db, calls = start(setup)
    insert(db, 50, 101, 10)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('UPDATE requests SET series_done = 0')
    assert watchdog.poll(store)['status'] == 'accepted'


def test_wait_for_gateway_join_with_deadline(setup, monkeypatch):
    store, a, b, db, calls = start(setup)
    insert(db, 51, 101, 10)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('UPDATE requests SET series_done = 0, draft_accepted = NULL WHERE ts_start = 103')
    assert watchdog.poll(store)['status'] == 'watching'
    monkeypatch.setattr(watchdog.time, 'time', lambda: 501.0)
    assert watchdog.poll(store)['status'] == 'rolled_back'
    assert store.pointer() == a


@pytest.mark.parametrize('stage,phase', [('startup', 'failed'), ('startup', 'inactive'),
                                         ('live', 'activating'), ('live', 'failed')])
def test_crash_reloads_known_good_even_if_service_is_down(setup, monkeypatch, stage, phase):
    store, a, b, db, calls = setup
    status = {'phase': 'active', 'id': a['run_id']}

    def show(cmd, **kwargs):
        assert cmd[:3] == ['systemctl', '--user', 'show']
        out = f"ActiveState={status['phase']}\nInvocationID={status['id']}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out)

    def switch(profile):
        loaded = store.pointer()['run_id']
        calls.append(loaded)
        status.update(phase=phase if stage == 'startup' and loaded == b['run_id'] else 'active', id=loaded)

    monkeypatch.setattr(watchdog, 'invocation', real_invocation)
    monkeypatch.setattr(subprocess, 'run', show)
    monkeypatch.setattr(watchdog, 'reload_draft', switch)
    monkeypatch.setattr(watchdog, 'RELOAD_WAIT', 0)
    if stage == 'startup':
        with store.lock(), pytest.raises(TimeoutError):
            watchdog.activate(store, a, b, db, 'demo.service')
    else:
        start(setup)
        status.update(phase=phase)
        assert watchdog.poll(store)['status'] == 'rolled_back'
    assert store.pointer() == a and calls == [b['run_id'], a['run_id']]
    assert status == {'phase': 'active', 'id': a['run_id']}


def test_first_fifty_completed_turns_exclude_long_inflight_turns(setup):
    store, a, b, db, calls = start(setup)
    insert(db, 20, 101, 0)
    insert(db, 50, 121, 10)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('UPDATE requests SET ts_end = 185 WHERE ts_start BETWEEN 101 AND 120')
    assert watchdog.poll(store)['status'] == 'accepted'
    assert store.pointer() == b

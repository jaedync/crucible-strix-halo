"""Durable Gate 4. Operations on a profile are serialized by Drafts.lock()."""
import os
import re
import sqlite3
import subprocess
import time
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .drafts import publish, read
from .files import regular

TURNS = 50
MAX_DROP = Fraction(15, 100)
FINAL = ('accepted', 'rolled_back')
RELOAD_WAIT = 600
# Kiln settles unmatched journal lines after eight seconds, with retries.
SETTLE_SECONDS = 10
MAX_SETTLE_SECONDS = 300
TRANSIENT = (sqlite3.OperationalError, OSError, subprocess.SubprocessError)


def reload_draft(profile):
    subprocess.run(['kiln', 'switch', profile, '--reload-draft'], check=True, timeout=600,
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@dataclass(frozen=True)
class Unit:
    phase: str
    identifier: str = ''


def invocation(unit):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.@:-]*\.service', unit):
        raise ValueError('Invalid engine unit')
    cmd = ['systemctl', '--user', 'show', '-p', 'ActiveState', '-p', 'InvocationID', '-p', 'Job', '-p', 'Result', unit]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15).stdout
    props = dict(line.split('=', 1) for line in out.splitlines())
    value = props.get('InvocationID', '')
    phase = props.get('ActiveState')
    if phase in ('inactive', 'failed') and props.get('Job'):
        raise BlockingIOError('Engine unit has a pending job')
    if phase == 'inactive':
        if not props.get('Result'):
            raise ValueError('Cannot verify the inactive engine unit')
        if props['Result'] != 'success':
            phase = 'failed'
    if phase in ('inactive', 'failed', 'activating', 'deactivating'):
        return Unit(phase, value)
    if phase != 'active' or not re.fullmatch('[0-9a-f]{32}', value):
        raise ValueError('Cannot verify the running engine unit')
    return Unit(phase, value)


def _retry(operation, *args):
    for delay in (1, 2):
        try:
            return operation(*args)
        except TRANSIENT:
            time.sleep(delay)
    return operation(*args)


def _new_invocation(unit, old):
    # Kiln can acknowledge a switch before systemd starts the replacement.
    deadline = time.monotonic() + RELOAD_WAIT
    while True:
        current = _retry(invocation, unit)
        if current.phase == 'active' and current.identifier != old:
            return current.identifier
        if time.monotonic() >= deadline:
            raise TimeoutError('The engine did not reload')
        time.sleep(2)


def _settled(conn, profile, since, oldest, cutoff):
    pending = conn.execute("""SELECT 1 FROM requests WHERE profile = ? AND ts_start BETWEEN ? AND ?
                              AND (ts_end IS NULL OR ts_end BETWEEN ? AND ?)
                              AND series_done = 0 AND (source = 'engine_pending' OR
                                  (source = 'gateway' AND (ts_end IS NULL OR spec_rounds IS NULL
                                   OR draft_accepted IS NULL OR draft_proposed IS NULL))) LIMIT 1""",
                           (profile, since, cutoff, oldest, cutoff)).fetchone()
    return pending is None


def window(db, profile, since=None, baseline_since=0):
    """Count completed turns. Kiln may first record a long request after many shorter ones finish."""
    path = Path(db).absolute()
    for suffix in ('-wal', '-shm', '-journal'):
        if Path(str(path) + suffix).is_symlink():
            raise ValueError('Refuse a linked SQLite sidecar')
    # Kiln joins engine lines after a gateway request has finished. Never count
    # the pending duplicate, or a request started before the planned reload.
    query = """SELECT spec_rounds, draft_accepted, draft_proposed, ts_start, ts_end FROM requests
               WHERE profile = ? AND source IN ('gateway', 'direct') AND ts_end IS NOT NULL
                 AND spec_rounds > 0 AND draft_accepted IS NOT NULL AND draft_proposed > 0 """
    if since is None:
        # Freeze a past cutoff so continuous traffic cannot prevent promotion.
        cutoff = time.time() - SETTLE_SECONDS
        query += 'AND ts_start >= ? AND ts_end <= ? ORDER BY ts_end DESC, rowid DESC LIMIT ?'
        params = (profile, baseline_since, cutoff, TURNS)
    else:
        query += 'AND ts_start >= ? ORDER BY ts_end, rowid LIMIT ?'
        params = (profile, since, TURNS)
    with regular(path), closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as conn:
        conn.execute('BEGIN')
        rows = conn.execute(query, params).fetchall()
        if len(rows) == TURNS:
            if since is None:
                if not _settled(conn, profile, baseline_since, rows[-1][4], cutoff):
                    raise ValueError('Unsettled baseline turns. Retry after Kiln joins the pending rows.')
            elif time.time() < rows[-1][4] + SETTLE_SECONDS or not _settled(conn, profile, since, since, rows[-1][4]):
                return TURNS, None
    if any(any(type(n) is not int for n in row[:3]) or not 0 <= row[1] <= row[2] for row in rows):
        raise ValueError('Invalid Kiln draft counters')
    rounds = sum(row[0] for row in rows)
    accepted = sum(row[1] for row in rows)
    return len(rows), Fraction(rounds + accepted, rounds) if rounds else None


def ready(store):
    if os.path.lexists(store.watch) and read(store.watch).get('status') not in FINAL:
        raise ValueError('An earlier draft is still under observation. Resume watch first.')


def _baseline_since(store, previous):
    # init registers a known-good draft already in service. Later promotions
    # must exclude starts from earlier runs, including the rejected candidate.
    if not os.path.lexists(store.watch):
        return 0
    last = read(store.watch)
    accepted = last['status'] == 'accepted'
    if last.get('candidate' if accepted else 'previous') != previous:
        raise ValueError('The baseline draft differs from the last verdict')
    if not accepted and 'restored_at' not in last:
        # An older journal has no safe cutoff. Start a fresh window once.
        last['restored_at'] = time.time()
        publish(store.watch, last)
    since = last.get('since' if accepted else 'restored_at')
    if type(since) not in (int, float) or since <= 0:
        raise ValueError('Invalid baseline start time')
    return since


def activate(store, previous, candidate, db, unit, *, kiln_state=None):
    """Caller holds the profile lock. Journal before replacing the serving pointer."""
    ready(store)
    if (store.pointer() != previous or candidate['family'] != previous['family']
            or candidate['sha256'] == previous['sha256']):
        raise ValueError('Stale or incompatible promotion')
    store.verify(previous)
    store.verify(candidate)
    count, baseline = window(db, store.profile, None, _baseline_since(store, previous))
    if count != TURNS:
        raise ValueError('Need 50 baseline turns with draft telemetry')
    initial = _retry(invocation, unit)
    if initial.phase != 'active':
        raise ValueError('The engine must be active before promotion')
    if kiln_state is not None and _kiln_phase(kiln_state, store.profile) != 'ready':
        raise ValueError('Kiln must be ready on the selected profile before promotion')
    state = dict(status='prepared', previous=previous, candidate=candidate, baseline=float(baseline),
                 initial=initial.identifier, kiln_state=str(Path(kiln_state).absolute()) if kiln_state else None,
                 baseline_ratio=baseline.as_integer_ratio(), db=str(Path(db).absolute()), unit=unit, turns=0)
    publish(store.root / 'previous.json', previous)
    publish(store.watch, state)
    try:
        publish(store.root / 'active.json', candidate)
        reload_draft(store.profile)
        current = _new_invocation(unit, initial.identifier)
        state.update(status='watching', since=time.time(), invocation=current)
        publish(store.watch, state)
    except Exception:
        _restore(store, state, 'activation failed')
        raise


def _kiln_phase(path, profile):
    try:
        engine = read(path)
    except FileNotFoundError as error:
        raise ValueError('Missing Kiln state file. Check --kiln-state.') from error
    phase = engine.get('state')
    if phase in ('starting', 'stopping'):
        raise BlockingIOError('Wait for the Kiln switch to finish')
    if phase == 'stopped' and engine.get('profile') is None:
        return phase
    if phase not in ('ready', 'failed') or not engine.get('profile'):
        raise ValueError('Cannot verify the Kiln engine state. Check the profile and resume watch.')
    return phase if engine['profile'] == profile else 'away'


def _clean_stop(phase, state, current):
    if current.phase == 'deactivating':
        raise BlockingIOError('Wait for the engine to stop')
    if phase in ('stopped', 'away'):
        if current.phase not in ('inactive', 'failed'):
            raise BlockingIOError('Kiln no longer owns the running unit')
        return True
    # Kiln reports FAILED both after a failed startup probe and after a
    # manual systemd stop. Preserve a clean stop observed during live watch.
    return current.phase == 'inactive' and (phase != 'failed' or state['stopped'])


def _reload_previous(store, state):
    # Observe *after* the rename. A service that started earlier could have
    # read the candidate even when the journal recorded a clean stop.
    current = invocation(state['unit'])
    path = state.get('kiln_state')  # Older journals only have systemd observations.
    phase = _kiln_phase(path, store.profile) if path else None
    if _clean_stop(phase, state, current):
        return True
    if 'rollback_from' not in state:
        # Save the last possible candidate invocation before sending the
        # command. Every later ExecStart resolves the restored pointer.
        # A new start supersedes any stop recorded before the rename.
        pending = dict(state, rollback_from=current.identifier, stopped=False)
        publish(store.watch, pending)
        state.update(pending)
    elif current.phase == 'active' and current.identifier != state['rollback_from'] and phase in (None, 'ready'):
        return False
    reload_draft(store.profile)
    if current.phase != 'active' or current.identifier != state['initial']:
        _new_invocation(state['unit'], current.identifier)
    return False


def _restore(store, state, reason, *, stopped=False):
    previous, candidate = state['previous'], state['candidate']
    active = store.pointer()
    if store.pointer('previous') != previous or active not in (previous, candidate):
        raise ValueError('A newer draft superseded this watchdog')
    store.verify(previous)
    if 'rollback_from' in state:
        origin = state['rollback_from']
        if (active != previous or state['status'] != 'rolling_back' or not isinstance(origin, str)
                or (origin and not re.fullmatch('[0-9a-f]{32}', origin))):
            raise ValueError('Invalid rollback invocation')
    if active == candidate or state['status'] == 'rolling_back':
        # A failed rollback reload must retry even if the pointer is already old.
        state.update(status='rolling_back', reason=reason, stopped=state.get('stopped', stopped))
        publish(store.watch, state)
        publish(store.root / 'active.json', previous)
        state['stopped'] = _retry(_reload_previous, store, state)
    state.update(status='rolled_back', reason=reason, restored_at=time.time())
    publish(store.watch, state)
    return state


def poll(store, run_id=None):
    with store.lock():
        state = read(store.watch)
        candidate = store.validate(state['candidate'])
        if run_id is not None and candidate['run_id'] != run_id:
            raise ValueError('A newer draft superseded this watchdog')
        if state['status'] in FINAL:
            return state
        if state['status'] in ('prepared', 'rolling_back'):
            return _restore(store, state, state.get('reason', 'interrupted activation'))
        if state['status'] != 'watching' or store.pointer() != candidate:
            raise ValueError('Invalid or stale watchdog state')
        try:
            count, live = _retry(window, state['db'], store.profile, state['since'])
            current = _retry(invocation, state['unit'])
        except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError):
            return _restore(store, state, 'telemetry or unit unavailable')
        state.update(turns=count, live=float(live) if live is not None else None)
        if current.phase != 'active' or current.identifier != state['invocation']:
            # A clean switch away must not start this profile again. Failed or
            # auto-restarting units still need the known-good draft reloaded.
            stopped = current.phase in ('inactive', 'deactivating')
            return _restore(store, state, 'service stopped' if stopped else 'service restart', stopped=stopped)
        if count == TURNS and live is None:
            if 'settling' not in state:
                state['settling'] = time.time()
                publish(store.watch, state)
            if time.time() - state['settling'] >= MAX_SETTLE_SECONDS:
                return _restore(store, state, 'unsettled telemetry')
            return state
        if count == TURNS:
            # A drop of exactly 0.15 passes, even for values such as 1.30 and 1.15.
            if live < Fraction(*state['baseline_ratio']) - MAX_DROP:
                return _restore(store, state, 'acceptance drop')
            state.update(status='accepted')
            publish(store.watch, state)
        return state
